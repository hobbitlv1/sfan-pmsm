"""Generic trainer for every later step: one function, ``fit``, plus ``TrainConfig``.

Usage::

    cfg = TrainConfig(epochs=100, lr=3e-3, schedule="cosine", warmup_epochs=2, grad_clip=1.0)
    res = fit(model, batches, step_fn, predict_profile, val_profiles, cfg, run=RunDir(name))

* ``batches(epoch) -> Iterable[batch]`` -- data adapter (``thermal.train.adapters``: window mode or
  profile-sequence mode); batches are moved to the device with ``adapters.to_device``.
* ``step_fn(model, batch, carry) -> (loss, carry)`` -- forward + loss of one optimiser step; ``carry`` is
  None at the start of every epoch and otherwise what the previous call returned (TBPTT state; detach
  it inside ``step_fn``).
* ``predict_profile(model, profile: ProfileArrays) -> yhat`` [T, O] numpy in deg C -- full-profile
  prediction used for validation (called under ``torch.no_grad()`` with the model in eval mode).
* ``val_profiles`` -- ``ProfileArrays`` with targets in deg C.

Every ``eval_every`` epochs (and after the last epoch) the validation profiles are predicted in full and
scored with ``thermal.eval.metrics.profile_metrics`` on target column ``score_target`` (default 0 = pm):
``score = composite(score_metric over profiles)`` (``early_stop.composite_score``; default
mean + 0.5 max of ``linf_robust_after_burn_in``); training stops after ``patience`` evaluations without
improvement, but never before ``min_epochs`` (a single validation profile -- fold C: 71 -- gives a noisy
score: in step 1 the best EWMA-TCN validation epoch was 1-3 in 3 of 6 runs). The best weights (EMA
weights when ``ema_decay`` is set) are kept in memory, written to ``<run>/best.pt`` and restored at the
end (``restore_best``). Model-specific parameter groups (e.g. separate learning rates for time
constants) are used when the model defines ``param_groups()``. Optimiser:
AdamW (or Adam), epoch-wise LR schedule (``schedule.LRSchedule``), optional gradient-norm clipping.
One CSV row per epoch goes to ``<run>/log.csv``.

Numerical failures:

* validation -- the score is ``early_stop.composite_score_status`` over the per-profile statuses of
  ``profile_metrics``: a validation profile with a non-finite prediction (or target) on a scored sample gives
  ``val_score = +inf`` (never a new best, never written to best.pt) and NaN ``val_*`` means; profiles whose score
  metric is legitimately empty (no valid sample, shorter than the burn-in) are skipped with one RuntimeWarning per
  ``fit`` call. A history row gains ``val_n_failed_profiles`` only when a profile failed.
* training -- a step whose loss is non-finite is skipped: no ``backward``, no optimiser step, no EMA update, the loss
  is not part of ``train_loss`` / ``n_batches``. Every skipped step is counted (``n_nonfinite_loss``, the last column
  of log.csv; in the history row only when > 0; the run total in ``FitResult.n_nonfinite_loss``). After
  ``max_consecutive_nonfinite`` (default ``MAX_CONSECUTIVE_NONFINITE`` = 3) non-finite losses in a row, across epoch
  boundaries, ``fit`` raises ``NonFiniteLossError`` (a ``FloatingPointError``): the weights did not change during the
  skipped steps, so three in a row mean the model or the data path is broken, not one unlucky batch. Runs without a
  non-finite loss are unchanged.
"""

from __future__ import annotations

import copy
import math
import time
import warnings
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import torch

from thermal.eval.metrics import nanmean_finite, profile_metrics, status_of
from thermal.train.adapters import ProfileArrays, to_device
from thermal.train.early_stop import EarlyStopper, composite_score_status

#: Consecutive non-finite training losses after which ``fit`` aborts (module docstring).
MAX_CONSECUTIVE_NONFINITE: int = 3
#: Warning of a validation profile skipped in the selection score (constant text: one warning per location).
SKIPPED_PROFILE_WARNING: str = ("validation profiles without a finite selection metric (no valid sample, or shorter "
                                "than the burn-in) are skipped in the selection score")


class NonFiniteLossError(FloatingPointError):
    """``fit`` aborted after ``consecutive`` non-finite training losses in a row (``total`` in the whole run)."""

    def __init__(self, msg: str, epoch: int, batch: int, consecutive: int, total: int) -> None:
        super().__init__(msg)
        self.epoch, self.batch, self.consecutive, self.total = int(epoch), int(batch), int(consecutive), int(total)
from thermal.train.logging import RunDir
from thermal.train.schedule import LRSchedule
from thermal.train.seed import seed_everything, select_device


@dataclass
class TrainConfig:
    """Trainer settings (all YAML-serialisable)."""

    epochs: int = 100
    lr: float = 1e-3
    weight_decay: float = 0.0
    optimizer: str = "adamw"                  # adamw | adam
    betas: tuple[float, float] = (0.9, 0.999)
    schedule: str = "cosine"                  # cosine | constant | step | plateau
    warmup_epochs: int = 0
    min_lr: float = 1e-4
    milestones: tuple[int, ...] = ()
    gamma: float = 0.5
    plateau_factor: float = 0.1
    plateau_patience: int = 10
    plateau_monitor: str = "train"            # train (loss) | val (score)
    grad_clip: float | None = 1.0
    ema_decay: float | None = None
    eval_every: int = 1
    patience: int | None = 20                 # in evaluations; None = no early stopping
    min_epochs: int = 0                       # early stopping cannot trigger before this many epochs
    min_delta: float = 0.0
    score_metric: str = "linf_robust_after_burn_in"
    score_target: int = 0
    score_max_weight: float = 0.5
    restore_best: bool = True
    device: str = "cpu"
    num_threads: int | None = 4
    seed: int = 0
    max_batches_per_epoch: int | None = None  # debugging / benchmarking only
    metric_ts_s: float = 0.5                  # sample time of the validation metrics (burn-in in s; step 12: 1 s)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "TrainConfig":
        """Build from a (YAML) dict, ignoring unknown keys; lists become tuples."""
        known = {f for f in TrainConfig.__dataclass_fields__}
        kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items() if k in known}
        return TrainConfig(**kw)


@dataclass
class FitResult:
    """Outcome of ``fit``."""

    best_epoch: int
    best_score: float
    epochs_run: int
    train_time_s: float
    stopped_early: bool
    history: list[dict[str, Any]] = field(default_factory=list)
    n_nonfinite_loss: int = 0                 # training steps skipped because the loss was non-finite


class ModelEMA:
    """Exponential moving average of the parameters (buffers copied): p_ema <- d p_ema + (1 - d) p."""

    def __init__(self, model: torch.nn.Module, decay: float) -> None:
        self.decay = float(decay)
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        """One EMA step after an optimiser step."""
        for pe, p in zip(self.shadow.parameters(), model.parameters()):
            pe.mul_(self.decay).add_(p.detach(), alpha=1.0 - self.decay)
        for be, b in zip(self.shadow.buffers(), model.buffers()):
            be.copy_(b)


def make_optimizer(model: torch.nn.Module, cfg: TrainConfig) -> torch.optim.Optimizer:
    """AdamW / Adam over the trainable parameters (or the model's own ``param_groups()`` if defined)."""
    groups = model.param_groups() if hasattr(model, "param_groups") else \
        [p for p in model.parameters() if p.requires_grad]
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(groups, lr=cfg.lr, betas=cfg.betas, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "adam":
        return torch.optim.Adam(groups, lr=cfg.lr, betas=cfg.betas, weight_decay=cfg.weight_decay)
    raise ValueError(f"unknown optimizer {cfg.optimizer!r}")


def evaluate_profiles(
    model: torch.nn.Module,
    predict_profile: Callable[[torch.nn.Module, ProfileArrays], np.ndarray],
    profiles: Sequence[ProfileArrays],
    cfg: TrainConfig,
    warn_state: dict[str, Any] | None = None,
) -> tuple[float, dict[str, float]]:
    """Composite validation score and a few logged pm numbers (means over profiles).

    Status-aware (module docstring): a failed profile makes the score +inf and the logged means NaN (``info`` then
    also holds ``val_n_failed_profiles``); a legitimately empty profile is skipped with a RuntimeWarning, once per
    ``warn_state`` (``fit`` passes one dict per run; None: every call may warn)."""
    was_training = model.training
    model.eval()
    per = []
    with torch.no_grad():
        for p in profiles:
            yhat = np.asarray(predict_profile(model, p), dtype=np.float64)
            j = cfg.score_target
            valid = p.extra.get("valid") if p.extra else None       # step 13 mask mode: valid label samples only
            per.append(profile_metrics(p.y[:, j], yhat[:, j], ts=cfg.metric_ts_s, valid=valid))
    model.train(was_training)
    res = composite_score_status([m[cfg.score_metric] for m in per], [status_of(m) for m in per],
                                 cfg.score_max_weight)
    score = res.score
    if res.n_skipped and not (warn_state or {}).get("skipped_warned"):
        warnings.warn(SKIPPED_PROFILE_WARNING, RuntimeWarning, stacklevel=2)
        if warn_state is not None:
            warn_state["skipped_warned"] = True
    keys = ["mse", "linf", "linf_robust_after_burn_in"]
    if cfg.score_metric not in keys:
        keys.append(cfg.score_metric)
    info = {f"val_{k}": (math.nan if res.n_failed else nanmean_finite(m[k] for m in per)) for k in keys}
    if res.n_failed:
        info["val_n_failed_profiles"] = res.n_failed
    return score, info


def fit(
    model: torch.nn.Module,
    batches: Callable[[int], Iterable[Any]],
    step_fn: Callable[[torch.nn.Module, Any, Any], tuple[torch.Tensor, Any]],
    predict_profile: Callable[[torch.nn.Module, ProfileArrays], np.ndarray],
    val_profiles: Sequence[ProfileArrays],
    cfg: TrainConfig,
    run: RunDir | None = None,
    seed_now: bool = False,
    max_consecutive_nonfinite: int = MAX_CONSECUTIVE_NONFINITE,
) -> FitResult:
    """Train ``model`` in place (see the module docstring); returns a ``FitResult``. Raises ``NonFiniteLossError``
    after ``max_consecutive_nonfinite`` non-finite training losses in a row."""
    if seed_now:
        seed_everything(cfg.seed)
    device = select_device(cfg.device, cfg.num_threads)
    model.to(device)
    opt = make_optimizer(model, cfg)
    base_lrs = [g["lr"] for g in opt.param_groups]
    sched = LRSchedule(cfg.schedule, cfg.epochs, cfg.lr, cfg.warmup_epochs, cfg.min_lr, cfg.milestones, cfg.gamma,
                       cfg.plateau_factor, cfg.plateau_patience)
    ema = ModelEMA(model, cfg.ema_decay) if cfg.ema_decay else None
    stopper = EarlyStopper(cfg.patience, cfg.min_delta)
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    stopped = False
    epoch = -1
    warn_state: dict[str, Any] = {}
    n_nonfinite, consecutive = 0, 0
    for epoch in range(cfg.epochs):
        f = sched.factor(epoch)
        for g, lr0 in zip(opt.param_groups, base_lrs):
            g["lr"] = lr0 * f
        model.train()
        t0 = time.perf_counter()
        losses: list[float] = []
        epoch_nonfinite = 0
        carry: Any = None
        for b, batch in enumerate(batches(epoch)):
            if cfg.max_batches_per_epoch is not None and b >= cfg.max_batches_per_epoch:
                break
            batch = to_device(batch, device)
            opt.zero_grad(set_to_none=True)
            loss, carry = step_fn(model, batch, carry)
            if not bool(torch.isfinite(loss.detach()).all()):      # skip: no backward / optimiser / EMA update
                n_nonfinite += 1
                epoch_nonfinite += 1
                consecutive += 1
                if consecutive >= max_consecutive_nonfinite:
                    raise NonFiniteLossError(
                        f"{consecutive} consecutive non-finite training losses (epoch {epoch}, batch {b}; "
                        f"{n_nonfinite} in the run): training aborted", epoch, b, consecutive, n_nonfinite)
                continue
            consecutive = 0
            loss.backward()
            if cfg.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            if ema is not None:
                ema.update(model)
            losses.append(float(loss.detach()))
        train_loss = float(np.mean(losses)) if losses else math.nan
        row: dict[str, Any] = {"epoch": epoch, "lr": opt.param_groups[0]["lr"], "train_loss": train_loss,
                               "n_batches": len(losses), "epoch_time_s": time.perf_counter() - t0}
        last = epoch == cfg.epochs - 1
        if (epoch + 1) % cfg.eval_every == 0 or last:
            target = ema.shadow if ema is not None else model
            t1 = time.perf_counter()
            score, info = evaluate_profiles(target, predict_profile, val_profiles, cfg, warn_state)
            n_failed_val = info.pop("val_n_failed_profiles", 0)
            improved = stopper.update(score, epoch)
            if improved:
                best_state = {k: v.detach().cpu().clone() for k, v in target.state_dict().items()}
                if run is not None:
                    torch.save(best_state, run.file("best.pt"))
            row.update({"val_score": score, **info, "is_best": int(improved), "eval_time_s": time.perf_counter() - t1})
            if n_failed_val:
                row["val_n_failed_profiles"] = n_failed_val
            if cfg.schedule == "plateau" and cfg.plateau_monitor == "val":
                sched.observe(score)
        if cfg.schedule == "plateau" and cfg.plateau_monitor == "train":
            sched.observe(train_loss)
        if epoch_nonfinite:
            row["n_nonfinite_loss"] = epoch_nonfinite
        history.append(row)
        if run is not None:
            run.log({**{k: row.get(k, "") for k in ("epoch", "lr", "train_loss", "n_batches", "epoch_time_s",
                                                     "val_score", "val_mse", "val_linf",
                                                     "val_linf_robust_after_burn_in", "is_best", "eval_time_s")},
                     "n_nonfinite_loss": epoch_nonfinite})
        if stopper.should_stop and epoch + 1 >= cfg.min_epochs:
            stopped = True
            break
    train_time = time.perf_counter() - t_start
    if cfg.restore_best and best_state is not None:
        model.load_state_dict(best_state)
    elif ema is not None:
        model.load_state_dict(ema.shadow.state_dict())
    return FitResult(stopper.best_epoch, stopper.best_score, epoch + 1, train_time, stopped, history, n_nonfinite)


def config_dict(cfg: TrainConfig) -> dict[str, Any]:
    """TrainConfig as a plain dict (tuples -> lists) for config.yaml."""
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(cfg).items()}
