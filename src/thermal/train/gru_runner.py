"""Step 16 (E1): train and evaluate the GRU baseline under our protocol on one fold.

The recipe, frozen by the plan amendment (the study specification, quoted verbatim):

    **B. E1 — the GRU retrained under our protocol (the borrowed row made decisive).** Today the fold-C GRU row
    (2.2 K² / 4.1 K pm; 1.15 / 5.46 K 4-target) is the dissertation's single run: 24.7 k parameters, selected as the
    lowest test worst case among its top five (favours it), start from the first measured sample. *Pre-registered,
    frozen by this amendment (any change is a new amendment):* one-layer GRU, hidden 83, linear 4-output head —
    3 (83 · (14 + 83) + 2 · 83) + 4 (83 + 1) = 24,987 parameters, within 1.2 % of 24.7 k — on our 14 φ channels at
    2 Hz (the same information SFAN sees; the dissertation's own feature set may differ and is noted, not copied),
    targets the four standardised temperatures; two starts: `oracle` (h₀ = a linear map of the t = 0 measured
    temperatures and φ(0), trained jointly: the lsq information set) and `cold` (h₀ = 0); plain MSE (not V1),
    Adam 1e-3, truncated BPTT in 512-step chunks with the state carried over whole sessions, 800-epoch cap, early
    stopping on val 71 pooled MSE (never on test), seeds 0–2, folds C, A', B'. *Reported:* pooled MSE, pm raw L∞,
    4-target L∞, per-session maxima per seed, through the same metric code as SFAN, beside SFAN's rows.
    *Decision:* none to adopt; the row "GRU (dissertation, borrowed)" is kept and a row "GRU (our retrain, matched
    protocol)" is added in the fold-C comparison and in Table 6.x of the report. *Code:* `GRUBaseline` in
    `src/thermal/models/baselines.py`, `scripts/16_gru_baseline.py`; 18 runs on the GPU PC, ≈ 10 min each.

**Readings the text leaves open, fixed here before any run** (``configs/model/gru_ref.yaml`` holds the values):

1. *Two starts = two trainings.* ``init`` is part of the trained model (the oracle start map is a trained module;
   the step-1 TNN anchor, ``train.anchors._tnn_setup``, likewise trains one model per init): ``--init oracle`` and
   ``--init cold`` are separate runs, each training its own GRU and evaluating it under its own start only. 3 folds x
   3 seeds x 2 starts = the 18 runs. Each run writes ONE folder, which is its primary folder; ``done.json`` lists only
   it (``folders: [<own name>]``). Readers that check run sets (``eval.confirm.run_set_complete``) must therefore pass
   ``inits=(<the run's own init>,)``.
2. *Validation set = the fold's own validation sessions* (``data.fold.val``: C {71}, A' {58, 65, 72}, B' {58}), as
   in every SFAN run; "val 71" is fold C's. Session 71 is a TRAINING session of A' and B', so it cannot be their
   validation set. Every validation id is asserted disjoint from the fold's test and training ids.
3. *Selection score* = pooled MSE of the four STANDARDISED targets over every sample of the validation sessions
   (sum of squared standardised errors / (n samples x 4)): the training objective on held-out data, equal weights
   (unscaled K² would weight the stator winding, std 29 K, over pm, std 19 K). +inf when a prediction is non-finite
   (never a best epoch). log.csv's ``val_mse`` / ``val_linf`` / ``val_linf_robust_after_burn_in`` keep their pm
   meaning (``train.loop``); history rows also hold ``val_mse4_std`` and ``val_mse4_k2`` (pooled, K²).
4. *Trainer* = ``train.loop.fit`` unchanged, its selection score swapped by ``sfan_runner.selection_evaluator``:
   Adam (not AdamW), lr 1e-3 constant (no schedule, no warm-up), weight decay 0, gradient-norm clipping 1.0 (the
   ``TrainConfig`` default), no EMA, evaluation every 5 epochs, patience 20 evaluations (= 100 epochs; the
   ``TrainConfig`` / ``EarlyStopper`` default and SFAN's), ``min_epochs`` 0 (the ``TrainConfig`` default), 800-epoch
   cap, best validation weights restored.
5. *Batches* = 8 whole training sessions per batch (``data.packing.make_lanes``: length-sorted groups, batch order
   shuffled per epoch with SFAN's seed ``seed * 100_003 + epoch``), right-padded (``train.adapters.pad_profiles``),
   cut into 512-step chunks (``train.adapters.tbptt_chunks``); one Adam step per chunk; the GRU state is carried
   (detached) from chunk to chunk of the same sessions and re-initialised (oracle map / zeros) at each batch's t = 0.
   Loss per chunk = mean squared standardised error over the real (unpadded) samples and the four targets.
6. *Inputs* = the 14 ``features.PHI_NAMES`` channels exactly as SFAN gets them: ``data.packing.prepare_profile`` on
   the de-glitched profile (``train.fold_data``; ``slew`` 1 K/step on coolant / ambient, tag ``dg-slew1``) with the
   physical-limit scaling (``features.physical_scaling_stats``). No augmentation (the recipe lists none; SFAN's
   noise / shift augmentation belongs to its own recipe).
7. *Targets* = (y - mean) / std per target, mean / std of the fold's training profiles (``ScalingStats.targets`` of
   ``stats_<fold>.json``); predictions are unscaled to degC before any metric.
8. *Oracle start* = ``baselines.OracleH0``: h_0 = Linear([y~(0) (4), phi(0) (14)]) -> 83, no activation, 1,577
   parameters, trained jointly (the t = 0 sample only: the lsq information set). Reported as ``n_params_h0_map``;
   ``n_params`` is the recipe's 24,987 (GRU + head). Output alignment: yhat_t = head(GRU(phi(t), h_{t-1})).
9. *Evaluation* = every held-out session of the fold (test, val, hpo; B' also ``test@0.25Hz``) predicted in full on
   the CPU from its own start and scored by ``eval.evaluate.write_run`` (the SFAN metric code). Weight init: the
   torch defaults, seeded with ``torch.manual_seed(seed)`` immediately before construction.

**The LSTM sibling (pre-registered).** ``arch: lstm`` (config key ``model: lstm``,
``configs/model/lstm_ref.yaml``; the search grid ``configs/model/lstm_hpo/hpo01-22.yaml``): ``baselines.GRUBaseline``
with a one-layer ``nn.LSTM`` in place of the GRU, the same linear 4-output head, budget-matched width 71 =
4 · 71 · (14 + 71 + 2) + 4 · 72 = 24,996 recurrent-plus-head parameters (``baselines.LSTM_PARAMS``; checked at hidden
71 as the GRU's 24,987 is at hidden 83). The state (h, c) is carried as one tensor [B, 2H] = [h; c]: the oracle start
map produces [h_0; c_0] (Linear(18 -> 2H), 19 · 142 = 2,698 parameters at H = 71), cold = zeros for both. Everything
else -- recipe, TBPTT and the carried state, lanes, de-glitch, selection, evaluation, the run-folder contract -- is the
GRU's above, unchanged; the run folder is ``lstm__<variant>__<fold>__<init>__dg-slew1__s<seed>``. Reading fixed here:
``n_state`` in metrics.json is the carried state's width (H for the GRU, 2H for the LSTM).

**The raw-input TCN (pre-registered).** ``arch: tcn`` (config key ``model: tcn``,
``configs/model/tcn_cold.yaml`` and ``configs/model/tcn_oracle.yaml``): ``baselines.RawTCN``, 12 levels of causal
dilated convolution (kernel 3, dilations 1 .. 2048, 27 channels, ReLU, identity residual from level 2 on, no
normalisation, no dropout), linear head 27 -> 4, receptive field 8,191 steps (68.3 min); cold 25,627 parameters (14
inputs, zero padding before t = 0: the cold class), oracle 25,951 (18 inputs: the four standardised measured
temperatures at t = 0 as four constant channels, the lsq information set; no start map, ``n_params_h0_map`` 0).
Readings fixed here, before any run:

T1. *The variant carries the distinction.* A TCN config's ``variant`` equals its ``init`` (cold | oracle): the run
    folder is ``tcn__<variant>__<fold>__<init>__dg-slew1__s<seed>`` (``tcn__cold__C__cold__dg-slew1__s0``,
    ``tcn__oracle__C__oracle__dg-slew1__s0``) and the init is implied by the config (the jobs pass no ``--init``); a
    spec whose init differs from its config's variant is refused (``ValueError``), as is a TCN config with ``tbptt``
    other than null, a ``hidden`` key, or ``channels`` / ``levels`` / ``kernel`` other than the plan's 27 / 12 / 3.
T2. *Spec keys.* ``GRUSpec`` is unchanged: for the TCN ``hidden`` records the channel width (27) and ``tbptt`` is None
    (whole sessions); levels and kernel are ``baselines.TCN_LEVELS`` / ``TCN_KERNEL`` (the YAML values are checked
    against them and stored in config.yaml's ``model_config``).
T3. *Training* = the GRU's items 2-7 with the TBPTT loop replaced by the whole-session pass: the same 8-session lanes
    (``SessionBatches.lanes``: length-sorted, order shuffled per epoch with ``seed * 100_003 + epoch``), each lane
    right-padded once to its longest session (``WholeSessionBatches``); ONE Adam step per lane (8 per epoch on fold C);
    loss = mean squared standardised error over the real (unpadded) samples and the four targets
    (``whole_session_step``: the formula of ``tbptt_step``; causal convolutions, so the right padding never reaches a
    real output); Adam 1e-3, weight decay 0, clip 1.0, cap 800, evaluation every 5 epochs, patience 20, ``min_epochs``
    0, selection ``val-mse4-std``, best validation weights restored.
T4. *Prediction* = one full-session forward pass (``make_predictor`` unchanged: ``RawTCN.initial_state`` returns the
    t = 0 standardised temperatures that the oracle appends as constant channels; the cold variant ignores them). No
    chunking along time.
T5. *metrics.json*: ``model`` and ``arch`` "tcn", ``n_state`` 0 (stateless), ``n_params`` = ``n_params_total`` =
    25,627 / 25,951, ``n_params_h0_map`` 0, ``receptive_field_steps`` 8,191, ``tbptt`` None, ``chunks_per_epoch`` =
    optimiser steps per epoch (lanes), ``plan`` "§37.2 B (...)".

**The step-12 transfer datasets (pre-registered).** ``GRUSpec.dataset`` = ``rwth`` |
``hust`` (default ``measures_v2``: every Paderborn path above, unchanged and bit-identical) with ``version`` = ``A`` |
``S1`` (RWTH) or ``hust4`` (HUST) selects a transfer set of ``TRANSFER_SETS`` (tag ``rwthA`` / ``rwthS1`` / ``hust4``).
Readings fixed here, before any run (the plan text governs):

X1. *Data* = the step-12 contracts of ``thermal.data.external``, reused, never re-derived: ``external.load_fold_data``
    (the processed cache, the fold of ``splits.json``: RWTH ``paper`` test {32, 34}, val {25}, 35 training cycles; HUST
    ``released`` test {6, 15}, val {13}, held out {14} (split ``hpo``, evaluated as an extra split), 12 training
    sessions), the coolant / ambient slew limiter of 2 K per 1-s step (tag ``dg-slew2``), phi =
    ``external.prepare_inputs`` (the dataset's phi channels saturated and scaled by its physical limits: RWTH the 7
    ``RWTH_PHI``, HUST the 14 ``PHI_NAMES`` with the HUST limits; version S1 appends the measured stator end-winding
    temperature, slew 2 K/step, / 180 degC, as channel 8), Ts = 1 s (validation burn-in 1,200 samples; ``write_run``
    ts 1.0). Outputs: RWTH (rotor, stator), HUST ``hust4`` (rotor, active_wind, slotside, outer_yoke); row 0 = rotor.
X2. *Targets* = (y - mean) / std per output, mean / std (ddof 0) over every row of the fold's training sessions (the
    computation of ``features.compute_scaling`` for ``stats_<fold>.json``; ``external.scaling_stats`` carries none).
X3. *Recipes transferred, not retuned*: the recipe file (``gru_ref.yaml``, ``gru_hpo_best.yaml``, ``lstm_ref.yaml``,
    ``lstm_hpo_best.yaml``, ``tcn_{cold,oracle}.yaml``) is read unchanged for every key of the recipe (width, TBPTT,
    batch, ``train:``); its dataset keys (``inputs``, ``targets``, ``deglitch``, ``n_params``) are replaced by the
    transfer set's (``transfer_overrides``). Widths stay 83 / 71 / 27, so the counts follow the input width F and the
    output count O: GRU 3 (83 (F + 83) + 2 * 83) + O (83 + 1), LSTM 4 * 71 (F + 71 + 2) + O (71 + 1), TCN 3 F' 27 + 27 +
    11 (3 * 27^2 + 27) + 27 O + O with F' = F (cold) or F + O (oracle); start map (O + F + 1) * state
    (``transfer_param_counts``). The S1 oracle start map sees phi(0) including the sensor channel.
X4. *Run folder* ``<arch>__<variant>__<tag>__<init>__dg-slew2__s<seed>`` (``gru_run_name`` with the tag in the fold
    slot: ``gru__ref__rwthA__oracle__dg-slew2__s0``, ``tcn__cold__rwthS1__cold__dg-slew2__s1``,
    ``lstm__hpobest__hust4__cold__dg-slew2__s2``); config.yaml's ``spec`` holds the real fold (``paper`` /
    ``released``), ``dataset`` and ``version``; metrics.json adds ``dataset``, ``version``, ``transfer``, ``outputs``,
    ``ts_s`` and plan "§37.5". Prediction and selection are the Paderborn functions (generic in the output count).

**Run folder** ``reports/runs/gru__ref__<fold>__<init>__dg-slew1__s<seed>/``: config.yaml (``spec`` with variant,
fold, seed, cv_group / cv_val None: ``eval.confirm.read_spec``), metrics.json, per_profile.csv, preds.npz, log.csv,
best.pt (trainer checkpoint), model.pt (weights, config, target statistics), stdout.txt (job launcher) and done.json
(written last: ``{"primary", "folders", "wall_s", "train_time_s", "epochs_run"}``). A run that aborts on consecutive
non-finite losses (``train.loop.NonFiniteLossError``) writes ``done.json`` with ``status: failed`` (the schema of
``sfan_runner.fit_or_fail``) and re-raises; ``logging.run_complete`` treats it as not done.
"""

from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor, nn

from thermal.data.features import PHI_NAMES, ScalingStats, physical_scaling_stats
from thermal.data.load import REPO_ROOT, TARGET_COLUMNS
from thermal.data.packing import make_lanes, prepare_profile
from thermal.eval.evaluate import EvalProfile, write_run
from thermal.eval.metrics import nanmean_finite, profile_metrics
from thermal.models.baselines import (GRU_PARAMS, LSTM_HIDDEN, LSTM_PARAMS, RNN_ARCHS, TCN_CHANNELS, TCN_INITS,
                                      TCN_KERNEL, TCN_LEVELS, TCN_PARAMS_COLD, TCN_PARAMS_ORACLE, TCN_RECEPTIVE_FIELD,
                                      GRUBaseline, RawTCN, gru_param_formula, lstm_param_formula, tcn_param_formula)
from thermal.train.adapters import ProfileArrays, SeqBatch, pad_profiles, tbptt_chunks
from thermal.train.fold_data import DeglitchSpec, FoldData, load_fold_data
from thermal.train.logging import RUNS_DIR, RunDir, run_complete, run_name
from thermal.train.loop import FitResult, NonFiniteLossError, TrainConfig, config_dict, fit
from thermal.train.seed import seed_everything
from thermal.train.sfan_runner import FOLD_DECIMATE, selection_evaluator

TS_S: float = 0.5
MEASURES_V2: str = "measures_v2"
DEFAULT_CONFIG: Path = REPO_ROOT / "configs" / "model" / "gru_ref.yaml"
LOSS_NAME: str = "mse-std4"
SELECTION: str = "pooled MSE of the four standardised targets over the fold's validation sessions"


# ----------------------------------------------------------------------------------------------
# run specification
# ----------------------------------------------------------------------------------------------
@dataclass
class GRUSpec:
    """One GRU training run (YAML-serialisable via ``as_dict``); defaults = ``configs/model/gru_ref.yaml``."""

    fold: str = "C"
    seed: int = 0
    init: str = "oracle"                                 # oracle | cold
    arch: str = "gru"                                    # gru (§36.14 B) | lstm (§37.2 A) | tcn (§37.2 B); ``model``
    variant: str = "ref"
    input_names: tuple[str, ...] = PHI_NAMES
    hidden: int = 83
    epochs: int = 800
    eval_every: int = 5
    patience: int | None = 20                            # evaluations
    min_epochs: int = 0
    lr: float = 1e-3
    weight_decay: float = 0.0
    grad_clip: float | None = 1.0
    tbptt: int = 512
    batch_size: int = 8                                  # whole sessions per batch
    deglitch: str = "slew"
    deglitch_window: int = 5
    deglitch_max_step_k: float = 1.0
    threads: int = 1
    device: str = "cpu"
    cv_group: int | None = None                          # always None (key read by eval.confirm.read_spec)
    cv_val: int | None = None
    config_path: str = str(DEFAULT_CONFIG.relative_to(REPO_ROOT))
    # testing / smoke runs only
    train_ids: tuple[int, ...] | None = None
    eval_ids: tuple[int, ...] | None = None
    truncate: int | None = None
    max_batches_per_epoch: int | None = None
    # the specification (module docstring X1-X4): a step-12 transfer set; the defaults keep every Paderborn spec unchanged
    dataset: str = "measures_v2"                         # measures_v2 | rwth | hust
    version: str | None = None                           # rwth: A | S1; hust: hust4

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any], **overrides: Any) -> "GRUSpec":
        """Spec from a parsed ``gru_ref.yaml`` / ``lstm_ref.yaml`` / ``tcn_{cold,oracle}.yaml`` (keys of the recipe;
        ``model`` -> ``arch``), then explicit overrides (a TCN config: ``check_tcn_config`` first, module docstring
        T1)."""
        tr = dict(cfg.get("train", {}))
        dg = dict(cfg.get("deglitch", {}))
        tcn = cfg.get("model") == "tcn"
        if tcn:
            check_tcn_config(cfg, overrides)
        kw: dict[str, Any] = {
            "init": str(cfg.get("init", "oracle")), "variant": str(cfg.get("variant", "ref")),
            "input_names": tuple(str(n) for n in cfg.get("inputs", PHI_NAMES)),
            "hidden": int(cfg["channels"]) if tcn else int(cfg.get("hidden", 83)),
            "tbptt": None if tcn else int(cfg.get("tbptt", 512)), "batch_size": int(cfg.get("batch_sessions", 8)),
            "deglitch": str(dg.get("mode", "slew")), "deglitch_window": int(dg.get("window", 5)),
            "deglitch_max_step_k": float(dg.get("max_step_k", 1.0)),
            "epochs": int(tr.get("epochs", 800)), "eval_every": int(tr.get("eval_every", 5)),
            "patience": None if tr.get("patience", 20) is None else int(tr.get("patience", 20)),
            "min_epochs": int(tr.get("min_epochs", 0)), "lr": float(tr.get("lr", 1e-3)),
            "weight_decay": float(tr.get("weight_decay", 0.0)),
            "grad_clip": None if tr.get("grad_clip", 1.0) is None else float(tr.get("grad_clip", 1.0)),
            "threads": int(tr.get("num_threads", 1)), "device": str(tr.get("device", "cpu")),
        }
        model = cfg.get("model", "gru")
        if model not in RNN_ARCHS + ("tcn",):
            raise ValueError(f"not a GRU / LSTM / TCN config: model {cfg.get('model')!r}")
        if model != "gru":                               # a GRU config leaves arch at its default
            kw["arch"] = str(model)
        kw.update(overrides)
        spec = cls(**kw)
        if tcn and (spec.init != spec.variant or spec.tbptt is not None or spec.hidden != TCN_CHANNELS
                    or spec.arch != "tcn"):
            raise ValueError(f"a TCN spec has init = variant (cold | oracle), tbptt None and {TCN_CHANNELS} channels "
                             f"(plan §37.2 B): init {spec.init!r}, variant {spec.variant!r}, tbptt {spec.tbptt}, "
                             f"channels {spec.hidden}, arch {spec.arch!r}")
        return spec

    def as_dict(self) -> dict[str, Any]:
        """Plain dict for config.yaml."""
        d = {k: getattr(self, k) for k in self.__dataclass_fields__}
        if d["dataset"] == MEASURES_V2 and d["version"] is None:     # the specification keys: transfer specs only
            del d["dataset"], d["version"]
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in d.items()}

    @property
    def transfer(self) -> "TransferSet | None":
        """The step-12 transfer set of the spec, None on measures_v2."""
        return None if self.dataset == MEASURES_V2 else transfer_set(self.dataset, self.version)

    @property
    def name_slot(self) -> str:
        """The fold slot of the run name: the fold (measures_v2) or the transfer set's tag."""
        t = self.transfer
        return self.fold if t is None else t.tag

    @property
    def dg(self) -> DeglitchSpec:
        """De-glitch settings of the boundary temperatures (``dg-slew1`` by default)."""
        return DeglitchSpec(self.deglitch, self.deglitch_window, self.deglitch_max_step_k)

    @property
    def primary_name(self) -> str:
        """Run folder ``<arch>__<variant>__<fold>__<init>__<dg>__s<seed>`` (e.g. ``gru__ref__C__oracle__dg-slew1__s0``;
        the only folder of the run)."""
        return gru_run_name(self.name_slot, self.init, self.seed, self.dg, self.arch, self.variant)


def check_tcn_config(cfg: Mapping[str, Any], overrides: Mapping[str, Any] | None = None) -> None:
    """A TCN config is the plan's (§37.2 B; module docstring T1): ``variant`` = ``init`` (after overrides) in cold |
    oracle, ``tbptt`` null (whole sessions), no ``hidden`` key, ``channels`` / ``levels`` / ``kernel`` = 27 / 12 / 3,
    ``n_params`` (when given) = the formula's count of the variant's inputs; ``ValueError`` otherwise."""
    ov = dict(overrides or {})
    variant, init = str(cfg.get("variant")), str(ov.get("init", cfg.get("init")))
    errors = []
    if variant not in TCN_INITS or init != variant:
        errors.append(f"variant {variant!r} and init {init!r} must be equal, one of {TCN_INITS}")
    if "tbptt" not in cfg or cfg["tbptt"] is not None or ov.get("tbptt") is not None:
        errors.append(f"tbptt must be null (whole sessions), got {cfg.get('tbptt', 'no key')!r}")
    if "hidden" in cfg:
        errors.append("a 'hidden' key (a recurrent width) in a TCN config")
    for key, want in (("channels", TCN_CHANNELS), ("levels", TCN_LEVELS), ("kernel", TCN_KERNEL)):
        if cfg.get(key) != want:
            errors.append(f"{key} {cfg.get(key)!r}, the plan's {want}")
    if "n_params" in cfg and variant in TCN_INITS:
        want = tcn_param_formula(len(PHI_NAMES) + (4 if variant == "oracle" else 0))
        if cfg["n_params"] != want:
            errors.append(f"n_params {cfg['n_params']!r}, the formula's {want}")
    if errors:
        raise ValueError("not the TCN of plan §37.2 B: " + "; ".join(errors))


def gru_run_name(fold: str, init: str, seed: int, dg: DeglitchSpec | None = None, arch: str = "gru",
                 variant: str = "ref") -> str:
    """``<arch>__<variant>__<fold>__<init>__<dg tag>__s<seed>`` (the SFAN convention, ``logging.run_name``)."""
    dg = dg or DeglitchSpec("slew", 5, 1.0)
    return run_name([arch, variant, fold, init, dg.tag, f"s{int(seed)}"])


def load_spec(path: Path | str | None = None, **overrides: Any) -> GRUSpec:
    """``GRUSpec.from_config`` of a YAML file (default ``configs/model/gru_ref.yaml``; ``configs/model/lstm_ref.yaml``
    for the LSTM)."""
    import yaml

    p = Path(path) if path is not None else DEFAULT_CONFIG
    if not p.is_absolute():
        p = REPO_ROOT / p
    cfg = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    rel = str(p.relative_to(REPO_ROOT)) if p.is_relative_to(REPO_ROOT) else str(p)
    if overrides.get("dataset", MEASURES_V2) != MEASURES_V2:  # the transfer set's dataset keys (X3)
        ov = dict(overrides)
        tr = transfer_overrides(ov.pop("dataset"), ov.pop("version", None), ov.pop("fold", None))
        clash = [k for k in ("input_names", "deglitch", "deglitch_window", "deglitch_max_step_k") if k in ov]
        if clash:
            raise ValueError(f"a transfer spec takes {clash} from its transfer set, not from overrides")
        return GRUSpec.from_config(cfg, config_path=rel, **tr, **ov)
    return GRUSpec.from_config(cfg, config_path=rel, **overrides)


def train_config(spec: GRUSpec) -> TrainConfig:
    """Trainer settings of the recipe (module docstring, item 4)."""
    return TrainConfig(
        epochs=spec.epochs, lr=spec.lr, weight_decay=spec.weight_decay, optimizer="adam", schedule="constant",
        warmup_epochs=0, grad_clip=spec.grad_clip, ema_decay=None, eval_every=spec.eval_every,
        patience=spec.patience, min_epochs=spec.min_epochs, score_metric="linf_robust_after_burn_in",
        score_target=0, restore_best=True, device=spec.device, num_threads=spec.threads, seed=spec.seed,
        max_batches_per_epoch=spec.max_batches_per_epoch,
        metric_ts_s=TS_S if spec.dataset == MEASURES_V2 else spec.transfer.ts_s)


def build_model(spec: GRUSpec) -> GRUBaseline | RawTCN:
    """The GRU / LSTM / TCN of the spec (seed torch before calling: weights come from the global RNG)."""
    if spec.dataset != MEASURES_V2:                      # the specification (module docstring X3)
        return build_transfer_model(spec)
    if tuple(spec.input_names) != tuple(PHI_NAMES):
        raise ValueError(f"the recipe's inputs are features.PHI_NAMES (the phi SFAN sees), got {spec.input_names}")
    if spec.arch == "tcn":                               # the specification (levels / kernel: the plan's, module constants)
        return RawTCN(spec.input_names, spec.init, channels=spec.hidden, levels=TCN_LEVELS, kernel=TCN_KERNEL,
                      n_targets=len(TARGET_COLUMNS))
    if spec.arch == "gru":                               # the step-16 call, unchanged
        return GRUBaseline(spec.input_names, spec.hidden, len(TARGET_COLUMNS), spec.init)
    return GRUBaseline(spec.input_names, spec.hidden, len(TARGET_COLUMNS), spec.init, arch=spec.arch)


def check_param_count(spec: GRUSpec, counts: Mapping[str, int]) -> None:
    """The recipe's recurrent-plus-head count at its frozen width: GRU 24,987 at hidden 83, LSTM
    24,996 at hidden 71; other widths (the searches) are not checked against a fixed number. A transfer
    spec is checked against the formulas at its input width and output count (``transfer_param_counts``)."""
    if spec.dataset != MEASURES_V2:
        want = transfer_param_counts(spec)
        got = {"base": counts["total"] if spec.arch == "tcn" else counts["recurrent_head"], "start_map": counts["h0_map"]}
        if got != {k: want[k] for k in ("base", "start_map")} or (
                spec.arch == "tcn" and counts["receptive_field_steps"] != TCN_RECEPTIVE_FIELD):
            raise AssertionError(f"{spec.arch} {spec.init} on {spec.transfer.tag}: counts {got}, the formulas {want}")
        return
    if spec.arch == "gru" and counts["recurrent_head"] != GRU_PARAMS and spec.hidden == 83:
        raise AssertionError(f"GRU + head has {counts['recurrent_head']} parameters, the recipe {GRU_PARAMS}")
    if spec.arch == "lstm" and counts["recurrent_head"] != LSTM_PARAMS and spec.hidden == LSTM_HIDDEN:
        raise AssertionError(f"LSTM + head has {counts['recurrent_head']} parameters, plan §37.2 A {LSTM_PARAMS}")
    if spec.arch == "tcn":                               # 25,627 (cold) / 25,951 (oracle), 8,191 steps
        want = TCN_PARAMS_ORACLE if spec.init == "oracle" else TCN_PARAMS_COLD
        if (counts["total"], counts["h0_map"], counts["receptive_field_steps"]) != (want, 0, TCN_RECEPTIVE_FIELD):
            raise AssertionError(f"TCN {spec.init}: {counts['total']} parameters (start map {counts['h0_map']}), "
                                 f"receptive field {counts['receptive_field_steps']}; plan §37.2 B {want}, 0, "
                                 f"{TCN_RECEPTIVE_FIELD}")


# ----------------------------------------------------------------------------------------------
# data: phi (physical scaling), standardised targets, the t = 0 start features
# ----------------------------------------------------------------------------------------------
def target_standardisation(stats: ScalingStats, targets: Sequence[str] = TARGET_COLUMNS
                           ) -> tuple[np.ndarray, np.ndarray]:
    """(mean [O], std [O]) of the targets over the fold's training profiles (``ScalingStats.targets``)."""
    missing = [t for t in targets if t not in stats.targets]
    if missing:
        raise KeyError(f"stats of fold {stats.fold!r} carry no target statistics for {missing}")
    mean = np.array([float(stats.targets[t]["mean"]) for t in targets], dtype=np.float64)
    std = np.array([float(stats.targets[t]["std"]) for t in targets], dtype=np.float64)
    if not (np.isfinite(mean).all() and np.isfinite(std).all() and (std > 0).all()):
        raise ValueError(f"degenerate target statistics: mean {mean}, std {std}")
    return mean, std


def init_features(phi: np.ndarray, y_std: np.ndarray) -> np.ndarray:
    """Start features [O + F] = [y~(0), phi(0)]: the t = 0 sample only (the lsq information set)."""
    return np.concatenate([np.asarray(y_std[0], dtype=np.float32), np.asarray(phi[0], dtype=np.float32)])


@dataclass(frozen=True)
class GRUInputs:
    """One session for the GRU: phi [T, F] (physical scaling), targets in degC and standardised [T, O], start [O+F]."""

    pid: int
    phi: np.ndarray
    y: np.ndarray
    y_std: np.ndarray
    init: np.ndarray

    def arrays(self) -> ProfileArrays:
        """Validation / prediction container of ``train.loop.fit``: x = phi, y in degC, extra = the start features."""
        return ProfileArrays(self.pid, self.phi, self.y.astype(np.float64), {"init": self.init})


def gru_inputs(raw: np.ndarray, pid: int, mean: np.ndarray, std: np.ndarray,
               phys: ScalingStats | None = None) -> GRUInputs:
    """``prepare_profile`` of an (already de-glitched) profile with the physical-limit scaling of every SFAN run, the
    targets standardised with the fold's (mean, std) and the t = 0 start features."""
    inp = prepare_profile(raw, pid, phys if phys is not None else physical_scaling_stats())
    y = np.asarray(inp.y, dtype=np.float64)
    y_std = ((y - mean) / std).astype(np.float32)
    return GRUInputs(int(pid), inp.phi, inp.y, y_std, init_features(inp.phi, y_std))


class SessionBatches:
    """``batches(epoch)`` of ``train.loop.fit``: 8-session lanes (``make_lanes``, order shuffled per epoch), each
    right-padded once (cached: no augmentation) and cut into ``tbptt``-step ``SeqBatch`` chunks (``first``: t = 0)."""

    def __init__(self, inputs: Mapping[int, GRUInputs], batch_size: int = 8, tbptt: int = 512, seed: int = 0) -> None:
        self.inputs, self.batch_size, self.tbptt, self.seed = dict(inputs), int(batch_size), int(tbptt), int(seed)
        self.lengths = {int(p): int(it.phi.shape[0]) for p, it in self.inputs.items()}
        self._cache: dict[tuple[int, ...], SeqBatch] = {}

    def lanes(self, epoch: int) -> list[tuple[int, ...]]:
        """The epoch's session groups (SFAN's seed convention ``seed * 100_003 + epoch``)."""
        return make_lanes(self.lengths, self.batch_size, shuffle=True, seed=self.seed * 100_003 + int(epoch))

    def batch(self, ids: tuple[int, ...]) -> SeqBatch:
        """The padded batch of one session group (x = phi, y = standardised targets, init = start features)."""
        if ids not in self._cache:
            its = [self.inputs[p] for p in ids]
            x, y, mask, lengths = pad_profiles([it.phi for it in its], [it.y_std for it in its])
            self._cache[ids] = SeqBatch(x, y, mask, ids, lengths, np.stack([it.init for it in its]))
        return self._cache[ids]

    def n_chunks(self) -> int:
        """Optimiser steps per epoch."""
        return int(sum(-(-max(self.lengths[p] for p in ids) // self.tbptt) for ids in self.lanes(0)))

    def __call__(self, epoch: int) -> Iterator[SeqBatch]:
        for ids in self.lanes(epoch):
            yield from tbptt_chunks(self.batch(ids), self.tbptt)


def tbptt_step(model: GRUBaseline, batch: SeqBatch, carry: Tensor | None) -> tuple[Tensor, Tensor]:
    """``step_fn`` of ``fit``: start state at a batch's first chunk (oracle map / zeros), else the carried state
    detached; loss = mean squared standardised error over the real samples x targets of the chunk."""
    h = model.initial_state(batch.init) if (batch.first or carry is None) else carry.detach()
    out, h_new = model.step(batch.x, h)
    w = batch.mask.to(out.dtype).unsqueeze(-1)
    loss = (((out - batch.y) ** 2) * w).sum() / (w.sum() * out.shape[-1]).clamp_min(1.0)
    return loss, h_new


class WholeSessionBatches(SessionBatches):
    """``batches(epoch)`` of ``train.loop.fit`` for the TCN (module docstring T3): the GRU's 8-session
    lanes (``SessionBatches.lanes``), each yielded WHOLE (right-padded once, ``first`` True): one optimiser step per
    lane."""

    def __init__(self, inputs: Mapping[int, GRUInputs], batch_size: int = 8, seed: int = 0) -> None:
        super().__init__(inputs, batch_size, tbptt=1, seed=seed)
        self.tbptt = None                                    # no truncation

    def n_chunks(self) -> int:
        """Optimiser steps per epoch (= lanes)."""
        return len(self.lanes(0))

    def __call__(self, epoch: int) -> Iterator[SeqBatch]:
        for ids in self.lanes(epoch):
            yield self.batch(ids)


def whole_session_step(model: RawTCN, batch: SeqBatch, carry: Any = None) -> tuple[Tensor, None]:
    """``step_fn`` of ``fit`` for the TCN: one forward pass over the whole padded lane from its t = 0 information
    (``initial_state``: the oracle's constant channels); loss = mean squared standardised error over the real samples x
    targets (``tbptt_step``'s formula); nothing is carried."""
    out, _ = model(batch.x, model.initial_state(batch.init))
    w = batch.mask.to(out.dtype).unsqueeze(-1)
    loss = (((out - batch.y) ** 2) * w).sum() / (w.sum() * out.shape[-1]).clamp_min(1.0)
    return loss, None


def make_predictor(mean: np.ndarray, std: np.ndarray) -> Callable[[nn.Module, ProfileArrays], np.ndarray]:
    """Full-session prediction [T, O] in degC from the session's own start (model device; no gradient)."""
    mu = np.asarray(mean, dtype=np.float64)
    sd = np.asarray(std, dtype=np.float64)

    @torch.no_grad()
    def predict(model: nn.Module, prof: ProfileArrays) -> np.ndarray:
        dev = next(model.parameters()).device
        x = torch.as_tensor(np.asarray(prof.x, dtype=np.float32), device=dev)[None]
        init = torch.as_tensor(np.asarray(prof.extra["init"], dtype=np.float32), device=dev)[None]
        out, _ = model(x, model.initial_state(init))
        return out[0].detach().cpu().numpy().astype(np.float64) * sd + mu

    return predict


def make_selection_fn(mean: np.ndarray, std: np.ndarray) -> Callable[..., tuple[float, dict[str, float]]]:
    """Validation hook for ``sfan_runner.selection_evaluator`` (signature of ``loop.evaluate_profiles``): score =
    pooled MSE of the standardised targets over every validation sample and target (+inf when a prediction or a
    target is non-finite, or no sample was scored); info = the pm means of ``loop.evaluate_profiles`` (``val_mse``,
    ``val_linf``, ``val_linf_robust_after_burn_in``; NaN on a failure) + ``val_mse4_std`` and ``val_mse4_k2``."""
    sd = np.asarray(std, dtype=np.float64)

    def evaluate(model: nn.Module, predict_profile: Callable, profiles: Sequence[ProfileArrays], cfg: TrainConfig,
                 warn_state: dict[str, Any] | None = None) -> tuple[float, dict[str, float]]:
        was_training = model.training
        model.eval()
        se_std = se_k = 0.0
        n, failed = 0, 0
        per: list[dict[str, Any]] = []
        with torch.no_grad():
            for p in profiles:
                yhat = np.asarray(predict_profile(model, p), dtype=np.float64)
                if yhat.shape != p.y.shape or not (np.isfinite(yhat).all() and np.isfinite(p.y).all()):
                    failed += 1
                    continue
                e = yhat - p.y
                se_std += float(((e / sd) ** 2).sum())
                se_k += float((e ** 2).sum())
                n += int(e.size)
                per.append(profile_metrics(p.y[:, cfg.score_target], yhat[:, cfg.score_target], ts=cfg.metric_ts_s))
        model.train(was_training)
        score = math.inf if (failed or n == 0) else se_std / n
        info: dict[str, float] = {k: (math.nan if failed else nanmean_finite(m[k] for m in per))
                                  for k in ("mse", "linf", "linf_robust_after_burn_in")}
        info = {f"val_{k}": v for k, v in info.items()}
        info["val_mse4_std"] = score
        info["val_mse4_k2"] = math.inf if (failed or n == 0) else se_k / n
        if failed:
            info["val_n_failed_profiles"] = failed
        return score, info

    return evaluate


def _truncate(x: np.ndarray, n: int | None) -> np.ndarray:
    return x if n is None else x[:n]


def eval_profiles_of(spec: GRUSpec, data: FoldData) -> list[EvalProfile]:
    """Held-out sessions to evaluate (all of the fold's test / val / hpo; restricted / truncated for smoke tests)."""
    evs = [p for p in data.evals if spec.eval_ids is None or p.pid in spec.eval_ids]
    if spec.truncate is not None:
        evs = [replace(p, y=p.y[:spec.truncate],
                       peaks_mask=None if p.peaks_mask is None else p.peaks_mask[:spec.truncate],
                       valid=None if p.valid is None else p.valid[:spec.truncate]) for p in evs]
    return evs


def check_roles(train_ids: Sequence[int], val_ids: Sequence[int], data: FoldData) -> None:
    """No training or validation session is a test session; no validation session is trained on."""
    test = set(int(p) for p in data.fold.test)
    if test & set(int(p) for p in train_ids):
        raise AssertionError(f"test sessions in the training set: {sorted(test & set(train_ids))}")
    if test & set(int(p) for p in val_ids):
        raise AssertionError(f"test sessions in the validation set: {sorted(test & set(val_ids))}")
    if set(int(p) for p in val_ids) & set(int(p) for p in train_ids):
        raise AssertionError(f"validation sessions in the training set: {sorted(set(val_ids) & set(train_ids))}")


# ----------------------------------------------------------------------------------------------
# the step-12 transfer datasets (module docstring X1-X4)
# ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class TransferSet:
    """One step-12 transfer set: the dataset (``thermal.data.external``), its version, fold, outputs and S1 sensors."""

    tag: str                                 # the run-name slot: rwthA | rwthS1 | hust4
    dataset: str                             # rwth | hust
    version: str                             # A | S1 | hust4
    fold: str                                # paper | released
    outputs: tuple[str, ...]                 # row 0 = rotor
    sensors: tuple[str, ...] = ()            # S1: the measured stator end-winding temperature

    @property
    def spec(self):
        """``external.DatasetSpec`` of the dataset."""
        from thermal.data import external

        return external.dataset_spec(self.dataset)

    @property
    def input_names(self) -> tuple[str, ...]:
        """phi channels in input order: the dataset's phi, then the S1 sensor channels (by column name)."""
        return tuple(self.spec.phi_names) + tuple(self.sensors)

    @property
    def ts_s(self) -> float:
        return float(self.spec.ts_s)

    @property
    def dg(self) -> DeglitchSpec:
        """The step-12 de-glitch: slew limiter of 2 K per 1-s step on coolant / ambient (``dg-slew2``), the window of
        ``external.load_fold_data``."""
        ds = self.spec
        return DeglitchSpec(ds.deglitch_mode, 5, ds.deglitch_max_step_k)


def _transfer_sets() -> dict[str, TransferSet]:
    from thermal.data import external

    rw = external.DATASETS["rwth"].output_sets["rwth"]
    h4 = external.DATASETS["hust"].output_sets["hust4"]
    return {"rwthA": TransferSet("rwthA", "rwth", "A", "paper", tuple(rw)),
            "rwthS1": TransferSet("rwthS1", "rwth", "S1", "paper", tuple(rw), ("stator",)),
            "hust4": TransferSet("hust4", "hust", "hust4", "released", tuple(h4))}


#: The transfer sets (RWTH ``paper`` versions A and S1, HUST ``released`` hust4).
TRANSFER_SETS: dict[str, TransferSet] = _transfer_sets()
#: dataset -> default version
TRANSFER_DEFAULT_VERSION: dict[str, str] = {"rwth": "A", "hust": "hust4"}


def transfer_set(dataset: str, version: str | None = None) -> TransferSet:
    """The transfer set of (dataset, version); version None = the dataset's default (A / hust4)."""
    v = TRANSFER_DEFAULT_VERSION.get(dataset) if version is None else str(version)
    for t in TRANSFER_SETS.values():
        if t.dataset == dataset and t.version == v:
            return t
    raise ValueError(f"no transfer set {dataset!r} / {version!r} (plan §37.5: "
                     f"{sorted((t.dataset, t.version) for t in TRANSFER_SETS.values())})")


def transfer_overrides(dataset: str, version: str | None = None, fold: str | None = None) -> dict[str, Any]:
    """Spec keys a transfer set fixes (module docstring X3): dataset, version, fold (a different fold is refused), the
    input names and the step-12 de-glitch."""
    t = transfer_set(dataset, version)
    if fold is not None and fold != t.fold:
        raise ValueError(f"transfer set {t.tag} is fold {t.fold!r} (plan §37.5), got fold {fold!r}")
    dg = t.dg
    return {"dataset": t.dataset, "version": t.version, "fold": t.fold, "input_names": t.input_names,
            "deglitch": dg.mode, "deglitch_window": dg.window, "deglitch_max_step_k": dg.max_step_k}


def check_transfer_spec(spec: GRUSpec) -> TransferSet:
    """A transfer spec carries its set's fold, inputs and de-glitch (``ValueError`` otherwise)."""
    t = spec.transfer
    if t is None:
        raise ValueError("not a transfer spec (dataset measures_v2)")
    want = transfer_overrides(t.dataset, t.version)
    got = {k: (tuple(getattr(spec, k)) if k == "input_names" else getattr(spec, k)) for k in want}
    bad = {k: (got[k], v) for k, v in want.items() if got[k] != v}
    if bad:
        raise ValueError(f"transfer spec {t.tag} differs from its set: {bad}")
    return t


def load_transfer_data(t: TransferSet) -> FoldData:
    """``external.load_fold_data`` of the set (the de-glitched profiles, physical stats, the held-out
    ``EvalProfile`` list of test / val / hpo for the set's outputs)."""
    from thermal.data import external

    return external.load_fold_data(t.dataset, t.fold, t.outputs, t.dg)


def transfer_target_stats(data: FoldData, t: TransferSet) -> tuple[np.ndarray, np.ndarray]:
    """(mean [O], std [O], ddof 0) of the set's outputs over every row of the fold's training sessions (X2)."""
    cols = [t.spec.col(c) for c in t.outputs]
    y = np.concatenate([np.asarray(data.raw[p], dtype=np.float32)[:, cols].astype(np.float64)
                        for p in sorted(int(q) for q in data.fold.train)])
    mean, std = y.mean(axis=0), y.std(axis=0)
    if not (np.isfinite(mean).all() and np.isfinite(std).all() and (std > 0).all()):
        raise ValueError(f"degenerate target statistics: mean {mean}, std {std}")
    return mean, std


def transfer_inputs(raw: np.ndarray, pid: int, t: TransferSet, mean: np.ndarray, std: np.ndarray) -> GRUInputs:
    """``external.prepare_inputs`` of an (already de-glitched) profile of the set (phi + S1 sensor channels, the
    outputs), the outputs standardised with (mean, std) and the t = 0 start features [y~(0), phi(0)]."""
    from thermal.data import external

    ds = t.spec
    inp = external.prepare_inputs(raw, pid, ds, t.outputs, external.scaling_stats(ds), t.sensors,
                                  external.SENSOR_SCALE_C, external.SLEW_K_PER_STEP)
    y = np.asarray(inp.y, dtype=np.float64)
    y_std = ((y - mean) / std).astype(np.float32)
    return GRUInputs(int(pid), inp.phi, inp.y, y_std, init_features(inp.phi, y_std))


def transfer_param_counts(spec: GRUSpec) -> dict[str, int]:
    """{'base' (recurrent + head, or the whole TCN), 'start_map', 'effective', 'n_inputs', 'n_outputs'} of a transfer
    spec by the formulas (module docstring X3)."""
    t = spec.transfer
    F, O, H = len(t.input_names), len(t.outputs), int(spec.hidden)
    if spec.arch == "tcn":
        base = tcn_param_formula(F + (O if spec.init == "oracle" else 0), H, TCN_LEVELS, TCN_KERNEL, O)
        start = 0
    elif spec.arch == "gru":
        base, start = gru_param_formula(F, H, O), ((O + F + 1) * H if spec.init == "oracle" else 0)
    elif spec.arch == "lstm":
        base, start = lstm_param_formula(F, H, O), ((O + F + 1) * 2 * H if spec.init == "oracle" else 0)
    else:
        raise ValueError(f"unknown arch {spec.arch!r}")
    return {"base": int(base), "start_map": int(start), "effective": int(base + start), "n_inputs": F,
            "n_outputs": O}


def build_transfer_model(spec: GRUSpec) -> GRUBaseline | RawTCN:
    """The GRU / LSTM / TCN of a transfer spec at its input width and output count (seed torch before calling)."""
    t = check_transfer_spec(spec)
    names, O = tuple(spec.input_names), len(t.outputs)
    if spec.arch == "tcn":
        return RawTCN(names, spec.init, channels=spec.hidden, levels=TCN_LEVELS, kernel=TCN_KERNEL, n_targets=O,
                      n_phi=len(names))
    if spec.arch == "gru":
        return GRUBaseline(names, spec.hidden, O, spec.init, n_inputs=len(names))
    return GRUBaseline(names, spec.hidden, O, spec.init, arch=spec.arch, n_inputs=len(names))


def transfer_meta(spec: GRUSpec, t: TransferSet, mean: np.ndarray, std: np.ndarray, val_ids: Sequence[int]
                  ) -> dict[str, Any]:
    """metrics.json keys of a transfer run (replacing the Paderborn texts)."""
    pc = transfer_param_counts(spec)
    return {
        "dataset": t.dataset, "version": t.version, "transfer": t.tag, "fold": t.fold, "outputs": list(t.outputs),
        "ts_s": t.ts_s, "sensors": list(t.sensors),
        "scaling": f"phi: physical limits of {t.dataset} (external.DATASETS['{t.dataset}'].phi_scale)"
                   + (f"; S1 sensor channel(s) {list(t.sensors)}: slew 2 K/step, / 180 degC" if t.sensors else "")
                   + "; targets: (y - mean) / std (ddof 0) over every row of the fold's training sessions",
        "target_mean": dict(zip(t.outputs, mean.tolist())), "target_std": dict(zip(t.outputs, std.tolist())),
        "oracle_rule": None if spec.init != "oracle" else (
            "the measured outputs at t = 0 standardised as constant input channels (no start map)" if spec.arch == "tcn"
            else f"linear map of y(0) standardised ({len(t.outputs)}) and phi(0) ({len(t.input_names)}) to the "
                 + ("start state" if spec.arch == "gru" else "[h0; c0]") + " (trained)"),
        "expected_counts": pc, "val_ids": list(val_ids),
        "recipe": f"{spec.config_path} (transferred from Paderborn, not retuned; plan §37.5)",
        "plan": "§37.5 (" + {"gru": "GRU", "lstm": "LSTM", "tcn": "raw-input TCN"}[spec.arch]
                + f" on the step-12 transfer set {t.tag})"}


# ----------------------------------------------------------------------------------------------
# one run
# ----------------------------------------------------------------------------------------------
def is_done(spec: GRUSpec, runs_root: Path | str = RUNS_DIR) -> bool:
    """True when the run folder holds a done.json that does not record a failed run (``logging.run_complete``)."""
    return run_complete(Path(runs_root) / spec.primary_name)


def _fit_or_fail(primary: RunDir, spec: GRUSpec, t_start: float, log: Callable[[str], Any], *args: Any,
                 **kwargs: Any) -> FitResult:
    """``loop.fit``; on ``NonFiniteLossError`` the failed done.json of ``sfan_runner.fit_or_fail``, then re-raise."""
    try:
        return fit(*args, **kwargs)
    except NonFiniteLossError as exc:
        done = {"primary": spec.primary_name, "status": "failed", "phase": "train", "error": str(exc),
                "epoch": exc.epoch, "batch": exc.batch, "n_consecutive_nonfinite": exc.consecutive,
                "n_nonfinite_loss": exc.total, "wall_s": time.perf_counter() - t_start}
        primary.file("done.json").write_text(json.dumps(done, indent=1) + "\n", encoding="utf-8")
        log(f"[{spec.primary_name}] FAILED (train): {exc}")
        raise


def run_gru(spec: GRUSpec, runs_root: Path | str = RUNS_DIR, data: FoldData | None = None,
            log: Callable[[str], Any] = print, model_cfg: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Train + evaluate one spec; writes the run folder; returns {init: metrics.json content, '_done': done.json}."""
    if spec.init not in ("oracle", "cold"):
        raise ValueError(f"unknown init {spec.init!r} (oracle|cold)")
    t_start = time.perf_counter()
    torch.set_num_threads(int(spec.threads))
    tset = spec.transfer                                 # None on measures_v2 (every Paderborn run)
    if tset is None:
        data = data or load_fold_data(spec.fold, spec.dg)
    else:
        check_transfer_spec(spec)
        data = data or load_transfer_data(tset)
        if data.fold.name != tset.fold or tuple(data.extra.get("outputs") or ()) != tset.outputs:
            raise ValueError(f"fold data {data.fold.name} / {data.extra.get('outputs')} is not the transfer set "
                             f"{tset.tag} ({tset.fold} / {tset.outputs})")
    if data.deglitch != spec.dg:
        raise ValueError(f"fold data de-glitch {data.deglitch} differs from the spec's {spec.dg}")
    if tset is None:
        mean, std = target_standardisation(data.stats)
        phys = physical_scaling_stats()
        make_inputs = lambda raw, pid: gru_inputs(raw, pid, mean, std, phys)  # noqa: E731
        targets, ts_s = TARGET_COLUMNS, TS_S
    else:
        mean, std = transfer_target_stats(data, tset)
        make_inputs = lambda raw, pid: transfer_inputs(raw, pid, tset, mean, std)  # noqa: E731
        targets, ts_s = tset.outputs, tset.ts_s

    train_ids = tuple(int(p) for p in (spec.train_ids if spec.train_ids is not None else data.fold.train))
    evals = eval_profiles_of(spec, data)
    eval_inputs = {p.pid: make_inputs(_truncate(data.raw[p.pid], spec.truncate), p.pid) for p in evals}
    val_ids = [int(p) for p in data.fold.val if p in eval_inputs]
    check_roles(train_ids, val_ids, data)
    train_inputs = {p: make_inputs(_truncate(data.raw[p], spec.truncate), p) for p in train_ids}
    val_profiles = [eval_inputs[p].arrays() for p in val_ids]
    tcn = spec.arch == "tcn"                             # whole-session passes in place of TBPTT
    batches = WholeSessionBatches(train_inputs, spec.batch_size, spec.seed) if tcn else \
        SessionBatches(train_inputs, spec.batch_size, spec.tbptt, spec.seed)

    seed_everything(spec.seed)
    torch.manual_seed(spec.seed)                         # seed immediately before construction
    model = build_model(spec)
    counts = model.param_count()
    check_param_count(spec, counts)
    predict = make_predictor(mean, std)

    primary = RunDir(spec.primary_name, runs_root)
    if primary.file("done.json").exists():               # a stale marker of an earlier attempt (the CLI refuses)
        primary.file("done.json").unlink()
    tcfg = train_config(spec)
    if tcn:
        log(f"[{spec.primary_name}] params {counts['total']} (TCN + head, {model.n_inputs} inputs; no start map), "
            f"receptive field {counts['receptive_field_steps']} steps, train sessions {len(train_ids)}, val {val_ids}, "
            f"{batches.n_chunks()} whole-session batches/epoch, epochs <= {spec.epochs}, device {spec.device}")
    else:
        log(f"[{spec.primary_name}] params {counts['recurrent_head']} ({spec.arch.upper()} + head) + "
            f"{counts['h0_map']} (start map), "
            f"train sessions {len(train_ids)}, val {val_ids}, {batches.n_chunks()} chunks/epoch, "
            f"epochs <= {spec.epochs}, device {spec.device}")
    with selection_evaluator(make_selection_fn(mean, std)):
        res = _fit_or_fail(primary, spec, t_start, log, model, batches, whole_session_step if tcn else tbptt_step,
                           predict, val_profiles, tcfg, run=primary)
    log(f"[{spec.primary_name}] best epoch {res.best_epoch} val score {res.best_score:.4f} after {res.epochs_run} "
        f"epochs ({res.train_time_s:.0f} s)" + (f"; {res.n_nonfinite_loss} non-finite loss step(s) skipped"
                                                 if res.n_nonfinite_loss else ""))
    model.cpu()                                          # evaluation on the CPU (no-op on CPU)
    model.eval()
    t1 = time.perf_counter()
    preds = {p.pid: predict(model, eval_inputs[p.pid].arrays()) for p in evals}
    predict_s = time.perf_counter() - t1

    name = spec.primary_name
    meta = {
        "run_name": name, "group": name.rsplit("__s", 1)[0], "model": spec.arch, "variant": spec.variant,
        "fold": spec.fold, "seed": spec.seed, "init": spec.init, "init_train": spec.init, "init_arg": spec.init,
        "oracle_rule": (("linear map of y(0) standardised and phi(0) (trained)" if spec.arch == "gru" else
                         "linear map of y(0) standardised and phi(0) to [h0; c0] (trained)")
                        if spec.init == "oracle" else None),
        "deglitch": spec.dg.as_dict(), "scaling": "phi: physical limits (features.PHYSICAL_LIMITS); targets: "
        f"(y - mean) / std of the fold's training profiles (stats_{spec.fold}.json)",
        "target_mean": dict(zip(TARGET_COLUMNS, mean.tolist())), "target_std": dict(zip(TARGET_COLUMNS, std.tolist())),
        "input_names": list(spec.input_names), "loss": LOSS_NAME, "selection": SELECTION, "val_ids": val_ids,
        "n_params": int(counts["total"] if tcn else counts["recurrent_head"]), "n_params_h0_map": int(counts["h0_map"]),
        "n_params_total": int(counts["total"]), "param_counts": counts, "n_state": int(model.state_size),
        "tbptt": spec.tbptt, "batch_sessions": spec.batch_size, "chunks_per_epoch": batches.n_chunks(),
        "train_ids": list(train_ids), "device": spec.device, "train_time_s": res.train_time_s,
        "predict_time_s": predict_s, "best_epoch": res.best_epoch, "best_val_score": res.best_score,
        "epochs_run": res.epochs_run, "stopped_early": res.stopped_early, "n_nonfinite_loss": res.n_nonfinite_loss,
        "weights": "best validation epoch" if res.best_epoch >= 0 else "final epoch (no finite validation score)",
        "epoch_time_s_median": float(np.median([h["epoch_time_s"] for h in res.history])) if res.history else None,
        "primary_run": name, "plan": "§36.14 B (E1)" if spec.arch == "gru" else "§37.2 A (LSTM, E1's sibling)",
    }
    if tcn:                                              # the specification (module docstring T5)
        meta.update({
            "arch": "tcn",
            "oracle_rule": ("the four standardised measured temperatures at t = 0 appended as four constant input "
                            "channels (18 inputs; no start map)") if spec.init == "oracle" else None,
            "start_rule": "zero padding before t = 0 (cold class)" if spec.init == "cold" else
            "t = 0 temperatures as constant input channels; zero padding before t = 0 (lsq information class)",
            "n_params": int(counts["total"]), "n_params_h0_map": 0, "n_params_total": int(counts["total"]),
            "param_counts": {k: v for k, v in counts.items() if k != "receptive_field_steps"},
            "n_inputs": int(model.n_inputs), "channels": int(model.channels), "levels": int(model.levels),
            "kernel": int(model.kernel), "dilations": list(model.dilations),
            "receptive_field_steps": int(counts["receptive_field_steps"]),
            "receptive_field_min": float(counts["receptive_field_steps"]) * TS_S / 60.0,
            "training": "whole sessions (one optimiser step per 8-session lane; padded steps masked out of the loss)",
            "prediction": "one full-session forward pass", "plan": "§37.2 B (raw-input TCN at the GRU budget)"})
    if tset is not None:                                 # the specification (module docstring X1-X4)
        meta.update(transfer_meta(spec, tset, mean, std, val_ids))
        if tcn:
            meta["receptive_field_min"] = float(counts["receptive_field_steps"]) * ts_s / 60.0
    config = {"spec": spec.as_dict(), "model_config": dict(model_cfg) if model_cfg is not None else None,
              "train": config_dict(tcfg), "fold": spec.fold, "seed": spec.seed, "deglitch": spec.dg.as_dict(),
              "eval_init": spec.init, "command": " ".join(sys.argv)}
    model_config = {"input_names": list(spec.input_names), "hidden": spec.hidden,
                    "n_targets": len(targets), "init": spec.init, "targets": list(targets)}
    if tcn:                                              # RawTCN(input_names, init, channels, levels, kernel, n_targ.)
        model_config = {"input_names": list(spec.input_names), "channels": int(model.channels),
                        "levels": int(model.levels), "kernel": int(model.kernel), "n_targets": len(targets),
                        "init": spec.init, "targets": list(targets), "n_inputs": int(model.n_inputs),
                        "receptive_field_steps": int(model.receptive_field)}
    if tset is not None:                                 # the constructor's width keyword
        model_config.update({"dataset": tset.dataset, "version": tset.version, "transfer": tset.tag,
                             "n_phi": len(spec.input_names)})
    torch.save({"state_dict": model.state_dict(), "arch": spec.arch, "init": spec.init,
                "config": model_config,
                "target_mean": mean.tolist(), "target_std": std.tolist(), "input_scaling": "physical"},
               primary.file("model.pt"))
    metrics = write_run(primary, meta, config, preds, evals, targets,
                        FOLD_DECIMATE.get(spec.fold) if tset is None else None, ts=ts_s)
    pm = metrics["splits"].get("val", {}).get("pm" if tset is None else targets[0])
    if pm is not None:
        log(f"[{name}] val {'pm' if tset is None else targets[0]} pooled MSE {pm['pooled']['mse']:.3f}")
    done = {"primary": name, "folders": [name], "wall_s": time.perf_counter() - t_start,
            "train_time_s": res.train_time_s, "epochs_run": res.epochs_run}
    primary.file("done.json").write_text(json.dumps(done, indent=1) + "\n", encoding="utf-8")
    return {spec.init: metrics, "_done": done}
