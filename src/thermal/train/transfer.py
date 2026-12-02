"""Step 12 (two-motor transfer): anchors, extra init rules and the published-metric tables.

* **Ridge Foster Hammerstein anchor** (step-1 ``models.baselines`` form, sensor-free) on each dataset: loss channels
  filtered by the eight one-poles of ``TAU_GRID_S`` (15 s ... 100 min, Ts = 1 s, init 'first'), boundary features
  OnePole(T_c) - T_c(t) (and OnePole(T_a) - T_c(t) for HUST), target = rise over coolant for every output, one
  ridge strength per output chosen on the fold's val cycle by the spike-robust L-inf after the 20-min burn-in::

      RWTH  P = [i~^2, |n~|, n~^2, |n~| i~, i~^2 |n~|, i~]                     (6 channels -> 6 x 8 + 8 = 56 features)
      HUST  P = [i_s^2, |n|, n^2, |n| u_s, i_s^2 |n|, P_el, i_d, u_s^2] / limits (step-1 set -> 8 x 8 + 16 = 80)

* **Shipped third-order LPTN** of the HUST paper (``temperature.csv``: rotor_est, active_wind_est, stator_est; oracle
  init at the measured temperatures, explicit Euler at 1 s) scored on every fold's held-out sessions and on all 16
  sessions (split ``all``).
* **All-steady running start** (``sfan_runner.running_start_state(..., steady_corrections=True)``)
  evaluated on finished SFAN runs (folder tag ``oracle-run-steady``), beside the run's own lsq / cold / pm folders.
* **Rescoring** (step 13, ``rescore_run``): a finished SFAN run of an earlier runs folder scored on the current cache,
  on its own held-out sessions found by matching its stored label traces (``match_trace``), as
  ``<variant>-rs-<source folder>`` (``rescore_tag``; legacy untagged ``<variant>-rs`` folders are reported by
  ``legacy_rescore_folders``).
* **Published-style metrics** (``published_rows``): RWTH rotor MAE / RMSE / L-inf over the test cycles
  concatenated and per cycle; HUST per-node MSE / L-inf over the test sessions concatenated, the node mean of the
  MSE and the max of the L-inf (Table V style).

Run folders live under ``reports/runs/step12/<dataset>/`` (git-ignored; the GPU PC returns the same layout).
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from thermal.data import external
from thermal.data.load import REPO_ROOT
from thermal.eval.evaluate import EvalProfile, write_run
from thermal.eval.metrics import FAILED_STATUSES, profile_metrics, status_of, worst_status
from thermal.models.baselines import TAU_GRID_S, onepole_bank
from thermal.models.ridge import RidgeSolution, StreamingRidge
from thermal.train.logging import RunDir, run_complete, run_name

RUNS_ROOT: Path = REPO_ROOT / "reports" / "runs" / "step12"
ALPHAS: tuple[float, ...] = tuple(float(a) for a in np.logspace(-9, 1, 21))
RWTH_RIDGE_CHANNELS: tuple[str, ...] = ("i_s2", "abs_n", "n2", "n_abs_i", "i2_n", "i")
HUST_RIDGE_CHANNELS: tuple[str, ...] = ("i_s2", "abs_n", "n2", "abs_n_u_s", "i_s2_abs_n", "p_el", "i_d", "u_s2")
LPTN_TARGETS: tuple[str, ...] = ("rotor", "active_wind", "stator")
STEADY_TAG: str = "oracle-run-steady"


def runs_root(dataset: str, root: Path | str | None = None) -> Path:
    """``reports/runs/step12/<dataset>`` (or ``<root>/<dataset>``)."""
    return (Path(root) if root is not None else RUNS_ROOT) / dataset


# ----------------------------------------------------------------------------------------------
# ridge Foster anchor
# ----------------------------------------------------------------------------------------------
def ridge_loss_channels(raw: np.ndarray, ds: external.DatasetSpec) -> np.ndarray:
    """Hammerstein loss channels [T, C] (scaled by the dataset's physical limits) of one de-glitched profile."""
    x = external.saturate(raw, ds)
    if ds.name == "rwth":
        I, N = external.RWTH_LIMITS["i_a"], external.RWTH_LIMITS["n_rpm"]
        i, an = x[:, ds.col("i")] / I, np.abs(x[:, ds.col("motor_speed")]) / N
        ch = {"i_s2": i * i, "abs_n": an, "n2": an * an, "n_abs_i": an * i, "i2_n": i * i * an, "i": i}
        return np.stack([ch[c] for c in RWTH_RIDGE_CHANNELS], axis=1)
    from thermal.models.baselines import _loss_channels_from

    return _loss_channels_from(*(x[:, ds.col(c)] for c in ("u_d", "u_q", "i_d", "i_q", "motor_speed")),
                               external.HUST_LIMITS)


def ridge_features(raw: np.ndarray, ds: external.DatasetSpec, taus: Sequence[float] = TAU_GRID_S) -> np.ndarray:
    """[loss channels through every one-pole | OnePole(T_c) - T_c (| OnePole(T_a) - T_c for HUST)]."""
    P = onepole_bank(ridge_loss_channels(raw, ds), taus, ds.ts_s)
    tc = raw[:, ds.col("coolant")].astype(np.float64)
    bcols = [tc] if ds.name == "rwth" else [tc, raw[:, ds.col("ambient")].astype(np.float64)]
    B = onepole_bank(np.stack(bcols, axis=1), taus, ds.ts_s) - tc[:, None]
    return np.concatenate([P, B], axis=1)


class ExternalRidgeFoster:
    """Ridge Foster Hammerstein anchor of a step-12 dataset (module docstring); predict -> [T, n_outputs] degC."""

    def __init__(self, ds: external.DatasetSpec, outputs: Sequence[str], alphas: Sequence[float] = ALPHAS,
                 select_metric: str = "linf_robust_after_burn_in") -> None:
        self.ds, self.outputs, self.alphas, self.select_metric = ds, tuple(outputs), tuple(alphas), select_metric
        self.solution: RidgeSolution | None = None
        self.alpha_per_target: dict[str, float] = {}
        self.selection_curve: dict[str, list[float]] = {}

    def _xy(self, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        X = ridge_features(raw, self.ds)
        Y = raw[:, [self.ds.col(c) for c in self.outputs]].astype(np.float64)
        return X, Y, raw[:, self.ds.col("coolant")].astype(np.float64)[:, None]

    def _ok(self, raw: np.ndarray) -> np.ndarray | None:
        """The scored frames of a profile (``external.scoring_valid``: label_ok, ANDed with input_ok when cached; step
        13 mask mode) or None."""
        return external.scoring_valid(raw, self.ds)

    def fit(self, train_raws: Sequence[np.ndarray], select_raws: Sequence[np.ndarray]) -> "ExternalRidgeFoster":
        """Ridge on the training rows; with a label-validity column only the scored rows (``_ok``) enter the
        regression (the features run through every row; every row with ``loss_frames: all``) and the alpha selection
        scores the scored samples (in both modes)."""
        acc: StreamingRidge | None = None
        for raw in train_raws:
            X, Y, off = self._xy(raw)
            ok = self._ok(raw)
            if ok is not None and self.ds.loss_frames != "all":
                X, Y, off = X[ok], Y[ok], off[ok]
            acc = acc or StreamingRidge(X.shape[1], Y.shape[1])
            acc.add(X, Y - off)
        assert acc is not None, "no training profiles"
        sols = acc.solve(self.alphas)
        sel = [(*self._xy(r), self._ok(r)) for r in select_raws]
        sel = [s for s in sel if s[3] is None or s[3].any()]
        W, b = np.zeros_like(sols[0].W), np.zeros_like(sols[0].b)
        for j, t in enumerate(self.outputs):
            scores = []
            for s in sols:
                ms = [profile_metrics(Y[:, j], X @ s.W[:, j] + s.b[j] + off[:, 0], ts=self.ds.ts_s, valid=ok)
                      for X, Y, off, ok in sel]
                vals = [m[self.select_metric] for m in ms]
                # a failed selection profile (non-finite prediction / target) never helps an alpha: +inf
                scores.append(math.inf if any(status_of(m) in FAILED_STATUSES for m in ms) else
                              float(np.nanmean(vals)))
            if all(math.isinf(x) for x in scores):
                raise FloatingPointError(f"{t}: every ridge alpha has a failed selection profile (non-finite values)")
            best = int(np.nanargmin(scores))
            W[:, j], b[j] = sols[best].W[:, j], sols[best].b[j]
            self.alpha_per_target[t] = sols[best].alpha
            self.selection_curve[t] = scores
        self.solution = RidgeSolution(float("nan"), W, b)
        return self

    def predict(self, raw: np.ndarray) -> np.ndarray:
        if self.solution is None:
            raise RuntimeError("not fitted")
        X, _, off = self._xy(raw)
        return self.solution.predict(X) + off

    @property
    def n_params(self) -> int:
        return 0 if self.solution is None else int(self.solution.W.size + self.solution.b.size)


def run_ridge(dataset: str, fold: str, outputs: Sequence[str] | None = None, root: Path | str | None = None
              ) -> dict[str, Any]:
    """Fit + evaluate the ridge Foster anchor on one fold; writes ``ridge_foster__hammerstein__<fold>__na__dg__s0``."""
    ds = external.dataset_spec(dataset)
    outs = tuple(outputs) if outputs is not None else (external.HUST10 if dataset == "hust" else ds.outputs())
    data = external.load_fold_data(dataset, fold, outs)
    t0 = time.perf_counter()
    anchor = ExternalRidgeFoster(ds, outs).fit([data.raw[p] for p in data.fold.train],
                                               [data.raw[p] for p in data.fold.val])
    fit_s = time.perf_counter() - t0
    preds = {p.pid: anchor.predict(data.raw[p.pid]) for p in data.evals}
    name = run_name(["ridge_foster", "hammerstein", fold, "na", data.deglitch.tag, "s0"])
    meta = {"run_name": name, "group": name.rsplit("__s", 1)[0], "model": "ridge_foster", "variant": "hammerstein",
            "dataset": dataset, "fold": fold, "seed": 0, "init": "n/a (features: one-pole init 'first')",
            "deglitch": data.deglitch.as_dict(), "n_params": anchor.n_params, "train_time_s": fit_s,
            "alpha_per_target": anchor.alpha_per_target, "selection_profiles": list(data.fold.val),
            "selection_metric": anchor.select_metric, "ts_s": ds.ts_s, "targets": list(outs),
            "channels": list(RWTH_RIDGE_CHANNELS if dataset == "rwth" else HUST_RIDGE_CHANNELS),
            "taus_s": list(TAU_GRID_S), **external.eval_note(data)}
    config = {"model": "ridge_foster", "dataset": dataset, "fold": fold, "command": " ".join(sys.argv)}
    return write_run(RunDir(name, runs_root(dataset, root)), meta, config, preds, data.evals, outs, None, ts=ds.ts_s)


# ----------------------------------------------------------------------------------------------
# shipped LPTN (HUST)
# ----------------------------------------------------------------------------------------------
def lptn_evals(fold: str | None) -> tuple[list[EvalProfile], dict[int, np.ndarray]]:
    """EvalProfiles (targets rotor, active_wind, stator) of a fold's held-out sessions (``None``: all 16 sessions as
    split 'all') and the shipped LPTN predictions {session: [T, 3]}."""
    ds = external.dataset_spec("hust")
    profiles = external.load_profiles("hust")
    lptn = external.load_lptn()
    cols = [ds.col(c) for c in LPTN_TARGETS]
    if fold is None:
        roles = [("all", sorted(profiles))]
    else:
        f = external.load_folds("hust")[fold]
        roles = [(s, list(getattr(f, s))) for s in ("test", "val", "hpo") if getattr(f, s)]
    evals = [EvalProfile(int(p), s, profiles[p][:, cols].astype(np.float64), external.start_class_of(profiles[p], ds),
                         None) for s, ids in roles for p in ids]
    return evals, {p.pid: lptn[p.pid] for p in evals}


def run_lptn(fold: str | None, root: Path | str | None = None) -> dict[str, Any]:
    """Score the shipped third-order LPTN; folder ``lptn3_shipped__paper__<fold|all>__oracle__na__s0``."""
    evals, preds = lptn_evals(fold)
    tag = fold if fold is not None else "all"
    name = run_name(["lptn3_shipped", "paper", tag, "oracle", "na", "s0"])
    meta = {"run_name": name, "group": name.rsplit("__s", 1)[0], "model": "lptn3_shipped", "variant": "paper",
            "dataset": "hust", "fold": tag, "seed": 0, "init": "measured temperatures at t = 0 (the paper's LPTN)",
            "n_params": 20, "ts_s": 1.0, "targets": list(LPTN_TARGETS),
            "source": "temperature.csv columns rotor_est, active_wind_est, stator_est (Liu et al. 2024)"}
    config = {"model": "lptn3_shipped", "dataset": "hust", "fold": tag, "command": " ".join(sys.argv)}
    return write_run(RunDir(name, runs_root("hust", root)), meta, config, preds, evals, LPTN_TARGETS, None, ts=1.0)


# ----------------------------------------------------------------------------------------------
# extra init rule on finished SFAN runs
# ----------------------------------------------------------------------------------------------
def evaluate_steady(primary_dir: Path | str, root: Path | str | None = None, force: bool = False) -> dict[str, Any] | None:
    """All-steady running start (``running_start_state(steady_corrections=True)``) for a finished primary run folder;
    writes the sibling folder with tag ``oracle-run-steady``. Returns its metrics (None if skipped)."""
    import torch
    import yaml

    from thermal.models.sfan import SFAN, SFANConfig
    from thermal.train.sfan_runner import RunSpec, predict_running_start, run_context

    pdir = Path(primary_dir)
    if not run_complete(pdir):
        return None
    cfg_all = yaml.safe_load((pdir / "config.yaml").read_text(encoding="utf-8"))
    spec = RunSpec(**{k: (tuple(v) if k in ("train_ids", "eval_ids") and v is not None else v)
                      for k, v in cfg_all["spec"].items()})
    name = spec.run_name(STEADY_TAG)
    out_dir = pdir.parent / name
    if (out_dir / "metrics.json").exists() and not force:
        return None
    ck = torch.load(pdir / "model.pt", map_location="cpu", weights_only=False)
    model = SFAN(SFANConfig.from_dict(ck["config"]))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    ctx = run_context(spec)
    base = json.loads((pdir / "metrics.json").read_text(encoding="utf-8"))
    if base.get("rescore_sessions"):                 # a rescored run (``rescore_run``): its own held-out sessions
        sessions = {k: split for split, keys in base["rescore_sessions"].items() for k in keys}
        evals, by_pid, note = session_evals(spec, ctx, sessions, truncate=False)
        inputs = [by_pid[p.pid] for p in evals]
    else:
        data = external.load_fold_data(spec.dataset, spec.fold, ctx.targets, spec.dg)
        evals = [p for p in data.evals if spec.eval_ids is None or p.pid in spec.eval_ids]
        inputs = [ctx.prepare(data.raw[p.pid], p.pid) for p in evals]
        note = external.eval_note(data)
    t1 = time.perf_counter()
    with torch.no_grad():
        preds = predict_running_start(model, inputs, steady_corrections=True)
    keep = ("model", "variant", "fold", "seed", "dataset", "ts_s", "targets", "n_params", "n_state", "train_time_s",
            "best_epoch", "best_val_score", "epochs_run", "epoch_time_s_median", "primary_run", "deglitch", "loss",
            "loss_frames")                            # the SOURCE run's training frames, never the current contract's
    meta = {"run_name": name, "group": name.rsplit("__s", 1)[0], "init": STEADY_TAG,
            "init_arg": "running_start_state(steady_corrections=True)", "oracle_rule": "all-steady",
            "predict_time_s": time.perf_counter() - t1, **{k: base[k] for k in keep if k in base},
            **{k: base[k] for k in ("rescored_from", "rescore_tag", "rescored_cache_fingerprint", "rescore_matches",
                                    "rescore_unmatched", "rescore_sessions") if k in base}, **note}
    config = {**cfg_all, "eval_init": STEADY_TAG}
    run = RunDir(name, pdir.parent)
    return write_run(run, meta, config, preds, evals, ctx.targets, None, ts=ctx.ts)


RESCORE_SUFFIX: str = "-rs"
MATCH_ANCHOR: int = 8                  # samples per anchor of the label-trace matching
MATCH_TOL_K: float = 0.05              # |old - current| per sample and column (interpolation drift of jittered times)
MATCH_MIN: float = 0.5                 # an old profile maps to a current one when >= this share of its samples match
MATCH_UNIQUE: float = 0.25             # ... and every other current profile matches < this share
MATCH_MAX_OFFSETS: int = 256           # candidate offsets scored per current profile (most anchor support first)


def rescore_tag(runs_dir: Path | str, dataset: str) -> str:
    """The source tag of a rescore: the name of the SOURCE runs folder, from ``runs_dir`` = the folder that holds the
    source run folders (``<runs folder>/<dataset>/``: the runs folder's name; else ``runs_dir``'s own name), made safe
    for the 6-part ``__`` name parser: ``[A-Za-z0-9._-]`` kept, every other character -> ``-``, runs of ``_``
    collapsed to one, leading / trailing ``-`` / ``_`` stripped; empty -> ``src``."""
    import os
    import re

    parent = Path(os.path.abspath(runs_dir))
    raw = parent.parent.name if parent.name == dataset else parent.name
    tag = re.sub(r"_+", "_", re.sub(r"[^A-Za-z0-9._-]", "-", raw)).strip("-_")
    return tag or "src"


def is_rescore_variant(variant: str) -> bool:
    """A variant name written by ``rescore_run``: ``<variant>-rs-<source tag>``, or the legacy ``<variant>-rs``."""
    return variant.endswith(RESCORE_SUFFIX) or f"{RESCORE_SUFFIX}-" in variant


def legacy_rescore_folders(root: Path | str) -> list[str]:
    """Run folders under ``root`` (6-part names) of LEGACY rescores, written before the source tag: the variant part
    ends with exactly ``-rs`` (every init sibling, ``oracle-run-steady`` included). Rescores of two source folders
    collide under that name, and ``collect`` would count them as a group of their own."""
    r = Path(root)
    out = []
    for d in sorted(r.iterdir()) if r.is_dir() else []:
        parts = d.name.split("__")
        if (d.is_dir() and len(parts) == 6 and parts[1].endswith(RESCORE_SUFFIX)
                and f"{RESCORE_SUFFIX}-" not in parts[1]):      # not a tagged one whose source tag ends in -rs
            out.append(d.name)
    return out


def legacy_rescore_warning(names: Sequence[str], what: str = "folder(s)", show: int = 4) -> str:
    """One line about legacy (untagged) rescore folders or variants (``legacy_rescore_folders``)."""
    head = ", ".join(names[:show]) + (", ..." if len(names) > show else "")
    return (f"warning: {len(names)} legacy rescore {what} without a source tag (<variant>{RESCORE_SUFFIX}: {head}); "
            "retire them (move them out of the runs folder) before `collect`, or they count as a group of their own")


def match_trace(y_old: np.ndarray, current: Mapping[int, np.ndarray], anchor: int = MATCH_ANCHOR,
                tol: float = MATCH_TOL_K) -> dict[str, Any]:
    """Find the current profile that contains an old label trace ``y_old`` [L] or [L, C] (the run's target columns):
    anchors of ``anchor`` consecutive samples at 0, L/4, L/2, 3L/4 and L - anchor are searched in every current
    profile (``current`` {pid: [T] or [T, C]}, the same columns in the same order; a sample matches only when every
    column is within ``tol``; float64 comparison, ``sliding_window_view``); each hit implies an offset (current index
    = old index + offset); per current profile the offsets with the most anchor support (at most
    ``MATCH_MAX_OFFSETS``) are scored by the share of the old samples that match over the full overlap. Returns {pid
    (or None), offset, fraction, runner_up (pid), runner_up_fraction, accepted}; accepted when fraction >= MATCH_MIN
    and the runner-up profile scores < MATCH_UNIQUE. Rows deleted in an older cache were interpolated there, and
    jittered native times put the same rows on slightly different grids ('interp' vs 'native'): hence the tolerance
    of a few hundredths of a kelvin, and fractions below 1 are normal."""
    from collections import Counter

    from numpy.lib.stride_tricks import sliding_window_view

    y = np.asarray(y_old, dtype=np.float64)
    y = y.reshape(y.shape[0], -1)
    L = int(y.shape[0])
    pos = sorted({p for p in (0, L // 4, L // 2, 3 * L // 4, L - anchor) if 0 <= p and p + anchor <= L})
    scores: dict[int, tuple[float, int]] = {}
    for pid, r in current.items():
        r = np.asarray(r, dtype=np.float64)
        r = r.reshape(r.shape[0], -1)
        if r.shape[0] < anchor or not pos:
            continue
        if r.shape[1] != y.shape[1]:
            raise ValueError(f"profile {pid}: {r.shape[1]} columns, the old trace has {y.shape[1]}")
        win = sliding_window_view(r, anchor, axis=0)                       # [T - anchor + 1, C, anchor]
        support: Counter[int] = Counter()
        for p0 in pos:
            a = y[p0:p0 + anchor].T                                        # [C, anchor]
            cand = np.flatnonzero(np.all(np.abs(win[:, :, 0] - a[:, 0]) <= tol, axis=1))   # first sample, then all
            if cand.size:
                hit = cand[np.all(np.abs(win[cand] - a) <= tol, axis=(1, 2))]
                support.update(int(c) - p0 for c in hit)
        best = (0, 0)
        for off, _ in support.most_common(MATCH_MAX_OFFSETS):
            lo, hi = max(0, -off), min(L, r.shape[0] - off)
            if hi > lo:
                n = int(np.count_nonzero(np.all(np.abs(y[lo:hi] - r[lo + off:hi + off]) <= tol, axis=1)))
                if n > best[0]:
                    best = (n, off)
        if best[0]:
            scores[int(pid)] = (best[0] / L, best[1])
    ranked = sorted(scores.items(), key=lambda kv: (-kv[1][0], kv[0]))
    if not ranked:
        return {"pid": None, "offset": None, "fraction": 0.0, "runner_up": None, "runner_up_fraction": 0.0,
                "accepted": False}
    (pid, (frac, off)), runner = ranked[0], (ranked[1] if len(ranked) > 1 else (None, (0.0, 0)))
    return {"pid": pid, "offset": off, "fraction": frac, "runner_up": runner[0], "runner_up_fraction": runner[1][0],
            "accepted": bool(frac >= MATCH_MIN and runner[1][0] < MATCH_UNIQUE)}


def session_evals(spec, ctx, sessions: Mapping[str, str], cache: dict[str, Any] | None = None, truncate: bool = True
                  ) -> tuple[list[EvalProfile], dict[int, Any], dict[str, Any]]:
    """The CURRENT profiles of the given sessions ({session key: split}; every piece of a session, from meta.json) as
    ``EvalProfile`` under that split (the scored frames as everywhere; with ``truncate`` cut like ``run_sfan`` to the
    spec's ``truncate``; ``evaluate_steady`` never cuts), their prepared inputs (the spec's de-glitch) and the eval note
    (pieces without a scored frame)."""
    from dataclasses import replace

    from thermal.data.features import deglitch_profile
    from thermal.data.splits import Fold
    from thermal.train.sfan_runner import _truncate

    cache = {} if cache is None else cache
    ds = external.dataset_spec(spec.dataset)
    if "profiles" not in cache:
        cache["profiles"] = external.load_profiles(spec.dataset)
        cache["meta"] = external.load_meta(spec.dataset)["profiles"]
    profiles, mp = cache["profiles"], cache["meta"]
    roles: dict[str, list[int]] = {s: [] for s in ("test", "val", "hpo")}
    for p in sorted(mp, key=int):
        split = sessions.get(mp[p]["session"])
        if split is not None:
            roles[split].append(int(p))
    fold = Fold(spec.fold, (), tuple(roles["val"]), tuple(roles["hpo"]), tuple(roles["test"]))
    skipped: list[int] = []
    evals = external.eval_profiles(fold, profiles, ds, ctx.targets, [s for s in ("test", "val", "hpo") if roles[s]],
                                   skipped)
    n = spec.truncate if truncate else None
    if n is not None:
        evals = [replace(p, y=p.y[:n], peaks_mask=None if p.peaks_mask is None else p.peaks_mask[:n],
                         valid=None if p.valid is None else p.valid[:n]) for p in evals]
    dg = spec.dg
    inputs = {p.pid: ctx.prepare(_truncate(deglitch_profile(profiles[p.pid], dg.mode, dg.max_step_k, dg.window,
                                                            columns=ds.columns), n), p.pid) for p in evals}
    return evals, inputs, ({"eval_skipped_no_valid": skipped} if skipped else {})


def rescore_run(primary_dir: Path | str, current_root: Path | str, force: bool = False, log=print,
                cache: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Score a finished SFAN run of another runs folder (e.g. ``runs_run2``) on the CURRENT processed cache, on the
    run's OWN held-out sessions -- no current fold and no pid is trusted (a cleaning change re-numbers the pieces and
    re-deals the folds):

    1. every held-out profile of the run (``preds.npz``, splits test / val / hpo; ``y`` = its stored raw labels) is
       located in the current cache by its label traces (``match_trace`` on every stored target the current cache
       has, jointly; the rotor alone if none); unmatched ones (a session unusable now, or changed data) are listed
       under ``rescore_unmatched`` and skipped;
    2. the current session of a matched profile (meta.json) takes the profile's old split, and every current piece of
       that session is evaluated under it (roles are per session; one session with two old splits is an error);
    3. every init of the run's ``spec.eval_inits`` is predicted on them exactly as ``run_sfan`` predicts (per profile,
       the run's de-glitch and ``truncate``; the scored frames from ``label_ok``, and ``input_ok`` when cached), so a
       run rescored on its own cache reproduces its metrics.

    Written under ``current_root`` as ``<arch>__<variant>-rs-<tag>__<old fold>__<init>__<dg>__s<seed>`` with ``tag``
    = the SOURCE runs folder's name (``rescore_tag``: ``runs_run2`` for ``runs_run2/private/<run>``), so rescores of
    two earlier runs folders sit side by side (6-part names: ``collect``, ``diagnose`` and ``evaluate`` treat them as
    runs; the fold name only groups); the primary gets ``model.pt`` and ``done.json``. Meta: ``rescored_from``,
    ``rescore_tag``, ``rescored_cache_fingerprint``, ``rescore_matches`` {old pid: {current, offset, fraction,
    split}}, ``rescore_unmatched``, ``rescore_sessions`` {split: [keys]}, and the source run's ``loss_frames``.
    Returns the metrics per init (None when skipped: not finished, a rescore itself (meta ``rescored_from``; by name
    for a folder without it), written already without ``force`` -- a different source behind the same name is
    reported --, nothing matched). Raises when the run's input mode differs from the current contract
    (``run_context``); ``cache`` (one dict per invocation) keeps the loaded cache and the matches across runs."""
    import hashlib
    import shutil
    from dataclasses import replace

    import torch
    import yaml

    from thermal.models.sfan import SFAN, SFANConfig
    from thermal.train.sfan_runner import RunSpec, predict_inputs, run_context

    pdir = Path(primary_dir)
    if not run_complete(pdir):
        return None
    src = json.loads((pdir / "metrics.json").read_text(encoding="utf-8"))
    cfg_all = yaml.safe_load((pdir / "config.yaml").read_text(encoding="utf-8"))
    spec = RunSpec(**{k: (tuple(v) if k in ("train_ids", "eval_ids") and v is not None else v)
                      for k, v in cfg_all["spec"].items()})
    parts = pdir.name.split("__")
    named = {spec.variant} | ({parts[1]} if len(parts) == 6 else set())
    if src.get("rescored_from") or any(is_rescore_variant(v) for v in named):   # by meta; by name without it
        log(f"[skip] {pdir.name}: a rescored folder itself")
        return None
    src_tag = rescore_tag(pdir.parent, spec.dataset)
    rs = replace(spec, variant=f"{spec.variant}{RESCORE_SUFFIX}-{src_tag}", eval_ids=None, train_ids=None)
    out_root = Path(current_root)
    done_path = out_root / rs.primary_name / "done.json"
    if done_path.exists():
        try:
            prev = json.loads(done_path.read_text(encoding="utf-8")).get("rescored_from")
        except ValueError:
            prev = None
        other = prev is not None and Path(prev).resolve() != pdir.resolve()
        if not force:
            if other:
                log(f"[skip] {pdir.name}: {rs.primary_name} exists, rescored from another source folder with the "
                    f"same tag {src_tag!r}: {prev} (this run: {pdir}); rename one of the two runs folders, or "
                    "--force to overwrite")
            else:
                log(f"[skip] {pdir.name}: {rs.primary_name} exists (--force to redo)")
            return None
        log(f"[overwrite] {rs.primary_name}: rescored from {prev or 'an unknown source'}, now from {pdir}")
    ctx = run_context(spec)                          # raises for another input mode (its phi differs)
    cache = {} if cache is None else cache
    ds = external.dataset_spec(spec.dataset)
    if "profiles" not in cache:
        cache["profiles"] = external.load_profiles(spec.dataset)
        cache["meta"] = external.load_meta(spec.dataset)["profiles"]
    mp = cache["meta"]
    run = load_run(pdir)
    names = tuple(t for t in run["targets"] if t in ds.columns) or ("rotor",)   # every stored target the cache has
    j_old = [run["targets"].index(t) for t in names]
    current = cache.get(("labels", names))
    if current is None:
        jc = [ds.col(t) for t in names]
        current = cache[("labels", names)] = {p: np.asarray(a[:, jc], dtype=np.float64)
                                              for p, a in cache["profiles"].items()}
    matches: dict[str, dict[str, Any]] = {}
    unmatched: list[dict[str, Any]] = []
    sessions: dict[str, str] = {}
    for split in ("test", "val", "hpo"):
        for old_pid, (y, _) in sorted(run["preds"].get(split, {}).items()):
            yo = np.ascontiguousarray(y[:, j_old], dtype=np.float64)
            key = ("match", names, hashlib.sha1(yo.tobytes()).hexdigest())
            m = cache.get(key)
            if m is None:
                m = cache[key] = match_trace(yo, current)
            if not m["accepted"]:
                unmatched.append({"old_pid": int(old_pid), "split": split, "best": m["pid"],
                                  "fraction": round(m["fraction"], 4),
                                  "runner_up_fraction": round(m["runner_up_fraction"], 4)})
                continue
            sess = str(mp[str(m["pid"])]["session"])
            if sessions.setdefault(sess, split) != split:
                raise SystemExit(f"rescore {pdir.name}: session {sess} matches held-out profiles of two splits "
                                 f"({sessions[sess]} and {split}); the run and the current cache disagree")
            matches[str(int(old_pid))] = {"current": int(m["pid"]), "offset": int(m["offset"]),
                                          "fraction": round(m["fraction"], 4), "split": split}
    n_old = len(matches) + len(unmatched)
    if not matches:
        log(f"[skip] {pdir.name}: none of its {n_old} held-out profiles is found in the current cache")
        return None
    fr = [m["fraction"] for m in matches.values()]
    by_split = {s: sorted(k for k, v in sessions.items() if v == s) for s in ("test", "val", "hpo")}
    evals, inputs, note = session_evals(rs, ctx, sessions, cache)
    log(f"[rescore] {pdir.name}: {len(matches)} of {n_old} held-out profiles found (matched share min {min(fr):.3f}, "
        f"median {float(np.median(fr)):.3f}), {len(unmatched)} unmatched; sessions "
        + ", ".join(f"{s} {len(v)}" for s, v in by_split.items()) + f"; {len(evals)} current profiles scored")
    ck = torch.load(pdir / "model.pt", map_location="cpu", weights_only=False)
    model = SFAN(SFANConfig.from_dict(ck["config"]))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    fp_path = Path(ds.processed_path) / "fingerprint.json"
    fp = json.loads(fp_path.read_text(encoding="utf-8")).get("all") if fp_path.exists() else None
    keep = ("model", "fold", "seed", "dataset", "ts_s", "targets", "n_params", "param_counts", "n_state",
            "train_time_s", "best_epoch", "best_val_score", "epochs_run", "stopped_early", "weights",
            "epoch_time_s_median", "deglitch", "loss", "loss_version", "init_train",
            "loss_frames")                            # the SOURCE run's training frames, never the current contract's
    base = {**{k: src[k] for k in keep if k in src}, "variant": rs.variant, "primary_run": rs.primary_name,
            "rescored_from": str(pdir), "rescore_tag": src_tag, "rescored_cache_fingerprint": fp,
            "rescore_matches": matches, "rescore_unmatched": unmatched, "rescore_sessions": by_split, **note}
    results: dict[str, Any] = {}
    primary = RunDir(rs.primary_name, out_root)       # created only now (RunDir makes the folder): skips leave none
    for tag, init_arg in rs.eval_inits:
        t1 = time.perf_counter()
        preds = {p.pid: predict_inputs(model, inputs[p.pid], init=init_arg) for p in evals}
        name = rs.run_name(tag)
        rd = primary if name == primary.name else RunDir(name, out_root)
        meta = {"run_name": name, "group": name.rsplit("__s", 1)[0], "init": tag, "init_arg": init_arg,
                "oracle_rule": init_arg.split("-", 1)[1] if init_arg.startswith("oracle-") else
                ("y0" if init_arg == "oracle" else None), "predict_time_s": time.perf_counter() - t1, **base}
        config = {**cfg_all, "spec": rs.as_dict(), "eval_init": tag, "rescored_from": str(pdir)}
        results[tag] = write_run(rd, meta, config, preds, evals, ctx.targets, ctx.decimate, ts=ctx.ts)
        for f in ("model.pt", "learned_constants.json", "log.csv"):
            if (pdir / f).exists():
                shutil.copyfile(pdir / f, rd.file(f))
    done = {"primary": rs.primary_name, "folders": [rs.run_name(t) for t, _ in rs.eval_inits],
            "rescored_from": str(pdir), "rescore_tag": src_tag, "rescored_cache_fingerprint": fp}
    primary.file("done.json").write_text(json.dumps(done, indent=1) + "\n", encoding="utf-8")
    results["_done"] = done
    return results


# ----------------------------------------------------------------------------------------------
# published-style metrics
# ----------------------------------------------------------------------------------------------
def load_run(run_dir: Path | str) -> dict[str, Any]:
    """metrics.json + predictions {split: {pid: (y, yhat)}} + targets of a run folder."""
    d = Path(run_dir)
    m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
    preds: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]] = {}
    with np.load(d / "preds.npz", allow_pickle=False) as z:
        targets = [str(t) for t in z["targets"]]
        for k in z.files:
            if k == "targets" or not k.endswith("/y"):
                continue
            split, pp, _ = k.split("/")
            preds.setdefault(split, {})[int(pp[1:])] = (z[k].astype(np.float64), z[k[:-1] + "yhat"].astype(np.float64))
    return {"metrics": m, "preds": preds, "targets": targets, "dir": str(d)}


def concat_metrics(pairs: Sequence[tuple[np.ndarray, np.ndarray]], j: int, ts: float = 1.0,
                   burn_in_s: float = 1200.0, valids: Sequence[np.ndarray | None] | None = None) -> dict[str, float]:
    """Published-style metrics of target column ``j`` over the profiles concatenated (MAE, RMSE, MSE, L-inf) plus our
    spike-robust L-inf and the after-burn-in L-inf (max over the profiles). ``valids`` (one bool [T] per pair, step 13
    mask mode): the valid samples only (concatenated; per profile ``profile_metrics(valid=...)``). Trailing keys:
    ``status`` (``metrics.worst_status`` over the profiles), ``n_invalid_target``, ``n_invalid_pred`` (summed) and
    ``n_failed_profiles``; with a failed profile every metric is NaN (the maxima are never taken over the surviving
    profiles, a NaN / inf error never enters a mean)."""
    if valids is not None:
        vs = [np.ones(y.shape[0], dtype=bool) if v is None else np.asarray(v, dtype=bool) for (y, _), v in
              zip(pairs, valids)]
        e = np.concatenate([(yh[:, j] - y[:, j])[v] for (y, yh), v in zip(pairs, vs)])
        if e.size == 0:
            return {k: math.nan for k in ("mae", "rmse", "mse", "linf", "linf_robust", "linf_after_burn_in",
                                          "linf_robust_after_burn_in", "bias")} | {"n": 0} | {
                "status": "no_valid_samples", "n_invalid_target": 0, "n_invalid_pred": 0, "n_failed_profiles": 0}
        per = [profile_metrics(y[:, j], yh[:, j], ts=ts, burn_in_s=burn_in_s, valid=v) for (y, yh), v in
               zip(pairs, vs)]
    else:
        e = np.concatenate([yh[:, j] - y[:, j] for y, yh in pairs])
        per = [profile_metrics(y[:, j], yh[:, j], ts=ts, burn_in_s=burn_in_s) for y, yh in pairs]
    tail = {"status": worst_status(status_of(p) for p in per),
            "n_invalid_target": int(sum(p["n_invalid_target"] for p in per)),
            "n_invalid_pred": int(sum(p["n_invalid_pred"] for p in per)),
            "n_failed_profiles": sum(1 for p in per if status_of(p) in FAILED_STATUSES)}
    if tail["n_failed_profiles"]:
        return {k: math.nan for k in ("mae", "rmse", "mse", "linf", "linf_robust", "linf_after_burn_in",
                                      "linf_robust_after_burn_in", "bias")} | {"n": int(e.size)} | tail
    fin = lambda k: float(np.nanmax([p[k] for p in per])) if any(np.isfinite(p[k]) for p in per) else math.nan  # noqa: E731
    return {"mae": float(np.mean(np.abs(e))), "rmse": float(np.sqrt(np.mean(e * e))), "mse": float(np.mean(e * e)),
            "linf": float(np.max(np.abs(e))), "linf_robust": fin("linf_robust"),
            "linf_after_burn_in": fin("linf_after_burn_in"), "linf_robust_after_burn_in": fin("linf_robust_after_burn_in"),
            "bias": float(np.mean(e)), "n": int(e.size)} | tail


def published_rows(run: Mapping[str, Any], split: str = "test", ts: float = 1.0) -> dict[str, Any]:
    """Per target: concatenated metrics over ``split`` and per profile; plus the node mean of MSE and max L-inf."""
    pairs = run["preds"].get(split, {})
    if not pairs:
        return {}
    ids = sorted(pairs)
    out: dict[str, Any] = {"profiles": ids, "targets": {}}
    for j, t in enumerate(run["targets"]):
        out["targets"][t] = {"concat": concat_metrics([pairs[p] for p in ids], j, ts),
                             "per_profile": {str(p): concat_metrics([pairs[p]], j, ts) for p in ids}}
    tv = out["targets"].values()
    out["node_mean_mse"] = float(np.mean([v["concat"]["mse"] for v in tv]))
    out["node_max_linf"] = float(np.max([v["concat"]["linf"] for v in tv]))
    out["node_mean_mae"] = float(np.mean([v["concat"]["mae"] for v in tv]))
    return out


# ----------------------------------------------------------------------------------------------
# TNN port (step-1 ``models.tnn_ref``, notebook protocol) on a step-12 dataset
# ----------------------------------------------------------------------------------------------
TNN_INPUTS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    # (input channels in order, temperature channels among them) -- the step-1 set where the dataset has it
    "rwth": (("i", "motor_speed", "coolant"), ("coolant",)),
    "hust": (("u_d", "u_q", "i_d", "i_q", "motor_speed", "coolant", "ambient", "i_s", "u_s"), ("coolant", "ambient")),
}


def tnn_inputs_ext(raw: np.ndarray, ds: external.DatasetSpec, scales: Mapping[str, float]) -> np.ndarray:
    """TNN inputs [T, F] (float32): temperatures / 200, every other channel / its training max-abs (saturated raw)."""
    from thermal.models.tnn_ref import TEMP_SCALE

    names, temps = TNN_INPUTS[ds.name]
    x = external.saturate(raw, ds)
    der = {}
    if ds.name == "hust":
        der = {"i_s": np.hypot(x[:, ds.col("i_d")], x[:, ds.col("i_q")]),
               "u_s": np.hypot(x[:, ds.col("u_d")], x[:, ds.col("u_q")])}
    cols = [(der[n] if n in der else x[:, ds.col(n)]) / (TEMP_SCALE if n in temps else scales[n]) for n in names]
    return np.stack(cols, axis=1).astype(np.float32)


#: Parameter updates of the step-1 TNN port on measures_v2 fold C (79 TBPTT chunks x 100 epochs): the budget of the
#: update-matched schedule (report §0.10).
TNN_UPDATES_FOLD_C: int = 7900


def run_tnn(dataset: str, fold: str, outputs: Sequence[str] | None = None, seed: int = 0, init: str = "oracle",
            root: Path | str | None = None, epochs: int | None = None, threads: int = 4,
            update_matched: bool = False) -> dict[str, Any]:
    """Train + evaluate the TNN port on one fold (notebook protocol of ``configs/model/tnn_ref.yaml``: Adam 1e-3,
    100 epochs, lr x0.5 at 75, TBPTT 512, one batch of every training profile, final weights; Ts = 1 s; inputs
    ``TNN_INPUTS``; init ``oracle`` = measured outputs at t = 0, ``cold`` = coolant(0) on every node).

    ``update_matched`` (report §0.10): epochs = round(``TNN_UPDATES_FOLD_C`` / TBPTT chunks per epoch of this fold),
    everything else unchanged (the lr halving stays at epoch 75); run variant ``ref-um`` (``ref-um-<output set>``)."""
    import torch
    import yaml

    from thermal.models.tnn_ref import TEMP_SCALE, TNN, scripted
    from thermal.train.adapters import ProfileArrays, ProfileBatcher
    from thermal.train.loop import TrainConfig, config_dict, fit
    from thermal.train.seed import seed_everything

    ds = external.dataset_spec(dataset)
    outs = tuple(outputs) if outputs is not None else ds.outputs()
    data = external.load_fold_data(dataset, fold, outs)
    mcfg = yaml.safe_load((REPO_ROOT / "configs" / "model" / "tnn_ref.yaml").read_text(encoding="utf-8"))
    tr = {**mcfg["train"], "seed": seed, "metric_ts_s": ds.ts_s, "num_threads": threads}
    if epochs is not None:
        tr["epochs"] = epochs
    tcfg = TrainConfig.from_dict(tr)
    names, temps = TNN_INPUTS[dataset]
    train_ids = list(data.fold.train)
    scales = {}
    for n in names:
        if n in temps:
            continue
        scales[n] = float(max(np.abs(tnn_inputs_ext(data.raw[p], ds, {k: 1.0 for k in names})[:, names.index(n)]).max()
                              for p in train_ids)) or 1.0
    ids_needed = sorted(set(train_ids) | {p.pid for p in data.evals})
    tcols = [ds.col(c) for c in outs]
    xs = {p: tnn_inputs_ext(data.raw[p], ds, scales) for p in ids_needed}
    j_ok = ds.col(external.LABEL_OK) if external.LABEL_OK in ds.columns else None   # step 13 mask mode
    # the loss weight: the scored frames (external.scoring_valid: label_ok, and input_ok with held_inputs) with
    # loss_frames valid; the lane mask only with all (the validation score keeps the scored frames and h0 the first
    # valid label in both modes). ONE flag for y_of and step: a validity column appended iff split off.
    w_ok = j_ok is not None and ds.loss_frames != "all"

    def h0_of(p: int) -> np.ndarray:
        raw = data.raw[p]
        i0 = external.first_valid(raw, ds)            # oracle: the first valid label (row 0 without a mask)
        v = raw[i0, tcols].astype(np.float64) if init == "oracle" else np.full(len(outs), float(raw[0, ds.col("coolant")]))
        return (v / TEMP_SCALE).astype(np.float32)

    def y_of(p: int) -> np.ndarray:                   # mask mode: the scored frames ride along as a last column
        y = data.raw[p][:, tcols] / TEMP_SCALE
        return y if not w_ok else np.concatenate([y, external.scoring_valid(data.raw[p], ds)[:, None].astype(y.dtype)],
                                                 1)

    h0 = {p: h0_of(p) for p in ids_needed}
    batcher = ProfileBatcher([xs[p] for p in train_ids], [y_of(p) for p in train_ids],
                             train_ids, batch_size=None, shuffle=False, seed=seed, inits=[h0[p] for p in train_ids],
                             chunk=int(mcfg.get("tbptt", 512)))
    seed_everything(seed)
    torch.manual_seed(seed)
    model = TNN(len(names), tuple(names.index(t) for t in temps), len(outs), int(mcfg.get("hidden", 16)), ds.ts_s)
    n_par = sum(p.numel() for p in model.parameters())
    model = scripted(model)

    def step(m, batch, carry):
        h = batch.init if batch.first else carry.detach()
        out, h_new = m(batch.x, h)
        w = batch.mask.to(out.dtype)
        y = batch.y
        if w_ok:                                      # mask mode, loss_frames valid: the scored frames weight the loss
            w, y = w * y[..., -1], y[..., :-1]
        return (((out - y) ** 2) * w.unsqueeze(-1)).sum() / w.sum().clamp_min(1.0), h_new

    def predict(m, prof: ProfileArrays) -> np.ndarray:
        dev = next(m.parameters()).device
        out, _ = m(torch.from_numpy(prof.x).unsqueeze(0).to(dev), torch.from_numpy(prof.extra["h0"]).unsqueeze(0).to(dev))
        return out[0].detach().cpu().numpy().astype(np.float64) * TEMP_SCALE

    profs = {p: ProfileArrays(p, xs[p], data.raw[p][:, tcols].astype(np.float64),
                              {"h0": h0[p]} if j_ok is None else {"h0": h0[p],
                                                                  "valid": external.scoring_valid(data.raw[p], ds)})
             for p in ids_needed}
    if update_matched:
        n_chunks = sum(1 for _ in batcher.epoch(0))
        tcfg = TrainConfig.from_dict({**tr, "epochs": int(round(TNN_UPDATES_FOLD_C / n_chunks))})
    tag = "ref-um" if update_matched else "ref"
    variant = tag if dataset == "rwth" else f"{tag}-{external.output_set_of(dataset, outs)}"
    name = run_name(["tnn", variant, fold, init, data.deglitch.tag, f"s{seed}"])
    run = RunDir(name, runs_root(dataset, root))
    torch.set_num_threads(threads)
    res = fit(model, batcher.epoch, step, predict, [profs[p] for p in data.fold.val], tcfg, run=run)
    model.eval()
    t1 = time.perf_counter()
    with torch.no_grad():
        preds = {p.pid: predict(model, profs[p.pid]) for p in data.evals}
    meta = {"run_name": name, "group": name.rsplit("__s", 1)[0], "model": "tnn", "variant": variant, "dataset": dataset,
            "fold": fold, "seed": seed, "init": init, "deglitch": data.deglitch.as_dict(), "n_params": n_par,
            "train_time_s": res.train_time_s, "predict_time_s": time.perf_counter() - t1, "best_epoch": res.best_epoch,
            "epochs_run": res.epochs_run, "weights": "final epoch (notebook protocol)", "ts_s": ds.ts_s,
            "targets": list(outs), "inputs": list(names), "input_scales": scales, **external.eval_note(data),
            "epoch_time_s_median": float(np.median([h["epoch_time_s"] for h in res.history])) if res.history else None}
    if j_ok is not None:                              # step 13 mask mode: the frames of the training signal
        meta["loss_frames"] = ds.loss_frames
    config = {"model": dict(mcfg), "train": config_dict(tcfg), "dataset": dataset, "fold": fold, "seed": seed,
              "command": " ".join(sys.argv)}
    return write_run(run, meta, config, preds, data.evals, outs, None, ts=ds.ts_s)
