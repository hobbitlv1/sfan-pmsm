"""Evaluate full-profile predictions of a model on a fold and write the run artefacts.

Every model (closed-form or trained) ends in ``{profile_id: yhat [T, n_targets] in deg C}``; this module
turns that into per-profile metric rows (``thermal.eval.metrics``), per-split aggregates, and the files of
the run convention (``thermal.train.logging``). Splits evaluated: ``test`` (headline), ``val`` (early
stopping) and ``hpo`` (model selection, profile 58 on fold C); fold B' additionally at 0.25 Hz
(``test@0.25Hz``: non-overlapping 8-sample means of y and yhat, as pfNDM/complexNDM evaluate).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from thermal.data.load import COLUMNS, TARGET_COLUMNS
from thermal.data.splits import Fold
from thermal.data.targets import peak_mask
from thermal.eval.metrics import (
    START_CLASS_THRESHOLD_K,
    aggregate,
    decimate_mean,
    mean_over_targets,
    multi_target_metrics,
    start_class,
)
from thermal.train.logging import RunDir

SPLITS: tuple[str, ...] = ("test", "val", "hpo")
_COL = {c: i for i, c in enumerate(COLUMNS)}


@dataclass(frozen=True)
class EvalProfile:
    """One held-out profile: targets [T, O] in deg C, its split, start class and pm peak mask; ``valid`` [T] bool =
    the scored frames (step 13 ``fault_rows: mask``: label_ok, and input_ok with held_inputs; every metric over the
    valid samples only; None = all)."""

    pid: int
    split: str
    y: np.ndarray
    start_class: str
    peaks_mask: np.ndarray | None
    valid: np.ndarray | None = None


def eval_profiles(
    fold: Fold,
    profiles: Mapping[int, np.ndarray],
    peaks: Mapping[str, Any] | None = None,
    splits: Sequence[str] = SPLITS,
    targets: Sequence[str] = TARGET_COLUMNS,
    threshold_k: float = START_CLASS_THRESHOLD_K,
) -> list[EvalProfile]:
    """Held-out profiles of ``fold`` for the given splits (raw targets; start class from raw t = 0)."""
    out: list[EvalProfile] = []
    tj = [_COL[t] for t in targets]
    for split in splits:
        for pid in getattr(fold, split):
            raw = profiles[pid]
            sc = start_class(float(raw[0, _COL["pm"]]), float(raw[0, _COL["coolant"]]),
                             float(raw[0, _COL["ambient"]]), threshold_k)
            pm_mask = None
            if peaks is not None and str(pid) in peaks["profiles"]:
                pm_mask = peak_mask(raw.shape[0], peaks["profiles"][str(pid)]["mask_intervals"])
            out.append(EvalProfile(int(pid), split, raw[:, tj].astype(np.float64), sc, pm_mask))
    return out


def evaluate_predictions(
    preds: Mapping[int, np.ndarray],
    profs: Sequence[EvalProfile],
    targets: Sequence[str] = TARGET_COLUMNS,
    ts: float = 0.5,
    burn_in_s: float = 1200.0,
    decimate_splits: Mapping[str, int] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Per-profile rows + aggregates ``{split: {target | "mean4": aggregate}}``.

    ``decimate_splits`` (e.g. ``{"test": 8}``) adds a split ``"<split>@<rate>Hz"`` evaluated on block
    means of y and yhat (sample time ``ts * factor``; the burn-in stays in seconds; no peak mask). A profile with
    ``valid`` is scored on its valid samples (``metrics.profile_metrics``; rows gain ``n_valid``); decimation of
    such profiles is not defined. Every row ends with the validity status of ``metrics.classify`` (``status``,
    ``n_invalid_target``, ``n_invalid_pred``); a failed profile (non-finite target / prediction on a scored sample) has
    NaN metrics and every aggregate it enters reports it (``metrics.aggregate``: NaN statistics, ``n_failed_profiles``,
    ``failed_profile_ids``).
    """
    if decimate_splits and any(p.valid is not None for p in profs):
        raise NotImplementedError("decimate_splits with label-validity masks (EvalProfile.valid) is not implemented")
    rows: list[dict[str, Any]] = []
    jobs: list[tuple[str, EvalProfile, int]] = [(p.split, p, 1) for p in profs]
    for split, factor in (decimate_splits or {}).items():
        rate = 1.0 / (ts * factor)
        jobs += [(f"{split}@{rate:g}Hz", p, factor) for p in profs if p.split == split]
    for split, p, factor in jobs:
        yhat = np.asarray(preds[p.pid], dtype=np.float64)
        if yhat.shape != p.y.shape:
            raise ValueError(f"profile {p.pid}: prediction {yhat.shape} vs target {p.y.shape}")
        y, yh, mask = p.y, yhat, p.peaks_mask
        if factor > 1:
            y, yh, mask = decimate_mean(y, factor), decimate_mean(yh, factor), None
        per_t = multi_target_metrics(y, yh, targets, peaks_mask=mask, ts=ts * factor, burn_in_s=burn_in_s,
                                     valid=p.valid)
        per_t["mean4"] = mean_over_targets(per_t)
        for t, m in per_t.items():
            rows.append({"split": split, "profile_id": p.pid, "target": t, "start_class": p.start_class, **m})
    summary: dict[str, Any] = {}
    for split in dict.fromkeys(r["split"] for r in rows):
        summary[split] = {}
        for t in list(targets) + ["mean4"]:
            sel = [r for r in rows if r["split"] == split and r["target"] == t]
            summary[split][t] = aggregate(sel)
    return rows, summary


def write_run(
    run: RunDir,
    meta: Mapping[str, Any],
    config: Mapping[str, Any],
    preds: Mapping[int, np.ndarray],
    profs: Sequence[EvalProfile],
    targets: Sequence[str] = TARGET_COLUMNS,
    decimate_splits: Mapping[str, int] | None = None,
    log_rows: Sequence[Mapping[str, Any]] | None = None,
    ts: float = 0.5,
) -> dict[str, Any]:
    """Evaluate ``preds`` and write config.yaml, metrics.json, per_profile.csv, preds.npz (+ log.csv).

    ``ts`` = sample time of the predictions (0.5 s for measures_v2; 1 s for the step-12 datasets): it converts the
    20-min burn-in and the 5-min error filter to samples."""
    rows, summary = evaluate_predictions(preds, profs, targets, ts=ts, decimate_splits=decimate_splits)
    metrics = {**meta, "targets": list(targets), "splits": summary}
    run.write_config(config)
    run.write_metrics(metrics)
    run.write_per_profile(rows)
    run.write_preds(
        {f"{p.split}/p{p.pid:03d}/{k}": v for p in profs for k, v in (("y", p.y), ("yhat", preds[p.pid]))},
        targets,
    )
    for r in log_rows or ():
        run.log(r)
    return metrics
