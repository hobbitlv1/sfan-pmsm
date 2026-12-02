"""Load everything a run needs for one fold: raw (optionally de-glitched) profiles, roles, stats, peaks.

The de-glitch stage (``thermal.data.features.deglitch_profile``) replaces the coolant and ambient
columns of EVERY profile (training and held-out alike: it is part of the input pipeline / C contract);
targets are never modified, and start classes / metrics always use the original raw targets.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from thermal.data.features import ScalingStats, deglitch_profile, load_stats
from thermal.data.load import load_config, load_profiles, resolve
from thermal.data.splits import Fold, load_splits
from thermal.data.targets import load_peaks
from thermal.eval.evaluate import SPLITS, EvalProfile, eval_profiles


@dataclass(frozen=True)
class DeglitchSpec:
    """De-glitch settings of the boundary temperatures (mode ``none`` = off)."""

    mode: str = "none"
    window: int = 5
    max_step_k: float = 1.0

    @property
    def tag(self) -> str:
        """Short run-name tag, e.g. ``dg-none``, ``dg-median5``, ``dg-slew1``, ``dg-median21+slew1``."""
        if self.mode == "none":
            return "dg-none"
        med = f"median{self.window}"
        slew = f"slew{self.max_step_k:g}"
        return "dg-" + {"median5": med, "slew": slew, "median5+slew": f"{med}+{slew}"}[self.mode]

    def as_dict(self) -> dict[str, Any]:
        """Plain dict for config.yaml."""
        return {"mode": self.mode, "window": self.window, "max_step_k": self.max_step_k}


@dataclass
class FoldData:
    """Profiles and metadata of one fold."""

    fold: Fold
    raw: dict[int, np.ndarray]            # de-glitched inputs, original targets, float32 [T, 12]
    stats: ScalingStats                   # per-fold max-abs stats (training profiles)
    peaks: Mapping[str, Any]
    evals: list[EvalProfile]
    deglitch: DeglitchSpec
    extra: dict[str, Any] = field(default_factory=dict)

    def arrays(self, ids: Sequence[int]) -> list[np.ndarray]:
        """Raw arrays of the given profile ids (in order)."""
        return [self.raw[p] for p in ids]


def load_fold_data(
    fold_name: str = "C",
    deglitch: DeglitchSpec | None = None,
    splits: Sequence[str] = SPLITS,
    dataset: str = "measures_v2",
    targets: Sequence[str] | None = None,
) -> FoldData:
    """Read cache, splits, stats and peaks (paths from ``configs/data.yaml``) and apply the de-glitch.

    Step 12: ``dataset`` = 'rwth' | 'hust' delegates to ``thermal.data.external.load_fold_data`` (its processed
    directory, physical stats, no peaks; ``targets`` = the output names, default the dataset's first output set)."""
    if dataset != "measures_v2":
        from thermal.data.external import load_fold_data as load_external

        return load_external(dataset, fold_name, targets, deglitch)
    cfg = load_config()
    proc = resolve(cfg["paths"]["processed_dir"])
    dg = deglitch or DeglitchSpec()
    profiles = load_profiles()
    folds, _ = load_splits(proc / "splits.json")
    fold = folds[fold_name]
    stats = load_stats(proc / f"stats_{fold_name}.json")
    peaks = load_peaks(proc / "peaks.json")
    raw = {pid: deglitch_profile(a, dg.mode, dg.max_step_k, dg.window) for pid, a in profiles.items()}
    evals = eval_profiles(fold, profiles, peaks, [s for s in splits if getattr(fold, s)],
                          threshold_k=float(cfg.get("metrics", {}).get("start_class_threshold_k", 5.0)))
    return FoldData(fold, raw, stats, peaks, evals, dg)
