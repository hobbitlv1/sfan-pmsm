"""Target helpers: pm peak labels (for peak-error metrics) and forecast-horizon index helpers.

Peaks: ``scipy.signal.find_peaks(pm, prominence=5 K)`` on the raw pm trace of each profile; each peak
gets a +-5 min mask window (clipped to the profile, overlapping windows merged into intervals). The
profile maximum ``argmax(pm)`` is stored separately because find_peaks never returns an edge sample
(a profile that ends at its hottest point has no prominence peak there).

Forecasts: for horizon h (samples), origin t in [0, T - h) is paired with target t + h. Helpers return
slices / index arrays only -- no shifted copy of the data is materialised.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.signal import find_peaks

from thermal.data.load import COLUMNS

#: Forecast horizons in samples at Ts = 0.5 s: +30 s, +2 min, +5 min, +15 min.
FORECAST_HORIZONS: tuple[int, ...] = (60, 240, 600, 1800)


# ----------------------------------------------------------------------------------------------
# peaks
# ----------------------------------------------------------------------------------------------
def merge_intervals(intervals: Sequence[tuple[int, int]]) -> list[list[int]]:
    """Merge overlapping or touching half-open [start, end) intervals."""
    merged: list[list[int]] = []
    for s, e in sorted(intervals):
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([int(s), int(e)])
    return merged


def find_pm_peaks(pm: np.ndarray, prominence_k: float = 5.0, half_width: int = 600) -> dict[str, Any]:
    """Peak labels of one pm trace.

    Returns a JSON-ready dict: ``idx`` (peak samples), ``pm`` (values), ``prominence``, ``windows``
    (per-peak [start, end) of +-half_width samples, clipped), ``mask_intervals`` (merged windows),
    ``argmax`` / ``max`` of the whole trace, and ``n_samples``.
    """
    y = np.asarray(pm, dtype=np.float64)
    n = int(y.shape[0])
    idx, props = find_peaks(y, prominence=prominence_k)
    windows = [[max(0, int(i) - half_width), min(n, int(i) + half_width + 1)] for i in idx]
    return {
        "n_samples": n,
        "idx": [int(i) for i in idx],
        "pm": [float(y[i]) for i in idx],
        "prominence": [float(p) for p in props["prominences"]],
        "windows": windows,
        "mask_intervals": merge_intervals([tuple(w) for w in windows]),
        "argmax": int(np.argmax(y)),
        "max": float(y.max()),
    }


def build_peaks(
    profiles: Mapping[int, np.ndarray],
    prominence_k: float = 5.0,
    mask_half_width_s: float = 300.0,
    ts_s: float = 0.5,
    target: str = "pm",
    columns: Sequence[str] = COLUMNS,
) -> dict[str, Any]:
    """Peak labels for every profile (keys are profile ids as strings)."""
    j = list(columns).index(target)
    half = int(round(mask_half_width_s / ts_s))
    return {
        "params": {"target": target, "prominence_k": prominence_k, "mask_half_width_s": mask_half_width_s,
                   "mask_half_width_samples": half, "ts_s": ts_s, "method": "scipy.signal.find_peaks on raw pm"},
        "profiles": {str(pid): find_pm_peaks(profiles[pid][:, j], prominence_k, half) for pid in sorted(profiles)},
    }


def peak_mask(n_samples: int, intervals: Sequence[Sequence[int]]) -> np.ndarray:
    """Boolean [n_samples] mask that is True inside the given [start, end) intervals."""
    m = np.zeros(int(n_samples), dtype=bool)
    for s, e in intervals:
        m[int(s):int(e)] = True
    return m


def save_peaks(peaks: Mapping[str, Any], path: Path | str) -> None:
    """Write ``peaks.json``."""
    Path(path).write_text(json.dumps(peaks, indent=1) + "\n", encoding="utf-8")


def load_peaks(path: Path | str) -> dict[str, Any]:
    """Read ``peaks.json``."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------------------------
# forecast index helpers (no data materialised)
# ----------------------------------------------------------------------------------------------
def n_forecast_origins(n_samples: int, horizon: int) -> int:
    """Number of valid origins t (those with t + horizon < n_samples)."""
    if horizon < 0:
        raise ValueError("horizon must be >= 0")
    return max(0, int(n_samples) - int(horizon))


def forecast_slices(n_samples: int, horizon: int) -> tuple[slice, slice]:
    """(origin slice, target slice) with y[target][i] = y(t_i + h) for origin t_i = i.

    Use as ``x[src]`` / ``y[tgt]``: both are views of length ``n_forecast_origins``.
    """
    m = n_forecast_origins(n_samples, horizon)
    return slice(0, m), slice(horizon, horizon + m)


def forecast_target_index(origins: np.ndarray, horizon: int, n_samples: int) -> np.ndarray:
    """Target indices t + h for the given origins; raises if any target falls outside the profile."""
    t = np.asarray(origins, dtype=np.int64) + int(horizon)
    if t.size and (t.min() < 0 or t.max() >= n_samples):
        raise IndexError("forecast target outside the profile")
    return t


def forecast_valid_mask(n_samples: int, horizon: int) -> np.ndarray:
    """Boolean [n_samples] mask of origins that have a target inside the profile."""
    m = np.zeros(int(n_samples), dtype=bool)
    m[: n_forecast_origins(n_samples, horizon)] = True
    return m
