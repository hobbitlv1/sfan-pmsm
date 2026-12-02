"""Peak labels (determinism, masks) and forecast index helpers."""

from __future__ import annotations

import json

import numpy as np
import pytest

from thermal.data.load import COLUMNS
from thermal.data.targets import (
    FORECAST_HORIZONS, build_peaks, find_pm_peaks, forecast_slices, forecast_target_index, forecast_valid_mask,
    merge_intervals, n_forecast_origins, peak_mask,
)


def bumps(T: int = 6000) -> np.ndarray:
    t = np.arange(T)
    y = 40.0 + 10.0 * np.exp(-((t - 1500) / 150.0) ** 2) + 12.0 * np.exp(-((t - 2600) / 150.0) ** 2)
    y += 3.0 * np.exp(-((t - 4000) / 100.0) ** 2)  # prominence 3 K: below threshold
    y += 20.0 * np.exp(-((t - 5990) / 300.0) ** 2)  # maximum near the edge
    return y


def test_find_pm_peaks_known_signal() -> None:
    r = find_pm_peaks(bumps(), prominence_k=5.0, half_width=600)
    assert len(r["idx"]) == 2 and abs(r["idx"][0] - 1500) < 30 and abs(r["idx"][1] - 2600) < 30
    assert all(p >= 5.0 for p in r["prominence"])
    assert r["mask_intervals"] == merge_intervals([tuple(w) for w in r["windows"]])
    assert len(r["mask_intervals"]) == 1  # the two windows overlap and are merged
    assert r["argmax"] > 5900  # edge maximum stored separately
    m = peak_mask(r["n_samples"], r["mask_intervals"])
    assert m[1500] and m[2600] and not m[4000]


def test_peaks_deterministic(rng) -> None:
    profiles = {i: np.column_stack([np.zeros((6000, COLUMNS.index("pm"))), bumps() + rng.normal(0, 0.05, 6000),
                                    np.zeros((6000, len(COLUMNS) - COLUMNS.index("pm") - 1))]).astype(np.float32)
                for i in (3, 4)}
    a = build_peaks(profiles)
    b = build_peaks(profiles)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert a["params"]["mask_half_width_samples"] == 600


def test_real_peaks_json_reproducible(real_profiles, processed_dir, cfg) -> None:
    stored = json.loads((processed_dir / "peaks.json").read_text())
    pk = cfg["peaks"]
    fresh = build_peaks(real_profiles, pk["prominence_k"], pk["mask_half_width_s"], cfg["sampling"]["ts_s"])
    assert json.dumps(fresh, sort_keys=True) == json.dumps(stored, sort_keys=True)


def test_merge_intervals() -> None:
    assert merge_intervals([(5, 10), (0, 3), (3, 4), (9, 12)]) == [[0, 4], [5, 12]]


@pytest.mark.parametrize("h", FORECAST_HORIZONS)
def test_forecast_helpers(h: int) -> None:
    T = 5000
    y = np.arange(T, dtype=float)
    src, tgt = forecast_slices(T, h)
    assert len(y[src]) == len(y[tgt]) == n_forecast_origins(T, h) == T - h
    np.testing.assert_array_equal(y[tgt] - y[src], h)
    assert np.shares_memory(y[tgt], y)  # views, nothing materialised
    np.testing.assert_array_equal(forecast_target_index(np.array([0, 10]), h, T), [h, 10 + h])
    with pytest.raises(IndexError):
        forecast_target_index(np.array([T - h]), h, T)
    m = forecast_valid_mask(T, h)
    assert m.sum() == T - h and not m[-1]


def test_forecast_short_profile() -> None:
    assert n_forecast_origins(100, 1800) == 0
    src, tgt = forecast_slices(100, 1800)
    assert np.arange(100)[src].size == 0
