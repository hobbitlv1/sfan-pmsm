"""CSV -> cache round trip and real-cache checks."""

from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
import pytest

from thermal.data.load import (
    COLUMNS, PROFILE_KEY, StaleCacheError, build_cache, load_cache, load_profiles, read_cache_meta, read_csv_profiles,
)


def write_toy_csv(path, rng: np.random.Generator, ids=(17, 5, 12), lengths=(7, 4, 9)) -> pd.DataFrame:
    """A small CSV in the original column order with unsorted contiguous profile blocks."""
    order = ["u_q", "coolant", "stator_winding", "u_d", "stator_tooth", "motor_speed", "i_d", "i_q", "pm",
             "stator_yoke", "ambient", "torque", PROFILE_KEY]
    frames = []
    for pid, n in zip(ids, lengths):
        d = {c: rng.normal(size=n).astype(np.float32).astype(np.float64) * 50 for c in order[:-1]}
        d[PROFILE_KEY] = np.full(n, pid)
        frames.append(pd.DataFrame(d)[order])
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(path, index=False, float_format="%.17g")
    return df


def test_cache_round_trip(tmp_path, rng) -> None:
    csv = tmp_path / "toy.csv"
    df = write_toy_csv(csv, rng)
    built = build_cache(csv, tmp_path / "proc")
    loaded = load_cache(tmp_path / "proc", csv)
    assert list(loaded) == [5, 12, 17]  # ids sorted, file order was 17, 5, 12
    for pid, arr in loaded.items():
        assert arr.dtype == np.float32 and arr.flags["C_CONTIGUOUS"]
        ref = df[df[PROFILE_KEY] == pid][list(COLUMNS)].to_numpy().astype(np.float32)
        np.testing.assert_array_equal(arr, ref)
        np.testing.assert_array_equal(arr, built[pid])
    meta = read_cache_meta(tmp_path / "proc")
    assert meta["columns"] == list(COLUMNS) and len(meta["source"]["sha256"]) == 64


def test_stale_cache_detected_and_rebuilt(tmp_path, rng) -> None:
    csv = tmp_path / "toy.csv"
    write_toy_csv(csv, rng)
    build_cache(csv, tmp_path / "proc")
    write_toy_csv(csv, rng, lengths=(8, 4, 9))
    st = os.stat(csv)
    os.utime(csv, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    with pytest.raises(StaleCacheError):
        load_cache(tmp_path / "proc", csv)
    profiles = load_profiles(csv, tmp_path / "proc")  # rebuilds
    assert profiles[17].shape == (8, len(COLUMNS))


def test_non_contiguous_profile_rejected(tmp_path, rng) -> None:
    csv = tmp_path / "bad.csv"
    write_toy_csv(csv, rng, ids=(3, 4, 3), lengths=(3, 3, 3))
    with pytest.raises(ValueError, match="contiguous"):
        read_csv_profiles(csv)


def test_real_cache_shape_and_speed(real_profiles, processed_dir) -> None:
    t0 = time.perf_counter()
    profiles = load_cache(processed_dir)
    dt = time.perf_counter() - t0
    assert dt < 2.0, f"cache load took {dt:.2f} s"
    assert len(profiles) == 69
    assert sum(a.shape[0] for a in profiles.values()) == 1_330_816
    assert all(a.shape[1] == len(COLUMNS) and a.dtype == np.float32 for a in profiles.values())
    assert min(profiles) == 2 and max(profiles) == 81
