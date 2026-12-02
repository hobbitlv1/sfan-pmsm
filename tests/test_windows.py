"""thermal.data.windows: coverage, no leakage across profile boundaries, phase randomisation, decimation."""

from __future__ import annotations

import numpy as np
import pytest

from thermal.data.windows import ProfileStore, WindowLoader, WindowSpec, profile_windows, window_index


def _store(lengths=(37, 5, 60), n_feat=2) -> ProfileStore:
    """Profile p has x[t] = [p * 1000 + t, -t]: every value identifies its profile and time."""
    x = {p: np.stack([p * 1000 + np.arange(n), -np.arange(n)], axis=1).astype(np.float64)[:, :n_feat]
         for p, n in zip((3, 7, 11), lengths)}
    y = {p: (p * 1000 + np.arange(n)).astype(np.float64)[:, None] for p, n in zip((3, 7, 11), lengths)}
    return ProfileStore(x, y, dtype=np.float64)


def test_full_coverage_stride_one() -> None:
    st = _store()
    idx = window_index(st.lengths, stride=1)
    assert len(idx) == len(st) == 102
    pairs = {(int(s), int(e)) for s, e in idx}
    assert pairs == {(s, t) for s, n in enumerate(st.lengths) for t in range(n)}


def test_every_sample_is_a_target_once_per_epoch() -> None:
    st = _store()
    ld = WindowLoader(st, WindowSpec(8), batch_size=16, stride=1, shuffle=True, seed=3)
    ys = np.concatenate([b[-1][:, 0] for b in ld.epoch(0)])
    assert sorted(ys.tolist()) == sorted(st.Y[:, 0].tolist())


def test_no_leakage_and_clamped_padding() -> None:
    st = _store()
    spec = WindowSpec(length=10, decimation=3)
    ld = WindowLoader(st, spec, batch_size=7, stride=1, shuffle=True, seed=0, return_index=True)
    for *wins, y, sl in ld.epoch(0):
        w = wins[0][:, :, 0]                                     # [B, L] encoded p*1000 + t
        pid = np.array(st.ids)[sl[:, 0]]
        assert np.all(w // 1000 == pid[:, None])                 # never another profile's data
        assert np.all(w[:, -1] % 1000 == sl[:, 1])               # last element = window end
        assert np.all(y[:, 0] == w[:, -1])                       # target at the end
        t = w % 1000
        assert np.all(np.diff(t, axis=1) >= 0)                   # causal, ordered
        expected = np.maximum(sl[:, 1:2] - spec.decimation * np.arange(spec.length - 1, -1, -1)[None, :], 0)
        np.testing.assert_array_equal(t, expected)                # decimated, clamped to the first sample


def test_stride_spacing_and_phase_randomisation() -> None:
    st = _store(lengths=(400, 300, 500))
    ld = WindowLoader(st, WindowSpec(4), batch_size=10_000, stride=8, shuffle=False, seed=1)
    i0, i0b, i1 = ld.index(0), ld.index(0), ld.index(1)
    np.testing.assert_array_equal(i0, i0b)                      # reproducible per epoch
    assert not np.array_equal(i0, i1)                           # phases change across epochs
    for s in range(3):
        e = np.sort(i0[i0[:, 0] == s, 1])
        assert np.all(np.diff(e) == 8) and 0 <= e[0] < 8
    # union over many epochs covers every sample
    seen = set()
    for ep in range(60):
        seen |= {(int(a), int(b)) for a, b in ld.index(ep)}
    assert len(seen) == len(st)


def test_min_end_excludes_partial_windows() -> None:
    st = _store()
    idx = window_index(st.lengths, stride=3, phases=np.array([0, 1, 2]), min_end=9)
    assert idx[:, 1].min() >= 9
    for s, p in enumerate((0, 1, 2)):
        e = idx[idx[:, 0] == s, 1]
        if e.size:
            assert np.all((e - p) % 3 == 0)


def test_profile_windows_matches_store_gather() -> None:
    st = _store()
    spec = WindowSpec(6, 2)
    x = st.X[st.offsets[2]: st.offsets[2] + st.lengths[2]]
    a = profile_windows(x, spec)
    b = st.gather(np.full(st.lengths[2], 2), np.arange(st.lengths[2]), spec)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(profile_windows(x, spec, 10, 20), a[10:20])


def test_gather_rejects_out_of_profile_end() -> None:
    st = _store()
    with pytest.raises(IndexError):
        st.gather(np.array([1]), np.array([5]), WindowSpec(2))   # profile 7 has 5 samples (0..4)


def test_multi_spec_batches() -> None:
    st = _store()
    ld = WindowLoader(st, [WindowSpec(4), WindowSpec(3, 5)], batch_size=8, stride=2, seed=0)
    fast, slow, y = next(iter(ld.epoch(0)))
    assert fast.shape == (8, 4, 2) and slow.shape == (8, 3, 2) and y.shape == (8, 1)
    np.testing.assert_array_equal(fast[:, -1], slow[:, -1])      # same end sample
    assert ld.n_batches(0) == -(-len(ld.index(0)) // 8)
