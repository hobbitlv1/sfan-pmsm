"""Profile packing (thermal.data.packing): padding/masks, lane order, packed == per-profile model runs."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from thermal.data.features import PHI_NAMES, compute_scaling, feature_matrix
from thermal.data.load import COLUMNS, TARGET_COLUMNS
from thermal.data.packing import (
    ProfileInputs,
    iterate_batches,
    load_fold_inputs,
    make_lanes,
    pack,
    prepare_inputs,
    unpack,
)
from thermal.models.sfan import SFAN
from thermal.models.spen import SPEN


def _fake_inputs(rng: np.random.Generator, lengths: dict[int, int]) -> dict[int, ProfileInputs]:
    out = {}
    for pid, n in lengths.items():
        phi = rng.uniform(-1, 1, (n, 14)).astype(np.float32)
        phi[:, 5] = np.abs(phi[:, 5])
        temps = (np.array([40.0, 25.0]) + rng.normal(0, 1, (n, 2)).cumsum(0) * 0.05).astype(np.float32)
        y = (temps[:, :1] + rng.uniform(0, 20, (n, 4))).astype(np.float32)
        out[pid] = ProfileInputs(pid, phi, temps, y)
    return out


def test_make_lanes_sorted_and_complete():
    lengths = {3: 100, 7: 500, 1: 500, 9: 50, 4: 300, 2: 10, 8: 20}
    lanes = make_lanes(lengths, batch_size=3)
    assert lanes == [(1, 7, 4), (3, 9, 8), (2,)]
    shuffled = make_lanes(lengths, batch_size=3, shuffle=True, seed=1)
    assert sorted(shuffled) == sorted(lanes)
    assert make_lanes(lengths, 3, shuffle=True, seed=1) == shuffled                  # deterministic


def test_pack_padding_mask_and_unpack(rng):
    inputs = _fake_inputs(rng, {5: 123, 6: 77, 7: 200})
    batch = pack(inputs, (7, 5, 6), pad_multiple=64)
    assert batch.phi.shape == (3, 256, 14) and batch.mask.shape == (3, 256)
    assert batch.lengths.tolist() == [200, 123, 77]
    assert batch.mask.sum(1).tolist() == [200, 123, 77]
    for b, pid in enumerate((7, 5, 6)):
        it, n = inputs[pid], inputs[pid].length
        assert np.array_equal(batch.phi[b, :n].numpy(), it.phi)
        assert np.array_equal(batch.coolant[b, :n].numpy(), it.temps[:, 0])
        assert np.array_equal(batch.y[b, :n].numpy(), it.y)
        assert (batch.phi[b, n:] == 0).all()
        assert (batch.coolant[b, n:] == float(it.temps[-1, 0])).all()                # finite edge padding
    assert torch.equal(batch.y0, batch.y[:, 0])
    back = unpack(batch.y, batch.lengths)
    assert all(np.array_equal(back[b], inputs[p].y) for b, p in enumerate((7, 5, 6)))
    seen = [p for bt in iterate_batches(inputs, batch_size=2) for p in bt.ids]
    assert sorted(seen) == [5, 6, 7]


@pytest.mark.parametrize("model_cls", [SFAN, SPEN])
def test_packed_batch_equals_single_profile_runs(rng, model_cls):
    torch.manual_seed(0)
    model = model_cls().double()
    with torch.no_grad():                                                           # non-trivial heads
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    inputs = _fake_inputs(rng, {1: 400, 2: 257, 3: 64})
    batch = pack(inputs, (1, 2, 3), dtype=torch.float64)
    out = model.forward_profiles(batch.phi, batch.coolant, batch.ambient, batch.mask, init="oracle", y0=batch.y0)
    for b, pid in enumerate(batch.ids):
        one = pack(inputs, (pid,), dtype=torch.float64)
        ref = model.forward_profiles(one.phi, one.coolant, one.ambient, one.mask, init="oracle", y0=one.y0)
        n = inputs[pid].length
        assert (out.y[b, :n] - ref.y[0]).abs().max().item() < 1e-9


def test_prepare_inputs_matches_feature_contract(rng):
    T = 300
    raw = np.zeros((T, len(COLUMNS)), dtype=np.float32)
    raw[:, :7] = rng.uniform(-100, 100, (T, 7))
    raw[:, COLUMNS.index("coolant")] = rng.uniform(20, 60, T)
    raw[:, COLUMNS.index("ambient")] = rng.uniform(20, 30, T)
    raw[:, 8:] = rng.uniform(20, 100, (T, 4))
    profiles = {11: raw, 12: raw[:200].copy()}
    stats = compute_scaling(profiles, [11, 12], "test")
    inp = prepare_inputs(profiles, [11, 12], stats)
    ref = feature_matrix(raw, PHI_NAMES) / stats.scale_for(PHI_NAMES)
    assert np.allclose(inp[11].phi, ref, atol=1e-6) and inp[11].phi.dtype == np.float32
    assert np.array_equal(inp[11].temps[:, 0], raw[:, COLUMNS.index("coolant")])
    assert np.array_equal(inp[11].y, raw[:, [COLUMNS.index(c) for c in TARGET_COLUMNS]])
    assert inp[12].length == 200


def test_real_fold_c_train_inputs(real_profiles):
    """Fold C training set from the step-0 cache: 62 profiles, 8 batches of <= 8 lanes, phi in [-1, 1]."""
    inputs = load_fold_inputs("C", "train")
    assert len(inputs) == 62
    lanes = make_lanes({p: it.length for p, it in inputs.items()}, batch_size=8)
    assert len(lanes) == 8 and sum(len(x) for x in lanes) == 62
    assert max(np.abs(it.phi).max() for it in inputs.values()) <= 1.0 + 1e-6
    total = sum(it.length for it in inputs.values())
    padded = sum(max(inputs[p].length for p in ids) * len(ids) for ids in lanes)
    print(f"\nfold C train: {total} samples, padded {padded} ({padded / total - 1:.1%} overhead)")
    assert padded / total < 1.3
