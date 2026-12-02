"""Step 15 R-B candidate 1 ('f0-notemp-rest'; ``F0Config.t0_zero_frac`` in ``thermal.models.sfan_init``):
the default (t0_zero_frac = 0) reproduces the sample set, the losses and the trained f0 of the code before the change
(golden recorded with the f13a1c4 module; bit-exact on the recording platform, the documented tolerance elsewhere);
with session starts the random part of the sample set is unchanged, the share of t0 = 0 samples is honoured, their
target state is zero and masked, the masked state term is exactly zero for them (value and gradient), the L_state /
L_pred normalisations are those of the state-valid samples, and the shipped variant / stored checkpoints load."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from thermal.data.load import REPO_ROOT
from thermal.models import sfan_init as SI
from thermal.models.sfan import SFAN, SFANConfig
from thermal.models.sfan_init import F0Config, F0Init, collect_samples, f0_config_of, load_f0_yaml, state_loss, \
    train_f0

from test_step11_init import _model, _profile

V3D = REPO_ROOT / "configs" / "model" / "sfan_v3d.yaml"
F0_YAML = REPO_ROOT / "configs" / "init" / "f0.yaml"
GOLDEN = Path(__file__).parent / "data" / "step15_f0_default_golden.npz"
GOLDEN_PLATFORM = "darwin-arm64" if torch.__version__.startswith("2.10.") else "darwin-arm64-torch2.10"
SAMPLE_KEYS = ("pid", "t0", "s", "c", "free_sse", "free_n")
TINY = dict(kind="dense", hidden=5, t0_min_s=30.0, samples_per_hour=400.0, horizon_s=60.0, batch=8, iterations=12,
            lr=1e-2, warmup=2, threads=1)


def _inputs():
    return {1: _profile(1, 900, 11), 2: _profile(2, 700, 12)}


def tiny_run(mod=SI, **over) -> dict[str, np.ndarray]:
    """Samples, logged losses and the final f0 weights of a tiny f0 training with module ``mod`` (the current
    ``sfan_init`` or the pre-change one; the golden file was written by this function with the f13a1c4 module)."""
    torch.set_num_threads(1)
    torch.manual_seed(0)
    m = _model(dtype=torch.float32)
    inputs = _inputs()
    cfg = mod.F0Config(**{**TINY, **over})
    smp = mod.collect_samples(m, inputs, cfg, seed=0)
    f0, hist, info = mod.train_f0(m, inputs, cfg, samples=smp, log=None)
    out = {f"smp_{k}": np.asarray(getattr(smp, k)) for k in SAMPLE_KEYS}
    out["loss_log"] = np.array([[h["loss"], h["l_state"], h["l_pred"]] for h in hist], dtype=np.float64)
    out["norms"] = np.array([info["var_s"], info["free_window_mse_k2"], *info["var_c"]], dtype=np.float64)
    for k, v in f0.state_dict().items():
        out[f"w_{k}"] = v.detach().numpy().copy()
    return out


def test_default_off_reproduces_pre_change_golden():
    """t0_zero_frac = 0 (default and explicit) gives the sample set, the normalisations, the loss log and the trained
    weights of the code before the change."""
    if not GOLDEN.exists():
        pytest.skip("golden file missing")
    from _golden import assert_golden

    ref = np.load(GOLDEN)
    for over in ({}, {"t0_zero_frac": 0.0}):
        new = tiny_run(SI, **over)
        assert set(ref.files) == set(new)
        for k in ref.files:
            # smp_s / smp_c are the float32 SFAN forward at the sample times, smp_free_sse and norms are sums and
            # variances derived from it: a float32-ulp tolerance off-platform (tests/_golden.py, kind forward32);
            # the integer sample keys (pid, t0, free_n) are compared exactly whatever the kind
            kind = "weights" if k.startswith("w_") else ("loss_log" if k == "loss_log" else "forward32")
            assert_golden(new[k], ref[k], kind, GOLDEN_PLATFORM, k)


def test_default_samples_have_no_start_and_no_mask():
    m = _model(dtype=torch.float32)
    smp = collect_samples(m, _inputs(), F0Config(**TINY), seed=0)
    assert smp.state_ok is None and smp.all_state_ok and smp.state_mask.all()
    assert np.all(smp.t0 >= 60) and "t0_zero_frac" not in smp.meta


@pytest.mark.parametrize("frac", [0.33, 0.5])
def test_start_share_and_random_part_unchanged(frac):
    m = _model(dtype=torch.float32)
    inputs = _inputs()
    a = collect_samples(m, inputs, F0Config(**TINY), seed=0)
    b = collect_samples(m, inputs, F0Config(**TINY, t0_zero_frac=frac), seed=0)
    start = b.t0 == 0
    assert np.array_equal(b.state_ok, ~start) and not b.all_state_ok
    for k in SAMPLE_KEYS:                                         # the random part is the default sample set
        assert np.array_equal(getattr(b, k)[~start], getattr(a, k)), k
    n_per = max(1, int(round(frac / (1 - frac) * a.n / 2)))
    assert b.meta["n_start_per_profile"] == n_per and int(start.sum()) == 2 * n_per == b.meta["n_start"]
    assert all(int(np.sum(start & (b.pid == p))) == n_per for p in (1, 2))       # equal per session start
    assert abs(start.mean() - frac) <= 0.01
    assert np.all(b.s[start] == 0.0) and np.all(b.c[start] == 0.0)            # never the state after the last step
    # the t0 = 0 window reference is the continuous lsq run's error over the first window
    H = int(round(TINY["horizon_s"] / F0Config().ts_s))
    i = int(np.flatnonzero(start & (b.pid == 1))[0])
    assert b.free_n[i] == min(H, 900) * 4 and np.isfinite(b.free_sse[i])


def test_masked_state_term_is_zero_for_session_starts():
    torch.manual_seed(1)
    B, K, J, C = 6, 8, 6, 5
    s = torch.rand(B, K, J, dtype=torch.float64, requires_grad=True)
    c = torch.randn(B, C, dtype=torch.float64, requires_grad=True)
    s_t, c_t = torch.rand(B, K, J, dtype=torch.float64), torch.randn(B, C, dtype=torch.float64)
    var_s, var_c = 0.05, torch.rand(C, dtype=torch.float64) + 0.5
    # mask None = the unmasked expression of the code before the change, unchanged
    ref = 0.5 * (((s - s_t) ** 2).mean() / var_s + (((c - c_t) ** 2).mean(0) / var_c).mean())
    assert torch.equal(state_loss(s, c, s_t, c_t, var_s, var_c), ref)
    # mask all True = the same value
    assert torch.allclose(state_loss(s, c, s_t, c_t, var_s, var_c, torch.ones(B, dtype=torch.bool)), ref,
                          rtol=1e-14, atol=0)
    mask = torch.tensor([True, False, True, False, False, True])
    L = state_loss(s, c, s_t, c_t, var_s, var_c, mask)
    keep = mask.nonzero().flatten()
    ref_keep = state_loss(s[keep], c[keep], s_t[keep], c_t[keep], var_s, var_c)
    assert torch.allclose(L, ref_keep, rtol=1e-14, atol=0)             # = the loss over the valid samples only
    gs, gc = torch.autograd.grad(L, (s, c))
    assert torch.all(gs[~mask] == 0) and torch.all(gc[~mask] == 0)     # no gradient from a session start
    assert torch.any(gs[mask] != 0) and torch.any(gc[mask] != 0)
    # the masked samples' predictions and targets do not enter at all (also non-finite targets)
    s2, s_t2 = s.detach().clone(), s_t.clone()
    s2[~mask] = 0.123
    s_t2[~mask] = 0.0
    assert torch.equal(state_loss(s2, c.detach(), s_t2, c_t, var_s, var_c, mask), L.detach())
    # a batch of session starts only: zero, and no gradient
    none = torch.zeros(B, dtype=torch.bool)
    L0 = state_loss(s, c, s_t, c_t, var_s, var_c, none)
    assert float(L0.detach()) == 0.0
    g0 = torch.autograd.grad(L0, (s, c))
    assert all(torch.all(g == 0) for g in g0)
    # without corrections
    assert torch.allclose(state_loss(s, None, s_t, None, var_s, None, mask),
                          ((s[keep] - s_t[keep]) ** 2).mean() / var_s, rtol=1e-14, atol=0)


def test_train_with_starts_uses_valid_sample_normalisations():
    """The state / prediction normalisations and the output-bias start come from the t0 > 0 samples: equal to the
    default run's; the run is finite and reports the session-start share."""
    m = _model(dtype=torch.float32)
    inputs = _inputs()
    torch.set_num_threads(1)
    cfg_a, cfg_b = F0Config(**TINY), F0Config(**TINY, t0_zero_frac=0.33)
    a = collect_samples(m, inputs, cfg_a, seed=0)
    b = collect_samples(m, inputs, cfg_b, seed=0)
    _, _, ia = train_f0(m, inputs, cfg_a, samples=a, log=None)
    f0b, hb, ib = train_f0(m, inputs, cfg_b, samples=b, log=None)
    assert ib["var_s"] == ia["var_s"] and ib["var_c"] == ia["var_c"]
    assert ib["free_window_mse_k2"] == ia["free_window_mse_k2"]
    assert ib["n_start_samples"] == int(np.sum(b.t0 == 0)) and math.isclose(ib["start_share"], np.mean(b.t0 == 0))
    assert "n_start_samples" not in ia
    assert all(math.isfinite(h["loss"]) and math.isfinite(h["l_state"]) for h in hb)
    f_a, f_b = F0Init(cfg_a, m), F0Init(cfg_b, m)
    SI._init_output_bias(f_a, a)
    SI._init_output_bias(f_b, b)
    assert torch.equal(f_a.net.l2.bias, f_b.net.l2.bias)


def test_variant_config_and_stored_checkpoints():
    doc = load_f0_yaml(F0_YAML)
    assert float(doc["base"]["t0_zero_frac"]) == 0.0
    for v in doc["variants"]:
        cfg = f0_config_of(doc, v, "notemp")
        assert cfg.t0_zero_frac == (0.33 if v == "dense5-sp-rest" else 0.0)
    cfg = f0_config_of(doc, "dense5-sp-rest", "notemp")
    assert cfg.temps == "none" and cfg.kind == "dense" and cfg.hidden == 5 and cfg.w_state == cfg.w_pred == 1.0
    plain = f0_config_of(doc, "dense5-sp", "notemp")
    assert {k: v for k, v in cfg.to_dict().items() if k != "t0_zero_frac"} == \
        {k: v for k, v in plain.to_dict().items() if k != "t0_zero_frac"}
    model = SFAN(SFANConfig.from_yaml(V3D))
    assert F0Init(cfg, model).n_params == 423
    with pytest.raises(ValueError):
        collect_samples(_model(dtype=torch.float32), _inputs(), F0Config(**TINY, t0_zero_frac=1.0))
    # checkpoints written before the field existed load with the default (off)
    ck_path = REPO_ROOT / "reports" / "runs" / "_step11_f0" / "sfan__v3-dense__C__oracle__dg-slew1__s0__dense5-sp-notemp" \
        / "f0.pt"
    if not ck_path.exists():
        pytest.skip("stored step-11 f0 checkpoint not present")
    ck = torch.load(ck_path, weights_only=False)
    assert "t0_zero_frac" not in ck["f0_config"]
    old = F0Config.from_dict(ck["f0_config"])
    assert old.t0_zero_frac == 0.0 and old.temps == "none"
    f0 = F0Init(old, model)
    f0.load_state_dict(ck["state_dict"])
    assert f0.n_params == 423
