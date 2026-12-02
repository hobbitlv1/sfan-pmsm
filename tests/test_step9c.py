"""Step 9c (fold B' under the pfNDM evaluation protocol, ``scripts/09_pfndm_protocol.py``): the window construction
reproduces pfNDM's ``MeanDown`` / ``arr2seq`` / ``loader`` semantics (re-implemented here from the published code, never
imported), the profile-aligned 0.25-Hz block grid, the pooled MSE = ``nn.MSELoss`` definition, and a tiny end-to-end
re-initialised roll-out with a freshly constructed SFAN (no checkpoint)."""

from __future__ import annotations

import importlib.util
import sys

import numpy as np
import pytest
import torch

from thermal.data.load import REPO_ROOT
from thermal.data.packing import ProfileInputs
from thermal.eval.metrics import decimate_mean


@pytest.fixture(scope="module")
def p9c():
    name = "pfndm_protocol_09c"
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / "09_pfndm_protocol.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod                                   # dataclasses need the module registered
    spec.loader.exec_module(mod)
    yield mod
    sys.modules.pop(name, None)


# ----------------------------------------------------------------------------------------------
# pfNDM semantics, re-implemented from LoadData.py (MeanDown, arr2seq, loader) for the comparison
# ----------------------------------------------------------------------------------------------
def _mean_down(a: np.ndarray, down: int) -> np.ndarray:
    n, i, out = a.shape[0], 0, []
    while n - i > down:
        out.append(np.mean(a[i:i + down, :], axis=0))
        i += down
    if i != n - 1:
        out.append(np.mean(a[i:, :], axis=0))
    return np.array(out)


def _arr2seq(blocks: np.ndarray, seqlen: int) -> np.ndarray:
    if blocks.shape[0] <= seqlen:
        return np.zeros((0, seqlen, blocks.shape[1]))
    return np.array([blocks[i:i + seqlen] for i in range(blocks.shape[0] - seqlen)])


@pytest.mark.parametrize("ctx,horizon,n_blocks", [(3, 5, 12), (16, 128, 150)])
def test_windows_reproduce_pfndm_arr2seq_and_loader(p9c, ctx, horizon, n_blocks):
    for rest in range(0, 9):
        n = 8 * n_blocks + rest
        idx = np.arange(n, dtype=np.float64)
        toy = np.stack([idx, 100 + idx, 1000 + idx], axis=1)   # [sample index | "input" | "target"] columns
        seq = _arr2seq(_mean_down(toy, 8), ctx + horizon)
        # loader: estimate input = targets of the first ctx blocks, control = inputs and label = targets of the rest
        est, ctrl, lab = seq[:, :ctx, 2:], seq[:, ctx:, 1:2], seq[:, ctx:, 2:]
        starts = p9c.pfndm_window_starts(n, ctx=ctx, horizon=horizon)
        assert starts.size == seq.shape[0] == max(0, p9c.pfndm_block_count(n) - ctx - horizon), (n, rest)
        grid = decimate_mean(toy, 8)                                     # our profile-aligned full-block grid
        for k, j in enumerate(starts):
            ctx_blocks = (seq[k, :ctx, 0] - 3.5) / 8
            np.testing.assert_allclose(ctx_blocks, np.arange(j - ctx, j))   # context = blocks j - ctx ... j - 1
            np.testing.assert_allclose((seq[k, ctx:, 0] - 3.5) / 8, np.arange(j, j + horizon))   # scored blocks
            assert j + horizon <= n // 8                                    # every scored block is a full block
            np.testing.assert_allclose(lab[k, :, 0], grid[j:j + horizon, 2])
            np.testing.assert_allclose(ctrl[k, :, 0], grid[j:j + horizon, 1])
            np.testing.assert_allclose(est[k, -1, 0], grid[j - 1, 2])      # f0 sees block j - 1 last
    assert p9c.pfndm_block_count(8 * 10 + 1) == 10 and p9c.pfndm_block_count(8 * 10 + 2) == 11
    assert p9c.pfndm_block_count(8 * 10) == 10 and p9c.pfndm_block_count(1) == 0
    every8 = p9c.pfndm_window_starts(8 * 300 + 3, stride=8)
    np.testing.assert_array_equal(every8, p9c.pfndm_window_starts(8 * 300 + 3)[::8])


def test_block_grid_alignment(p9c):
    x = np.arange(8 * 5 + 3, dtype=np.float64)[:, None].repeat(4, axis=1)
    np.testing.assert_allclose(decimate_mean(x, 8)[:, 0], 8 * np.arange(5) + 3.5)   # incomplete last block dropped
    w = np.random.default_rng(0).normal(size=(3, 1024, 4))
    bm = p9c.block_means(w)
    assert bm.shape == (3, 128, 4)
    for k in range(3):
        np.testing.assert_allclose(bm[k], decimate_mean(w[k], 8))


def test_pooled_mse_is_nn_mseloss_over_all_windows(p9c):
    rng = np.random.default_rng(1)
    H = 16
    pred = {65: rng.normal(size=(7, H, 4)), 72: 2.0 * rng.normal(size=(3, H, 4))}
    true = {65: rng.normal(size=(7, H, 4)), 72: rng.normal(size=(3, H, 4))}
    errs = {p: p9c.errors_from_blocks(np.arange(pred[p].shape[0]) + 16, pred[p], true[p]) for p in pred}
    m = p9c.pooled_metrics(errs, horizon=H)
    tp = torch.from_numpy(np.concatenate([pred[65], pred[72]]))
    tt = torch.from_numpy(np.concatenate([true[65], true[72]]))
    assert m["mse_4t"] == pytest.approx(float(torch.nn.MSELoss()(tp, tt)), rel=1e-12)       # length-weighted pooling
    assert m["mse_pm"] == pytest.approx(float(torch.nn.MSELoss()(tp[..., 0], tt[..., 0])), rel=1e-12)
    assert m["mse_4t"] == pytest.approx(p9c.pooled_mse(tp.numpy(), tt.numpy()), rel=1e-12)
    assert m["linf_4t"] == pytest.approx(float((tp - tt).abs().max()))
    assert m["linf_pm"] == pytest.approx(float((tp - tt)[..., 0].abs().max()))
    per_session_mean = np.mean([p9c.pooled_metrics({p: e}, horizon=H)["mse_4t"] for p, e in errs.items()])
    assert m["mse_4t"] != pytest.approx(per_session_mean)                   # not a mean of per-session MSEs
    curve = p9c.horizon_curve(errs)
    assert len(curve["mse_4t"]) == H and np.mean(curve["mse_4t"]) == pytest.approx(m["mse_4t"])
    w = m["worst_4t"]
    e = (tp - tt).abs().numpy()
    k, h, t = np.unravel_index(int(e.argmax()), e.shape)
    assert (w["session"], w["horizon_blocks"]) == ((65 if k < 7 else 72), h + 1)


def _tiny_sfan(seed: int = 0):
    from thermal.models.sfan import SFAN, SFANConfig
    from thermal.train.sfan_runner import RunSpec, model_config_dict

    torch.manual_seed(seed)
    m = SFAN(SFANConfig.from_dict(model_config_dict(RunSpec.from_variant("v3d-v1"))))
    with torch.no_grad():                                    # non-trivial head and boundary readout
        for p in m.net.head.parameters():
            p.add_(0.05 * torch.randn_like(p))
        m.dyn.varpi.add_(torch.randn_like(m.dyn.varpi))
    for p in m.parameters():
        p.requires_grad_(False)
    return m.eval()


def _synthetic_profile(n: int, seed: int = 0) -> ProfileInputs:
    rng = np.random.default_rng(seed)
    t = np.arange(n) * 0.5
    load = 0.5 + 0.4 * np.sin(t / 90.0) * (rng.random(n) > 0.1)
    phi = np.clip(load[:, None] * (0.6 + 0.4 * rng.random((n, 14))), 0.0, 1.0)
    temps = np.stack([40.0 + 2.0 * np.sin(t / 600.0), 25.0 + 0.0 * t], axis=1)
    y = np.stack([60.0 + 8.0 * np.sin(t / (300.0 + 50.0 * k)) for k in range(4)], axis=1)
    return ProfileInputs(7, phi.astype(np.float32), temps.astype(np.float32), y.astype(np.float32))


def test_tiny_end_to_end_reinitialised_rollouts(p9c):
    model = _tiny_sfan()
    n = 8 * (16 + 128 + 6) + 5                                           # 150 full blocks + a 5-sample tail
    inp = _synthetic_profile(n)
    starts = p9c.pfndm_window_starts(n)
    assert starts.size == 151 - 144 == 7
    res = p9c.evaluate_session(model, inp, starts, p9c.RULES, batch=3, check_every=1)
    assert set(res["errors"]) == set(p9c.ROWS)
    for row, e in res["errors"].items():
        assert e.sse.shape == (7, 4) and np.isfinite(e.sse).all() and np.isfinite(e.amax).all(), row
        m = p9c.pooled_metrics({7: e})
        assert all(np.isfinite(m[k]) for k in ("mse_4t", "mse_pm", "linf_4t", "linf_pm")), row
        assert m["n_values_4t"] == 7 * 128 * 4
    assert res["passthrough_max_abs_k"] < 1e-3                           # running state extraction is exact
    # the re-initialised state fits the block-mean temperatures of block j - 1 better than the free run's state
    yb = decimate_mean(inp.y, 8)
    run = p9c.continuous_run(model, inp)
    t0 = starts * 8
    y0 = torch.from_numpy(yb[starts - 1]).float()
    st_run = run.state_before(t0)

    def out(st):
        return model.dyn.spine(model.loss_states(st.s), st.b) + st.c[:, model.dyn.point_rows]

    st_mc = p9c.initial_state(model, "minchange", None, None, None, y0, st_run)
    assert float((out(st_mc) - y0).abs().mean()) < float((out(st_run) - y0).abs().mean())
    assert torch.equal(st_mc.s, st_run.s) and torch.equal(st_mc.u_prev, st_run.u_prev)   # only b changes
    phi0 = torch.from_numpy(inp.phi[t0])
    tc0, ta0 = torch.from_numpy(inp.temps[t0, 0]), torch.from_numpy(inp.temps[t0, 1])
    st_hi = p9c.initial_state(model, "history", phi0, tc0, ta0, y0, st_run)
    assert torch.equal(st_hi.c, st_run.c) and not torch.equal(st_hi.b, st_run.b)
    with pytest.raises(ValueError):
        p9c.initial_state(model, "history", phi0, tc0, ta0, y0, None)    # needs the running state
    cfg0 = model.cfg
    p9c.initial_state(model, "steady_exact", phi0, tc0, ta0, y0)
    assert model.cfg is cfg0                                             # the ridge override is restored


def test_script_imports_and_has_main(p9c):
    assert callable(p9c.main) and p9c.CTX == 16 and p9c.HORIZON == 128 and p9c.FACTOR == 8
    assert p9c.PFNDM["mse_k2"] == 0.903 and p9c.PFNDM["linf_k"] == 6.59
