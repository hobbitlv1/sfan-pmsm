"""Step 15 (the specification-A, §36.3 B1, §36.4): restart-aware training windows, the restart selection score, the start
and correction-regularisation loss terms, the per-run diagnostics (correction share, backbone-only metrics, state
layout tag) and the slow-pole beta knob -- every default-off path bit-identical to the pre-step-15 runner.

Golden fixture ``tests/data/step15_runner_golden.npz``: a two-epoch smoke run of ``run_sfan`` (variant 'default', two
truncated training profiles, as ``test_sfan_training.test_runner_smoke_run_folders``) recorded with the runner code of
the working tree BEFORE the step-15 edits (``golden_smoke`` below, 1 thread): every loss call's logged components (exact
floats) and the final weights. Recorded on macOS arm64 (``GOLDEN_PLATFORM``): bit-exact there, within the loss-log /
weight tolerances of ``tests/_golden.py`` elsewhere."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

GOLDEN = Path(__file__).parent / "data" / "step15_runner_golden.npz"
GOLDEN_PLATFORM = "darwin-arm64" if torch.__version__.startswith("2.10.") else "darwin-arm64-torch2.10"
SMOKE = dict(epochs=2, min_epochs=0, eval_every=1, train_ids=(4, 6, 10), eval_ids=(16, 71, 58), truncate=600, batch_size=2,
             figures=False)
LOG_KEYS = ("loss", "loss_mean_head", "term/base", "term/mae", "term/peak", "pm/mse_k2", "pm/sm_k", "pm/linf_max_k",
            "stator_winding/mse_k2")


def record_smoke(tmp_path: Path, variant: str = "default", **overrides):
    """Run the smoke spec with every ``CompositeLoss.forward`` call recorded: (list of (epoch, logs), state_dict,
    results)."""
    from thermal.losses import composite
    from thermal.train.sfan_runner import RunSpec, run_sfan

    calls: list[tuple[int, dict]] = []
    orig = composite.CompositeLoss.forward

    def rec(self, *a, **k):
        loss, logs = orig(self, *a, **k)
        calls.append((-1 if self.epoch is None else int(self.epoch), dict(logs)))
        return loss, logs

    composite.CompositeLoss.forward = rec
    try:
        torch.set_num_threads(1)
        spec = RunSpec.from_variant(variant, **{**SMOKE, **overrides})
        res = run_sfan(spec, runs_root=tmp_path, log=lambda m: None)
    finally:
        composite.CompositeLoss.forward = orig
    ck = torch.load(Path(tmp_path) / spec.primary_name / "model.pt", weights_only=False)
    return calls, ck["state_dict"], res, spec


GOLDEN_VARIANTS: tuple[str, ...] = ("default", "v3d-v1")      # sfan.yaml and the step-15 base sfan_v3d + V1


def golden_smoke(tmp_path: Path, variant: str = "default", **overrides) -> dict[str, np.ndarray]:
    """Arrays of one golden variant: per loss call the epoch and the LOG_KEYS values, and every final weight."""
    calls, sd, _, _ = record_smoke(tmp_path, variant, **overrides)
    out = {"epoch": np.array([e for e, _ in calls], dtype=np.int64)}
    for k in LOG_KEYS:
        out[f"log/{k}"] = np.array([lg[k] for _, lg in calls], dtype=np.float64)
    for k, v in sd.items():
        out[f"w/{k}"] = v.detach().cpu().numpy()
    return out


if __name__ == "__main__" and "--write-golden" in sys.argv:    # one-off: python -I tests/test_restart_windows.py --write-golden
    import tempfile

    arrays = {}
    for v in GOLDEN_VARIANTS:
        with tempfile.TemporaryDirectory() as d:
            arrays.update({f"{v}/{k}": a for k, a in golden_smoke(Path(d), v).items()})
    GOLDEN.parent.mkdir(parents=True, exist_ok=True)
    np.savez(GOLDEN, **arrays)
    print(f"wrote {GOLDEN} ({len(arrays)} arrays)")


# ------------------------------------------------------------------------------------------------
# default paths bit-identical to the pre-step-15 runner
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("variant", GOLDEN_VARIANTS)
def test_default_runs_bit_identical_to_pre_step15_runner(real_profiles, tmp_path, variant):
    """Every loss call (logged components, exact floats) and every final weight of the two-epoch smoke run equal the
    golden file written with the runner before the step-15 edits (restart windows, start / corr_l2 terms, selection
    score A all off; diagnostics on). Exact on the recording platform; elsewhere loss logs within rtol 2e-2 and weights
    within rtol 1e-3 (tests/_golden.py); the epoch indices stay exact."""
    from _golden import assert_golden

    if not GOLDEN.exists():
        pytest.skip("golden file missing")
    ref = np.load(GOLDEN)
    new = golden_smoke(tmp_path, variant)
    names = sorted(k[len(variant) + 1:] for k in ref.files if k.startswith(f"{variant}/"))
    assert names == sorted(new)
    for k in names:
        kind = "loss_log" if k.startswith("log/") else "weights"        # 'epoch' (int64) is compared exactly
        assert_golden(new[k], ref[f"{variant}/{k}"], kind, GOLDEN_PLATFORM, f"{variant}/{k}")


# ------------------------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------------------------
def _v3d(**kw):
    from thermal.models.sfan import SFAN, SFANConfig
    from thermal.train.sfan_runner import REPO_ROOT

    d = SFANConfig.from_yaml(REPO_ROOT / "configs" / "model" / "sfan_v3d.yaml").to_dict()
    d.update(kw)
    return SFAN(SFANConfig.from_dict(d))


def _profiles(n: int, lengths, seed: int = 0):
    """{pid: ProfileInputs} with smooth synthetic inputs and a random-walk rotor/stator label (degC, float32)."""
    from thermal.data.packing import ProfileInputs
    from test_sfan import synthetic_inputs

    out = {}
    for i, T in enumerate(lengths):
        phi, tc, ta, y0, _ = synthetic_inputs(1, T, torch.float64, seed=seed + i)
        g = np.random.default_rng(seed + 100 + i)
        y = y0.numpy()[0][None, :] + np.cumsum(g.normal(0.0, 0.05, (T, 4)), axis=0)
        temps = np.stack([tc[0].numpy(), ta[0].numpy()], 1)
        out[100 + i] = ProfileInputs(100 + i, phi[0].numpy().astype(np.float32), temps.astype(np.float32),
                                     y.astype(np.float32))
    return out


class _Stop(Exception):
    pass


def _collect_batches(monkeypatch, tmp_path, epochs=(0, 1), **overrides):
    """Items yielded by run_sfan's batch generator for the given epochs (``fit`` replaced by a collector)."""
    from thermal.train import sfan_runner

    got: dict[int, list] = {}

    def collector(model, batches, *a, **k):
        for ep in epochs:
            got[ep] = list(batches(ep))
        raise _Stop

    monkeypatch.setattr(sfan_runner, "fit", collector)
    spec = sfan_runner.RunSpec.from_variant("v3d-v1", **{**SMOKE, "truncate": 3000, **overrides})
    with pytest.raises(_Stop):
        sfan_runner.run_sfan(spec, runs_root=tmp_path, log=lambda m: None)
    return got


SHORT_WINDOWS = dict(restart_t0_min_s=60.0, restart_tail_s=300.0, restart_window_s=600.0, restart_batch=3)


# ------------------------------------------------------------------------------------------------
# window stream
# ------------------------------------------------------------------------------------------------
def test_window_sampler_draws():
    from thermal.train.restart_windows import WINDOW_STREAM, WindowSampler

    smp = WindowSampler(ts_s=0.5)
    lengths = {3: 4199, 4: 4200, 5: 20000, 6: 9000}                    # 35 min = 4200 steps
    assert smp.eligible(lengths) == [4, 5, 6] and smp.bounds(4200) == (600, 600)
    d1 = smp.draw(smp.rng(7, 3), lengths, smp.eligible(lengths), 8, 6)
    d2 = smp.draw(np.random.default_rng([7, 3, WINDOW_STREAM]), lengths, smp.eligible(lengths), 8, 6)
    for a, b in zip((d1.pids, d1.t0, d1.perturbed, d1.s_mult, d1.b_noise), (d2.pids, d2.t0, d2.perturbed, d2.s_mult,
                                                                            d2.b_noise)):
        assert np.array_equal(a, b)
    assert d1.pids.shape == (8,) and d1.s_mult.shape == (8, 8, 6) and d1.b_noise.shape == (8, 8)
    d3 = smp.draw(smp.rng(7, 4), lengths, smp.eligible(lengths), 8, 6)
    assert not np.array_equal(d1.s_mult, d3.s_mult)
    # many draws: bounds, kinds, perturbation ranges
    big = WindowSampler(ts_s=0.5, per_batch=4000).draw(smp.rng(0, 0), lengths, smp.eligible(lengths), 8, 6)
    hi = np.array([lengths[int(p)] - 3600 for p in big.pids])
    assert (big.t0 >= 600).all() and (big.t0 <= hi).all() and set(big.pids.tolist()) == {4, 5, 6}
    assert abs(big.perturbed.mean() - 0.5) < 0.03
    assert big.s_mult.min() >= 0.7 and big.s_mult.max() <= 1.3 and abs(big.b_noise.std() - 5.0) < 0.1
    assert big.t0[big.pids == 4].tolist() == [600] * int((big.pids == 4).sum())
    # windows: 60 min truncated at the session end; prefixes [0, t0) of the perturbed lanes only
    inputs = _profiles(3, [4300, 9000, 7000])
    lens = {p: i.length for p, i in inputs.items()}
    item = smp.build(inputs, smp.draw(smp.rng(1, 0), lens, smp.eligible(lens), 8, 6))
    d = item.draw
    for i, (p, t0) in enumerate(zip(d.pids, d.t0)):
        n = min(7200, lens[int(p)] - int(t0))
        assert int(item.batch.lengths[i]) == n and item.batch.ids[i] == int(p)
        assert np.array_equal(item.batch.y[i, :n].numpy(), inputs[int(p)].y[t0:t0 + n])
        assert np.array_equal(item.batch.phi[i, :n].numpy(), inputs[int(p)].phi[t0:t0 + n])
    idx = np.flatnonzero(d.perturbed)
    assert item.prefix.lengths.tolist() == d.t0[idx].tolist()


def test_no_eligible_session_gives_no_windows():
    from thermal.train.restart_windows import WindowSampler

    inputs = _profiles(2, [3000, 4000])
    assert list(WindowSampler(ts_s=0.5).stream(inputs, 0, 0, 8, 6)) == []


def test_session_batches_identical_with_windows(real_profiles, tmp_path, monkeypatch):
    """With restart windows on, the session batches (augmented arrays, lane order) of epochs 0 and 1 equal the base's;
    a window batch follows each session batch."""
    from thermal.data.packing import ProfileBatch
    from thermal.train.restart_windows import RestartWindowBatch

    base = _collect_batches(monkeypatch, tmp_path / "a")
    win = _collect_batches(monkeypatch, tmp_path / "b", restart_windows=True, **SHORT_WINDOWS)
    for ep in (0, 1):
        sess = [b for b in win[ep] if isinstance(b, ProfileBatch)]
        assert [type(b) for b in win[ep]] == [ProfileBatch, RestartWindowBatch] * len(base[ep])
        assert len(sess) == len(base[ep])
        for a, b in zip(base[ep], sess):
            assert a.ids == b.ids
            for f in ("lengths", "phi", "coolant", "ambient", "y", "mask"):
                assert torch.equal(getattr(a, f), getattr(b, f)), (ep, f)
    w0 = [b for b in win[0] if isinstance(b, RestartWindowBatch)]
    w1 = [b for b in win[1] if isinstance(b, RestartWindowBatch)]
    assert not np.array_equal(w0[0].draw.t0, w1[0].draw.t0) or not np.array_equal(w0[0].draw.s_mult, w1[0].draw.s_mult)
    # the windows read the epoch's augmented profiles: a window lane equals the session slice of that epoch
    aug_y = {b.ids[i]: b.y[i, :int(b.lengths[i])] for b in base[0] for i in range(len(b.ids))}
    it = w0[0]
    for i, (p, t0) in enumerate(zip(it.draw.pids, it.draw.t0)):
        n = int(it.batch.lengths[i])
        assert torch.equal(it.batch.y[i, :n], aug_y[int(p)][int(t0):int(t0) + n])


@pytest.mark.parametrize("hammerstein", [True, False])
def test_restart_initial_state(hammerstein):
    """Cold lanes = init_state('cold') at the window's first row; perturbed lanes = the state after step t0 - 1 of the
    full-session scan under the training init, s scaled (clamped to [0, 1] for Hammerstein), b shifted; no pending
    inputs; no gradient."""
    from test_sfan import randomize_
    from thermal.train.restart_windows import WindowSampler, restart_initial_state

    model = randomize_(_v3d(hammerstein=hammerstein, chunk=32), seed=3).double()
    inputs = _profiles(3, [900, 700, 1100], seed=5)
    smp = WindowSampler(ts_s=0.5, t0_min_s=30.0, tail_s=60.0, window_s=120.0, per_batch=6)
    lens = {p: i.length for p, i in inputs.items()}
    item = smp.build(inputs, smp.draw(smp.rng(0, 2), lens, smp.eligible(lens), model.cfg.K, model.state_width))
    item = type(item)(item.batch.to(dtype=torch.float64), item.draw,
                      None if item.prefix is None else item.prefix.to(dtype=torch.float64))
    d = item.draw
    assert d.perturbed.any() and (~d.perturbed).any()
    st = restart_initial_state(model, item, "oracle")
    assert st.u_prev is None and st.c_prev is None and not st.s.requires_grad and not st.b.requires_grad
    b = item.batch
    cold = model.init_state(b.phi[:, 0], b.coolant[:, 0], b.ambient[:, 0], "cold")
    for i, (p, t0) in enumerate(zip(d.pids, d.t0)):
        if not d.perturbed[i]:
            assert torch.equal(st.s[i], cold.s[i]) and torch.equal(st.b[i], cold.b[i]) and torch.equal(st.c[i], cold.c[i])
            continue
        inp = inputs[int(p)]
        f = lambda a: torch.as_tensor(a, dtype=torch.float64)[None]  # noqa: E731
        full = model.forward_profiles(f(inp.phi), f(inp.temps[:, 0]), f(inp.temps[:, 1]), None, init="oracle",
                                      y0=f(inp.y[0]), return_aux=True)
        s_own = full.aux["P_states"][0, t0 - 1] if hammerstein else None
        if not hammerstein:   # Wiener: s = the filtered phi; read it from a prefix run
            s_own = model.forward_profiles(f(inp.phi[:t0]), f(inp.temps[:t0, 0]), f(inp.temps[:t0, 1]), None,
                                           init="oracle", y0=f(inp.y[0])).final_state.s[0]
        s_exp = s_own * torch.as_tensor(d.s_mult[i])
        if hammerstein:
            s_exp = s_exp.clamp(0.0, 1.0)
        assert (st.s[i] - s_exp).abs().max().item() < 1e-9
        assert (st.b[i] - (full.aux["b"][0, t0 - 1] + torch.as_tensor(d.b_noise[i]))).abs().max().item() < 1e-9
        assert (st.c[i] - full.corrections[0, t0 - 1]).abs().max().item() < 1e-9
    if hammerstein:
        assert st.s.min() >= 0.0 and st.s.max() <= 1.0
    # the window forward from this state is finite and differentiable
    out = model.forward_profiles(b.phi, b.coolant, b.ambient, b.mask, init=st)
    out.y.sum().backward()
    assert torch.isfinite(out.y).all() and model.dyn.R.grad is not None


# ------------------------------------------------------------------------------------------------
# selection score A
# ------------------------------------------------------------------------------------------------
def test_grid_t0s_leave_one_minute():
    from thermal.train.restart_windows import grid_t0s

    assert grid_t0s(14656, 0.5) == [int(m * 120) for m in (0, 15, 30, 45, 60, 75, 90, 105, 120)]   # profile 71
    assert grid_t0s(1800 + 119, 0.5) == [0]               # 15 min + 59.5 s: t0 = 15 min leaves < 1 min
    assert grid_t0s(1800 + 120, 0.5) == [0, 1800]
    assert grid_t0s(100, 0.5) == []


def test_cold_restart_rows_match_oracle_restarts():
    """pm_linf_robust of the probe == sfan_runner.oracle_restarts with a cold state_fn (all states at T_b(t0)), the
    probe named; the breakdown follows eval.saved_state.window_metrics."""
    from test_sfan import randomize_
    from thermal.eval.metrics import compute_spike_mask, median5
    from thermal.eval.saved_state import window_metrics as startup_metrics
    from thermal.train.restart_windows import cold_restart_rows, grid_t0s
    from thermal.train.sfan_runner import oracle_restarts

    model = randomize_(_v3d(), seed=11)
    inp = _profiles(1, [8000], seed=13)[100]
    rows = cold_restart_rows(model, 100, inp.phi, inp.temps[:, 0], inp.temps[:, 1], inp.y, 0.5)
    t0s = grid_t0s(8000, 0.5)
    assert [r["t0"] for r in rows] == t0s == [0, 1800, 3600, 5400, 7200]
    assert [r["n_steps"] for r in rows] == [3600, 3600, 3600, 2600, 800]

    def cold(phi0, tc0, ta0, y0):
        return model.init_state(phi0, tc0, ta0, "cold")

    ref = oracle_restarts(model, inp, t0s, {"cold": cold}, horizon_s=1800.0)
    assert len(ref) == len(rows)
    for a, b in zip(rows, ref):
        assert a["t0"] == b["t0"] and abs(a["pm_linf_robust"] - b["pm_linf_robust"]) < 1e-9 and a["finite"]
    # breakdown of the first window by hand
    with torch.no_grad():
        f = lambda a: torch.as_tensor(a)[None]  # noqa: E731
        yh = model.forward_profiles(f(inp.phi[:3600]), f(inp.temps[:3600, 0]), f(inp.temps[:3600, 1]), None,
                                    init="cold").y[0, :, 0].double().numpy()
    ypm = inp.y[:, 0].astype(np.float64)
    m = startup_metrics(yh, ypm[:3600], median5(ypm)[:3600], compute_spike_mask(ypm)[:3600], 0.5)
    for w in ("0-1", "1-5", "5-20"):
        for k in ("mae", "max_abs", "max_under"):
            assert abs(rows[0][w][k] - m[w][k]) < 1e-9


def test_selection_score_parts_and_status():
    from thermal.train.restart_windows import breakdown_columns, breakdown_means, restart_score, selection_score

    rows = [{"finite": True, "pm_linf_robust": 2.0, "0-1": {"mae": 1.0, "max_abs": 2.0, "max_under": 0.5, "n": 120},
             "1-5": {"mae": 1.0, "max_abs": 2.0, "max_under": 0.5, "n": 480},
             "5-20": {"mae": np.nan, "max_abs": np.nan, "max_under": np.nan, "n": 0}},
            {"finite": True, "pm_linf_robust": 4.0, "0-1": {"mae": 3.0, "max_abs": 4.0, "max_under": -1.0, "n": 120},
             "1-5": {"mae": 3.0, "max_abs": 4.0, "max_under": 1.5, "n": 480},
             "5-20": {"mae": 2.0, "max_abs": 3.0, "max_under": 1.0, "n": 1800}}]
    assert restart_score(rows) == 3.0 and selection_score(5.0, 3.0) == 4.0
    bd = breakdown_means(rows)
    assert list(bd) == breakdown_columns()[2:] and bd["val_restart_0_1_mae"] == 2.0
    assert bd["val_restart_0_1_max_under"] == -0.25 and bd["val_restart_5_20_mae"] == 2.0     # windows that reach it
    assert restart_score([]) == math.inf and restart_score([{**rows[0], "finite": False}]) == math.inf
    assert selection_score(math.inf, 1.0) == math.inf and selection_score(1.0, math.inf) == math.inf


def test_restart_select_evaluator_hook():
    """The hook scores 1/2 base + 1/2 restart part, fills info and the stash; selection_evaluator swaps
    loop.evaluate_profiles only inside the block (also on an exception); a non-finite window gives +inf."""
    from test_sfan import randomize_
    from thermal.train import loop
    from thermal.train.adapters import ProfileArrays
    from thermal.train.restart_windows import breakdown_columns, cold_restart_rows, restart_score
    from thermal.train.sfan_runner import (Trainable, predict_inputs, restart_select_evaluator, selection_evaluator,
                                           _base_evaluate_profiles)

    model = randomize_(_v3d(), seed=17)
    inp = _profiles(1, [5000], seed=19)[100]
    prof = ProfileArrays(100, inp.phi, inp.y.astype(np.float64), {"coolant": inp.temps[:, 0], "ambient": inp.temps[:, 1]})
    wr = Trainable(model, 3e-3, 1e-2, 1e-4)
    cfg = loop.TrainConfig()
    pred = lambda m, p: predict_inputs(m.core, p, init="cold")  # noqa: E731
    stash: dict = {}
    hook = restart_select_evaluator(0.5, stash)
    score, info = hook(wr, pred, [prof], cfg)
    base, _ = _base_evaluate_profiles(wr, pred, [prof], cfg)
    rs = restart_score(cold_restart_rows(model, 100, inp.phi, inp.temps[:, 0], inp.temps[:, 1], inp.y, 0.5))
    assert math.isfinite(base) and abs(score - (0.5 * base + 0.5 * rs)) < 1e-9
    assert set(breakdown_columns()) <= set(info) and set(stash) == set(breakdown_columns())
    assert info["val_score_base"] == base and info["val_restart_linf_robust"] == rs
    with selection_evaluator(hook):
        assert loop.evaluate_profiles is hook
        with pytest.raises(RuntimeError):
            with selection_evaluator(hook):
                pass
    assert loop.evaluate_profiles is _base_evaluate_profiles
    with pytest.raises(KeyError):
        with selection_evaluator(hook):
            raise KeyError("x")
    assert loop.evaluate_profiles is _base_evaluate_profiles
    with selection_evaluator(None):
        assert loop.evaluate_profiles is _base_evaluate_profiles
    with torch.no_grad():
        model.dyn.R.fill_(float("nan"))
    s_bad, _ = hook(wr, pred, [prof], cfg)
    assert s_bad == math.inf


# ------------------------------------------------------------------------------------------------
# loss terms (start term, corr_l2)
# ------------------------------------------------------------------------------------------------
def _loss_inputs(B=3, T=3000, seed=0):
    g = torch.Generator().manual_seed(seed)
    target = 40.0 + torch.randn(B, T, 4, generator=g).cumsum(1) * 0.05
    pred = target + torch.randn(B, T, 4, generator=g) * 2.0
    mask = torch.ones(B, T, dtype=torch.bool)
    mask[1, 2000:] = False
    corr = torch.tanh(torch.randn(B, T, 4, generator=g))
    return pred, target, mask, corr


def test_start_and_corr_terms_default_off_and_round_trip():
    from thermal.losses.composite import CompositeLoss, LossConfig, load_loss_config, preset

    for v in ("v1", "v2", "v3", "v4"):
        assert "start_term" not in preset(v).to_dict() and "corr_l2" not in preset(v).to_dict()
    pred, target, mask, corr = _loss_inputs()
    loss = CompositeLoss(load_loss_config("v1"))
    loss.set_epoch(100)
    a, la = loss(pred, target, mask)
    b, lb = loss(pred, target, mask, window_ts_s=0.5, corrections=corr)        # off: the keywords change nothing
    assert torch.equal(a, b) and la == lb and "term/start_k" not in lb and "term/corr_l2" not in lb
    for f, block in (("v1-start", "start_term"), ("v1-corr-l2-001", "corr_l2"), ("v1-corr-l2-01", "corr_l2")):
        cfg = load_loss_config(f"configs/loss/{f}.yaml")
        d = cfg.to_dict()
        assert cfg.version == f and block in d and LossConfig.from_dict(d) == cfg
        base = load_loss_config("v1").to_dict()
        assert {k: v for k, v in d.items() if k not in (block, "version", "name", "status")} == \
               {k: v for k, v in base.items() if k not in ("version", "name", "status")}
    assert load_loss_config("configs/loss/v1-corr-l2-01.yaml").corr_l2.lambda_r == 0.1


def test_start_term_values_and_window_flag():
    from thermal.losses.composite import CompositeLoss, load_loss_config

    pred, target, mask, _ = _loss_inputs()
    v1 = CompositeLoss(load_loss_config("v1"))
    st = CompositeLoss(load_loss_config("configs/loss/v1-start.yaml"))
    for m in (v1, st):
        m.set_epoch(100)                                   # r = 1
    a, _ = v1(pred, target, mask)
    s_sess, l_sess = st(pred, target, mask)                # session batch: no term
    assert torch.equal(a, s_sess) and "term/start_k" not in l_sess
    s_win, l_win = st(pred, target, mask, window_ts_s=0.5)
    e = (pred - target)[..., 0].abs()
    per = torch.stack([e[i, :2400][mask[i, :2400]].mean() for i in range(3)])     # 1200 s at 0.5 s
    assert abs(l_win["term/start_k"] - float(per.mean())) < 1e-4
    a_win, _ = v1(pred, target, mask)
    assert abs(float(s_win - a_win) - float(per.mean())) < 1e-3                    # lambda_s 1, r 1
    per1 = torch.stack([e[i, :1200][mask[i, :1200]].mean() for i in range(3)])     # Ts = 1 s: 1200 steps
    _, l1 = st(pred, target, mask, window_ts_s=1.0)
    assert abs(l1["term/start_k"] - float(per1.mean())) < 1e-4
    st.set_epoch(0)                                        # warm-up: r = 0 -> logged, not added
    v1.set_epoch(0)
    s0, l0 = st(pred, target, mask, window_ts_s=0.5)
    assert torch.equal(s0, v1(pred, target, mask)[0]) and "term/start_k" in l0


def test_corr_l2_values_and_requirements():
    from thermal.losses.composite import CompositeLoss, load_loss_config

    pred, target, mask, corr = _loss_inputs()
    v1 = CompositeLoss(load_loss_config("v1"))
    cr = CompositeLoss(load_loss_config("configs/loss/v1-corr-l2-01.yaml"))
    for m in (v1, cr):
        m.set_epoch(100)
    with pytest.raises(ValueError):
        cr(pred, target, mask)
    loss, logs = cr(pred, target, mask, corrections=corr)
    per = torch.stack([(corr[i] ** 2).mean(-1)[mask[i]].mean() for i in range(3)])
    assert abs(logs["term/corr_l2"] - float(per.mean())) < 1e-5
    assert abs(float(loss - v1(pred, target, mask)[0]) - 0.1 * float(per.mean())) < 1e-3
    c2 = corr.clone().requires_grad_(True)
    cr(pred, target, mask, corrections=c2)[0].backward()
    assert c2.grad is not None and float(c2.grad[1, 2500:].abs().max()) == 0.0     # padded steps: no gradient


# ------------------------------------------------------------------------------------------------
# diagnostics: backbone only, correction share, state layout
# ------------------------------------------------------------------------------------------------
def test_backbone_is_the_model_with_zeroed_corrections():
    """y_lin of a forward pass == y of the same model whose correction head output is zeroed (here: the same weights in
    a corrections=False model): the corrections never feed the states."""
    from test_sfan import randomize_, synthetic_inputs
    from thermal.models.sfan import SFAN, SFANConfig

    model = randomize_(_v3d(), seed=23).double()
    nocorr = SFAN(SFANConfig.from_dict({**model.cfg.to_dict(), "corrections": False})).double()
    missing, unexpected = nocorr.load_state_dict(model.state_dict(), strict=False)
    assert not missing and all(k.startswith("net.head") for k in unexpected)
    phi, tc, ta, y0, mask = synthetic_inputs(2, 400, torch.float64, seed=24, lengths=[400, 250])
    for init in ("cold", "oracle-lsq"):
        a = model.forward_profiles(phi, tc, ta, mask, init=init, y0=y0)
        b = nocorr.forward_profiles(phi, tc, ta, mask, init=init, y0=y0)
        assert (a.y_lin - b.y).abs().max().item() < 1e-10
        assert (a.y - a.y_lin).abs().max().item() > 1e-3


def test_correction_share_and_backbone_metrics():
    from test_sfan import randomize_
    from thermal.eval.metrics import profile_metrics
    from thermal.train.sfan_runner import backbone_only_metrics, correction_share, predict_inputs

    model = randomize_(_v3d(), seed=29)
    inputs = list(_profiles(3, [3000, 2600, 2700], seed=31).values())
    share = correction_share(model, inputs)
    per = []
    for inp in inputs:
        _, out = predict_inputs(model, inp, init="oracle-lsq", return_aux=True)
        per.append(float(out.corrections[0, :, 0].abs().double().mean()) / model.cfg.r_max_k)
    assert abs(share - np.mean(per)) < 1e-6 and 0.0 < share <= 1.0
    assert correction_share(_v3d(corrections=False), inputs) == 0.0
    bb = backbone_only_metrics(model, inputs[:2], 0.5)
    assert set(bb) == {"definition", "cold", "oracle-lsq"}
    _, out = predict_inputs(model, inputs[0], init="cold", return_aux=True)
    m = profile_metrics(inputs[0].y[:, 0].astype(np.float64), out.y_lin[0, :, 0].double().numpy(), ts=0.5)
    got = bb["cold"]["per_profile"]["100"]["backbone"]
    assert abs(got["pm_mae"] - m["mae"]) < 1e-4 and abs(got["pm_linf"] - m["linf"]) < 1e-4
    assert set(bb["cold"]["backbone"]) == {"pm_mae", "pm_linf", "pm_linf_robust_after_burn_in"}


def test_state_layout_tags_and_load_check(tmp_path):
    from thermal.models.sfan import SFAN
    from thermal.models.spen import SPEN
    from thermal.train.sfan_runner import _load_base, check_state_layout, state_layout_tag

    v3d = _v3d()
    assert v3d.n_state == 73 and state_layout_tag(v3d) == "v3d-73"
    assert state_layout_tag(_v3d(r_max_k=5.0)) == "v3d-73" and state_layout_tag(_v3d(beta_slow=1.0986)) == "v3d-73"
    assert state_layout_tag(SFAN()) == "sfan-55-s32-b8-c5-u5-cp5"
    assert state_layout_tag(_v3d(drift=True, drift_gain_schedule="init")) == "sfan-77-s48-b8-c5-e1-q1-u7-cp5-d2"
    assert state_layout_tag(_v3d(K=10, tau0_init_s=None)) == "sfan-87-s60-b10-c5-u7-cp5"
    assert state_layout_tag(SPEN()) is None
    check_state_layout(v3d, None)
    check_state_layout(v3d, "v3d-73")
    with pytest.raises(ValueError, match="state layout mismatch"):
        check_state_layout(v3d, "sfan-77-s48-b8-c5-e1-q1-u7-cp5-d2")
    run = tmp_path / "run"
    run.mkdir()
    torch.save({"state_dict": v3d.state_dict(), "arch": "sfan", "config": v3d.cfg.to_dict(),
                "state_layout": "sfan-87-s60-b10-c5-u7-cp5"}, run / "model.pt")
    with pytest.raises(ValueError, match="state layout mismatch"):
        _load_base(run)
    torch.save({"state_dict": v3d.state_dict(), "arch": "sfan", "config": v3d.cfg.to_dict(),
                "state_layout": "v3d-73"}, run / "model.pt")
    (run / "learned_constants.json").write_text(json.dumps({"state_layout": "v3d-55"}))
    with pytest.raises(ValueError, match="learned_constants"):
        _load_base(run)
    (run / "learned_constants.json").write_text(json.dumps({"state_layout": "v3d-73"}))
    (run / "config.yaml").write_text("spec: {variant: x}\n")
    m, spec, _ = _load_base(run)
    assert spec == {"variant": "x"} and state_layout_tag(m) == "v3d-73"


# ------------------------------------------------------------------------------------------------
# slow-pole schedule range (SFANConfig.beta_slow)
# ------------------------------------------------------------------------------------------------
LN3 = math.log(3.0)


def test_beta_slow_default_off_config_unchanged():
    from thermal.models.sfan import SFAN, SFANConfig

    d = SFANConfig().to_dict()
    assert "beta_slow" not in d and "beta_slow_from" not in d
    assert set(SFAN().state_dict()) == set(SFAN(beta_slow=LN3).state_dict())       # non-persistent buffer
    c = SFANConfig(beta_slow=LN3, beta_slow_from=6)
    assert c.to_dict()["beta_slow"] == LN3 and SFANConfig.from_dict(c.to_dict()) == c
    assert c.beta_per_pole == (math.log(2.0),) * 6 + (LN3,) * 2
    with pytest.raises(ValueError):
        SFANConfig(beta_slow=LN3, beta_slow_from=8)
    with pytest.raises(ValueError):
        SFANConfig(beta_slow=0.0)


def test_beta_slow_equal_to_beta_is_the_uniform_path():
    from test_sfan import randomize_, synthetic_inputs

    a = randomize_(_v3d(), seed=37)
    b = _v3d(beta_slow=a.cfg.beta, beta_slow_from=5)
    b.load_state_dict(a.state_dict())
    phi, tc, ta, y0, mask = synthetic_inputs(2, 500, torch.float32, seed=38)
    with torch.no_grad():
        ya = a.forward_profiles(phi, tc, ta, mask, init="oracle-lsq", y0=y0, return_aux=True)
        yb = b.forward_profiles(phi, tc, ta, mask, init="oracle-lsq", y0=y0, return_aux=True)
    assert torch.equal(ya.aux["log_a"], yb.aux["log_a"]) and torch.equal(ya.y, yb.y)


def test_beta_slow_widens_only_the_slow_poles():
    from thermal.data.features import physical_scaling_stats
    from thermal.export.sfan_export import M55Reference, m55_constants
    from thermal.train.sfan_runner import learned_constants

    uni = _v3d()
    slow = _v3d(beta_slow=LN3, beta_slow_from=5)
    slow.load_state_dict(uni.state_dict())
    K = uni.cfg.K
    with torch.no_grad():
        tau0 = uni.dyn.tau0().double()
        for g in (torch.ones(K), -torch.ones(K)):
            tu = (-uni.cfg.ts_s / uni.dyn.log_a(g)).double()
            ts = (-slow.cfg.ts_s / slow.dyn.log_a(g)).double()
            assert torch.equal(tu[:5], ts[:5])
            assert torch.allclose(ts[5:], tau0[5:] * math.exp(float(g[0]) * LN3), rtol=1e-5)
            assert torch.allclose(tu[5:], tau0[5:] * math.exp(float(g[0]) * math.log(2.0)), rtol=1e-5)
    lc_u = learned_constants(uni, physical_scaling_stats())
    lc_s = learned_constants(slow, physical_scaling_stats())
    lo_u, lo_s = np.asarray(lc_u["tau_bounds_s"]["min"]), np.asarray(lc_s["tau_bounds_s"]["min"])
    hi_u, hi_s = np.asarray(lc_u["tau_bounds_s"]["max"]), np.asarray(lc_s["tau_bounds_s"]["max"])
    assert np.allclose(lo_u[:5], lo_s[:5]) and (lo_s[5:] < lo_u[5:]).all() and (hi_s[5:] > hi_u[5:]).all()
    assert "beta_per_pole" not in lc_u and lc_s["beta_per_pole"] == list(slow.cfg.beta_per_pole)
    # M55 constants carry the per-pole beta; the reference poles equal the model's
    cu, cs = m55_constants(uni), m55_constants(slow)
    assert np.ndim(cu["beta"]) == 0 and np.shape(cs["beta"]) == (K,)
    ref = M55Reference(m55_constants(slow, round_float32=False))
    g = np.linspace(-0.9, 0.9, K)
    la, _ = ref.poles(g)
    with torch.no_grad():
        lm = slow.double().dyn.log_a(torch.as_tensor(g)).numpy()
    assert np.allclose(la, lm, rtol=1e-9)


# ------------------------------------------------------------------------------------------------
# variants and smoke runs
# ------------------------------------------------------------------------------------------------
def test_step15_variants():
    from thermal.train.sfan_runner import REPO_ROOT, STEP15_VARIANTS, RunSpec, build_model

    names = ["s15-restart", "s15-restart-start", "s15-corr-l2-001", "s15-corr-l2-01", "s15-corr-r5", "s15-underhot05",
             "s15-underhot1", "s15-beta-ln3", "s15-beta-slow-ln3"]
    assert list(STEP15_VARIANTS) == names
    torch.manual_seed(0)
    base = build_model(RunSpec.from_variant("v3d-v1"))
    for v in names:
        spec = RunSpec.from_variant(v)
        assert spec.epochs == spec.min_epochs == 800 and spec.variant == v and spec.run_name("oracle").startswith(
            f"sfan__{v}__C__oracle")
        assert (REPO_ROOT / spec.loss).exists() and (REPO_ROOT / spec.model_yaml).exists()
        assert spec.restart_windows == (v.startswith("s15-restart")) and spec.select_score == (
            "restart" if v.startswith("s15-restart") else "base")
        torch.manual_seed(0)
        m = build_model(spec)
        assert m.param_counts() == base.param_counts()             # same seed -> same initial weights as the base
        if v not in ("s15-corr-r5", "s15-beta-ln3", "s15-beta-slow-ln3"):
            assert all(torch.equal(a, b) for a, b in zip(m.state_dict().values(), base.state_dict().values()))
    assert build_model(RunSpec.from_variant("s15-corr-r5")).cfg.r_max_k == 5.0
    assert build_model(RunSpec.from_variant("s15-beta-ln3")).cfg.beta == LN3
    sl = build_model(RunSpec.from_variant("s15-beta-slow-ln3")).cfg
    assert sl.beta_slow == LN3 and sl.beta_slow_from == 5 and sl.beta == math.log(2.0)
    assert RunSpec.from_variant("s15-restart-start").loss == "configs/loss/v1-start.yaml"
    assert RunSpec().restart_windows is False and RunSpec().select_score == "base"


def test_restart_arm_smoke_run(real_profiles, tmp_path):
    """s15-restart-start, two epochs, short windows: window batches trained (win/ terms with the start term, none on
    session batches), score A selects, log.csv carries the breakdown columns, metrics.json the diagnostics."""
    from thermal.train.logging import read_log
    from thermal.train.restart_windows import breakdown_columns

    calls, _, res, spec = record_smoke(tmp_path, "s15-restart-start", truncate=3000, **SHORT_WINDOWS)
    starts = [("term/start_k" in lg) for _, lg in calls]
    assert starts == [False, True] * (len(calls) // 2) and len(calls) == 8      # 2 session + 2 window batches / epoch
    prim = tmp_path / spec.primary_name
    log = read_log(prim / "log.csv")
    assert list(log[0])[-len(breakdown_columns()):] == breakdown_columns()
    for row in log:
        assert row["n_batches"] == "4"
        base, rs, score = float(row["val_score_base"]), float(row["val_restart_linf_robust"]), float(row["val_score"])
        assert abs(score - (0.5 * base + 0.5 * rs)) < 1e-3 * max(1.0, score)
    terms = (prim / "train_terms.csv").read_text().splitlines()[0].split(",")
    assert "win/term/start_k" in terms and "term/start_k" not in terms and "win/loss" in terms
    for tag in ("oracle", "cold", "oracle-pm"):
        met = json.loads((tmp_path / spec.run_name(tag) / "metrics.json").read_text())
        assert list(met)[-3:] == ["state_layout", "correction_share", "backbone_only"]
        assert met["state_layout"] == "v3d-73" and 0.0 <= met["correction_share"] <= 1.0
        assert set(met["backbone_only"]["cold"]["per_profile"]) == {"71"}
    assert math.isfinite(res["_done"]["train_time_s"])
    lc = json.loads((prim / "learned_constants.json").read_text())
    ck = torch.load(prim / "model.pt", weights_only=False)
    assert lc["state_layout"] == ck["state_layout"] == "v3d-73"


def test_corr_l2_arm_smoke_run(real_profiles, tmp_path):
    calls, _, _, spec = record_smoke(tmp_path, "s15-corr-l2-01")
    assert all("term/corr_l2" in lg and lg["term/corr_l2"] >= 0.0 for _, lg in calls)
    log = (tmp_path / spec.primary_name / "log.csv").read_text().splitlines()[0]
    assert log.endswith("n_nonfinite_loss")                               # base selection: no trailing columns
