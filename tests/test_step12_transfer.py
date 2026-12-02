"""Step 12 (two-motor transfer): dataset loaders and contracts, splits, phi, the SFAN output / phi
generalisation (2 and 10 outputs, Ts = 1 s), the anchors, and the unchanged measures_v2 default.

Real-data tests skip when ``data/processed/<dataset>/`` (``scripts/12_transfer.py prepare``) or the raw CSVs are
absent; the model tests are synthetic."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from thermal.data import external
from thermal.data.load import REPO_ROOT
from thermal.models.sfan import SFAN, SFANConfig

from test_sfan import randomize_, synthetic_inputs

CFG = REPO_ROOT / "configs" / "model"


def _have(ds: str) -> bool:
    return (external.DATASETS[ds].processed_path / "profiles.npz").exists()


def _raw(ds: str) -> bool:
    return external.DATASETS[ds].raw_path.exists()


need_rwth = pytest.mark.skipif(not _have("rwth"), reason="data/processed/rwth not built")
need_hust = pytest.mark.skipif(not _have("hust"), reason="data/processed/hust not built")


# ------------------------------------------------------------------------------------------------
# loaders
# ------------------------------------------------------------------------------------------------
@need_rwth
def test_rwth_rows_grid_and_columns():
    meta = external.load_meta("rwth")
    prof = external.load_profiles("rwth")
    assert sorted(prof) == list(range(1, 39))
    assert sum(v["n_raw"] for v in meta["profiles"].values()) == 136_452          # raw rows (audit)
    assert meta["n_rows"] == sum(a.shape[0] for a in prof.values()) == 136_598    # 1-s grid
    ds = external.DATASETS["rwth"]
    for pid, a in prof.items():
        m = meta["profiles"][str(pid)]
        assert a.dtype == np.float32 and a.shape[1] == len(ds.columns) and np.isfinite(a).all()
        assert np.array_equal(a[:, ds.col("ambient")], a[:, ds.col("coolant")])          # ambient := coolant
        if m["resampled"]:
            assert a.shape[0] == int(np.floor(m["t_end_s"] - m["t0_s"] + 1e-9)) + 1
        else:
            assert a.shape[0] == m["n_raw"]
    resampled = sorted(int(p) for p, v in meta["profiles"].items() if v["resampled"])
    assert resampled == [1, 2, 3, 4, 5, 6, 7, 8, 9, 12]
    assert meta["profiles"]["12"]["ten_second_file"] and meta["profiles"]["12"]["n"] == 921
    assert {int(p) for p, v in meta["profiles"].items() if v["fragment"]} == {14, 23}


@need_rwth
@pytest.mark.skipif(not _raw("rwth"), reason="raw RWTH CSVs absent")
def test_rwth_resampling_of_a_jittered_and_the_10s_file():
    import pandas as pd

    ds = external.DATASETS["rwth"]
    prof = external.load_profiles("rwth")
    for pid in (5, 12):
        df = pd.read_csv(ds.raw_path / f"{pid:03d}.csv")
        t = df["time"].to_numpy(float)
        grid = t[0] + np.arange(prof[pid].shape[0], dtype=float)
        for c in ("i", "motor_speed", "coolant", "rotor", "stator"):
            ref = np.interp(grid, t, df[c].to_numpy(float))
            assert np.allclose(prof[pid][:, ds.col(c)], ref, atol=1e-4 * max(1.0, np.abs(ref).max())), (pid, c)
    # the 10-s file starts at its first raw sample; native 1.0001-s files are kept row for row
    df = pd.read_csv(ds.raw_path / "012.csv")
    assert prof[12].shape[0] == 921 and np.isclose(prof[12][0, ds.col("rotor")], df["rotor"].iloc[0])
    for pid in (32, 34, 25):
        df = pd.read_csv(ds.raw_path / f"{pid:03d}.csv")
        for c in ("i", "motor_speed", "coolant", "rotor", "stator"):
            assert np.array_equal(prof[pid][:, ds.col(c)], df[c].to_numpy(np.float32)), (pid, c)


@need_hust
def test_hust_rows_and_column_mapping():
    meta = external.load_meta("hust")
    prof = external.load_profiles("hust")
    ds = external.DATASETS["hust"]
    assert sorted(prof) == list(range(16)) and meta["n_rows"] == 97_725
    for a in prof.values():
        assert np.isfinite(a).all()
        aw = 0.5 * (a[:, ds.col("activewind_1")].astype(float) + a[:, ds.col("activewind_2")])
        assert np.allclose(a[:, ds.col("active_wind")], aw, atol=1e-4)
        st = 0.5 * (a[:, ds.col("slotbottom")].astype(float) + a[:, ds.col("outer_yoke")])
        assert np.allclose(a[:, ds.col("stator")], st, atol=1e-4)
    assert meta["saturated_samples"] == {"u_d": [[4, 1013]], "u_d|u_q": [[4, 1013]]}      # one glitch sample
    x = external.saturate(prof[4], ds)
    assert np.isclose(np.hypot(x[1013, ds.col("u_d")], x[1013, ds.col("u_q")]), 180.0)
    assert np.array_equal(np.delete(x, 1013, 0), np.delete(prof[4].astype(np.float64), 1013, 0))
    if _raw("hust"):
        import pandas as pd

        df = pd.read_csv(ds.raw_path / "id_3.csv")
        for c, src in (("u_d", "Ud"), ("u_q", "Uq"), ("i_d", "IdFbk"), ("i_q", "IqFbk"), ("i_d_ref", "IdRef"),
                       ("motor_speed", "speed"), ("coolant", "water_outlet"), ("ambient", "ambient"), ("rotor", "rotor")):
            assert np.allclose(prof[3][:, ds.col(c)], df[src].to_numpy(np.float32)), c


@need_rwth
@need_hust
def test_prepare_is_deterministic(tmp_path):
    for name in ("rwth", "hust"):
        if not _raw(name):
            pytest.skip("raw CSVs absent")
        s = external.prepare(name, out_dir=tmp_path / name)
        ref = json.loads((external.DATASETS[name].processed_path / "fingerprint.json").read_text())
        assert s["fingerprint"] == ref["all"], name


# ------------------------------------------------------------------------------------------------
# splits
# ------------------------------------------------------------------------------------------------
@need_rwth
def test_rwth_splits():
    folds = external.load_folds("rwth")                       # load_splits re-validates disjoint roles + coverage
    assert set(folds) == {"paper", "paper-b", "cv0", "cv1", "cv2", "cv3", "cv4"}
    p = folds["paper"]
    assert p.test == (32, 34) and p.val == (25,) and p.hpo == () and {12, 14, 23} <= set(p.train)
    b = folds["paper-b"]                                       # post-pilot addition (§0.10): 25 trains, 20 validates
    assert b.test == (32, 34) and b.val == (20,) and b.hpo == () and {12, 14, 23, 25} <= set(b.train)
    assert len(b.train) == len(p.train) == 35 and set(b.train) ^ set(p.train) == {20, 25}
    tests = [set(folds[f"cv{k}"].test) for k in range(5)]
    eligible = set(range(1, 39)) - {32, 34, 12, 14, 23}
    assert set().union(*tests) == eligible and sum(len(t) for t in tests) == len(eligible) == 33
    for k in range(5):
        f = folds[f"cv{k}"]
        assert f.hpo == (32, 34) and not ({12, 14, 23} & set(f.test)) and not (set(f.val) & set(f.test))
    for f in folds.values():                                   # fragments / 10-s file never tested
        assert not ({12, 14, 23} & set(f.test))


@need_hust
def test_hust_splits():
    folds = external.load_folds("hust")
    r = folds["released"]
    assert r.test == (6, 15) and r.val == (13,) and r.hpo == (14,) and 14 not in r.train
    assert set(r.train) == set(range(16)) - {6, 13, 14, 15}
    tests = [set(folds[f"cv{k}"].test) for k in range(7)]
    assert all(len(t) == 2 for t in tests) and set().union(*tests) == set(range(16)) - {6, 15}
    for k in range(7):
        f = folds[f"cv{k}"]
        assert f.hpo == (6, 15) and 14 in set(f.train) | set(f.test) and not (set(f.val) & set(f.test))
    assert folds["cv5"].val == (11,) and all(folds[f"cv{k}"].val == (13,) for k in range(7) if k != 5)


# ------------------------------------------------------------------------------------------------
# phi contracts
# ------------------------------------------------------------------------------------------------
@need_rwth
@need_hust
def test_phi_in_unit_range_and_copper_channel():
    for name in ("rwth", "hust"):
        ds = external.DATASETS[name]
        st = external.scaling_stats(ds)
        i2 = ds.phi_names.index("i_s2")
        for a in external.load_profiles(name).values():
            phi = external.scaled_phi(a, ds, st)
            assert np.abs(phi).max() <= 1.0 + 1e-12
            if name == "rwth":
                ii = ds.phi_names.index("i")
                assert np.allclose(phi[:, i2], phi[:, ii] ** 2, rtol=0, atol=1e-12)          # i_s2 = i~^2
            else:
                x = external.saturate(a, ds)
                ref = (x[:, ds.col("i_d")] ** 2 + x[:, ds.col("i_q")] ** 2) / 400.0 ** 2
                assert np.allclose(phi[:, i2], ref, atol=1e-12)


@need_rwth
def test_s1_channel_only_in_the_s1_variant():
    from thermal.train.sfan_runner import RunSpec, run_context

    a = external.load_profiles("rwth")[25]
    ia = run_context(RunSpec.from_variant("v3d-rwth-A")).prepare(a, 25)
    i1 = run_context(RunSpec.from_variant("v3d-rwth-S1")).prepare(a, 25)
    assert ia.phi.shape[1] == 7 and i1.phi.shape[1] == 8
    assert np.array_equal(ia.phi, i1.phi[:, :7]) and ia.y.shape[1] == 2
    ds = external.DATASETS["rwth"]
    assert np.allclose(i1.phi[:, 7], a[:, ds.col("stator")] / 180.0, atol=1e-6)        # slew 2 K/step does not bite


# ------------------------------------------------------------------------------------------------
# SFAN generalisation (synthetic)
# ------------------------------------------------------------------------------------------------
def _cfg(name: str, **kw) -> SFANConfig:
    d = SFANConfig.from_yaml(CFG / f"sfan_v3d_{name}.yaml").to_dict()
    d.update(kw)
    return SFANConfig.from_dict(d)


def _phi7(B: int, T: int, seed: int = 0):
    phi, tc, ta, y0, mask = synthetic_inputs(B, T, torch.float64, seed=seed)
    p7 = phi[..., :7].clone()
    p7[..., 2] = p7[..., 0] ** 2                                # i_s2 = i~^2 (RWTH index 2)
    return p7, tc, tc.clone(), y0, mask


def test_config_generalisation_and_shapes():
    for name, n_out, n_phi in (("rwth", 2, 7), ("rwth_s1", 2, 8), ("hust4", 4, 14), ("hust10", 10, 14)):
        c = _cfg(name)
        m = SFAN(c)
        assert c.ts_s == 1.0 and c.n_phi == n_phi and len(c.outputs) == n_out and c.outputs[0] == "rotor"
        assert c.query_names == c.outputs and c.margin_query == "rotor"                # margin row = row 0
        assert m.dyn.point_rows == list(range(n_out)) and tuple(m.dyn.R.shape[:1]) == (n_out,)
        assert m.net.head.out.out_features == n_out + 1 and m.net.head.out.in_features == 10    # dense width 10
        assert c.max_exponent > c.chunk * c.ts_s / c.tau_min_eff_s
    # measures_v2 defaults are unchanged
    d = SFANConfig()
    assert d.phi_names is None and d.output_names is None and d.query_names == ("pm", "sw", "st", "sy")
    assert SFAN().sensor_row == 1 and SFAN().dyn.point_rows == [0, 1, 2, 3]


@pytest.mark.parametrize("name", ["rwth", "hust10"])
def test_forward_backward_n_outputs(name):
    torch.manual_seed(0)
    c = _cfg(name)
    m = randomize_(SFAN(c), seed=3).double()
    if name == "rwth":
        phi, tc, ta, y0, mask = _phi7(3, 200)
        y0 = y0[:, :2]
    else:
        phi, tc, ta, y0, mask = synthetic_inputs(3, 200, torch.float64, seed=1)
        y0 = torch.cat([y0, y0, y0[:, :2]], dim=1)
    out = m.forward_profiles(phi, tc, ta, mask, init="oracle-lsq", y0=y0)
    n = len(c.outputs)
    assert out.y.shape == (3, 200, n) and out.margin.shape == (3, 200) and out.corrections.shape[-1] == n + 1
    assert torch.allclose(out.upper(), out.y[..., 0] + out.margin)
    loss = (out.y ** 2).mean() + out.margin.mean()
    loss.backward()
    grads = [p.grad for p in m.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert float(m.dyn.R.grad.abs().sum()) > 0


def _ridge_ref(m: SFAN, tc, ta, y0, lam: float) -> np.ndarray:
    """numpy b = T_b 1 + Pi^T (Pi Pi^T + lam I)^-1 (y0 - T_b) (loss states 0 at the oracle init)."""
    Pi = m.dyn.pi().numpy()
    tb = m.dyn.boundary(tc[:, 0], ta[:, 0]).numpy()
    r = y0.numpy() - tb[:, None]
    return tb[:, None] + (Pi.T @ np.linalg.solve(Pi @ Pi.T + lam * np.eye(Pi.shape[0]), r.T)).T


@torch.no_grad()
def test_lsq_init_reproduces_measured_rows():
    """O <= K: the lsq rule is the same ridge formula for 2, 4 (measures_v2) and 4 (hust4) outputs and, as the ridge
    vanishes, reproduces every measured output at t = 0 exactly; O = 10 > K = 8: it is exactly the ridge-regularised
    least-squares formula (numpy), close to the least-squares fit, not an exact match (pre-registration §0.1)."""
    for name, n in (("rwth", 2), ("hust4", 4), (None, 4)):
        for lam in (1e-3, 1e-10):
            kw = {"oracle_ridge": lam}
            m = randomize_(SFAN(_cfg(name, **kw)) if name else SFAN(**kw), seed=5).double()
            phi, tc, ta, y0, _ = (_phi7(4, 5) if name == "rwth" else synthetic_inputs(4, 5, torch.float64, seed=2))
            y0 = y0[:, :n]
            st = m.init_state(phi[:, 0], tc[:, 0], ta[:, 0], "oracle-lsq", y0)
            assert np.allclose(st.b.numpy(), _ridge_ref(m, tc, ta, y0, lam), atol=1e-6), (name, lam)
            if lam < 1e-6:
                assert torch.allclose(m.dyn.spine(m.loss_states(st.s), st.b), y0, atol=1e-5), name
    phi, tc, ta, y0, _ = synthetic_inputs(4, 5, torch.float64, seed=2)
    y0 = torch.cat([y0, y0 + 1.0, y0[:, :2] - 2.0], dim=1)
    for lam in (1e-3, 1e-10):
        m = randomize_(SFAN(_cfg("hust10", oracle_ridge=lam)), seed=5).double()
        st = m.init_state(phi[:, 0], tc[:, 0], ta[:, 0], "oracle-lsq", y0)
        assert np.allclose(st.b.numpy(), _ridge_ref(m, tc, ta, y0, lam), atol=1e-6)
        Pi = m.dyn.pi().numpy()
        tb = m.dyn.boundary(tc[:, 0], ta[:, 0]).numpy()
        fit, r = st.b.numpy() @ Pi.T, y0.numpy() - tb[:, None]
        lstsq = tb[:, None] + np.linalg.lstsq(Pi, r.T, rcond=None)[0].T @ Pi.T     # rank 8: cannot match 10 nodes
        assert np.abs(lstsq - y0.numpy()).max() > 0.1
        if lam < 1e-6:
            assert np.abs(fit - lstsq).max() < 1e-4                                # the least-squares fit


@torch.no_grad()
def test_ts1_scan_equals_step_loop():
    for name in ("rwth", "hust10"):
        m = randomize_(SFAN(_cfg(name, chunk=64)), seed=7).double()
        if name == "rwth":
            phi, tc, ta, y0, mask = _phi7(2, 300, seed=4)
            y0 = y0[:, :2]
        else:
            phi, tc, ta, y0, mask = synthetic_inputs(2, 300, torch.float64, seed=4)
            y0 = torch.cat([y0, y0, y0[:, :2]], dim=1)
        mask[1, 230:] = False
        for init in ("cold", "oracle-lsq"):
            a = m.forward_profiles(phi, tc, ta, mask, init=init, y0=y0).y
            b = m.forward_step_loop(phi, tc, ta, mask, init=init, y0=y0).y
            assert torch.allclose(a[0], b[0], atol=1e-9) and torch.allclose(a[1, :230], b[1, :230], atol=1e-9), name


def test_runner_registry_and_loss_weights():
    from thermal.train.sfan_runner import STEP12_VARIANTS, RunSpec, build_loss, model_config_dict, train_config, ts_of

    assert set(STEP12_VARIANTS) == {"v3d-rwth-A", "v3d-rwth-S1", "v3d-hust4", "v3d-hust10", "v3d-hust10b"}
    for v in STEP12_VARIANTS:
        s = RunSpec.from_variant(v)
        assert s.epochs == s.min_epochs == 800 and s.dg.tag == "dg-slew2" and ts_of(s) == 1.0
        assert train_config(s).metric_ts_s == 1.0
        _, lc = build_loss(s)
        n = len(SFANConfig.from_yaml(REPO_ROOT / s.model_yaml).outputs)
        assert lc.targets.weights == [1.0] + [0.1 if v == "v3d-hust10b" else 0.3] * (n - 1)
    a, b = RunSpec.from_variant("v3d-hust10"), RunSpec.from_variant("v3d-hust10b")      # same model, other weights
    assert SFANConfig.from_dict(model_config_dict(a)).to_dict() == SFANConfig.from_dict(model_config_dict(b)).to_dict()
    d = RunSpec()
    assert d.dataset == "measures_v2" and ts_of(d) == 0.5 and train_config(d).metric_ts_s == 0.5
    assert build_loss(d)[1].targets.weights == [1.0, 0.3, 0.3, 0.3]


def test_matrix_has_114_runs():
    import importlib.util

    spec = importlib.util.spec_from_file_location("s12", REPO_ROOT / "scripts" / "12_transfer.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cmds = mod.matrix_commands()
    assert len(cmds) == 114 and len(set(cmds)) == 114                 # 84 pre-registered + 6 paper-b + 24 hust10b
    assert sum("--dataset rwth" in c for c in cmds) == 42 and sum("--dataset hust" in c for c in cmds) == 72
    assert sum("--fold paper-b" in c for c in cmds) == 6 and sum("v3d-hust10b" in c for c in cmds) == 24


def test_matrix_run_appends_to_existing_logs(tmp_path, monkeypatch):
    """``matrix --run`` must not overwrite an earlier log of a run (e.g. the timing cell rerun as 'done already')."""
    import importlib.util
    import subprocess

    spec = importlib.util.spec_from_file_location("s12", REPO_ROOT / "scripts" / "12_transfer.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    log = tmp_path / "rwth_paper_v3d-rwth-A_0.log"
    log.write_text("earlier timing run\n", encoding="utf-8")
    def fake_call(cmd, stdout=None, **kw):
        stdout.write("done already\n")
        return 0

    monkeypatch.setattr(subprocess, "call", fake_call)
    assert mod.run_matrix("cpu", 1, 1, "--dataset rwth --fold paper --variant v3d-rwth-A --seed 0", tmp_path) == 0
    text = log.read_text(encoding="utf-8")
    assert text.startswith("earlier timing run\n") and text.rstrip().endswith("done already")


def test_measures_v2_run_context_unchanged():
    from thermal.data.features import physical_scaling_stats
    from thermal.train.sfan_runner import RunSpec, run_context

    ctx = run_context(RunSpec.from_variant("v3d-v1"))
    ref = physical_scaling_stats()
    assert ctx.ts == 0.5 and ctx.targets == ("pm", "stator_winding", "stator_tooth", "stator_yoke")
    assert ctx.stats.names == ref.names and np.array_equal(ctx.stats.scale, ref.scale)


def test_golden_default_forward_unchanged():
    from _golden import assert_golden
    from test_step10_feedback import GOLDEN, GOLDEN_PLATFORM, golden_outputs

    if not GOLDEN.exists():
        pytest.skip("golden file missing")
    ref = np.load(GOLDEN)
    new = golden_outputs()
    for k in ref.files:
        assert_golden(new[k], ref[k], "forward", GOLDEN_PLATFORM, k)


# ------------------------------------------------------------------------------------------------
# anchors
# ------------------------------------------------------------------------------------------------
@need_hust
def test_shipped_lptn_reproduces_the_audit():
    """Pooled rotor error of the shipped third-order LPTN over all 16 sessions = the audit's 27.93 K² / 3.48 / 18.71 K."""
    from thermal.train.transfer import concat_metrics, lptn_evals

    evals, preds = lptn_evals(None)
    assert len(evals) == 16 and sum(p.y.shape[0] for p in evals) == 97_725
    m = concat_metrics([(p.y, preds[p.pid]) for p in evals], 0)
    assert round(m["mse"], 2) == 27.93 and round(m["mae"], 2) == 3.48 and round(m["linf"], 2) == 18.71
    ev6, pr6 = lptn_evals("released")
    six = [p for p in ev6 if p.pid == 6][0]
    assert round(concat_metrics([(six.y, pr6[6])], 0)["linf"], 1) == 2.6              # audit table, id_6


@need_rwth
def test_ridge_features_shapes():
    from thermal.train.transfer import ridge_features

    a = external.load_profiles("rwth")[25]
    X = ridge_features(a, external.DATASETS["rwth"])
    assert X.shape == (a.shape[0], 6 * 8 + 8) and np.isfinite(X).all()
    if _have("hust"):
        b = external.load_profiles("hust")[13]
        assert ridge_features(b, external.DATASETS["hust"]).shape == (b.shape[0], 8 * 8 + 16)
