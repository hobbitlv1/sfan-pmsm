"""Step 5b: detached margin path, stage-2 margin head, what-if chaining, version-Q scoring plumbing, runner artefacts
(§19, §23; reports/step5b_versions_QF.md)."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from thermal.data.load import REPO_ROOT
from thermal.losses.pinball import pinball_loss
from thermal.models.sfan import SFAN, SFANConfig, export_cell

V3D = REPO_ROOT / "configs" / "model" / "sfan_v3d.yaml"
V3D_Q = REPO_ROOT / "configs" / "model" / "sfan_v3d_q.yaml"


def randomize_(model: torch.nn.Module, seed: int = 0) -> torch.nn.Module:
    """Random non-trivial values for every parameter (as tests/test_sfan.py)."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            r = torch.randn(p.shape, generator=gen, dtype=torch.float64).to(p.dtype)
            if name.endswith("delta"):
                p.add_(0.1 * r)
            elif name.endswith(".R"):
                p.copy_(1.0 + 2.0 * r)
            elif name.endswith("varpi"):
                p.copy_(1.5 * r)
            elif name.endswith("eta"):
                p.copy_(-1.0 + 0.5 * r)
            else:
                p.copy_(0.5 * r)
    return model


def synth(B: int = 2, T: int = 300, seed: int = 0, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    phi = (0.6 * torch.rand(B, T, 14, generator=g) - 0.1).to(dtype)
    tc = (40.0 + 5.0 * torch.rand(B, T, generator=g)).to(dtype)
    ta = (25.0 + torch.rand(B, T, generator=g)).to(dtype)
    y = (60.0 + 10.0 * torch.rand(B, T, 4, generator=g)).to(dtype)
    return phi, tc, ta, y


def pair(attention: bool, seed: int = 1):
    """(legacy model, detached model) with identical weights."""
    cfg = SFANConfig.from_yaml(V3D)
    cfg = SFANConfig.from_dict({**cfg.to_dict(), "attention": attention})
    legacy = randomize_(SFAN(cfg), seed)
    det = SFAN(SFANConfig.from_dict({**cfg.to_dict(), "margin_detach": True}))
    det.load_state_dict(legacy.state_dict())
    return legacy, det


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), REPO_ROOT / "scripts" / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------------------------------------
# 1. detached margin path
# ----------------------------------------------------------------------------------------------
def test_v3d_q_config_is_v3d_plus_margin_detach():
    a, b = SFANConfig.from_yaml(V3D_Q).to_dict(), SFANConfig.from_yaml(V3D).to_dict()
    assert {k for k in a if a[k] != b[k]} == {"margin_detach"} and a["margin_detach"] is True
    assert SFANConfig().margin_detach is False                       # legacy behaviour stays the default


@pytest.mark.parametrize("attention", [False, True])
def test_detached_layout_same_function_params_and_export(attention):
    legacy, det = pair(attention)
    assert legacy.param_counts() == det.param_counts()
    phi, tc, ta, y = synth()
    for init in ("cold", "oracle"):
        o1 = legacy.forward_profiles(phi, tc, ta, init=init, y0=y[:, 0])
        o2 = det.forward_profiles(phi, tc, ta, init=init, y0=y[:, 0])
        assert torch.equal(o1.y, o2.y) and torch.equal(o1.margin, o2.margin)     # bit-identical forward
    # checkpoints of either layout load into the other (round trip exact)
    back = SFAN(legacy.cfg)
    back.load_state_dict(det.state_dict())
    for (n1, p1), (n2, p2) in zip(legacy.state_dict().items(), back.state_dict().items()):
        assert n1 == n2 and torch.equal(p1, p2)
    # the export cell is the same function (margin row last in both layouts)
    c1, c2 = export_cell(legacy.net), export_cell(det.net)
    tok = torch.rand(1, c1.n_tokens)
    for a, b in zip(c1(phi[:1, 0], tok), c2(phi[:1, 0], tok)):
        assert (a is None and b is None) or torch.allclose(a, b, atol=1e-6, rtol=0)


@pytest.mark.parametrize("attention", [False, True])
def test_pinball_reaches_only_the_margin_row(attention):
    legacy, det = pair(attention, seed=2)
    phi, tc, ta, y = synth(seed=3)
    for model, leaks in ((det, False), (legacy, True)):
        model.zero_grad(set_to_none=True)
        out = model.forward_profiles(phi, tc, ta, init="oracle", y0=y[:, 0])
        mask = torch.ones(phi.shape[:2], dtype=torch.bool)
        pinball_loss(y[..., 0], out.upper(), mask, 0.95).backward()
        mu_names = ("net.head.out_mu.", "net.head.readout_mu.")
        outside = {n: p.grad for n, p in model.named_parameters() if not n.startswith(mu_names)}
        moved = [n for n, g in outside.items() if g is not None and bool(g.abs().max() > 0)]
        if leaks:          # legacy shared readout: the upper-head loss moves the mean path (step-4b finding)
            assert moved, "the legacy layout was expected to leak gradient into the shared head"
            assert any(not n.startswith("net.head.out.") and not n.startswith("net.head.readout.") for n in moved)
        else:
            assert not moved, moved
            assert all(g is None or not bool(g.any()) for g in outside.values())   # None or exactly 0
            layer = model.net.head.margin_layer()
            assert layer.weight.grad is not None and layer.weight.grad.abs().max() > 0


def test_margin_training_keeps_y_bit_identical_even_with_weight_decay():
    _, det = pair(False, seed=4)
    phi, tc, ta, y = synth(seed=5)
    y_before = det.forward_profiles(phi, tc, ta, init="oracle", y0=y[:, 0]).y.clone()
    m_before = det.forward_profiles(phi, tc, ta, init="oracle", y0=y[:, 0]).margin.clone()
    opt = torch.optim.AdamW(det.parameters(), lr=1e-2, weight_decay=1e-2)    # every parameter in the optimiser
    for p in det.parameters():
        p.requires_grad_(False)
    for p in det.net.head.margin_layer().parameters():
        p.requires_grad_(True)
    mask = torch.ones(phi.shape[:2], dtype=torch.bool)
    for _ in range(5):
        out = det.forward_profiles(phi, tc, ta, init="oracle", y0=y[:, 0])
        opt.zero_grad()
        pinball_loss(y[..., 0], out.upper(), mask, 0.95).backward()
        opt.step()
    out = det.forward_profiles(phi, tc, ta, init="oracle", y0=y[:, 0])
    assert torch.equal(out.y, y_before)                                # bit-identical mean path
    assert not torch.allclose(out.margin, m_before)                    # the margin did train


# ----------------------------------------------------------------------------------------------
# 2. stage-2 margin training (cached features == model path; real-data smoke run)
# ----------------------------------------------------------------------------------------------
def test_margin_from_features_equals_forward_and_training_moves_quantile():
    from thermal.data.packing import ProfileInputs
    from thermal.train.sfan_runner import MarginSpec, margin_from_features, margin_items, train_margin_head

    _, det = pair(False, seed=6)
    det.eval()
    phi, tc, ta, y = synth(B=3, T=400, seed=7)
    inputs = [ProfileInputs(10 + i, phi[i].numpy(), torch.stack([tc[i], ta[i]], -1).numpy(), y[i].numpy())
              for i in range(3)]
    items = margin_items(det, inputs, "oracle-lsq", 0.0, exclude_spikes=False)
    with torch.no_grad():
        for it in items:
            i = it["pid"] - 10
            ref = det.forward_profiles(phi[i:i + 1], tc[i:i + 1], ta[i:i + 1], init="oracle-lsq", y0=y[i:i + 1, 0])
            cached = margin_from_features(det, torch.from_numpy(it["feat"])[None])
            assert torch.allclose(cached, ref.margin, atol=1e-5, rtol=0)
            assert np.allclose(it["yhat"], ref.y[0, :, 0].numpy())
    y_ref = det.forward_profiles(phi, tc, ta, init="oracle-lsq", y0=y[:, 0]).y.clone()
    hist = train_margin_head(det, items, MarginSpec(base_run="a__b__C__oracle__dg-slew1__s0", epochs=60, lr=5e-2),
                             log=lambda m: None)
    assert torch.equal(det.forward_profiles(phi, tc, ta, init="oracle-lsq", y0=y[:, 0]).y, y_ref)
    assert hist[-1]["loss"] < hist[0]["loss"]
    assert abs(hist[-1]["coverage"] - 0.95) < 0.05                     # the pinball fit reaches ~ tau


def test_margin_spec_registry_and_names():
    from thermal.train.sfan_runner import MARGIN_HEADS, MarginSpec

    q = MarginSpec(base_run="sfan__v3-dense__C__oracle__dg-slew1__s1")
    assert q.loss == "pinball" and q.tau == 0.95 and q.run_name == "sfan__v3-dense-q95__C__oracle__dg-slew1__s1"
    a = MarginSpec(base_run="sfan__v3d-cv3__C__oracle__dg-slew1__s0", name="v2asym")
    assert a.loss == "asym" and a.rho == MARGIN_HEADS["v2asym"]["rho"] and a.run_name.startswith("sfan__v3d-cv3-v2asym__")
    assert MarginSpec(base_run="sfan__x__C__oracle__dg-slew1__s0", name="q95", tau=0.9).tau == 0.9
    with pytest.raises(ValueError):
        MarginSpec(base_run="x", loss="mse")


def test_cv_fold_data_roles(real_profiles):
    from thermal.train.fold_data import DeglitchSpec, load_fold_data
    from thermal.train.sfan_runner import RunSpec, cv_fold_data, cv_groups_of

    data = load_fold_data("C", DeglitchSpec("slew", 5, 1.0))
    groups = cv_groups_of("C")
    assert sorted(p for g in groups for p in g) == sorted(data.fold.pool) and len(data.fold.pool) == 64
    for g in range(5):
        d = cv_fold_data(data, g)
        cal = sorted(p.pid for p in d.evals if p.split == "cal")
        val = d.fold.val[0]
        assert cal == sorted(groups[g]) and val not in groups[g]
        assert val == (63 if 71 in groups[g] else 71)
        assert set(d.fold.train) == set(data.fold.pool) - set(groups[g]) - {val}
        assert not set(d.fold.train) & set(data.fold.test)
        assert sorted(p.pid for p in d.evals if p.split == "test") == sorted(data.fold.test)
        assert RunSpec.from_variant(f"v3d-cv{g}").cv_group == g


def test_runner_smoke_cv_base_and_margin_head(real_profiles, tmp_path):
    from thermal.train.sfan_runner import MarginSpec, RunSpec, is_done, run_margin_head, run_sfan

    spec = RunSpec.from_variant("v3d-cv1", epochs=1, min_epochs=0, eval_every=1, train_ids=(4, 47),
                                eval_ids=(16, 63, 11, 12), truncate=2600, figures=False, threads=1)
    res = run_sfan(spec, runs_root=tmp_path, log=lambda m: None)
    assert is_done(spec, tmp_path) and set(res["oracle"]["splits"]) == {"test", "val", "cal"}
    ms = MarginSpec(base_run=spec.primary_name, epochs=3, threads=1)
    meta = run_margin_head(ms, runs_root=tmp_path, log=lambda m: None)
    run = tmp_path / ms.run_name
    assert (run / "done.json").exists() and meta["checks"]["y_bit_identical_oracle"] and meta["checks"]["y_bit_identical_cold"]
    assert meta["checks"]["cached_vs_forward_margin_max_abs_k"] < 1e-4
    assert meta["cv"]["cv_group"] == 1 and meta["cv"]["cv_val"] == 63 and meta["n_params_trained"] == 11
    with np.load(run / "upper_preds.npz") as z:
        keys = set(z.files)
        for tag in ("oracle", "cold", "oracle-pm"):
            assert {f"{tag}/cal/p011/yplus", f"{tag}/cal/p012/yhat", f"{tag}/test/p016/y", f"{tag}/val/p063/margin"} <= keys
        a = z["oracle/test/p016/yplus"] - z["oracle/test/p016/yhat"] - z["oracle/test/p016/margin"]
        assert np.abs(a).max() < 1e-4
    ck = torch.load(run / "model.pt", weights_only=False)
    assert ck["config"]["margin_detach"] is True
    m = SFAN(SFANConfig.from_dict(ck["config"]))
    m.load_state_dict(ck["state_dict"])
    hist = json.loads((run / "margin_train.json").read_text())["history"]
    assert len(hist) == 3 and all(math.isfinite(h["loss"]) for h in hist)


# ----------------------------------------------------------------------------------------------
# 3. what-if chaining vs the step roll-out
# ----------------------------------------------------------------------------------------------
def test_whatif_chain_vs_rollout():
    from thermal.train.sfan_runner import whatif_chain

    _, m = pair(False, seed=8)
    m = m.double().eval()
    phi, tc, ta, y = synth(B=2, T=50, seed=9, dtype=torch.float64)
    with torch.no_grad():
        st = m.init_state(phi[:, 0], tc[:, 0], ta[:, 0], "oracle", y[:, 0])
        for t in range(50):
            _, st = m.step(phi[:, t], tc[:, t], ta[:, t], st)
        segs = [(phi[:, 10], tc[:, 10], ta[:, 10], 37), (phi[:, 20], tc[:, 20] + 2.0, ta[:, 20], 1),
                (0.0 * phi[:, 30], tc[:, 30], ta[:, 30], 55)]
        roll, s = [], st
        for p, c, a, n in segs:
            for _ in range(n):
                o, s = m.step(p, c, a, s)
            roll.append(o)
        for corr in ("frozen", "none", "current"):
            outs, fin = whatif_chain(m, st, segs, corr)
            for o, r in zip(outs, roll):                                  # spine: exact
                assert torch.allclose(o.y_lin, r.y_lin, atol=1e-9, rtol=0)
        outs, fin = whatif_chain(m, st, segs, "frozen", refresh_steps=1)  # re-frozen every step == roll-out
        for o, r in zip(outs, roll):
            assert torch.allclose(o.y, r.y, atol=1e-9, rtol=0)
            assert torch.allclose(o.margin, r.margin, atol=1e-9, rtol=0)
        assert torch.allclose(fin.flat(), s.flat(), atol=1e-9, rtol=0)
        one, _ = whatif_chain(m, st, segs[:1], "frozen")                   # one segment == forecast_hold
        ref = m.forecast_hold(st, *segs[0][:3], segs[0][3])
        assert torch.equal(one[0].y, ref.y)


def test_idle_phi_zeroes_load_channels():
    from thermal.data.features import PHI_NAMES, physical_scaling_stats
    from thermal.data.load import COLUMNS
    from thermal.train.sfan_runner import idle_phi

    row = np.zeros(len(COLUMNS))
    for c, v in (("u_d", -50.0), ("u_q", 80.0), ("i_d", -100.0), ("i_q", 150.0), ("motor_speed", 4000.0),
                 ("coolant", 60.0), ("ambient", 25.0)):
        row[COLUMNS.index(c)] = v
    p = idle_phi(row, physical_scaling_stats())
    keep = {PHI_NAMES.index("coolant"), PHI_NAMES.index("ambient")}
    assert all(abs(p[i]) < 1e-9 for i in range(len(PHI_NAMES)) if i not in keep)
    assert all(p[i] > 0 for i in keep)


# ----------------------------------------------------------------------------------------------
# 4. version-Q scoring / offset plumbing on synthetic run files
# ----------------------------------------------------------------------------------------------
def _write_upper(run: Path, entries: dict[str, np.ndarray]) -> None:
    run.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(run / "upper_preds.npz", **entries)
    (run / "done.json").write_text("{}")


def test_version_q_plumbing_on_synthetic_runs(tmp_path):
    q = load_script("05_version_q.py")
    rng = np.random.default_rng(0)
    groups = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]]
    test = [90, 91]
    T = 3000
    y = {p: 60 + np.cumsum(rng.normal(0, 0.05, T)) for p in range(1, 21)} | {p: 70 + np.zeros(T) for p in test}
    bias = {g: 0.2 * g for g in range(5)}
    for g, ids in enumerate(groups):
        ent = {}
        for tag in ("oracle", "cold"):
            for p in ids:
                yh = y[p] + rng.normal(0, 0.5, T)
                ent[f"{tag}/cal/p{p:03d}/y"], ent[f"{tag}/cal/p{p:03d}/yhat"] = y[p], yh
                ent[f"{tag}/cal/p{p:03d}/yplus"], ent[f"{tag}/cal/p{p:03d}/margin"] = yh + 1.0, np.ones(T)
            for p in test:
                ent[f"{tag}/test/p{p:03d}/y"], ent[f"{tag}/test/p{p:03d}/yhat"] = y[p], y[p] - 1.0 + bias[g]
                ent[f"{tag}/test/p{p:03d}/yplus"], ent[f"{tag}/test/p{p:03d}/margin"] = y[p] + bias[g], np.ones(T)
        _write_upper(tmp_path / q.cv_run(g, "q95"), ent)
    ent = {}
    for tag in ("oracle", "cold"):
        for p in test:
            ent[f"{tag}/test/p{p:03d}/y"], ent[f"{tag}/test/p{p:03d}/yhat"] = y[p], y[p] - 1.0
            ent[f"{tag}/test/p{p:03d}/yplus"], ent[f"{tag}/test/p{p:03d}/margin"] = y[p] - 0.5, np.full(T, 0.5)
    _write_upper(tmp_path / q.deployed_run(0, "q95"), ent)
    sc = {p: "near_coolant" for p in list(range(1, 21)) + test}
    res = q.analyse_head("q95", tmp_path, sc, groups, seeds=(0,), write_runs=False)
    for tag, burn in q.INITS.items():
        r = res["inits"][tag]["modes"]["max"]
        # hand computation: max over the score mask of y - y+, conformal rank k = ceil(21 * 0.9) = 19 of n = 20
        from thermal.eval.conformal import score_mask
        man = {}
        with np.load(tmp_path / q.cv_run(0, "q95") / "upper_preds.npz") as z:
            for p in groups[0]:
                m = score_mask(z[f"{tag}/cal/p{p:03d}/y"], 0.5, burn)
                man[p] = float(np.max((z[f"{tag}/cal/p{p:03d}/y"] - z[f"{tag}/cal/p{p:03d}/yplus"])[m]))
        for p in groups[0]:
            assert r["scores"][str(p)] == pytest.approx(man[p])
        s = np.sort(np.array(list(r["scores"].values())))
        a10 = r["alphas"]["0.10"]
        assert a10["offset"]["n"] == 20 and a10["offset"]["k"] == 19 and a10["offset"]["c_conf"] == pytest.approx(s[18])
        assert r["alphas"]["0.05"]["offset"]["k"] == 20
        # deployed bound y - 0.5 + c: covered iff c >= 0.5
        cal = a10["seeds"][0]["summary"]["calibrated"]["test"]["pooled"]
        assert cal["coverage"] == pytest.approx(1.0 if a10["offset"]["c_conf"] >= 0.5 else 0.0)
        raw = a10["seeds"][0]["summary"]["raw"]["test"]["pooled"]
        assert raw["coverage"] == 0.0 and raw["n_profiles_violated"] == 2
        assert raw["mean_margin_k"] == pytest.approx(0.5)
        # CV+: per step the 19th smallest of (y + bias_g(i) + s_i) over the 20 calibration profiles
        rows = {x["profile_id"]: x for x in a10["cv_plus"]["rows"]}
        gi = {p: g for g, ids in enumerate(groups) for p in ids}
        v = np.sort([bias[gi[int(p)]] + sc_ for p, sc_ in r["scores"].items()])[18]
        assert rows[90]["mean_excess_k"] == pytest.approx(v)
        # margin-free fallback scores use y_hat
        assert set(a10["offset_free"]["scores"]) == set(a10["offset"]["scores"])
    # a 'cal' profile outside its fold model's group is rejected (out-of-fold check)
    bad = tmp_path / "bad"
    for g in range(5):
        src = tmp_path / q.cv_run(g, "q95")
        dst = bad / q.cv_run(g, "q95")
        dst.mkdir(parents=True)
        (dst / "upper_preds.npz").write_bytes((src / "upper_preds.npz").read_bytes())
    _write_upper(bad / q.deployed_run(0, "q95"), ent)
    with pytest.raises(RuntimeError):
        q.analyse_head("q95", bad, sc, [groups[1], groups[0]] + groups[2:], seeds=(0,), write_runs=False)


# ----------------------------------------------------------------------------------------------
# 5. runner artefacts / job names
# ----------------------------------------------------------------------------------------------
def test_job_names_of_the_step5b_runner():
    import os
    import subprocess
    import sys

    # the full environment (Windows needs SYSTEMROOT for `import asyncio`) with a minimal PATH (no activated venv)
    env = {**os.environ, "PATH": os.pathsep.join(("/usr/bin", "/bin"))}
    out = subprocess.run([sys.executable, "-I", "scripts/02b_train_sfan.py", "--variant", "v3d-cv2", "--seed", "0",
                          "--epochs", "800", "--print-name"], cwd=REPO_ROOT, capture_output=True, text=True, env=env)
    assert out.stdout.strip() == "sfan__v3d-cv2__C__oracle__dg-slew1__s0", out.stderr
    out = subprocess.run([sys.executable, "-I", "scripts/05_margin_head.py", "--base-run",
                          "sfan__v3d-cv2__C__oracle__dg-slew1__s0", "--name", "v2asym", "--print-name"],
                         cwd=REPO_ROOT, capture_output=True, text=True, env=env)
    assert out.stdout.strip() == "sfan__v3d-cv2-v2asym__C__oracle__dg-slew1__s0", out.stderr
    sh = (REPO_ROOT / "scripts" / "05_run_matrix.sh").read_text()
    assert all(f"--variant v3d-cv{g} --seed 0 --epochs 800" in sh for g in range(5))


def _train_main():
    """``main`` of scripts/02b_train_sfan.py (loaded from its path: the file name is not a module name)."""
    sp = importlib.util.spec_from_file_location("_train_sfan_2b", REPO_ROOT / "scripts" / "02b_train_sfan.py")
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod.main


def test_trainer_cli_cv_group_names(capsys):
    """--cv-group / --cv-val: the step-5b naming (group in the variant name), no collision with the
    full-fold run, the registry CV variants keep their names, contradictions are refused."""
    main = _train_main()

    def name(*a: str) -> str:
        assert main([*a, "--print-name"]) == 0
        return capsys.readouterr().out.strip().splitlines()[-1]

    assert name("--variant", "s15-beta-ln3", "--cv-group", "2") == "sfan__s15-beta-ln3-cv2__C__oracle__dg-slew1__s0"
    assert name("--variant", "s15-beta-ln3") == "sfan__s15-beta-ln3__C__oracle__dg-slew1__s0"
    assert name("--variant", "v3d-cv2", "--cv-group", "2") == "sfan__v3d-cv2__C__oracle__dg-slew1__s0"
    assert name("--variant", "v3d-v1", "--cv-group", "1", "--cv-val", "63", "--seed", "1") == \
        "sfan__v3d-v1-cv1-val63__C__oracle__dg-slew1__s1"
    for bad in (["--variant", "v3d-cv2", "--cv-group", "3"], ["--variant", "v3d-v1", "--cv-group", "5"],
                ["--variant", "v3d-v1", "--cv-val", "63"]):
        with pytest.raises(SystemExit):
            main([*bad, "--print-name"])


def test_trainer_cli_cv_group_spec(monkeypatch, capsys):
    """The CLI CV spec of a variant = the variant's registry spec + cv_group (+ cv_val); the CLI CV spec of v3d-v1 on
    group g is the step-5b registry spec v3d-cv{g} up to the name and min_epochs (the §31 recipe)."""
    import thermal.train.sfan_runner as sr

    seen = []

    def fake_run(spec, runs_root, log):
        seen.append(spec)
        return {tag: {"splits": {}} for tag, _ in spec.eval_inits}

    monkeypatch.setattr(sr, "run_sfan", fake_run)
    import os

    monkeypatch.setenv("OMP_NUM_THREADS", os.environ.get("OMP_NUM_THREADS", "1"))   # main's setdefault: no leak
    main = _train_main()
    assert main(["--variant", "s15-beta-ln3", "--cv-group", "2", "--runs-root", "unused"]) == 0
    assert main(["--variant", "v3d-v1", "--cv-group", "4", "--min-epochs", "800", "--runs-root", "unused"]) == 0
    assert main(["--variant", "v3d-v1", "--cv-group", "1", "--cv-val", "63", "--runs-root", "unused"]) == 0
    capsys.readouterr()
    a, b, c = (x.as_dict() for x in seen)
    ref = sr.RunSpec.from_variant("s15-beta-ln3").as_dict()
    assert {k for k in a if a[k] != ref[k]} == {"variant", "cv_group"}
    assert a["variant"] == "s15-beta-ln3-cv2" and a["cv_group"] == 2 and a["cv_val"] is None
    cv4 = sr.RunSpec.from_variant("v3d-cv4").as_dict()
    assert {k for k in b if b[k] != cv4[k]} == {"variant", "min_epochs"} and b["variant"] == "v3d-v1-cv4"
    assert c["cv_group"] == 1 and c["cv_val"] == 63 and c["variant"] == "v3d-v1-cv1-val63"


def test_cv_spec_recipe_equals_deployed_default():
    from thermal.train.sfan_runner import RunSpec, model_config_dict

    ref = RunSpec.from_variant("v3-dense")
    for g in range(5):
        s = RunSpec.from_variant(f"v3d-cv{g}")
        assert SFANConfig.from_dict(model_config_dict(s)).to_dict() == SFANConfig.from_dict(model_config_dict(ref)).to_dict()
        d, d0 = s.as_dict(), ref.as_dict()
        assert {k for k in d if d[k] != d0[k]} == {"variant", "model", "model_yaml", "cv_group"}
        assert s.epochs == 800 and s.loss == "configs/loss/v1.yaml" and s.cv_val is None


def test_current_headroom_bisection():
    from thermal.data.features import physical_scaling_stats
    from thermal.data.load import COLUMNS
    from thermal.data.packing import prepare_profile
    from thermal.train.sfan_runner import current_headroom, phi_current_scaled

    stats = physical_scaling_stats()
    rng = np.random.default_rng(3)
    B = 12
    raw = np.zeros((B, len(COLUMNS)))
    for c, lo, hi in (("u_d", -100, 0), ("u_q", 20, 120), ("i_d", -200, 0), ("i_q", 0, 200), ("motor_speed", 500, 5000),
                      ("coolant", 30, 60), ("ambient", 20, 30)):
        raw[:, COLUMNS.index(c)] = rng.uniform(lo, hi, B)
    assert np.allclose(phi_current_scaled(raw, np.ones(B), stats), prepare_profile(raw, 0, stats).phi)
    i0 = phi_current_scaled(raw, np.zeros(B), stats)
    assert np.allclose(i0[:, [0, 1]], 0.0)                                            # i_d, i_q scaled to 0
    _, m = pair(False, seed=10)
    m = m.double().eval()
    phi = torch.as_tensor(prepare_profile(raw, 0, stats).phi, dtype=torch.float64)
    tc = torch.as_tensor(raw[:, COLUMNS.index("coolant")])
    ta = torch.as_tensor(raw[:, COLUMNS.index("ambient")])
    with torch.no_grad():
        st = m.init_state(phi, tc, ta, "cold")
        for _ in range(20):
            _, st = m.step(phi, tc, ta, st)
        y1 = m.forecast_hold(st, phi, tc, ta, 600).y[:, 0].numpy()

    def y_of(r):
        with torch.no_grad():
            p = torch.as_tensor(phi_current_scaled(raw, r, stats), dtype=torch.float64)
            return m.forecast_hold(st, p, tc, ta, 600).y[:, 0].numpy()

    y0, y2 = y_of(np.zeros(B)), y_of(np.full(B, 2.0))
    i = int(np.argmax(y2 - y0))
    assert y2[i] > y0[i]
    t_lim = float(0.5 * (y0[i] + y2[i]))                          # origin i is bracketed by construction
    hr = current_headroom(m, st, raw, tc, ta, 600, t_lim, stats, rho_max=2.0, iters=40)
    y_star = y_of(hr["rho"])
    br = ~hr["infeasible"] & ~hr["capped"]
    assert br[i] and 0.0 < hr["rho"][i] < 2.0
    assert np.all(y_star[br] <= t_lim + 1e-9) and np.all(hr["identity_resid"][br] < 1e-6)
    assert np.all(hr["y_rho0"][hr["infeasible"]] > t_lim)
    assert np.all(y_of(np.full(B, 2.0))[hr["capped"]] <= t_lim)
    assert np.array_equal(hr["y_rho1"] > t_lim, y1 > t_lim)
