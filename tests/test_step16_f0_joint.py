"""Step 16: the jointly trained initializer (``SFANConfig.f0_joint``, ``SFAN.init_state('f0')``,
``sfan_runner`` init_train / evaluation protocol 'f0' / diagnostics / registry). The config round trip and the
off-path bit-identity, the start state, the gradient into f0 and the dynamics (P(0) detached), the parameter groups and
the EMA, the export cell unchanged, the registry counts, the runner diagnostics and a truncated smoke run (real data;
skipped without the cache)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch

from thermal.data.load import REPO_ROOT
from thermal.models.sfan import SFAN, SFANConfig, SFANState, export_cell
from thermal.models.sfan_init import F0Init, boundary_fit

from test_pilot_collect import tiny_profile
from test_sfan import synthetic_inputs

RPOS = REPO_ROOT / "configs" / "model" / "sfan_v3d_rpos.yaml"
MIX10 = {"kind": "mix", "hidden": 10}
DENSE5 = {"kind": "dense", "hidden": 5}


def _cfg(f0_joint=None) -> SFANConfig:
    d = SFANConfig.from_yaml(RPOS).to_dict()
    if f0_joint is not None:
        d["f0_joint"] = f0_joint
    return SFANConfig.from_dict(d)


def _model(f0_joint=None, seed: int = 0) -> SFAN:
    torch.manual_seed(seed)
    return SFAN(_cfg(f0_joint))


# ------------------------------------------------------------------------------------------------
# config and the off path
# ------------------------------------------------------------------------------------------------
def test_config_round_trip_and_off_path_unchanged():
    off = _cfg()
    assert off.f0_joint is None and "f0_joint" not in off.to_dict()          # earlier config dicts unchanged
    on = _cfg(MIX10)
    d = on.to_dict()
    assert d["f0_joint"] == MIX10 and SFANConfig.from_dict(d) == on
    assert SFANConfig.from_dict(json.loads(json.dumps(d))).f0_joint == MIX10
    src = {"kind": "mix", "hidden": 10}
    c = SFANConfig(f0_joint=src)
    src["hidden"] = 99                                                     # the config owns a copy
    assert c.f0_joint["hidden"] == 10
    with pytest.raises(KeyError, match="unknown SFAN config keys"):        # the unknown-key rejection stays
        SFANConfig.from_dict({**d, "f0_joint_x": 1})
    with pytest.raises(ValueError, match="not allowed"):
        _cfg({"kind": "mix", "hidden": 10, "iterations": 100})             # a training setting of the frozen f0
    with pytest.raises(ValueError, match="kind"):
        _cfg({"kind": "lstm", "hidden": 10})
    with pytest.raises(ValueError, match="mapping"):
        SFANConfig(f0_joint=["mix", 10])
    with pytest.raises(ValueError, match="drift"):                         # F0Init's own guard stays
        SFAN(SFANConfig.from_dict({**SFANConfig.from_yaml(REPO_ROOT / "configs" / "model" / "sfan_v3d_drift.yaml")
                                   .to_dict(), "f0_joint": MIX10}))


def test_f0_is_a_submodule_built_last():
    base, m = _model(), _model(MIX10)
    assert not base.has_f0 and getattr(base, "f0", None) is None and "f0" not in base.param_counts()
    assert m.has_f0 and isinstance(m.f0, F0Init)
    sb, sm = base.state_dict(), m.state_dict()
    f0_keys = [k for k in sm if k.startswith("f0.")]
    assert f0_keys == ["f0.net.l1.weight", "f0.net.l1.bias", "f0.net.l2.weight", "f0.net.l2.bias"]
    assert list(sm)[:len(sb)] == list(sb)                                  # order of every other key unchanged
    assert all(torch.equal(sb[k], sm[k]) for k in sb)                     # same seed -> same rest of the model
    names = [n for n, _ in m.named_parameters()]
    assert names[-4:] == f0_keys and names[:-4] == [n for n, _ in base.named_parameters()]
    pc = m.param_counts()
    assert pc["f0"] == m.f0.n_params == 459 and pc["total"] == base.param_counts()["total"] + 459
    # checkpoint round trip through the config
    m2 = SFAN(SFANConfig.from_dict(m.cfg.to_dict()))
    m2.load_state_dict(sm)
    assert m2.has_f0 and all(torch.equal(v, m2.state_dict()[k]) for k, v in sm.items())


# ------------------------------------------------------------------------------------------------
# the start state and the gradient
# ------------------------------------------------------------------------------------------------
def test_init_state_f0():
    phi, tc, ta, y0, mask = synthetic_inputs(3, 50, torch.float32, seed=5)
    base, m = _model(), _model(MIX10)
    with pytest.raises(ValueError, match="no jointly trained initializer"):
        base.init_state(phi[:, 0], tc[:, 0], ta[:, 0], "f0", y0)
    with pytest.raises(ValueError, match="y0"):
        m.init_state(phi[:, 0], tc[:, 0], ta[:, 0], "f0")
    with torch.no_grad():
        st = m.init_state(phi[:, 0], tc[:, 0], ta[:, 0], "f0", y0)
        ref = m.f0(m, phi[:, 0], tc[:, 0], ta[:, 0], y0)
        assert isinstance(st, SFANState) and st.c is not None and st.c.shape == (3, m.cfg.n_corr)
        assert torch.equal(st.s, ref.s) and torch.equal(st.b, ref.b) and torch.equal(st.c, ref.c)
        assert st.u_prev is None and st.c_prev is None                     # no pending inputs, as every init rule
        assert ((st.s >= 0) & (st.s <= 1)).all()
        # the boundary states are the ridge fit of f0's s and c-bar to the four measured temperatures
        tb0 = m.dyn.boundary(tc[:, 0], ta[:, 0])
        assert torch.equal(st.b, boundary_fit(m, st.s, st.c, tb0, y0))
        a = m.forward_profiles(phi, tc, ta, mask, init="f0", y0=y0)
        b = m.forward_profiles(phi, tc, ta, mask, init=ref)
        assert torch.equal(a.y, b.y)
        # the other protocols are untouched by the submodule
        for init in ("cold", "oracle-lsq", "oracle-pm"):
            assert torch.equal(m.forward_profiles(phi, tc, ta, mask, init=init, y0=y0).y,
                               base.forward_profiles(phi, tc, ta, mask, init=init, y0=y0).y)


@pytest.mark.parametrize("f0_joint", [MIX10, DENSE5])
def test_gradient_reaches_f0_and_the_dynamics(f0_joint):
    m = _model(f0_joint)
    phi, tc, ta, y0, mask = synthetic_inputs(2, 120, torch.float32, seed=7)
    out = m.forward_profiles(phi, tc, ta, mask, init="f0", y0=y0)
    ((out.y - y0[:, None, :]) ** 2).mean().backward()
    g = {n: p.grad for n, p in m.named_parameters()}
    for n in ("f0.net.l1.weight", "f0.net.l1.bias", "f0.net.l2.weight", "f0.net.l2.bias", "dyn.varpi", "dyn.R_raw",
              "dyn.delta", "net.loss.fc1.weight"):
        assert g[n] is not None and torch.isfinite(g[n]).all() and g[n].abs().max().item() > 0.0, n
    # P(0) enters f0 detached: the start cannot steer the loss network
    _, p0 = m.f0.features(m, phi[:, 0], tc[:, 0], ta[:, 0], y0)
    assert not p0.requires_grad
    # the gradient into Pi / R also flows through the boundary fit of the start alone
    m.zero_grad(set_to_none=True)
    st = m.init_state(phi[:, 0], tc[:, 0], ta[:, 0], "f0", y0)
    (st.b * torch.arange(1.0, m.cfg.K + 1.0)).sum().backward()
    assert m.dyn.varpi.grad.abs().max().item() > 0.0 and m.dyn.R_raw.grad.abs().max().item() > 0.0
    assert m.f0.net.l2.weight.grad.abs().max().item() > 0.0
    assert m.net.loss.fc1.weight.grad is None


def test_param_groups_and_ema_cover_f0():
    from thermal.train.loop import ModelEMA
    from thermal.train.sfan_runner import Trainable

    m = _model(MIX10)
    wr = Trainable(m, 3e-3, 1e-2, 1e-4)
    groups = wr.param_groups()
    ids = [id(p) for g in groups for p in g["params"]]
    assert len(ids) == len(set(ids)) == sum(1 for p in m.parameters() if p.requires_grad)
    nets = {id(p) for g in groups if g["name"] == "nets" for p in g["params"]}
    assert {id(p) for p in m.f0.parameters()} <= nets
    ema = ModelEMA(wr, 0.5)
    shadow = dict(ema.shadow.named_parameters())
    assert "core.f0.net.l1.weight" in shadow
    with torch.no_grad():
        m.f0.net.l1.weight.add_(1.0)
    before = shadow["core.f0.net.l1.weight"].clone()
    ema.update(wr)
    assert torch.allclose(shadow["core.f0.net.l1.weight"], before + 0.5)


def test_export_cell_ignores_f0():
    base, m = _model(), _model(MIX10)
    cb, cm = export_cell(base.net), export_cell(m.net)
    nb = sum(p.numel() for p in cb.parameters())
    assert nb == sum(p.numel() for p in cm.parameters())
    assert list(cb.state_dict()) == list(cm.state_dict())
    assert all(torch.equal(v, cm.state_dict()[k]) for k, v in cb.state_dict().items())
    assert not any("f0" in n for n, _ in cm.named_parameters())


# ------------------------------------------------------------------------------------------------
# runner: registry, spec checks, diagnostics
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("variant, kind, hidden, n_f0, n_inst, n_eff", [
    ("s16-f0joint-mix10", "mix", 10, 459, 1902, 1814), ("s16-f0joint-dense5", "dense", 5, 443, 1886, 1798)])
def test_registry(variant, kind, hidden, n_f0, n_inst, n_eff):
    from thermal.train.sfan_runner import STEP16_VARIANTS, VARIANTS, RunSpec, build_model

    assert variant in STEP16_VARIANTS and VARIANTS[variant] is STEP16_VARIANTS[variant]
    s = RunSpec.from_variant(variant)
    assert (s.epochs, s.min_epochs, s.loss, s.init_train) == (800, 800, "configs/loss/v1.yaml", "f0")
    assert s.model_yaml == "configs/model/sfan_v3d_rpos.yaml" and s.model == {"f0_joint": {"kind": kind,
                                                                                          "hidden": hidden}}
    assert not s.restart_windows and s.select_score == "base" and s.warm_start == "none"
    assert s.eval_inits == [("oracle", "oracle-lsq"), ("cold", "cold"), ("oracle-pm", "oracle-pm"), ("f0", "f0")]
    assert s.primary_name == f"sfan__{variant}__C__oracle__dg-slew1__s0"
    assert s.run_name("f0") == f"sfan__{variant}__C__f0__dg-slew1__s0"
    torch.manual_seed(0)
    m = build_model(s)
    assert m.f0.n_params == n_f0 and m.f0.cfg.kind == kind and m.f0.cfg.hidden == hidden
    assert m.f0.cfg.temps == "all" and m.f0.cfg.use_p0 and m.f0.cfg.temp_scale_k == 20.0
    # the specification counts the instantiated parameters (1,443 + f0); the runner's 'params' line is the effective count
    # (``SFAN.param_counts``: the masked schedule weights not counted, 1,355 + f0)
    assert sum(p.numel() for p in m.parameters()) == n_inst
    assert m.param_counts()["total"] == n_eff
    torch.manual_seed(0)
    b = build_model(RunSpec.from_variant("v3d-rpos"))
    assert sum(p.numel() for p in b.parameters()) == 1443 and b.param_counts()["total"] == 1355
    assert all(torch.equal(v, m.state_dict()[k]) for k, v in b.state_dict().items())


def test_spec_checks():
    from thermal.train.sfan_runner import RunSpec

    with pytest.raises(ValueError, match="jointly trained initializer"):
        RunSpec.from_variant("v3d-rpos", init_train="f0")
    with pytest.raises(ValueError, match="jointly trained initializer"):
        RunSpec.from_variant("s16-f0joint-mix10", model={"f0_joint": None})
    with pytest.raises(ValueError, match="jointly trained initializer"):
        RunSpec(arch="spen", init_train="f0")
    for v in ("default", "v3d", "v3d-rpos", "s15-beta-ln3"):                 # every earlier spec: three protocols
        assert [t for t, _ in RunSpec.from_variant(v).eval_inits] == ["oracle", "cold", "oracle-pm"]
    assert [t for t, _ in RunSpec(arch="spen").eval_inits] == ["oracle", "cold"]
    # f0 by the model overrides on any variant; evaluation gets the protocol even with an lsq training init
    s = RunSpec.from_variant("v3d-rpos", model={"f0_joint": DENSE5})
    assert s.init_train == "oracle" and s.eval_inits[-1] == ("f0", "f0")


def _inputs():
    return [tiny_profile(T=3000, seed=s) for s in (0, 1)]


def test_run_diagnostics_keys():
    from thermal.train.sfan_runner import run_diagnostics

    inputs = _inputs()
    base, m = _model(), _model(MIX10)
    d0 = run_diagnostics(base, inputs, inputs[:1])
    assert list(d0) == ["state_layout", "correction_share", "backbone_only"]
    assert sorted(k for k in d0["backbone_only"] if k != "definition") == ["cold", "oracle-lsq"]
    d1 = run_diagnostics(m, inputs, inputs[:1])
    assert list(d1) == ["state_layout", "correction_share", "correction_share_f0", "backbone_only"]
    assert sorted(k for k in d1["backbone_only"] if k != "definition") == ["cold", "f0", "oracle-lsq"]
    assert math.isfinite(d1["correction_share_f0"]) and d1["correction_share_f0"] >= 0.0
    # the lsq / cold diagnostics of the f0 model equal those of the same model without it (same seed)
    assert d1["correction_share"] == d0["correction_share"] and d1["state_layout"] == d0["state_layout"]
    for init in ("cold", "oracle-lsq"):
        assert d1["backbone_only"][init] == d0["backbone_only"][init]
    bb = d1["backbone_only"]["f0"]
    assert all(math.isfinite(bb[kind]["pm_mae"]) for kind in ("backbone", "full"))


def test_smoke_run_writes_the_f0_folder(real_profiles, tmp_path):
    """the specification: a truncated run (two epochs) writes the fourth folder with finite values."""
    from thermal.train.sfan_runner import RunSpec, is_done, predict_inputs, run_sfan

    spec = RunSpec.from_variant("s16-f0joint-mix10", epochs=2, min_epochs=0, eval_every=1, train_ids=(4, 6),
                                eval_ids=(16, 71, 58), truncate=600, figures=False)
    lines: list[str] = []
    res = run_sfan(spec, runs_root=tmp_path, log=lines.append)
    assert is_done(spec, tmp_path) and set(res) == {"oracle", "cold", "oracle-pm", "f0", "_done"}
    assert any("params 1814 (incl. f0 459; 1902 as instantiated)" in x for x in lines)
    done = json.loads((tmp_path / spec.primary_name / "done.json").read_text())
    assert done["primary"] == spec.primary_name and done["folders"] == [spec.run_name(t) for t, _ in spec.eval_inits]
    assert done["folders"][-1] == "sfan__s16-f0joint-mix10__C__f0__dg-slew1__s0"
    for tag in ("oracle", "f0"):
        met = json.loads((tmp_path / spec.run_name(tag) / "metrics.json").read_text())
        assert met["init"] == tag and met["init_train"] == "f0" and met["n_params"] == 1814
        assert math.isfinite(met["splits"]["test"]["pm"]["pooled"]["mse"])
        assert math.isfinite(met["correction_share_f0"]) and "f0" in met["backbone_only"]
    met = json.loads((tmp_path / spec.run_name("f0") / "metrics.json").read_text())
    assert met["init_arg"] == "f0" and met["oracle_rule"] is None
    import yaml

    cfg = yaml.safe_load((tmp_path / spec.run_name("f0") / "config.yaml").read_text())
    assert cfg["model_config"]["f0_joint"] == MIX10 and cfg["spec"]["init_train"] == "f0"
    ck = torch.load(tmp_path / spec.run_name("f0") / "model.pt", weights_only=False)
    model = SFAN(SFANConfig.from_dict(ck["config"]))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    with np.load(tmp_path / spec.run_name("f0") / "preds.npz") as z:
        stored = z["test/p016/yhat"]
    from thermal.train.sfan_runner import run_context

    ctx = run_context(spec)
    from thermal.train.fold_data import load_fold_data

    data = load_fold_data(spec.fold, spec.dg)
    inp = ctx.prepare(data.raw[16][:600], 16)
    assert np.abs(predict_inputs(model, inp, init="f0") - stored).max() < 1e-4
