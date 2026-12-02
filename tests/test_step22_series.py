"""Step 22: series (second-order) states in the lag bank (``SFANConfig.series_channels``; the arms
``s22-series-cu`` and ``s22-series-all``). The config round trip and the off-path identity, the start values and the
same-seed start of the shared parameters, the counts, scan against the step loop with masks, the partial-fraction
identity at constant poles, the non-negative copper impulse response under moving poles, the refusals, the parameter
groups and the EMA, the registry, the gates with their one primary signal, the collector's step-22 read and a truncated
smoke run (real data; skipped without the cache)."""

from __future__ import annotations

import importlib.util
import json
import math

import pytest
import torch

from thermal.data.load import REPO_ROOT
from thermal.eval import pilot as P
from thermal.models.sfan import SFAN, SFANConfig, export_cell

from test_sfan import synthetic_inputs

RPOS = REPO_ROOT / "configs" / "model" / "sfan_v3d_rpos.yaml"
CU, ALL = (0,), (0, 1, 2, 3, 4, 5)
ARMS = {"s22-series-cu": CU, "s22-series-all": ALL}


def _cfg(series=(), **over) -> SFANConfig:
    d = SFANConfig.from_yaml(RPOS).to_dict()
    if series:
        d["series_channels"] = list(series)
    d.update(over)
    return SFANConfig.from_dict(d)


def _model(series=(), seed: int = 0, **over) -> SFAN:
    torch.manual_seed(seed)
    return SFAN(_cfg(series, **over))


# ------------------------------------------------------------------------------------------------
# config, start values, counts
# ------------------------------------------------------------------------------------------------
def test_config_round_trip_and_off_path_unchanged():
    off = _cfg()
    assert off.series_channels == () and not off.series_on and "series_channels" not in off.to_dict()
    on = _cfg(ALL)
    d = on.to_dict()
    assert d["series_channels"] == list(ALL) and SFANConfig.from_dict(d) == on
    assert SFANConfig.from_dict(json.loads(json.dumps(d))).series_channels == ALL
    for bad in ((1, 0), (0, 0), (6,), (-1,)):
        with pytest.raises(ValueError, match="series_channels"):
            _cfg(bad)
    with pytest.raises(ValueError, match="non-negative variant"):           # the arms sit on rpos
        _cfg(CU, copper_residue_nonneg=False)
    with pytest.raises(ValueError, match="non-negative variant"):
        _cfg(CU, delayed_injection=False)
    with pytest.raises(ValueError, match="without drift"):
        _cfg(CU, f0_joint={"kind": "mix", "hidden": 10})
    m = _model()
    assert m.n_series == 0 and m.n_state == 73 and "dyn.Wc_raw" not in m.state_dict()
    assert m.init_state(*(x[:, 0] for x in synthetic_inputs(2, 4, torch.float32)[:3]), "cold").sr is None


@pytest.mark.parametrize("series, n_eff, n_inst, n_state, tag", [
    (CU, 1383, 1471, 80, "sfan-80-s48-b8-c5-u7-cp5-sr7"),
    (ALL, 1523, 1611, 115, "sfan-115-s48-b8-c5-u7-cp5-sr42"),
])
def test_counts_and_start_values(series, n_eff, n_inst, n_state, tag):
    from thermal.train.sfan_runner import state_layout_tag

    base, m = _model(), _model(series)
    assert base.param_counts()["total"] == 1355 and m.param_counts()["total"] == n_eff      # + 28 / + 168
    assert sum(p.numel() for p in m.parameters()) == n_inst
    assert m.n_state == n_state and state_layout_tag(m) == tag and state_layout_tag(base) == "v3d-73"
    K, O = m.cfg.K, len(m.cfg.outputs)
    r0 = 16.0 / 15.0                                                        # 16 K spread over 2K - 1 = 15 terms
    assert m.cfg.series_copper_init_k == pytest.approx(r0)
    R, W = m.dyn.R.detach(), m.dyn.series_weights().detach()
    assert W.shape == (O, K - 1, len(series))
    assert torch.allclose(R[..., 0], torch.full((O, K), r0), atol=1e-6)     # the copper column also starts at 16/15 K
    assert torch.allclose(W[..., 0], torch.full((O, K - 1), r0), atol=1e-6)
    assert torch.allclose(R[..., 0].sum(1) + W[..., 0].sum(1), torch.full((O,), 16.0), atol=1e-5)
    assert torch.equal(R[..., 1:], base.dyn.R.detach()[..., 1:])            # learned residues: the base's 2 K
    if len(series) > 1:
        assert torch.count_nonzero(W[..., 1:]) == 0                         # learned-channel series weights start at 0
    # every shared parameter starts identical to the base at the same seed, except the copper column of R_raw
    sb, sm = base.state_dict(), m.state_dict()
    assert set(sm) - set(sb) == ({"dyn.Wc_raw"} | ({"dyn.Wl"} if len(series) > 1 else set()))
    for k, v in sb.items():
        if k == "dyn.R_raw":
            assert torch.equal(v[..., 1:], sm[k][..., 1:]) and not torch.equal(v[..., 0], sm[k][..., 0])
        else:
            assert torch.equal(v, sm[k]), k


# ------------------------------------------------------------------------------------------------
# dynamics
# ------------------------------------------------------------------------------------------------
def _randomize(m: SFAN, seed: int = 1) -> None:
    """Non-trivial weights everywhere (the head and the series weights start at special values)."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.3 * torch.randn(p.shape, generator=gen, dtype=torch.float64).to(p.dtype))


@pytest.mark.parametrize("series", [CU, ALL])
@pytest.mark.parametrize("init", ["cold", "oracle"])
def test_scan_equals_step_loop_with_masks(series, init):
    m = _model(series).double().eval()
    _randomize(m)
    phi, coolant, ambient, y0, mask = synthetic_inputs(3, 300, torch.float64, seed=3, lengths=[300, 200, 257])
    with torch.no_grad():
        a = m.forward_profiles(phi, coolant, ambient, mask, init, y0, return_aux=True)
        b = m.forward_step_loop(phi, coolant, ambient, mask, init, y0)
    v = mask[..., None]
    assert torch.allclose(a.y[v.expand_as(a.y)], b.y[v.expand_as(b.y)], atol=1e-9, rtol=0)
    assert torch.allclose(a.y_lin[v.expand_as(a.y)], b.y_lin[v.expand_as(b.y)], atol=1e-9, rtol=0)
    assert a.final_state.sr.shape == (3, m.cfg.K - 1, len(series))
    assert torch.allclose(a.final_state.flat(), b.final_state.flat(), atol=1e-9, rtol=0)
    assert a.final_state.flat().shape[1] == m.n_state
    back = m.state_from_flat(a.final_state.flat())
    assert torch.equal(back.sr, a.final_state.sr) and torch.equal(back.s, a.final_state.s) and torch.equal(back.c, a.final_state.c)
    assert a.aux["q_series"].shape == (3, 300, m.cfg.K - 1, len(series))
    assert float(a.aux["q_series"].abs().max()) > 1e-3                      # the series states do move


def pair_coefficients(a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(c_fast [K - 1], c_slow [K - 1]) for the poles a [K] (ascending time constants)."""
    f, s = a[:-1], a[1:]
    return f * (1 - s) / (f - s), -s * (1 - f) / (f - s)


@pytest.mark.parametrize("series", [CU, ALL])
def test_series_state_is_the_partial_fraction_sum_at_constant_poles(series):
    m = _model(series, schedule=False).double().eval()
    _randomize(m)
    phi, coolant, ambient, _, _ = synthetic_inputs(2, 400, torch.float64, seed=5)
    with torch.no_grad():
        out = m.forward_profiles(phi, coolant, ambient, None, "cold", return_aux=True)
        a = torch.exp(m.dyn.log_a(None))
    c_fast, c_slow = pair_coefficients(a)
    assert bool((c_fast < 0).all()) and bool((c_slow > 0).all())
    assert torch.allclose(c_fast + c_slow, torch.ones_like(c_fast), atol=1e-12)
    s, q = out.aux["P_states"][..., list(series)], out.aux["q_series"]       # [B, T, K, Js], [B, T, K - 1, Js]
    want = c_fast[:, None] * s[:, :-1, :-1] + c_slow[:, None] * s[:, :-1, 1:]   # one sample later
    assert torch.allclose(q[:, 1:], want, atol=1e-10, rtol=0)
    assert float(q[:, 0].abs().max()) == 0.0                                # q_0 reads the zero start of s


def test_copper_impulse_response_of_the_linear_part_is_non_negative_under_moving_poles():
    m = _model(CU).double().eval()
    _randomize(m)
    with torch.no_grad():
        m.dyn.R_raw[..., 1:] = 0.0                  # only the copper path reaches the linear part (the learned
    cu = m.copper_idx                               # channels also read i_s2; their residues are signed)
    phi, coolant, ambient, _, _ = synthetic_inputs(4, 500, torch.float64, seed=7)
    bump = phi.clone()
    bump[:, 40, cu] += 0.5                          # one more unit of copper loss at one step
    with torch.no_grad():
        y0 = m.forward_profiles(phi, coolant, ambient, None, "cold", return_aux=True)
        y1 = m.forward_profiles(bump, coolant, ambient, None, "cold")
    tau = y0.aux["tau_s"]
    assert float((tau.max(1).values / tau.min(1).values).max()) > 1.2        # the poles do move
    d = y1.y_lin - y0.y_lin
    assert float(d.min()) > -1e-10 and float(d[:, :41].abs().max()) < 1e-12  # causal, strictly proper, never negative
    assert float(d[:, 41:].max()) > 1e-3
    assert bool((m.dyn.series_weights() > 0).all()) and bool((m.dyn.R[..., 0] > 0).all())


def test_refusals():
    m = _model(CU).eval()
    phi, coolant, ambient, y0, _ = synthetic_inputs(2, 8, torch.float32)
    with torch.no_grad():
        st = m.forward_profiles(phi, coolant, ambient, None, "oracle", y0).final_state
        for call in (lambda: m.hold_state(st, phi[:, -1], coolant[:, -1], ambient[:, -1], 10),
                     lambda: m.forecast_hold(st, phi[:, -1], coolant[:, -1], ambient[:, -1], 10),
                     lambda: m.headroom(st, phi[:, -1], coolant[:, -1], ambient[:, -1], 10, 120.0)):
            with pytest.raises(NotImplementedError, match="series"):
                call()
    with pytest.raises(NotImplementedError, match="series"):
        export_cell(m.net)
    export_cell(_model().net)                                                # the base still exports


def test_param_groups_and_ema_cover_the_series_weights():
    from thermal.train.loop import ModelEMA
    from thermal.train.sfan_runner import Trainable

    m = _model(ALL)
    wr = Trainable(m, 3e-3, 1e-2, 1e-4)
    groups = wr.param_groups()
    ids = [id(p) for g in groups for p in g["params"]]
    assert len(ids) == len(set(ids)) == sum(1 for p in m.parameters() if p.requires_grad)
    fast = next(g for g in groups if g["name"].startswith("fast"))
    assert {id(m.dyn.Wc_raw), id(m.dyn.Wl), id(m.dyn.R_raw)} <= {id(p) for p in fast["params"]}
    assert fast["lr"] == 1e-2 and fast["weight_decay"] == 0.0
    ema = ModelEMA(wr, 0.5)
    shadow = dict(ema.shadow.named_parameters())
    assert "core.dyn.Wc_raw" in shadow and "core.dyn.Wl" in shadow
    with torch.no_grad():
        m.dyn.Wl.add_(1.0)
    before = shadow["core.dyn.Wl"].clone()
    ema.update(wr)
    assert torch.allclose(shadow["core.dyn.Wl"], before + 0.5)


def test_gradient_reaches_the_series_weights():
    m = _model(ALL)
    phi, coolant, ambient, y0, mask = synthetic_inputs(2, 200, torch.float32, seed=2)
    out = m.forward_profiles(phi, coolant, ambient, mask, "oracle", y0)
    out.y.pow(2).mean().backward()
    assert float(m.dyn.Wc_raw.grad.abs().max()) > 0 and float(m.dyn.Wl.grad.abs().max()) > 0


# ------------------------------------------------------------------------------------------------
# registry, gates, collector
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("variant", list(ARMS))
def test_registry(variant):
    from thermal.train.sfan_runner import STEP22_VARIANTS, VARIANTS, RunSpec, build_model

    assert variant in STEP22_VARIANTS and VARIANTS[variant] is STEP22_VARIANTS[variant]
    s = RunSpec.from_variant(variant)
    assert (s.epochs, s.min_epochs, s.loss, s.init_train) == (800, 800, "configs/loss/v1.yaml", "oracle")
    assert s.model_yaml == "configs/model/sfan_v3d_rpos.yaml" and s.model == {"series_channels": list(ARMS[variant])}
    assert not s.restart_windows and s.select_score == "base" and s.warm_start == "none"
    assert [t for t, _ in s.eval_inits] == ["oracle", "cold", "oracle-pm"]
    assert s.primary_name == f"sfan__{variant}__C__oracle__dg-slew1__s0"
    torch.manual_seed(0)
    m = build_model(s)
    assert m.cfg.series_channels == ARMS[variant] and m.cfg.copper_residue_nonneg


def _cmp(**classes) -> dict:
    keys = ("rule", "J", "oracle_pooled_mse", "oracle_rbi") + P.BACKBONE_KEYS
    return {k: {"class": classes.get(k, P.SAME), "diff": -0.1, "threshold": 0.05} for k in keys}


def test_series_gates_and_the_one_primary_signal():
    assert P.SERIES_ARMS == tuple(ARMS) and P.SERIES_PRIMARY == "bb_lsq_mae" and P.SERIES_PRIMARY in P.BACKBONE_KEYS
    assert P.SERIES_ADVANCE_ARM == "s22-series-cu"
    d = P.decide_series("s22-series-cu", _cmp(bb_lsq_mae=P.BETTER), 0.26, 0.26)
    assert d["gates"]["passed"] and d["gates"]["primary_better"] and d["advance"] and "ADVANCES" in d["verdict"]
    # the context arm never advances under §66
    d = P.decide_series("s22-series-all", _cmp(bb_lsq_mae=P.BETTER), 0.26, 0.26)
    assert d["gates"]["passed"] and not d["advance"] and "cannot advance" in d["verdict"]
    # another signal better is not enough: one primary signal, named in advance
    d = P.decide_series("s22-series-cu", _cmp(oracle_pooled_mse=P.BETTER, J=P.BETTER, bb_cold_mae=P.BETTER), 0.2, 0.26)
    assert d["gates"]["passed"] and not d["advance"] and "not adopted" in d["verdict"]
    # every gate must hold
    for key, gate in (("oracle_pooled_mse", "i"), ("J", "ii"), ("bb_cold_rbi", "iii"), ("oracle_rbi", "iv")):
        d = P.decide_series("s22-series-cu", _cmp(**{key: P.WORSE, "bb_lsq_mae": P.BETTER}), 0.26, 0.26)
        assert not d["gates"][gate] and not d["gates"]["passed"] and not d["advance"]
        assert f"fails gate(s) {gate} of" in d["verdict"]
    d = P.decide_series("s22-series-cu", _cmp(bb_lsq_mae=P.BETTER), 0.40, 0.26)        # share 1.54 x the base
    assert not d["gates"]["iii_share"] and not d["advance"] and d["gates"]["share_ratio"] == pytest.approx(0.40 / 0.26)
    d = P.decide_series("s22-series-cu", _cmp(bb_lsq_mae=P.NA), 0.26, 0.26)            # a non-finite primary signal
    assert not d["gates"]["passed"] and not d["advance"]
    assert P.decide_series("s22-series-cu", _cmp(rule=P.WORSE, J=P.WORSE), 0.26, 0.26)["eliminated"]


def _collector():
    spec = importlib.util.spec_from_file_location("_pilot_s22", REPO_ROOT / "scripts" / "15_pilot_collect.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_collector_paths_of_the_series_read():
    c = _collector()
    assert c.series_read(list(ARMS)) and c.series_read(["s22-series-cu"])
    assert not c.series_read(None) and not c.series_read([]) and not c.series_read(["s22-series-cu", "s15-beta-ln3"])
    md, js = c.output_paths("v3d-rpos", "oracle", None, None, list(ARMS))
    assert (md.name, js.name) == ("step22_series_pilot.md", "step22_series_pilot.json")
    md, js = c.output_paths("v3d-rpos", "oracle", None, None, ["s15-beta-ln3"])        # every earlier default kept
    assert md.name == "step15_pilot_tables_base-v3d-rpos.md"
    assert c.output_paths("v3-dense", "oracle", None, None)[0].name == "step15_pilot_tables.md"
    assert c.output_paths("v3d-rpos", "f0", None, None)[0].name == "step16_f0_joint_pilot.md"
    assert set(ARMS) <= set(c.TEXT)


# ------------------------------------------------------------------------------------------------
# truncated smoke run (real data)
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("variant, n_params, n_state", [("s22-series-cu", 1383, 80), ("s22-series-all", 1523, 115)])
def test_smoke_run_writes_finite_folders(real_profiles, tmp_path, variant, n_params, n_state):
    """the specification: a truncated run (two epochs) writes the ``oracle`` and ``cold`` folders with finite values."""
    from thermal.train.sfan_runner import RunSpec, is_done, run_sfan

    spec = RunSpec.from_variant(variant, epochs=2, min_epochs=0, eval_every=1, train_ids=(4, 6),
                                eval_ids=(16, 71, 58), truncate=600, figures=False)
    lines: list[str] = []
    res = run_sfan(spec, runs_root=tmp_path, log=lines.append)
    assert is_done(spec, tmp_path) and set(res) == {"oracle", "cold", "oracle-pm", "_done"}
    assert any(f"params {n_params}" in x for x in lines)
    for tag in ("oracle", "cold"):
        met = json.loads((tmp_path / spec.run_name(tag) / "metrics.json").read_text())
        assert met["n_params"] == n_params and met["n_state"] == n_state
        assert met["state_layout"].startswith(f"sfan-{n_state}-") and met["state_layout"].endswith(f"sr{n_state - 73}")
        assert math.isfinite(met["splits"]["test"]["pm"]["pooled"]["mse"])
        assert math.isfinite(met["correction_share"]) and "cold" in met["backbone_only"]
    import yaml

    cfg = yaml.safe_load((tmp_path / spec.primary_name / "config.yaml").read_text())
    assert cfg["model_config"]["series_channels"] == list(ARMS[variant])
    ck = torch.load(tmp_path / spec.primary_name / "model.pt", weights_only=False)
    model = SFAN(SFANConfig.from_dict(ck["config"]))
    model.load_state_dict(ck["state_dict"])
    assert model.n_state == n_state


# ------------------------------------------------------------------------------------------------
# the report (effective residues, copper step response)
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("series", [CU, ALL])
def test_effective_residues_reproduce_the_series_readout(series):
    from thermal.eval import series as S

    m = _model(series).double().eval()
    _randomize(m)
    a = S.nominal_poles(m)
    R, R_eff = m.dyn.R.detach().double(), S.effective_residues(m)
    assert torch.allclose(R_eff.sum(1), R.sum(1) + _series_sum(m), atol=1e-10)         # the DC gain is kept
    assert torch.equal(R_eff[..., [j for j in range(m.cfg.J) if j not in series]],
                       R[..., [j for j in range(m.cfg.J) if j not in series]])
    assert torch.equal(S.dc_gain(m), R_eff.sum(1))
    for j in series:
        y = S.linear_step_response(m, j, 3000)                               # the model's own recurrences
        s = torch.zeros_like(a)
        prev = torch.zeros_like(a)
        u_prev = 0.0
        for t in range(3000):                                               # a plain Foster readout with R_eff
            prev, s = s, a * s + (1 - a) * u_prev
            u_prev = 1.0
            want = R[..., j] @ s + (R_eff[..., j] - R[..., j]) @ prev        # the series part acts one sample later
            assert torch.allclose(y[t], want, atol=1e-10, rtol=0), (j, t)
    base = _model().double()
    assert torch.equal(S.effective_residues(base), base.dyn.R.detach().double())


def _series_sum(m: SFAN) -> torch.Tensor:
    """sum_p W as an [O, J] tensor (zero columns for the channels without series states)."""
    out = torch.zeros(len(m.cfg.outputs), m.cfg.J, dtype=torch.float64)
    W = m.dyn.series_weights().detach().double()
    for i, j in enumerate(m.cfg.series_channels):
        out[:, j] = W[..., i].sum(1)
    return out


def test_copper_step_response_summary():
    from thermal.eval import series as S

    m = _model(CU).double().eval()
    _randomize(m)
    rep = S.series_report(m, n_steps=60000)
    cs = rep["copper_step"]
    assert min(cs["min_k"]) >= 0.0                                           # non-negative weights: no dip
    assert all(f > 0 for f in cs["final_k"]) and cs["final_k"] == pytest.approx(rep["dc_gain_copper_k"])
    y = S.linear_step_response(m, 0, 60000)
    assert torch.allclose(y[-1], torch.tensor(cs["final_k"], dtype=torch.float64), rtol=2e-3)
    assert all(0 < a < b for a, b in zip(cs["t10_s"], cs["t50_s"]))
    assert len(rep["tau0_s"]) == 8 and len(rep["W_copper"]) == 4 and len(rep["W_copper"][0]) == 7
    # a known case: one pole, y = 1 - a^t reaches 50 % at the first t with a^t <= 0.5
    a = 0.8                                                                 # 0.8^4 = 0.41: 50 % at the fourth sample
    y1 = torch.tensor([[1 - a ** (t + 1)] for t in range(50)], dtype=torch.float64)
    r = S.response_summary(y1, torch.tensor([1.0], dtype=torch.float64), 0.5)
    assert r["t50_s"] == [2.0] and r["t10_s"] == [0.5] and r["min_k"] == [pytest.approx(0.2)]
    # the base and a signed model: a negative effective residue is counted, and a dip shows as a negative minimum
    base = _model().double()
    with torch.no_grad():
        base.dyn.R_raw[0, :4, 0] = -9.0                                      # softplus -> about 1e-4 K
    assert S.series_report(base, 2000)["n_negative_R_eff_copper"] == [0, 0, 0, 0]
