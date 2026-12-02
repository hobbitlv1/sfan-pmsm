"""SFAN / SPEN model code (step 2a): shapes, parameter counts, export ops, scan == step equivalence,
initial states, closed-form hold forecast and headroom."""

from __future__ import annotations

import io
import math

import pytest
import torch

from thermal.data.load import REPO_ROOT
from thermal.models.sfan import (
    PLAN_TAU0_S,
    SFAN,
    SFANConfig,
    SFANState,
    SFANStepNet,
    attention_param_count,
    effective_param_count,
)
from thermal.models.spen import SPEN, SPENConfig

#: The step-2a layout (5 query rows incl. the signed pm+ row, ZOH one-poles, oracle rule 'pm'); the step-2b
#: defaults are delayed injection, 4 query rows + margin and oracle rule 'lsq' (tests/test_sfan_training.py).
LEGACY: dict = {"delayed_injection": False, "pm_plus_row": True, "oracle_rule": "pm"}

VARIANTS: dict[str, dict] = {
    "default": {},
    "zoh": {"delayed_injection": False},
    "legacy_2a": LEGACY,
    "no_corr_zoh": {"corrections": False, "delayed_injection": False},
    "wiener_zoh": {"hammerstein": False, "delayed_injection": False},
    "dense": {"attention": False},
    "no_corr": {"corrections": False},
    "lti": {"schedule": False},
    "wiener": {"hammerstein": False},
    "unanchored": {"anchored_copper": False},
    "k4_j2": {"K": 4, "J": 2},
    "beta_ln3": {"beta": math.log(3.0)},
    "no_margin": {"margin_head": False},
}


def randomize_(model: torch.nn.Module, seed: int = 0) -> torch.nn.Module:
    """Give every parameter a random non-trivial value (zero-initialised heads/schedules included)."""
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


def synthetic_inputs(B: int, T: int, dtype: torch.dtype, seed: int = 0, lengths: list[int] | None = None):
    """Smooth random phi in [-1, 1], coolant 20..80 degC, ambient 20..30 degC, targets, mask."""
    gen = torch.Generator().manual_seed(seed)
    walk = torch.randn(B, T, 14, generator=gen, dtype=torch.float64).cumsum(1) * 0.05
    phi = torch.tanh(walk + torch.randn(B, 1, 14, generator=gen, dtype=torch.float64))
    phi[..., 5] = phi[..., 0] ** 2 * 0.5 + phi[..., 1] ** 2 * 0.5                     # i_s2 >= 0
    coolant = 50.0 + 30.0 * torch.tanh(0.2 * torch.randn(B, T, generator=gen, dtype=torch.float64).cumsum(1) * 0.05)
    ambient = 25.0 + 5.0 * torch.tanh(torch.randn(B, T, generator=gen, dtype=torch.float64).cumsum(1) * 0.01)
    y0 = coolant[:, 0:1] + 10.0 * torch.rand(B, 4, generator=gen, dtype=torch.float64)
    lengths = lengths or [T] * B
    mask = torch.arange(T)[None, :] < torch.tensor(lengths)[:, None]
    return phi.to(dtype), coolant.to(dtype), ambient.to(dtype), y0.to(dtype), mask


def rollout(model: SFAN, phi, coolant, ambient, state: SFANState):
    """Iterate ``step`` over T samples; returns y [B, T, 4], margin [B, T] (or None) and the final state."""
    ys, ms = [], []
    for t in range(phi.shape[1]):
        out, state = model.step(phi[:, t], coolant[:, t], ambient[:, t], state)
        ys.append(out.y)
        if out.margin is not None:
            ms.append(out.margin)
    return torch.stack(ys, 1), (torch.stack(ms, 1) if ms else None), state


# ------------------------------------------------------------------------------------------------
def test_param_counts_and_stepnet_shapes():
    print()
    for name, kw in VARIANTS.items():
        m = SFAN(**kw)
        pc = m.param_counts()
        print(f"  SFAN {name:11s} params {pc}  state {m.n_state}")
        assert pc["total"] <= 2_000
    m = SFAN(**LEGACY)
    assert m.param_counts() == {"loss_net": 291, "schedule": 32, "head": 886, "dynamics": 169, "total": 1378}
    assert m.n_state == 46
    net = randomize_(SFANStepNet(SFANConfig(**LEGACY)))
    phi, tok = torch.rand(3, 14), torch.rand(3, 40)
    P, g, rho, mu = net(phi, tok)
    assert P.shape == (3, 3) and g.shape == (3, 8) and rho.shape == (3, 5) and mu.shape == (3, 1)
    assert (P > 0).all() and (P < 1).all() and (g.abs() < 1).all() and (rho.abs() < 1).all()
    spen = SPEN()
    print(f"  SPEN params {spen.param_counts()}")
    assert spen.param_counts()["total"] == 601


def test_dense_head_matches_attention_size():
    att = SFAN().param_counts()["head"]
    dense = SFAN(attention=False).param_counts()["head"]
    assert att == attention_param_count(SFANConfig())
    assert abs(dense - att) / att < 0.05


def test_stepnet_exports_with_allowed_ops():
    """Classic exporter, opset 13, constant folding: only the NPU op set (+ Transpose of K)."""
    onnx = pytest.importorskip("onnx")
    net = randomize_(SFANStepNet(SFANConfig())).eval()
    buf = io.BytesIO()
    torch.onnx.export(net, (torch.rand(1, 14), torch.rand(1, 40)), buf, dynamo=False, opset_version=13,
                      do_constant_folding=True, input_names=["phi", "state_tokens"],
                      output_names=["P", "g", "rho", "mu"])
    model = onnx.load_from_string(buf.getvalue())
    ops = {n.op_type for n in model.graph.node}
    allowed = {"Gemm", "MatMul", "Tanh", "Sigmoid", "Softmax", "Reshape", "Slice", "Add", "Transpose", "Constant"}
    print("\n  StepNet ONNX ops:", sorted(ops))
    assert ops <= allowed, ops - allowed
    assert not ops & {"Mul", "Div", "Gather", "Concat", "LayerNormalization", "Softplus", "Exp"}


@pytest.mark.parametrize("variant", list(VARIANTS))
@pytest.mark.parametrize("init", ["cold", "oracle"])
def test_forward_profiles_equals_step_float64(variant, init):
    model = randomize_(SFAN(chunk=64, **VARIANTS[variant]), seed=1).double()
    phi, tc, ta, y0, mask = synthetic_inputs(3, 333, torch.float64, seed=2, lengths=[333, 290, 100])
    out = model.forward_profiles(phi, tc, ta, mask, init=init, y0=y0)
    for b, n in enumerate(mask.sum(1).tolist()):
        st = model.init_state(phi[b:b + 1, 0], tc[b:b + 1, 0], ta[b:b + 1, 0], init, y0[b:b + 1])
        y, margin, fin = rollout(model, phi[b:b + 1, :n], tc[b:b + 1, :n], ta[b:b + 1, :n], st)
        assert (out.y[b, :n] - y[0]).abs().max().item() < 1e-8
        if margin is not None:
            assert (out.margin[b, :n] - margin[0]).abs().max().item() < 1e-8
        # padded tail holds the state; final state = state after the last valid step
        assert (out.final_state.flat()[b] - fin.flat()[0]).abs().max().item() < 1e-8


@pytest.mark.parametrize("variant", ["default", "wiener", "lti"])
def test_forward_profiles_equals_step_float32(variant):
    model = randomize_(SFAN(**VARIANTS[variant]), seed=3)
    phi, tc, ta, y0, mask = synthetic_inputs(2, 400, torch.float32, seed=4, lengths=[400, 257])
    for init in ("cold", "oracle"):
        out = model.forward_profiles(phi, tc, ta, mask, init=init, y0=y0)
        st = model.init_state(phi[:, 0], tc[:, 0], ta[:, 0], init, y0)
        y, _, _ = rollout(model, phi, tc, ta, st)
        err = max((out.y[b, :n] - y[b, :n]).abs().max().item() for b, n in enumerate([400, 257]))
        assert err < 1e-4, err


def test_forward_profiles_equals_step_long_float64():
    """Default model over 6 h (43,200 steps, 338 chunks) in float64."""
    model = randomize_(SFAN(), seed=5).double()
    phi, tc, ta, y0, mask = synthetic_inputs(1, 43_200, torch.float64, seed=6)
    out = model.forward_profiles(phi, tc, ta, mask, init="oracle", y0=y0)
    st = model.init_state(phi[:, 0], tc[:, 0], ta[:, 0], "oracle", y0)
    with torch.no_grad():
        y, _, _ = rollout(model, phi, tc, ta, st)
    assert (out.y - y).abs().max().item() < 1e-8


def test_gradients_finite_with_padding():
    model = randomize_(SFAN(), seed=7)
    phi, tc, ta, y0, mask = synthetic_inputs(3, 500, torch.float32, seed=8, lengths=[500, 321, 64])
    target = tc[..., None] + 10.0
    out = model.forward_profiles(phi, tc, ta, mask, init="oracle", y0=y0)
    err = (out.y - target) ** 2 + out.margin[..., None]
    loss = (err * mask[..., None]).sum() / mask.sum()
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, name


def test_attention_weights_and_aux():
    model = randomize_(SFAN(**LEGACY), seed=9)
    phi, tc, ta, _, mask = synthetic_inputs(2, 50, torch.float32, seed=10)
    out = model.forward_profiles(phi, tc, ta, mask, return_aux=True)
    A = out.aux["attn"]
    assert A.shape == (2, 50, 5, 8)
    assert torch.allclose(A.sum(-1), torch.ones(2, 50, 5), atol=1e-6)
    tau = out.aux["tau_s"]
    tau0 = model.dyn.tau0()
    assert (tau >= tau0 * math.exp(-model.cfg.beta) * (1 - 1e-5)).all()
    assert (tau <= tau0 * math.exp(model.cfg.beta) * (1 + 1e-5)).all()


def test_poles_initial_grid_and_order():
    m = SFAN()
    tau0 = m.dyn.tau0().double()
    assert torch.allclose(tau0, torch.tensor(PLAN_TAU0_S, dtype=torch.float64), rtol=1e-5)
    randomize_(m, seed=11)
    assert (torch.diff(m.dyn.tau0()) > 0).all() and m.dyn.tau0()[0] > m.cfg.tau_min_s
    with pytest.raises(ValueError):
        SFAN(chunk=1024, beta=math.log(3.0))                                    # exponent bound


def test_initial_states_and_unit_dc_gain():
    model = randomize_(SFAN(**LEGACY), seed=12).double()
    phi, tc, ta, y0, _ = synthetic_inputs(4, 2, torch.float64, seed=13)
    cold = model.init_state(phi[:, 0], tc[:, 0], ta[:, 0], "cold")
    tb0 = model.dyn.boundary(tc[:, 0], ta[:, 0])
    assert torch.equal(cold.s, torch.zeros_like(cold.s)) and torch.allclose(cold.b, tb0[:, None].expand(4, 8))
    # unit DC gain from the boundary: zero losses, b = T_b -> every output = T_b
    assert torch.allclose(model.dyn.spine(cold.s, cold.b), tb0[:, None].expand(4, 4), atol=1e-12)
    orc = model.init_state(phi[:, 0], tc[:, 0], ta[:, 0], "oracle", y0)
    assert torch.allclose(model.dyn.spine(orc.s, orc.b)[:, 0], y0[:, 0], atol=1e-10)
    lsq = SFAN(**{**LEGACY, "oracle_rule": "lsq", "oracle_ridge": 1e-9}).double()
    lsq.load_state_dict(model.state_dict())
    st = lsq.init_state(phi[:, 0], tc[:, 0], ta[:, 0], "oracle", y0)
    assert torch.allclose(lsq.dyn.spine(st.s, st.b), y0, atol=1e-4)
    # flat round trip
    flat = orc.flat()
    assert flat.shape == (4, 46)
    back = SFANState.from_flat(flat, 8, 4, 6)
    assert torch.equal(back.flat(), flat)


@pytest.mark.parametrize("variant", ["no_corr", "wiener_no_corr", "default", "unanchored"])
def test_forecast_hold_equals_rollout(variant):
    kw = {"no_corr": {"corrections": False}, "wiener_no_corr": {"hammerstein": False, "corrections": False},
          "default": {}, "unanchored": {"anchored_copper": False}}[variant]
    # ZOH form: the manual frozen-attention roll-out below injects the present input (delayed form:
    # tests/test_sfan_training.py::test_forecast_hold_delayed_equals_rollout)
    model = randomize_(SFAN(**kw, delayed_injection=False), seed=14).double()
    phi, tc, ta, y0, _ = synthetic_inputs(2, 200, torch.float64, seed=15)
    state = model.init_state(phi[:, 0], tc[:, 0], ta[:, 0], "oracle", y0)
    with torch.no_grad():
        _, _, state = rollout(model, phi, tc, ta, state)                      # some history
        ph, c, a = phi[:, -1], tc[:, -1] + 3.0, ta[:, -1]
        for n in (1, 7, 600, 3600):
            fc = model.forecast_hold(state, ph, c, a, n)
            st = state
            frozen = None
            for _ in range(n):
                if model.cfg.corrections and frozen is None:
                    tok = model.dyn.tokens(model.loss_states(st.s), st.b, c)
                    _, _, rho, mu = model.net(ph, tok)
                    frozen = model.dyn.correction_inputs(rho, mu)
                out, st_new = model.step(ph, c, a, st)
                if model.cfg.corrections:                                    # attention frozen at t
                    la_r = torch.tensor(model.dyn.log_a_r(), dtype=torch.float64)
                    cbar = st.c + (-torch.expm1(la_r)) * (frozen - st.c)
                    st_new = SFANState(st_new.s, st_new.b, cbar)
                st = st_new
            y_lin_roll = model.dyn.spine(model.loss_states(st.s), st.b)
            assert (fc.y_lin - y_lin_roll).abs().max().item() < 1e-5
            y_roll = model._outputs(y_lin_roll, st.c).y if model.cfg.corrections else y_lin_roll
            assert (fc.y - y_roll).abs().max().item() < 1e-5


def test_headroom_reproduces_limit():
    model = randomize_(SFAN(), seed=16).double()
    with torch.no_grad():
        model.dyn.R.abs_()                                                    # positive copper residues
        phi, tc, ta, y0, _ = synthetic_inputs(3, 120, torch.float64, seed=17)
        state = model.init_state(phi[:, 0], tc[:, 0], ta[:, 0], "oracle", y0)
        _, _, state = rollout(model, phi, tc, ta, state)
        ph = phi[:, -1].clone()
        ph[:, 5] = torch.tensor([0.3, 0.05, 0.6], dtype=torch.float64)          # present copper loss
        for n in (240, 1800):
            base = model.forecast_hold(state, ph, tc[:, -1], ta[:, -1], n).y[:, 0]
            t_lim = base + torch.tensor([5.0, -2.0, 20.0], dtype=torch.float64)
            hr = model.headroom(state, ph, tc[:, -1], ta[:, -1], n, t_lim)
            fc = model.forecast_hold(state, ph, tc[:, -1], ta[:, -1], n, p1_scale=hr.rho2)
            assert (fc.y[:, 0] - t_lim).abs().max().item() < 1e-8
            assert torch.allclose(hr.p1_allowed, hr.rho2 * ph[:, 5])
            # G_1 P_1 equals the forecast difference for doubling the copper loss
            d = model.forecast_hold(state, ph, tc[:, -1], ta[:, -1], n, p1_scale=2.0).y[:, 0] - base
            assert torch.allclose(d, hr.G[:, 0] * ph[:, 5], atol=1e-10)
    with pytest.raises(ValueError):
        SFAN(anchored_copper=False).headroom(state, ph.float(), tc[:, -1].float(), ta[:, -1].float(), 10, 90.0)


def test_spen_forward_equals_step():
    for dtype, tol in ((torch.float64, 1e-8), (torch.float32, 1e-4)):
        model = randomize_(SPEN(), seed=18).to(dtype)
        phi, tc, ta, y0, mask = synthetic_inputs(2, 400, dtype, seed=19, lengths=[400, 233])
        for init in ("cold", "oracle"):
            out = model.forward_profiles(phi, tc, ta, mask, init=init, y0=y0)
            st = model.init_state(tc[:, 0], ta[:, 0], init, y0)
            ys = []
            for t in range(400):
                y, st = model.step(phi[:, t], tc[:, t], ta[:, t], st)
                ys.append(y)
            y = torch.stack(ys, 1)
            for b, n in enumerate([400, 233]):
                assert (out.y[b, :n] - y[b, :n]).abs().max().item() < tol
    assert torch.allclose(SPEN().tau0().double(), torch.tensor(SPENConfig().tau0_init_s, dtype=torch.float64))


def test_model_configs_match_code_defaults():
    sfan = SFANConfig.from_yaml(REPO_ROOT / "configs" / "model" / "sfan.yaml")
    assert sfan == SFANConfig()
    spen = SPENConfig.from_yaml(REPO_ROOT / "configs" / "model" / "spen.yaml")
    assert spen == SPENConfig()


def test_effective_param_count_ignores_masked_weights():
    m = SFAN()
    raw = sum(p.numel() for p in m.parameters())
    assert raw > effective_param_count(m)                                     # masked schedule/readout
