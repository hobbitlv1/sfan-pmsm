"""Step 18: the RWTH level-anchoring arms -- A2 (one learnable ambient constant in the boundary) and S3 (the
rotor level corrected by the low-passed innovation of the measured stator). Synthetic tests; the registry; one real-data
test that skips without ``data/processed/rwth``. The defaults (every earlier config, state_dict, forward) are unchanged."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from thermal.data import external
from thermal.models.sfan import STEP18_KEYS, SFAN, SFANConfig

from test_sfan import randomize_
from test_step12_transfer import _cfg, _phi7, need_rwth


def _rwth_models(seed: int = 3, **kw):
    """A randomized base rwth model and an S3 model carrying the same base weights (its own parts at their init)."""
    base = randomize_(SFAN(_cfg("rwth", chunk=64)), seed=seed).double()
    s3 = SFAN(_cfg("rwth", chunk=64, innovation_sensor="stator", **kw)).double()
    res = s3.load_state_dict(base.state_dict(), strict=False)
    assert not res.unexpected_keys and set(res.missing_keys) == {"inn.tau_nu", "inn.gate.weight", "inn.gate.bias"}
    return base, s3


def test_default_config_and_model_unchanged():
    d = SFANConfig().to_dict()
    assert not any(k in d for k in STEP18_KEYS) and SFANConfig.from_dict(d).to_dict() == d
    assert not any(k.startswith("inn.") or k.endswith("t_amb") for k in SFAN().state_dict())
    assert not any(k in _cfg("rwth").to_dict() for k in STEP18_KEYS) and SFAN(_cfg("rwth")).innovation_row is None


def test_s3_config_validation():
    for kw in ({"innovation_sensor": "rotor"}, {"innovation_sensor": "nope"},
               {"innovation_sensor": "stator", "innovation_gain_init": 2.0},
               {"innovation_sensor": "stator", "innovation_tau_init_s": 10.0},
               {"innovation_sensor": "stator", "observer": True, "observer_sensor": "stator"}):
        with pytest.raises(ValueError):
            _cfg("rwth", **kw)
    c = _cfg("rwth", innovation_sensor="stator")
    assert c.innovation_on and set(STEP18_KEYS) <= set(c.to_dict()) and SFANConfig.from_dict(c.to_dict()) == c


def test_s3_zero_gain_reproduces_the_base_and_needs_the_sensor():
    base, s3 = _rwth_models(innovation_gain_max=0.0)
    phi, tc, ta, y0, mask = _phi7(2, 300, seed=4)
    y0, mask[1, 230:] = y0[:, :2], False
    sens = tc + 5.0 + torch.sin(torch.arange(300, dtype=tc.dtype) / 50.0)
    for init in ("cold", "oracle-lsq"):
        a = base.forward_profiles(phi, tc, ta, mask, init=init, y0=y0).y
        b = s3.forward_profiles(phi, tc, ta, mask, init=init, y0=y0, sensor=sens).y
        assert torch.equal(a, b), init
    with pytest.raises(ValueError):
        s3.forward_profiles(phi, tc, ta, mask, init="cold", y0=y0)


def test_s3_correction_is_a_delayed_one_pole_of_the_innovation_on_the_rotor_row_only():
    base, s3 = _rwth_models()                                   # G = 0.75 (w = 0), tau = 600 s at init
    phi, tc, ta, y0, mask = _phi7(2, 400, seed=5)
    y0, mask[1, 330:] = y0[:, :2], False
    out_b = base.forward_profiles(phi, tc, ta, mask, init="cold", y0=y0)
    g = torch.Generator().manual_seed(1)
    sens = out_b.y[..., 1].detach() + 2.0 + 0.3 * torch.randn(2, 400, generator=g, dtype=tc.dtype)
    out = s3.forward_profiles(phi, tc, ta, mask, init="cold", y0=y0, sensor=sens, return_aux=True)
    assert torch.equal(out.y[..., 1], out_b.y[..., 1])          # the stator output stays the free prediction
    tau = float(out.aux["tau_inn_s"].detach())                 # 600 s up to the float32 rounding of the init logit
    assert abs(tau - 600.0) < 1e-3
    assert torch.allclose(out.aux["g_inn"], torch.full_like(out.aux["g_inn"], 0.75))
    a = math.exp(-1.0 / tau)
    for lane, n in ((0, 400), (1, 330)):
        innov = (sens[lane] - out_b.y[lane, :, 1]).detach().numpy()
        r, state = np.zeros(n), 0.0
        for t in range(n):                                      # r_t = a r_t-1 + (1 - a) innov_t-1, innov_-1 = 0
            state = a * state + (1.0 - a) * (innov[t - 1] if t > 0 else 0.0)
            r[t] = state
        delta = (out.y[lane, :n, 0] - out_b.y[lane, :n, 0]).detach().numpy()
        assert np.allclose(delta, 0.75 * r, atol=1e-9), lane
        assert np.allclose(out.aux["innov"][lane, :n].detach().numpy(), innov[:n])


def test_s3_gradients_and_refused_step_paths():
    base, s3 = _rwth_models()
    phi, tc, ta, y0, mask = _phi7(1, 200, seed=6)
    y0 = y0[:, :2]
    out = s3.forward_profiles(phi, tc, ta, mask, init="cold", y0=y0, sensor=tc + 3.0 + phi[..., 0])
    out.y[..., 0].sum().backward()
    assert s3.inn.tau_nu.grad is not None and torch.isfinite(s3.inn.tau_nu.grad)
    assert s3.inn.gate.bias.grad is not None and s3.inn.gate.weight.grad is not None
    with pytest.raises(NotImplementedError):
        s3.forward_step_loop(phi, tc, ta, mask, init="cold", y0=y0)
    st = s3.init_state(phi[:, 0], tc[:, 0], ta[:, 0], "cold", y0)
    with pytest.raises(NotImplementedError):
        s3.step(phi[:, 0], tc[:, 0], ta[:, 0], st)
    with pytest.raises(NotImplementedError):
        s3.forecast_hold(st, phi[:, 0], tc[:, 0], ta[:, 0], 10)


def test_a2_boundary_ignores_the_ambient_input_and_the_parameter_groups():
    from thermal.train.sfan_runner import Trainable

    base, a2 = SFAN(_cfg("rwth")), SFAN(_cfg("rwth", ambient_learn=True, ambient_learn_init_c=20.0))
    assert set(a2.state_dict()) - set(base.state_dict()) == {"dyn.t_amb"} and float(a2.dyn.t_amb) == 20.0
    tc = torch.tensor([30.0, 40.0])
    tb1, tb2 = a2.dyn.boundary(tc, tc.clone()), a2.dyn.boundary(tc, tc + 7.0)
    assert torch.equal(tb1, tb2) and torch.allclose(tb1, tc + torch.sigmoid(a2.dyn.eta) * (20.0 - tc))
    assert torch.equal(base.dyn.boundary(tc, tc.clone()), tc)             # ambient := coolant in the base: T_b = T_c
    phi, tc, ta, y0, mask = _phi7(2, 200, seed=7)
    out = randomize_(a2, seed=2).double().forward_profiles(phi, tc, ta, mask, init="oracle-lsq", y0=y0[:, :2])
    assert torch.isfinite(out.y).all()
    groups = {g["name"]: g for g in Trainable(a2, 3e-3, 1e-2, 1e-4).param_groups()}
    assert any(p is a2.dyn.t_amb for p in groups["phys(eta,varpi)"]["params"])
    s3 = SFAN(_cfg("rwth", innovation_sensor="stator"))
    groups = {g["name"]: g for g in Trainable(s3, 3e-3, 1e-2, 1e-4).param_groups()}
    assert any(p is s3.inn.tau_nu for p in groups["phys(eta,varpi)"]["params"])
    assert any(p is s3.inn.gate.bias for p in groups["nets"]["params"])


def test_registry_and_arm_configs():
    from thermal.train.sfan_runner import STEP12_VARIANTS, STEP18_VARIANTS, RunSpec, build_loss, model_config_dict, ts_of

    assert set(STEP18_VARIANTS) == {"v3d-rwth-A2", "v3d-rwth-S3", "v3d-rwth-S1S3"}
    assert set(STEP12_VARIANTS) == {"v3d-rwth-A", "v3d-rwth-S1", "v3d-hust4", "v3d-hust10", "v3d-hust10b"}
    skip = ("variant", "model_yaml")
    base = {k: v for k, v in RunSpec.from_variant("v3d-rwth-A").as_dict().items() if k not in skip}
    arms = {"v3d-rwth-A2": (7, True, False), "v3d-rwth-S3": (7, False, True), "v3d-rwth-S1S3": (8, False, True)}
    for v, (n_phi, amb, inn) in arms.items():
        s = RunSpec.from_variant(v)
        assert {k: x for k, x in s.as_dict().items() if k not in skip} == base         # the step-12 recipe unchanged
        c = SFANConfig.from_dict(model_config_dict(s))
        assert c.n_phi == n_phi and c.ambient_learn is amb and c.innovation_on is inn
        assert c.outputs == ("rotor", "stator") and ts_of(s) == 1.0 and build_loss(s)[1].targets.weights == [1.0, 0.3]
    for arm, b in (("rwth_a2", "rwth"), ("rwth_s3", "rwth"), ("rwth_s1_s3", "rwth_s1")):
        da = _cfg(arm).to_dict()
        assert {k: v for k, v in da.items() if k not in STEP18_KEYS} == _cfg(b).to_dict(), arm


@need_rwth
def test_sensor_batch_matches_the_prediction_signal():
    from thermal.data.packing import pack
    from thermal.train.sfan_runner import RunSpec, run_context, sensor_batch, sensor_signal

    profs = external.load_profiles("rwth")
    ctx = run_context(RunSpec.from_variant("v3d-rwth-S3"))
    inputs = {p: ctx.prepare(profs[p], p) for p in (25, 32)}
    b = pack(inputs, [25, 32])
    sens = sensor_batch(inputs, [25, 32], b.mask.shape[1], 1, 2.0)
    assert tuple(sens.shape) == tuple(b.mask.shape)
    for i, p in enumerate((25, 32)):
        sg = sensor_signal(inputs[p].y, 2.0, 1)
        assert np.allclose(sens[i, :len(sg)].numpy(), sg) and np.all(sens[i, len(sg):].numpy() == sg[-1])
