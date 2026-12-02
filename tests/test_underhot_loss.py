"""Step-15 arm v1-under-hot: the hot-region under-prediction hinge of the composite loss.

UH_p = mean over valid hot-region pm steps of max(0, (y - yhat)_K - delta)^2 [K^2], hot: y_degC >= T_hot,p (V2's
rule), added to L_p as r * lambda_u * UH_p (``thermal.losses.composite`` module docstring). Checked here: off by
default and bit-identical to V1 (loss, logs, gradients, serialisation), the hinge value on constructed batches
(0.5 K -> 0, 3 K -> lambda_u * 4 K^2), over-prediction and cold samples silent, padding / masked steps / external
zero weights excluded, a profile without hot samples -> 0, the warm-up / ramp schedule, the degC reconstruction
with target_scale / target_offset, and the two YAMLs (round trip, differ from v1.yaml only in the block).
"""

from __future__ import annotations

import math
from dataclasses import asdict

import pytest
import torch
import yaml

from thermal.losses.asym import hot_region_mask, hot_region_weights
from thermal.losses.composite import CONFIG_DIR, CompositeLoss, LossConfig, UnderHotConfig, load_loss_config, preset

ARMS = {"05": 0.5, "1": 1.0}            # YAML tag -> lambda_u
KEY = "term/under_hot_k2"
LOG_REL = 1e-6                          # logged values are float32 (composite._scalar)
OTHER = {KEY, "loss", "loss_mean_head"}  # log keys the term changes
NAN = float("nan")


def _mask(lengths: list[int], T: int) -> torch.Tensor:
    return torch.arange(T)[None, :] < torch.tensor(lengths)[:, None]


def _arm(tag: str = "05", **kw) -> CompositeLoss:
    return CompositeLoss.from_config(CONFIG_DIR / f"v1-underhot{tag}.yaml", **kw)


def _on(lam: float = 0.5, **kw) -> LossConfig:
    cfg = preset("v1")
    cfg.under_hot = UnderHotConfig(enabled=True, lambda_u=lam, **kw)
    return cfg


def _others(logs: dict[str, float]) -> dict[str, float]:
    return {k: v for k, v in logs.items() if k not in OTHER}


def _random_batch(seed: int = 0, B: int = 3, T: int = 600):
    """degC targets of 4 outputs, noisy prediction, one shorter (right-padded) profile; float32 like the runner."""
    g = torch.Generator().manual_seed(seed)
    t = torch.linspace(0, 1, T)
    y = 40.0 + 50.0 * torch.sin(3.0 * t)[None, :, None] * torch.rand(B, 1, 4, generator=g) + 5 * torch.rand(B, 1, 4,
                                                                                                          generator=g)
    pred = y + 2.0 * torch.randn(B, T, 4, generator=g)
    mask = torch.ones(B, T, dtype=torch.bool)
    mask[1, 450:] = False
    weights = (torch.rand(B, T, generator=g) > 0.1).float()
    return pred, y, mask, torch.tensor([4, 47, 58]), weights


def _ramp_batch(dtype: torch.dtype = torch.float64):
    """Two pm ramps in degC (0.5 K steps), stator outputs = 0.8 pm, right padding = NaN.

    profile 0: 40 ... 99 degC (119 steps), T_hot = 0.85 * 99 = 84.15 -> hot = the 30 steps >= 84.5
    profile 1: 30 ... 79 degC ( 99 steps), T_hot = 0.85 * 79 = 67.15 -> hot = the 24 steps >= 67.5
    """
    T = 119
    y = torch.full((2, T, 4), NAN, dtype=dtype)
    y[0, :, 0] = 40.0 + 0.5 * torch.arange(119, dtype=dtype)
    y[1, :99, 0] = 30.0 + 0.5 * torch.arange(99, dtype=dtype)
    y[..., 1:] = 0.8 * y[..., :1]
    m = _mask([119, 99], T)
    thr = torch.tensor([84.15, 67.15], dtype=dtype)[:, None]
    hot = m & (y[..., 0] >= thr)
    assert hot.sum(dim=1).tolist() == [30, 24]
    return y, m, hot


def _shift_pm(y: torch.Tensor, where: torch.Tensor, d: float) -> torch.Tensor:
    """Prediction = target, except pm = y - d (under-prediction by d K) on ``where``."""
    pred = y.clone()
    pred[..., 0] = torch.where(where, y[..., 0] - d, y[..., 0])
    return pred


def _pair(cfg_or_tag, pred, y, m, epoch=None, scale=None, offset=None, **kw):
    """(loss, logs) of the arm and of plain V1 on the same batch and epoch."""
    arm = _arm(cfg_or_tag, target_scale=scale, target_offset=offset) if isinstance(cfg_or_tag, str) else \
        CompositeLoss(cfg_or_tag, target_scale=scale, target_offset=offset)
    v1 = CompositeLoss.from_config("v1", target_scale=scale, target_offset=offset)
    arm.set_epoch(epoch)
    v1.set_epoch(epoch)
    la, loga = arm(pred, y, m, **kw)
    lv, logv = v1(pred, y, m, **kw)
    return la, loga, lv, logv


# ----------------------------------------------------------------------------------------------
# (1) off by default: bit-identical to V1
# ----------------------------------------------------------------------------------------------
def test_default_off_is_bit_identical_to_v1() -> None:
    v1_yaml = yaml.safe_load((CONFIG_DIR / "v1.yaml").read_text(encoding="utf-8"))
    assert "under_hot" not in preset("v1").to_dict() and "under_hot" not in v1_yaml
    assert LossConfig().under_hot == UnderHotConfig() and not UnderHotConfig().enabled
    off_block = {**v1_yaml, "under_hot": {"enabled": False}}
    off_nondefault = {**v1_yaml, "under_hot": {"enabled": False, "lambda_u": 1.0}}
    sources = {"LossConfig()": LossConfig(), "preset": preset("v1"), "v1.yaml": CONFIG_DIR / "v1.yaml",
               "block off": off_block, "block off, lambda 1": off_nondefault}
    fns = {k: CompositeLoss.from_config(src) for k, src in sources.items()}
    for k in ("LossConfig()", "preset", "v1.yaml", "block off"):
        assert fns[k].to_config() == v1_yaml, k                     # the default block is never serialised
    full = {**v1_yaml, "under_hot": asdict(UnderHotConfig(enabled=False, lambda_u=1.0))}
    assert fns["block off, lambda 1"].to_config() == full           # a non-default block is kept (round trip)
    assert CompositeLoss.from_config(full).to_config() == full
    pred0, y, mask, ids, weights = _random_batch()
    for epoch in (0, 10, 34, None):
        for kw in ({}, {"profile_ids": ids}, {"weights": weights, "peak_mask": weights > 0.5}):
            ref = None
            for k, fn in fns.items():
                fn.set_epoch(epoch)
                pred = pred0.clone().requires_grad_(True)
                loss, logs = fn(pred, y, mask, **kw)
                (g,) = torch.autograd.grad(loss, pred)
                assert KEY not in logs
                assert all(math.isfinite(v) for v in logs.values())
                if ref is None:
                    ref = (loss.detach(), logs, g)
                    continue
                assert torch.equal(loss.detach(), ref[0]), (k, epoch, kw.keys())
                assert logs == ref[1], (k, epoch)
                assert torch.equal(g, ref[2]), (k, epoch)


def test_config_checks() -> None:
    d = preset("v1").to_dict()
    with pytest.raises(ValueError, match="unknown"):
        load_loss_config({**d, "under_hot": {"enabled": True, "lambda": 0.5}})
    with pytest.raises(ValueError, match="under_hot"):
        load_loss_config({**d, "under_hot": {"enabled": True, "lambda_u": -1.0}})
    with pytest.raises(ValueError, match="under_hot"):
        load_loss_config({**d, "under_hot": {"enabled": True, "frac_hot": 0.0}})


# ----------------------------------------------------------------------------------------------
# (2) value on a constructed batch: 0.5 K -> 0, 3 K -> lambda_u * (3 - 1)^2
# ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("tag", sorted(ARMS))
def test_hinge_value_on_constructed_batch(tag: str) -> None:
    lam = ARMS[tag]
    y, m, hot = _ramp_batch()
    la, loga, lv, logv = _pair(tag, _shift_pm(y, hot, 0.5), y, m)    # epoch None: r = 1
    assert loga["ramp"] == 1.0
    assert loga[KEY] == 0.0
    assert torch.equal(la, lv)                                       # silent below delta = 1 K
    la, loga, lv, logv = _pair(tag, _shift_pm(y, hot, 3.0), y, m)
    assert loga[KEY] == pytest.approx(4.0, rel=LOG_REL)
    assert float((la - lv).detach()) == pytest.approx(lam * 4.0, rel=1e-12)
    assert _others(loga) == _others(logv)                     # every other component unchanged
    # float32 (the runner's dtype)
    y32, m32, hot32 = _ramp_batch(torch.float32)
    la, loga, lv, _ = _pair(tag, _shift_pm(y32, hot32, 3.0), y32, m32)
    assert loga[KEY] == pytest.approx(4.0, rel=1e-4)
    assert float((la - lv).detach()) == pytest.approx(lam * 4.0, rel=1e-4)


def test_hinge_is_quadratic_above_delta() -> None:
    y, m, hot = _ramp_batch()
    for d in (1.0, 1.5, 2.0, 6.0):
        _, loga, _, _ = _pair("05", _shift_pm(y, hot, d), y, m)
        assert loga[KEY] == pytest.approx(max(0.0, d - 1.0) ** 2, rel=LOG_REL, abs=1e-12), d


# ----------------------------------------------------------------------------------------------
# (3) over-prediction and (4) cold samples contribute nothing
# ----------------------------------------------------------------------------------------------
def test_over_prediction_is_silent() -> None:
    y, m, hot = _ramp_batch()
    for d in (-3.0, -10.0):                                          # yhat above y in the hot region
        la, loga, lv, _ = _pair("1", _shift_pm(y, hot, d), y, m)
        assert loga[KEY] == 0.0
        assert torch.equal(la, lv)


def test_cold_samples_are_silent() -> None:
    y, m, hot = _ramp_batch()
    cold = m & ~hot
    la, loga, lv, _ = _pair("1", _shift_pm(y, cold, 3.0), y, m)     # 3 K under-prediction below T_hot only
    assert loga[KEY] == 0.0
    assert torch.equal(la, lv)
    _, loga, _, _ = _pair("1", _shift_pm(y, m, 3.0), y, m)          # everywhere: the mean is over hot steps only
    assert loga[KEY] == pytest.approx(4.0, rel=LOG_REL)
    # a fixed T_hot: 90 degC -> profile 0 hot from 90 degC, profile 1 (max 79 degC) has no hot step -> 0
    _, loga, _, _ = _pair(_on(1.0, t_hot_c=90.0), _shift_pm(y, m, 3.0), y, m)
    assert loga[KEY] == pytest.approx((4.0 + 0.0) / 2, rel=LOG_REL)
    # a sample just below T_hot of the per-profile rule (84.0 < 84.15) is cold
    pred = _shift_pm(y, hot, 3.0)
    k = int(torch.nonzero(y[0, :, 0] == 84.0))
    pred[0, k, 0] = 84.0 - 50.0
    _, loga, _, _ = _pair("1", pred, y, m)
    assert loga[KEY] == pytest.approx(4.0, rel=LOG_REL)


# ----------------------------------------------------------------------------------------------
# (5) padding, masked steps, external zero weights, profiles without a hot sample
# ----------------------------------------------------------------------------------------------
def test_padding_masked_steps_and_weights_are_excluded() -> None:
    y, m, hot = _ramp_batch()
    pred = _shift_pm(y, hot, 3.0)
    assert torch.isnan(y[1, 99:]).all() and torch.isnan(pred[1, 99:]).all()   # NaN padding (target and pred)
    # an interior masked step with a huge label (would raise T_hot to 425 degC) and a huge under-prediction
    y2, pred2, m2 = y.clone(), pred.clone(), m.clone()
    y2[0, 20, 0], pred2[0, 20, 0], m2[0, 20] = 500.0, 0.0, False
    # an empty third lane (all padding): not a valid profile, must not dilute the mean over profiles
    y3 = torch.cat([y2, torch.full_like(y2[:1], 1e3)], dim=0)
    pred3 = torch.cat([pred2, torch.full_like(pred2[:1], -1e3)], dim=0)
    m3 = torch.cat([m2, torch.zeros_like(m2[:1])], dim=0)
    hot3 = torch.cat([hot, torch.zeros_like(hot[:1])], dim=0)
    for yy, pp, mm, hh in ((y, pred, m, hot), (y2, pred2, m2, hot), (y3, pred3, m3, hot3)):
        pp = pp.clone().requires_grad_(True)
        la, loga, lv, _ = _pair("1", pp, yy, mm)
        assert loga[KEY] == pytest.approx(4.0, rel=LOG_REL)
        assert float((la - lv).detach()) == pytest.approx(4.0, rel=1e-12)
        g_arm, = torch.autograd.grad(la, pp)
        g_v1, = torch.autograd.grad(lv, pp)
        assert torch.isfinite(g_arm).all()
        diff = g_arm - g_v1                                          # the hinge's own gradient
        assert (diff[..., 1:] == 0).all()                            # rotor only
        assert (diff[..., 0][~hh] == 0).all()                       # cold, padded, masked steps
        assert (diff[..., 0][hh] < 0).all()                          # raising yhat lowers the penalty
    # external weights (step-13 label weights): a weight-0 hot step is not scored, as in base / MAE
    w = torch.ones(2, y.shape[1], dtype=y.dtype)
    pred4 = pred.clone()
    k0 = torch.nonzero(hot[0]).flatten()[:5]
    pred4[0, k0, 0] = y[0, k0, 0] - 10.0                              # 10 K under-prediction ...
    w[0, k0] = 0.0                                                    # ... on unscored steps
    _, loga, _, _ = _pair("1", pred4, y, m, weights=w)
    assert loga[KEY] == pytest.approx(4.0, rel=LOG_REL)
    _, loga, _, _ = _pair("1", pred4, y, m)                          # unweighted: they count
    assert loga[KEY] == pytest.approx(((25 * 4.0 + 5 * 81.0) / 30 + 4.0) / 2, rel=LOG_REL)


def test_label_spikes_and_peak_mask_are_excluded() -> None:
    """The hinge reads the peak term's step set: a hot-region label glitch is neither an under-prediction nor T_hot."""
    y, m, hot = _ramp_batch()
    pred = _shift_pm(y, m, 3.0)                                      # 3 K under-prediction on every valid pm step
    for k in (100, 118):                                             # inside the hot region / at the profile max
        ys = y.clone()
        ys[0, k, 0] += 4.0                                           # one-sample +4 K label spike: u = 7 K there
        for tag, lam in ARMS.items():
            la, loga, lv, _ = _pair(tag, pred, ys, m)
            assert loga[KEY] == pytest.approx(4.0, rel=LOG_REL), (k, tag)
            assert float((la - lv).detach()) == pytest.approx(lam * 4.0, rel=1e-12), (k, tag)
        cfg = _on(1.0)
        cfg.peak.exclude_label_spikes = False                        # the test has teeth: counted, the spike adds
        _, logs = CompositeLoss(cfg)(pred, ys, m)
        assert logs[KEY] > 4.0 + 1e-3, k
    # the caller's peak_mask (step-13 mask mode: scored frames) removes steps from the hinge as from the peak term
    pred2 = pred.clone()
    k0 = torch.nonzero(hot[1]).flatten()[:4]
    pred2[1, k0, 0] = y[1, k0, 0] - 10.0
    pm_mask = m.clone()
    pm_mask[1, k0] = False
    _, loga, _, _ = _pair("1", pred2, y, m, peak_mask=pm_mask)
    assert loga[KEY] == pytest.approx(4.0, rel=LOG_REL)
    _, loga, _, _ = _pair("1", pred2, y, m)
    assert loga[KEY] > 4.0 + 1e-3


def test_profile_without_hot_sample_gives_zero() -> None:
    # all valid steps below 0 degC: T_hot = 0.85 * max > max, so the per-profile rule has no hot step
    T = 50
    y = torch.zeros(2, T, 4, dtype=torch.float64)
    y[0, :, 0] = torch.linspace(-20.0, -5.0, T, dtype=torch.float64)
    y[1, :, 0] = torch.linspace(40.0, 99.0, T, dtype=torch.float64)
    m = torch.ones(2, T, dtype=torch.bool)
    assert not hot_region_mask(y[..., 0], m)[0].any() and hot_region_mask(y[..., 0], m)[1].any()
    pred = _shift_pm(y, m, 3.0).requires_grad_(True)
    loss_fn = CompositeLoss(_on(1.0))
    loss, logs = loss_fn(pred, y, m)
    assert math.isfinite(logs[KEY]) and logs[KEY] == pytest.approx((0.0 + 4.0) / 2, rel=LOG_REL)
    loss.backward()
    assert torch.isfinite(pred.grad).all()
    # single profile without a hot step: exactly 0, the loss equals V1's
    la, loga, lv, _ = _pair(_on(1.0), pred.detach()[:1], y[:1], m[:1])
    assert loga[KEY] == 0.0 and torch.equal(la, lv)
    # a fixed T_hot above every label: 0 for every profile
    la, loga, lv, _ = _pair(_on(1.0, t_hot_c=200.0), pred.detach(), y, m)
    assert loga[KEY] == 0.0 and torch.equal(la, lv)


# ----------------------------------------------------------------------------------------------
# (6) schedule: r = 0 during warm-up, then the linear ramp of the other non-base terms
# ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("tag", sorted(ARMS))
def test_warmup_and_ramp(tag: str) -> None:
    lam = ARMS[tag]
    y, m, hot = _ramp_batch()
    pred = _shift_pm(y, hot, 3.0)
    sched = load_loss_config(CONFIG_DIR / f"v1-underhot{tag}.yaml").schedule
    n, mm = sched.warmup_epochs, sched.ramp_epochs
    for epoch in (0, n - 1):                                          # warm-up: no term, loss = V1's to the bit
        la, loga, lv, logv = _pair(tag, pred, y, m, epoch=epoch)
        assert loga["ramp"] == 0.0 and torch.equal(la, lv)
        assert loga[KEY] == pytest.approx(4.0, rel=LOG_REL)            # still logged (raw, as term/ewma is)
        assert _others(loga) == _others(logv)
    for epoch in (n, n + mm // 2 - 1, n + mm - 1, n + mm + 100):
        la, loga, lv, _ = _pair(tag, pred, y, m, epoch=epoch)
        r = min(1.0, (epoch - n + 1) / mm)
        assert loga["ramp"] == pytest.approx(r)
        assert float((la - lv).detach()) == pytest.approx(r * lam * 4.0, rel=1e-12), epoch
    la_full, _, lv_full, _ = _pair(tag, pred, y, m, epoch=n + mm - 1)  # full ramp = the value of (2)
    assert float((la_full - lv_full).detach()) == pytest.approx(lam * 4.0, rel=1e-12)


# ----------------------------------------------------------------------------------------------
# degC reconstruction (standardised targets) and the other input forms
# ----------------------------------------------------------------------------------------------
def test_standardised_targets_use_degc_threshold_and_kelvin_hinge() -> None:
    y, m, hot = _ramp_batch()
    scale = torch.tensor([20.0, 10.0, 10.0, 10.0], dtype=torch.float64)
    offset = torch.tensor([70.0, 50.0, 50.0, 50.0], dtype=torch.float64)
    ys = (y - offset) / scale
    preds = (_shift_pm(y, hot, 3.0) - offset) / scale                # 3 K below y on the hot steps
    la, loga, lv, _ = _pair("05", preds, ys, m, scale=scale, offset=offset)
    assert loga[KEY] == pytest.approx(4.0, rel=LOG_REL)                 # K^2, from (y - yhat) * s_pm
    assert float((la - lv).detach()) == pytest.approx(0.5 * 4.0, rel=1e-9)     # the pre-registered K^2 term
    # the hot set comes from degC: 0.85 * max of the standardised values would select different steps
    assert torch.equal(hot_region_mask(ys[..., 0] * 20.0 + 70.0, m), hot)
    assert not torch.equal(hot_region_mask(ys[..., 0], m), hot)
    # under-prediction of 0.5 K = 0.025 standardised units: silent
    preds = (_shift_pm(y, hot, 0.5) - offset) / scale
    _, loga, _, _ = _pair("05", preds, ys, m, scale=scale, offset=offset)
    assert loga[KEY] == 0.0


def test_two_dim_input_and_threshold_helper_consistency() -> None:
    y, m, hot = _ramp_batch()
    pm, pred_pm = y[..., 0], _shift_pm(y, hot, 3.0)[..., 0]           # [B, T]: rotor only
    la, loga, lv, _ = _pair("1", pred_pm, pm, m)
    assert loga[KEY] == pytest.approx(4.0, rel=LOG_REL)
    assert float((la - lv).detach()) == pytest.approx(4.0, rel=1e-12)
    # same T_hot as the V2 soft weights: the hard set is where the sigmoid argument is >= 0
    w = hot_region_weights(pm, m)
    assert torch.equal(hot_region_mask(pm, m), m & (w >= 2.0))


# ----------------------------------------------------------------------------------------------
# (7) the two YAMLs
# ----------------------------------------------------------------------------------------------
def _flat(d: dict, prefix: str = "") -> dict[str, object]:
    out: dict[str, object] = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


@pytest.mark.parametrize("tag", sorted(ARMS))
def test_yamls_round_trip_and_differ_from_v1_only_in_the_block(tag: str) -> None:
    path = CONFIG_DIR / f"v1-underhot{tag}.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    for src in (path, raw, LossConfig.from_dict(raw)):
        loss = CompositeLoss.from_config(src)
        assert loss.to_config() == raw
    assert CompositeLoss.from_config(CompositeLoss.from_config(path).to_config()).to_config() == raw
    assert raw["version"] == f"v1-underhot{tag}" and "36.4" in raw["status"]
    assert raw["under_hot"] == {"enabled": True, "lambda_u": ARMS[tag], "delta_k": 1.0, "frac_hot": 0.85,
                                "t_hot_c": None}
    v1 = yaml.safe_load((CONFIG_DIR / "v1.yaml").read_text(encoding="utf-8"))
    meta = {"version", "name", "status"}
    assert {k: v for k, v in raw.items() if k not in meta | {"under_hot"}} == {k: v for k, v in v1.items()
                                                                               if k not in meta}
    # the dataclass view (as the step-4b arm test compares it): only under_hot.* differs from preset V1
    got, ref = _flat(asdict(load_loss_config(path))), _flat(asdict(preset("v1")))
    diff = {k: got[k] for k in ref if got[k] != ref[k] and k not in meta}
    want = {"under_hot.enabled": True} | ({"under_hot.lambda_u": 1.0} if tag == "1" else {})
    assert diff == want
    # the file header comment is present
    head = path.read_text(encoding="utf-8").splitlines()[:2]
    assert all(line.startswith("#") for line in head) and "v1-under-hot" in head[0]
