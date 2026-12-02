"""thermal.losses: hand-computed terms, mask/padding invariance, gradients, EWMA scan, DRO, V1-V4 configs."""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from thermal.eval.metrics import compute_spike_mask, onepole_error_filter
from thermal.losses.asym import (
    asymmetric_bias,
    asymmetric_bias_approx,
    asymmetric_loss,
    asymmetric_under_penalty,
    hot_region_weights,
)
from thermal.losses.common import masked_mean, mean_over_profiles
from thermal.losses.composite import CONFIG_DIR, VERSIONS, CompositeLoss, LossConfig, load_loss_config, preset
from thermal.losses.dro import GroupDRO
from thermal.losses.ewma_error import ewma_error_loss, ewma_error_terms, onepole_filter, onepole_filter_loop
from thermal.losses.peak import (
    BetaSchedule,
    label_spike_mask,
    lse_bias_bound,
    lse_max,
    max_abs,
    smooth_max,
    topk_counts,
    topk_mean_abs,
)
from thermal.losses.pinball import coverage, pinball_elementwise, pinball_loss, upper_from_margin

GARBAGE = 1e3  # finite junk written into padded steps


def _pad(x: torch.Tensor, n_pad: int, value: float = GARBAGE) -> torch.Tensor:
    """Right-pad axis 1 of [B, T, ...] with a constant."""
    shape = (x.shape[0], n_pad) + tuple(x.shape[2:])
    return torch.cat([x, torch.full(shape, value, dtype=x.dtype)], dim=1)


def _mask(lengths: list[int], T: int) -> torch.Tensor:
    return torch.arange(T)[None, :] < torch.tensor(lengths)[:, None]


# ----------------------------------------------------------------------------------------------
# peak.py
# ----------------------------------------------------------------------------------------------
def test_topk_hand_computed() -> None:
    e = torch.tensor([[1.0, -3.0, 2.0, 0.5, 9.0], [4.0, -5.0, 0.0, 0.0, 0.0]])
    m = _mask([4, 2], 5)
    # n = 4, frac 0.5 -> k = 2: (3 + 2) / 2 ; n = 2 -> k = 1: 5 (the padded 9 is ignored)
    assert torch.allclose(topk_mean_abs(e, m, 0.5, reduction="none"), torch.tensor([2.5, 5.0]))
    assert float(topk_mean_abs(e, m, 0.5)) == pytest.approx(3.75)
    # frac = 1 -> mean |e| over valid steps
    assert torch.allclose(topk_mean_abs(e, m, 1.0, reduction="none"), torch.tensor([6.5 / 4, 4.5]))


def test_topk_counts_ceil_rule() -> None:
    n = torch.tensor([0, 1, 50, 51, 100, 43200])
    assert topk_counts(n, 0.02).tolist() == [0, 1, 1, 2, 2, 864]
    assert topk_counts(n, 0.05).tolist() == [0, 1, 3, 3, 5, 2160]
    with pytest.raises(ValueError):
        topk_counts(n, 0.0)


def test_topk_tends_to_exact_max(rng: np.random.Generator) -> None:
    e = torch.tensor(rng.normal(size=(3, 200, 2)), dtype=torch.float32)
    m = _mask([200, 120, 7], 200)
    exact = max_abs(e, m)
    assert torch.allclose(topk_mean_abs(e, m, 1e-9, reduction="none"), exact)
    assert torch.allclose(smooth_max(e, m, mode="topk", reduction="none", frac=1e-6), exact)
    # monotone in frac and bounded by the max
    s2 = topk_mean_abs(e, m, 0.02, reduction="none")
    s5 = topk_mean_abs(e, m, 0.05, reduction="none")
    assert bool((s5 <= s2 + 1e-6).all()) and bool((s2 <= exact + 1e-6).all())


def test_lse_hand_computed_and_bias_bound(rng: np.random.Generator) -> None:
    e = torch.tensor([[1.0, -3.0, 2.0, 0.5, 9.0], [4.0, -5.0, 0.0, 0.0, 0.0]])
    m = _mask([4, 2], 5)
    want0 = math.log((math.exp(2) + math.exp(6) + math.exp(4) + math.exp(1)) / 4) / 2
    want1 = math.log((math.exp(8) + math.exp(10)) / 2) / 2
    got = lse_max(e, m, 2.0, reduction="none")
    assert got.tolist() == pytest.approx([want0, want1], rel=1e-6)
    # bias bound: max - log(n)/beta <= LME <= max, for several beta and lengths
    x = torch.tensor(rng.normal(scale=3.0, size=(4, 1000)), dtype=torch.float32)
    mk = _mask([1000, 500, 37, 1], 1000)
    n = mk.sum(1).double()
    mx = max_abs(x, mk).double()
    for beta in (0.5, 1.0, 4.0, 50.0):
        lme = lse_max(x, mk, beta, reduction="none").double()
        bound = lse_bias_bound(n, beta)
        assert bool((lme <= mx + 1e-5).all())
        assert bool((lme >= mx - bound - 1e-5).all())
    assert lse_bias_bound(43200, 4.0) == pytest.approx(math.log(43200) / 4)
    # LSE -> max as beta grows
    gap = (mx - lse_max(x, mk, 200.0, reduction="none").double()).abs()
    assert bool((gap <= lse_bias_bound(n, 200.0) + 1e-5).all())


def test_lse_per_output_beta_matches_unit_conversion() -> None:
    torch.manual_seed(0)
    e_k = torch.randn(2, 50, 3) * 3.0                     # errors in K
    scale = torch.tensor([10.0, 20.0, 25.0])              # K per standardised unit
    m = _mask([50, 30], 50)
    beta_k = 2.0
    lse_k = lse_max(e_k, m, beta_k, reduction="none")
    lse_std = lse_max(e_k / scale, m, beta_k * scale, reduction="none")
    assert torch.allclose(lse_std * scale, lse_k, atol=1e-5)


def test_smooth_max_rejects_unknown_kw() -> None:
    e, m = torch.zeros(1, 3), torch.ones(1, 3, dtype=torch.bool)
    with pytest.raises(TypeError):
        smooth_max(e, m, mode="topk", k=3)
    with pytest.raises(ValueError):
        smooth_max(e, m, mode="max")


def test_peak_terms_ignore_padding_and_empty_profiles() -> None:
    torch.manual_seed(1)
    e = torch.randn(1, 40, 2, requires_grad=True)
    m1 = torch.ones(1, 40, dtype=torch.bool)
    ep = _pad(e, 25)
    mp = _pad(m1, 25, 0).bool()
    for fn in (lambda x, mm: topk_mean_abs(x, mm, 0.05, "none"), lambda x, mm: lse_max(x, mm, 1.5, "none")):
        a, b = fn(e, m1), fn(ep, mp)
        assert torch.allclose(a, b)
        (g,) = torch.autograd.grad(b.sum(), ep)
        assert torch.isfinite(g).all() and float(g[:, 40:].abs().max()) == 0.0
    # an all-empty lane: zero value, finite gradient, excluded from the mean over profiles
    e2 = torch.randn(2, 10, requires_grad=True)
    m2 = _mask([10, 0], 10)
    for fn in (topk_mean_abs, lambda x, mm, *a: lse_max(x, mm, 3.0, *a)):
        per = fn(e2, m2, 0.1, "none") if fn is topk_mean_abs else fn(e2, m2, "none")
        assert float(per[1].detach()) == 0.0
        mean = fn(e2, m2, 0.1, "mean") if fn is topk_mean_abs else fn(e2, m2, "mean")
        assert float(mean.detach()) == pytest.approx(float(per[0].detach()))
        (g,) = torch.autograd.grad(mean, e2)
        assert torch.isfinite(g).all() and float(g[1].abs().max()) == 0.0


def test_spike_mask_matches_numpy_metric(rng: np.random.Generator) -> None:
    lens = [300, 220]
    T = 300
    ys = []
    for n in lens:
        y = np.cumsum(rng.normal(scale=0.05, size=n)) + 60.0
        y[[5, 120, n - 3]] += np.array([4.0, -6.0, 3.0])
        ys.append(y)
    yt = torch.zeros(2, T)
    for b, y in enumerate(ys):
        yt[b, : lens[b]] = torch.tensor(y, dtype=torch.float32)
        yt[b, lens[b]:] = -500.0                          # a huge step into the padding must not count
    m = _mask(lens, T)
    got = label_spike_mask(yt, m)
    for b, y in enumerate(ys):
        want = compute_spike_mask(y)
        assert np.array_equal(got[b, : lens[b]].numpy(), want)
        assert not bool(got[b, lens[b]:].any())
    # standardised units with a scale give the same mask
    got_std = label_spike_mask((yt - 60.0) / 20.0, m, scale=20.0)
    assert torch.equal(got_std, got)


def test_beta_schedule() -> None:
    s = BetaSchedule(0.5, 4.0, epochs=50, start_epoch=10, mode="exp")
    assert s(0) == pytest.approx(0.5) and s(10) == pytest.approx(0.5)
    assert s(35) == pytest.approx(math.sqrt(0.5 * 4.0))
    assert s(60) == pytest.approx(4.0) and s(500) == pytest.approx(4.0) and s(None) == pytest.approx(4.0)
    lin = BetaSchedule(0.5, 4.0, epochs=10, start_epoch=0, mode="linear")
    assert lin(5) == pytest.approx(2.25)
    with pytest.raises(ValueError):
        BetaSchedule(0.0, 4.0)


# ----------------------------------------------------------------------------------------------
# asym.py
# ----------------------------------------------------------------------------------------------
def test_hot_region_weights_hand_computed() -> None:
    y = torch.tensor([[80.0, 100.0, 90.0, 500.0]])        # last step padded (its 500 must not set T_hot)
    m = _mask([3], 4)
    w = hot_region_weights(y, m)
    sig = lambda x: 1.0 / (1.0 + math.exp(-x))  # noqa: E731
    t_hot = 0.85 * 100.0
    want = [1 + 2 * sig((v - t_hot) / 2.0) for v in (80.0, 100.0, 90.0)] + [0.0]
    assert w[0].tolist() == pytest.approx(want, rel=1e-6)
    assert not w.requires_grad
    w_fixed = hot_region_weights(y, m, t_hot=95.0)
    assert float(w_fixed[0, 1]) == pytest.approx(1 + 2 * sig(2.5), rel=1e-6)
    # per output and per profile, empty profile -> zeros
    y3 = torch.stack([y, y * 0.5], dim=-1).repeat(2, 1, 1)
    w3 = hot_region_weights(y3, _mask([3, 0], 4))
    assert w3.shape == y3.shape
    assert float(w3[0, 1, 1]) == pytest.approx(1 + 2 * sig((50.0 - 42.5) / 2.0), rel=1e-6)
    assert float(w3[1].abs().max()) == 0.0


def test_asymmetric_penalty_hand_computed() -> None:
    e = torch.tensor([-2.0, -0.5, 0.0, 1.0, 3.0], requires_grad=True)   # e = yhat - y, < 0 = under
    c = asymmetric_under_penalty(e, 4.0)
    assert c.tolist() == [4.0, 4.0, 1.0, 1.0, 1.0] and not c.requires_grad
    assert asymmetric_loss(e, 4.0, "sq").tolist() == pytest.approx([16.0, 1.0, 0.0, 1.0, 9.0])
    assert asymmetric_loss(e, 4.0, "abs").tolist() == pytest.approx([8.0, 2.0, 0.0, 1.0, 3.0])
    (g,) = torch.autograd.grad(asymmetric_loss(e, 4.0).sum(), e)
    assert g.tolist() == pytest.approx([-16.0, -4.0, 0.0, 2.0, 6.0])


def test_asymmetric_bias_on_a_mean_head(rng: np.random.Generator) -> None:
    """Fitting a constant under the asymmetric loss shifts it up by ~ (rho-1)/(rho+1) sigma."""
    rho, sigma = 4.0, 2.0
    y = torch.tensor(rng.normal(scale=sigma, size=200_000))
    d = torch.zeros((), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([d], lr=1.0, max_iter=100, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = asymmetric_loss(d - y, rho, "sq").mean()
        loss.backward()
        return loss

    opt.step(closure)
    exact = asymmetric_bias(rho, sigma, "sq")
    assert exact == pytest.approx(0.549156 * sigma, rel=1e-4)
    d_fit = float(d.detach())
    assert d_fit == pytest.approx(exact, abs=0.02)
    assert d_fit == pytest.approx(asymmetric_bias_approx(rho, sigma), abs=0.1 * sigma)   # 0.55 vs 0.6 sigma
    assert asymmetric_bias(rho, 1.0, "abs") == pytest.approx(0.841621, rel=1e-5)          # 0.8 quantile


# ----------------------------------------------------------------------------------------------
# pinball.py
# ----------------------------------------------------------------------------------------------
def test_pinball_hand_computed_and_coverage() -> None:
    y = torch.tensor([[1.0, 2.0, 7.0], [0.0, 0.0, 0.0]])
    up = torch.tensor([[0.0, 3.0, -9.0], [1.0, 1.0, 1.0]])
    m = _mask([2, 0], 3)
    el = pinball_elementwise(y, up, 0.95)
    assert el[0, :2].tolist() == pytest.approx([0.95, 0.05])
    per = pinball_loss(y, up, m, 0.95, reduction="none")
    assert per.tolist() == pytest.approx([0.5, 0.0])
    assert float(pinball_loss(y, up, m, 0.95)) == pytest.approx(0.5)      # empty lane excluded
    cov = coverage(y, up, m)
    assert float(cov[0]) == pytest.approx(0.5) and math.isnan(float(cov[1]))
    with pytest.raises(ValueError):
        pinball_elementwise(y, up, 1.0)


def test_pinball_minimiser_is_the_quantile(rng: np.random.Generator) -> None:
    y = torch.tensor(rng.normal(size=(1, 20_000)), dtype=torch.float64)
    m = torch.ones_like(y, dtype=torch.bool)
    c = torch.zeros((), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([c], lr=0.05)
    for _ in range(600):
        opt.zero_grad()
        pinball_loss(y, c.expand_as(y), m, 0.95).backward()
        opt.step()
    assert float(c.detach()) == pytest.approx(float(torch.quantile(y, 0.95)), abs=0.05)


def test_pinball_stop_gradient_into_mean_head() -> None:
    yhat = torch.randn(2, 30, requires_grad=True)
    margin = torch.full((2, 30), 0.3, requires_grad=True)
    y = torch.randn(2, 30)
    loss = pinball_loss(y, upper_from_margin(yhat, margin), torch.ones(2, 30, dtype=torch.bool))
    loss.backward()
    assert yhat.grad is None
    assert margin.grad is not None and float(margin.grad.abs().sum()) > 0


# ----------------------------------------------------------------------------------------------
# ewma_error.py
# ----------------------------------------------------------------------------------------------
def test_ewma_filter_matches_loop_and_metric(rng: np.random.Generator) -> None:
    T = 5000
    e = torch.tensor(np.cumsum(rng.normal(scale=0.05, size=(3, T, 2)), axis=1) + rng.normal(size=(3, T, 2)),
                     dtype=torch.float32)
    m = _mask([T, 4000, 1], T)
    m[0, 2000:2100] = False                                  # an interior hole holds the state
    fast = onepole_filter(e, m).double()
    loop = onepole_filter_loop(e.double(), m)
    assert torch.allclose(fast[m], loop[m], atol=1e-5, rtol=0)
    # the metric's definition (scipy lfilter, e_bar_{-1} = 0) on a fully valid lane
    ref = onepole_error_filter(e[1, :4000, 0].double().numpy())
    assert np.allclose(fast[1, :4000, 0].numpy(), ref, atol=1e-5, rtol=0)
    # 2-D input and padding invariance
    f2 = onepole_filter(e[:, :, 0], m)
    assert torch.allclose(f2, fast[..., 0].float())
    ep = _pad(e, 300)
    mp = _pad(m, 300, 0).bool()
    assert torch.allclose(onepole_filter(ep, mp)[:, :T], onepole_filter(e, m), atol=1e-6)


def test_ewma_term_hand_computed_constant_error() -> None:
    """Constant error c: e_bar_t = c (1 - a^(t+1)); V4 = mean(e_bar^2) + max(e_bar)^2 (top-k with k = 1)."""
    n, c, tau, ts = 1200, 0.7, 300.0, 0.5
    a = math.exp(-ts / tau)
    ebar = np.array([c * (1 - a ** (t + 1)) for t in range(n)])
    e = torch.full((1, n), c)
    m = torch.ones(1, n, dtype=torch.bool)
    _, ms, sm = ewma_error_terms(e, m, tau, ts, "topk", frac=1e-9)
    assert float(ms[0]) == pytest.approx(float(np.mean(ebar ** 2)), rel=1e-4)
    assert float(sm[0]) == pytest.approx(float(ebar.max()), rel=1e-4)
    assert float(ewma_error_loss(e, m, tau, ts, "topk", frac=1e-9)) == pytest.approx(
        float(np.mean(ebar ** 2) + ebar.max() ** 2), rel=1e-4)


def _best_time(fn, repeats: int = 3) -> float:
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def test_ewma_full_profile_time_and_memory() -> None:
    """T = 43,200 (6 h at 2 Hz) x B = 4 x O = 4: forward + backward < 2 s on CPU, saved tensors O(B T O)."""
    B, T, O = 4, 43_200, 4
    torch.manual_seed(0)
    e = torch.randn(B, T, O, requires_grad=True)
    m = torch.ones(B, T, dtype=torch.bool)
    saved = [0]

    def pack(t: torch.Tensor) -> torch.Tensor:
        saved[0] += t.numel() * t.element_size()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        loss = ewma_error_loss(e, m).sum()
    loss.backward()
    assert torch.isfinite(e.grad).all() and float(e.grad.abs().sum()) > 0
    assert saved[0] < 40 * B * T * O * 4, f"saved {saved[0] / 1e6:.1f} MB -- not linear in T"

    def run() -> None:
        ee = e.detach().requires_grad_(True)
        ewma_error_loss(ee, m).sum().backward()

    assert _best_time(run) < 2.0


# ----------------------------------------------------------------------------------------------
# dro.py
# ----------------------------------------------------------------------------------------------
def test_group_dro_weights_sum_and_emphasis() -> None:
    dro = GroupDRO(n_groups=100, eta=0.5, ema=0.9)
    ids = [2, 20, 53, 81]
    stat = torch.tensor([1.0, 6.0, 2.0, 3.0])
    q = dro(ids, stat)
    assert float(q.sum()) == pytest.approx(4.0)
    assert int(q.argmax()) == 1 and int(q.argmin()) == 0
    want = 4 * torch.softmax(0.5 * stat, 0)
    assert torch.allclose(q, want, atol=1e-6)
    # EMA: first visit S = L, then S <- 0.9 S + 0.1 L
    dro(ids, torch.tensor([3.0, 6.0, 2.0, 3.0]))
    assert float(dro.stat[2]) == pytest.approx(0.9 * 1.0 + 0.1 * 3.0)
    assert float(dro.stat[20]) == pytest.approx(6.0)
    # empty lane: weight 0, the rest sums to |V|
    q2 = dro([2, 20, 7], torch.tensor([1.0, 6.0, 0.0]), valid=torch.tensor([True, True, False]))
    assert float(q2[2]) == 0.0 and float(q2.sum()) == pytest.approx(2.0)
    # eval mode does not update; eta = 0 and ids = None are the plain average
    before = dro.stat.clone()
    dro.eval()
    dro(ids, torch.tensor([50.0, 50.0, 50.0, 50.0]))
    assert torch.equal(dro.stat, before)
    assert torch.equal(GroupDRO(100, eta=0.0)(ids, stat), torch.ones(4))
    assert torch.equal(dro(None, stat), torch.ones(4))
    with pytest.raises(ValueError):
        dro([100], torch.tensor([1.0]))


# ----------------------------------------------------------------------------------------------
# common.py
# ----------------------------------------------------------------------------------------------
def test_masked_mean_and_profile_average() -> None:
    x = torch.tensor([[1.0, 3.0, 99.0], [2.0, 2.0, 2.0], [7.0, 7.0, 7.0]])
    m = _mask([2, 3, 0], 3)
    w = torch.tensor([[1.0, 3.0, 5.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
    assert masked_mean(x, m).tolist() == pytest.approx([2.0, 2.0, 0.0])
    assert masked_mean(x, m, w).tolist() == pytest.approx([2.5, 2.0, 0.0])
    per = masked_mean(x, m)
    assert float(mean_over_profiles(per, m)) == pytest.approx(2.0)
    assert float(mean_over_profiles(per, m, torch.tensor([1.5, 0.5, 9.0]))) == pytest.approx((3.0 + 1.0) / 2)


# ----------------------------------------------------------------------------------------------
# composite.py
# ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("version", VERSIONS)
def test_config_files_equal_presets_and_round_trip(version: str) -> None:
    path = CONFIG_DIR / f"{version}.yaml"
    d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    assert d == preset(version).to_dict(), f"{path} differs from composite.preset({version!r})"
    for src in (version, path, d, LossConfig.from_dict(d)):
        loss = CompositeLoss.from_config(src)
        assert loss.to_config() == d
    assert CompositeLoss.from_config(CompositeLoss.from_config(path).to_config()).to_config() == d


def test_config_rejects_unknown_and_invalid_keys() -> None:
    d = preset("v1").to_dict()
    d["peak"]["lamda2"] = 0.1
    with pytest.raises(ValueError, match="unknown"):
        load_loss_config(d)
    d = preset("v1").to_dict()
    d["peak"]["mode"] = "max"
    with pytest.raises(ValueError, match="peak.mode"):
        load_loss_config(d)


def _manual_v1(e: torch.Tensor, m: torch.Tensor, a: list[float], lam1: float, lam2: float) -> float:
    """V1 with k = 1 (exact max), no weights, profile average -- by explicit loops."""
    total, n_valid = 0.0, 0
    for b in range(e.shape[0]):
        n = int(m[b].sum())
        if n == 0:
            continue
        n_valid += 1
        lp = 0.0
        for o in range(e.shape[2]):
            v = e[b, :n, o].double()
            lp += a[o] * (float((v ** 2).mean()) + lam1 * float(v.abs().mean()) + lam2 * float(v.abs().max()) ** 2)
        total += lp
    return total / n_valid


def test_composite_v1_hand_computed_and_units() -> None:
    torch.manual_seed(0)
    B, T, O = 3, 60, 4
    y = torch.randn(B, T, O) * 0.01
    pred = y + torch.randn(B, T, O) * 0.5
    m = _mask([60, 41, 0], T)
    cfg = preset("v1")
    cfg.peak.topk_frac = 1e-9                        # k = 1 -> exact max (hand-checkable)
    cfg.peak.exclude_label_spikes = False
    s = [10.0, 20.0, 20.0, 20.0]
    loss_fn = CompositeLoss(cfg, target_scale=s)
    loss, logs = loss_fn(pred, y, m)
    want = _manual_v1(pred - y, m, cfg.targets.weights, 1.0, 0.1)
    assert float(loss) == pytest.approx(want, rel=1e-5)
    # logs in K: MSE * s^2, MAE * s, SM * s (profile averages, unweighted)
    e = (pred - y).double()
    mse_pm = np.mean([float((e[b, :n, 0] ** 2).mean()) for b, n in ((0, 60), (1, 41))])
    max_pm = np.mean([float(e[b, :n, 0].abs().max()) for b, n in ((0, 60), (1, 41))])
    assert logs["pm/mse_k2"] == pytest.approx(mse_pm * 100.0, rel=1e-5)
    assert logs["pm/sm_k"] == pytest.approx(max_pm * 10.0, rel=1e-5)
    assert logs["pm/linf_k"] == pytest.approx(max_pm * 10.0, rel=1e-5)
    assert logs["stator_winding/mae_k"] > 0 and logs["ramp"] == 1.0


def test_composite_target_weights_and_single_output() -> None:
    T = 20
    m = torch.ones(1, T, dtype=torch.bool)
    cfg = preset("v1")
    cfg.peak.exclude_label_spikes = False
    loss_fn = CompositeLoss(cfg)
    y = torch.zeros(1, T, 4)
    e_pm = y.clone()
    e_pm[..., 0] = 1.0
    e_st = y.clone()
    e_st[..., 1] = 1.0
    l_pm, _ = loss_fn(e_pm, y, m)
    l_st, _ = loss_fn(e_st, y, m)
    assert float(l_st) == pytest.approx(0.3 * float(l_pm))
    l1, logs1 = loss_fn(e_pm[..., 0], y[..., 0], m)            # [B, T] = pm only
    assert float(l1) == pytest.approx(float(l_pm)) and "pm/mse_k2" in logs1


def test_composite_padding_changes_nothing() -> None:
    torch.manual_seed(3)
    lens = [70, 45]
    T = 70
    y = [torch.randn(1, n, 4) * 0.3 for n in lens]
    p = [yy + 0.2 * torch.randn_like(yy) for yy in y]
    marg = [torch.rand(1, n) for n in lens]
    for version in VERSIONS:
        loss_fn = CompositeLoss.from_config(version, target_scale=10.0, target_offset=50.0)
        singles = [float(loss_fn(p[i], y[i], torch.ones(1, lens[i], dtype=torch.bool),
                                 upper_margin=marg[i])[0]) for i in range(2)]
        pb = torch.cat([_pad(p[i], T - lens[i]) for i in range(2)])
        yb = torch.cat([_pad(y[i], T - lens[i], -GARBAGE) for i in range(2)])
        mb = torch.cat([_pad(torch.ones(1, lens[i], dtype=torch.bool), T - lens[i], 0).bool() for i in range(2)])
        ub = torch.cat([_pad(marg[i], T - lens[i]) for i in range(2)])
        pb.requires_grad_(True)
        ub.requires_grad_(True)
        lb, _ = loss_fn(pb, yb, mb, upper_margin=ub)
        assert float(lb.detach()) == pytest.approx(np.mean(singles), rel=1e-5), version
        gp, gu = torch.autograd.grad(lb, (pb, ub), allow_unused=True)
        assert torch.isfinite(gp).all() and float(gp[1, lens[1]:].abs().max()) == 0.0
        assert (gu is None) == (version in ("v1", "v4"))
        assert gu is None or float(gu[1, lens[1]:].abs().max()) == 0.0


@pytest.mark.parametrize("version", VERSIONS)
def test_composite_nan_padding_is_harmless(version: str) -> None:
    torch.manual_seed(8)
    T, n = 50, 30
    y = torch.randn(2, T, 4)
    pred = (y + 0.3 * torch.randn(2, T, 4))
    y[1, n:], pred[1, n:] = float("nan"), float("inf")
    pred.requires_grad_(True)
    margin = torch.rand(2, T)
    margin[1, n:] = float("nan")
    margin.requires_grad_(True)
    m = _mask([T, n], T)
    loss, logs = CompositeLoss.from_config(version, target_scale=8.0, target_offset=60.0)(
        pred, y, m, upper_margin=margin, profile_ids=[3, 4])
    loss.backward()
    assert math.isfinite(float(loss.detach())) and all(math.isfinite(v) for k, v in logs.items()
                                                       if not k.startswith("upper/max"))
    assert torch.isfinite(pred.grad).all() and float(pred.grad[1, n:].abs().max()) == 0.0
    if margin.grad is not None:
        assert torch.isfinite(margin.grad).all() and float(margin.grad[1, n:].abs().max()) == 0.0


@pytest.mark.parametrize("version", VERSIONS)
def test_composite_gradients(version: str) -> None:
    torch.manual_seed(4)
    B, T, O = 2, 400, 4
    y = torch.randn(B, T, O)
    mean_head = (y + 0.3 * torch.randn(B, T, O)).requires_grad_(True)
    margin = torch.full((B, T), 0.2, requires_grad=True)
    m = _mask([400, 250], T)
    loss_fn = CompositeLoss.from_config(version, target_scale=5.0, target_offset=60.0)
    loss, _ = loss_fn(mean_head, y, m, upper_margin=margin)
    loss.backward()
    g = mean_head.grad
    assert torch.isfinite(g).all()
    assert float(g[0].abs().sum()) > 0 and float(g[1, :250].abs().sum()) > 0
    assert float(g[1, 250:].abs().max()) == 0.0
    if version in ("v2", "v3"):
        assert margin.grad is not None and float(margin.grad[:, :250].abs().sum()) > 0
        assert float(margin.grad[1, 250:].abs().max()) == 0.0
        # stop-gradient: the mean head's gradient does not depend on the upper head at all
        mh = mean_head.detach().clone().requires_grad_(True)
        loss_shift, _ = loss_fn(mh, y, m, upper_margin=margin.detach() + 1.7)
        (g_shift,) = torch.autograd.grad(loss_shift, mh)
        assert torch.allclose(g_shift, g, atol=1e-7)
    else:
        assert margin.grad is None


def test_composite_upper_head_rules() -> None:
    y = torch.zeros(1, 4, 1)
    pred = torch.zeros(1, 4, 1, requires_grad=True)
    m = torch.ones(1, 4, dtype=torch.bool)
    with pytest.raises(ValueError, match="upper head"):
        CompositeLoss.from_config("v3")(pred, y, m)
    l2, logs2 = CompositeLoss.from_config("v2")(pred, y, m)           # V2 without upper head: no term
    assert "loss_upper" not in logs2 and float(l2.detach()) == pytest.approx(0.0)
    with pytest.raises(ValueError, match="either"):
        CompositeLoss.from_config("v3")(pred, y, m, upper=torch.zeros(1, 4), upper_margin=torch.zeros(1, 4))
    # V2 asym on the upper head, hand-computed: y+ - y = [-1, 1, -1, 1] -> (4 + 1 + 4 + 1) / 4 = 2.5
    cfg = preset("v2")
    cfg.hot_region.enabled = False
    up = torch.tensor([[-1.0, 1.0, -1.0, 1.0]])
    _, logs = CompositeLoss(cfg)(pred, y, m, upper=up)
    assert logs["loss_upper"] == pytest.approx(2.5)
    assert logs["upper/coverage"] == pytest.approx(0.5)
    # V3 pinball: u = y - y+ = [1, -1, 1, -1] -> (0.95 + 0.05) * 2 / 4 = 0.5
    _, logs3 = CompositeLoss.from_config("v3")(pred, y, m, upper=up)
    assert logs3["loss_upper"] == pytest.approx(0.5)


def test_composite_warmup_and_ramp() -> None:
    torch.manual_seed(5)
    y = torch.randn(2, 100, 4)
    pred = y + 0.4 * torch.randn(2, 100, 4)
    m = torch.ones(2, 100, dtype=torch.bool)
    loss_fn = CompositeLoss.from_config("v4")
    sched = loss_fn.cfg.schedule
    ramps = []
    for ep in (0, sched.warmup_epochs - 1, sched.warmup_epochs, sched.warmup_epochs + sched.ramp_epochs - 1, 999):
        loss_fn.set_epoch(ep)
        ramps.append(loss_fn.ramp)
    assert ramps == pytest.approx([0.0, 0.0, 1.0 / sched.ramp_epochs, 1.0, 1.0])
    loss_fn.set_epoch(0)
    l0, logs0 = loss_fn(pred, y, m)
    a = torch.tensor(loss_fn.cfg.targets.weights)
    mse = ((pred - y) ** 2).mean(dim=(0, 1))
    assert float(l0) == pytest.approx(float((mse * a).sum()), rel=1e-5)   # warm-up = weighted MSE only
    assert logs0["term/ewma"] > 0                                          # still logged
    loss_fn.set_epoch(None)
    l_full, _ = loss_fn(pred, y, m)
    assert float(l_full) > float(l0)
    # LSE beta progress equals the ramp r by default: 0.5 until the ramp starts, 4 when r reaches 1
    cfg = preset("v1")
    cfg.peak.mode = "lse"
    lse_fn = CompositeLoss(cfg)
    n, mm = cfg.schedule.warmup_epochs, cfg.schedule.ramp_epochs
    for ep in (0, n - 1, n, n + 7, n + mm - 1, n + mm + 5):
        lse_fn.set_epoch(ep)
        assert lse_fn.beta_k == pytest.approx(0.5 * 8.0 ** lse_fn.ramp), ep
    lse_fn.set_epoch(n + mm - 1)
    assert lse_fn.beta_k == pytest.approx(4.0)
    _, logs = lse_fn(pred, y, m)
    assert logs["beta_per_k"] == pytest.approx(4.0)


def test_composite_hot_region_and_spikes() -> None:
    T = 200
    y_c = torch.linspace(40.0, 100.0, T).reshape(1, T, 1)          # deg C
    scale, offset = 20.0, 70.0
    ys = (y_c - offset) / scale
    pred = ys + 0.1
    m = torch.ones(1, T, dtype=torch.bool)
    cfg = preset("v2")
    cfg.peak.exclude_label_spikes = False
    loss_fn = CompositeLoss(cfg, target_scale=scale, target_offset=offset)
    _, logs = loss_fn(pred, ys, m)
    w = hot_region_weights(y_c, m)                                   # weights from deg C
    assert logs["weights/mean"] == pytest.approx(float(masked_mean(w, m)), rel=1e-5)
    # a label spike dominates the exact max unless it is masked out of the peak term
    ys2 = ys.clone()
    ys2[0, 100, 0] += 8.0 / scale                                    # +8 K glitch
    cfg_raw = preset("v1")
    cfg_raw.peak.topk_frac = 1e-9
    cfg_raw.peak.exclude_label_spikes = False
    cfg_rob = preset("v1")
    cfg_rob.peak.topk_frac = 1e-9
    _, lr = CompositeLoss(cfg_raw, target_scale=scale)(pred, ys2, m)
    _, lb = CompositeLoss(cfg_rob, target_scale=scale)(pred, ys2, m)
    assert lr["pm/sm_k"] == pytest.approx(8.0 - 2.0, abs=1e-3)       # |pred - y| at the spike = 8 - 0.1*20
    assert lb["pm/sm_k"] == pytest.approx(2.0, abs=1e-3)
    # a one-sample glitch is two steps (up at t = 100, down at 101) -> samples 90 ... 111 masked
    assert lb["peak/spike_share"] == pytest.approx(22 / T)
    assert int(compute_spike_mask((ys2[0, :, 0] * scale).double().numpy()).sum()) == 22


def test_composite_dro_emphasises_worst_profile() -> None:
    torch.manual_seed(6)
    T = 300
    y = torch.zeros(3, T, 1)
    noise = torch.randn(3, T, 1) * torch.tensor([0.2, 1.5, 0.4]).reshape(3, 1, 1)
    m = torch.ones(3, T, dtype=torch.bool)
    plain = CompositeLoss.from_config("v1")
    cfg = preset("v1")
    cfg.dro.enabled = True
    dro_fn = CompositeLoss(cfg)
    lp, _ = plain(noise, y, m, profile_ids=[4, 11, 30])
    ld, logs = dro_fn(noise, y, m, profile_ids=[4, 11, 30])
    assert float(ld) > float(lp)
    assert logs["dro/q_max"] > 1.0 > logs["dro/q_min"]
    assert int(dro_fn.dro.seen.sum()) == 3
    # during warm-up the DRO weights are off (ramp 0) but the statistics still update
    dro_fn.set_epoch(0)
    before = dro_fn.dro.stat.clone()
    l0, _ = dro_fn(2.0 * noise, y, m, profile_ids=[4, 11, 30])
    plain.set_epoch(0)
    assert float(l0) == pytest.approx(float(plain(2.0 * noise, y, m)[0]), rel=1e-6)
    changed = (dro_fn.dro.stat != before).nonzero().flatten().tolist()
    assert changed == [4, 11, 30]
    # validation-side evaluation: loss_fn.eval() freezes the statistics
    dro_fn.eval()
    frozen = dro_fn.dro.stat.clone()
    dro_fn(5.0 * noise, y, m, profile_ids=[4, 11, 30])
    assert torch.equal(dro_fn.dro.stat, frozen)


def test_composite_v4_and_lse_wiring() -> None:
    """V4 adds exactly lambda4 * sum_o a_o mean_p(mean(e_bar^2) + SM(|e_bar|)^2); LSE logs equal lse_max in K."""
    torch.manual_seed(9)
    B, T, O = 3, 2000, 4
    s = torch.tensor([10.0, 20.0, 20.0, 25.0])
    y = torch.cumsum(torch.randn(B, T, O) * 0.002, dim=1)          # smooth: no label spikes
    pred = y + 0.1 + 0.05 * torch.randn(B, T, O)
    m = _mask([2000, 1500, 900], T)
    l1, _ = CompositeLoss.from_config("v1", target_scale=s)(pred, y, m)
    v4 = CompositeLoss.from_config("v4", target_scale=s)
    l4, logs4 = v4(pred, y, m)
    e = torch.where(m.unsqueeze(-1), pred - y, torch.zeros(()))
    f = v4.cfg.error_filter
    _, ms, sm = ewma_error_terms(e, m, f.tau_s, f.ts_s, "topk", v4.cfg.peak.topk_frac, 1.0, f.chunk)
    a = torch.tensor(v4.cfg.targets.weights)
    want = f.lambda4 * float((mean_over_profiles(ms + sm * sm, m) * a).sum())
    assert float(l4 - l1) == pytest.approx(want, rel=1e-4)
    assert logs4["pm/ebar_sm_k"] == pytest.approx(float(mean_over_profiles(sm, m)[0]) * 10.0, rel=1e-5)
    # LSE: the logged SM in K is lse_max of the error in K with beta in K^-1
    cfg = preset("v1")
    cfg.peak.mode = "lse"
    lse_fn = CompositeLoss(cfg, target_scale=s)
    lse_fn.set_epoch(cfg.schedule.warmup_epochs + 20)
    _, logs = lse_fn(pred, y, m)
    assert logs["peak/spike_share"] == 0.0
    sm_k = mean_over_profiles(lse_max(e * s, m, lse_fn.beta_k, reduction="none"), m)
    for o, name in enumerate(cfg.targets.names):
        assert logs[f"{name}/sm_k"] == pytest.approx(float(sm_k[o]), rel=1e-5)


def test_composite_full_size_time() -> None:
    """V4 composite (the heaviest) on 4 x 43,200 x 4: forward + backward < 2 s on CPU."""
    torch.manual_seed(7)
    B, T, O = 4, 43_200, 4
    y = torch.cumsum(torch.randn(B, T, O) * 0.01, dim=1)
    base = y + 0.1 * torch.randn(B, T, O)
    m = torch.ones(B, T, dtype=torch.bool)
    loss_fn = CompositeLoss.from_config("v4", target_scale=20.0, target_offset=60.0)

    def run() -> None:
        p = base.clone().requires_grad_(True)
        loss, _ = loss_fn(p, y, m, profile_ids=[2, 3, 4, 5])
        loss.backward()
        assert torch.isfinite(p.grad).all()

    assert _best_time(run, repeats=2) < 2.0
