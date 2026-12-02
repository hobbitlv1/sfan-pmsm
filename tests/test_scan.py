"""Chunked log-space scan (thermal.models.scan) vs the reference step loop."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from thermal.models.scan import (
    assert_exponent_bound,
    chunked_scan,
    exponent_bound,
    hold_response,
    scan_loop,
)

TS = 0.5
TAU_NOMINAL = np.array([15.0, 40.0, 120.0, 300.0, 720.0, 1500.0, 3000.0, 6000.0])  # 15 s .. 100 min


def _random_log_a(B: int, T: int, gen: torch.Generator, dtype: torch.dtype) -> torch.Tensor:
    """log a_t = -Ts / tau_t with tau_t = tau_nominal * 3^U(-1, 1) (random within x/: 3 of nominal)."""
    tau0 = torch.tensor(TAU_NOMINAL, dtype=torch.float64)
    g = 2.0 * torch.rand(B, T, len(TAU_NOMINAL), generator=gen, dtype=torch.float64) - 1.0
    tau = tau0 * torch.exp(math.log(3.0) * g)
    return (-TS / tau).to(dtype)


def _lanes(gen: torch.Generator, B: int, T: int, dtype: torch.dtype, lo: float = 20.0, hi: float = 110.0):
    """Temperature-like inputs (deg C) with slowly varying levels plus noise."""
    level = lo + (hi - lo) * torch.rand(B, 1, len(TAU_NOMINAL), generator=gen, dtype=torch.float64)
    steps = torch.randn(B, T, len(TAU_NOMINAL), generator=gen, dtype=torch.float64).cumsum(1) * 0.05
    u = (level + steps).clamp(lo, hi)
    s0 = lo + (hi - lo) * torch.rand(B, len(TAU_NOMINAL), generator=gen, dtype=torch.float64)
    return u.to(dtype), s0.to(dtype)


@pytest.fixture(scope="module")
def long_case():
    """T = 43,200 (6 h at 2 Hz), B = 2 lanes (second lane padded), K = 8 poles 15 s .. 100 min."""
    gen = torch.Generator().manual_seed(0)
    B, T = 2, 43_200
    log_a = _random_log_a(B, T, gen, torch.float64)
    u, s0 = _lanes(gen, B, T, torch.float64)
    mask = torch.ones(B, T, dtype=torch.bool)
    mask[1, T - 5_000:] = False
    ref = scan_loop(log_a, u, s0, mask)
    return log_a, u, s0, mask, ref


def test_scan_matches_loop_float64_long(long_case):
    log_a, u, s0, mask, ref = long_case
    for chunk in (64, 128, 256):
        s = chunked_scan(log_a, u, s0, mask, chunk=chunk)
        rel = ((s - ref).abs() / ref.abs().clamp_min(1e-12)).max().item()
        assert rel < 1e-6, (chunk, rel)


def test_scan_float32_within_1mK_of_exact(long_case):
    """float32 scan vs the float64 loop (truth): < 1e-3 K on degC-scale states over 43,200 steps."""
    log_a, u, s0, mask, ref = long_case
    s32 = chunked_scan(log_a.float(), u.float(), s0.float(), mask, chunk=128)
    err_scan = (s32.double() - ref).abs().max().item()
    loop32 = scan_loop(log_a.float(), u.float(), s0.float(), mask)
    err_loop = (loop32.double() - ref).abs().max().item()
    print(f"\nfloat32 max |error| vs float64 truth: scan {err_scan:.2e} K, sequential loop {err_loop:.2e} K")
    assert err_scan < 1e-3
    # loss-state scale: inputs in [0, 1] times a residue of up to 100 K
    gen = torch.Generator().manual_seed(1)
    p = torch.rand(u.shape, generator=gen, dtype=torch.float64)
    ref_p = scan_loop(log_a, p, torch.zeros_like(s0), mask)
    s_p = chunked_scan(log_a.float(), p.float(), torch.zeros_like(s0).float(), mask, chunk=128)
    assert 100.0 * (s_p.double() - ref_p).abs().max().item() < 1e-3


def test_scan_broadcast_log_a_and_extra_dims():
    """log_a [B, T, K, 1] shared across J channels == per-channel loop."""
    gen = torch.Generator().manual_seed(2)
    B, T, K, J = 3, 500, 8, 5
    log_a = _random_log_a(B, T, gen, torch.float64).unsqueeze(-1)
    u = torch.rand(B, T, K, J, generator=gen, dtype=torch.float64)
    s0 = torch.rand(B, K, J, generator=gen, dtype=torch.float64)
    s = chunked_scan(log_a, u, s0, chunk=64)
    ref = scan_loop(log_a.expand(B, T, K, J), u, s0)
    assert (s - ref).abs().max().item() < 1e-12


def test_scan_affine_and_increment_loops_agree():
    gen = torch.Generator().manual_seed(3)
    log_a = _random_log_a(2, 300, gen, torch.float64)
    u, s0 = _lanes(gen, 2, 300, torch.float64)
    a = scan_loop(log_a, u, s0, form="affine")
    b = scan_loop(log_a, u, s0, form="increment")
    assert (a - b).abs().max().item() < 1e-10


def test_scan_gradcheck_float64():
    gen = torch.Generator().manual_seed(4)
    B, T, C = 2, 37, 3
    log_a = (-0.5 / (5.0 + 100.0 * torch.rand(B, T, C, generator=gen, dtype=torch.float64))).requires_grad_()
    u = torch.randn(B, T, C, generator=gen, dtype=torch.float64).requires_grad_()
    s0 = torch.randn(B, C, generator=gen, dtype=torch.float64).requires_grad_()
    mask = torch.ones(B, T, dtype=torch.bool)
    mask[1, 30:] = False
    fn = lambda la, uu, ss: chunked_scan(la, uu, ss, mask, chunk=8)  # noqa: E731
    assert torch.autograd.gradcheck(fn, (log_a, u, s0), eps=1e-6, atol=1e-7)


def test_scan_gradients_match_loop():
    gen = torch.Generator().manual_seed(5)
    B, T = 2, 1_000
    log_a0 = _random_log_a(B, T, gen, torch.float64)
    u0, s00 = _lanes(gen, B, T, torch.float64)
    w = torch.randn(B, T, log_a0.shape[-1], generator=gen, dtype=torch.float64)
    grads = []
    for fn in (lambda la, uu, ss: chunked_scan(la, uu, ss, chunk=64), scan_loop):
        la, uu, ss = (x.clone().requires_grad_() for x in (log_a0, u0, s00))
        (fn(la, uu, ss) * w).sum().backward()
        grads.append((la.grad, uu.grad, ss.grad))
    for g_scan, g_loop in zip(*grads):
        rel = ((g_scan - g_loop).abs().max() / g_loop.abs().max()).item()
        assert rel < 1e-9, rel


def test_masked_padding_does_not_affect_valid_steps():
    gen = torch.Generator().manual_seed(6)
    B, T = 3, 700
    lengths = [700, 513, 129]
    log_a = _random_log_a(B, T, gen, torch.float32)
    u, s0 = _lanes(gen, B, T, torch.float32)
    mask = torch.arange(T)[None, :] < torch.tensor(lengths)[:, None]
    s1 = chunked_scan(log_a, u, s0, mask, chunk=64)
    garbage_u = torch.where(mask[..., None], u, torch.full_like(u, 1e4))
    garbage_a = torch.where(mask[..., None], log_a, torch.full_like(log_a, -3.0))
    s2 = chunked_scan(garbage_a, garbage_u, s0, mask, chunk=64)
    for b, n in enumerate(lengths):
        assert torch.equal(s1[b, :n], s2[b, :n])
        # padded steps hold the last valid state
        assert torch.equal(s2[b, n:], s2[b, n - 1:n].expand(T - n, -1))
        # each lane equals its own unpadded scan
        alone = chunked_scan(log_a[b:b + 1, :n], u[b:b + 1, :n], s0[b:b + 1], chunk=64)
        assert (alone[0] - s1[b, :n]).abs().max().item() < 1e-4
    # gradients stay finite and do not reach padded inputs
    la = garbage_a.clone().requires_grad_()
    uu = garbage_u.clone().requires_grad_()
    chunked_scan(la, uu, s0, mask, chunk=64).sum().backward()
    assert torch.isfinite(la.grad).all() and torch.isfinite(uu.grad).all()
    assert (uu.grad[~mask] == 0).all() and (la.grad[~mask] == 0).all()


def test_exponent_bound_assertions():
    assert exponent_bound(128, 0.5, 10.0 / 3.0) == pytest.approx(19.2)
    assert assert_exponent_bound(256, 0.5, 10.0 / 3.0) == pytest.approx(38.4)
    with pytest.raises(ValueError):
        assert_exponent_bound(512, 0.5, 2.0)
    log_a = torch.full((1, 256, 1), -1.0)
    with pytest.raises(ValueError):
        chunked_scan(log_a, torch.zeros(1, 256, 1), torch.zeros(1, 1), chunk=256)


def test_hold_response_equals_iteration():
    log_a = torch.tensor([-0.5 / 15.0, -0.5 / 6000.0], dtype=torch.float64)
    s = torch.tensor([80.0, 30.0], dtype=torch.float64)
    u = torch.tensor([25.0, 95.0], dtype=torch.float64)
    x = s.clone()
    for _ in range(1234):
        x = x + (-torch.expm1(log_a)) * (u - x)
    assert (hold_response(s, log_a, u, 1234) - x).abs().max().item() < 1e-9
