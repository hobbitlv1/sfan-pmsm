"""Chunked log-space parallel scan for the diagonal, time-varying first-order recurrence.

Recurrence (exact zero-order-hold solution of tau ds/dt = -s + u, Ts = sample time)::

    s_t = a_t * s_{t-1} + (1 - a_t) * u_t,      t = 0 .. T-1,      s_{-1} = s0 (given)
    a_t = exp(log_a_t),  log_a_t = -Ts / tau_t <= 0,  1 - a_t = k_t = -expm1(log_a_t)

The coefficient is passed in log form: ``log_a`` (never ``log(exp(.))``), and ``k`` is formed with
``expm1`` so that 1 - a keeps full relative precision at long tau (1 - a = 8.3e-5 at tau = 100 min:
forming it as ``1 - a`` in float32 loses ~4 significant digits, i.e. ~0.04 K of steady state at 100 degC).

Chunked algorithm (chunk length L, n = ceil(T / L) chunks, local index i = 0 .. L-1)::

    A_i   = sum_{m <= i} log_a_m                       (within-chunk cumulative log decay, A_i <= 0)
    y_i   = exp(A_i) * cumsum_{j <= i}( exp(-A_j) * k_j * u_j )      zero-initial-state response
          = sum_{j <= i} exp(A_i - A_j) k_j u_j                         ("exp of differences")
    s_i   = exp(A_i) * c + y_i                         c = state carried in from the previous chunk
    c'    = exp(A_{L-1}) * c + y_{L-1}                 sequential carry, n - 1 small steps

Overflow bound (asserted): the largest exponent used is E = max(-A_{L-1}) <= L * Ts / tau_min_eff,
where tau_min_eff is the smallest time constant that can occur. exp(E) * |k u| * L must stay below
float32 max (3.4e38 = e^88.7); with |u| <= 1e3 and L <= 512 that leaves E <= ~75. The default limit is
``MAX_EXPONENT = 60`` (e^60 = 1.1e26). For SFAN (tau_min = 10 s, beta = ln 3 -> tau_min_eff = 3.33 s,
Ts = 0.5 s): L = 128 -> E <= 19.2, L = 256 -> E <= 38.4. ``exponent_bound`` computes it,
``assert_exponent_bound`` checks it statically; ``chunked_scan(check=True)`` also checks the data.

Precision (float32): the scan's error vs the exact recurrence is ~eps * |s| per chunk carry, damped
by the pole: worst case ~ ulp(|s|) / (2 (1 - exp(A_{L-1}))) -- 3.6e-4 K at |s| = 100 degC, tau = 100 min,
L = 128. A float32 *sequential* loop is worse (deadband ulp(|s|) / (2 k) = 0.046 K at the same tau);
see reports/step2a_sfan_model.md.

Padding / masking: a False mask entry turns step t into a hold (log_a_t := 0, u_t := 0 -> a = 1, k = 0),
so padded steps never touch the state and the final state equals the state at the last valid step.
Inputs are neutralised (not the outputs), so garbage in padded steps cannot leak NaN into gradients
as long as it is finite. Resets inside a lane (a_t = 0) are NOT supported here (log 0 = -inf);
lanes hold exactly one profile and the initial state is injected through ``s0``.

Shapes: ``u`` is [B, T, *S]; ``log_a`` is [B, T, *Sa] with Sa broadcastable to S (e.g. loss states
u [B, T, K, J] with log_a [B, T, K, 1]); ``s0`` is [B, *S]; ``mask`` is [B, T] (bool).
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

MAX_EXPONENT: float = 60.0
DEFAULT_CHUNK: int = 128


def exponent_bound(chunk: int, ts: float, tau_min_eff: float) -> float:
    """Largest within-chunk exponent E = L * Ts / tau_min_eff used by ``chunked_scan``."""
    return chunk * ts / tau_min_eff


def assert_exponent_bound(chunk: int, ts: float, tau_min_eff: float, limit: float = MAX_EXPONENT) -> float:
    """Raise ``ValueError`` if L * Ts / tau_min_eff exceeds ``limit``; return the bound."""
    e = exponent_bound(chunk, ts, tau_min_eff)
    if not e <= limit:
        raise ValueError(
            f"chunked scan overflow risk: L*Ts/tau_min_eff = {chunk}*{ts}/{tau_min_eff:.4g} = {e:.1f} > {limit}"
            " -- use a shorter chunk or a larger tau floor"
        )
    return e


def _broadcast_mask(mask: Tensor, ndim: int) -> Tensor:
    """[B, T] bool -> [B, T, 1, ..., 1] with ``ndim`` total dims."""
    return mask.reshape(mask.shape + (1,) * (ndim - 2))


def neutralise(log_a: Tensor, u: Tensor, mask: Tensor | None) -> tuple[Tensor, Tensor]:
    """Turn masked (False) steps into holds: log_a -> 0, u -> 0."""
    if mask is None:
        return log_a, u
    zero = torch.zeros((), dtype=u.dtype, device=u.device)
    log_a = torch.where(_broadcast_mask(mask, log_a.ndim), log_a, zero)
    u = torch.where(_broadcast_mask(mask, u.ndim), u, zero)
    return log_a, u


def _pad_time(x: Tensor, t_pad: int) -> Tensor:
    """Right-pad axis 1 with zeros (a zero log_a / u step is a hold)."""
    if t_pad == 0:
        return x
    shape = (x.shape[0], t_pad) + tuple(x.shape[2:])
    return torch.cat([x, x.new_zeros(shape)], dim=1)


def chunked_scan(
    log_a: Tensor,
    u: Tensor,
    s0: Tensor,
    mask: Tensor | None = None,
    chunk: int = DEFAULT_CHUNK,
    check: bool = True,
    max_exponent: float = MAX_EXPONENT,
) -> Tensor:
    """Differentiable chunked parallel scan of s_t = a_t s_{t-1} + (1 - a_t) u_t (module docstring).

    Parameters
    ----------
    log_a : [B, T, *Sa] log of the pole, <= 0, broadcastable to ``u``'s trailing shape.
    u : [B, T, *S] input of the one-pole (its steady state).
    s0 : [B, *S] state before the first step (s_{-1}).
    mask : optional [B, T] bool; False steps hold the state.
    chunk : chunk length L (64 - 256 recommended).
    check : if True, verify on the data that the largest exponent is <= ``max_exponent`` (one sync).

    Returns
    -------
    s : [B, T, *S], the state after each step (s_0 .. s_{T-1}).
    """
    if u.ndim < 2 or log_a.ndim != u.ndim:
        raise ValueError(f"log_a {tuple(log_a.shape)} and u {tuple(u.shape)} must have the same rank >= 2")
    B, T = u.shape[:2]
    log_a, u = neutralise(log_a, u, mask)
    k = -torch.expm1(log_a)
    n = max(1, math.ceil(T / chunk))
    t_pad = n * chunk - T
    la = _pad_time(log_a, t_pad).reshape((B, n, chunk) + tuple(log_a.shape[2:]))
    ku = _pad_time(k * u, t_pad).reshape((B, n, chunk) + tuple(u.shape[2:]))
    A = torch.cumsum(la, dim=2)                                    # [B, n, L, *Sa], <= 0
    if check:
        e = float((-A[:, :, -1]).detach().max()) if A.numel() else 0.0
        if not e <= max_exponent:
            raise ValueError(f"chunked scan: within-chunk exponent {e:.1f} > {max_exponent}; shorten the chunk")
    y = torch.exp(A) * torch.cumsum(torch.exp(-A) * ku, dim=2)     # [B, n, L, *S]
    decay = torch.exp(A)                                           # [B, n, L, *Sa]
    decay_end = decay[:, :, -1].unbind(1)                          # n x [B, *Sa]
    y_end = y[:, :, -1].unbind(1)                                  # n x [B, *S]
    carries = [s0]
    c = s0
    for m in range(n - 1):
        c = torch.addcmul(y_end[m], decay_end[m], c)
        carries.append(c)
    c_in = torch.stack(carries, dim=1).unsqueeze(2)                # [B, n, 1, *S]
    s = decay * c_in + y                                           # [B, n, L, *S]
    return s.reshape((B, n * chunk) + tuple(u.shape[2:]))[:, :T]


def scan_loop(
    log_a: Tensor,
    u: Tensor,
    s0: Tensor,
    mask: Tensor | None = None,
    form: str = "increment",
) -> Tensor:
    """Reference step loop of the same recurrence (same shapes and semantics as ``chunked_scan``).

    ``form='increment'``: s <- s + k (u - s) (exact fixed point; the MCU form).
    ``form='affine'``:    s <- a s + k u.
    """
    log_a, u = neutralise(log_a, u, mask)
    a = torch.exp(log_a)
    k = -torch.expm1(log_a)
    s = s0
    out = []
    for t in range(u.shape[1]):
        if form == "increment":
            s = s + k[:, t] * (u[:, t] - s)
        elif form == "affine":
            s = a[:, t] * s + k[:, t] * u[:, t]
        else:
            raise ValueError(f"unknown form {form!r}")
        out.append(s)
    return torch.stack(out, dim=1)


def onepole_step(s: Tensor, log_a: Tensor, u: Tensor) -> Tensor:
    """One step of the recurrence in the MCU form s + k (u - s), k = -expm1(log_a) (broadcasting)."""
    return s + (-torch.expm1(log_a)) * (u - s)


def hold_response(s: Tensor, log_a: Tensor, u: Tensor, n_steps: int | Tensor) -> Tensor:
    """Exact N-step response to a constant input and pole: a^N s + (1 - a^N) u (a^N via exp/expm1)."""
    r = log_a * n_steps
    return torch.exp(r) * s - torch.expm1(r) * u
