"""Step 22: what is reported, without a gate, for a model with series states -- and, for comparison, for
the base model. Reads the learned constants of a model only (no data, no prediction, no test row).

**Effective residues at the nominal poles.** For the pair p of the poles a = a_p (faster) and a' = a_p+1 (slower) the
series state is, at constant poles and from a zero start, exactly::

    q_p,t = c_fast_p s_p,t-1 + c_slow_p s_p+1,t-1,      c_fast_p = a (1 - a') / (a - a') < 0,
                                                        c_slow_p = -a' (1 - a) / (a - a') > 0,   c_fast + c_slow = 1

(the partial fractions of the discrete pair; ``pair_coefficients``). The readout sum_k R_o,k,j s_k,j + sum_p W_o,p,j
q_p,j therefore equals a plain Foster readout with the residues ::

    R_eff[o, k, j] = R[o, k, j] + W[o, k, j] c_fast_k + W[o, k-1, j] c_slow_k-1

whose series part acts one sample later (the residues ignore that sample). ``R_eff`` is unique, whereas the split
between the direct residues R and the series weights W is not, so no "share carried by the series terms" is defined.
For a model without series states ``R_eff`` = R.

**Step response of the linear part.** ``linear_step_response`` simulates the recurrences of the model (delayed
injection: s_t = a s_t-1 + (1 - a) u_t-1, q_t = a' q_t-1 + (1 - a') s_t-1) at the nominal poles for a unit step of one
loss channel from a zero state; ``response_summary`` gives its minimum (>= 0 for the copper channel of a model with
non-negative copper residues and series weights), its final value (the DC gain sum_k R + sum_p W) and the times at
which it first reaches 10 % and 50 % of that value.
"""

from __future__ import annotations

from typing import Any, Sequence

import torch
from torch import Tensor

from thermal.models.sfan import SFAN

FRACTIONS: tuple[float, ...] = (0.1, 0.5)


def pair_coefficients(a: Tensor) -> tuple[Tensor, Tensor]:
    """(c_fast [K - 1], c_slow [K - 1]) for the poles a [K] in the model's order (ascending time constants)."""
    f, s = a[:-1], a[1:]
    return f * (1 - s) / (f - s), -s * (1 - f) / (f - s)


def nominal_poles(model: SFAN) -> Tensor:
    """a_k = exp(-Ts / tau0_k) [K] in float64 (the poles at g = 0)."""
    return torch.exp(model.dyn.log_a(None).detach().double())


def effective_residues(model: SFAN) -> Tensor:
    """R_eff [O, K, J] in float64 at the nominal poles (module docstring); R itself without series states."""
    R = model.dyn.R.detach().double().clone()
    if not model.cfg.series_on:
        return R
    W = model.dyn.series_weights().detach().double()                         # [O, K - 1, Js]
    c_fast, c_slow = pair_coefficients(nominal_poles(model))
    for i, j in enumerate(model.cfg.series_channels):
        R[:, :-1, j] += W[..., i] * c_fast
        R[:, 1:, j] += W[..., i] * c_slow
    return R


def dc_gain(model: SFAN) -> Tensor:
    """DC gain [O, J] of the linear part per loss channel: sum_k R + sum_p W (= sum_k R_eff)."""
    return effective_residues(model).sum(1)


def linear_step_response(model: SFAN, channel: int = 0, n_steps: int = 40000) -> Tensor:
    """Response [n_steps, O] (float64, K) of the linear part to a unit step of loss channel ``channel`` at the nominal
    poles from a zero state. Sample t holds the output after t + 1 steps with the step applied at the first one
    (delayed injection: the first input reaches the loss states one step later, the series states two)."""
    a = nominal_poles(model)                                                 # [K]
    R = model.dyn.R.detach().double()[..., channel]                          # [O, K]
    W = None
    if model.cfg.series_on and channel in model.cfg.series_channels:
        W = model.dyn.series_weights().detach().double()[..., model.cfg.series_channels.index(channel)]   # [O, K-1]
    s = torch.zeros_like(a)
    q = torch.zeros(a.shape[0] - 1, dtype=a.dtype)
    u_prev = torch.zeros((), dtype=a.dtype)
    out = []
    for _ in range(n_steps):
        q = a[1:] * q + (1 - a[1:]) * s[:-1]                                 # previous loss state of the faster pole
        s = a * s + (1 - a) * u_prev
        u_prev = torch.ones((), dtype=a.dtype)
        y = R @ s
        if W is not None:
            y = y + W @ q
        out.append(y)
    return torch.stack(out, 0)


def response_summary(y: Tensor, final: Tensor, ts_s: float, fractions: Sequence[float] = FRACTIONS) -> dict[str, Any]:
    """Per output: minimum of the response [K], its final value [K] and the time [s] at which it first reaches each
    fraction of the final value (NaN when the final value is not positive or the level is not reached)."""
    res: dict[str, Any] = {"min_k": [float(v) for v in y.min(0).values], "final_k": [float(v) for v in final]}
    for fr in fractions:
        times = []
        for o in range(y.shape[1]):
            f = float(final[o])
            hit = torch.nonzero(y[:, o] >= fr * f) if f > 0 else torch.empty(0)
            times.append(float((int(hit[0]) + 1) * ts_s) if len(hit) else float("nan"))
        res[f"t{int(round(fr * 100))}_s"] = times
    return res


def series_report(model: SFAN, n_steps: int = 40000) -> dict[str, Any]:
    """Everything "reported without a gate" that the learned constants give, for one model: the nominal
    time constants, the copper residues R and (series models) weights W, the effective residues of every loss channel,
    and the copper step response summary."""
    cfg = model.cfg
    tau0 = [float(t) for t in model.dyn.tau0().detach().double()]
    R = model.dyn.R.detach().double()
    R_eff = effective_residues(model)
    y = linear_step_response(model, 0, n_steps)
    rep: dict[str, Any] = {
        "outputs": list(cfg.outputs), "series_channels": list(cfg.series_channels), "tau0_s": tau0,
        "R_copper": R[..., 0].tolist(), "R_eff_copper": R_eff[..., 0].tolist(), "R_eff": R_eff.tolist(),
        "dc_gain_copper_k": [float(v) for v in R_eff[..., 0].sum(1)],
        "n_negative_R_eff_copper": [int(v) for v in (R_eff[..., 0] < 0).sum(1)],
        "copper_step": response_summary(y, R_eff[..., 0].sum(1), cfg.ts_s),
    }
    if cfg.series_on:
        W = model.dyn.series_weights().detach().double()
        rep["W"] = W.tolist()
        if 0 in cfg.series_channels:
            rep["W_copper"] = W[..., cfg.series_channels.index(0)].tolist()
    return rep
