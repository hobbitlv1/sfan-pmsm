"""Closed-form hold forecasts and thermal headroom, evaluated on logged profiles (version F).

Model interface (duck-typed; the signatures of ``thermal.models.sfan.SFAN``)::

    state = model.init_state(phi0 [1, F], coolant0 [1], ambient0 [1], init, y0 [1, O])
    out, state = model.step(phi_t [B, F], coolant_t [B], ambient_t [B], state)        out.y [B, O] degC
    out = model.forecast_hold(state, phi [B, F], coolant [B], ambient [B], n_steps, correction=..., p1_scale=...)
    hr = model.headroom(state, phi, coolant, ambient, n_steps, t_lim, correction=...)  .rho2 .rho .p1_allowed .feasible

``state`` = the state AFTER the update with the inputs of step t; ``forecast_hold(state_t, phi_t, T_c,t,
T_a,t, N)`` is the model's output at t + N if the inputs stayed at their step-t values (SFAN: exact
closed form for the Foster spine, corrections 'frozen' by default -- see ``SFAN.forecast_hold``).

Replay (``forecast_profile``): one stateful ``step`` loop over the whole profile (cold or oracle init,
batch 1, float64 copy of the model by default -- a float32 sequential loop has a ~0.05 K deadband at
tau = 100 min, step-2a report §5). The nowcast yhat_t is the step output. Origins t = first_origin,
first_origin + M, ... (M = ``every``, default 60 samples = 30 s); per horizon N (default
``targets.FORECAST_HORIZONS`` = 60, 240, 600, 1800 samples = 30 s, 2, 5, 15 min) only origins with
t + N <= T - 1 are used (``targets.forecast_valid_mask``) and, with ``exclude_spikes``, origins whose
target step t + N lies in the label-spike mask of ``metrics.compute_spike_mask`` are dropped.

Methods compared with the recorded y(t+N) (e = prediction - truth, as in ``metrics``)::

    hold                  yhat(t+N | t) = forecast_hold(state_t, inputs_t, N)
    persistence           yhat(t)                               (the model's nowcast frozen at t)
    nowcast               yhat(t+N)                             (the nowcast when t+N arrives: "nowcast-fed")
    hold_gap              yhat(t+N | t) - yhat(t+N)             (load / hold-assumption error)
    measured_persistence  y(t)                                  (reference only: needs a rotor sensor)

Decomposition (exact, per origin):  e_hold = (yhat(t+N|t) - yhat(t+N)) + (yhat(t+N) - y(t+N))
                                           =        hold_gap            +      e_nowcast(t+N)
i.e. forecast error = load-uncertainty error (inputs changed after t; plus the frozen-correction
approximation) + model (nowcast) error. On the **held** subset -- the operating point stayed near its
value at t over the whole horizon: max_{0<=k<=N} |n(t+k) - n(t)| < ``tol_speed_rpm`` (100 rpm) and
max_k |i_s(t+k) - i_s(t)| < ``tol_current_a`` (10 A) (and |dT_c| < ``tol_coolant_k`` if set), in
physical units from the raw columns, i_s = sqrt(i_d^2 + i_q^2) -- the gap is small and e_hold isolates
the model error. Subsets: ``all``, ``held`` and, if ``burn_in_s`` > 0, the same restricted to origins
t >= burn-in (``all_after_burn_in``, ``held_after_burn_in``; use these under cold init).

Metrics per (horizon, subset, method) (``error_stats``): n, MAE, RMSE, L-inf = max |e|, max
under-prediction = max(y - yhat) = max(-e), bias = mean e; pooled over the origins of all profiles
(``profile_id = "pooled"``) and per profile. Skill vs persistence = 1 - MAE_hold / MAE_persistence.
Every method block ends with ``status``, ``n_invalid_target``, ``n_invalid_pred`` (``eval.metrics`` statuses over
the block's origins; model outputs = the forecast / nowcast values of the method, labels = the recorded y; the CSV
puts them after ``skill_mae_vs_persistence``): no_valid_samples for an empty block, invalid_target /
invalid_prediction when a label / model output of the method is non-finite at an origin -- then every statistic of
the block is NaN (an inf forecast would otherwise leave e.g. ``max_under`` finite) and so is the skill.

Headroom (``model.headroom``; COUNTERFACTUAL): at every origin, per horizon N and limit T_lim
(default 100 degC, ``t_lims`` grid), the allowed scaling rho^2 of the present copper loss P_1 = i~_s^2 such
that the hold forecast reaches T_lim at t+N; current scale rho = sqrt(max(rho^2, 0)) and allowed current
i_allowed = sqrt(max(p1_allowed, 0) * s_{i_s2}) A (s_{i_s2} = the fold's phi scale of i_s^2). The logged
data were recorded with the actual current, never with the scaled one, and the learned loss channels
P_2..J and the poles are held at the present input (a lower current would change them too), so the
headroom cannot be validated against data -- only (1) the closed-form identity
``forecast_hold(..., p1_scale=rho^2) == T_lim`` (residual reported, origins with P_1 > ``p1_eps``),
(2) its distribution vs the actual current, and (3) the exceedance warning it implies (hold forecast
> T_lim <=> rho^2 < 1 when G_1 P_1 > 0) against the recorded y(t+N) > T_lim (TP/FP/FN/TN). Origins where a model
output of the headroom check is non-finite (the hold forecast; rho^2 or the identity residual where P_1 > eps) are
counted (``n_invalid_pred``, trailing ``status``); with any, every summary value of the block is NaN (the
exceedance counts cover the finite origins only and precision / recall are NaN).

Run-folder files (``write_forecast_run``): ``forecast_metrics.json`` (config + pooled metrics per
horizon/subset/method + skills), ``forecast_per_horizon.csv`` (long format, per profile and pooled),
``headroom_summary.json``.

The headroom is evaluated for the model's default output of ``headroom`` (pm, output column 0), whatever
``ForecastConfig.output`` selects for the forecasts.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from numpy.lib.stride_tricks import sliding_window_view

from thermal.data.features import PHI_NAMES, ScalingStats
from thermal.data.load import COLUMNS
from thermal.data.packing import prepare_profile
from thermal.data.splits import Fold
from thermal.data.targets import FORECAST_HORIZONS, forecast_valid_mask
from thermal.eval.conformal import _jsonable, _run_path, write_csv
from thermal.eval.metrics import (
    DEFAULT_TS_S,
    STATUS_INVALID_PRED,
    STATUS_INVALID_TARGET,
    STATUS_KEYS,
    STATUS_NO_VALID,
    STATUS_OK,
    compute_spike_mask,
    start_class,
)
from thermal.eval.report import fmt, markdown_table

METHODS: tuple[str, ...] = ("hold", "persistence", "nowcast", "hold_gap", "measured_persistence")
COPPER_PHI: str = "i_s2"
RHO_QUANTILES: tuple[float, ...] = (0.05, 0.25, 0.5, 0.75, 0.95)
CURRENT_BINS_A: tuple[float, ...] = (0.0, 50.0, 100.0, 150.0, 200.0, 250.0, math.inf)
COUNTERFACTUAL_NOTE: str = (
    "Counterfactual: headroom = allowed scaling of the present copper loss so that the hold forecast "
    "reaches T_lim at t+N, with the learned loss channels and poles held at the present input. Logged "
    "data never ran the scaled current, so only the closed-form identity, the distribution vs the "
    "actual current and the implied exceedance warning are checked."
)


@dataclass(frozen=True)
class ForecastConfig:
    """Settings of the forecast / headroom evaluation (module docstring)."""

    horizons: tuple[int, ...] = FORECAST_HORIZONS        # samples
    every: int = 60                                       # origin spacing M (samples)
    first_origin: int = 0
    init: str = "oracle"                                  # 'cold' | 'oracle' (passed to model.init_state)
    correction: str = "frozen"                            # forecast_hold / headroom correction mode
    output: int = 0                                       # evaluated output column (0 = pm)
    ts_s: float = DEFAULT_TS_S
    burn_in_s: float = 1200.0                             # 0 -> no *_after_burn_in subsets
    tol_speed_rpm: float = 100.0
    tol_current_a: float = 10.0
    tol_coolant_k: float | None = None
    exclude_spikes: bool = True
    t_lims: tuple[float, ...] = (100.0,)                  # degC; () -> no headroom evaluation
    headroom_horizons: tuple[int, ...] | None = None      # None -> horizons
    float64: bool = True                                  # replay a float64 deep copy of the model
    batch_origins: bool = True                            # stack origin states into one batch per call
    p1_eps: float = 1e-6                                  # P_1 below this: rho^2 undefined (standstill)

    def to_dict(self) -> dict[str, Any]:
        """Plain dict (tuples as lists)."""
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(self).items()}


@dataclass(frozen=True)
class ForecastInputs:
    """One profile: model inputs and the raw operating point (numpy)."""

    pid: int
    phi: np.ndarray                 # [T, F] scaled features (PHI_NAMES order)
    coolant: np.ndarray             # [T] degC
    ambient: np.ndarray             # [T] degC
    y: np.ndarray                   # [T, O] targets degC ([T] accepted -> [T, 1]); all O for oracle init
    speed_rpm: np.ndarray           # [T] raw motor speed
    i_s_a: np.ndarray               # [T] sqrt(i_d^2 + i_q^2), A
    split: str = "test"
    start_class: str | None = None
    i_s2_scale: float | None = None  # phi scale of i_s^2 (A^2 per unit): p1 -> amps

    @property
    def length(self) -> int:
        """Number of samples T."""
        return int(self.phi.shape[0])


def forecast_inputs_from_raw(
    raw: np.ndarray,
    pid: int,
    stats: ScalingStats,
    split: str = "test",
    deglitch_mode: str = "none",
    columns: Sequence[str] = COLUMNS,
) -> ForecastInputs:
    """``ForecastInputs`` of one cached profile (``packing.prepare_profile`` + raw speed and i_s)."""
    prep = prepare_profile(raw, pid, stats, PHI_NAMES, deglitch_mode, columns)
    col = {c: i for i, c in enumerate(columns)}
    x = np.asarray(raw, dtype=np.float64)
    sc = start_class(float(x[0, col["pm"]]), float(x[0, col["coolant"]]), float(x[0, col["ambient"]]))
    return ForecastInputs(
        int(pid), prep.phi, prep.temps[:, 0].astype(np.float64), prep.temps[:, 1].astype(np.float64),
        prep.y.astype(np.float64), x[:, col["motor_speed"]].copy(), np.hypot(x[:, col["i_d"]], x[:, col["i_q"]]),
        split, sc, float(stats.scale_for([COPPER_PHI])[0]),
    )


# ----------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------
def error_stats(e: np.ndarray) -> dict[str, float]:
    """n, mae, rmse, linf, max_under (= max(-e)), bias of errors e = prediction - truth (NaN if empty)."""
    e = np.asarray(e, dtype=np.float64).reshape(-1)
    if e.size == 0:
        return {"n": 0, "mae": float("nan"), "rmse": float("nan"), "linf": float("nan"),
                "max_under": float("nan"), "bias": float("nan")}
    return {"n": int(e.size), "mae": float(np.mean(np.abs(e))), "rmse": float(math.sqrt(np.mean(e * e))),
            "linf": float(np.max(np.abs(e))), "max_under": float(np.max(-e)), "bias": float(np.mean(e))}


def max_abs_deviation(x: np.ndarray, origins: np.ndarray, n: int) -> np.ndarray:
    """max_{0 <= k <= n} |x[t + k] - x[t]| for every origin t (requires t + n <= len(x) - 1)."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    o = np.asarray(origins, dtype=np.int64)
    if o.size == 0:
        return np.zeros(0)
    if o.max() + n > x.size - 1:
        raise IndexError("origin + horizon outside the profile")
    win = sliding_window_view(x, n + 1)[o]
    return np.max(np.abs(win - x[o, None]), axis=1)


def _cat_states(states: Sequence[Any]) -> Any:
    """Concatenate batch-1 states along the batch axis (Tensor, dataclass of tensors / None, tuples)."""
    s0 = states[0]
    if s0 is None:
        return None
    if isinstance(s0, torch.Tensor):
        return torch.cat(list(states), dim=0)
    if is_dataclass(s0) and not isinstance(s0, type):
        return type(s0)(**{f.name: _cat_states([getattr(s, f.name) for s in states]) for f in fields(s0) if f.init})
    if isinstance(s0, tuple) and hasattr(s0, "_fields"):
        return type(s0)(*(_cat_states(list(p)) for p in zip(*states)))
    if isinstance(s0, (tuple, list)):
        return type(s0)(_cat_states(list(p)) for p in zip(*states))
    raise TypeError(f"cannot batch states of type {type(s0).__name__}; use batch_origins=False")


def prepare_model(model: Any, float64: bool = True) -> tuple[Any, torch.dtype]:
    """(model to replay, dtype): a float64 eval-mode deep copy for ``torch.nn.Module`` if ``float64``,
    else the model itself in its parameter dtype (the caller's model is never modified)."""
    if float64 and isinstance(model, torch.nn.Module):
        return copy.deepcopy(model).double().eval(), torch.float64
    p = next(iter(model.parameters()), None) if isinstance(model, torch.nn.Module) else None
    return model, (p.dtype if p is not None else torch.float64)


def _copper_index(model: Any) -> int:
    return int(getattr(model, "copper_idx", PHI_NAMES.index(COPPER_PHI)))


# ----------------------------------------------------------------------------------------------
# per profile
# ----------------------------------------------------------------------------------------------
@dataclass
class HorizonResult:
    """Per-origin arrays of one horizon (valid origins only; spike-masked targets flagged, not removed)."""

    horizon: int
    origins: np.ndarray            # t
    y_true: np.ndarray             # y(t+N)
    y_hold: np.ndarray             # yhat(t+N | t)
    y_persist: np.ndarray          # yhat(t)
    y_nowcast: np.ndarray          # yhat(t+N)
    y_meas_t: np.ndarray           # y(t)
    held: np.ndarray               # hold assumption satisfied over [t, t+N]
    target_ok: np.ndarray          # target step not spike-masked
    after_burn_in: np.ndarray      # t >= burn-in

    def subset(self, name: str) -> np.ndarray:
        """Boolean selector of a subset ('all', 'held', 'all_after_burn_in', 'held_after_burn_in')."""
        m = self.target_ok.copy()
        if name.startswith("held"):
            m &= self.held
        if name.endswith("after_burn_in"):
            m &= self.after_burn_in
        return m

    def errors(self, method: str) -> np.ndarray:
        """Error vector e = prediction - truth of a method (hold_gap: hold - nowcast)."""
        if method == "hold":
            return self.y_hold - self.y_true
        if method == "persistence":
            return self.y_persist - self.y_true
        if method == "nowcast":
            return self.y_nowcast - self.y_true
        if method == "hold_gap":
            return self.y_hold - self.y_nowcast
        if method == "measured_persistence":
            return self.y_meas_t - self.y_true
        raise ValueError(f"unknown method {method!r}")

    def parts(self, method: str) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """(model outputs, recorded labels) that enter the error of a method (for the validity status)."""
        out = {"hold": ([self.y_hold], [self.y_true]), "persistence": ([self.y_persist], [self.y_true]),
               "nowcast": ([self.y_nowcast], [self.y_true]), "hold_gap": ([self.y_hold, self.y_nowcast], []),
               "measured_persistence": ([], [self.y_meas_t, self.y_true])}
        if method not in out:
            raise ValueError(f"unknown method {method!r}")
        return out[method]


@dataclass
class HeadroomEntry:
    """Per-origin headroom arrays of one (horizon, T_lim) pair (all origins of the profile)."""

    horizon: int
    t_lim: float
    origins: np.ndarray
    rho2: np.ndarray
    rho: np.ndarray
    p1_allowed: np.ndarray
    feasible: np.ndarray
    p1: np.ndarray                 # present copper loss phi[i_s2] at t
    i_s_a: np.ndarray              # actual current at t (A)
    i_allowed_a: np.ndarray        # sqrt(max(p1_allowed, 0) * s_i_s2) (NaN without the scale)
    identity_err: np.ndarray       # |forecast_hold(p1_scale=rho^2) - T_lim| (NaN where P_1 <= eps)
    y_hold: np.ndarray             # hold forecast at t+N (unscaled)
    y_true: np.ndarray             # y(t+N) (NaN where t+N is outside the profile or spike-masked)


@dataclass
class ProfileForecast:
    """Everything evaluated on one profile."""

    pid: int
    split: str
    length: int
    origins: np.ndarray
    yhat: np.ndarray                                   # [T, O] nowcast of the replay
    horizons: dict[int, HorizonResult] = field(default_factory=dict)
    headroom: list[HeadroomEntry] = field(default_factory=list)
    headroom_error: str | None = None


def replay(model: Any, inp: ForecastInputs, origins: np.ndarray, init: Any, dtype: torch.dtype
           ) -> tuple[np.ndarray, list[Any]]:
    """Stateful step loop: (nowcast [T, O], states after step t for every origin t)."""
    phi = torch.as_tensor(np.asarray(inp.phi), dtype=dtype)
    tc = torch.as_tensor(np.asarray(inp.coolant), dtype=dtype)
    ta = torch.as_tensor(np.asarray(inp.ambient), dtype=dtype)
    y = np.asarray(inp.y, dtype=np.float64)
    y0 = torch.as_tensor(y.reshape(y.shape[0], -1)[:1], dtype=dtype)
    T = inp.length
    is_origin = np.zeros(T, dtype=bool)
    is_origin[origins] = True
    states: list[Any] = []
    with torch.no_grad():
        state = model.init_state(phi[:1], tc[:1], ta[:1], init, y0)
        Y = None
        for t in range(T):
            out, state = model.step(phi[t:t + 1], tc[t:t + 1], ta[t:t + 1], state)
            if Y is None:
                Y = torch.empty(T, out.y.shape[-1], dtype=dtype)
            Y[t] = out.y[0]
            if is_origin[t]:
                states.append(state)
    return Y.numpy().astype(np.float64), states


def _call_batched(fn: Any, states: list[Any], batched: bool, *args: Any, **kw: Any) -> list[Any]:
    """Call fn(state, phi, coolant, ambient, ...) once on the stacked batch or once per origin."""
    phi, tc, ta = args[:3]
    rest = args[3:]
    if batched:
        return [fn(_cat_states(states), phi, tc, ta, *rest, **kw)]
    outs = []
    for i, st in enumerate(states):
        kwi = {k: (v[i:i + 1] if isinstance(v, torch.Tensor) and v.ndim >= 1 else v) for k, v in kw.items()}
        outs.append(fn(st, phi[i:i + 1], tc[i:i + 1], ta[i:i + 1], *rest, **kwi))
    return outs


def _hold(model: Any, states: list[Any], phi: torch.Tensor, tc: torch.Tensor, ta: torch.Tensor, n: int,
          output: int, cfg: ForecastConfig, p1_scale: torch.Tensor | None = None) -> np.ndarray:
    kw: dict[str, Any] = {"correction": cfg.correction}
    if p1_scale is not None:
        kw["p1_scale"] = p1_scale
    outs = _call_batched(model.forecast_hold, states, cfg.batch_origins, phi, tc, ta, n, **kw)
    return torch.cat([o.y[:, output] for o in outs]).numpy().astype(np.float64)


def _headroom(model: Any, states: list[Any], phi: torch.Tensor, tc: torch.Tensor, ta: torch.Tensor, n: int,
              t_lim: float, cfg: ForecastConfig) -> dict[str, np.ndarray]:
    outs = _call_batched(model.headroom, states, cfg.batch_origins, phi, tc, ta, n, t_lim, correction=cfg.correction)
    keys = ("rho2", "rho", "p1_allowed", "feasible")
    return {k: torch.cat([getattr(o, k).reshape(-1) for o in outs]).numpy() for k in keys}


def forecast_profile(
    model: Any,
    inp: ForecastInputs,
    cfg: ForecastConfig = ForecastConfig(),
    init: Any = None,
    dtype: torch.dtype | None = None,
) -> ProfileForecast:
    """Replay one profile and evaluate the hold forecasts (+ headroom) at every ``cfg.every``-th step.

    ``init`` overrides ``cfg.init`` (e.g. a model state). ``dtype`` None -> ``prepare_model`` is applied
    here (pass the prepared model + dtype when looping over profiles, as ``evaluate_forecast`` does).
    """
    if dtype is None:
        model, dtype = prepare_model(model, cfg.float64)
    T = inp.length
    if cfg.every < 1:
        raise ValueError("every must be >= 1")
    origins = np.arange(cfg.first_origin, T, cfg.every, dtype=np.int64)
    yhat, states = replay(model, inp, origins, cfg.init if init is None else init, dtype)
    y_all = np.asarray(inp.y, dtype=np.float64).reshape(T, -1)
    y = y_all[:, cfg.output]
    yh = yhat[:, cfg.output]
    spike = compute_spike_mask(y) if cfg.exclude_spikes else np.zeros(T, dtype=bool)
    b = int(round(cfg.burn_in_s / cfg.ts_s))
    phi_o = torch.as_tensor(np.asarray(inp.phi)[origins], dtype=dtype)
    tc_o = torch.as_tensor(np.asarray(inp.coolant)[origins], dtype=dtype)
    ta_o = torch.as_tensor(np.asarray(inp.ambient)[origins], dtype=dtype)
    res = ProfileForecast(int(inp.pid), inp.split, T, origins, yhat)
    with torch.no_grad():
        for n in cfg.horizons:
            valid = forecast_valid_mask(T, n)[origins] if origins.size else np.zeros(0, dtype=bool)
            o = origins[valid]
            if o.size:
                vt = torch.from_numpy(valid)
                y_hold = _hold(model, [st for st, v in zip(states, valid) if v], phi_o[vt], tc_o[vt], ta_o[vt], n,
                               cfg.output, cfg)
            else:
                y_hold = np.zeros(0)
            tgt = o + n
            held = (max_abs_deviation(inp.speed_rpm, o, n) < cfg.tol_speed_rpm) & (
                max_abs_deviation(inp.i_s_a, o, n) < cfg.tol_current_a)
            if cfg.tol_coolant_k is not None:
                held &= max_abs_deviation(inp.coolant, o, n) < cfg.tol_coolant_k
            res.horizons[int(n)] = HorizonResult(
                int(n), o, y[tgt], y_hold, yh[o], yh[tgt], y[o], held, ~spike[tgt], o >= b)
        if cfg.t_lims and hasattr(model, "headroom") and origins.size:
            try:
                spike0 = compute_spike_mask(y_all[:, 0]) if cfg.exclude_spikes else np.zeros(T, dtype=bool)
                res.headroom = _headroom_entries(model, inp, states, origins, phi_o, tc_o, ta_o, spike0, cfg)
            except ValueError as exc:                    # e.g. SFAN without the anchored copper channel
                res.headroom_error = str(exc)
    return res


def _headroom_entries(model: Any, inp: ForecastInputs, states: list[Any], origins: np.ndarray,
                      phi_o: torch.Tensor, tc_o: torch.Tensor, ta_o: torch.Tensor, spike: np.ndarray,
                      cfg: ForecastConfig) -> list[HeadroomEntry]:
    T = inp.length
    p1 = phi_o[:, _copper_index(model)].numpy().astype(np.float64)
    y = np.asarray(inp.y, dtype=np.float64).reshape(T, -1)[:, 0]          # headroom is for output 0 (pm)
    pos = p1 > cfg.p1_eps
    i_act = np.asarray(inp.i_s_a, dtype=np.float64)[origins]
    out: list[HeadroomEntry] = []
    for n in (cfg.headroom_horizons or cfg.horizons):
        y_hold = _hold(model, states, phi_o, tc_o, ta_o, n, 0, cfg)
        tgt = origins + n
        inside = tgt <= T - 1
        y_true = np.full(origins.size, np.nan)
        ok = inside.copy()
        ok[inside] &= ~spike[tgt[inside]]
        y_true[ok] = y[tgt[ok]]
        for t_lim in cfg.t_lims:
            hr = _headroom(model, states, phi_o, tc_o, ta_o, n, float(t_lim), cfg)
            rho2 = hr["rho2"].astype(np.float64)
            scale = torch.as_tensor(np.where(pos, rho2, 0.0), dtype=phi_o.dtype)
            y_lim = _hold(model, states, phi_o, tc_o, ta_o, n, 0, cfg, p1_scale=scale)
            ident = np.where(pos, np.abs(y_lim - float(t_lim)), np.nan)
            p1a = hr["p1_allowed"].astype(np.float64)
            i_allowed = (np.sqrt(np.maximum(p1a, 0.0) * inp.i_s2_scale) if inp.i_s2_scale is not None
                         else np.full(origins.size, np.nan))
            out.append(HeadroomEntry(int(n), float(t_lim), origins, rho2, hr["rho"].astype(np.float64), p1a,
                                     hr["feasible"].astype(bool), p1, i_act, i_allowed, ident, y_hold, y_true))
    return out


# ----------------------------------------------------------------------------------------------
# aggregation
# ----------------------------------------------------------------------------------------------
def subsets(cfg: ForecastConfig) -> tuple[str, ...]:
    """Subset names evaluated for ``cfg``."""
    base = ("all", "held")
    return base + (("all_after_burn_in", "held_after_burn_in") if cfg.burn_in_s > 0 else ())


def _nonfinite_rows(arrays: Sequence[Sequence[np.ndarray]], sel: Sequence[np.ndarray]) -> int:
    """Number of selected origins (over the horizon results) where any of the arrays is non-finite."""
    n = 0
    for arrs, s in zip(arrays, sel):
        if arrs:
            bad = np.zeros(int(s.sum()), dtype=bool)
            for a in arrs:
                bad |= ~np.isfinite(np.asarray(a, dtype=np.float64)[s])
            n += int(bad.sum())
    return n


def _method_stats(hrs: Sequence[HorizonResult], sel: Sequence[np.ndarray], m: str) -> dict[str, Any]:
    """``error_stats`` of one method over the selected origins + the trailing status keys (module docstring)."""
    with np.errstate(invalid="ignore"):
        st = error_stats(np.concatenate([h.errors(m)[s] for h, s in zip(hrs, sel)]) if hrs else [])
    n_ip = _nonfinite_rows([h.parts(m)[0] for h in hrs], sel)
    n_it = _nonfinite_rows([h.parts(m)[1] for h in hrs], sel)
    status = (STATUS_NO_VALID if st["n"] == 0 else STATUS_INVALID_TARGET if n_it else
              STATUS_INVALID_PRED if n_ip else STATUS_OK)
    if n_it or n_ip:
        st.update({k: float("nan") for k in ("mae", "rmse", "linf", "max_under", "bias")})
    st.update({"status": status, "n_invalid_target": n_it, "n_invalid_pred": n_ip})
    return st


def _block(hrs: Sequence[HorizonResult], subset: str) -> dict[str, Any]:
    n_all = int(sum(int(h.target_ok.sum()) for h in hrs))
    sel = [h.subset(subset) for h in hrs]
    out: dict[str, Any] = {"n": int(sum(int(s.sum()) for s in sel)), "n_origins_all": n_all}
    out["share_of_all"] = out["n"] / n_all if n_all else float("nan")
    out["methods"] = {m: _method_stats(hrs, sel, m) for m in METHODS}
    hold, pers = out["methods"]["hold"], out["methods"]["persistence"]
    out["skill_mae_vs_persistence"] = (1.0 - hold["mae"] / pers["mae"]) if pers["mae"] and pers["mae"] > 0 else float("nan")
    out["skill_rmse_vs_persistence"] = (1.0 - hold["rmse"] / pers["rmse"]) if pers["rmse"] and pers["rmse"] > 0 else float("nan")
    return out


def forecast_summary(results: Sequence[ProfileForecast], cfg: ForecastConfig) -> dict[str, Any]:
    """Content of ``forecast_metrics.json``: config + pooled blocks per horizon and subset."""
    hz: dict[str, Any] = {}
    for n in cfg.horizons:
        hrs = [r.horizons[int(n)] for r in results]
        hz[str(int(n))] = {"horizon_samples": int(n), "horizon_s": n * cfg.ts_s,
                           "subsets": {s: _block(hrs, s) for s in subsets(cfg)}}
    return {"config": cfg.to_dict(), "profiles": [int(r.pid) for r in results],
            "splits": sorted({r.split for r in results}),
            "n_samples": int(sum(r.length for r in results)), "horizons": hz,
            "decomposition": "e_hold = hold_gap + e_nowcast(t+N) (exact per origin)"}


def forecast_rows(results: Sequence[ProfileForecast], cfg: ForecastConfig) -> list[dict[str, Any]]:
    """Long-format rows of ``forecast_per_horizon.csv`` (per profile and ``profile_id = 'pooled'``)."""
    rows: list[dict[str, Any]] = []
    groups: list[tuple[Any, str, Sequence[ProfileForecast]]] = [(r.pid, r.split, [r]) for r in results]
    groups.append(("pooled", "+".join(sorted({r.split for r in results})), list(results)))
    for pid, split, rs in groups:
        for n in cfg.horizons:
            hrs = [r.horizons[int(n)] for r in rs]
            for s in subsets(cfg):
                blk = _block(hrs, s)
                for m in METHODS:
                    ms = blk["methods"][m]
                    rows.append({"profile_id": pid, "split": split, "horizon_samples": int(n),
                                 "horizon_s": n * cfg.ts_s, "subset": s, "method": m,
                                 "share_of_all": blk["share_of_all"],
                                 **{k: v for k, v in ms.items() if k not in STATUS_KEYS},
                                 "skill_mae_vs_persistence": blk["skill_mae_vs_persistence"] if m == "hold" else "",
                                 **{k: ms[k] for k in STATUS_KEYS}})
    return rows


def _quantiles(x: np.ndarray, qs: Sequence[float] = RHO_QUANTILES) -> dict[str, float]:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    return {f"p{int(round(100 * q)):02d}": (float(np.quantile(x, q)) if x.size else float("nan")) for q in qs}


def _headroom_block(es: Sequence[HeadroomEntry], p1_eps: float) -> dict[str, Any]:
    cat = lambda name: np.concatenate([getattr(e, name) for e in es]) if es else np.zeros(0)  # noqa: E731
    p1, rho2, rho, feas = cat("p1"), cat("rho2"), cat("rho"), cat("feasible").astype(bool)
    i_act, i_alw, ident = cat("i_s_a"), cat("i_allowed_a"), cat("identity_err")
    y_hold, y_true = cat("y_hold"), cat("y_true")
    t_lim = es[0].t_lim if es else float("nan")
    pos = p1 > p1_eps
    feas_pos = pos & feas
    n_pos = int(pos.sum())
    blk: dict[str, Any] = {
        "n_origins": int(p1.size), "n_p1_positive": n_pos,
        "share_p1_positive": n_pos / p1.size if p1.size else float("nan"),
        "share_feasible": float(np.mean(feas[pos])) if n_pos else float("nan"),
        "share_derate": float(np.mean(rho2[pos] < 1.0)) if n_pos else float("nan"),
        "identity_max_abs_err_k": float(np.nanmax(ident)) if np.isfinite(ident).any() else float("nan"),
        "rho_quantiles": _quantiles(rho[feas_pos]),
        "rho_quantiles_note": "current scale sqrt(rho2) over origins with P_1 > eps and feasible",
    }
    if np.isfinite(i_alw).any():
        blk["i_allowed_a_quantiles"] = _quantiles(i_alw)
        blk["i_margin_a_quantiles"] = _quantiles((i_alw - i_act)[pos])
        blk["share_i_actual_gt_allowed"] = float(np.mean(i_act[pos] > i_alw[pos])) if n_pos else float("nan")
    bins = []
    for lo, hi in zip(CURRENT_BINS_A[:-1], CURRENT_BINS_A[1:]):
        sel = pos & (i_act >= lo) & (i_act < hi)
        bins.append({"i_lo_a": lo, "i_hi_a": hi if math.isfinite(hi) else None, "n": int(sel.sum()),
                     "rho_median": float(np.median(rho[sel & feas])) if (sel & feas).any() else float("nan"),
                     "share_derate": float(np.mean(rho2[sel] < 1.0)) if sel.any() else float("nan")})
    blk["by_current_bin"] = bins
    ok = np.isfinite(y_true)
    pe, te = y_hold[ok] > t_lim, y_true[ok] > t_lim
    tp, fp = int(np.sum(pe & te)), int(np.sum(pe & ~te))
    fn, tn = int(np.sum(~pe & te)), int(np.sum(~pe & ~te))
    blk["exceedance"] = {"n": int(ok.sum()), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                         "precision": tp / (tp + fp) if tp + fp else float("nan"),
                         "recall": tp / (tp + fn) if tp + fn else float("nan")}
    n_bad = _headroom_invalid(y_hold, rho2, ident, pos)
    if n_bad:
        _nan_headroom(blk)
    blk["status"] = STATUS_INVALID_PRED if n_bad else STATUS_OK
    blk["n_invalid_pred"] = n_bad
    return blk


def _headroom_invalid(y_hold: np.ndarray, rho2: np.ndarray, ident: np.ndarray, pos: np.ndarray) -> int:
    """Origins with a non-finite model output of the headroom check (hold forecast; rho^2 / identity where P_1 > eps)."""
    bad = ~np.isfinite(y_hold) | (pos & (~np.isfinite(rho2) | ~np.isfinite(ident)))
    return int(bad.sum())


def _nan_headroom(blk: dict[str, Any]) -> None:
    """A headroom block with failed origins: every summary value NaN (module docstring), counts over finite origins."""
    nan = float("nan")
    for k in ("share_feasible", "share_derate", "identity_max_abs_err_k", "share_i_actual_gt_allowed"):
        if k in blk:
            blk[k] = nan
    for k in ("rho_quantiles", "i_allowed_a_quantiles", "i_margin_a_quantiles"):
        if k in blk:
            blk[k] = {q: nan for q in blk[k]}
    for b in blk["by_current_bin"]:
        b["rho_median"], b["share_derate"] = nan, nan
    blk["exceedance"]["precision"] = nan
    blk["exceedance"]["recall"] = nan


def headroom_summary(results: Sequence[ProfileForecast], cfg: ForecastConfig) -> dict[str, Any]:
    """Content of ``headroom_summary.json`` (pooled per horizon x T_lim, plus per-profile identity)."""
    errors = {str(r.pid): r.headroom_error for r in results if r.headroom_error}
    entries, per_profile = [], []
    for n in (cfg.headroom_horizons or cfg.horizons):
        for t_lim in cfg.t_lims:
            es = [e for r in results for e in r.headroom if e.horizon == int(n) and e.t_lim == float(t_lim)]
            if not es:
                continue
            entries.append({"horizon_samples": int(n), "horizon_s": n * cfg.ts_s, "t_lim": float(t_lim),
                            **_headroom_block(es, cfg.p1_eps)})
            for r in results:
                for e in r.headroom:
                    if e.horizon == int(n) and e.t_lim == float(t_lim):
                        pos = e.p1 > cfg.p1_eps
                        n_bad = _headroom_invalid(e.y_hold, e.rho2, e.identity_err, pos)
                        per_profile.append({
                            "profile_id": int(r.pid), "horizon_samples": int(n), "t_lim": float(t_lim),
                            "identity_max_abs_err_k": float(np.nanmax(e.identity_err)) if pos.any() and not n_bad
                            else float("nan"),
                            "share_derate": float(np.mean(e.rho2[pos] < 1.0)) if pos.any() and not n_bad
                            else float("nan"),
                            "status": STATUS_INVALID_PRED if n_bad else STATUS_OK, "n_invalid_pred": n_bad})
    return {"counterfactual": COUNTERFACTUAL_NOTE, "t_lims": [float(t) for t in cfg.t_lims],
            "horizons": [int(n) for n in (cfg.headroom_horizons or cfg.horizons)], "correction": cfg.correction,
            "p1_eps": cfg.p1_eps, "entries": entries, "per_profile": per_profile, "errors": errors}


# ----------------------------------------------------------------------------------------------
# top level
# ----------------------------------------------------------------------------------------------
@dataclass
class ForecastEvaluation:
    """Result of ``evaluate_forecast``."""

    config: ForecastConfig
    profiles: list[ProfileForecast]
    summary: dict[str, Any]
    rows: list[dict[str, Any]]
    headroom: dict[str, Any]


def evaluate_forecast(model: Any, inputs: Sequence[ForecastInputs], cfg: ForecastConfig = ForecastConfig(),
                      init: Any = None) -> ForecastEvaluation:
    """``forecast_profile`` for every profile, then the pooled summary, CSV rows and headroom summary."""
    m, dtype = prepare_model(model, cfg.float64)
    results = [forecast_profile(m, inp, cfg, init, dtype) for inp in inputs]
    return ForecastEvaluation(cfg, results, forecast_summary(results, cfg), forecast_rows(results, cfg),
                              headroom_summary(results, cfg))


def evaluate_forecast_fold(
    model: Any,
    fold: Fold,
    profiles: Mapping[int, np.ndarray],
    stats: ScalingStats,
    splits: Sequence[str] = ("test",),
    cfg: ForecastConfig = ForecastConfig(),
    deglitch_mode: str = "none",
    init: Any = None,
) -> ForecastEvaluation:
    """Forecast evaluation on the given splits of ``fold`` from the step-0 cache (``load_profiles``)
    and the fold's scaling stats (``load_stats(stats_<fold>.json)``)."""
    inputs = [forecast_inputs_from_raw(profiles[int(p)], int(p), stats, s, deglitch_mode)
              for s in splits for p in getattr(fold, s)]
    return evaluate_forecast(model, inputs, cfg, init)


def write_forecast_run(run: Any, ev: ForecastEvaluation, meta: Mapping[str, Any] | None = None) -> Path:
    """Write ``forecast_metrics.json``, ``forecast_per_horizon.csv`` and ``headroom_summary.json`` into a
    run folder (``thermal.train.logging.RunDir`` or a path)."""
    p = _run_path(run)
    (p / "forecast_metrics.json").write_text(json.dumps(_jsonable({**(meta or {}), **ev.summary}), indent=1) + "\n",
                                             encoding="utf-8")
    write_csv(p / "forecast_per_horizon.csv", ev.rows)
    (p / "headroom_summary.json").write_text(json.dumps(_jsonable({**(meta or {}), **ev.headroom}), indent=1) + "\n",
                                             encoding="utf-8")
    return p


# ----------------------------------------------------------------------------------------------
# markdown
# ----------------------------------------------------------------------------------------------
def _hlabel(h: Mapping[str, Any]) -> str:
    s = float(h["horizon_s"])
    return f"{s:g} s" if s < 60 else f"{s / 60:g} min"


def forecast_table(summary: Mapping[str, Any], subset: str = "all", nd: int = 2) -> str:
    """Markdown: one row per horizon -- n, share held, MAE / L-inf of hold, persistence, nowcast-fed, hold gap,
    hold max under-prediction and skill vs persistence (``forecast_summary`` / forecast_metrics.json)."""
    header = ["horizon", "n", "share of all", "MAE hold", "MAE persist.", "MAE nowcast", "MAE gap",
              "RMSE hold", "L∞ hold", "L∞ persist.", "L∞ nowcast", "max under hold", "skill MAE"]
    rows = []
    for h in summary["horizons"].values():
        b = h["subsets"].get(subset)
        if b is None:
            continue
        m = b["methods"]
        rows.append([_hlabel(h), str(b["n"]), fmt(b["share_of_all"], 2), fmt(m["hold"]["mae"], nd),
                     fmt(m["persistence"]["mae"], nd), fmt(m["nowcast"]["mae"], nd), fmt(m["hold_gap"]["mae"], nd),
                     fmt(m["hold"]["rmse"], nd), fmt(m["hold"]["linf"], nd), fmt(m["persistence"]["linf"], nd),
                     fmt(m["nowcast"]["linf"], nd), fmt(m["hold"]["max_under"], nd),
                     fmt(b["skill_mae_vs_persistence"], 2)])
    return markdown_table(header, rows)


def headroom_table(summary: Mapping[str, Any], nd: int = 2) -> str:
    """Markdown: one row per (T_lim, horizon) of ``headroom_summary``."""
    header = ["T_lim [°C]", "horizon", "origins", "identity err [K]", "feasible", "derate (ρ<1)",
              "ρ p05 / p50 / p95", "i_allowed p50 [A]", "exceed TP/FP/FN"]
    rows = []
    for e in summary["entries"]:
        q = e["rho_quantiles"]
        ia = e.get("i_allowed_a_quantiles", {}).get("p50", float("nan"))
        x = e["exceedance"]
        rows.append([fmt(e["t_lim"], 1), _hlabel(e), str(e["n_origins"]), f"{e['identity_max_abs_err_k']:.1e}"
                     if math.isfinite(e["identity_max_abs_err_k"]) else "-", fmt(e["share_feasible"], 2),
                     fmt(e["share_derate"], 2), f"{fmt(q['p05'], 2)} / {fmt(q['p50'], 2)} / {fmt(q['p95'], 2)}",
                     fmt(ia, 0), f"{x['tp']}/{x['fp']}/{x['fn']}"])
    return markdown_table(header, rows)
