"""Numpy reference implementation of the model input features -- the contract for the M55 C code.

Everything here is pure numpy, vectorised over channels, and free of global state. Units: voltages in
V, currents in A, speed n in rpm, temperatures in deg C, Ts = 0.5 s.

(a) Derived channels (``derived_channels``)::

    i_s       = sqrt(i_d^2 + i_q^2)                    current magnitude          [A]
    u_s       = sqrt(u_d^2 + u_q^2)                    voltage magnitude          [V]
    i_s2      = i_s^2                                  copper-loss proxy          [A^2]
    u_s2      = u_s^2                                  iron-loss proxy            [V^2]
    abs_n     = |n|                                                               [rpm]
    n2        = n^2                                    friction / windage proxy   [rpm^2]
    abs_n_u_s = |n| * u_s                              iron-loss proxy            [rpm V]
    p_el      = 1.5 (u_d i_d + u_q i_q)                electrical input power     [W]
    psi_q     = u_q w / (w^2 + w0^2)                   back-EMF / flux proxy      [V s/rad]
    psi_d     = u_d w / (w^2 + w0^2)                                              [V s/rad]

with w = 2 pi n / 60 (mechanical rad/s) and w0 = 2 pi n0 / 60, n0 = 300 rpm by default. psi -> u / w
for |w| >> w0 and -> 0 smoothly at standstill (no division by zero).

(b) Fixed max-abs scaling (``compute_scaling``, ``scale``, ``unscale``)::

    x_tilde_c = x_c / s_c,   s_c = headroom * max_{t, p in TRAIN} |x_c(t)|   (s_c = 1 if the max is 0)

The constants are computed per fold from that fold's training profiles only and stored in
``data/processed/stats_<fold>.json``. Training data map into [-1, 1]; held-out data may exceed it.

(c) One-pole (first-order IIR, exact zero-order-hold discretisation of tau dy/dt = -y + x)::

    a = exp(-Ts / tau),   k = 1 - a = -expm1(-Ts / tau)
    y_t = y_{t-1} + k (x_t - y_{t-1})          for t = 0 .. T-1
    y_{-1} = x_0 ('first'), 0 ('zero') or a given value

and its closed form for an input held constant at x over N steps::

    y_{t+N} = a^N y_t + (1 - a^N) x

C-contract note: compute k with expm1 (or precompute it in double): forming 1 - a in fp32 loses ~3
significant digits for tau of tens of minutes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from thermal.data.load import COLUMNS, TARGET_COLUMNS

DEFAULT_OMEGA0_RPM: float = 300.0
DEFAULT_TS_S: float = 0.5

DERIVED_NAMES: tuple[str, ...] = (
    "i_s", "u_s", "i_s2", "u_s2", "abs_n", "n2", "abs_n_u_s", "p_el", "psi_q", "psi_d",
)
RAW_INPUT_NAMES: tuple[str, ...] = ("u_d", "u_q", "i_d", "i_q", "motor_speed", "coolant", "ambient")
#: Every channel a feature vector may be built from (raw inputs + derived).
ALL_FEATURE_NAMES: tuple[str, ...] = RAW_INPUT_NAMES + DERIVED_NAMES
#: The 14-dim model input phi (order is part of the contract).
PHI_NAMES: tuple[str, ...] = (
    "i_d", "i_q", "u_d", "u_q", "motor_speed", "i_s2", "u_s2", "n2", "abs_n_u_s", "p_el",
    "psi_q", "psi_d", "coolant", "ambient",
)
#: Pole-scheduling subset.
SCHED_NAMES: tuple[str, ...] = ("abs_n", "n2", "coolant")


# ----------------------------------------------------------------------------------------------
# (a) derived channels
# ----------------------------------------------------------------------------------------------
def rpm_to_rad_s(n_rpm: np.ndarray | float) -> np.ndarray:
    """Mechanical angular speed w = 2 pi n / 60 [rad/s] (keeps the input float dtype)."""
    return 2.0 * np.pi * np.asarray(n_rpm) / 60.0


def flux_proxy(u: np.ndarray, n_rpm: np.ndarray, omega0_rpm: float = DEFAULT_OMEGA0_RPM) -> np.ndarray:
    """psi = u w / (w^2 + w0^2), w = 2 pi n / 60, w0 = 2 pi omega0_rpm / 60."""
    w = rpm_to_rad_s(n_rpm)
    w0 = 2.0 * np.pi * omega0_rpm / 60.0
    return np.asarray(u) * w / (w * w + w0 * w0)


def derived_channels(
    u_d: np.ndarray,
    u_q: np.ndarray,
    i_d: np.ndarray,
    i_q: np.ndarray,
    n_rpm: np.ndarray,
    omega0_rpm: float = DEFAULT_OMEGA0_RPM,
) -> dict[str, np.ndarray]:
    """Return every derived channel of ``DERIVED_NAMES`` (equations in the module docstring).

    Inputs are broadcastable arrays; the computation dtype is that of the inputs (pass float64 for the
    reference, float32 to emulate the MCU).
    """
    i_s2 = i_d * i_d + i_q * i_q
    u_s2 = u_d * u_d + u_q * u_q
    u_s = np.sqrt(u_s2)
    abs_n = np.abs(n_rpm)
    return {
        "i_s": np.sqrt(i_s2),
        "u_s": u_s,
        "i_s2": i_s2,
        "u_s2": u_s2,
        "abs_n": abs_n,
        "n2": n_rpm * n_rpm,
        "abs_n_u_s": abs_n * u_s,
        "p_el": 1.5 * (u_d * i_d + u_q * i_q),
        "psi_q": flux_proxy(u_q, n_rpm, omega0_rpm),
        "psi_d": flux_proxy(u_d, n_rpm, omega0_rpm),
    }


def feature_matrix(
    raw: np.ndarray,
    names: Sequence[str] = PHI_NAMES,
    columns: Sequence[str] = COLUMNS,
    omega0_rpm: float = DEFAULT_OMEGA0_RPM,
    dtype: np.dtype | type = np.float64,
) -> np.ndarray:
    """Build the [T, len(names)] feature matrix (unscaled) from a cached profile array [T, C].

    ``names`` may mix raw columns and ``DERIVED_NAMES``; the computation runs in ``dtype``.
    """
    col = {c: i for i, c in enumerate(columns)}
    x = np.asarray(raw, dtype=dtype)
    need_derived = any(n in DERIVED_NAMES for n in names)
    der = (
        derived_channels(
            x[:, col["u_d"]], x[:, col["u_q"]], x[:, col["i_d"]], x[:, col["i_q"]],
            x[:, col["motor_speed"]], omega0_rpm,
        )
        if need_derived
        else {}
    )
    out = np.empty((x.shape[0], len(names)), dtype=dtype)
    for j, name in enumerate(names):
        if name in der:
            out[:, j] = der[name]
        elif name in col:
            out[:, j] = x[:, col[name]]
        else:
            raise KeyError(f"unknown feature {name!r}")
    return out


# ----------------------------------------------------------------------------------------------
# (b) fixed max-abs scaling
# ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ScalingStats:
    """Per-fold max-abs scale constants (feature channels) plus target statistics (train profiles)."""

    fold: str
    names: tuple[str, ...]
    scale: np.ndarray            # s_c used for x_tilde = x / s_c
    maxabs: np.ndarray           # raw max |x_c| over the training profiles
    headroom: float
    omega0_rpm: float
    train_ids: tuple[int, ...]
    targets: dict[str, dict[str, float]] = field(default_factory=dict)

    def index(self, names: Iterable[str]) -> np.ndarray:
        """Column indices of ``names`` inside ``self.names``."""
        pos = {n: i for i, n in enumerate(self.names)}
        return np.array([pos[n] for n in names], dtype=np.int64)

    def scale_for(self, names: Iterable[str]) -> np.ndarray:
        """Scale vector for the given feature names (e.g. ``PHI_NAMES``)."""
        return self.scale[self.index(names)]

    def to_json(self) -> dict:
        """JSON-serialisable representation (floats kept at full float64 repr)."""
        return {
            "fold": self.fold,
            "method": "maxabs",
            "equation": "x_tilde = x / scale, scale = headroom * max_train |x| (1 if max is 0)",
            "headroom": self.headroom,
            "omega0_rpm": self.omega0_rpm,
            "train_ids": list(self.train_ids),
            "names": list(self.names),
            "scale": {n: float(s) for n, s in zip(self.names, self.scale)},
            "maxabs": {n: float(m) for n, m in zip(self.names, self.maxabs)},
            "targets": self.targets,
        }

    @staticmethod
    def from_json(d: Mapping) -> "ScalingStats":
        """Inverse of ``to_json``."""
        names = tuple(d["names"])
        return ScalingStats(
            fold=d["fold"],
            names=names,
            scale=np.array([d["scale"][n] for n in names], dtype=np.float64),
            maxabs=np.array([d["maxabs"][n] for n in names], dtype=np.float64),
            headroom=float(d["headroom"]),
            omega0_rpm=float(d["omega0_rpm"]),
            train_ids=tuple(int(i) for i in d["train_ids"]),
            targets={k: dict(v) for k, v in d.get("targets", {}).items()},
        )


def compute_scaling(
    profiles: Mapping[int, np.ndarray],
    train_ids: Iterable[int],
    fold: str,
    names: Sequence[str] = ALL_FEATURE_NAMES,
    headroom: float = 1.0,
    omega0_rpm: float = DEFAULT_OMEGA0_RPM,
    columns: Sequence[str] = COLUMNS,
) -> ScalingStats:
    """Max-abs scale constants over the TRAINING profiles of one fold (+ target mean/std/min/max)."""
    ids = tuple(sorted(int(i) for i in train_ids))
    maxabs = np.zeros(len(names), dtype=np.float64)
    for pid in ids:
        f = feature_matrix(profiles[pid], names, columns, omega0_rpm)
        maxabs = np.maximum(maxabs, np.abs(f).max(axis=0))
    scale = np.where(maxabs > 0.0, headroom * maxabs, 1.0)
    col = {c: i for i, c in enumerate(columns)}
    y = {t: np.concatenate([profiles[pid][:, col[t]].astype(np.float64) for pid in ids]) for t in TARGET_COLUMNS}
    targets = {
        t: {"mean": float(v.mean()), "std": float(v.std()), "min": float(v.min()), "max": float(v.max())}
        for t, v in y.items()
    }
    return ScalingStats(fold, tuple(names), scale, maxabs, float(headroom), float(omega0_rpm), ids, targets)


def scale(x: np.ndarray, stats: ScalingStats, names: Sequence[str] | None = None) -> np.ndarray:
    """x_tilde = x / s (last axis = channels in the order of ``names``, default ``stats.names``)."""
    s = stats.scale if names is None else stats.scale_for(names)
    return np.asarray(x) / s


def unscale(x_tilde: np.ndarray, stats: ScalingStats, names: Sequence[str] | None = None) -> np.ndarray:
    """Inverse of ``scale``: x = x_tilde * s."""
    s = stats.scale if names is None else stats.scale_for(names)
    return np.asarray(x_tilde) * s


def save_stats(stats: ScalingStats, path: Path | str) -> None:
    """Write ``stats_<fold>.json``."""
    Path(path).write_text(json.dumps(stats.to_json(), indent=1) + "\n", encoding="utf-8")


def load_stats(path: Path | str) -> ScalingStats:
    """Read ``stats_<fold>.json``."""
    return ScalingStats.from_json(json.loads(Path(path).read_text(encoding="utf-8")))


# ----------------------------------------------------------------------------------------------
# (c) one-pole filter
# ----------------------------------------------------------------------------------------------
def onepole_coeffs(tau_s: np.ndarray | float, ts: float = DEFAULT_TS_S) -> tuple[np.ndarray, np.ndarray]:
    """Return (a, k) with a = exp(-Ts/tau) and k = 1 - a computed as -expm1(-Ts/tau) (float64)."""
    tau = np.asarray(tau_s, dtype=np.float64)
    if np.any(tau <= 0):
        raise ValueError("tau_s must be > 0")
    r = -ts / tau
    return np.exp(r), -np.expm1(r)


def onepole(
    x: np.ndarray,
    tau_s: np.ndarray | float,
    ts: float = DEFAULT_TS_S,
    init: str | float | np.ndarray = "first",
    dtype: np.dtype | type | None = None,
) -> np.ndarray:
    """First-order IIR low-pass, y_t = y_{t-1} + (1 - a)(x_t - y_{t-1}), a = exp(-Ts/tau).

    Parameters
    ----------
    x : array [T] or [T, C]; time is axis 0, channels are processed in one vectorised step.
    tau_s : scalar or [C] time constants in seconds (> 0).
    ts : sample time in seconds.
    init : y_{-1}: ``'first'`` (= x_0, so y_0 = x_0), ``'zero'``, or a scalar / [C] array.
    dtype : computation/output dtype (default: float64 for integer/float64 input, float32 for float32
        input). float32 emulates the MCU state update with k precomputed in double.
    """
    xa = np.asarray(x)
    dt = np.dtype(dtype) if dtype is not None else (xa.dtype if xa.dtype == np.float32 else np.dtype(np.float64))
    x2 = xa.reshape(xa.shape[0], -1).astype(dt, copy=False)
    n_ch = x2.shape[1]
    _, k = onepole_coeffs(np.broadcast_to(np.asarray(tau_s, dtype=np.float64), (n_ch,)), ts)
    k = k.astype(dt)
    if isinstance(init, str):
        if init == "first":
            y = x2[0].copy()
        elif init == "zero":
            y = np.zeros(n_ch, dtype=dt)
        else:
            raise ValueError(f"unknown init {init!r}")
    else:
        y = np.broadcast_to(np.asarray(init, dtype=dt), (n_ch,)).copy()
    out = np.empty_like(x2)
    for t in range(x2.shape[0]):
        y += k * (x2[t] - y)
        out[t] = y
    return out.reshape(xa.shape)


def onepole_hold(
    y0: np.ndarray | float,
    x_hold: np.ndarray | float,
    tau_s: np.ndarray | float,
    n_steps: np.ndarray | int,
    ts: float = DEFAULT_TS_S,
) -> np.ndarray:
    """Exact N-step one-pole response to an input held constant: y_N = a^N y0 + (1 - a^N) x_hold.

    All arguments broadcast (e.g. [C] states and time constants against a scalar or [H, 1] horizon).
    Uses a^N = exp(-N Ts / tau) and 1 - a^N = -expm1(-N Ts / tau) for accuracy at long tau.
    """
    tau = np.asarray(tau_s, dtype=np.float64)
    r = -np.asarray(n_steps, dtype=np.float64) * ts / tau
    return np.exp(r) * np.asarray(y0, dtype=np.float64) - np.expm1(r) * np.asarray(x_hold, dtype=np.float64)


# ----------------------------------------------------------------------------------------------
# (d) de-glitch of the boundary temperatures (coolant, ambient) -- step-1 addition, C contract
# ----------------------------------------------------------------------------------------------
DEGLITCH_MODES: tuple[str, ...] = ("none", "median5", "slew", "median5+slew")
#: Window-neutral aliases ("median5" keeps its name for the brief/configs but uses ``window``).
DEGLITCH_ALIASES: dict[str, str] = {"median": "median5", "median+slew": "median5+slew"}
DEGLITCH_CHANNELS: tuple[str, ...] = ("coolant", "ambient")


def causal_median(x: np.ndarray, window: int = 5) -> np.ndarray:
    """Trailing running median y_t = median(x_{t-w+1}, ..., x_t) with x_{t<0} := x_0 (no look-ahead).

    C contract: a ring buffer of ``window`` samples pre-filled with the first sample; output = median of
    the buffer after inserting x_t (odd ``window`` -> the middle element of the sorted buffer).
    """
    if window < 1 or window % 2 == 0:
        raise ValueError("window must be odd and >= 1")
    xa = np.asarray(x, dtype=np.float64)
    x2 = xa.reshape(xa.shape[0], -1)
    if window == 1 or x2.shape[0] == 0:
        return x2.reshape(xa.shape).copy()
    pad = np.concatenate([np.repeat(x2[:1], window - 1, axis=0), x2], axis=0)
    win = np.lib.stride_tricks.sliding_window_view(pad, window, axis=0)  # [T, C, w]
    return np.median(win, axis=-1).reshape(xa.shape)


def slew_limit(x: np.ndarray, max_step_k: float = 1.0) -> np.ndarray:
    """Rate limiter y_t = y_{t-1} + clip(x_t - y_{t-1}, -m, m), y_{-1} = x_0 (so y_0 = x_0), m = max_step_k.

    C contract: one float state per channel, ``d = x - y; if (d > m) d = m; else if (d < -m) d = -m; y += d``.
    """
    if max_step_k <= 0:
        raise ValueError("max_step_k must be > 0")
    xa = np.asarray(x, dtype=np.float64)
    x2 = xa.reshape(xa.shape[0], -1)
    out = np.empty_like(x2)
    m = float(max_step_k)
    for c in range(x2.shape[1]):
        col = x2[:, c].tolist()
        y = col[0] if col else 0.0
        res = [0.0] * len(col)
        for t, v in enumerate(col):
            d = v - y
            if d > m:
                d = m
            elif d < -m:
                d = -m
            y += d
            res[t] = y
        out[:, c] = res
    return out.reshape(xa.shape)


def deglitch(
    x: np.ndarray, mode: str = "median5", max_step_k: float = 1.0, window: int = 5
) -> np.ndarray:
    """Causal de-glitch of slowly varying boundary temperatures (coolant, ambient).

    Modes (time = axis 0, channels vectorised, float64 output):

    * ``none``          identity (copy)
    * ``median5``       trailing median of ``window`` (default 5) samples, ``causal_median``
    * ``slew``          rate limiter at ``max_step_k`` K per sample (default 1 K / 0.5 s), ``slew_limit``
    * ``median5+slew``  median first, then the rate limiter
    * ``median`` / ``median+slew``: aliases of the two median modes (the window is always ``window``)

    Both stages are causal (no look-ahead) so the numpy reference equals the M55 implementation. The
    audit's acquisition dips last ~4 s (coolant median 8 samples, ambient 5): a 5-sample median removes
    only dips of <= 2 samples; the rate limiter bounds the excursion of longer dips to ~m * duration.
    """
    mode = DEGLITCH_ALIASES.get(mode, mode)
    if mode == "none":
        return np.array(x, dtype=np.float64, copy=True)
    if mode == "median5":
        return causal_median(x, window)
    if mode == "slew":
        return slew_limit(x, max_step_k)
    if mode == "median5+slew":
        return slew_limit(causal_median(x, window), max_step_k)
    raise ValueError(f"unknown deglitch mode {mode!r}; expected one of {DEGLITCH_MODES}")


def deglitch_profile(
    raw: np.ndarray,
    mode: str = "median5",
    max_step_k: float = 1.0,
    window: int = 5,
    channels: Sequence[str] = DEGLITCH_CHANNELS,
    columns: Sequence[str] = COLUMNS,
) -> np.ndarray:
    """Copy of a cached profile array [T, C] with ``channels`` (default coolant, ambient) de-glitched.

    Targets and every other column are untouched; the dtype of ``raw`` is kept.
    """
    out = np.array(raw, copy=True)
    if mode == "none":
        return out
    idx = [list(columns).index(c) for c in channels]
    out[:, idx] = deglitch(raw[:, idx], mode, max_step_k, window).astype(out.dtype)
    return out


# ----------------------------------------------------------------------------------------------
# (e) fixed physical scaling limits (int8 export) -- step-1 addition
# ----------------------------------------------------------------------------------------------
#: Physical limits above every observed value (audit §9.2 / step-0 summary §5.6).
PHYSICAL_LIMITS: dict[str, float] = {
    "u_v": 135.0,          # |u_d|, |u_q|, u_s                  [V]
    "i_dq_a": 320.0,       # |i_d|, |i_q|                       [A]
    "i_s_a": 370.0,        # i_s                                [A]
    "n_rpm": 6500.0,       # |n|                                [rpm]
    "coolant_c": 120.0,    # |T_c|                              [deg C]
    "ambient_c": 50.0,     # |T_a|                              [deg C]
}


def physical_limit_for(name: str, limits: Mapping[str, float] = PHYSICAL_LIMITS,
                       omega0_rpm: float = DEFAULT_OMEGA0_RPM) -> float:
    """Scale constant of one channel from the physical limits (derived channels as products)::

        u_d, u_q, u_s -> U;   i_d, i_q -> I_dq;   i_s -> I_s;   motor_speed, abs_n -> N
        coolant -> T_c,max;   ambient -> T_a,max
        i_s2 -> I_s^2;   u_s2 -> U^2;   n2 -> N^2;   abs_n_u_s -> N U;   i_s2_abs_n -> I_s^2 N
        p_el -> 1.5 U I_s          (|u_d i_d + u_q i_q| <= u_s i_s, Cauchy-Schwarz)
        psi_q, psi_d -> U / (2 w0)  (max over w of w / (w^2 + w0^2) is 1 / (2 w0) at w = w0)
    """
    U, Idq, Is, N = limits["u_v"], limits["i_dq_a"], limits["i_s_a"], limits["n_rpm"]
    w0 = 2.0 * np.pi * omega0_rpm / 60.0
    table = {
        "u_d": U, "u_q": U, "u_s": U, "i_d": Idq, "i_q": Idq, "i_s": Is, "motor_speed": N, "abs_n": N,
        "coolant": limits["coolant_c"], "ambient": limits["ambient_c"],
        "i_s2": Is * Is, "u_s2": U * U, "n2": N * N, "abs_n_u_s": N * U, "i_s2_abs_n": Is * Is * N,
        "p_el": 1.5 * U * Is, "psi_q": U / (2.0 * w0), "psi_d": U / (2.0 * w0),
    }
    if name not in table:
        raise KeyError(f"no physical limit for channel {name!r}")
    return float(table[name])


def physical_scaling_stats(
    limits: Mapping[str, float] | None = None,
    names: Sequence[str] = ALL_FEATURE_NAMES,
    omega0_rpm: float = DEFAULT_OMEGA0_RPM,
    targets: Mapping[str, Mapping[str, float]] | None = None,
) -> ScalingStats:
    """Fold-independent ``ScalingStats`` from fixed physical limits (for the int8 export).

    ``scale`` and ``maxabs`` both hold the physical limit (no data involved, ``train_ids`` empty,
    ``fold = "physical"``); ``targets`` may carry target statistics copied from a fold's stats. Keep the
    per-fold max-abs stats (``compute_scaling``) as the default for float work.
    """
    lim = dict(PHYSICAL_LIMITS if limits is None else limits)
    s = np.array([physical_limit_for(n, lim, omega0_rpm) for n in names], dtype=np.float64)
    return ScalingStats("physical", tuple(names), s, s.copy(), 1.0, float(omega0_rpm), (),
                        {k: dict(v) for k, v in (targets or {}).items()})
