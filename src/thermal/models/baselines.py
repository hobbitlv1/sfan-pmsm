"""Closed-form anchor models of step 1 (the specification step 1, §12.11) and their feature builders.

Trained anchors live in ``thermal.models.ewma_tcn`` (EWMA-TCN) and ``thermal.models.tnn_ref`` (TNN port);
the closed-form ridge solver in ``thermal.models.ridge``.

(a) **Ridge Foster spine** (``foster_features`` + ``RidgeAnchor``, target = rise over coolant)::

    loss channels  P = [i_s^2, |n|, n^2, |n| u_s, i_s^2 |n|, P_el, i_d, u_s^2]   (scaled by physical limits)
    Hammerstein:   z_{c,k} = OnePole_{tau_k}(P_c)                       (filter the losses)
    Wiener:        z_{c,k} = P_c(OnePole_{tau_k}(i_d, i_q, u_d, u_q, n))  (filter raw signals, then square /
                                                                        multiply -- EWMA-feature ordering)
    boundary:      OnePole_{tau_k}(T_c) - T_c(t),  OnePole_{tau_k}(T_a) - T_c(t)
    tau grid:      {15 s, 40 s, 2, 5, 12, 25, 50, 100 min};   one-pole init 'first' (y_{-1} = x_0)
    model:         yhat_o(t) = T_c(t) + b_o + sum_j w_{o,j} z_j(t)  for o in (pm, sw, st, sy)

    -> 8 x 8 + 2 x 8 = 80 features, 4 x 81 = 324 parameters. The coolant enters the output directly with
    gain 1 (unit DC gain from the boundary) -- so acquisition dips of T_c reach the prediction unless
    de-glitched or compensated by the 15-s coolant feature.

(b) **EWMA-OLS** (Kirchgässner style, ``ewma_features`` + ``RidgeAnchor``, absolute target):
    raw channels + EWMA mu and EW-std sigma (pandas ``ewm(span=s, adjust=True)``, i.e. eq. (2) of the TPEL
    2021 paper with w_i = (1 - alpha)^i, alpha = 2 / (s + 1)) at spans s in {840, 1320, 3360, 6360}
    samples, restarted on every profile; the first sigma sample (undefined) is set to 0.
    ``ewma63``: the 7 inputs -> 7 x (1 + 2 x 4) = 63 features. ``ewma108``: 12 channels (7 inputs + u_s,
    i_s, S_el = u_s i_s, i_s w, S_el w) -> 108 features (the TPEL / EWMA-TCN input set).

Ridge strength: one alpha per target, chosen on the selection profile(s) (fold C: 58) by the spike-robust
L-inf after the 20-min burn-in, from ``ALPHA_GRID``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from thermal.data.features import (
    PHYSICAL_LIMITS,
    derived_channels,
    onepole_coeffs,
    physical_limit_for,
)
from thermal.data.load import COLUMNS, TARGET_COLUMNS
from thermal.eval.metrics import FAILED_STATUSES, profile_metrics, status_of
from thermal.models.ridge import RidgeSolution, StreamingRidge

TAU_GRID_S: tuple[float, ...] = (15.0, 40.0, 120.0, 300.0, 720.0, 1500.0, 3000.0, 6000.0)
LOSS_CHANNELS: tuple[str, ...] = ("i_s2", "abs_n", "n2", "abs_n_u_s", "i_s2_abs_n", "p_el", "i_d", "u_s2")
EWMA_SPANS: tuple[int, ...] = (840, 1320, 3360, 6360)
EWMA_INPUTS7: tuple[str, ...] = ("u_d", "u_q", "i_d", "i_q", "motor_speed", "coolant", "ambient")
EWMA_INPUTS12: tuple[str, ...] = EWMA_INPUTS7 + ("u_s", "i_s", "s_el", "i_s_w", "s_el_w")
ALPHA_GRID: tuple[float, ...] = tuple(float(a) for a in np.logspace(-9, 1, 21))
_COL = {c: i for i, c in enumerate(COLUMNS)}


# ----------------------------------------------------------------------------------------------
# fast one-pole (equals thermal.data.features.onepole; tested)
# ----------------------------------------------------------------------------------------------
def onepole_fast(x: np.ndarray, tau_s: float | Sequence[float], ts: float = 0.5,
                 init: str | float = "first") -> np.ndarray:
    """``features.onepole`` via ``scipy.signal.lfilter`` (y_t = a y_{t-1} + k x_t, zi = a y_{-1}), float64.

    ``x`` [T] or [T, C]; ``tau_s`` scalar or [C]; ``init`` 'first' | 'zero' | scalar.
    """
    xa = np.asarray(x, dtype=np.float64)
    x2 = xa.reshape(xa.shape[0], -1)
    taus = np.broadcast_to(np.asarray(tau_s, dtype=np.float64), (x2.shape[1],))
    a, k = onepole_coeffs(taus, ts)
    out = np.empty_like(x2)
    for c in range(x2.shape[1]):
        if init == "first":
            y0 = x2[0, c]
        elif init == "zero":
            y0 = 0.0
        else:
            y0 = float(init)
        out[:, c], _ = lfilter([k[c]], [1.0, -a[c]], x2[:, c], zi=[a[c] * y0])
    return out.reshape(xa.shape)


def onepole_bank(x: np.ndarray, taus: Sequence[float], ts: float = 0.5, init: str = "first") -> np.ndarray:
    """Filter every column of ``x`` [T, C] with every tau: output [T, C * K], channel-major
    (column c * K + k = channel c through tau_k)."""
    x2 = np.asarray(x, dtype=np.float64).reshape(np.shape(x)[0], -1)
    C, K = x2.shape[1], len(taus)
    rep = np.repeat(x2, K, axis=1)
    return onepole_fast(rep, np.tile(np.asarray(taus, dtype=np.float64), C), ts, init)


# ----------------------------------------------------------------------------------------------
# (a) Foster features
# ----------------------------------------------------------------------------------------------
def _loss_channels_from(u_d, u_q, i_d, i_q, n, limits: Mapping[str, float]) -> np.ndarray:
    """The 8 Hammerstein loss channels from (possibly filtered) raw signals, each / physical limit."""
    d = derived_channels(u_d, u_q, i_d, i_q, n)
    d["i_s2_abs_n"] = d["i_s2"] * d["abs_n"]
    d["i_d"] = i_d
    return np.stack([d[c] / physical_limit_for(c, limits) for c in LOSS_CHANNELS], axis=1)


def foster_feature_names(variant: str = "hammerstein", taus: Sequence[float] = TAU_GRID_S) -> list[str]:
    """Names of the columns of ``foster_features``."""
    tag = "H" if variant == "hammerstein" else "W"
    names = [f"{tag}:{c}@{t:g}s" for c in LOSS_CHANNELS for t in taus]
    names += [f"coolant@{t:g}s-Tc" for t in taus] + [f"ambient@{t:g}s-Tc" for t in taus]
    return names


def foster_features(
    raw: np.ndarray,
    variant: str = "hammerstein",
    taus: Sequence[float] = TAU_GRID_S,
    ts: float = 0.5,
    limits: Mapping[str, float] = PHYSICAL_LIMITS,
) -> np.ndarray:
    """Ridge Foster feature matrix [T, 8 K + 2 K] of one (de-glitched) cached profile (module docstring)."""
    x = np.asarray(raw, dtype=np.float64)
    sig = {c: x[:, _COL[c]] for c in ("u_d", "u_q", "i_d", "i_q", "motor_speed")}
    if variant == "hammerstein":
        P = _loss_channels_from(sig["u_d"], sig["u_q"], sig["i_d"], sig["i_q"], sig["motor_speed"], limits)
        Z = onepole_bank(P, taus, ts)                                     # [T, 8K] channel-major
    elif variant == "wiener":
        R = np.stack([sig[c] for c in ("u_d", "u_q", "i_d", "i_q", "motor_speed")], axis=1)
        F = onepole_bank(R, taus, ts)                                     # [T, 5K]
        K = len(taus)
        cols = []
        for k in range(K):
            f = [F[:, j * K + k] for j in range(5)]
            cols.append(_loss_channels_from(*f, limits))                  # [T, 8] at tau_k
        Z = np.stack(cols, axis=2).reshape(x.shape[0], -1)                # [T, 8, K] -> channel-major
    else:
        raise ValueError(f"unknown variant {variant!r} (hammerstein|wiener)")
    tc = x[:, _COL["coolant"]]
    B = onepole_bank(np.stack([tc, x[:, _COL["ambient"]]], axis=1), taus, ts) - tc[:, None]
    return np.concatenate([Z, B], axis=1)


# ----------------------------------------------------------------------------------------------
# (b) EWMA features (Kirchgässner)
# ----------------------------------------------------------------------------------------------
def ewma_channels(raw: np.ndarray, channels: Sequence[str] = EWMA_INPUTS12) -> np.ndarray:
    """Raw + TPEL-derived channels [T, len(channels)]: u_s, i_s, s_el = u_s i_s, i_s_w = i_s w,
    s_el_w = s_el w (w in rad/s)."""
    x = np.asarray(raw, dtype=np.float64)
    u_s = np.hypot(x[:, _COL["u_d"]], x[:, _COL["u_q"]])
    i_s = np.hypot(x[:, _COL["i_d"]], x[:, _COL["i_q"]])
    w = 2.0 * np.pi * x[:, _COL["motor_speed"]] / 60.0
    der = {"u_s": u_s, "i_s": i_s, "s_el": u_s * i_s, "i_s_w": i_s * w, "s_el_w": u_s * i_s * w}
    return np.stack([der[c] if c in der else x[:, _COL[c]] for c in channels], axis=1)


def ewma_feature_names(channels: Sequence[str] = EWMA_INPUTS12, spans: Sequence[int] = EWMA_SPANS) -> list[str]:
    """Names of the columns of ``ewma_features``."""
    return list(channels) + [f"{c}_ewma{s}" for s in spans for c in channels] + \
        [f"{c}_ewms{s}" for s in spans for c in channels]


def ewma_features(raw: np.ndarray, channels: Sequence[str] = EWMA_INPUTS12,
                  spans: Sequence[int] = EWMA_SPANS) -> np.ndarray:
    """[raw | EWMA at every span | EW-std at every span] for one profile, [T, C (1 + 2 len(spans))]."""
    base = ewma_channels(raw, channels)
    df = pd.DataFrame(base)
    mus = [df.ewm(span=s, adjust=True).mean().to_numpy() for s in spans]
    sds = [df.ewm(span=s, adjust=True).std().fillna(0.0).to_numpy() for s in spans]
    return np.concatenate([base] + mus + sds, axis=1)


# ----------------------------------------------------------------------------------------------
# ridge anchor
# ----------------------------------------------------------------------------------------------
@dataclass
class RidgeAnchor:
    """Ridge on a per-profile feature function; ``target_mode`` 'rise' (y - T_c(t)) or 'absolute'.

    ``fit`` accumulates the training profiles, solves the alpha path and picks one alpha per target on
    the selection profiles by ``select_metric`` of ``thermal.eval.metrics.profile_metrics`` (mean over
    selection profiles). ``predict`` returns [T, 4] in deg C.
    """

    feature_fn: Callable[[np.ndarray], np.ndarray]
    target_mode: str = "rise"
    alphas: Sequence[float] = ALPHA_GRID
    select_metric: str = "linf_robust_after_burn_in"
    targets: Sequence[str] = TARGET_COLUMNS
    solution: RidgeSolution | None = None
    alpha_per_target: dict[str, float] = field(default_factory=dict)
    selection_curve: dict[str, list[float]] = field(default_factory=dict)

    def _xy(self, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        X = self.feature_fn(raw)
        Y = raw[:, [_COL[t] for t in self.targets]].astype(np.float64)
        off = raw[:, _COL["coolant"]].astype(np.float64)[:, None] if self.target_mode == "rise" else \
            np.zeros((raw.shape[0], 1))
        return X, Y, off

    def fit(self, train_raws: Sequence[np.ndarray], select_raws: Sequence[np.ndarray]) -> "RidgeAnchor":
        """Closed-form fit on ``train_raws``; alpha per target chosen on ``select_raws``."""
        acc: StreamingRidge | None = None
        for raw in train_raws:
            X, Y, off = self._xy(raw)
            if acc is None:
                acc = StreamingRidge(X.shape[1], Y.shape[1])
            acc.add(X, Y - off)
        assert acc is not None, "no training profiles"
        sols = acc.solve(self.alphas)
        sel = [self._xy(r) for r in select_raws]
        W = np.zeros_like(sols[0].W)
        b = np.zeros_like(sols[0].b)
        for j, t in enumerate(self.targets):
            scores = []
            for s in sols:
                ms = [profile_metrics(Y[:, j], X @ s.W[:, j] + s.b[j] + off[:, 0]) for X, Y, off in sel]
                vals = [m[self.select_metric] for m in ms]
                # a failed selection profile (non-finite prediction / target) never helps an alpha: +inf
                scores.append(math.inf if any(status_of(m) in FAILED_STATUSES for m in ms) else
                              float(np.nanmean(vals)))
            if all(math.isinf(x) for x in scores):
                raise FloatingPointError(f"{t}: every ridge alpha has a failed selection profile (non-finite values)")
            best = int(np.nanargmin(scores))
            W[:, j], b[j] = sols[best].W[:, j], sols[best].b[j]
            self.alpha_per_target[t] = sols[best].alpha
            self.selection_curve[t] = scores
        self.solution = RidgeSolution(float("nan"), W, b)
        return self

    def predict(self, raw: np.ndarray) -> np.ndarray:
        """[T, n_targets] predictions in deg C."""
        if self.solution is None:
            raise RuntimeError("not fitted")
        X, _, off = self._xy(raw)
        return self.solution.predict(X) + off

    @property
    def n_params(self) -> int:
        """Weights + intercepts."""
        return 0 if self.solution is None else int(self.solution.W.size + self.solution.b.size)


def make_ridge_foster(variant: str = "hammerstein", taus: Sequence[float] = TAU_GRID_S,
                      alphas: Sequence[float] = ALPHA_GRID) -> RidgeAnchor:
    """Ridge Foster spine anchor (rise-over-coolant target)."""
    return RidgeAnchor(lambda raw: foster_features(raw, variant, taus), "rise", alphas)


def make_ewma_ols(n_features: int = 63, alphas: Sequence[float] = ALPHA_GRID) -> RidgeAnchor:
    """EWMA-OLS anchor: 63 (7 inputs) or 108 (12 channels) features, absolute target."""
    ch = {63: EWMA_INPUTS7, 108: EWMA_INPUTS12}[int(n_features)]
    return RidgeAnchor(lambda raw: ewma_features(raw, ch), "absolute", alphas)


# ----------------------------------------------------------------------------------------------
# step 16 ("E1 -- the GRU retrained under our protocol"): GRU baseline
# ----------------------------------------------------------------------------------------------
# One-layer GRU, hidden 83, linear 4-output head on the 14 phi channels (``features.PHI_NAMES``, the inputs of every
# SFAN run) at 2 Hz; outputs = the four fold-standardised temperatures (``thermal.data.load.TARGET_COLUMNS`` order).
# Parameter count of the frozen recipe: 3 (83 (14 + 83) + 2 * 83) + 4 (83 + 1) = 24,987 -- ``nn.GRU``'s weight_ih
# [3H, F], weight_hh [3H, H], bias_ih [3H], bias_hh [3H] give the first term exactly, the head the second. Two starts:
#
#     oracle   h_0 = W_0 [y~(0), phi(0)] + b_0,   y~(0) = the four measured temperatures at t = 0 standardised;
#              a Linear(4 + 14 -> 83) = 1,577 parameters trained jointly (t = 0 information only: the lsq set)
#     cold     h_0 = 0                            (no start parameters)
#
# Output alignment: h_t = GRU(phi(t), h_{t-1}), yhat~_t = W_y h_t + b_y (causal, phi up to and including t). The
# training / evaluation path is ``thermal.train.gru_runner``; ``scripts/16_gru_baseline.py`` is its command line.
#
# step 17 ("LSTM (E1's sibling)"): ``arch="lstm"`` -- one-layer ``nn.LSTM``, the same linear 4-output
# head, the same inputs, targets, starts and runner. Budget-matched width: hidden 71 = 4 * 71 (14 + 71 + 2) +
# 4 (71 + 1) = 24,996 recurrent-plus-head parameters (``nn.LSTM``'s weight_ih [4H, F], weight_hh [4H, H], bias_ih
# [4H], bias_hh [4H] give 4 H (F + H + 2) exactly); the search widths 55 / 110 give 15,844 / 55,884. The LSTM state
# is the pair (h, c); the model carries it as ONE tensor [B, 2H] = [h; c] (h first), so the runner's TBPTT carry, its
# predictor and its start rules are the GRU's unchanged:
#
#     oracle   [h_0; c_0] = W_0 [y~(0), phi(0)] + b_0: a Linear(4 + 14 -> 2 * 71) = 19 * 142 = 2,698 parameters
#     cold     [h_0; c_0] = 0
import torch  # noqa: E402
from torch import Tensor, nn  # noqa: E402

GRU_N_INPUTS: int = 14
GRU_HIDDEN: int = 83
GRU_N_TARGETS: int = 4
GRU_INITS: tuple[str, ...] = ("oracle", "cold")
#: recurrent cells of ``GRUBaseline`` (gru; the specification: lstm)
RNN_ARCHS: tuple[str, ...] = ("gru", "lstm")
#: the LSTM's budget-matched width
LSTM_HIDDEN: int = 71


def gru_param_formula(n_inputs: int = GRU_N_INPUTS, hidden: int = GRU_HIDDEN, n_targets: int = GRU_N_TARGETS) -> int:
    """3 (H (F + H) + 2 H) + O (H + 1): one-layer GRU + linear head (24,987 at 14 / 83 / 4)."""
    return 3 * (hidden * (n_inputs + hidden) + 2 * hidden) + n_targets * (hidden + 1)


def lstm_param_formula(n_inputs: int = GRU_N_INPUTS, hidden: int = LSTM_HIDDEN, n_targets: int = GRU_N_TARGETS) -> int:
    """4 H (F + H + 2) + O (H + 1): one-layer LSTM + linear head (24,996 at 14 / 71 / 4)."""
    return 4 * hidden * (n_inputs + hidden + 2) + n_targets * (hidden + 1)


#: Recurrent model + head of the frozen recipe (the start map is counted separately).
GRU_PARAMS: int = gru_param_formula()
#: LSTM + head at the budget-matched width 71 (the start map, 2,698, is counted separately).
LSTM_PARAMS: int = lstm_param_formula()


class OracleH0(nn.Module):
    """The oracle start: h_0 = Linear([y~(0) (n_targets), phi(0) (n_inputs)]) -> [B, hidden] (no activation).

    ``n_out`` (default ``hidden``) is the width of the start state: ``hidden`` for the GRU, ``2 * hidden`` for the
    LSTM's [h_0; c_0].
    """

    def __init__(self, n_targets: int = GRU_N_TARGETS, n_inputs: int = GRU_N_INPUTS, hidden: int = GRU_HIDDEN,
                 n_out: int | None = None) -> None:
        super().__init__()
        self.n_targets, self.n_inputs = int(n_targets), int(n_inputs)
        self.lin = nn.Linear(self.n_targets + self.n_inputs, int(hidden) if n_out is None else int(n_out))

    def forward(self, temps0: Tensor, phi0: Tensor) -> Tensor:
        """``temps0`` [B, n_targets] standardised measured temperatures at t = 0, ``phi0`` [B, n_inputs] phi(0)."""
        if temps0.shape[-1] != self.n_targets or phi0.shape[-1] != self.n_inputs:
            raise ValueError(f"oracle start expects [.., {self.n_targets}] + [.., {self.n_inputs}], "
                             f"got {tuple(temps0.shape)} + {tuple(phi0.shape)}")
        return self.lin(torch.cat([temps0, phi0], dim=-1))


class GRUBaseline(nn.Module):
    """One-layer GRU (``arch="gru"``) or LSTM (``arch="lstm"``) + linear head (see the
    section comment above), batch-first.

    ``forward(phi [B, T, F], h0 [B, S] | None)`` -> (yhat~ [B, T, O], h_T [B, S]); ``h0=None`` = zeros. S =
    ``state_size``: H for the GRU, 2 H for the LSTM ([h; c], h first). Calling it chunk by chunk with the returned state
    carried reproduces the whole-sequence call (truncated BPTT detaches the carried state between chunks;
    ``thermal.train.gru_runner``). ``initial_state(init_features)`` builds the start state from ``[y~(0), phi(0)]``
    [B, O + F] (``init="oracle"``, through ``make_h0_oracle``) or returns zeros (``"cold"``).
    """

    def __init__(self, input_names: Sequence[str], hidden: int = GRU_HIDDEN, n_targets: int = GRU_N_TARGETS,
                 init: str = "oracle", arch: str = "gru", n_inputs: int | None = None) -> None:
        super().__init__()
        names = tuple(str(n) for n in input_names)
        # ``n_inputs`` (additive): the expected channel count of a step-12 transfer set (RWTH 7 / 8, HUST
        # 14); None = the recipe's 14 (every Paderborn call, unchanged)
        want = GRU_N_INPUTS if n_inputs is None else int(n_inputs)
        if len(names) != want or len(set(names)) != len(names):
            raise ValueError(f"GRUBaseline expects {want} distinct input channels (plan §36.14 B): {names}")
        if init not in GRU_INITS:
            raise ValueError(f"unknown init {init!r} ({'|'.join(GRU_INITS)})")
        if arch not in RNN_ARCHS:
            raise ValueError(f"unknown arch {arch!r} ({'|'.join(RNN_ARCHS)})")
        self.input_names, self.init, self.arch = names, init, arch
        self.n_inputs, self.hidden, self.n_targets = len(names), int(hidden), int(n_targets)
        self.state_size = self.hidden if arch == "gru" else 2 * self.hidden
        # construction order (cell, head, start map) fixes the seeded initial weights: the GRU's is that of step 16
        if arch == "gru":
            self.gru = nn.GRU(self.n_inputs, self.hidden, num_layers=1, batch_first=True)
        else:
            self.lstm = nn.LSTM(self.n_inputs, self.hidden, num_layers=1, batch_first=True)
        self.head = nn.Linear(self.hidden, self.n_targets)
        self.h0_oracle = OracleH0(self.n_targets, self.n_inputs, self.hidden, self.state_size) \
            if init == "oracle" else None

    def param_count(self) -> dict[str, int]:
        """{'gru' | 'lstm' (the cell), 'head', 'recurrent_head' (the recipe's 24,987 / 24,996), 'h0_map' (oracle start;
        0 cold), 'total'}."""
        n = lambda m: 0 if m is None else int(sum(p.numel() for p in m.parameters()))  # noqa: E731
        cell = self.gru if self.arch == "gru" else self.lstm
        rnn, head, h0 = n(cell), n(self.head), n(self.h0_oracle)
        return {self.arch: rnn, "head": head, "recurrent_head": rnn + head, "h0_map": h0, "total": rnn + head + h0}

    def make_h0_oracle(self, temps0: Tensor, phi0: Tensor) -> Tensor:
        """Oracle start state [B, S] from the t = 0 standardised temperatures [B, O] and phi(0) [B, F]."""
        if self.h0_oracle is None:
            raise RuntimeError("make_h0_oracle on a cold-start GRUBaseline (no start map)")
        return self.h0_oracle(temps0, phi0)

    def initial_state(self, init_features: Tensor) -> Tensor:
        """Start state [B, S] from ``init_features`` = [y~(0) (O), phi(0) (F)] [B, O + F]: the oracle map, or zeros
        (cold)."""
        if self.h0_oracle is None:
            return init_features.new_zeros(init_features.shape[0], self.state_size)
        return self.make_h0_oracle(init_features[:, :self.n_targets], init_features[:, self.n_targets:])

    def step(self, phi: Tensor, h: Tensor) -> tuple[Tensor, Tensor]:
        """One chunk (or one sample, T = 1): phi [B, T, F], state h [B, S] -> (yhat~ [B, T, O], new state [B, S])."""
        if self.arch == "gru":
            out, h_n = self.gru(phi.contiguous(), h.unsqueeze(0).contiguous())
            return self.head(out), h_n[0]
        H = self.hidden
        state = (h[:, :H].unsqueeze(0).contiguous(), h[:, H:].unsqueeze(0).contiguous())
        out, (h_n, c_n) = self.lstm(phi.contiguous(), state)
        return self.head(out), torch.cat([h_n[0], c_n[0]], dim=-1)

    def forward(self, phi: Tensor, h0: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Whole sequence from ``h0`` (zeros when None): (yhat~ [B, T, O], h_T [B, S])."""
        if h0 is None:
            h0 = phi.new_zeros(phi.shape[0], self.state_size)
        return self.step(phi, h0)


# ----------------------------------------------------------------------------------------------
# step 17 ("A raw-input TCN at the GRU budget"): RawTCN
# ----------------------------------------------------------------------------------------------
# Causal dilated one-dimensional convolutions on the 14 phi channels at 2 Hz (``features.PHI_NAMES``, the GRU's
# inputs), pinned by the plan: 12 levels, kernel 3, dilations 1, 2, 4, ..., 2048, 27 channels, ReLU, a residual
# (identity) add from the second level on, one convolution per level, no normalisation, no dropout, linear head
# 27 -> 4 on the four standardised targets (``TARGET_COLUMNS`` order). Readings fixed here, before any run:
#
#     level 1        h_1 = ReLU(conv_1(x))                      (14 or 18 -> 27; no residual: the widths differ)
#     levels 2..12   h_l = h_{l-1} + ReLU(conv_l(h_{l-1}))      (the identity add after the activation)
#     head           yhat~_t = W_y h_12(t) + b_y
#
# (the plan does not fix whether the ReLU precedes or follows the add; with one convolution per level and h_{l-1} >= 0
# this form equals Bai et al.'s residual block ReLU(ReLU(conv(h)) + h)). conv_l is an ``nn.Conv1d(kernel 3, dilation
# 2^(l-1))`` on a LEFT zero padding of (kernel - 1) * dilation steps, so yhat~_t depends on x_{t-8190..t} only:
# receptive field 1 + (3 - 1)(1 + 2 + ... + 2048) = 1 + 2 (2^12 - 1) = 8,191 steps = 68.3 min. Weights: the torch
# defaults, seeded immediately before construction; construction order (conv_1 .. conv_12, head) fixes them.
#
#     tcn-cold     inputs phi(t) (14); the zero padding before t = 0 is the start: no information at the start, the
#                  cold class. 3 * 14 * 27 + 27 + 11 (3 * 27^2 + 27) + 4 * 27 + 4 = 25,627 parameters (GRU 24,987:
#                  +2.6 %)
#     tcn-oracle   inputs [phi(t), y~(0)] (18): the four standardised measured temperatures at t = 0 appended as four
#                  constant channels (the lsq information set); 3 * 18 * 27 + 27 + 11 (3 * 27^2 + 27) + 4 * 27 + 4 =
#                  25,951 parameters (the 324 = 3 * 4 * 27 extra weights of conv_1 carry the start; no start map)
#
# Stateless: ``state_size`` 0. The runner's predictor and selection (``thermal.train.gru_runner``) call it as they call
# ``GRUBaseline``: ``initial_state([y~(0), phi(0)])`` returns the t = 0 standardised temperatures [B, 4] and
# ``forward(phi, temps0)`` returns (yhat~ [B, T, 4], None).
import torch.nn.functional as _F  # noqa: E402

#: the plan's TCN (§37.2 B): channels, levels, kernel (dilations 2^0 .. 2^(levels - 1))
TCN_CHANNELS: int = 27
TCN_LEVELS: int = 12
TCN_KERNEL: int = 3
#: the two variants (the config's ``variant`` = its ``init``)
TCN_INITS: tuple[str, ...] = ("cold", "oracle")


def tcn_param_formula(n_inputs: int = GRU_N_INPUTS, channels: int = TCN_CHANNELS, levels: int = TCN_LEVELS,
                      kernel: int = TCN_KERNEL, n_targets: int = GRU_N_TARGETS) -> int:
    """k F C + C + (L - 1)(k C^2 + C) + O C + O: the causal TCN + linear head (25,627 at F = 14,
    25,951 at F = 18)."""
    return (kernel * n_inputs * channels + channels + (levels - 1) * (kernel * channels * channels + channels)
            + n_targets * channels + n_targets)


def tcn_dilations(levels: int = TCN_LEVELS) -> tuple[int, ...]:
    """1, 2, 4, ..., 2^(levels - 1)."""
    return tuple(2 ** i for i in range(int(levels)))


def receptive_field(levels: int = TCN_LEVELS, kernel: int = TCN_KERNEL) -> int:
    """1 + (k - 1) sum(dilations) = 1 + (k - 1)(2^L - 1) steps (8,191 = 68.3 min at 2 Hz)."""
    return 1 + (int(kernel) - 1) * sum(tcn_dilations(levels))


#: TCN + head: cold (14 inputs) and oracle (18 inputs)
TCN_PARAMS_COLD: int = tcn_param_formula(GRU_N_INPUTS)
TCN_PARAMS_ORACLE: int = tcn_param_formula(GRU_N_INPUTS + GRU_N_TARGETS)
#: receptive field in 2-Hz steps
TCN_RECEPTIVE_FIELD: int = receptive_field()


class RawTCN(nn.Module):
    """The raw-input causal TCN (see the section comment above), batch-first.

    ``forward(phi [B, T, 14], temps0 [B, 4] | None)`` -> (yhat~ [B, T, 4], None); ``temps0`` (the t = 0 standardised
    temperatures) is required by the oracle variant and ignored by the cold one. One call = the whole session (the
    left zero padding is t < 0); a right padding (batches of unequal sessions) never reaches an earlier output.
    """

    def __init__(self, input_names: Sequence[str], init: str = "cold", channels: int = TCN_CHANNELS,
                 levels: int = TCN_LEVELS, kernel: int = TCN_KERNEL, n_targets: int = GRU_N_TARGETS,
                 n_phi: int | None = None) -> None:
        super().__init__()
        names = tuple(str(n) for n in input_names)
        # ``n_phi`` (additive): the expected phi count of a step-12 transfer set; None = 14 (Paderborn)
        want = GRU_N_INPUTS if n_phi is None else int(n_phi)
        if len(names) != want or len(set(names)) != len(names):
            raise ValueError(f"RawTCN expects {want} distinct input channels (plan §37.2 B): {names}")
        if init not in TCN_INITS:
            raise ValueError(f"unknown init {init!r} ({'|'.join(TCN_INITS)})")
        self.input_names, self.init, self.arch = names, init, "tcn"
        self.n_phi, self.n_targets = len(names), int(n_targets)
        self.n_inputs = self.n_phi + (self.n_targets if init == "oracle" else 0)
        self.channels, self.levels, self.kernel = int(channels), int(levels), int(kernel)
        self.dilations = tcn_dilations(self.levels)
        self.receptive_field = receptive_field(self.levels, self.kernel)
        self.state_size = 0                                  # stateless (metrics.json n_state)
        self.convs = nn.ModuleList([nn.Conv1d(self.n_inputs if i == 0 else self.channels, self.channels, self.kernel,
                                              dilation=d) for i, d in enumerate(self.dilations)])
        self.head = nn.Linear(self.channels, self.n_targets)

    def param_count(self) -> dict[str, int]:
        """{'tcn' (the 12 convolutions), 'head', 'h0_map' (0: no start map), 'total' (25,627 cold / 25,951 oracle),
        'receptive_field_steps' (8,191; not a count: carried so that the command line's dry run shows it)}."""
        n = lambda m: int(sum(p.numel() for p in m.parameters()))  # noqa: E731
        tcn, head = n(self.convs), n(self.head)
        return {"tcn": tcn, "head": head, "h0_map": 0, "total": tcn + head,
                "receptive_field_steps": int(self.receptive_field)}

    def initial_state(self, init_features: Tensor) -> Tensor:
        """The start information from ``init_features`` = [y~(0) (4), phi(0) (14)] [B, 18]: y~(0) [B, 4] (used by the
        oracle variant as constant input channels; ignored by the cold one)."""
        return init_features[:, :self.n_targets]

    def features(self, phi: Tensor, temps0: Tensor | None = None) -> Tensor:
        """Input channels [B, T, n_inputs]: phi, then (oracle) y~(0) repeated along time."""
        if phi.shape[-1] != self.n_phi:
            raise ValueError(f"RawTCN expects phi [.., {self.n_phi}], got {tuple(phi.shape)}")
        if self.init == "cold":
            return phi
        if temps0 is None or temps0.shape != (phi.shape[0], self.n_targets):
            raise ValueError(f"the oracle TCN needs temps0 [{phi.shape[0]}, {self.n_targets}], got "
                             f"{None if temps0 is None else tuple(temps0.shape)}")
        return torch.cat([phi, temps0.to(phi.dtype)[:, None, :].expand(-1, phi.shape[1], -1)], dim=-1)

    def forward(self, phi: Tensor, temps0: Tensor | None = None) -> tuple[Tensor, None]:
        """Whole sequence: (yhat~ [B, T, O], None)."""
        h = self.features(phi, temps0).transpose(1, 2)       # [B, C, T]
        for i, conv in enumerate(self.convs):
            z = torch.relu(conv(_F.pad(h, ((self.kernel - 1) * conv.dilation[0], 0))))
            h = z if i == 0 else h + z
        return self.head(h.transpose(1, 2)), None
