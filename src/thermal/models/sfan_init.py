"""Step 11: initial state of a session start under the comparable (oracle) protocol -- version "SFAN-init".

Evaluation-time only: nothing here changes a trained SFAN weight or the default forward of ``thermal.models.sfan``;
every rule returns an ``SFANState`` that is passed to ``SFAN.forward_profiles(init=<state>)`` (a state override, as
the step-9a running-start rules).

Information set (the comparable protocol): only what is known at t = 0 -- the four measured
temperatures y0 [B, 4] (pm, stator winding, tooth, yoke; degC), the operating point phi(0) [B, 14] and the coolant /
ambient temperatures at t = 0. The same information as the declared lsq rule, less than pfNDM's f0 (16 blocks of
measured temperatures).

**Boundary fit** (``boundary_fit``; the formula of ``SFAN.init_state('oracle-lsq')`` and of the ``fit`` closure of
``sfan_runner.running_start_state``, factored out)::

    b = T_b(0) 1 + Pi_r^T (Pi_r Pi_r^T + lambda I)^-1 (y0_r - (R s)_r - cbar_(point rows) r - T_b(0))

for the measured output rows r (all four by default; the stator-winding row only for the product ablation; none ->
b = T_b(0) 1, the cold boundary). lambda = ``oracle_ridge`` (1e-3): Pi has two weak directions (singular values
~0.045 / 0.025 on the trained models, step 9c), so with the ridge the readout reproduces y0 to the same extent as the
lsq rule (the residual sits in those directions); with lambda -> 0 and a well-conditioned Pi it is exact.

**f0** (``F0Net`` / ``F0Init``, <= 500 parameters): one tanh hidden layer on the t = 0 features

    x = [ (y0_r - T_b(0)) / 20 K ,  phi(0) ,  P(0) ]      (P(0) = the frozen model's loss channels at phi(0))

and two output parametrisations of the 48 loss states (both in [0, 1]):

* ``dense``: s_k,j = sigmoid(o_k,j) for every pole k and channel j (K J outputs);
* ``mix``:   s_k,j = lambda_k P_j(0) + (1 - lambda_k) h_j,  lambda_k = sigmoid(.), h_j = sigmoid(.)  (K + J outputs;
  lambda = 1 is the steady rule, lambda = 0 a uniform heat history h, h = 0 the rest state of the lsq rule);

corrections: the point rows cbar_o = r_max tanh(.), the margin row (if any) M_max sigmoid(.). The boundary states are
NOT outputs: ``boundary_fit`` of the predicted s and cbar to the measured temperatures (all four, the winding only, or
none -- ``F0Config.temps``). Pending inputs of the delayed-injection form stay empty (first step injects u_0, a
half-sample convention shared with every other init rule).

**Training** (``collect_samples`` + ``train_f0``): the finished model runs continuously from each training profile's
own start (lsq), random start times t0 >= ``t0_min_s`` are sampled, and the distillation target is the model's own
state before step t0 (s, cbar). Loss = ``w_state`` L_state + ``w_pred`` L_pred with both terms normalised by a natural
reference so that unit weights mean equal relative importance:

* L_state = 1/2 [ MSE(s) / Var(s) + mean over correction rows of MSE(cbar_r) / max(Var(cbar_r), 0.01 K^2) ]
  (= 1 for predicting the target mean);
* L_pred  = MSE of the four outputs over the next ``horizon_s`` (30 min) when the model is restarted from the
  assembled state at t0 (measured targets, masked at the profile end) / the same MSE of the continuous free run on the
  same windows (= 1 when the restart is as good as a model with the full input history).

**Session starts** (step 15 R-B candidate ``f0-notemp-rest``; ``F0Config.t0_zero_frac``, default 0 = off
and bit-identical): besides the random t0 >= ``t0_min_s``, every sampled profile gets the same number m of samples at
t0 = 0, m = round(f / (1 - f) * N_random / P) (P profiles, N_random random samples; the share of t0 = 0 samples is f
up to rounding; equal weight per session start, independent of the session length). A t0 = 0 sample has no
trustworthy target state (there is no history before the session start): its stored s and cbar are 0 (the lsq rule's
loss states and corrections) and ``F0Samples.state_ok`` is False, so L_state is masked for it (``state_loss`` with
``mask``: the mean over the batch's state-valid samples only), while L_pred is active (the measured temperatures over
the first 30 min are the target). Var(s), Var(cbar), the output-bias start and the L_pred reference (the free run's
window MSE) are computed on the state-valid (t0 > 0) samples only, so the random part of the sample set and both
normalisations are those of the same recipe without session starts. A random draw can never produce t0 = 0 with the
shipped ``t0_min_s`` (300 s); should one occur (t0_min_s = 0), it is treated as a session start (masked) instead of
reading the state after the profile's last step.

Shapes: B lanes, K poles, J loss channels, O = 4 outputs. Temperatures in degC.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor, nn

from thermal.data.packing import ProfileInputs, make_lanes, pack
from thermal.models.sfan import SFAN, SFANState

#: Measured output rows seen by f0 and used by the boundary fit, per ``F0Config.temps``.
TEMP_ROWS: dict[str, tuple[int, ...]] = {"all": (0, 1, 2, 3), "sw": (1,), "none": ()}
#: Variance floor of a correction row in L_state (K^2): the margin row barely moves on V1-trained models.
CORR_VAR_FLOOR_K2: float = 0.01


@dataclass
class F0Config:
    """f0 architecture and training settings (``configs/init/f0.yaml``)."""

    kind: str = "dense"                 # dense | mix (output parametrisation of the loss states)
    hidden: int = 5                     # tanh hidden width
    temps: str = "all"                  # all | sw | none: measured temperatures seen by f0 AND used by the fit
    temp_scale_k: float = 20.0          # (y0 - T_b) / temp_scale_k
    use_p0: bool = True                 # P(0) (frozen loss channels at phi(0)) as extra features
    max_params: int = 500
    # training
    t0_min_s: float = 300.0             # earliest sampled start time (s)
    t0_tail_s: float = 30.0             # latest start = profile end - t0_tail_s
    samples_per_hour: float = 60.0      # random start times per hour of training data
    t0_zero_frac: float = 0.0           # share of samples at the session start t0 = 0 (state term masked); 0 = off
    horizon_s: float = 1800.0           # restart window of L_pred (s)
    batch: int = 64
    iterations: int = 2000
    lr: float = 1e-2
    min_lr: float = 1e-4
    warmup: int = 50
    grad_clip: float = 1.0
    w_state: float = 1.0
    w_pred: float = 1.0
    seed: int = 0
    threads: int = 4
    ts_s: float = 0.5

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "F0Config":
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise KeyError(f"unknown F0Config keys {sorted(unknown)}")
        return cls(**dict(d))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def rows(self) -> tuple[int, ...]:
        return TEMP_ROWS[self.temps]


def load_f0_yaml(path: Path | str) -> dict[str, Any]:
    """The parsed ``configs/init/f0.yaml`` (base settings, variants, ablations, start rule)."""
    import yaml

    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def f0_config_of(doc: Mapping[str, Any], variant: str | None = None, ablation: str | None = None,
                 **overrides: Any) -> F0Config:
    """F0Config of ``base`` + ``variants[variant]`` + ``ablations[ablation]`` + overrides."""
    d = dict(doc.get("base", {}))
    if variant is not None:
        d.update(doc["variants"][variant])
    if ablation is not None:
        d.update(doc["ablations"][ablation])
    d.update(overrides)
    return F0Config.from_dict(d)


# ----------------------------------------------------------------------------------------------
# boundary fit and state assembly
# ----------------------------------------------------------------------------------------------
def boundary_fit(model: SFAN, s: Tensor, c: Tensor | None, tb0: Tensor, y0: Tensor,
                 rows: Sequence[int] = (0, 1, 2, 3), ridge: float | None = None) -> Tensor:
    """Boundary states b [B, K] = the min-norm (ridge) fit of the measured output rows ``rows`` given the loss states
    s [B, K, J] and the low-passed corrections c [B, Ncorr] (point rows subtracted; None = 0); module docstring.

    rows = () -> b = T_b(0) 1 (no measured temperature: the cold boundary)."""
    B, K = s.shape[0], model.cfg.K
    if len(rows) == 0:
        return tb0[:, None].expand(B, K).clone()
    rows = list(rows)
    lam = model.cfg.oracle_ridge if ridge is None else float(ridge)
    Pi = model.dyn.pi()
    if rows != [0, 1, 2, 3]:
        Pi = Pi[rows]
    gram = Pi @ Pi.T + lam * torch.eye(Pi.shape[0], dtype=Pi.dtype, device=Pi.device)
    R = model.dyn.R if rows == [0, 1, 2, 3] else model.dyn.R[rows]
    base = (y0 if rows == [0, 1, 2, 3] else y0[:, rows]) - torch.einsum("bkj,okj->bo", model.loss_states(s), R)
    if c is not None:
        cp = c[:, model.dyn.point_rows]
        base = base - (cp if rows == [0, 1, 2, 3] else cp[:, rows])
    w = torch.linalg.solve(gram, (base - tb0[:, None]).T)
    return tb0[:, None] + (Pi.T @ w).T


def assemble_state(model: SFAN, s: Tensor, c: Tensor | None, coolant0: Tensor, ambient0: Tensor, y0: Tensor,
                   rows: Sequence[int] = (0, 1, 2, 3)) -> SFANState:
    """SFANState(s, b = boundary_fit(...), c) -- the hybrid state of f0 (and of any rule with given s, cbar)."""
    tb0 = model.dyn.boundary(coolant0, ambient0)
    if model.cfg.corrections and c is None:
        c = s.new_zeros(s.shape[0], model.cfg.n_corr)
    return SFANState(s, boundary_fit(model, s, c, tb0, y0, rows), c)


# ----------------------------------------------------------------------------------------------
# f0 network
# ----------------------------------------------------------------------------------------------
def f0_n_inputs(model: SFAN, cfg: F0Config) -> int:
    return len(cfg.rows) + model.cfg.n_phi + (model.cfg.J if cfg.use_p0 else 0)


def f0_n_outputs(model: SFAN, cfg: F0Config) -> int:
    K, J = model.cfg.K, model.cfg.J
    n_c = model.cfg.n_corr if model.cfg.corrections else 0
    return (K * J if cfg.kind == "dense" else K + J) + n_c


class F0Net(nn.Module):
    """x [B, n_in] -> (s [B, K, J] in [0, 1], cbar [B, Ncorr] bounded); the P(0) features also drive ``mix``."""

    def __init__(self, cfg: F0Config, K: int, J: int, n_in: int, n_corr: int, n_point: int, r_max_k: float,
                 margin_max_k: float, margin_row: bool) -> None:
        super().__init__()
        if cfg.kind not in ("dense", "mix"):
            raise ValueError(f"unknown f0 kind {cfg.kind!r}")
        self.kind, self.K, self.J = cfg.kind, K, J
        self.n_corr, self.n_point, self.margin_row = n_corr, n_point, margin_row
        self.r_max_k, self.margin_max_k = float(r_max_k), float(margin_max_k)
        n_s = K * J if cfg.kind == "dense" else K + J
        self.n_s = n_s
        self.l1 = nn.Linear(n_in, cfg.hidden)
        self.l2 = nn.Linear(cfg.hidden, n_s + n_corr)

    def forward(self, x: Tensor, p0: Tensor | None = None) -> tuple[Tensor, Tensor | None]:
        o = self.l2(torch.tanh(self.l1(x)))
        os_, oc = o[:, :self.n_s], o[:, self.n_s:]
        B = x.shape[0]
        if self.kind == "dense":
            s = torch.sigmoid(os_).reshape(B, self.K, self.J)
        else:
            if p0 is None:
                raise ValueError("f0 kind 'mix' needs P(0)")
            lam = torch.sigmoid(os_[:, :self.K])[:, :, None]                 # [B, K, 1]
            h = torch.sigmoid(os_[:, self.K:])[:, None, :]                   # [B, 1, J]
            s = lam * p0[:, None, :] + (1.0 - lam) * h
        if self.n_corr == 0:
            return s, None
        parts = [self.r_max_k * torch.tanh(oc[:, :self.n_point])]
        if self.margin_row:
            parts.append(self.margin_max_k * torch.sigmoid(oc[:, self.n_point:]))
        return s, torch.cat(parts, dim=-1)


class F0Init(nn.Module):
    """f0 + the hybrid state assembly for one frozen SFAN (Hammerstein, no drift / observer)."""

    def __init__(self, cfg: F0Config, model: SFAN) -> None:
        super().__init__()
        mc = model.cfg
        if not mc.hammerstein or mc.drift or mc.observer:
            raise ValueError("f0 is defined for Hammerstein SFAN models without drift state / observer")
        if cfg.kind == "mix" and not cfg.use_p0:
            raise ValueError("f0 kind 'mix' needs use_p0")
        self.cfg = cfg
        n_corr = mc.n_corr if mc.corrections else 0
        margin = bool(mc.corrections and mc.margin_head)
        n_point = n_corr - (1 if margin else 0)
        self.net = F0Net(cfg, mc.K, mc.J, f0_n_inputs(model, cfg), n_corr, n_point, mc.r_max_k, mc.margin_max_k,
                         margin)
        n = self.n_params
        if n > cfg.max_params:
            raise ValueError(f"f0 has {n} parameters > max_params {cfg.max_params}")

    @property
    def n_params(self) -> int:
        return int(sum(p.numel() for p in self.net.parameters()))

    @property
    def macs(self) -> int:
        """Multiply-accumulates per call (both layers; the boundary fit and P(0) are counted separately)."""
        return int(self.net.l1.weight.numel() + self.net.l2.weight.numel())

    def features(self, model: SFAN, phi0: Tensor, coolant0: Tensor, ambient0: Tensor, y0: Tensor | None
                 ) -> tuple[Tensor, Tensor]:
        """(x [B, n_in], P(0) [B, J]) from the t = 0 information."""
        cfg = self.cfg
        p0 = model.channels(phi0[:, :model.cfg.n_phi]).detach()
        parts = []
        if cfg.rows:
            if y0 is None:
                raise ValueError("this f0 needs the measured temperatures y0")
            tb0 = model.dyn.boundary(coolant0, ambient0)
            parts.append((y0[:, list(cfg.rows)] - tb0[:, None]) / cfg.temp_scale_k)
        parts.append(phi0[:, :model.cfg.n_phi])
        if cfg.use_p0:
            parts.append(p0)
        return torch.cat(parts, dim=-1), p0

    def predict(self, model: SFAN, phi0: Tensor, coolant0: Tensor, ambient0: Tensor, y0: Tensor | None
                ) -> tuple[Tensor, Tensor | None]:
        """(s [B, K, J], cbar [B, Ncorr]) predicted by f0."""
        x, p0 = self.features(model, phi0, coolant0, ambient0, y0)
        return self.net(x, p0)

    def forward(self, model: SFAN, phi0: Tensor, coolant0: Tensor, ambient0: Tensor, y0: Tensor | None
                ) -> SFANState:
        """The hybrid initial state: f0's s and cbar, boundary states fitted to the measured rows."""
        s, c = self.predict(model, phi0, coolant0, ambient0, y0)
        y_fit = y0 if y0 is not None else torch.zeros(s.shape[0], 4, dtype=s.dtype, device=s.device)
        return assemble_state(model, s, c, coolant0, ambient0, y_fit, self.cfg.rows)

    def save(self, path: Path | str, meta: Mapping[str, Any] | None = None) -> None:
        torch.save({"f0_config": self.cfg.to_dict(), "state_dict": self.state_dict(), "meta": dict(meta or {})},
                   Path(path))

    @classmethod
    def load(cls, path: Path | str, model: SFAN) -> "F0Init":
        ck = torch.load(Path(path), weights_only=False)
        f0 = cls(F0Config.from_dict(ck["f0_config"]), model)
        f0.load_state_dict(ck["state_dict"])
        return f0.eval()


# ----------------------------------------------------------------------------------------------
# training samples: the model's own state along its continuous (lsq) run
# ----------------------------------------------------------------------------------------------
@dataclass
class F0Samples:
    """Distillation samples: profile id, start step t0, target state before step t0, and the free run's window SSE."""

    pid: np.ndarray            # [N]
    t0: np.ndarray             # [N] start step (state before step t0 = after step t0 - 1)
    s: np.ndarray              # [N, K, J]
    c: np.ndarray | None       # [N, Ncorr]
    free_sse: np.ndarray       # [N] sum of squared 4-target errors of the free run over the window
    free_n: np.ndarray         # [N] number of scored values (window steps x 4)
    meta: dict[str, Any] = field(default_factory=dict)
    state_ok: np.ndarray | None = None   # [N] bool: the target state exists (t0 > 0); None = every sample

    @property
    def n(self) -> int:
        return int(self.pid.size)

    @property
    def all_state_ok(self) -> bool:
        return self.state_ok is None or bool(np.all(self.state_ok))

    @property
    def state_mask(self) -> np.ndarray:
        """[N] bool, True where the state term applies."""
        return np.ones(self.n, dtype=bool) if self.state_ok is None else np.asarray(self.state_ok, dtype=bool)


@torch.no_grad()
def collect_samples(model: SFAN, inputs: Mapping[int, ProfileInputs], cfg: F0Config, seed: int = 0,
                    batch_size: int = 8) -> F0Samples:
    """Random start times (t0 >= ``t0_min_s``, ``samples_per_hour`` per hour of each profile, seeded) on every profile
    of ``inputs`` and the model's own state before each t0 along its continuous lsq run; the free run's 4-target
    squared error over the ``horizon_s`` window after t0 (the L_pred reference). With ``cfg.t0_zero_frac`` = f > 0,
    m = round(f / (1 - f) * N_random / P) session-start samples (t0 = 0) per profile are added after the random draw
    (module docstring): target s = 0, cbar = 0, ``state_ok`` False."""
    frac = float(cfg.t0_zero_frac)
    if not 0.0 <= frac < 1.0:
        raise ValueError(f"t0_zero_frac must lie in [0, 1), got {frac}")
    rng = np.random.default_rng(seed)
    ts, H = cfg.ts_s, int(round(cfg.horizon_s / cfg.ts_s))
    lo = int(round(cfg.t0_min_s / ts))
    tail = int(round(cfg.t0_tail_s / ts))
    picks: dict[int, np.ndarray] = {}
    for pid in sorted(inputs):
        T = inputs[pid].length
        hi = T - tail
        if hi <= lo:
            continue
        n = max(1, int(round(T * ts / 3600.0 * cfg.samples_per_hour)))
        picks[pid] = np.sort(rng.integers(lo, hi, size=n))
    n_zero = 0
    if frac > 0.0 and picks:
        n_rand = sum(int(v.size) for v in picks.values())
        n_zero = max(1, int(round(frac / (1.0 - frac) * n_rand / len(picks))))
        picks = {p: np.concatenate([np.zeros(n_zero, dtype=v.dtype), v]) for p, v in picks.items()}
    out = {k: [] for k in ("pid", "t0", "s", "c", "sse", "n")}
    d = {p: inputs[p] for p in picks}
    for ids in make_lanes({p: i.length for p, i in d.items()}, batch_size):
        b = pack(d, ids)
        o = model.forward_profiles(b.phi, b.coolant, b.ambient, b.mask, init="oracle-lsq", y0=b.y0, return_aux=True)
        P = o.aux["P_states"]
        for i, pid in enumerate(ids):
            t0 = picks[int(pid)]
            start = t0 == 0                       # session start: no state before step 0 (never index step -1)
            idx = torch.as_tensor(np.maximum(t0 - 1, 0) if start.any() else t0 - 1, dtype=torch.long)
            out["pid"].append(np.full(t0.size, int(pid)))
            out["t0"].append(t0)
            s_i = P[i, idx].numpy()
            if start.any():
                s_i = s_i.copy()
                s_i[start] = 0.0
            out["s"].append(s_i)
            if o.corrections is not None:
                c_i = o.corrections[i, idx].numpy()
                if start.any():
                    c_i = c_i.copy()
                    c_i[start] = 0.0
                out["c"].append(c_i)
            T = int(b.lengths[i])
            e2 = ((o.y[i, :T] - b.y[i, :T]) ** 2).sum(-1).double().numpy()     # [T] 4-target squared error
            cs = np.concatenate([[0.0], np.cumsum(e2)])
            end = np.minimum(t0 + H, T)
            out["sse"].append(cs[end] - cs[t0])
            out["n"].append((end - t0) * 4)
    cat = lambda k: np.concatenate(out[k]) if out[k] else None  # noqa: E731
    meta = {"seed": seed, "n_profiles": len(picks), "profiles": sorted(picks),
            "t0_min_s": cfg.t0_min_s, "samples_per_hour": cfg.samples_per_hour, "horizon_s": cfg.horizon_s}
    t0_all = cat("t0")
    state_ok = None
    if t0_all is not None and bool(np.any(t0_all == 0)):
        state_ok = t0_all > 0
        meta.update({"t0_zero_frac": frac, "n_start_per_profile": n_zero, "n_start": int(np.sum(~state_ok))})
    return F0Samples(cat("pid"), t0_all, cat("s"), cat("c"), cat("sse"), cat("n"), meta, state_ok)


def window_batch(inputs: Mapping[int, ProfileInputs], pids: Sequence[int], t0s: Sequence[int], horizon: int
                 ) -> dict[str, Tensor]:
    """Restart windows as lanes: phi [W, H, F], coolant / ambient [W, H], y [W, H, 4], mask [W, H] (truncated at
    the profile end; pads repeat the last valid value, phi pads 0), y0 = y at t0 [W, 4]."""
    W = len(pids)
    F = next(iter(inputs.values())).phi.shape[1]
    phi = np.zeros((W, horizon, F), dtype=np.float32)
    temps = np.zeros((W, horizon, 2), dtype=np.float32)
    y = np.zeros((W, horizon, 4), dtype=np.float32)
    mask = np.zeros((W, horizon), dtype=bool)
    for i, (p, t0) in enumerate(zip(pids, t0s)):
        inp = inputs[int(p)]
        n = min(horizon, inp.length - int(t0))
        sl = slice(int(t0), int(t0) + n)
        phi[i, :n], temps[i, :n], y[i, :n], mask[i, :n] = inp.phi[sl], inp.temps[sl], inp.y[sl], True
        temps[i, n:], y[i, n:] = temps[i, n - 1], y[i, n - 1]
    return {"phi": torch.from_numpy(phi), "coolant": torch.from_numpy(temps[..., 0].copy()),
            "ambient": torch.from_numpy(temps[..., 1].copy()), "y": torch.from_numpy(y),
            "mask": torch.from_numpy(mask), "y0": torch.from_numpy(y[:, 0].copy())}


# ----------------------------------------------------------------------------------------------
# training
# ----------------------------------------------------------------------------------------------
def _init_output_bias(f0: F0Init, samples: F0Samples) -> None:
    """Data-based start: the output bias reproduces the mean target state (dense: logit of the mean s per element;
    mix: lambda = 1/2, h = logit of the per-channel mean; corrections: atanh / logit of the mean)."""
    net, eps = f0.net, 1e-3
    ok = None if samples.all_state_ok else samples.state_mask                # state-valid samples only
    with torch.no_grad():
        bias = net.l2.bias
        ms = np.clip((samples.s if ok is None else samples.s[ok]).mean(0), eps, 1 - eps)   # [K, J]
        if net.kind == "dense":
            bias[:net.n_s] = torch.as_tensor(np.log(ms / (1 - ms)).reshape(-1), dtype=bias.dtype)
        else:
            mj = np.clip(ms.mean(0), eps, 1 - eps)
            bias[:net.K] = 0.0
            bias[net.K:net.n_s] = torch.as_tensor(np.log(mj / (1 - mj)), dtype=bias.dtype)
        if net.n_corr and samples.c is not None:
            mc = (samples.c if ok is None else samples.c[ok]).mean(0)
            pt = np.clip(mc[:net.n_point] / net.r_max_k, -1 + eps, 1 - eps)
            bias[net.n_s:net.n_s + net.n_point] = torch.as_tensor(np.arctanh(pt), dtype=bias.dtype)
            if net.margin_row:
                mm = np.clip(mc[net.n_point:] / net.margin_max_k, eps, 1 - eps)
                bias[net.n_s + net.n_point:] = torch.as_tensor(np.log(mm / (1 - mm)), dtype=bias.dtype)


def state_loss(s: Tensor, c: Tensor | None, s_t: Tensor, c_t: Tensor | None, var_s: float, var_c: Tensor | None,
               mask: Tensor | None = None) -> Tensor:
    """L_state (module docstring). ``mask`` [B] bool: only the True samples enter (session starts are False); the
    means run over the masked samples (a batch without any gives 0, with no gradient to f0); None = every sample
    (the unmasked expression, unchanged)."""
    if mask is None:
        ls = ((s - s_t) ** 2).mean() / var_s
        if c is None or c_t is None:
            return ls
        lc = (((c - c_t) ** 2).mean(0) / var_c).mean()
        return 0.5 * (ls + lc)
    m = mask.to(s.dtype)
    nm = m.sum().clamp_min(1.0)
    ls = (((s - s_t) ** 2).mean((1, 2)) * m).sum() / nm / var_s
    if c is None or c_t is None:
        return ls
    lc = (((((c - c_t) ** 2) * m[:, None]).sum(0) / nm) / var_c).mean()
    return 0.5 * (ls + lc)


def train_f0(model: SFAN, inputs: Mapping[int, ProfileInputs], cfg: F0Config, samples: F0Samples | None = None,
             log: Callable[[str], None] | None = print) -> tuple[F0Init, list[dict[str, Any]], dict[str, Any]]:
    """Train f0 for the frozen ``model`` on its own states along the training profiles ``inputs``.

    Adam (lr ``lr``, linear warm-up, cosine to ``min_lr``), ``iterations`` steps of ``batch`` random samples, gradient
    clipping; the model's weights are frozen (requires_grad False; restored afterwards). Returns (f0, history,
    info)."""
    t_start = time.perf_counter()
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed + 1000)
    if samples is None:
        samples = collect_samples(model, inputs, cfg, seed=cfg.seed)
    f0 = F0Init(cfg, model)
    _init_output_bias(f0, samples)
    req = {n: p.requires_grad for n, p in model.named_parameters()}
    for p in model.parameters():
        p.requires_grad_(False)
    H = int(round(cfg.horizon_s / cfg.ts_s))
    ok = None if samples.all_state_ok else samples.state_mask          # session starts: state term masked
    sv = samples if ok is None else F0Samples(samples.pid[ok], samples.t0[ok], samples.s[ok],
                                               None if samples.c is None else samples.c[ok], samples.free_sse[ok],
                                               samples.free_n[ok])
    var_s = float(sv.s.var())
    var_c = None
    if sv.c is not None:
        var_c = torch.as_tensor(np.maximum(sv.c.var(0), CORR_VAR_FLOOR_K2), dtype=torch.float32)
    ref = float(sv.free_sse.sum() / sv.free_n.sum())                  # free-run window MSE (K^2), L_pred reference
    OK_t = None if ok is None else torch.from_numpy(ok)
    S_t = torch.from_numpy(samples.s.astype(np.float32))
    C_t = None if samples.c is None else torch.from_numpy(samples.c.astype(np.float32))
    opt = torch.optim.Adam(f0.parameters(), lr=cfg.lr)

    def lr_at(it: int) -> float:
        if it < cfg.warmup:
            return cfg.lr * (it + 1) / cfg.warmup
        x = (it - cfg.warmup) / max(1, cfg.iterations - cfg.warmup)
        return cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1 + math.cos(math.pi * x))

    history: list[dict[str, Any]] = []
    acc = {"loss": 0.0, "l_state": 0.0, "l_pred": 0.0, "n": 0}
    every = max(1, cfg.iterations // 20)
    try:
        for it in range(cfg.iterations):
            for g in opt.param_groups:
                g["lr"] = lr_at(it)
            idx = rng.choice(samples.n, size=min(cfg.batch, samples.n), replace=False)
            wb = window_batch(inputs, samples.pid[idx], samples.t0[idx], H if cfg.w_pred > 0 else 1)
            phi0, tc0, ta0, y0 = wb["phi"][:, 0], wb["coolant"][:, 0], wb["ambient"][:, 0], wb["y0"]
            s, c = f0.predict(model, phi0, tc0, ta0, y0)
            ti = torch.as_tensor(idx)
            mk = None if OK_t is None else OK_t[ti]
            if mk is not None and bool(mk.all()):
                mk = None
            l_state = state_loss(s, c, S_t[ti], None if C_t is None else C_t[ti], var_s, var_c, mk)
            loss = cfg.w_state * l_state
            l_pred = torch.zeros(())
            if cfg.w_pred > 0:
                st = assemble_state(model, s, c, tc0, ta0, y0 if cfg.rows else torch.zeros_like(y0), cfg.rows)
                out = model.forward_profiles(wb["phi"], wb["coolant"], wb["ambient"], wb["mask"], init=st)
                m = wb["mask"][..., None].to(out.y.dtype)
                l_pred = (((out.y - wb["y"]) ** 2) * m).sum() / (m.sum() * 4) / ref
                loss = loss + cfg.w_pred * l_pred
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.grad_clip:
                nn.utils.clip_grad_norm_(f0.parameters(), cfg.grad_clip)
            opt.step()
            acc["loss"] += float(loss.detach())
            acc["l_state"] += float(l_state.detach())
            acc["l_pred"] += float(l_pred.detach())
            acc["n"] += 1
            if (it + 1) % every == 0 or it + 1 == cfg.iterations:
                row = {"iteration": it + 1, "lr": lr_at(it), "time_s": time.perf_counter() - t_start,
                       **{k: acc[k] / acc["n"] for k in ("loss", "l_state", "l_pred")}}
                history.append(row)
                if log is not None:
                    log(f"  f0 it {it + 1:5d}  loss {row['loss']:.4f}  L_state {row['l_state']:.4f}  "
                        f"L_pred {row['l_pred']:.4f}  ({row['time_s']:.0f} s)")
                acc = {"loss": 0.0, "l_state": 0.0, "l_pred": 0.0, "n": 0}
    finally:
        for n, p in model.named_parameters():
            p.requires_grad_(req[n])
    f0.eval()
    info = {"n_samples": samples.n, "n_profiles": samples.meta.get("n_profiles"), "var_s": var_s,
            "var_c": None if var_c is None else var_c.tolist(), "free_window_mse_k2": ref,
            "n_params": f0.n_params, "macs": f0.macs, "train_time_s": time.perf_counter() - t_start}
    if ok is not None:
        info.update({"n_start_samples": int(np.sum(~ok)), "start_share": float(np.mean(~ok)),
                     "n_start_per_profile": samples.meta.get("n_start_per_profile")})
    return f0, history, info


# ----------------------------------------------------------------------------------------------
# prediction
# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def predict_with_state_fn(model: SFAN, inputs: Sequence[ProfileInputs],
                          state_fn: Callable[[Tensor, Tensor, Tensor, Tensor], SFANState], batch_size: int = 8
                          ) -> dict[int, np.ndarray]:
    """{pid: [T, 4] degC}: full sessions, initial state = state_fn(phi0, coolant0, ambient0, y0) per lane."""
    d = {inp.pid: inp for inp in inputs}
    out: dict[int, np.ndarray] = {}
    for ids in make_lanes({p: i.length for p, i in d.items()}, batch_size):
        b = pack(d, ids)
        st = state_fn(b.phi[:, 0], b.coolant[:, 0], b.ambient[:, 0], b.y0)
        o = model.forward_profiles(b.phi, b.coolant, b.ambient, b.mask, init=st)
        for i, n in enumerate(b.lengths.tolist()):
            out[int(ids[i])] = o.y[i, :n].double().numpy()
    return out


def predict_f0(model: SFAN, f0: F0Init, inputs: Sequence[ProfileInputs], batch_size: int = 8
               ) -> dict[int, np.ndarray]:
    """{pid: [T, 4]} with the f0 hybrid state at t = 0 (rule 'oracle-f0' and its ablations)."""
    return predict_with_state_fn(model, inputs, lambda p, tc, ta, y0: f0(model, p, tc, ta, y0), batch_size)


def lsq_rows_state(model: SFAN, phi0: Tensor, coolant0: Tensor, ambient0: Tensor, y0: Tensor,
                   rows: Sequence[int]) -> SFANState:
    """Baseline of the f0 ablations: zero loss states and corrections, boundary fit to the measured rows ``rows``
    (all four = the lsq rule; (1,) = winding only; () = the cold boundary)."""
    B, cfg = coolant0.shape[0], model.cfg
    s = torch.zeros(B, cfg.K, cfg.J, dtype=coolant0.dtype, device=coolant0.device)
    c = torch.zeros(B, cfg.n_corr, dtype=coolant0.dtype, device=coolant0.device) if cfg.corrections else None
    return assemble_state(model, s, c, coolant0, ambient0, y0, rows)

