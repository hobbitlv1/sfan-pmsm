"""Step 24: the classical observer baseline of the first revision -- a lumped-parameter thermal network
(LPTN) identified open loop, and its linear time-varying Kalman filter in the stator-sensor-aided setting.

**The network.** Nodes are temperatures in degC. Heat balance of node i, n~ = n / n_max::

    C_i dT_i/dt = sum_{j != i} g_ij(n) (T_j - T_i) + sum_b g_ib(n) (T_b - T_i) + P_i

* C_i = exp(c_i) > 0, constant.
* One conductance per unordered node pair and one per node and boundary, g_e(n) = exp(a_e) (1 + exp(b_e) |n~|):
  positive, non-decreasing in speed, symmetric by construction (one parameter pair per unordered pair).
* Losses P_i = sum_m softplus(k_im) B_m(u), the same fixed basis at every node (``RWTH_BASIS``, ``PB_BASIS``). At the
  winding node the i^2 basis is multiplied by (1 + alpha (T_winding - 20 degC)), alpha = 0.00393 1/K (copper).
* Affine form for given inputs: dx/dt = A_t x + b_t, A_t = C^-1 (-L(n_t) + D_t), L = graph Laplacian of the pair
  conductances plus the boundary conductances on the diagonal, D_t = alpha softplus(k_w,cu) B_cu,t at the winding node,
  b_t = C^-1 (G(n_t) T_bnd,t + P0_t), P0 = the losses with the winding copper term times (1 - 20 alpha).
* Exact step for inputs frozen over the step: [Phi_t, Gamma_t ; 0, 1] = expm(T_s [A_t, b_t ; 0, 0]),
  x_{t+1} = Phi_t x_t + Gamma_t. The inputs of step t reach the state of step t + 1 only. No clamp, no sub-stepping.

Networks (``SPECS``): ``rw2`` (R, S; boundary coolant), ``rw3`` (R, S and the hidden stator-iron node H; coolant),
``pb4`` (M, W, T, Y; coolant and ambient). The first measured node is the rotor (R or M).

**Starts.** Measured: the measured nodes take their measured values at t = 0; the hidden node of ``rw3``
starts at T_c(0) + sigmoid(l) (T_S(0) - T_c(0)). Zero: every node at the equilibrium for zero losses with the
boundary temperatures and the conductances of the first sample, L(n_0) x = G(n_0) T_bnd(0).

**Identification:** ``fit`` -- full-batch Adam, cosine learning rate 3e-2 -> 1e-3 over E epochs, the
continuation rule, the weights of the epoch with the lowest validation rotor MSE (every 10 epochs); ``init_parameters``.

**Filter:** ``kalman_filter`` (Joseph form, float64, the time line of both starts), ``k2_transition`` (the
coolant-offset augmented transition), ``filter_system`` / ``filter_start``, ``tune_q`` (Adam on log q).

**Extended filter K3:** the state is the node temperatures and theta, the natural logarithm of one common
multiplier on every conductance from a node to the coolant (a random walk). ``k3_system`` (the pieces of every step),
``k3_step`` (the exact frozen-input step at theta and its derivative in theta, one matrix exponential of the block
form), ``k3_transition`` (the mean step and the Jacobian [Phi(theta), j ; 0, 1]), ``ekf_k3`` (the recursion with the
time line of 70.3), ``filter_start_k3``, ``K3Problem`` / ``merge_k3_problems`` / ``filter_sse_k3`` (the search
objective, searched by ``tune_q`` from the starting points ``k3_starts``).

Everything here is pure computation on arrays; no file is read.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

ALPHA_CU: float = 0.00393                  # 1/K, temperature coefficient of the copper resistance
T_REF_CU_C: float = 20.0                    # degC, reference temperature of that coefficient
WINDOW_STEPS: int = 14_400                  # Paderborn training windows, 2 h at 0.5 s
R_SENSOR: float = 0.25 ** 2                 # K^2, measurement noise variance of the stator sensor
P0_UNMEASURED: float = 5.0 ** 2             # K^2, start variance of the hidden node and of d
Q_STARTS: tuple[float, ...] = (1e-6, 1e-4, 1e-2)   # K^2/s, the three starting points of the Q search
P0_THETA: float = 0.35 ** 2                 # start variance of theta of K3, fixed and not tuned
Q_THETA_STARTS: tuple[float, ...] = (1e-10, 1e-8, 1e-6)   # 1/s, q_theta of the three starts, in the order of Q_STARTS

#: RWTH loss basis: i~^2, n~^2, |n~|, |n~| i~, i~^2 |n~| (i~ = i / 600 A, n~ = n / 6500 rpm).
RWTH_BASIS: tuple[str, ...] = ("i2", "n2", "abs_n", "abs_n_i", "i2_abs_n")
#: Paderborn loss basis: i_s^2, u_s^2, u_s^2 |n~| / (n~^2 + n0~^2), n~^2, |n~|, n~^2 i_s^2 (physical
#: limits).
PB_BASIS: tuple[str, ...] = ("is2", "us2", "us2_hyst", "n2", "abs_n", "n2_is2")


# ----------------------------------------------------------------------------------------------
# network specification
# ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class NetworkSpec:
    """Topology and inputs of one network (edges: every pair, then every node to every boundary)."""

    name: str
    dataset: str                       # "rwth" | "pb"
    nodes: tuple[str, ...]
    measured: tuple[str, ...]          # measured nodes, in the order of the label columns (rotor first)
    winding: str                       # node of the copper feedback
    boundaries: tuple[str, ...]        # boundary temperatures; the coolant is always the first
    basis: tuple[str, ...]
    copper_basis: str                  # the i^2 basis function of the winding node
    ts_s: float
    sensor: str | None = None          # node read by the filter's measurement (RWTH: S)
    hidden: str | None = None          # rw3: the hidden node with the learned start fraction

    @property
    def n(self) -> int:
        return len(self.nodes)

    @property
    def pairs(self) -> tuple[tuple[int, int], ...]:
        return tuple((i, j) for i in range(self.n) for j in range(i + 1, self.n))

    @property
    def bnd_edges(self) -> tuple[tuple[int, int], ...]:
        """(node, boundary) of every node-to-boundary conductance, node-major."""
        return tuple((i, b) for i in range(self.n) for b in range(len(self.boundaries)))

    @property
    def n_edges(self) -> int:
        return len(self.pairs) + len(self.bnd_edges)

    @property
    def n_params(self) -> int:
        """Capacities + two per conductance + n x basis loss weights (+ 1 start fraction of the hidden node)."""
        return self.n + 2 * self.n_edges + self.n * len(self.basis) + (1 if self.hidden else 0)

    def index(self, node: str) -> int:
        return self.nodes.index(node)

    @property
    def measured_index(self) -> tuple[int, ...]:
        return tuple(self.index(m) for m in self.measured)


SPECS: dict[str, NetworkSpec] = {
    "rw2": NetworkSpec("rw2", "rwth", ("R", "S"), ("R", "S"), "S", ("coolant",), RWTH_BASIS, "i2", 1.0, sensor="S"),
    "rw3": NetworkSpec("rw3", "rwth", ("R", "S", "H"), ("R", "S"), "S", ("coolant",), RWTH_BASIS, "i2", 1.0,
                       sensor="S", hidden="H"),
    "pb4": NetworkSpec("pb4", "pb", ("M", "W", "T", "Y"), ("M", "W", "T", "Y"), "W", ("coolant", "ambient"),
                       PB_BASIS, "is2", 0.5),
}


# ----------------------------------------------------------------------------------------------
# inputs of one session (pure functions of a de-glitched cached profile)
# ----------------------------------------------------------------------------------------------
@dataclass
class Session:
    """Inputs and labels of one session or window: |n~| [T], boundary temperatures [T, nb] (degC), loss basis [T, M],
    measured temperatures y [T, m] (degC, rotor first), sensor z [T] (degC; RWTH only), first sample in the session."""

    pid: int
    nabs: np.ndarray
    tbnd: np.ndarray
    basis: np.ndarray
    y: np.ndarray
    z: np.ndarray | None = None
    start: int = 0

    def __post_init__(self) -> None:
        T = self.nabs.shape[0]
        if self.tbnd.shape[0] != T or self.basis.shape[0] != T or self.y.shape[0] != T:
            raise ValueError(f"session {self.pid}: lengths {self.nabs.shape}, {self.tbnd.shape}, {self.basis.shape}, "
                             f"{self.y.shape}")
        if self.z is not None and self.z.shape != (T,):
            raise ValueError(f"session {self.pid}: z {self.z.shape}")

    @property
    def T(self) -> int:
        return int(self.nabs.shape[0])


def rwth_session(raw: np.ndarray, pid: int) -> Session:
    """Session of one de-glitched RWTH cycle [T, len(external.RWTH_COLUMNS)]: the SFAN front end
    (``external.scaled_phi``: saturation, i~ = i / 600 A, n~ = n / 6500 rpm) gives the basis i~^2, n~^2, |n~|, |n~| i~,
    i~^2 |n~|; boundary = coolant; labels = rotor, stator (raw); sensor z = the stator after the 2-K slew limiter (the
    S1 / S3 sensor signal, ``external.sensor_channels`` at scale 1)."""
    from thermal.data import external

    ds = external.dataset_spec("rwth")
    phi = external.scaled_phi(raw, ds)
    col = {n: j for j, n in enumerate(ds.phi_names)}
    n_t = phi[:, col["motor_speed"]]
    # |n~| i~ as written (the SFAN channel n_abs_i); the RWTH current is a magnitude (0.3 ... 547 A)
    basis = np.stack([phi[:, col["i_s2"]], phi[:, col["n2"]], np.abs(n_t), phi[:, col["n_abs_i"]],
                      phi[:, col["i2_n"]]], axis=1)
    raw64 = np.asarray(raw, dtype=np.float64)
    tbnd = raw64[:, [ds.col("coolant")]]
    # CHOICE: the specification "the mean squared open-loop simulation error ... over the measured nodes": the labels are the
    # raw measured temperatures (as the SFAN targets); the slew-limited stator is used only as the filter's z (70.3).
    y = raw64[:, [ds.col("rotor"), ds.col("stator")]]
    z = external.sensor_channels(raw, ("stator",), ds, scale=1.0)[:, 0]
    return Session(int(pid), np.abs(n_t).astype(np.float64), tbnd, basis.astype(np.float64), y, z.astype(np.float64))


def pb_session(raw: np.ndarray, pid: int) -> Session:
    """Session of one de-glitched measures_v2 profile [T, len(load.COLUMNS)]: basis i_s^2, u_s^2,
    u_s^2 |n~| / (n~^2 + n0~^2), n~^2, |n~|, n~^2 i_s^2 scaled by the physical limits of the SFAN front end
    (``features.PHYSICAL_LIMITS``: I_s = 370 A, U = 135 V, N = 6500 rpm; n0 = 300 rpm); boundaries coolant, ambient;
    labels pm, stator_winding, stator_tooth, stator_yoke (raw)."""
    from thermal.data.features import DEFAULT_OMEGA0_RPM, PHYSICAL_LIMITS, feature_matrix, physical_limit_for
    from thermal.data.load import COLUMNS

    f = feature_matrix(raw, ("i_s2", "u_s2", "n2", "abs_n"), COLUMNS, dtype=np.float64)
    is2 = f[:, 0] / physical_limit_for("i_s2")
    us2 = f[:, 1] / physical_limit_for("u_s2")
    n2 = f[:, 2] / physical_limit_for("n2")
    an = f[:, 3] / physical_limit_for("abs_n")
    n0 = DEFAULT_OMEGA0_RPM / PHYSICAL_LIMITS["n_rpm"]
    # CHOICE: the specification writes the hysteresis basis as u_s^2 |n~| / (n~^2 + n0~^2), "all scaled by the physical limits":
    # read literally, u_s^2 is scaled by U^2 and the speed factor is left in scaled speed (maximum 1 / (2 n0~) = 10.8 at
    # |n~| = n0~); no further normalisation of the speed factor.
    hyst = us2 * an / (n2 + n0 * n0)
    basis = np.stack([is2, us2, hyst, n2, an, n2 * is2], axis=1)
    c = {name: j for j, name in enumerate(COLUMNS)}
    raw64 = np.asarray(raw, dtype=np.float64)
    tbnd = raw64[:, [c["coolant"], c["ambient"]]]
    y = raw64[:, [c["pm"], c["stator_winding"], c["stator_tooth"], c["stator_yoke"]]]
    return Session(int(pid), an, tbnd, basis, y, None)


def cut_windows(s: Session, length: int = WINDOW_STEPS) -> list[Session]:
    """Consecutive windows of exactly ``length`` steps from the first sample, the remainder as one last shorter
    window, dropped only if it has fewer than two samples (Paderborn)."""
    out = []
    for a in range(0, s.T, int(length)):
        b = min(a + int(length), s.T)
        if b - a < 2:
            continue
        out.append(Session(s.pid, s.nabs[a:b], s.tbnd[a:b], s.basis[a:b], s.y[a:b],
                           None if s.z is None else s.z[a:b], s.start + a))
    return out


@dataclass
class Batch:
    """Sessions padded to one length (the last sample repeated); ``mask`` 1 on real samples, 0 on padding."""

    pids: tuple[int, ...]
    starts: tuple[int, ...]
    lengths: tuple[int, ...]
    nabs: torch.Tensor          # [B, T]
    tbnd: torch.Tensor          # [B, T, nb]
    basis: torch.Tensor         # [B, T, M]
    y: torch.Tensor             # [B, T, m]
    mask: torch.Tensor          # [B, T]
    z: torch.Tensor | None      # [B, T]

    @property
    def n_samples(self) -> int:
        return int(sum(self.lengths))


def make_batch(sessions: Sequence[Session], dtype: torch.dtype = torch.float64,
               device: str | torch.device = "cpu") -> Batch:
    """Pad and stack sessions (edge padding keeps every padded step finite)."""
    if not sessions:
        raise ValueError("no session")
    T = max(s.T for s in sessions)

    def pad(a: np.ndarray) -> np.ndarray:
        a = np.asarray(a, dtype=np.float64)
        if a.shape[0] == T:
            return a
        return np.concatenate([a, np.repeat(a[-1:], T - a.shape[0], axis=0)], axis=0)

    def tens(xs: list[np.ndarray]) -> torch.Tensor:
        return torch.as_tensor(np.stack(xs), dtype=dtype, device=device)

    mask = np.zeros((len(sessions), T))
    for k, s in enumerate(sessions):
        mask[k, :s.T] = 1.0
    has_z = all(s.z is not None for s in sessions)
    return Batch(tuple(s.pid for s in sessions), tuple(s.start for s in sessions), tuple(s.T for s in sessions),
                 tens([pad(s.nabs) for s in sessions]), tens([pad(s.tbnd) for s in sessions]),
                 tens([pad(s.basis) for s in sessions]), tens([pad(s.y) for s in sessions]),
                 torch.as_tensor(mask, dtype=dtype, device=device),
                 tens([pad(s.z) for s in sessions]) if has_z else None)


def make_batches(sessions: Sequence[Session], chunk: int = 0, dtype: torch.dtype = torch.float64,
                 device: str | torch.device = "cpu") -> list[Batch]:
    """Batches of at most ``chunk`` sessions (0 = one batch). Gradients summed over the batches are the full-batch
    gradient (the loss is a sum over samples), so chunking changes memory only."""
    if chunk <= 0 or chunk >= len(sessions):
        return [make_batch(sessions, dtype, device)]
    return [make_batch(sessions[i:i + chunk], dtype, device) for i in range(0, len(sessions), chunk)]


# ----------------------------------------------------------------------------------------------
# the network
# ----------------------------------------------------------------------------------------------
def step_matrices(A: torch.Tensor, b: torch.Tensor, ts: float, extra: torch.Tensor | None = None):
    """Exact frozen-input step: [Phi, Gamma (, Psi) ; 0, I] = expm(ts [A, b (, extra) ; 0, 0]).

    ``A`` [..., n, n], ``b`` [..., n], ``extra`` [..., n] (an input column held over the step; the specification K2).
    Returns (Phi, Gamma) or (Phi, Gamma, Psi)."""
    cols = [A, b.unsqueeze(-1)] + ([] if extra is None else [extra.unsqueeze(-1)])
    top = torch.cat(cols, dim=-1)
    n, k = A.shape[-1], top.shape[-1]
    bottom = torch.zeros(*A.shape[:-2], k - n, k, dtype=A.dtype, device=A.device)
    E = torch.linalg.matrix_exp(ts * torch.cat([top, bottom], dim=-2))
    if extra is None:
        return E[..., :n, :n], E[..., :n, n]
    return E[..., :n, :n], E[..., :n, n], E[..., :n, n + 1]


def rollout(Phi: torch.Tensor, Gamma: torch.Tensor, x0: torch.Tensor) -> torch.Tensor:
    """Open loop x_{t+1} = Phi_t x_t + Gamma_t from x_0; ``Phi`` [B, T, n, n], ``Gamma`` [B, T, n], ``x0`` [B, n].
    Returns X [B, T, n] with X[:, 0] = x0 (the inputs of the last step are not used)."""
    xs = [x0]
    x = x0
    # unbind once: indexing Phi[:, t] inside the loop would make the backward pass quadratic in T
    phis, gams = Phi.unbind(1), Gamma.unbind(1)
    for t in range(Phi.shape[1] - 1):
        x = torch.matmul(phis[t], x.unsqueeze(-1)).squeeze(-1) + gams[t]
        xs.append(x)
    return torch.stack(xs, dim=1)


class LPTN(torch.nn.Module):
    """The network with unconstrained parameters c (log capacities), a, b (conductances), k (losses) and,
    for ``rw3``, l (start fraction of the hidden node). Float64 by default."""

    def __init__(self, spec: NetworkSpec | str, dtype: torch.dtype = torch.float64) -> None:
        # CHOICE: the specification asks for float64 in the filter and the Q search; the identification names no
        # precision and runs in float64 too (the default here).
        super().__init__()
        self.spec = SPECS[spec] if isinstance(spec, str) else spec
        s = self.spec
        n, E, M, nb = s.n, s.n_edges, len(s.basis), len(s.boundaries)
        self.c = torch.nn.Parameter(torch.zeros(n, dtype=dtype))
        self.a = torch.nn.Parameter(torch.zeros(E, dtype=dtype))
        self.b = torch.nn.Parameter(torch.zeros(E, dtype=dtype))
        self.k = torch.nn.Parameter(torch.zeros(n, M, dtype=dtype))
        self.l = torch.nn.Parameter(torch.zeros(1, dtype=dtype)) if s.hidden else None
        inc = torch.zeros(len(s.pairs), n, dtype=dtype)
        for e, (i, j) in enumerate(s.pairs):
            inc[e, i], inc[e, j] = 1.0, -1.0
        sel_node = torch.zeros(len(s.bnd_edges), n, dtype=dtype)
        sel_bnd = torch.zeros(len(s.bnd_edges), nb, dtype=dtype)
        for e, (i, bb) in enumerate(s.bnd_edges):
            sel_node[e, i], sel_bnd[e, bb] = 1.0, 1.0
        e_w = torch.zeros(n, dtype=dtype)
        e_w[s.index(s.winding)] = 1.0
        self.register_buffer("inc", inc)
        self.register_buffer("sel_node", sel_node)
        self.register_buffer("sel_bnd", sel_bnd)
        self.register_buffer("e_w", e_w)
        self.w_idx = s.index(s.winding)
        self.cu_idx = s.basis.index(s.copper_basis)
        self.meas_idx = list(s.measured_index)
        self.n_pairs = len(s.pairs)

    # -- parameters ------------------------------------------------------------------------------
    def n_parameters(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def capacities(self) -> torch.Tensor:
        return torch.exp(self.c)

    def conductances(self, nabs: torch.Tensor) -> torch.Tensor:
        """g_e(n) = exp(a_e) (1 + exp(b_e) |n~|), [..., E] for |n~| [...]."""
        return torch.exp(self.a) * (1.0 + torch.exp(self.b) * nabs.unsqueeze(-1))

    def matrices(self, nabs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """L [..., n, n] (Laplacian of the pair conductances + boundary conductances on the diagonal) and the boundary
        coupling G [..., n, nb] (G[i, b] = g_ib)."""
        g = self.conductances(nabs)
        gp, gb = g[..., :self.n_pairs], g[..., self.n_pairs:]
        L = torch.einsum("ei,...e,ej->...ij", self.inc, gp, self.inc)
        L = L + torch.diag_embed(torch.matmul(gb, self.sel_node))
        G = torch.einsum("ei,...e,eb->...ib", self.sel_node, gb, self.sel_bnd)
        return L, G

    def losses(self, basis: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """P0 [..., n] (losses with the winding copper term times (1 - 20 alpha)) and the copper feedback
        d_cu [...] = alpha softplus(k_w,cu) B_cu (the entry of D_t at the winding node)."""
        w = torch.nn.functional.softplus(self.k)
        P = torch.matmul(basis, w.T)
        cu = w[self.w_idx, self.cu_idx] * basis[..., self.cu_idx]
        P0 = P - (T_REF_CU_C * ALPHA_CU) * cu.unsqueeze(-1) * self.e_w
        return P0, ALPHA_CU * cu

    def system(self, nabs: torch.Tensor, tbnd: torch.Tensor, basis: torch.Tensor, coolant_column: bool = False):
        """A_t [..., n, n] and b_t [..., n] (and the coolant input column C^-1 g_c(n_t) [..., n])."""
        L, G = self.matrices(nabs)
        P0, dcu = self.losses(basis)
        cinv = 1.0 / self.capacities()
        D = dcu.unsqueeze(-1).unsqueeze(-1) * torch.outer(self.e_w, self.e_w)
        A = (-L + D) * cinv.unsqueeze(-1)
        b = (torch.matmul(G, tbnd.unsqueeze(-1)).squeeze(-1) + P0) * cinv
        if coolant_column:
            return A, b, G[..., :, 0] * cinv
        return A, b

    def symmetric_form(self, nabs: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
        """S = C^-1/2 (-L + D) C^-1/2 [..., n, n]: symmetric, with the eigenvalues of A_t."""
        L, _ = self.matrices(nabs)
        _, dcu = self.losses(basis)
        D = dcu.unsqueeze(-1).unsqueeze(-1) * torch.outer(self.e_w, self.e_w)
        cs = torch.exp(-0.5 * self.c)
        return (-L + D) * cs.unsqueeze(-1) * cs

    # -- starts ----------------------------------------------------------------------------------
    def measured_start(self, y0: torch.Tensor, tbnd0: torch.Tensor) -> torch.Tensor:
        """x_0 [B, n] from the measured temperatures y0 [B, m] (and, for the hidden node,
        T_c(0) + sigmoid(l) (T_S(0) - T_c(0)))."""
        s = self.spec
        cols = []
        for node in s.nodes:
            if node in s.measured:
                cols.append(y0[:, s.measured.index(node)])
            elif node == s.hidden:
                tc0 = tbnd0[:, 0]
                ts0 = y0[:, s.measured.index(s.sensor)]
                cols.append(tc0 + torch.sigmoid(self.l) * (ts0 - tc0))
            else:
                raise ValueError(f"node {node} is neither measured nor the hidden node")
        return torch.stack(cols, dim=-1)

    def zero_start(self, nabs0: torch.Tensor, tbnd0: torch.Tensor) -> torch.Tensor:
        """Equilibrium for zero losses at the first sample: L(n_0) x = G(n_0) T_bnd(0)."""
        L, G = self.matrices(nabs0)
        rhs = torch.matmul(G, tbnd0.unsqueeze(-1))
        return torch.linalg.solve(L, rhs).squeeze(-1)

    def start_state(self, batch: Batch, kind: str) -> torch.Tensor:
        if kind == "measured":
            return self.measured_start(batch.y[:, 0], batch.tbnd[:, 0])
        if kind == "zero":
            return self.zero_start(batch.nabs[:, 0], batch.tbnd[:, 0])
        raise ValueError(f"unknown start {kind!r}")

    def simulate(self, batch: Batch, kind: str = "measured") -> torch.Tensor:
        """Open-loop temperatures X [B, T, n] of a batch from the start ``kind``."""
        A, b = self.system(batch.nabs, batch.tbnd, batch.basis)
        Phi, Gamma = step_matrices(A, b, self.spec.ts_s)
        return rollout(Phi, Gamma, self.start_state(batch, kind))

    def forward(self, batch: Batch, kind: str = "measured") -> torch.Tensor:
        """``simulate`` (so that ``torch.func.functional_call`` can evaluate the network with given parameters)."""
        return self.simulate(batch, kind)


# ----------------------------------------------------------------------------------------------
# identification
# ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class FitSettings:
    """Optimisation and initialisation settings (a retry may change them)."""

    # CHOICE: the specification writes the continuation rule for E = 1,200 (L_1200 against L_960, another 1,200 epochs);
    # the two endpoints and the continuation length are separate fields here, so a retry that changes E has to state
    # them (only a smoke run derives them, as 0.8 E and E).
    lr_max: float = 3e-2
    lr_min: float = 1e-3
    epochs: int = 1200
    compare_epoch: int = 960
    cont_epochs: int = 1200
    cont_lr: float = 1e-3
    cont_ratio: float = 0.99
    val_every: int = 10
    tau_min_s: float = 60.0
    tau_max_s: float = 3600.0
    a_logsd: float = 0.5
    b_median: float = 0.5
    b_logsd: float = 0.5
    k_mean: float = 1.0
    k_sd: float = 0.5
    l_sd: float = 0.5
    # Retry 1 of the RWTH identification: the range of the initial time constant of the hidden node
    # alone. Both unset (the default): the hidden node takes [tau_min_s, tau_max_s] like every other node. A network
    # without a hidden node ignores them.
    tau_hidden_min_s: float | None = None
    tau_hidden_max_s: float | None = None

    def __post_init__(self) -> None:
        """Both hidden-node bounds unset, or both set with 0 < min < max (finite); anything else raises. Every way of
        making settings (direct construction, ``from_dict``, ``smoke``, ``dataclasses.replace``) passes here."""
        lo, hi = self.tau_hidden_min_s, self.tau_hidden_max_s
        if lo is None and hi is None:
            return
        if lo is None or hi is None:
            raise ValueError(f"tau_hidden_min_s {lo!r} and tau_hidden_max_s {hi!r}: set both or neither")
        if not (math.isfinite(lo) and math.isfinite(hi) and 0.0 < lo < hi):
            raise ValueError(f"tau_hidden_min_s {lo!r}, tau_hidden_max_s {hi!r}: 0 < min < max (finite) is needed")

    def to_dict(self) -> dict[str, Any]:
        """The fields as a dict. The two hidden-node bounds are left out when unset, so that the dict of the default
        settings is the one written by the runs made before these fields existed; when set, both are written."""
        d = asdict(self)
        if self.tau_hidden_min_s is None and self.tau_hidden_max_s is None:
            del d["tau_hidden_min_s"], d["tau_hidden_max_s"]
        return d

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> "FitSettings":
        names = {f.name for f in fields(FitSettings)}
        bad = set(d) - names
        if bad:
            raise KeyError(f"unknown settings {sorted(bad)}")
        return FitSettings(**dict(d))

    def smoke(self, epochs: int) -> "FitSettings":
        """A truncated copy for a smoke run: E = ``epochs``, the comparison epoch at 0.8 E, continuation E epochs."""
        e = int(epochs)
        return FitSettings(**{**self.to_dict(), "epochs": e, "compare_epoch": max(1, int(round(0.8 * e))),
                              "cont_epochs": e})


def init_parameters(model: LPTN, seed: int, settings: FitSettings = FitSettings()) -> None:
    """The initialisation from ``numpy.random.default_rng(seed)``: tau_i log-uniform in
    [tau_min, tau_max]; exp(a_e) log-normal (median 1, log-sd a_logsd); C_i = tau_i x sum of exp(a_e) over the edges
    at node i; exp(b_e) log-normal (median b_median, log-sd b_logsd); k_im normal (k_mean, k_sd); l normal (0, l_sd).
    With ``tau_hidden_min_s`` / ``tau_hidden_max_s`` set, the hidden node's tau is log-uniform in that
    range instead, from the same uniform variate; every other draw is unchanged."""
    s = model.spec
    rng = np.random.default_rng(int(seed))
    # CHOICE: the specification fixes the distributions, not the order of the draws: tau (nodes), a (edges), b (edges),
    # k (nodes x basis, row-major), l, from one generator.
    # Per-node bounds in one call: the same n uniform variates are consumed in the same order as with scalar bounds,
    # so the hidden node's tau comes from its old variate mapped to its own range and no later draw moves.
    lo = np.full(s.n, math.log(settings.tau_min_s))
    hi = np.full(s.n, math.log(settings.tau_max_s))
    if s.hidden is not None and settings.tau_hidden_min_s is not None:
        h = s.index(s.hidden)
        lo[h], hi[h] = math.log(settings.tau_hidden_min_s), math.log(settings.tau_hidden_max_s)
    tau = np.exp(rng.uniform(lo, hi, s.n))
    a = rng.normal(0.0, settings.a_logsd, s.n_edges)
    b = rng.normal(math.log(settings.b_median), settings.b_logsd, s.n_edges)
    k = rng.normal(settings.k_mean, settings.k_sd, (s.n, len(s.basis)))
    l = rng.normal(0.0, settings.l_sd, 1) if s.hidden else None
    deg = np.zeros(s.n)
    ga = np.exp(a)
    for e, (i, j) in enumerate(s.pairs):
        deg[i] += ga[e]
        deg[j] += ga[e]
    for e, (i, _) in enumerate(s.bnd_edges):
        deg[i] += ga[len(s.pairs) + e]
    with torch.no_grad():
        model.c.copy_(torch.as_tensor(np.log(tau * deg)))
        model.a.copy_(torch.as_tensor(a))
        model.b.copy_(torch.as_tensor(b))
        model.k.copy_(torch.as_tensor(k))
        if model.l is not None:
            model.l.copy_(torch.as_tensor(l))


def measured_sse(model: LPTN, batch: Batch, kind: str = "measured") -> tuple[torch.Tensor, float]:
    """Sum of squared open-loop errors over the real samples and the measured nodes, and their count."""
    # CHOICE: the specification "over all samples of all training windows": sample 0 of a window is included (its error is
    # zero at the measured nodes by construction of the measured start); likewise in the Q objective.
    X = model.simulate(batch, kind)
    e = (X[..., model.meas_idx] - batch.y) * batch.mask.unsqueeze(-1)
    return (e * e).sum(), float(batch.mask.sum()) * len(model.meas_idx)


def rotor_sse(model: LPTN, batch: Batch, kind: str = "measured") -> tuple[torch.Tensor, float]:
    """Sum of squared open-loop rotor errors over the real samples, and their count."""
    X = model.simulate(batch, kind)
    e = (X[..., model.meas_idx[0]] - batch.y[..., 0]) * batch.mask
    return (e * e).sum(), float(batch.mask.sum())


def cosine_lr(u: int, n_updates: int, lr_max: float, lr_min: float) -> float:
    """Learning rate of update u = 0 .. n_updates - 1: cosine from lr_max (first update) to lr_min (last update)."""
    # CHOICE: the specification "cosine decay to 1e-3 over E = 1,200 epochs": the first update uses 3e-2, the last exactly 1e-3.
    if n_updates <= 1:
        return lr_max
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * u / (n_updates - 1)))


def _state(model: LPTN) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def fit(model: LPTN, train: Sequence[Batch], val: Sequence[Batch], settings: FitSettings = FitSettings(),
        log: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Identification: full-batch Adam on the mean squared open-loop error of the measured nodes over
    every sample of every training window (measured start), learning rate cosine lr_max -> lr_min over ``epochs``
    updates; L_e = the training loss with the parameters after e updates; if L_E < cont_ratio x L_compare the run
    continues once for ``cont_epochs`` updates at ``cont_lr`` with the optimiser state kept. Every ``val_every``
    updates the open-loop rotor MSE of the validation sessions (pooled, measured start) is computed; the parameters
    of the lowest one are the run's weights (``best_state``; the first epoch wins a tie).

    Returns a dict: status, epochs_run, continued, losses {e: L_e}, history rows, best_epoch, best_val_rotor_mse,
    best_state, final_state."""
    # CHOICE: the specification names Adam and its learning rates; the other Adam settings are the torch defaults (betas
    # 0.9 / 0.999, eps 1e-8, no weight decay).
    opt = torch.optim.Adam(list(model.parameters()), lr=settings.lr_max)
    n_train = sum(float(b.mask.sum()) * len(model.meas_idx) for b in train)
    n_val = sum(float(b.mask.sum()) for b in val)
    losses: dict[int, float] = {}
    history: list[dict[str, Any]] = []
    best: dict[str, Any] = {"epoch": None, "val": math.inf, "state": None}
    status = {"value": "done"}
    e_now = {"e": 0}

    def train_loss(grad: bool) -> float:
        total = 0.0
        if grad:
            opt.zero_grad(set_to_none=True)
        for b in train:
            with torch.set_grad_enabled(grad):
                sse, _ = measured_sse(model, b)
                if grad:
                    (sse / n_train).backward()
            total += float(sse.detach())
        return total / n_train

    def val_mse() -> float:
        with torch.no_grad():
            return sum(float(rotor_sse(model, b)[0]) for b in val) / n_val

    def phase(n_updates: int, lr_of: Callable[[int], float]) -> bool:
        for u in range(n_updates):
            lr = lr_of(u)
            for g in opt.param_groups:
                g["lr"] = lr
            loss = train_loss(True)
            losses[e_now["e"]] = loss
            if not math.isfinite(loss):
                # CHOICE: the specification has no clamp; a non-finite training loss ends the run as failed, the weights of
                # the best validated epoch so far (if any) are kept and the failure is recorded.
                status["value"] = f"failed: non-finite training loss with the parameters after epoch {e_now['e']}"
                return False
            opt.step()
            e_now["e"] += 1
            e = e_now["e"]
            row: dict[str, Any] = {"epoch": e, "lr": lr, "train_loss_before_update": loss}
            # CHOICE: validation every val_every epochs, epochs 10, 20, ... (the initial weights, epoch 0,
            # are not a candidate; the continuation's epochs are); the last update of a phase is also validated when
            # no epoch has been validated yet (only a smoke run with fewer than val_every epochs reaches this).
            if e % settings.val_every == 0 or (u == n_updates - 1 and best["epoch"] is None):
                v = val_mse()
                row["val_rotor_mse"] = v
                if v < best["val"]:
                    best.update(epoch=e, val=v, state=_state(model))
            history.append(row)
            if log is not None and (e % 100 == 0 or e == 1):
                log(f"epoch {e} lr {lr:.3g} loss {loss:.5g}" + (f" val {row['val_rotor_mse']:.5g}"
                                                                 if "val_rotor_mse" in row else ""))
        return True

    E = int(settings.epochs)
    ok = phase(E, lambda u: cosine_lr(u, E, settings.lr_max, settings.lr_min))
    continued = False
    if ok:
        losses[E] = train_loss(False)
        lc, le = losses.get(int(settings.compare_epoch)), losses[E]
        if lc is not None and math.isfinite(le) and le < settings.cont_ratio * lc:
            continued = True
            ok = phase(int(settings.cont_epochs), lambda u: settings.cont_lr)
            if ok:
                losses[e_now["e"]] = train_loss(False)
    return {"status": status["value"], "epochs_run": e_now["e"], "continued": continued,
            "loss_compare": losses.get(int(settings.compare_epoch)), "loss_end_main": losses.get(E),
            "loss_end": losses.get(e_now["e"]), "losses": losses, "history": history, "best_epoch": best["epoch"],
            "best_val_rotor_mse": best["val"] if best["epoch"] is not None else None, "best_state": best["state"],
            "final_state": _state(model), "n_train_values": n_train, "n_val_samples": n_val}


def stability(model: LPTN, batches: Sequence[Batch]) -> dict[str, Any]:
    """Largest eigenvalue of A_t over the real samples (a non-negative one is reported) and how many
    samples have one >= 0."""
    worst, n_bad, n_all = -math.inf, 0, 0
    with torch.no_grad():
        for b in batches:
            # The symmetric form is computed on the run's device, its eigenvalues on the processor (the specification
            # and 5): on a card the batched symmetric eigenvalue solver refuses a batch of the size of a Paderborn run
            # (CUSOLVER_STATUS_INVALID_VALUE at its buffer-size query, 1.5 million 4-by-4 matrices, torch 2.10 with
            # CUDA 12.8), and this report is no part of the fit. On a processor .cpu() returns the same tensor.
            lam = torch.linalg.eigvalsh(model.symmetric_form(b.nabs, b.basis).cpu())[..., -1]
            m = b.mask.cpu() > 0.5
            vals = lam[m]
            worst = max(worst, float(vals.max()))
            n_bad += int((vals >= 0).sum())
            n_all += int(m.sum())
    return {"max_eigenvalue_per_s": worst, "n_samples_eigenvalue_nonneg": n_bad, "n_samples": n_all,
            "unstable_at_some_sample": n_bad > 0}


# ----------------------------------------------------------------------------------------------
# the filter
# ----------------------------------------------------------------------------------------------
def k2_transition(Phi: torch.Tensor, Gamma: torch.Tensor, Psi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Augmented transition of K2: F = [Phi, Psi ; 0, 1], g = [Gamma ; 0] (the last row copies d)."""
    n = Phi.shape[-1]
    top = torch.cat([Phi, Psi.unsqueeze(-1)], dim=-1)
    last = torch.zeros(*Phi.shape[:-2], 1, n + 1, dtype=Phi.dtype, device=Phi.device)
    last[..., 0, n] = 1.0
    return torch.cat([top, last], dim=-2), torch.cat([Gamma, torch.zeros_like(Gamma[..., :1])], dim=-1)


def filter_system(model: LPTN, batch: Batch, variant: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Transition F [B, T, N, N], input g [B, T, N] (step t -> t + 1 with the inputs of step t) and measurement row
    h [N] of the filter variant K1 (temperatures) or K2 (+ the coolant offset d). No gradient (the network is fixed)."""
    s = model.spec
    if s.sensor is None:
        raise ValueError(f"{s.name} has no sensor: no filter")
    with torch.no_grad():
        A, b, ccol = model.system(batch.nabs, batch.tbnd, batch.basis, coolant_column=True)
        h = torch.zeros(s.n + (1 if variant == "K2" else 0), dtype=A.dtype, device=A.device)
        h[s.index(s.sensor)] = 1.0
        if variant == "K1":
            Phi, Gamma = step_matrices(A, b, s.ts_s)
            return Phi, Gamma, h
        if variant == "K2":
            Phi, Gamma, Psi = step_matrices(A, b, s.ts_s, extra=ccol)
            F, g = k2_transition(Phi, Gamma, Psi)
            return F, g, h
    raise ValueError(f"unknown variant {variant!r}")


def filter_start(model: LPTN, batch: Batch, variant: str, start: str, r: float = R_SENSOR,
                 sigma0: float | None = None) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """(x0, P0 [B, N, N], assimilate_z0). Measured: x_{0|0} = the measured start (d = 0),
    P_{0|0} = diag(r for the measured nodes, (5 K)^2 for the hidden node, (5 K)^2 for d), z_0 not assimilated again.
    Zero: prior x_{0|-1} = the zero start (d = 0), P_{0|-1} = sigma0^2 I for the temperatures and (5 K)^2 for d,
    then the update with z_0."""
    s = model.spec
    with torch.no_grad():
        x0 = model.start_state(batch, start)
    if start == "measured":
        diag = [r if node in s.measured else P0_UNMEASURED for node in s.nodes]
        assimilate = False
    elif start == "zero":
        if sigma0 is None:
            raise ValueError("the zero start needs sigma0")
        diag = [float(sigma0) ** 2] * s.n
        assimilate = True
    else:
        raise ValueError(f"unknown start {start!r}")
    if variant == "K2":
        x0 = torch.cat([x0, torch.zeros_like(x0[:, :1])], dim=-1)
        diag = diag + [P0_UNMEASURED]
    P0 = torch.diag(torch.as_tensor(diag, dtype=x0.dtype, device=x0.device)).expand(x0.shape[0], -1, -1).clone()
    return x0.detach(), P0, assimilate


def kalman_filter(F: torch.Tensor, g: torch.Tensor, h: torch.Tensor, z: torch.Tensor, x0: torch.Tensor,
                  P0: torch.Tensor, r: float, q_step: torch.Tensor, assimilate_z0: bool
                  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Linear time-varying Kalman filter (one scalar measurement z_t = h x_t + v_t, v ~ N(0, r);
    w_t ~ N(0, q_step), q_step [N] (diagonal) or [N, N]; covariance update in Joseph form).

    Time line: x_{0|0} = x0, P_{0|0} = P0 when ``assimilate_z0`` is False (measured start: z_0 is in the start already);
    otherwise (x0, P0) is the prior x_{0|-1}, P_{0|-1} and z_0 is assimilated once. For t >= 1: prediction with F[t-1],
    g[t-1] (the inputs of step t - 1), then the update with z_t.

    Returns (xf, xp) [B, T, N]: the filtered estimate x_{t|t} (F) and the one-step prediction x_{t|t-1} (P); at t = 0
    xp is x0 (the start under the measured start, the prior under the zero start)."""
    B, T, N = g.shape
    Q = torch.diag(q_step) if q_step.dim() == 1 else q_step
    eye = torch.eye(N, dtype=g.dtype, device=g.device)

    def update(x: torch.Tensor, P: torch.Tensor, zt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        Ph = torch.matmul(P, h)                                   # [B, N]
        s = torch.matmul(Ph, h) + r                               # [B]
        K = Ph / s.unsqueeze(-1)                                  # [B, N]
        x = x + K * (zt - torch.matmul(x, h)).unsqueeze(-1)
        IKH = eye - K.unsqueeze(-1) * h                           # [B, N, N]
        P = torch.matmul(torch.matmul(IKH, P), IKH.transpose(-1, -2)) + r * K.unsqueeze(-1) * K.unsqueeze(-2)
        return x, P

    x, P = x0, P0
    xp = [x0]
    Fs, gs, zs = F.unbind(1), g.unbind(1), z.unbind(1)
    if assimilate_z0:
        x, P = update(x, P, zs[0])
    xf = [x]
    for t in range(1, T):
        Ft = Fs[t - 1]
        x = torch.matmul(Ft, x.unsqueeze(-1)).squeeze(-1) + gs[t - 1]
        P = torch.matmul(torch.matmul(Ft, P), Ft.transpose(-1, -2)) + Q
        xp.append(x)
        x, P = update(x, P, zs[t])
        xf.append(x)
    return torch.stack(xf, dim=1), torch.stack(xp, dim=1)


@dataclass
class FilterProblem:
    """One batch of cycles for the Q search: the filter arrays, the start and the rotor labels (rotor = state 0)."""

    F: torch.Tensor
    g: torch.Tensor
    h: torch.Tensor
    z: torch.Tensor
    x0: torch.Tensor
    P0: torch.Tensor
    assimilate_z0: bool
    y_rotor: torch.Tensor
    mask: torch.Tensor
    info: dict[str, Any] = field(default_factory=dict)


def merge_problems(problems: Sequence[FilterProblem]) -> FilterProblem:
    """One batched problem from several (each padded to the longest by repeating its last step, the padded samples
    with mask 0): one filter pass serves them all and the pooled objective is unchanged."""
    p0 = problems[0]
    if any(p.assimilate_z0 != p0.assimilate_z0 or not torch.equal(p.h, p0.h) for p in problems):
        raise ValueError("problems with different starts or measurement rows")
    T = max(p.g.shape[1] for p in problems)

    def pad(t: torch.Tensor, zero: bool = False) -> torch.Tensor:
        if t.shape[1] == T:
            return t
        rep = t[:, -1:].expand(t.shape[0], T - t.shape[1], *t.shape[2:])
        return torch.cat([t, torch.zeros_like(rep) if zero else rep], dim=1)

    return FilterProblem(torch.cat([pad(p.F) for p in problems]), torch.cat([pad(p.g) for p in problems]), p0.h,
                         torch.cat([pad(p.z) for p in problems]), torch.cat([p.x0 for p in problems]),
                         torch.cat([p.P0 for p in problems]), p0.assimilate_z0,
                         torch.cat([pad(p.y_rotor) for p in problems]),
                         torch.cat([pad(p.mask, zero=True) for p in problems]), {"merged": [p.info for p in problems]})


def filter_sse(p: FilterProblem, logq: torch.Tensor, ts: float, r: float = R_SENSOR) -> torch.Tensor:
    """Sum of squared rotor errors of estimate (F) over the real samples of one problem, Q = diag(exp(logq)) in
    K^2/s, w ~ N(0, ts Q)."""
    xf, _ = kalman_filter(p.F, p.g, p.h, p.z, p.x0, p.P0, r, ts * torch.exp(logq), p.assimilate_z0)
    e = (xf[..., 0] - p.y_rotor) * p.mask
    return (e * e).sum()


def tune_q(problems: Sequence[FilterProblem], ts: float, r: float = R_SENSOR, starts: Sequence[float] = Q_STARTS,
           lr: float = 0.05, iters: int = 300, log: Callable[[str], None] | None = None) -> dict[str, Any]:
    """The Q search: Adam on log q through the filter, ``iters`` updates at the learning rate ``lr``
    from every start (every q_i equal to the start); the objective is the rotor MSE of estimate (F) pooled over every
    real sample of every problem; the lowest final objective (with the parameters after the last update) wins.

    the specification: the same search for the extended filter K3 when the problems are ``K3Problem`` (objective
    ``filter_sse_k3``); a start may then be a sequence with one value per noise term (``k3_starts``: the temperatures,
    then q_theta). For problems of K1 and K2 and float starts nothing differs."""
    n_total = sum(float(p.mask.sum()) for p in problems)
    k3 = isinstance(problems[0], K3Problem)
    if any(isinstance(p, K3Problem) != k3 for p in problems):
        raise ValueError("problems of K3 and of K1 / K2 in one search")
    if k3:
        N = problems[0].n_states
        dev, dt = problems[0].z.device, problems[0].z.dtype
        sse_of: Callable[..., torch.Tensor] = filter_sse_k3
    else:
        N = problems[0].F.shape[-1]
        dev, dt = problems[0].F.device, problems[0].F.dtype
        sse_of = filter_sse
    results = []
    for q0 in starts:
        if isinstance(q0, (tuple, list)):
            if len(q0) != N:
                raise ValueError(f"a start of {len(q0)} values for {N} noise terms")
            logq = torch.tensor([math.log(v) for v in q0], dtype=dt, device=dev, requires_grad=True)
            tag = "(" + ", ".join(f"{v:g}" for v in q0) + ")"
        else:
            logq = torch.full((N,), math.log(q0), dtype=dt, device=dev, requires_grad=True)
            tag = f"{q0:g}"
        # CHOICE: the specification fixes the learning rate and the number of iterations; the other Adam settings are the
        # torch defaults (betas 0.9 / 0.999, eps 1e-8) and the learning rate is constant.
        opt = torch.optim.Adam([logq], lr=lr)
        hist = []
        for it in range(int(iters)):
            opt.zero_grad(set_to_none=True)
            total = 0.0
            for p in problems:
                sse = sse_of(p, logq, ts, r)
                (sse / n_total).backward()
                total += float(sse.detach())
            hist.append(total / n_total)
            opt.step()
            if log is not None and (it % 50 == 0 or it == iters - 1):
                log(f"q0 {tag} iteration {it} objective {total / n_total:.6g}")
        with torch.no_grad():
            final = sum(float(sse_of(p, logq, ts, r)) for p in problems) / n_total
        results.append({"q_start": list(q0) if isinstance(q0, (tuple, list)) else q0,
                        "q_final": torch.exp(logq.detach()).cpu().tolist(), "objective_final": final,
                        "objective_history": hist})
    w = winner_of(results)
    return {"starts": results, "winner": w, "q": results[w]["q_final"], "objective": results[w]["objective_final"],
            "lr": lr, "iters": int(iters), "n_samples": n_total, "r": r, "ts_s": ts}


def winner_of(results: Sequence[Mapping[str, Any]]) -> int:
    """The winner rule of the Q search (``tune_q``): the index of the start with the lowest
    final objective (``objective_final``). A non-finite final objective never wins; a tie goes to the earlier start."""
    # CHOICE: a non-finite final objective never wins; a tie goes to the earlier start.
    key = [r_["objective_final"] if math.isfinite(r_["objective_final"]) else math.inf for r_ in results]
    return int(np.argmin(key))


# ----------------------------------------------------------------------------------------------
# the extended filter K3
# ----------------------------------------------------------------------------------------------
@dataclass
class K3System:
    """What the K3 transition of every step of a batch needs, with the network fixed: ts A_t
    [B, T, n, n], ts b_t [B, T, n], ts c_t [B, T, n] with c_t = C^-1 g_c(n_t) (the coolant column: g_ic of every node
    over its capacity), ts c_t T_c,t [B, T, n], the measurement row h = [H, 0] [n + 1] and the step ts (s)."""

    tsA: torch.Tensor
    tsb: torch.Tensor
    tsc: torch.Tensor
    tscT: torch.Tensor
    h: torch.Tensor
    ts: float

    @property
    def n(self) -> int:
        return int(self.tsA.shape[-1])


def k3_system(model: LPTN, batch: Batch) -> K3System:
    """The pieces of the K3 transition (``K3System``) of one batch. No gradient (the network is fixed)."""
    s = model.spec
    if s.sensor is None:
        raise ValueError(f"{s.name} has no sensor: no filter")
    with torch.no_grad():
        A, b, ccol = model.system(batch.nabs, batch.tbnd, batch.basis, coolant_column=True)
        ts = float(s.ts_s)
        h = torch.zeros(s.n + 1, dtype=A.dtype, device=A.device)
        h[s.index(s.sensor)] = 1.0
        return K3System(ts * A, ts * b, ts * ccol, ts * ccol * batch.tbnd[..., 0].unsqueeze(-1), h, ts)


def k3_step(tsA: torch.Tensor, tsb: torch.Tensor, tsc: torch.Tensor, tscT: torch.Tensor, theta: torch.Tensor
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The exact frozen-input step at theta and its derivative with respect to theta, for one
    step of a batch (``tsA`` [..., n, n], ``tsb``, ``tsc``, ``tscT`` [..., n], ``theta`` [...]).

    A(theta) = A - (exp(theta) - 1) diag(c), b(theta) = b + (exp(theta) - 1) c T_c, M(theta) = ts [A(theta), b(theta) ;
    0, 0], expm(M) = [Phi, Gamma ; 0, 1]. With dM = dM/dtheta = ts [-exp(theta) diag(c), exp(theta) c T_c ; 0, 0], one
    matrix exponential of the block form gives both: expm([M, dM ; 0, M]) = [expm(M), dexpm(M)/dtheta ; 0, expm(M)].
    Returns Phi [..., n, n], Gamma [..., n], dPhi/dtheta [..., n, n], dGamma/dtheta [..., n]."""
    n = tsA.shape[-1]
    k = n + 1
    e = torch.exp(theta).unsqueeze(-1)
    em1 = torch.expm1(theta).unsqueeze(-1)                   # exp(theta) - 1
    Mx = tsA - torch.diag_embed(em1 * tsc)
    Mb = (tsb + em1 * tscT).unsqueeze(-1)
    dMx = -torch.diag_embed(e * tsc)
    dMb = (e * tscT).unsqueeze(-1)
    lead = tsA.shape[:-2]
    zk = torch.zeros(*lead, n, k, dtype=tsA.dtype, device=tsA.device)
    zr = torch.zeros(*lead, 1, 2 * k, dtype=tsA.dtype, device=tsA.device)
    big = torch.cat([torch.cat([Mx, Mb, dMx, dMb], dim=-1), zr, torch.cat([zk, Mx, Mb], dim=-1), zr], dim=-2)
    E = torch.linalg.matrix_exp(big)
    return E[..., :n, :n], E[..., :n, n], E[..., :n, k:k + n], E[..., :n, k + n]


def k3_transition(tsA: torch.Tensor, tsb: torch.Tensor, tsc: torch.Tensor, tscT: torch.Tensor, x: torch.Tensor
                  ) -> tuple[torch.Tensor, torch.Tensor]:
    """One K3 step at the estimate ``x`` = (temperatures, theta) [..., n + 1]: the mean
    (Phi(theta) T + Gamma(theta), theta) and the Jacobian J = [Phi(theta), j ; 0, 1] with j = dPhi/dtheta T +
    dGamma/dtheta, both at ``x``."""
    n = tsA.shape[-1]
    temp, th = x[..., :n], x[..., n]
    Phi, Gam, dPhi, dGam = k3_step(tsA, tsb, tsc, tscT, th)
    mean = torch.matmul(Phi, temp.unsqueeze(-1)).squeeze(-1) + Gam
    j = torch.matmul(dPhi, temp.unsqueeze(-1)).squeeze(-1) + dGam
    last = torch.zeros(*Phi.shape[:-2], 1, n + 1, dtype=Phi.dtype, device=Phi.device)
    last[..., 0, n] = 1.0
    J = torch.cat([torch.cat([Phi, j.unsqueeze(-1)], dim=-1), last], dim=-2)
    return torch.cat([mean, th.unsqueeze(-1)], dim=-1), J


def ekf_k3(ks: K3System, z: torch.Tensor, x0: torch.Tensor, P0: torch.Tensor, r: float, q_step: torch.Tensor,
           assimilate_z0: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """The extended Kalman filter K3 (one scalar measurement z_t = [H, 0] x_t + v_t, v ~ N(0, r);
    w_t ~ N(0, q_step), q_step [n + 1] (diagonal: ts Q, then ts q_theta) or [n + 1, n + 1]; covariance update in
    Joseph form).

    Prediction from t - 1 with the inputs of step t - 1, at the filtered estimate: the mean by the exact step at
    theta^_{t-1|t-1}, the covariance J P J^T + q_step with the Jacobian of ``k3_transition`` (recomputed at every
    step). Time line as ``kalman_filter``: x_{0|0} = x0, P_{0|0} = P0 when ``assimilate_z0`` is False (measured start),
    otherwise (x0, P0) is the prior and z_0 is assimilated once.

    Returns (xf, xp) [B, T, n + 1]: the filtered estimate x_{t|t} (F) and the one-step prediction x_{t|t-1} (P); at
    t = 0 xp is x0."""
    B, T, n = ks.tsb.shape
    N = n + 1
    Q = torch.diag(q_step) if q_step.dim() == 1 else q_step
    eye = torch.eye(N, dtype=ks.tsb.dtype, device=ks.tsb.device)
    h = ks.h

    def update(x: torch.Tensor, P: torch.Tensor, zt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        Ph = torch.matmul(P, h)                                   # [B, N]
        s = torch.matmul(Ph, h) + r                               # [B]
        K = Ph / s.unsqueeze(-1)                                  # [B, N]
        x = x + K * (zt - torch.matmul(x, h)).unsqueeze(-1)
        IKH = eye - K.unsqueeze(-1) * h                           # [B, N, N]
        P = torch.matmul(torch.matmul(IKH, P), IKH.transpose(-1, -2)) + r * K.unsqueeze(-1) * K.unsqueeze(-2)
        return x, P

    x, P = x0, P0
    xp = [x0]
    As, bs, cs, cTs, zs = ks.tsA.unbind(1), ks.tsb.unbind(1), ks.tsc.unbind(1), ks.tscT.unbind(1), z.unbind(1)
    if assimilate_z0:
        x, P = update(x, P, zs[0])
    xf = [x]
    for t in range(1, T):
        x, J = k3_transition(As[t - 1], bs[t - 1], cs[t - 1], cTs[t - 1], x)
        P = torch.matmul(torch.matmul(J, P), J.transpose(-1, -2)) + Q
        xp.append(x)
        x, P = update(x, P, zs[t])
        xf.append(x)
    return torch.stack(xf, dim=1), torch.stack(xp, dim=1)


def filter_start_k3(model: LPTN, batch: Batch, start: str, r: float = R_SENSOR, sigma0: float | None = None
                    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """(x0, P0 [B, n + 1, n + 1], assimilate_z0) of K3: the temperatures as in ``filter_start`` of K1, theta^ = 0 with the variance ``P0_THETA`` under both starts, zero cross terms."""
    x0, P0, assim = filter_start(model, batch, "K1", start, r, sigma0)
    B, n = x0.shape
    x = torch.cat([x0, torch.zeros_like(x0[:, :1])], dim=-1)
    P = torch.zeros(B, n + 1, n + 1, dtype=P0.dtype, device=P0.device)
    P[:, :n, :n] = P0
    P[:, n, n] = P0_THETA
    return x, P, assim


def k3_starts(n: int) -> tuple[tuple[float, ...], ...]:
    """The three starting points of the K3 search: every temperature q_i at the value of ``Q_STARTS``,
    q_theta at the value of ``Q_THETA_STARTS`` of the same place."""
    return tuple(tuple([float(q)] * int(n) + [float(qt)]) for q, qt in zip(Q_STARTS, Q_THETA_STARTS))


@dataclass
class K3Problem:
    """One batch of cycles for the K3 search: the transition pieces, the start and the rotor labels (rotor = state
    0)."""

    sys: K3System
    z: torch.Tensor
    x0: torch.Tensor
    P0: torch.Tensor
    assimilate_z0: bool
    y_rotor: torch.Tensor
    mask: torch.Tensor
    info: dict[str, Any] = field(default_factory=dict)

    @property
    def n_states(self) -> int:
        return self.sys.n + 1


def merge_k3_problems(problems: Sequence[K3Problem]) -> K3Problem:
    """One batched K3 problem from several (each padded to the longest by repeating its last step, the padded samples
    with mask 0), as ``merge_problems``."""
    p0 = problems[0]
    if any(p.assimilate_z0 != p0.assimilate_z0 or not torch.equal(p.sys.h, p0.sys.h) or p.sys.ts != p0.sys.ts
           for p in problems):
        raise ValueError("problems with different starts, measurement rows or steps")
    T = max(p.z.shape[1] for p in problems)

    def pad(t: torch.Tensor, zero: bool = False) -> torch.Tensor:
        if t.shape[1] == T:
            return t
        rep = t[:, -1:].expand(t.shape[0], T - t.shape[1], *t.shape[2:])
        return torch.cat([t, torch.zeros_like(rep) if zero else rep], dim=1)

    sys = K3System(*(torch.cat([pad(getattr(p.sys, k)) for p in problems]) for k in ("tsA", "tsb", "tsc", "tscT")),
                   p0.sys.h, p0.sys.ts)
    return K3Problem(sys, torch.cat([pad(p.z) for p in problems]), torch.cat([p.x0 for p in problems]),
                     torch.cat([p.P0 for p in problems]), p0.assimilate_z0,
                     torch.cat([pad(p.y_rotor) for p in problems]),
                     torch.cat([pad(p.mask, zero=True) for p in problems]), {"merged": [p.info for p in problems]})


def filter_sse_k3(p: K3Problem, logq: torch.Tensor, ts: float, r: float = R_SENSOR) -> torch.Tensor:
    """Sum of squared rotor errors of estimate (F) of K3 over the real samples of one problem; ``logq`` [n + 1] the
    logarithms of the temperature q_i (K^2/s) and of q_theta (1/s), w ~ N(0, ts diag(exp(logq)))."""
    xf, _ = ekf_k3(p.sys, p.z, p.x0, p.P0, r, ts * torch.exp(logq), p.assimilate_z0)
    e = (xf[..., 0] - p.y_rotor) * p.mask
    return (e * e).sum()
