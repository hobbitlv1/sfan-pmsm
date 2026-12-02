"""Thermal Neural Network (TNN) reference port.

Re-implementation of ``TNNCell`` / ``DiffEqLayer`` from the public notebook ``TNN_pytorch.ipynb`` of
https://github.com/wkirgsn/thermal-nn (W. Kirchgässner, O. Wallscheid, J. Böcker, "Thermal neural
networks: Lumped-parameter thermal modeling with state-space machine learning", Engineering Applications
of Artificial Intelligence 117, 2023; code under the MIT licence, (c) the thermal-nn authors). The
notebook itself was only read, never executed; the equations below follow it exactly.

Cell (per step, Ts = 0.5 s; all temperatures / 200, other inputs max-abs scaled)::

    temps  = [h (4 target nodes), T_c, T_a]                                   6 nodes
    z      = [x_t, h]                                                         inputs + previous state
    g      = |sigmoid(W_g z + b_g)|                     15 = 6*5/2 conductances, one per node pair
    P      = |W_2 tanh(W_1 z + b_1) + b_2|              4 power losses (16 hidden units)
    q_i    = sum_j g_{adj(i, j)} (temps_j - h_i)        heat flow into node i
    h'     = clip(h + Ts exp(c) (q + P), -1, 5)         explicit Euler, c = learnable log inverse capacitances
    output = h  (the state BEFORE the update: yhat_t depends on inputs up to t - 1 and on h_0)

``c`` ~ N(-9.2, 0.5) at init; ``adj`` is the symmetric pair-index matrix of the notebook (diagonal ->
index 0, harmless because the self-difference is 0) cropped to the 4 target rows.

Training protocol of the notebook (kept): Adam lr 1e-3, 100 epochs, lr halved at epoch 75, TBPTT of 512
steps over ONE batch holding every training profile (right-padded), state carried (detached) across
chunks and re-initialised at t = 0 of every epoch, loss = sum over targets of the squared error
weighted by the sample mask and divided by the number of real samples in the chunk. Deviations: torque
is not an input, max-abs scales come from the fold's training profiles (not the whole
dataset), and two initialisation protocols: ``oracle`` (h_0 = measured temperatures at t = 0, as the
authors) and ``cold`` (h_0 = coolant(0) for all four nodes).
"""

from __future__ import annotations

from typing import List, Sequence

import numpy as np
import torch
from torch import Tensor, nn

TEMP_SCALE: float = 200.0
INPUT_NAMES: tuple[str, ...] = ("u_d", "u_q", "i_d", "i_q", "motor_speed", "coolant", "ambient", "i_s", "u_s")
TEMPERATURE_INPUTS: tuple[str, ...] = ("coolant", "ambient")


def adjacency_index(n_temps: int, n_targets: int) -> np.ndarray:
    """Pair-index matrix of the notebook: upper triangle numbered 0..n_conds-1, symmetrised, first rows."""
    adj = np.zeros((n_temps, n_temps), dtype=np.int64)
    triu = np.triu_indices(n_temps, 1)
    adj[triu] = np.arange(len(triu[0]))
    adj = adj + adj.T
    return adj[:n_targets, :]


class TNNCell(nn.Module):
    """One explicit-Euler step of the TNN (see the module docstring)."""

    def __init__(self, n_inputs: int, temp_idx: Sequence[int], n_targets: int = 4, hidden: int = 16,
                 ts: float = 0.5) -> None:
        super().__init__()
        self.sample_time = float(ts)
        self.output_size = int(n_targets)
        n_temps = n_targets + len(temp_idx)
        n_conds = n_temps * (n_temps - 1) // 2
        self.caps = nn.Parameter(torch.empty(n_targets))
        nn.init.normal_(self.caps, mean=-9.2, std=0.5)
        self.conductance_net = nn.Sequential(nn.Linear(n_inputs + n_targets, n_conds), nn.Sigmoid())
        self.ploss = nn.Sequential(nn.Linear(n_inputs + n_targets, hidden), nn.Tanh(), nn.Linear(hidden, n_targets))
        self.register_buffer("temp_idx", torch.tensor(list(temp_idx), dtype=torch.int64))
        self.register_buffer("adj", torch.from_numpy(adjacency_index(n_temps, n_targets)))

    def forward(self, inp: Tensor, hidden: Tensor) -> tuple[Tensor, Tensor]:
        prev_out = hidden
        temps = torch.cat([prev_out, inp[:, self.temp_idx]], dim=1)
        sub_nn_inp = torch.cat([inp, prev_out], dim=1)
        conducts = torch.abs(self.conductance_net(sub_nn_inp))
        power_loss = torch.abs(self.ploss(sub_nn_inp))
        temp_diffs = torch.sum((temps.unsqueeze(1) - prev_out.unsqueeze(-1)) * conducts[:, self.adj], dim=-1)
        out = prev_out + self.sample_time * torch.exp(self.caps) * (temp_diffs + power_loss)
        return prev_out, torch.clip(out, -1.0, 5.0)


class TNN(nn.Module):
    """Unrolled TNN (the notebook's ``DiffEqLayer``), batch-first: x [B, T, F], h0 [B, 4] -> ([B, T, 4], h_T)."""

    def __init__(self, n_inputs: int = len(INPUT_NAMES), temp_idx: Sequence[int] = (5, 6), n_targets: int = 4,
                 hidden: int = 16, ts: float = 0.5) -> None:
        super().__init__()
        self.cell = TNNCell(n_inputs, temp_idx, n_targets, hidden, ts)

    def forward(self, x: Tensor, h0: Tensor) -> tuple[Tensor, Tensor]:
        inputs = x.unbind(1)
        outputs: List[Tensor] = []
        state = h0
        for i in range(len(inputs)):
            out, state = self.cell(inputs[i], state)
            outputs.append(out)
        return torch.stack(outputs, dim=1), state


def scripted(model: TNN) -> nn.Module:
    """``torch.jit.script`` the model (as the notebook does); falls back to eager if scripting fails."""
    try:
        return torch.jit.script(model)
    except Exception:  # pragma: no cover - TorchScript availability differs across torch versions
        return model


def tnn_inputs(raw: np.ndarray, scales: dict[str, float], columns: Sequence[str]) -> np.ndarray:
    """Model inputs [T, 9] of one cached profile: temperatures / 200, the rest / training max-abs."""
    col = {c: i for i, c in enumerate(columns)}
    x = np.asarray(raw, dtype=np.float64)
    der = {"i_s": np.hypot(x[:, col["i_d"]], x[:, col["i_q"]]), "u_s": np.hypot(x[:, col["u_d"]], x[:, col["u_q"]])}
    out = []
    for n in INPUT_NAMES:
        v = der[n] if n in der else x[:, col[n]]
        out.append(v / (TEMP_SCALE if n in TEMPERATURE_INPUTS else scales[n]))
    return np.stack(out, axis=1).astype(np.float32)


def initial_state(raw: np.ndarray, init: str, columns: Sequence[str], targets: Sequence[str]) -> np.ndarray:
    """h_0 [4] (scaled): ``oracle`` = measured targets at t = 0; ``cold`` = coolant(0) for every node."""
    col = {c: i for i, c in enumerate(columns)}
    if init == "oracle":
        v = np.array([raw[0, col[t]] for t in targets], dtype=np.float64)
    elif init == "cold":
        v = np.full(len(targets), float(raw[0, col["coolant"]]))
    else:
        raise ValueError(f"unknown init {init!r} (oracle|cold)")
    return (v / TEMP_SCALE).astype(np.float32)
