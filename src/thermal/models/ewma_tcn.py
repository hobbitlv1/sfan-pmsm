"""EWMA-TCN anchor: reproduction of the two-head residual TCN of Kirchgässner et al., "Estimating
Electric Motor Temperatures With Deep Residual Machine Learning", IEEE TPEL 36(7), 2021 (§V-B, Fig. 6).

Input: windows [B, L = 32, 108] of the z-scored TPEL feature set (12 channels: u_d, u_q, i_d, i_q, n,
T_c, T_a, u_s, i_s, S_el = u_s i_s, i_s w, S_el w; raw + EWMA + EW-std at spans 840/1320/3360/6360,
``thermal.models.baselines.ewma_features``). Architecture (paper: "one shared convolution block of 16
kernels of filter size 2 ... two convolution blocks of 16 dilated kernels of filter size 2 each for the
stator and rotor part ... three-neuron layer for three stator signals and ... one-neuron layer"):

    shared  ResBlock(108 -> 16, k = 2, dilations (1, 2))      causal conv -> ReLU -> causal conv -> ReLU
                                                              + 1x1-conv skip, ReLU after the sum
    rotor   ResBlock(16 -> 16, k = 2, dilations (4, 8)) -> last time step -> Linear(16, 1)   -> pm
    stator  ResBlock(16 -> 16, k = 2, dilations (4, 8)) -> last time step -> Linear(16, 3)   -> sw, st, sy

Receptive field 1 + sum (k - 1) d = 16 samples (8 s) inside the 32-sample window; 7,924 parameters
("around 7 k" in the paper). The paper's regularisation (L2, dropout) is not recoverable from the text,
so none is used. Output order = ``TARGET_COLUMNS`` (pm, stator_winding, stator_tooth, stator_yoke), in
z-scored target units. Stateless: all memory comes from the EWMA features (whose warm-up at the
profile start is the model's documented weak point).
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn


class CausalConv1d(nn.Module):
    """Causal dilated conv on channels-last input [B, L, C] -> [B, L, C'] (left zero-padding (k - 1) d).

    Holds a standard ``nn.Conv1d`` parameter set (weight [C', C, k], bias [C'], PyTorch default init) but
    evaluates it as a sum of k shifted matmuls, y_t = b + sum_j W[:, :, j] x_{t - (k - 1 - j) d}, which is
    the same function and ~7-10x faster on the CPU than ``nn.Conv1d`` with dilation at these sizes.
    """

    def __init__(self, c_in: int, c_out: int, kernel: int = 2, dilation: int = 1) -> None:
        super().__init__()
        self.kernel, self.dilation = int(kernel), int(dilation)
        self.conv = nn.Conv1d(c_in, c_out, kernel, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        L = x.shape[1]
        w = self.conv.weight
        out = self.conv.bias
        for j in range(self.kernel):
            shift = (self.kernel - 1 - j) * self.dilation
            xs = x if shift == 0 else nn.functional.pad(x, (0, 0, shift, 0))[:, :L]
            out = out + xs @ w[:, :, j].T
        return out


class ResBlock(nn.Module):
    """Two causal convs with ReLU and a residual path (1x1 conv when the channel count changes);
    channels-last [B, L, C]."""

    def __init__(self, c_in: int, c_out: int, kernel: int = 2, dilations: Sequence[int] = (1, 2)) -> None:
        super().__init__()
        d1, d2 = dilations
        self.c1 = CausalConv1d(c_in, c_out, kernel, d1)
        self.c2 = CausalConv1d(c_out, c_out, kernel, d2)
        self.skip = CausalConv1d(c_in, c_out, 1, 1) if c_in != c_out else nn.Identity()
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.c2(self.act(self.c1(x))))
        return self.act(h + self.skip(x))


class EwmaTCN(nn.Module):
    """Two-head residual TCN; ``forward(x [B, L, F]) -> [B, 4]`` (pm first, then the three stator targets)."""

    def __init__(self, n_in: int = 108, channels: int = 16, kernel: int = 2,
                 shared_dilations: Sequence[int] = (1, 2), head_dilations: Sequence[int] = (4, 8)) -> None:
        super().__init__()
        self.shared = ResBlock(n_in, channels, kernel, shared_dilations)
        self.rotor = ResBlock(channels, channels, kernel, head_dilations)
        self.stator = ResBlock(channels, channels, kernel, head_dilations)
        self.out_rotor = nn.Linear(channels, 1)
        self.out_stator = nn.Linear(channels, 3)
        self.receptive_field = 1 + (kernel - 1) * (sum(shared_dilations) + sum(head_dilations))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.shared(x)                                       # [B, L, C]
        r = self.rotor(h)[:, -1]
        s = self.stator(h)[:, -1]
        return torch.cat([self.out_rotor(r), self.out_stator(s)], dim=1)


def n_params(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
