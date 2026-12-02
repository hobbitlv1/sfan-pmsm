"""Group-DRO profile weights q_p ~ exp(eta * L_p), EMA-smoothed per profile id (the specification V1).

Groups are profiles (measurement sessions), identified by their ``profile_id`` (2 ... 81 in
``measures_v2.csv``). ``GroupDRO`` keeps one running statistic per id::

    S_g <- ema * S_g + (1 - ema) * L_g      on every training batch that contains profile g
    S_g <- L_g                              the first time g is seen (no bias towards 0)

and turns the statistics of the profiles in the current batch into weights::

    q_p = |V| * softmax_{p in V}(eta * S_p)       (sum over the valid profiles V of the batch = |V|)

which multiply the per-profile losses before the average over profiles, so
(1/|V|) sum_p q_p L_p is a convex combination that emphasises the worst profiles; eta -> 0 gives the
plain average (q = 1), eta -> inf the batch's worst profile. Order (Sagawa et al. 2020, online
group DRO): the statistic is updated with the current batch first, then the weights are computed.
Statistics and weights are detached (no gradient through q).

Statistic L_p: the plan writes L-inf_p. On *training labels* the raw L-inf is dominated by the 2-8 K
telemetry glitches, so a profile with one spike would hold the largest weight for
ever; the composite loss therefore feeds the spike-masked smooth max SM(|e_pm|) in K by default
(config ``dro.statistic: smooth_max``; ``linf`` = spike-masked exact max). eta is in K^-1.

Batch size B is per call; ``n_groups`` must exceed the largest profile id (default 128). In eval
mode (``module.eval()``) the statistics are not updated; unseen ids then use the current value.
``plain_average_weights`` is the fallback (all ones on valid profiles) used when DRO is disabled or
no profile ids are given.
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor, nn


def plain_average_weights(valid: Tensor, dtype: torch.dtype = torch.float32) -> Tensor:
    """Fallback weights: 1 on valid profiles, 0 on empty lanes ([B])."""
    return valid.to(dtype)


class GroupDRO(nn.Module):
    """EMA-smoothed group-DRO weights over profiles (module docstring)."""

    stat: Tensor
    seen: Tensor

    def __init__(self, n_groups: int = 128, eta: float = 0.25, ema: float = 0.9, enabled: bool = True) -> None:
        super().__init__()
        if n_groups <= 0:
            raise ValueError("n_groups must be > 0")
        if eta < 0:
            raise ValueError("eta must be >= 0")
        if not 0.0 <= ema < 1.0:
            raise ValueError("ema must be in [0, 1)")
        self.n_groups = int(n_groups)
        self.eta = float(eta)
        self.ema = float(ema)
        self.enabled = bool(enabled)
        self.register_buffer("stat", torch.zeros(self.n_groups, dtype=torch.float32))  # float32: MPS-safe
        self.register_buffer("seen", torch.zeros(self.n_groups, dtype=torch.bool))

    def _index(self, ids: Tensor | Sequence[int], device: torch.device) -> Tensor:
        idx = torch.as_tensor(ids, dtype=torch.long, device=device).reshape(-1)
        if idx.numel() and (int(idx.min()) < 0 or int(idx.max()) >= self.n_groups):
            raise ValueError(f"profile ids must be in [0, {self.n_groups}); got {idx.tolist()}")
        return idx

    @torch.no_grad()
    def update(self, ids: Tensor | Sequence[int], values: Tensor, valid: Tensor | None = None) -> None:
        """EMA update of the statistics of ``ids`` with ``values`` [B] (only valid profiles)."""
        idx = self._index(ids, self.stat.device)
        v = values.detach().to(self.stat.dtype).reshape(-1)
        keep = torch.ones_like(idx, dtype=torch.bool) if valid is None else valid.to(self.stat.device).reshape(-1)
        idx, v = idx[keep], v[keep]
        old = self.stat[idx]
        new = torch.where(self.seen[idx], self.ema * old + (1.0 - self.ema) * v, v)
        self.stat[idx] = new
        self.seen[idx] = True

    @torch.no_grad()
    def weights(self, ids: Tensor | Sequence[int], values: Tensor, valid: Tensor | None = None) -> Tensor:
        """q_p = |V| softmax(eta S_p) over the valid profiles of the batch ([B], dtype of ``values``).

        Uses the stored statistic of seen ids and ``values`` for unseen ones; does not update.
        """
        v = values.detach().reshape(-1)
        valid_b = torch.ones_like(v, dtype=torch.bool) if valid is None else valid.reshape(-1).to(v.device)
        if not self.enabled or self.eta == 0.0:
            return plain_average_weights(valid_b, v.dtype)
        idx = self._index(ids, self.stat.device)
        s = torch.where(self.seen[idx], self.stat[idx], v.to(self.stat.dtype)).to(v.device)
        z = torch.where(valid_b, self.eta * s, torch.full((), float("-inf"), dtype=s.dtype, device=s.device))
        n_valid = valid_b.sum()
        if int(n_valid) == 0:
            return torch.zeros_like(v)
        q = torch.softmax(z, dim=0) * n_valid.to(z.dtype)
        return q.to(v.dtype)

    def forward(self, ids: Tensor | Sequence[int] | None, values: Tensor, valid: Tensor | None = None) -> Tensor:
        """Update (in training mode) then return the batch weights; ``ids=None`` -> plain average."""
        if ids is None or not self.enabled:
            vb = torch.ones_like(values, dtype=torch.bool).reshape(-1) if valid is None else valid.reshape(-1)
            return plain_average_weights(vb, values.dtype)
        if self.training:
            self.update(ids, values, valid)
        return self.weights(ids, values, valid)

    def extra_repr(self) -> str:
        return f"n_groups={self.n_groups}, eta={self.eta}, ema={self.ema}, enabled={self.enabled}"
