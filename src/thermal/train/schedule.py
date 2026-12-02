"""Learning-rate schedules (per epoch) for the generic trainer.

All schedules scale every parameter group's *initial* learning rate by a common factor f(epoch)::

    constant   f = 1
    cosine     f = (e + 1) / W                                  for e < W (linear warm-up, W = warmup_epochs)
               f = m + 0.5 (1 - m)(1 + cos(pi (e - W) / (E - W)))  otherwise, m = min_lr / lr, E = epochs
    step       f = gamma^(number of milestones <= e)            (TNN reference: milestones [75], gamma 0.5)
    plateau    f *= factor when the monitored value (train loss or val score) has not improved by
               more than ``threshold`` (relative) for ``patience`` observations; f >= min_lr / lr
               (TPEL 2021: factor 0.1, patience 10 on the training loss)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence


@dataclass
class LRSchedule:
    """Epoch-wise learning-rate factor; call ``factor(epoch)`` before an epoch and ``observe`` after."""

    kind: str = "cosine"
    epochs: int = 100
    base_lr: float = 1e-3
    warmup_epochs: int = 0
    min_lr: float = 1e-4
    milestones: Sequence[int] = ()
    gamma: float = 0.5
    plateau_factor: float = 0.1
    plateau_patience: int = 10
    plateau_threshold: float = 1e-4
    _f: float = field(default=1.0, init=False)
    _best: float = field(default=math.inf, init=False)
    _bad: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if self.kind not in ("constant", "cosine", "step", "plateau"):
            raise ValueError(f"unknown schedule {self.kind!r}")

    def factor(self, epoch: int) -> float:
        """Learning-rate factor for epoch ``epoch`` (0-based)."""
        m = self.min_lr / self.base_lr if self.base_lr > 0 else 0.0
        if self.kind == "constant":
            return 1.0
        if self.kind == "step":
            return self.gamma ** sum(1 for s in self.milestones if epoch >= s)
        if self.kind == "plateau":
            return self._f
        w = self.warmup_epochs
        if epoch < w:
            return (epoch + 1) / w
        span = max(1, self.epochs - w)
        prog = min(1.0, (epoch - w) / span)
        return m + 0.5 * (1.0 - m) * (1.0 + math.cos(math.pi * prog))

    def observe(self, value: float) -> None:
        """Feed the monitored value (plateau only; ignored otherwise)."""
        if self.kind != "plateau" or not math.isfinite(value):
            return
        if value < self._best * (1.0 - self.plateau_threshold):
            self._best, self._bad = value, 0
        else:
            self._bad += 1
            if self._bad >= self.plateau_patience:
                floor = self.min_lr / self.base_lr if self.base_lr > 0 else 0.0
                self._f = max(floor, self._f * self.plateau_factor)
                self._bad = 0
