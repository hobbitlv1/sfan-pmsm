"""Early stopping on a composite score over full validation profiles.

Default score (lower is better)::

    score = mean_p M_p + w * max_p M_p,   M_p = linf_robust_after_burn_in of pm on validation profile p,
    w = 0.5

(nan-aware: profiles shorter than the burn-in are skipped; with a single validation profile -- fold C
has only 71 -- the score is (1 + w) M_71). ``EarlyStopper`` counts evaluations without an improvement
larger than ``min_delta``; ``patience=None`` disables stopping (the best epoch is still tracked).

Numerical failures never improve the selection (``composite_score_status``, used by ``loop.evaluate_profiles`` and so
by every ``sfan_runner`` run, stage 2 and closed-loop fine-tune):

    a profile with status invalid_target / invalid_prediction (``eval.metrics.classify``)  -> score = +inf
    a value +-inf                                                                          -> score = +inf
    a NaN value of a profile with status ok / no_valid_samples (no valid sample, or shorter
    than the burn-in: a legitimate empty statistic)                                        -> skipped, counted
    no finite value left                                                                   -> score = +inf

``composite_score(values)`` without statuses cannot tell a failed NaN from a legitimate one: it skips NaN (the
behaviour before the status existed) and returns +inf for any +-inf. Callers that score model outputs pass the
per-profile statuses. A score of +inf is never an improvement (``EarlyStopper.update``), so a checkpoint with a failed
validation profile is never selected.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from thermal.eval.metrics import FAILED_STATUSES, STATUS_OK


@dataclass(frozen=True)
class CompositeResult:
    """``composite_score_status``: the score and which profiles were skipped (legitimately empty) or failed."""

    score: float
    n_used: int
    skipped: tuple[int, ...] = ()          # indices of legitimately empty profiles (NaN value, status not failed)
    failed: tuple[int, ...] = ()           # indices of failed profiles (failed status or +-inf value)

    @property
    def n_skipped(self) -> int:
        return len(self.skipped)

    @property
    def n_failed(self) -> int:
        return len(self.failed)


def composite_score_status(values: Sequence[float], statuses: Sequence[str] | None = None,
                           max_weight: float = 0.5) -> CompositeResult:
    """Status-aware composite score (module docstring): +inf when any profile failed, else mean + max_weight * max
    over the finite values (+inf if none is finite); NaN values of non-failed profiles are skipped."""
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    st = [STATUS_OK] * v.size if statuses is None else [str(s) for s in statuses]
    if len(st) != v.size:
        raise ValueError(f"{v.size} values vs {len(st)} statuses")
    failed = tuple(i for i in range(v.size) if st[i] in FAILED_STATUSES or np.isinf(v[i]))
    skipped = tuple(i for i in range(v.size) if i not in failed and np.isnan(v[i]))
    if failed:
        return CompositeResult(math.inf, 0, skipped, failed)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return CompositeResult(math.inf, 0, skipped, failed)
    return CompositeResult(float(v.mean() + max_weight * v.max()), int(v.size), skipped, failed)


def composite_score(values: Sequence[float], max_weight: float = 0.5,
                    statuses: Sequence[str] | None = None) -> float:
    """mean + max_weight * max over finite values (inf if none is finite, or if any value is +-inf or any status is a
    failure; NaN values are skipped -- see the module docstring)."""
    return composite_score_status(values, statuses, max_weight).score


@dataclass
class EarlyStopper:
    """Tracks the best score/epoch; ``update`` returns True when the score improved."""

    patience: int | None = 20
    min_delta: float = 0.0
    best_score: float = field(default=math.inf, init=False)
    best_epoch: int = field(default=-1, init=False)
    bad_evals: int = field(default=0, init=False)

    def update(self, score: float, epoch: int) -> bool:
        """Register an evaluation; True if it is the new best."""
        if math.isfinite(score) and score < self.best_score - self.min_delta:
            self.best_score, self.best_epoch, self.bad_evals = float(score), int(epoch), 0
            return True
        self.bad_evals += 1
        return False

    @property
    def should_stop(self) -> bool:
        """True once ``patience`` evaluations in a row did not improve."""
        return self.patience is not None and self.bad_evals >= self.patience
