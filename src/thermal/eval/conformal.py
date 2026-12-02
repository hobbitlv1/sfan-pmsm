"""Profile-level (cross-)conformal calibration of the rotor upper bound (§5 V3, §9 step 5).

Version Q: y+_t = stopgrad(yhat_pm,t) + margin_t + c_conf. The model supplies the raw bound
``y+raw = yhat + margin`` (SFAN: ``SFANOutput.upper()``; margin-free fallback: ``y+raw = yhat``); this
module turns out-of-fold (OOF) profiles into the additive offset ``c_conf`` and scores raw and
calibrated bounds. Everything is in degC / K, one target (pm), Ts = 0.5 s unless stated.

Score mask (``score_mask``)
    The steps of a profile that count, for calibration AND evaluation (use the same mask for both,
    or the guarantee below does not apply to what is reported): optionally a caller mask ``valid``,
    minus the label-spike mask of ``metrics.compute_spike_mask`` (|dy| > 2 K, +-10 samples: telemetry
    glitches are not rotor temperature), minus the first ``burn_in_s`` seconds (under cold init the
    start transient, e.g. profile 53's +32 K, would otherwise set c_conf; default 0 = keep).

Nonconformity score per profile (``profile_score``), residual r_t = y_t - y+raw_t over the masked steps
    mode='max'       s_p = max_t r_t                       (the plan's per-profile guarantee, below)
    mode='quantile'  s_p = r_(k_p),  k_p = ceil(q n_p)      (k_p-th smallest; inverted-CDF quantile, no
                                                            interpolation, so #{t: r_t <= s_p} >= q n_p)

Conformal quantile (``conformal_quantile``), n finite calibration scores, level 1 - alpha
    k = ceil((n + 1)(1 - alpha)),   c = s_(k) (k-th smallest);   c = +inf if k > n
    k <= n  <=>  n >= (1 - alpha) / alpha  ->  n >= 9 profiles for alpha = 0.10, 19 for 0.05
    (``min_calibration_profiles``). Fewer: warning (``strict=True``: ValueError) and c = +inf.

Failed and empty calibration profiles (``profile_score_info``; statuses of ``metrics.classify``)
    no valid step (status no_valid_samples)               s_p = NaN   dropped, counted (``n_no_valid``)
    y_t or y+raw_t non-finite on a valid step (status
    invalid_target / invalid_prediction)                  s_p = +inf  a FAILED profile, never dropped
    A failed profile's residual is unbounded, so its score is +inf rather than a NaN that would be dropped like an
    empty profile and leave a smaller offset. Policy (``conformal_quantile``, ``cross_conformal_offset``,
    ``cv_plus_upper``): any failed calibration score (+-inf, or a ``statuses`` entry invalid_*) raises ValueError
    (``strict_failed=True``, the default: a calibration set with a broken model output must be fixed, not
    calibrated), or with ``strict_failed=False`` gives c = +inf (CV+: +inf everywhere) with a RuntimeWarning and the
    failed profiles recorded (``ConformalOffset.n_failed`` / ``failed_ids``). The +inf of too few calibration profiles
    above is unchanged and independent of this policy.

Guarantee (split conformal; Vovk et al. 2005, Lei et al. 2018). Assumptions: (A1) the calibration
profiles and the new profile are exchangeable (drawn from the same population of drive cycles and start
conditions); (A2) every score is computed with a model that did not see that profile (OOF), and the new
profile's score with a model of the same kind. Then for k <= n

    1 - alpha  <=  P(s_new <= c)  ( = k / (n + 1) <= 1 - alpha + 1/(n + 1) when the scores are distinct ).

With mode='max' the event s_new <= c is "y_t <= y+raw_t + c on EVERY valid step of the new profile":
with probability >= 1 - alpha a new session is never violated -- a per-profile (simultaneous) guarantee,
not the per-sample 95 % of the pinball head. With mode='quantile' (q) it is "at least a fraction q of
the new profile's valid steps is covered". The probability is over the draw of calibration + new
profiles; it says nothing about a particular hand-picked profile (fold-C test G was selected to contain
the hottest session 20 and the warm starts 48/53, so coverage on G is an empirical check, not a
guaranteed rate).

Cross-conformal (``cross_conformal_offset``, the plan's design): the 5-fold CV pool of a fold
(``splits.json`` ``cv_groups``; train + val + hpo profiles) gives one OOF score per pool profile, each
from the fold model trained on the other 4 groups; c_conf = the conformal quantile of the POOLED OOF
scores, then added to the bound of the deployed model on the test profiles. This is exact only under
(A2) with one model; with 5 fold models and a separately trained deployed model the scores are not
exactly exchangeable (typically conservative, because the deployed model sees more data, but not
guaranteed). The rigorous K-fold variant is CV+ (``cv_plus_upper``; Barber, Candes, Ramdas & Tibshirani,
Ann. Statist. 2021): run every fold model on the new profile and take, per step, the k-th smallest of
y+raw_{-g(i)},t + s_i over the calibration profiles i (g(i) = the fold of i). Its worst-case coverage
is 1 - 2 alpha minus a small finite-sample term (their Theorem 4), and about 1 - alpha in practice. It
carries over to the profile-level max score because a violation at any t means the new profile beats
s_i under model -g(i) for at least k calibration profiles, the event their proof bounds.

Sensitivity (``ConformalOffset.groups``): per CV group, the conformal quantile of the group's own
scores (``offset_within``), the leave-one-group-out offset from the other groups (``offset_loo``), and
the share of the group's scores covered by ``offset_loo`` (an honest CV estimate of the coverage).

Upper-bound metrics per profile (``upper_metrics``; valid = masked steps, v_t = valid and y_t > y+_t)
    status                = metrics.classify over the valid steps (trailing ``STATUS_KEYS``): no_valid_samples
                            (n = 0), invalid_target (y_t non-finite), invalid_prediction (y+_t NaN or -inf, or
                            yhat_t non-finite); every metric below is NaN unless the status is ok. y+_t = +inf is the
                            documented trivial bound of an infinite offset (too few calibration profiles) and covers;
                            ``evaluate_upper`` checks the model's raw bound itself, so a raw bound that overflows to
                            +inf is an invalid prediction there
    coverage              = 1 - #v / n                     (per-sample coverage, n = #valid)
    violated              = 1 if any v_t else 0             (profile-level event of mode='max')
    n_violation_steps     = #v;   violation_duration_s = #v * Ts
    n_violation_episodes  = number of maximal runs of consecutive v_t (masked steps end a run)
    longest_violation_s   = longest run * Ts
    max_violation_k       = max(0, max_t (y_t - y+_t))      (K above the bound; 0 if never violated)
    score_max             = max_t (y_t - y+_t)              (signed; the mode='max' score)
    mean_margin_k         = mean_t (y+_t - yhat_t)          (sharpness vs the mean head)
    mean_excess_k         = mean_t (y+_t - y_t)             (how far the bound sits above the truth)
Aggregation (``aggregate_upper``) mirrors ``metrics.aggregate`` (mean/std/min/max over profiles, start
classes) and adds pooled values: coverage = sum covered / sum n, share of profiles violated, total
violation duration / episodes, worst violation, sample-weighted mean margin / excess. Profiles with n = 0 are
skipped (``n_no_valid_profiles``). A failed profile is never skipped: its valid steps count as NOT covered
(coverage = sum covered over the ok profiles / (sum n over the ok AND failed profiles)), it counts as violated in
``share_profiles_violated`` / ``n_profiles_violated``, the other pooled values (duration, episodes, worst violation,
mean margin / excess) and the per-metric statistics are NaN, and the aggregate ends with ``n_failed_profiles``,
``failed_profile_ids``, ``n_failed_samples`` (their valid steps) and ``n_no_valid_profiles``.

Run-folder files (``write_conformal_run``): ``conformal.json`` (offset, sensitivity, summaries) and
``upper_per_profile.csv`` (one row per variant x profile).
"""

from __future__ import annotations

import csv
import json
import math
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from thermal.eval.metrics import (
    DEFAULT_TS_S,
    FAILED_STATUSES,
    classify,
    compute_spike_mask,
    failure_counts,
    status_of,
)
from thermal.eval.report import fmt, markdown_table
from thermal.train.logging import csv_fields

MODES: tuple[str, ...] = ("max", "quantile")
DEFAULT_ALPHA: float = 0.10
DEFAULT_Q: float = 0.99
_RANK_EPS: float = 1e-9           # guards ceil() against 9.000000000000002-type float products

#: Per-profile upper-bound metrics (``upper_metrics``), in output order.
UPPER_KEYS: tuple[str, ...] = (
    "coverage", "violated", "n_violation_steps", "n_violation_episodes", "violation_duration_s",
    "longest_violation_s", "max_violation_k", "score_max", "mean_margin_k", "mean_excess_k",
)


# ----------------------------------------------------------------------------------------------
# masks and scores
# ----------------------------------------------------------------------------------------------
def score_mask(
    y: np.ndarray,
    ts: float = DEFAULT_TS_S,
    burn_in_s: float = 0.0,
    exclude_spikes: bool = True,
    valid: np.ndarray | None = None,
) -> np.ndarray:
    """Boolean [T] mask of the steps that count (module docstring): ``valid`` minus label spikes minus
    the first ``round(burn_in_s / ts)`` samples."""
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    m = np.ones(y.shape[0], dtype=bool) if valid is None else np.asarray(valid, dtype=bool).reshape(-1).copy()
    if m.shape != y.shape:
        raise ValueError(f"valid mask {m.shape} vs y {y.shape}")
    if exclude_spikes:
        m &= ~compute_spike_mask(y)
    b = int(round(burn_in_s / ts))
    if b > 0:
        m[:b] = False
    return m


def _residual(y: np.ndarray, yplus: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    yp = np.asarray(yplus, dtype=np.float64).reshape(-1)
    if y.shape != yp.shape:
        raise ValueError(f"shape mismatch {y.shape} vs {yp.shape}")
    r = y - yp
    if mask is not None:
        m = np.asarray(mask, dtype=bool).reshape(-1)
        if m.shape != y.shape:
            raise ValueError(f"mask {m.shape} vs y {y.shape}")
        r = r[m]
    return r


def profile_score(
    y: np.ndarray,
    yhat_plus_raw: np.ndarray,
    mask: np.ndarray | None = None,
    mode: str = "max",
    q: float = DEFAULT_Q,
) -> float:
    """One nonconformity score of one profile (module docstring); NaN if no step is valid, +inf if a target or the
    raw bound is non-finite on a valid step (a failed profile)."""
    return float(profile_score_info(y, yhat_plus_raw, mask, mode, q)["score"])


def profile_score_info(
    y: np.ndarray,
    yhat_plus_raw: np.ndarray,
    mask: np.ndarray | None = None,
    mode: str = "max",
    q: float = DEFAULT_Q,
) -> dict[str, Any]:
    """``profile_score`` with its validity: ``{"score", "status", "n_valid", "n_invalid_target", "n_invalid_pred"}``
    (status of ``metrics.classify`` over the masked steps: NaN score for no_valid_samples, +inf for a failure)."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r} (use {MODES})")
    with np.errstate(invalid="ignore"):
        r = _residual(y, yhat_plus_raw, mask)
    val = classify(y, yhat_plus_raw, mask)
    info: dict[str, Any] = {"score": float("nan"), "status": val.status, "n_valid": val.n_valid,
                            "n_invalid_target": val.n_invalid_target, "n_invalid_pred": val.n_invalid_pred}
    n = r.size
    if n == 0:
        return info
    if mode == "quantile" and not 0.0 < q <= 1.0:
        raise ValueError(f"q must be in (0, 1], got {q}")
    if val.failed:
        info["score"] = float("inf")
    elif mode == "max":
        info["score"] = float(r.max())
    else:
        k = min(n, max(1, math.ceil(q * n - _RANK_EPS)))
        info["score"] = float(np.partition(r, k - 1)[k - 1])
    return info


def profile_scores(
    y: np.ndarray | Mapping[int, np.ndarray],
    yhat_plus_raw: np.ndarray | Mapping[int, np.ndarray],
    mask: np.ndarray | Mapping[int, np.ndarray] | None = None,
    mode: str = "max",
    q: float = DEFAULT_Q,
    with_status: bool = False,
) -> Any:
    """``profile_score`` for one profile (arrays -> float) or many (``{pid: array}`` -> ``{pid: score}``);
    ``with_status``: ``profile_score_info`` dicts instead of floats."""
    fn = profile_score_info if with_status else profile_score
    if isinstance(y, Mapping):
        if not isinstance(yhat_plus_raw, Mapping):
            raise TypeError("y is a mapping, yhat_plus_raw must be one too")
        return {int(p): fn(y[p], yhat_plus_raw[p], None if mask is None else mask[p], mode, q)  # type: ignore[index]
                for p in y}
    return fn(y, yhat_plus_raw, mask, mode, q)  # type: ignore[arg-type]


# ----------------------------------------------------------------------------------------------
# conformal quantile
# ----------------------------------------------------------------------------------------------
def conformal_rank(n: int, alpha: float) -> int:
    """k = ceil((n + 1)(1 - alpha)) (the order statistic of the finite-sample-corrected quantile)."""
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    return int(math.ceil((n + 1) * (1.0 - alpha) - _RANK_EPS))


def min_calibration_profiles(alpha: float) -> int:
    """Smallest n with ``conformal_rank(n, alpha) <= n`` (9 for alpha = 0.10, 19 for 0.05)."""
    if not 1e-6 <= alpha < 1.0:
        raise ValueError(f"alpha must be in [1e-6, 1), got {alpha}")
    n = 1
    while conformal_rank(n, alpha) > n:
        n += 1
    return n


def _failed_msg(n_failed: int, what: str = "calibration score(s)") -> str:
    return (f"{n_failed} {what} from a failed profile (non-finite target or raw bound on a valid step: "
            f"profile_score = +inf)")


def conformal_quantile(scores: Iterable[float], alpha: float = DEFAULT_ALPHA,
                       strict: bool = False, strict_failed: bool = True) -> tuple[float, int, int]:
    """(c, k, n): c = k-th smallest of the n finite scores, k = ceil((n + 1)(1 - alpha)); c = +inf when
    k > n (too few profiles; warning, or ValueError with ``strict``). NaN scores (no valid step) are dropped. A +-inf
    score is a failed profile (module docstring): ValueError with ``strict_failed`` (default), else c = +inf with a
    warning (n then counts the failed scores)."""
    s = np.asarray(list(scores), dtype=np.float64)
    s = s[~np.isnan(s)]
    n = int(s.size)
    k = conformal_rank(n, alpha)
    n_failed = int(np.count_nonzero(np.isinf(s)))
    if n_failed:
        msg = _failed_msg(n_failed)
        if strict_failed:
            raise ValueError(msg + "; fix the model output, or pass strict_failed=False for an infinite offset")
        warnings.warn(msg + ": offset is +inf", RuntimeWarning, stacklevel=2)
        return float("inf"), k, n
    if k > n:
        msg = (f"conformal level {1 - alpha:.3f} needs >= {min_calibration_profiles(alpha)} calibration "
               f"profiles, got {n}: offset is +inf")
        if strict:
            raise ValueError(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
        return float("inf"), k, n
    return float(np.partition(s, k - 1)[k - 1]), k, n


# ----------------------------------------------------------------------------------------------
# cross-conformal offset and CV+
# ----------------------------------------------------------------------------------------------
@dataclass
class ConformalOffset:
    """Result of ``cross_conformal_offset`` (JSON-ready via ``to_dict``)."""

    c_conf: float                      # K, added to y+raw
    alpha: float
    n: int                             # pooled finite OOF scores
    k: int                             # rank used (k-th smallest)
    coverage_exact: float              # k / (n + 1): marginal level for distinct exchangeable scores
    min_profiles: int                  # min_calibration_profiles(alpha)
    scores: dict[int, float]           # OOF score per profile
    group_of: dict[int, int]           # CV group index per scored profile
    groups: list[dict[str, Any]] = field(default_factory=list)
    n_unscored: int = 0                # profiles of cv_groups without a score (ignored)
    mode: str | None = None            # informational (score mode used by the caller)
    n_no_valid: int = 0                # NaN scores (no valid step): dropped
    n_failed: int = 0                  # failed profiles (score +-inf or status invalid_*): c_conf = +inf
    failed_ids: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Plain dict (profile ids as string keys)."""
        d = asdict(self)
        d["scores"] = {str(k): v for k, v in self.scores.items()}
        d["group_of"] = {str(k): v for k, v in self.group_of.items()}
        return d


def _group_index(cv_groups: Sequence[Sequence[int]]) -> dict[int, int]:
    gi: dict[int, int] = {}
    for g, ids in enumerate(cv_groups):
        for p in ids:
            if int(p) in gi:
                raise ValueError(f"profile {p} is in CV groups {gi[int(p)]} and {g}")
            gi[int(p)] = g
    return gi


def cross_conformal_offset(
    scores_by_profile: Mapping[int, float],
    cv_groups: Sequence[Sequence[int]],
    alpha: float = DEFAULT_ALPHA,
    strict: bool = False,
    mode: str | None = None,
    strict_failed: bool = True,
    statuses: Mapping[int, str] | None = None,
) -> ConformalOffset:
    """c_conf from pooled OOF profile scores (module docstring) + per-group sensitivity.

    ``scores_by_profile``: ``{pid: s_p}``, every s_p computed with the CV model that did not train on
    p's group. Every scored pid must belong to exactly one group of ``cv_groups`` (a score of an
    in-sample profile would void the guarantee -> ValueError); group members without a score are
    ignored (counted in ``n_unscored``); NaN scores (no valid step) are dropped (counted in ``n_no_valid`` too).
    A failed profile (score +-inf, as ``profile_score`` gives, or ``statuses[pid]`` invalid_*: then a NaN score is a
    failure too) raises ValueError (``strict_failed``, default) or gives c_conf = +inf (``n_failed``, ``failed_ids``).
    """
    gi = _group_index(cv_groups)
    unknown = sorted(int(p) for p in scores_by_profile if int(p) not in gi)
    if unknown:
        raise ValueError(f"scored profiles not in any CV group (not out-of-fold): {unknown}")
    st = {int(p): str(v) for p, v in (statuses or {}).items()}
    failed_ids = sorted(int(p) for p, s in scores_by_profile.items()
                        if math.isinf(float(s)) or st.get(int(p)) in FAILED_STATUSES)
    n_no_valid = sum(1 for p, s in scores_by_profile.items() if math.isnan(float(s)) and int(p) not in failed_ids)
    if failed_ids:
        return _failed_offset(scores_by_profile, cv_groups, gi, failed_ids, n_no_valid, alpha, strict_failed, mode)
    scores = {int(p): float(s) for p, s in scores_by_profile.items() if not math.isnan(float(s))}
    c, k, n = conformal_quantile(scores.values(), alpha, strict)
    groups = []
    for g, ids in enumerate(cv_groups):
        own = [scores[int(p)] for p in ids if int(p) in scores]
        rest = [s for p, s in scores.items() if gi[p] != g]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            c_in, k_in, n_in = conformal_quantile(own, alpha)
            c_loo, k_loo, n_loo = conformal_quantile(rest, alpha)
        groups.append({
            "group": g, "ids": [int(p) for p in ids if int(p) in scores], "n": n_in,
            "offset_within": c_in, "k_within": k_in,
            "offset_loo": c_loo, "k_loo": k_loo, "n_loo": n_loo,
            "coverage_loo": float(np.mean(np.asarray(own) <= c_loo)) if own else float("nan"),
            "max_score": float(max(own)) if own else float("nan"),
        })
    n_unscored = sum(1 for p in gi if p not in scores)
    return ConformalOffset(c, float(alpha), n, k, (k / (n + 1)) if k <= n else 1.0,
                           min_calibration_profiles(alpha), scores, {p: gi[p] for p in scores}, groups,
                           n_unscored, mode, n_no_valid)


def _failed_offset(scores_by_profile: Mapping[int, float], cv_groups: Sequence[Sequence[int]], gi: Mapping[int, int],
                   failed_ids: Sequence[int], n_no_valid: int, alpha: float, strict_failed: bool,
                   mode: str | None) -> ConformalOffset:
    """``cross_conformal_offset`` with failed calibration profiles: ValueError, or c_conf = +inf (every group offset
    that sees a failed profile is +inf too)."""
    msg = _failed_msg(len(failed_ids), "calibration profile(s)") + f": {list(failed_ids)}"
    if strict_failed:
        raise ValueError(msg + "; fix the model output, or pass strict_failed=False for an infinite offset")
    warnings.warn(msg + ": offset is +inf", RuntimeWarning, stacklevel=3)
    bad = set(failed_ids)
    scores = {int(p): (math.inf if int(p) in bad else float(s)) for p, s in scores_by_profile.items()
              if int(p) in bad or not math.isnan(float(s))}
    n = len(scores)
    k = conformal_rank(n, alpha)

    def quant(vals: list[float]) -> tuple[float, int, int]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return conformal_quantile(vals, alpha, strict_failed=False)

    groups = []
    for g, ids in enumerate(cv_groups):
        own = [scores[int(p)] for p in ids if int(p) in scores]
        rest = [s for p, s in scores.items() if gi[p] != g]
        c_in, k_in, n_in = quant(own)
        c_loo, k_loo, n_loo = quant(rest)
        groups.append({
            "group": g, "ids": [int(p) for p in ids if int(p) in scores], "n": n_in,
            "offset_within": c_in, "k_within": k_in,
            "offset_loo": c_loo, "k_loo": k_loo, "n_loo": n_loo,
            "coverage_loo": float(np.mean(np.asarray(own) <= c_loo)) if own else float("nan"),
            "max_score": float(max(own)) if own else float("nan"),
        })
    n_unscored = sum(1 for p in gi if p not in scores)
    return ConformalOffset(math.inf, float(alpha), n, k, 1.0, min_calibration_profiles(alpha), scores,
                           {p: gi[p] for p in scores}, groups, n_unscored, mode, n_no_valid, len(failed_ids),
                           [int(p) for p in failed_ids])


def cv_plus_upper(
    yplus_by_group: Mapping[int, np.ndarray],
    scores_by_profile: Mapping[int, float],
    cv_groups: Sequence[Sequence[int]],
    alpha: float = DEFAULT_ALPHA,
    strict: bool = False,
    strict_failed: bool = True,
    statuses: Mapping[int, str] | None = None,
) -> np.ndarray:
    """CV+ upper bound of ONE new profile: per step the k-th smallest of y+raw_{g(i)},t + s_i.

    ``yplus_by_group``: ``{g: y+raw [T]}`` of the new profile under the fold model of CV group g (the
    model trained WITHOUT group g, i.e. the one that produced the OOF scores of g's profiles).
    k = ceil((n + 1)(1 - alpha)) over the n finite scores; +inf everywhere if k > n. A failed calibration profile
    (score +-inf or ``statuses`` invalid_*) raises ValueError (``strict_failed``, default) or gives +inf everywhere
    with a warning. A step where a used fold model's y+raw is non-finite is NaN in the result (an invalid prediction
    that ``upper_metrics`` reports; ``np.partition`` would otherwise sort a NaN last and hide it).
    """
    gi = _group_index(cv_groups)
    st = {int(p): str(v) for p, v in (statuses or {}).items()}
    failed_ids = sorted(int(p) for p, s in scores_by_profile.items()
                        if math.isinf(float(s)) or st.get(int(p)) in FAILED_STATUSES)
    items = [(int(p), float(s)) for p, s in scores_by_profile.items() if not math.isnan(float(s))]
    missing = sorted({gi[p] for p, _ in items if p in gi} - {int(g) for g in yplus_by_group})
    if missing:
        raise ValueError(f"no y+ of the new profile for CV groups {missing}")
    if any(p not in gi for p, _ in items):
        raise ValueError("scored profiles not in any CV group")
    n = len(items)
    k = conformal_rank(n, alpha)
    T = np.asarray(next(iter(yplus_by_group.values()))).reshape(-1).shape[0]
    if failed_ids:
        msg = _failed_msg(len(failed_ids), "calibration profile(s)") + f": {failed_ids}"
        if strict_failed:
            raise ValueError(msg + "; fix the model output, or pass strict_failed=False for an infinite bound")
        warnings.warn(msg + ": CV+ bound is +inf", RuntimeWarning, stacklevel=2)
        return np.full(T, np.inf)
    if k > n:
        msg = f"CV+ needs >= {min_calibration_profiles(alpha)} calibration profiles, got {n}"
        if strict:
            raise ValueError(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
        return np.full(T, np.inf)
    V = np.stack([np.asarray(yplus_by_group[gi[p]], dtype=np.float64).reshape(-1) + s for p, s in items])
    out = np.partition(V, k - 1, axis=0)[k - 1]
    bad = ~np.isfinite(V).all(axis=0)
    if bad.any():
        out = out.copy()
        out[bad] = np.nan
    return out


def apply_offset(
    yhat_plus_raw: np.ndarray | Mapping[int, np.ndarray], c_conf: float
) -> np.ndarray | dict[int, np.ndarray]:
    """y+ = y+raw + c_conf (array, or ``{pid: array}``)."""
    if isinstance(yhat_plus_raw, Mapping):
        return {int(p): np.asarray(v, dtype=np.float64) + c_conf for p, v in yhat_plus_raw.items()}
    return np.asarray(yhat_plus_raw, dtype=np.float64) + c_conf


# ----------------------------------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------------------------------
def _runs(v: np.ndarray) -> np.ndarray:
    """Lengths of the maximal runs of True in a boolean vector."""
    edges = np.diff(np.concatenate([[0], v.astype(np.int8), [0]]))
    return np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)


def upper_metrics(
    y: np.ndarray,
    yhat_plus: np.ndarray,
    yhat: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    ts: float = DEFAULT_TS_S,
) -> dict[str, float]:
    """Per-profile upper-bound metrics (module docstring) over the valid (masked) steps; ``n`` included, the
    ``STATUS_KEYS`` last (a bound of +inf covers; NaN / -inf bounds and non-finite ``yhat`` are invalid predictions)."""
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    yp = np.asarray(yhat_plus, dtype=np.float64).reshape(-1)
    if y.shape != yp.shape:
        raise ValueError(f"shape mismatch {y.shape} vs {yp.shape}")
    m = np.ones(y.shape, dtype=bool) if mask is None else np.asarray(mask, dtype=bool).reshape(-1)
    n = int(m.sum())
    out: dict[str, Any] = {"n": float(n)}
    val = classify(y, [np.where(yp == np.inf, 0.0, yp), yhat], m)
    if n == 0 or val.failed:
        out.update({k: float("nan") for k in UPPER_KEYS})
        out.update(val.as_dict())
        return out
    v = (y > yp) & m
    runs = _runs(v)
    d = (y - yp)[m]
    nv = int(v.sum())
    out.update({
        "coverage": 1.0 - nv / n,
        "violated": float(nv > 0),
        "n_violation_steps": float(nv),
        "n_violation_episodes": float(runs.size),
        "violation_duration_s": nv * ts,
        "longest_violation_s": float(runs.max()) * ts if runs.size else 0.0,
        "max_violation_k": max(0.0, float(d.max())),
        "score_max": float(d.max()),
        "mean_margin_k": (float(np.mean((yp - np.asarray(yhat, dtype=np.float64).reshape(-1))[m]))
                          if yhat is not None else float("nan")),
        "mean_excess_k": float(np.mean(-d)),
    })
    out.update(val.as_dict())
    return out


def _stats(values: Iterable[float]) -> dict[str, float]:
    """nan-aware mean / std (ddof 0) / min / max / n (as ``metrics.aggregate``)."""
    v = np.asarray(list(values), dtype=np.float64)
    f = v[np.isfinite(v)]
    if f.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "min": float("nan"), "max": float("nan"), "n": 0}
    return {"mean": float(f.mean()), "std": float(f.std()), "min": float(f.min()), "max": float(f.max()),
            "n": int(f.size)}


def _stats_or_nan(values: Iterable[float], failed: bool) -> dict[str, float]:
    """``_stats``; with a failed profile in the set mean / std / min / max are NaN (``n`` = finite values)."""
    s = _stats(values)
    return {**s, "mean": float("nan"), "std": float("nan"), "min": float("nan"), "max": float("nan")} if failed else s


def aggregate_upper(per_profile: Sequence[Mapping[str, Any]], by_class: bool = True) -> dict[str, Any]:
    """Aggregate ``upper_metrics`` rows of one variant (structure of ``metrics.aggregate`` + pooled; failed and
    empty profiles: module docstring)."""
    if not per_profile:
        raise ValueError("no profiles")
    keys = [k for k in UPPER_KEYS if k in per_profile[0]]
    n = np.array([float(d["n"]) for d in per_profile])
    col = {k: np.array([float(d[k]) for d in per_profile]) for k in keys}
    fail = np.array([status_of(d) in FAILED_STATUSES for d in per_profile])
    ok = (n > 0) & ~fail
    n_fail = int(fail.sum())

    def wmean(k: str) -> float:
        x = col[k]
        sel = ok & np.isfinite(x)
        return float(np.sum(n[sel] * x[sel]) / n[sel].sum()) if sel.any() else float("nan")

    if not n_fail:
        pooled = {
            "coverage": wmean("coverage"),
            "share_profiles_violated": float(np.mean(col["violated"][ok])) if ok.any() else float("nan"),
            "n_profiles_violated": int(np.nansum(col["violated"][ok])),
            "violation_duration_s": float(np.nansum(col["violation_duration_s"])),
            "n_violation_episodes": int(np.nansum(col["n_violation_episodes"])),
            "max_violation_k": float(np.nanmax(col["max_violation_k"])) if ok.any() else float("nan"),
            "mean_margin_k": wmean("mean_margin_k"),
            "mean_excess_k": wmean("mean_excess_k"),
        }
    else:                       # failed profiles: their valid steps are not covered, the profiles count as violated
        sel = ok & np.isfinite(col["coverage"])
        covered = float(np.sum(n[sel] * col["coverage"][sel]))
        n_viol = int(np.nansum(col["violated"][ok])) + n_fail
        pooled = {
            "coverage": covered / float(n[sel].sum() + n[fail].sum()),
            "share_profiles_violated": n_viol / float(ok.sum() + n_fail),
            "n_profiles_violated": n_viol,
            "violation_duration_s": float("nan"),
            "n_violation_episodes": float("nan"),
            "max_violation_k": float("nan"),
            "mean_margin_k": float("nan"),
            "mean_excess_k": float("nan"),
        }
    out: dict[str, Any] = {"n_profiles": len(per_profile), "n_samples": int(n.sum()),
                           "metrics": {k: _stats_or_nan(col[k], n_fail > 0) for k in keys}, "pooled": pooled}
    if by_class and all(d.get("start_class") for d in per_profile):
        groups: dict[str, list[Mapping[str, Any]]] = {}
        for d in per_profile:
            groups.setdefault(str(d["start_class"]), []).append(d)
        out["by_start_class"] = {
            c: {"profiles": [d.get("profile_id") for d in g],
                "metrics": {k: _stats_or_nan((float(d[k]) for d in g),
                                             any(status_of(d) in FAILED_STATUSES for d in g)) for k in keys}}
            for c, g in sorted(groups.items())
        }
    out.update(failure_counts(per_profile, "n"))
    return out


@dataclass(frozen=True)
class UpperProfile:
    """One evaluated profile: pm targets, mean head and raw upper bound [T] (degC), score mask [T]."""

    pid: int
    y: np.ndarray
    yhat: np.ndarray
    yplus_raw: np.ndarray
    mask: np.ndarray | None = None
    split: str = "test"
    start_class: str | None = None


def evaluate_upper(
    profiles: Sequence[UpperProfile],
    c_conf: float,
    ts: float = DEFAULT_TS_S,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Rows (variant x profile) and ``{variant: {split: aggregate_upper}}`` for the raw bound and the
    calibrated bound y+raw + c_conf (variants ``raw``, ``calibrated``). A non-finite raw bound (also +inf) on a valid
    step is an invalid prediction; c_conf = +inf (too few calibration profiles) gives the trivial bound +inf."""
    rows: list[dict[str, Any]] = []
    for variant, off in (("raw", 0.0), ("calibrated", float(c_conf))):
        for p in profiles:
            raw = np.asarray(p.yplus_raw, dtype=np.float64)
            if np.isfinite(raw).all():
                bound = raw + off
            else:                                    # the model's own bound failed: never covered by the offset
                with np.errstate(invalid="ignore"):
                    bound = np.where(np.isfinite(raw), raw + off, np.nan)
            m = upper_metrics(p.y, bound, p.yhat, p.mask, ts)
            rows.append({"variant": variant, "split": p.split, "profile_id": int(p.pid),
                         "start_class": p.start_class or "", "offset_k": off, **m})
    summary: dict[str, dict[str, Any]] = {}
    for variant in ("raw", "calibrated"):
        summary[variant] = {}
        for split in dict.fromkeys(r["split"] for r in rows if r["variant"] == variant):
            sel = [r for r in rows if r["variant"] == variant and r["split"] == split]
            summary[variant][split] = aggregate_upper(sel)
    return rows, summary


# ----------------------------------------------------------------------------------------------
# tables and run files
# ----------------------------------------------------------------------------------------------
def upper_table(summary: Mapping[str, Mapping[str, Any]], split: str = "test") -> str:
    """Markdown table: one row per variant (raw / calibrated / ...) of ``evaluate_upper``'s summary."""
    header = ["bound", "profiles", "coverage [%]", "min profile cov. [%]", "profiles violated",
              "violation [min]", "episodes", "max violation [K]", "mean margin [K]", "mean excess [K]"]
    rows = []
    for variant, by_split in summary.items():
        a = by_split.get(split)
        if a is None:
            continue
        p, m = a["pooled"], a["metrics"]
        rows.append([
            variant, str(a["n_profiles"]), fmt(100.0 * p["coverage"], 2),
            fmt(100.0 * m["coverage"]["min"], 2), f"{p['n_profiles_violated']}/{a['n_profiles']}",
            fmt(p["violation_duration_s"] / 60.0, 1),
            str(p["n_violation_episodes"]) if isinstance(p["n_violation_episodes"], int) else
            fmt(float(p["n_violation_episodes"]), 0),
            fmt(p["max_violation_k"], 2), fmt(p["mean_margin_k"], 2), fmt(p["mean_excess_k"], 2),
        ])
    return markdown_table(header, rows)


def upper_per_profile_table(rows: Sequence[Mapping[str, Any]], split: str = "test",
                            metric: str = "coverage", scale: float = 100.0, nd: int = 2) -> str:
    """Markdown table: rows = variants, columns = profiles of ``split``, cells = ``metric`` x ``scale``."""
    sel = [r for r in rows if r["split"] == split]
    pids = sorted({int(r["profile_id"]) for r in sel})
    variants = list(dict.fromkeys(r["variant"] for r in sel))
    out = []
    for v in variants:
        val = {int(r["profile_id"]): float(r[metric]) for r in sel if r["variant"] == v}
        out.append([v] + [fmt(val[p] * scale, nd) if p in val else "-" for p in pids])
    return markdown_table(["bound"] + [str(p) for p in pids], out)


def offset_table(offset: ConformalOffset, nd: int = 2) -> str:
    """Markdown sensitivity table: pooled c_conf and per CV group the within-group and LOO offsets."""
    rows = [["pooled", str(offset.n), f"{offset.k}/{offset.n}", fmt(offset.c_conf, nd), "-", "-",
             fmt(max(offset.scores.values()) if offset.scores else float("nan"), nd)]]
    for g in offset.groups:
        rows.append([f"group {g['group']}", str(g["n"]), f"{g['k_within']}/{g['n']}", fmt(g["offset_within"], nd),
                     fmt(g["offset_loo"], nd), fmt(100.0 * g["coverage_loo"], 1), fmt(g["max_score"], nd)])
    return markdown_table(["scores", "n", "rank k/n", "offset [K]", "LOO offset [K]", "LOO coverage [%]",
                           "max score [K]"], rows)


def _jsonable(x: Any) -> Any:
    """numpy -> Python, NaN / inf -> null (same convention as ``thermal.train.logging``)."""
    if isinstance(x, Mapping):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (float, np.floating)):
        v = float(x)
        return None if not math.isfinite(v) else v
    return x


def _run_path(run: Any) -> Path:
    p = Path(run.path) if hasattr(run, "path") else Path(run)
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_csv(path: Path | str, rows: Sequence[Mapping[str, Any]]) -> None:
    """CSV with the union of keys (first-seen order; the status columns last, ``logging.csv_fields``)."""
    fields = csv_fields(rows)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def write_conformal_run(
    run: Any,
    offset: ConformalOffset,
    rows: Sequence[Mapping[str, Any]],
    summary: Mapping[str, Any],
    meta: Mapping[str, Any] | None = None,
) -> Path:
    """Write ``conformal.json`` and ``upper_per_profile.csv`` into a run folder (``RunDir`` or path)."""
    p = _run_path(run)
    doc = {**(meta or {}), "offset": offset.to_dict(), "summary": summary}
    (p / "conformal.json").write_text(json.dumps(_jsonable(doc), indent=1) + "\n", encoding="utf-8")
    write_csv(p / "upper_per_profile.csv", rows)
    return p
