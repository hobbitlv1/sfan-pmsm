"""Per-profile metrics (+ §12.2/§12.3 amendments) and their aggregation over profiles.

Sign convention: the error is ``e_t = yhat_t - y_t`` (positive = over-prediction), all values in K.
``n`` = number of samples of the profile, ``Ts`` = sample time (0.5 s), ``B = round(burn_in_s / Ts)``.

Per-profile metrics (``profile_metrics``)::

    mse                     = mean_t e_t^2
    mae                     = mean_t |e_t|
    rmse                    = sqrt(mse)
    bias                    = mean_t e_t
    linf                    = max_t |e_t|                                     (raw, includes label glitches)
    linf_med5               = max_t |yhat_t - med5(y)_t|                      med5 = centred 5-sample median of y
                                                                              (edges replicated; offline metric)
    linf_spikemask          = max_{t not in S} |e_t|                          S = spike mask (below)
    linf_robust             = max_{t not in S} |yhat_t - med5(y)_t|           both robustifications -- the
                                                                              project's spike-robust L-inf (§12.2)
    linf_after_burn_in      = max_{t >= B} |e_t|                              NaN if n <= B
    linf_robust_after_burn_in = max_{t >= B, t not in S} |yhat_t - med5(y)_t| NaN if n <= B (early-stop default)
    linf_first_burn_in      = max_{t < B} |e_t|                               start transient (init / EWMA warm-up)
    max_under               = max_t (y_t - yhat_t)                            worst under-prediction (> 0 = under)
    err_at_argmax_y         = e_{t*},  t* = argmax_t y_t                      signed; abs_err_at_argmax_y = |e_{t*}|
    mean_abs_err_top5pct_y  = mean_{t: y_t >= q_0.95(y)} |e_t|
    share_gt_2p5            = (1/n) #{t: |e_t| > 2.5 K}
    share_gt_5              = (1/n) #{t: |e_t| > 5 K}
    linf_filtered_5min      = max_t |ebar_t|,  ebar = OnePole_{tau=300 s}(e), ebar_{-1} = 0
                              (ebar_t = ebar_{t-1} + k (e_t - ebar_{t-1}), k = 1 - exp(-Ts/tau);
                               sustained bias only -- a 1-sample glitch of size g contributes k*g)
    with a peaks mask P (optional):
    linf_peaks = max_{t in P} |e_t|,  mae_peaks = mean_{t in P} |e_t|,  max_under_peaks = max_{t in P} (y_t - yhat_t)

With a validity mask V (``valid=``, bool [T]; step 13 ``fault_rows: mask``: the cached ``label_ok``, ANDed with
``input_ok`` under ``held_inputs``) every statistic
is taken over the valid samples only: means, maxima and shares over t in V (``n_valid`` = |V| is added, ``n`` stays
the total), the spike mask S and med5 are computed on the whole label trace and then restricted to V (``keep = not S
and V``), the burn-in sets become (t >= B) and V / (t < B) and V, t* = argmax of y over V, the top-5 % threshold is the
quantile of y over V, ``linf_filtered_5min`` filters e with e := 0 on the invalid samples (the filter state decays
through them) and takes the max over V, and the peaks mask becomes P and V. Without any valid sample every statistic
is NaN. ``valid=None`` is the plain computation (bit-identical to the code before the option existed).

Numerical failures (``classify``; every per-profile dict ends with ``status``, ``n_invalid_target``, ``n_invalid_pred``)::

    status = no_valid_samples     no valid sample (V empty): every statistic NaN, n_valid = 0   (legitimate)
             invalid_target       y_t non-finite (NaN / +-inf) on a valid sample t               (failed)
             invalid_prediction   yhat_t non-finite on a valid sample t                         (failed)
             ok                   otherwise
    n_invalid_target = #{t in V: y_t not finite},  n_invalid_pred = #{t in V: yhat_t not finite}

A failed profile (invalid_target takes precedence when both occur; both counts are always reported) has every
statistic NaN, so no share, maximum or mean can look perfect because NaN comparisons are False (before this rule a NaN
prediction gave ``share_gt_*`` = 0 and a NaN ``linf`` that the nan-aware aggregate dropped). The counts
``n``, ``n_spike_masked`` and ``n_valid`` stay what the data give. Non-finite values on samples outside V are
ignored (they are not scored). For finite inputs the statistics are unchanged; only the three keys are new.

Spike mask S (``compute_spike_mask``): every step t >= 1 with |y_t - y_{t-1}| > 2 K (the audit's spike rule),
widened by +-10 samples (+-5 s, the audit's "transient = reverts within 5 s"). Pass ``spike_mask=`` to
override (e.g. an all-False mask). The mask is computed from the target itself, so it is per target.

Aggregation over profiles (``aggregate``): for every numeric metric the nan-aware mean, std (ddof 0),
min and max over profiles, plus sample-weighted pooled values ``pooled_mse = sum_p n_p mse_p / sum_p n_p``
(likewise mae, bias) -- the pooled numbers are what the dissertation (fold C) reports over the
concatenated test set G, ``linf.max`` is its worst case; with ``n_valid`` in every row the pooled values weight by
``n_valid`` instead of ``n`` and skip non-finite profiles. Profiles shorter than the burn-in yield NaN in
the ``*_after_burn_in`` metrics and are skipped by the nan-aware statistics, and so are profiles with status
``no_valid_samples`` (counted in ``n_no_valid_profiles``). A failed profile (status ``invalid_target`` /
``invalid_prediction``) is never skipped: when the set holds one, mean / std / min / max of every prediction-derived
metric (``METRIC_KEYS``, ``PEAK_KEYS``; ``n`` keeps the count of finite values) and the pooled mse / mae / bias /
rmse are NaN -- ``linf.max`` is never the maximum over the surviving profiles -- and the aggregate ends with
``n_failed_profiles``, ``failed_profile_ids``, ``n_failed_samples`` (valid samples of the failed profiles) and
``n_no_valid_profiles`` (the same rule per start class). The start-class breakdown
groups profiles by ``start_class`` (``start_class()`` below; thresholds in ``configs/data.yaml``,
``metrics.start_class_threshold_k``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import lfilter

DEFAULT_TS_S: float = 0.5
DEFAULT_BURN_IN_S: float = 1200.0
SPIKE_THRESHOLD_K: float = 2.0
SPIKE_HALF_WIDTH: int = 10
MEDIAN_WINDOW: int = 5
FILTER_TAU_S: float = 300.0
TOP_SHARE: float = 0.05
START_CLASS_THRESHOLD_K: float = 5.0
START_CLASSES: tuple[str, ...] = ("warm", "hot_coolant", "near_coolant")
TARGETS: tuple[str, ...] = ("pm", "stator_winding", "stator_tooth", "stator_yoke")

#: Metrics where a larger value is worse and the profile maximum is meaningful.
METRIC_KEYS: tuple[str, ...] = (
    "mse", "mae", "rmse", "bias", "linf", "linf_med5", "linf_spikemask", "linf_robust",
    "linf_after_burn_in", "linf_robust_after_burn_in", "linf_first_burn_in", "max_under",
    "err_at_argmax_y", "abs_err_at_argmax_y", "mean_abs_err_top5pct_y", "share_gt_2p5", "share_gt_5",
    "linf_filtered_5min",
)
PEAK_KEYS: tuple[str, ...] = ("linf_peaks", "mae_peaks", "max_under_peaks")

#: Per-profile validity status (``classify``; module docstring "Numerical failures").
STATUS_OK: str = "ok"
STATUS_NO_VALID: str = "no_valid_samples"
STATUS_INVALID_TARGET: str = "invalid_target"
STATUS_INVALID_PRED: str = "invalid_prediction"
FAILED_STATUSES: tuple[str, ...] = (STATUS_INVALID_TARGET, STATUS_INVALID_PRED)
#: Trailing keys of every per-profile dict (``profile_metrics``, ``conformal.upper_metrics``, ...).
STATUS_KEYS: tuple[str, ...] = ("status", "n_invalid_target", "n_invalid_pred")


# ----------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------
def median5(y: np.ndarray, window: int = MEDIAN_WINDOW) -> np.ndarray:
    """Centred running median of ``window`` samples with replicated edges (offline label clean-up)."""
    return median_filter(np.asarray(y, dtype=np.float64), size=window, mode="nearest")


def compute_spike_mask(
    y: np.ndarray, threshold_k: float = SPIKE_THRESHOLD_K, half_width: int = SPIKE_HALF_WIDTH
) -> np.ndarray:
    """Boolean mask of samples within +-half_width of a step |y_t - y_{t-1}| > threshold_k."""
    y = np.asarray(y, dtype=np.float64)
    n = y.shape[0]
    m = np.zeros(n, dtype=bool)
    steps = np.flatnonzero(np.abs(np.diff(y)) > threshold_k) + 1
    for t in steps:
        m[max(0, t - half_width): min(n, t + half_width + 1)] = True
    return m


def onepole_error_filter(e: np.ndarray, tau_s: float = FILTER_TAU_S, ts: float = DEFAULT_TS_S) -> np.ndarray:
    """ebar_t = ebar_{t-1} + k (e_t - ebar_{t-1}), ebar_{-1} = 0, k = -expm1(-Ts/tau) (lfilter form)."""
    k = -math.expm1(-ts / tau_s)
    return lfilter([k], [1.0, -(1.0 - k)], np.asarray(e, dtype=np.float64))


def nanmean_finite(values: Iterable[float]) -> float:
    v = np.asarray(list(values), dtype=np.float64)
    v = v[np.isfinite(v)]
    return float(v.mean()) if v.size else float("nan")


def _nanmax(x: np.ndarray) -> float:
    return float(np.max(x)) if x.size else float("nan")


@dataclass(frozen=True)
class Validity:
    """Result of ``classify``: status, number of valid samples and of non-finite targets / predictions on them."""

    status: str
    n_valid: int
    n_invalid_target: int
    n_invalid_pred: int

    @property
    def failed(self) -> bool:
        """True for invalid_target / invalid_prediction (a numerical failure, never a legitimate skip)."""
        return self.status in FAILED_STATUSES

    def as_dict(self) -> dict[str, Any]:
        """The trailing ``STATUS_KEYS`` of a per-profile dict."""
        return {"status": self.status, "n_invalid_target": float(self.n_invalid_target),
                "n_invalid_pred": float(self.n_invalid_pred)}


def classify(y: np.ndarray, preds: np.ndarray | Sequence[np.ndarray | None] | None = None,
             valid: np.ndarray | None = None) -> Validity:
    """Status of one profile over its valid samples (module docstring "Numerical failures").

    ``y`` [T] targets; ``preds``: one model output [T] or a sequence of them (None entries ignored; a sample counts once
    in ``n_invalid_pred`` however many outputs are non-finite there); ``valid`` [T] bool or None (every sample).
    Precedence: no_valid_samples, then invalid_target, then invalid_prediction."""
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    v = np.ones(y.shape, dtype=bool) if valid is None else np.asarray(valid, dtype=bool).reshape(-1)
    n_valid = int(v.sum())
    if n_valid == 0:
        return Validity(STATUS_NO_VALID, 0, 0, 0)
    n_t = int(np.count_nonzero(~np.isfinite(y[v])))
    if preds is None:
        plist: list[np.ndarray] = []
    elif isinstance(preds, np.ndarray):
        plist = [preds]
    else:
        plist = [p for p in preds if p is not None]
    bad = np.zeros(n_valid, dtype=bool)
    for p in plist:
        bad |= ~np.isfinite(np.asarray(p, dtype=np.float64).reshape(-1)[v])
    n_p = int(np.count_nonzero(bad))
    status = STATUS_INVALID_TARGET if n_t else (STATUS_INVALID_PRED if n_p else STATUS_OK)
    return Validity(status, n_valid, n_t, n_p)


def status_of(d: Mapping[str, Any]) -> str:
    """Status of a per-profile dict (``ok`` for a dict written before the status keys existed)."""
    return str(d.get("status", STATUS_OK))


def worst_status(statuses: Iterable[str]) -> str:
    """Combined status of several parts of one profile (e.g. the four targets of ``mean4``): invalid_target, else
    invalid_prediction, else no_valid_samples when every part has no valid sample, else ok."""
    st = list(statuses)
    for s in FAILED_STATUSES:
        if s in st:
            return s
    return STATUS_NO_VALID if st and all(s == STATUS_NO_VALID for s in st) else STATUS_OK


def start_class(pm0: float, coolant0: float, ambient0: float,
                threshold_k: float = START_CLASS_THRESHOLD_K) -> str:
    """Start condition of a profile (audit §4).

    ``warm``: pm(0) more than ``threshold_k`` above both coolant(0) and ambient(0);
    ``hot_coolant``: coolant(0) more than ``threshold_k`` above pm(0);
    ``near_coolant``: everything else (rotor near the boundary temperatures).
    """
    if pm0 - coolant0 > threshold_k and pm0 - ambient0 > threshold_k:
        return "warm"
    if coolant0 - pm0 > threshold_k:
        return "hot_coolant"
    return "near_coolant"


def decimate_mean(x: np.ndarray, factor: int) -> np.ndarray:
    """Non-overlapping block means along axis 0 (drops an incomplete last block), e.g. 2 Hz -> 0.25 Hz
    with ``factor=8`` (the pfNDM/complexNDM evaluation rate of fold B')."""
    x = np.asarray(x, dtype=np.float64)
    m = (x.shape[0] // factor) * factor
    return x[:m].reshape(m // factor, factor, *x.shape[1:]).mean(axis=1)


# ----------------------------------------------------------------------------------------------
# per-profile metrics
# ----------------------------------------------------------------------------------------------
def profile_metrics(
    y: np.ndarray,
    yhat: np.ndarray,
    ts: float = DEFAULT_TS_S,
    burn_in_s: float = DEFAULT_BURN_IN_S,
    peaks_mask: np.ndarray | None = None,
    spike_mask: np.ndarray | None = None,
    error_thresholds_k: tuple[float, float] = (2.5, 5.0),
    filter_tau_s: float = FILTER_TAU_S,
    top_share: float = TOP_SHARE,
    valid: np.ndarray | None = None,
) -> dict[str, float]:
    """All per-profile metrics of one target (formulas in the module docstring).

    ``y``, ``yhat``: [T] in K. ``spike_mask``: [T] bool or None (computed from ``y``). ``peaks_mask``:
    [T] bool or None. ``valid``: [T] bool or None (every sample; module docstring). Returns a flat dict of
    floats (``n`` included; ``n_valid`` too with ``valid``) ending with the ``STATUS_KEYS`` (``classify``; a failed
    profile has every statistic NaN).
    """
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    yh = np.asarray(yhat, dtype=np.float64).reshape(-1)
    if y.shape != yh.shape:
        raise ValueError(f"shape mismatch {y.shape} vs {yh.shape}")
    n = y.shape[0]
    if n == 0:
        raise ValueError("empty profile")
    v = None if valid is None else np.asarray(valid, dtype=bool).reshape(-1)
    if v is not None and v.shape != y.shape:
        raise ValueError(f"valid {v.shape} vs profile {y.shape}")
    val = classify(y, yh, v)
    if val.failed:                                    # non-finite target / prediction on a valid sample
        with np.errstate(invalid="ignore"):
            sm = compute_spike_mask(y) if spike_mask is None else np.asarray(spike_mask, dtype=bool)
        out_f = {"n": float(n), **{k: float("nan") for k in METRIC_KEYS},
                 "n_spike_masked": float(sm.sum()) if v is None else float((sm & v).sum())}
        if v is not None:
            out_f["n_valid"] = float(v.sum())
        if peaks_mask is not None:
            out_f.update({k: float("nan") for k in PEAK_KEYS})
        out_f.update(val.as_dict())
        return out_f
    e = yh - y
    ae = np.abs(e)
    sm = compute_spike_mask(y) if spike_mask is None else np.asarray(spike_mask, dtype=bool)
    if v is not None and not v.any():                 # no valid label: nothing to score
        out_nan = {"n": float(n), **{k: float("nan") for k in METRIC_KEYS}, "n_spike_masked": 0.0, "n_valid": 0.0}
        if peaks_mask is not None:
            out_nan.update({k: float("nan") for k in PEAK_KEYS})
        out_nan.update(val.as_dict())
        return out_nan
    S = (lambda a: a) if v is None else (lambda a: a[v])  # noqa: E731  (identity without a validity mask)
    keep = ~sm if v is None else (~sm & v)
    e_med = np.abs(yh - median5(y))
    b = int(round(burn_in_s / ts))
    after = np.arange(n) >= b
    first = ~after
    if v is not None:
        after, first = after & v, first & v
    if v is None:
        t_star = int(np.argmax(y))
    else:
        idx = np.flatnonzero(v)
        t_star = int(idx[np.argmax(y[idx])])
    top = y >= np.quantile(S(y), 1.0 - top_share)
    if v is not None:
        top &= v
    ebar = onepole_error_filter(e if v is None else np.where(v, e, 0.0), filter_tau_s, ts)
    lo, hi = error_thresholds_k
    out: dict[str, float] = {
        "n": float(n),
        "mse": float(np.mean(S(e * e))),
        "mae": float(np.mean(S(ae))),
        "rmse": float(math.sqrt(np.mean(S(e * e)))),
        "bias": float(np.mean(S(e))),
        "linf": float(S(ae).max()),
        "linf_med5": float(S(e_med).max()),
        "linf_spikemask": _nanmax(ae[keep]),
        "linf_robust": _nanmax(e_med[keep]),
        "linf_after_burn_in": _nanmax(ae[after]),
        "linf_robust_after_burn_in": _nanmax(e_med[after & keep]),
        "linf_first_burn_in": _nanmax(ae[first]),
        "max_under": float(np.max(S(y - yh))),
        "err_at_argmax_y": float(e[t_star]),
        "abs_err_at_argmax_y": float(ae[t_star]),
        "mean_abs_err_top5pct_y": float(ae[top].mean()),
        "share_gt_2p5": float(np.mean(S(ae) > lo)),
        "share_gt_5": float(np.mean(S(ae) > hi)),
        "linf_filtered_5min": float(np.abs(S(ebar)).max()),
        "n_spike_masked": float(sm.sum()) if v is None else float((sm & v).sum()),
    }
    if v is not None:
        out["n_valid"] = float(v.sum())
    if peaks_mask is not None:
        pmask = np.asarray(peaks_mask, dtype=bool)
        if v is not None:
            pmask = pmask & v
        if pmask.any():
            out["linf_peaks"] = float(ae[pmask].max())
            out["mae_peaks"] = float(ae[pmask].mean())
            out["max_under_peaks"] = float(np.max((y - yh)[pmask]))
        else:
            out.update({k: float("nan") for k in PEAK_KEYS})
    out.update(val.as_dict())
    return out


def multi_target_metrics(
    Y: np.ndarray,
    Yhat: np.ndarray,
    targets: Sequence[str] = TARGETS,
    peaks_mask: np.ndarray | None = None,
    peaks_target: str = "pm",
    valid: np.ndarray | None = None,
    **kw: Any,
) -> dict[str, dict[str, float]]:
    """``profile_metrics`` for every column of ``Y``/``Yhat`` ([T, O]); the peaks mask (pm peaks) is
    applied to ``peaks_target`` only; ``valid`` ([T] bool, the scored frames) to every target.
    Returns ``{target: metrics}``."""
    Y = np.asarray(Y)
    Yhat = np.asarray(Yhat)
    if Y.ndim == 1:
        Y, Yhat = Y[:, None], Yhat[:, None]
    if Y.shape != Yhat.shape or Y.shape[1] != len(targets):
        raise ValueError(f"shapes {Y.shape}, {Yhat.shape} vs {len(targets)} targets")
    if valid is not None:
        kw = {**kw, "valid": valid}
    return {
        t: profile_metrics(Y[:, j], Yhat[:, j], peaks_mask=peaks_mask if t == peaks_target else None, **kw)
        for j, t in enumerate(targets)
    }


def mean_over_targets(per_target: Mapping[str, Mapping[str, float]]) -> dict[str, Any]:
    """Average every metric over the targets of one profile (the "4-target" numbers).

    The status is ``worst_status`` over the targets; when a target failed, every prediction-derived metric of the mean
    is NaN (a failed target is never averaged away); the counts ``n_invalid_*`` are summed (target-samples)."""
    common = set.intersection(*(set(m) for m in per_target.values()))
    keys = [k for k in next(iter(per_target.values()))
            if k != "n" and k in common and k not in STATUS_KEYS]                   # peak keys: pm only
    status = worst_status(status_of(m) for m in per_target.values())
    failed = status in FAILED_STATUSES
    pred_keys = set(METRIC_KEYS) | set(PEAK_KEYS)
    out: dict[str, Any] = {k: float("nan") if failed and k in pred_keys else
                           nanmean_finite([per_target[t][k] for t in per_target]) for k in keys}
    out["n"] = next(iter(per_target.values()))["n"]
    out["status"] = status
    for k in ("n_invalid_target", "n_invalid_pred"):
        out[k] = float(sum(float(m.get(k, 0.0)) for m in per_target.values()))
    return out


# ----------------------------------------------------------------------------------------------
# aggregation over profiles
# ----------------------------------------------------------------------------------------------
def _stats(values: Iterable[float]) -> dict[str, float]:
    v = np.asarray(list(values), dtype=np.float64)
    f = v[np.isfinite(v)]
    if f.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "min": float("nan"), "max": float("nan"), "n": 0}
    return {"mean": float(f.mean()), "std": float(f.std()), "min": float(f.min()), "max": float(f.max()),
            "n": int(f.size)}


def aggregate(per_profile: Sequence[Mapping[str, Any]], by_class: bool = True) -> dict[str, Any]:
    """Aggregate per-profile metric dicts of ONE target.

    Every dict holds the numeric metrics of ``profile_metrics`` and optionally ``profile_id`` and
    ``start_class``. Returns ``{"n_profiles", "metrics": {metric: {mean, std, min, max, n}},
    "pooled": {mse, mae, bias, rmse}, "by_start_class": {class: {"profiles": [...], "metrics": {...}}},
    "n_failed_profiles", "failed_profile_ids", "n_failed_samples", "n_no_valid_profiles"}`` (failure rule: module
    docstring).
    """
    if not per_profile:
        raise ValueError("no profiles")
    keys = [k for k, v in per_profile[0].items()
            if k not in ("profile_id", "start_class", "target", "split", "n") and k not in STATUS_KEYS
            and isinstance(v, (int, float))]
    pred_keys = set(METRIC_KEYS) | set(PEAK_KEYS)

    def block(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float]]:
        fail = any(status_of(d) in FAILED_STATUSES for d in rows)
        return {k: (_failed_stats(d[k] for d in rows) if fail and k in pred_keys else _stats(d[k] for d in rows))
                for k in keys}

    metrics = block(per_profile)
    failed = [d for d in per_profile if status_of(d) in FAILED_STATUSES]
    n = np.array([float(d["n"]) for d in per_profile])
    if failed:                                       # a failed profile is never pooled away
        pooled = {k: float("nan") for k in ("mse", "mae", "bias")}
    elif all("n_valid" in d for d in per_profile):   # metrics over valid samples: pool by n_valid, nan-aware
        nv = np.array([float(d["n_valid"]) for d in per_profile])
        pooled = {}
        for k in ("mse", "mae", "bias"):
            x = np.array([float(d[k]) for d in per_profile])
            f = np.isfinite(x) & (nv > 0)
            pooled[k] = float(np.sum(nv[f] * x[f]) / nv[f].sum()) if f.any() else float("nan")
    else:
        pooled = {
            k: float(np.sum(n * np.array([d[k] for d in per_profile])) / n.sum()) for k in ("mse", "mae", "bias")
        }
    pooled["rmse"] = math.sqrt(pooled["mse"])
    out: dict[str, Any] = {"n_profiles": len(per_profile), "n_samples": int(n.sum()), "metrics": metrics,
                           "pooled": pooled}
    if all("n_valid" in d for d in per_profile):
        out["n_valid_samples"] = int(sum(float(d["n_valid"]) for d in per_profile))
    if by_class and all("start_class" in d for d in per_profile):
        groups: dict[str, list[Mapping[str, Any]]] = {}
        for d in per_profile:
            groups.setdefault(str(d["start_class"]), []).append(d)
        out["by_start_class"] = {
            c: {"profiles": [d.get("profile_id") for d in g], "metrics": block(g)}
            for c, g in sorted(groups.items())
        }
    out.update(failure_counts(per_profile))
    return out


def _failed_stats(values: Iterable[float]) -> dict[str, float]:
    """Statistics of a metric over a set that holds a failed profile: NaN, ``n`` = the finite values."""
    s = _stats(values)
    return {"mean": float("nan"), "std": float("nan"), "min": float("nan"), "max": float("nan"), "n": s["n"]}


def failure_counts(per_profile: Sequence[Mapping[str, Any]], n_key: str | None = None) -> dict[str, Any]:
    """Trailing failure keys of an aggregate: ``n_failed_profiles``, ``failed_profile_ids`` (``profile_id`` or the
    row index), ``n_failed_samples`` (valid samples of the failed profiles: ``n_key``, else ``n_valid`` when present,
    else ``n``) and ``n_no_valid_profiles`` (skipped, status no_valid_samples)."""
    failed = [(i, d) for i, d in enumerate(per_profile) if status_of(d) in FAILED_STATUSES]

    def n_of(d: Mapping[str, Any]) -> float:
        k = n_key or ("n_valid" if "n_valid" in d else "n")
        return float(d.get(k, 0.0))

    return {"n_failed_profiles": len(failed),
            "failed_profile_ids": [d.get("profile_id", i) for i, d in failed],
            "n_failed_samples": int(sum(n_of(d) for _, d in failed)),
            "n_no_valid_profiles": sum(1 for d in per_profile if status_of(d) == STATUS_NO_VALID)}
