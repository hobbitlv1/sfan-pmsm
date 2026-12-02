"""Seed ensembles of finished runs (the specification "ensembling is cheap on the MCU", §9 step 9) and the step-9a headline helpers.

An ensemble of M trained models is evaluated exactly like a single model: every member runs on the full profile under
the same init protocol with ITS OWN state (oracle: each member's own lsq / pm-rule initial state; cold: each member's
states at T_b(0)), and the ensemble output is the plain mean of the member outputs::

    yhat_ens,t = (1/M) sum_m yhat_m,t          (all four targets, degC)

which is what the MCU computes when it runs M cells side by side (cost: M x params, M x state, M x MACs; no extra
state). The member predictions come from the ``preds.npz`` of the run folders (``<split>/p<pid>/{y,yhat}``, written by
``eval.evaluate.write_run``); the ensemble is then scored with ``eval.evaluate.evaluate_predictions`` (per-profile
metrics of ``eval.metrics``, per-split aggregates, start classes, and the fold-B' 0.25 Hz split ``test@0.25Hz`` =
8-sample block means of y and yhat).

Headline numbers (``headline_of``) are ``eval.report.headline`` on a summary dict; the **4-target aggregates** of the
published pfNDM / TNN-paper numbers (``four_target``)::

    pooled MSE over pm, sw, st, sy   = mean4.pooled.mse  (= sum over all target-samples / 4 n, equal n per target)
    L-inf max over targets           = max_o max_p linf_{p,o}
    L-inf mean over targets          = mean_o max_p linf_{p,o}   (the per-target-averaged reading, a footnote)

Sub-ensembles (``member_subsets``): every k-of-M combination (2-of-3 = three pairs) shows the trend with M.

Numerical failures: a member prediction that is non-finite on a scored sample propagates (the ensemble mean is NaN
there) into the per-profile status of ``eval.metrics`` and the NaN aggregates of ``metrics.aggregate``; the helpers
here never average it away: ``shares_after_burn_in`` is NaN when a profile has a non-finite prediction / target after
the burn-in (a NaN comparison would count as "within the threshold"), ``worst_sample`` reports the first non-finite
error as the worst sample (``status`` key), ``pooled`` gives a NaN L-inf when a profile's L-inf is NaN (Python's
``max`` would be order-dependent), and ``mean_std`` / ``seed_ci`` give NaN for a field that is non-finite in some rows
but finite in others (the rows evaluate the same profiles with the same masks, so a legitimately empty statistic is
empty in every row and only a failure makes it non-finite in some).

N members (step 9d, ``analyse_members``): every k-of-M sub-ensemble for k = M, M - 1, ..., 2 (5 seeds: 1 + 5 + 10 + 10
ensembles) plus the single members; the mean over the k-subsets of a quadratic score (pooled MSE, pm or 4-target, also
at 0.25 Hz: block means are linear) follows exactly (``mse_vs_k``)::

    E_k = C + (D - C) / k,   D = mean member MSE,   C = mean over member pairs i != j of <e_i, e_j> / n

(subsets drawn without replacement from the M members: P(i in S) = k / M, P(i, j in S) = k (k - 1) / (M (M - 1))), so
C = (M E_M - D) / (M - 1) is the infinite-ensemble limit of exchangeable members and a k-member ensemble gets the share
1 - 1/k of the gain D - C (2 members 50 %, 3 members 67 %, 5 members 80 %). L-inf has no such identity.
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from thermal.eval.evaluate import EvalProfile, evaluate_predictions
from thermal.eval.metrics import STATUS_INVALID_PRED, STATUS_INVALID_TARGET, TARGETS, classify, decimate_mean
from thermal.eval.report import Run, headline

#: Init-protocol folder tags of the SFAN runs (``sfan_runner.RunSpec.eval_inits``; the running-start rules
#: come from ``scripts/09_running_start.py``): oracle = lsq rule (loss states 0), oracle-run = loss states at the t = 0
#: steady state + lsq, oracle-run-steady = also the correction low-pass at its steady value, oracle-pm, cold.
INIT_TAGS: tuple[str, ...] = ("oracle", "oracle-run", "oracle-run-steady", "oracle-pm", "cold")


# ----------------------------------------------------------------------------------------------
# member predictions
# ----------------------------------------------------------------------------------------------
def load_preds(run_dir: Path | str) -> dict[str, dict[int, dict[str, np.ndarray]]]:
    """``preds.npz`` of a run folder -> {split: {pid: {"y": [T, O], "yhat": [T, O]}}} (float64)."""
    out: dict[str, dict[int, dict[str, np.ndarray]]] = {}
    with np.load(Path(run_dir) / "preds.npz") as z:
        for key in z.files:
            if key.count("/") != 2:                     # "targets" (column names)
                continue
            split, p, k = key.split("/")
            out.setdefault(split, {}).setdefault(int(p[1:]), {})[k] = np.asarray(z[key], dtype=np.float64)
    return out


def member_yhat(preds: Mapping[str, Mapping[int, Mapping[str, np.ndarray]]]) -> dict[int, np.ndarray]:
    """{pid: yhat} over every split of one member (a profile appears in one split only)."""
    out: dict[int, np.ndarray] = {}
    for split, d in preds.items():
        for pid, a in d.items():
            if pid in out:
                raise ValueError(f"profile {pid} appears in two splits")
            out[pid] = a["yhat"]
    return out


def ensemble_mean(members: Sequence[Mapping[int, np.ndarray]]) -> dict[int, np.ndarray]:
    """Plain mean of the member predictions per profile ({pid: [T, O]}); every member must hold the same profiles
    with the same shapes."""
    if not members:
        raise ValueError("no members")
    pids = set(members[0])
    for m in members[1:]:
        if set(m) != pids:
            raise ValueError(f"members cover different profiles: {sorted(pids)} vs {sorted(m)}")
    out: dict[int, np.ndarray] = {}
    for pid in sorted(pids):
        arrs = [np.asarray(m[pid], dtype=np.float64) for m in members]
        if any(a.shape != arrs[0].shape for a in arrs):
            raise ValueError(f"profile {pid}: member shapes differ {[a.shape for a in arrs]}")
        out[pid] = np.mean(np.stack(arrs), axis=0)
    return out


def member_subsets(members: Sequence[Any], k: int) -> list[tuple[Any, ...]]:
    """Every k-of-M combination of ``members`` (in order)."""
    if not 1 <= k <= len(members):
        raise ValueError(f"k = {k} for {len(members)} members")
    return list(itertools.combinations(members, k))


def subset_key(sub: Sequence[Any]) -> str:
    """Key of a member subset: ``m`` + the member labels concatenated (``m012``, ``m01234``; single-digit seeds)."""
    return "m" + "".join(str(s) for s in sub)


def ensemble_sizes(n_members: int) -> list[int]:
    """Sub-ensemble sizes evaluated for M members: M, M - 1, ..., 2 (3 members -> [3, 2], the step-9a set)."""
    return list(range(n_members, 1, -1))


# ----------------------------------------------------------------------------------------------
# evaluation
# ----------------------------------------------------------------------------------------------
def evaluate(preds: Mapping[int, np.ndarray], evals: Sequence[EvalProfile],
             decimate_splits: Mapping[str, int] | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Per-profile rows + per-split summary of {pid: yhat} on the evaluation profiles that have a prediction."""
    profs = [p for p in evals if p.pid in preds]
    return evaluate_predictions(preds, profs, TARGETS, decimate_splits=decimate_splits)


def as_run(summary: Mapping[str, Any], name: str = "ensemble", rows: Sequence[Mapping[str, Any]] | None = None,
           n_params: float | None = None) -> Run:
    """A ``report.Run`` view of an evaluated summary (for ``report.headline`` / the per-profile tables)."""
    met = {"splits": dict(summary), "targets": list(TARGETS), "n_params": n_params}
    return Run(name, Path("."), {}, met, pd.DataFrame(list(rows or [])))


def headline_of(summary: Mapping[str, Any], split: str = "test", target: str = "pm") -> dict[str, float]:
    """``report.headline`` numbers of a summary dict (one split, one target)."""
    return headline(as_run(summary), split, target)


def four_target(summary: Mapping[str, Any], split: str = "test") -> dict[str, float]:
    """4-target aggregates of one split (module docstring): pooled MSE, L-inf max and mean over targets, MAE."""
    s = summary.get(split, {})
    if not s:
        return {"t4_pooled_mse": math.nan, "t4_linf_max": math.nan, "t4_linf_mean": math.nan, "t4_pooled_mae": math.nan}
    per_t = [float(s[t]["metrics"]["linf"]["max"]) for t in TARGETS if t in s]
    return {"t4_pooled_mse": float(s["mean4"]["pooled"]["mse"]), "t4_linf_max": float(np.max(per_t)),
            "t4_linf_mean": float(np.mean(per_t)), "t4_pooled_mae": float(s["mean4"]["pooled"]["mae"])}


#: Headline fields of the step-9a tables: (key, source) with source = report.headline field or a four_target key.
HEADLINE_FIELDS: tuple[str, ...] = (
    "pooled_mse", "mae", "linf_max", "rob_max", "rbi_max", "rbi_mean", "under_max", "gt2p5", "gt5", "first20_max",
    "f5_max", "warm_linf", "near_coolant_linf", "hot_coolant_linf", "warm_rbi", "near_coolant_rbi",
)


def headline_row(summary: Mapping[str, Any], split: str = "test") -> dict[str, float]:
    """pm headline fields + 4-target aggregates of one split (flat dict of floats)."""
    h = headline_of(summary, split, "pm")
    row = {k: float(h.get(k, math.nan)) for k in HEADLINE_FIELDS}
    row.update(four_target(summary, split))
    return row


def shares_after_burn_in(preds: Mapping[int, np.ndarray], evals: Sequence[EvalProfile], split: str = "test",
                         target: int = 0, thresholds_k: tuple[float, float] = (2.5, 5.0), ts: float = 0.5,
                         burn_in_s: float = 1200.0) -> dict[str, float]:
    """Shares of |e| above the thresholds after the burn-in, mean over the profiles of ``split``
    (as ``gt2p5`` / ``gt5`` of ``report.headline``); profiles shorter than the burn-in are skipped. Both shares are
    NaN when a profile has a non-finite prediction or target after the burn-in (on its ``valid`` samples, if any)."""
    b = int(round(burn_in_s / ts))
    lo, hi = thresholds_k
    s_lo, s_hi = [], []
    for p in evals:
        if p.split != split or p.pid not in preds or p.y.shape[0] <= b:
            continue
        yh_b = np.asarray(preds[p.pid], dtype=np.float64)[b:, target]
        if classify(p.y[b:, target], yh_b, None if p.valid is None else np.asarray(p.valid)[b:]).failed:
            return {"gt2p5_bi": math.nan, "gt5_bi": math.nan}
        e = np.abs(yh_b - p.y[b:, target])
        s_lo.append(float(np.mean(e > lo)))
        s_hi.append(float(np.mean(e > hi)))
    return {"gt2p5_bi": float(np.mean(s_lo)) if s_lo else math.nan, "gt5_bi": float(np.mean(s_hi)) if s_hi else math.nan}


def mean_std(rows: Iterable[Mapping[str, float]]) -> dict[str, tuple[float, float]]:
    """Field-wise (mean, std ddof 0) over rows (nan-aware; std nan for fewer than 2 finite values). A field that is
    non-finite in some rows and finite in others is a numerical failure of those rows (module docstring): (nan, nan)."""
    rows = list(rows)
    if not rows:
        return {}
    out: dict[str, tuple[float, float]] = {}
    for k in rows[0]:
        v = np.array([float(r.get(k, math.nan)) for r in rows], dtype=np.float64)
        f = v[np.isfinite(v)]
        if 0 < f.size < v.size:
            out[k] = (math.nan, math.nan)
            continue
        out[k] = (float(f.mean()) if f.size else math.nan, float(f.std()) if f.size > 1 else math.nan)
    return out


def per_profile_metric(rows: Sequence[Mapping[str, Any]], metric: str = "linf", split: str = "test",
                       target: str = "pm") -> dict[int, float]:
    """{pid: metric} of evaluated rows (one split / target)."""
    return {int(r["profile_id"]): float(r[metric]) for r in rows if r["split"] == split and r["target"] == target}


# ----------------------------------------------------------------------------------------------
# N-member analysis (step 9a: 3 seeds; step 9d: 5 seeds)
# ----------------------------------------------------------------------------------------------
#: per-profile metrics kept for every member and sub-ensemble (test split, pm)
PER_PROFILE_METRICS: tuple[str, ...] = ("linf", "linf_robust_after_burn_in", "mse")
#: quadratic scores of a headline row (pm and 4-target pooled MSE): the subset means follow ``mse_vs_k`` exactly
QUADRATIC_FIELDS: tuple[str, ...] = ("pooled_mse", "t4_pooled_mse")


def splits_of(summary: Mapping[str, Any]) -> list[str]:
    """The test splits of a summary (``test`` and, on fold B', ``test@0.25Hz``)."""
    return [s for s in summary if s.startswith("test")]


def worst_sample(preds: Mapping[int, np.ndarray], evals: Sequence[EvalProfile], split: str = "test",
                 targets: Sequence[int] = (0,), factor: int = 1, ts: float = 0.5) -> dict[str, Any]:
    """Location of the largest |yhat - y| over the profiles of ``split`` and the given target columns (on
    ``factor``-sample block means when factor > 1): {pid, target, index, t_s (block start), err (signed, yhat - y),
    abs, y}; {} when no profile of the split has a prediction. A non-finite error is the worst sample: the first one
    found is reported with a trailing ``status`` (invalid_target / invalid_prediction) and is never replaced."""
    best: dict[str, Any] = {}
    best_rank = -math.inf
    cols = list(targets)
    for p in evals:
        if p.split != split or p.pid not in preds:
            continue
        y, yh = p.y[:, cols], np.asarray(preds[p.pid], dtype=np.float64)[:, cols]
        if factor > 1:
            y, yh = decimate_mean(y, factor), decimate_mean(yh, factor)
        with np.errstate(invalid="ignore"):
            e = yh - y
        bad = ~np.isfinite(e)
        if bad.any():
            i, j = np.unravel_index(int(np.argmax(bad)), e.shape)
            rank = math.inf
        else:
            i, j = np.unravel_index(int(np.argmax(np.abs(e))), e.shape)
            rank = float(abs(e[i, j]))
        if not best or rank > best_rank:
            best = {"pid": int(p.pid), "target": TARGETS[cols[j]], "index": int(i), "t_s": float(i * factor * ts),
                    "err": float(e[i, j]), "abs": float(abs(e[i, j])), "y": float(y[i, j])}
            if bad.any():
                best["status"] = STATUS_INVALID_TARGET if not np.isfinite(y[i, j]) else STATUS_INVALID_PRED
            best_rank = rank
    return best


def worst_samples(preds: Mapping[int, np.ndarray], evals: Sequence[EvalProfile],
                  decimate_splits: Mapping[str, int] | None = None, ts: float = 0.5) -> dict[str, dict[str, Any]]:
    """``worst_sample`` of pm and of all four targets on the test split and on every decimated split
    ({"test": {"pm": ..., "t4": ...}, "test@0.25Hz": {...}})."""
    jobs = [("test", "test", 1)] + [(f"{sp}@{1.0 / (ts * f):g}Hz", sp, f) for sp, f in (decimate_splits or {}).items()]
    return {name: {"pm": worst_sample(preds, evals, sp, (0,), f, ts),
                   "t4": worst_sample(preds, evals, sp, tuple(range(len(TARGETS))), f, ts)} for name, sp, f in jobs}


def mse_vs_k(member_mse: Sequence[float], full_mse: float) -> dict[str, Any]:
    """Exact mean over the k-subsets of a quadratic score (module docstring) from the member values D_i and the
    all-member ensemble E_M: D, the infinite-ensemble limit C = (M E_M - D) / (M - 1), E_k = C + (D - C) / k for
    k = 1 ... M and the share 1 - 1/k of the gain D - C reached with k members."""
    v = np.asarray(list(member_mse), dtype=np.float64)
    m = int(v.size)
    if m < 2:
        raise ValueError("mse_vs_k needs at least 2 members")
    d = float(v.mean())
    c = float((m * float(full_mse) - d) / (m - 1))
    return {"n_members": m, "D": d, "C": c, "E": {k: c + (d - c) / k for k in range(1, m + 1)},
            "gain_share": {k: 1.0 - 1.0 / k for k in range(1, m + 1)}}


def analyse_members(members: Mapping[Any, Mapping[int, np.ndarray]], evals: Sequence[EvalProfile],
                    decimate_splits: Mapping[str, int] | None = None,
                    recorded_mse: Mapping[Any, float] | None = None, extras: bool = False) -> dict[str, Any]:
    """Single members, every k-of-M sub-ensemble (k = M ... 2) and their summaries for one fold and init protocol.

    ``members``: {seed: {pid: yhat}} (insertion order = member order); ``recorded_mse``: {seed: test pm pooled MSE of
    the run's metrics.json} for the consistency check. Returns (the step-9a layout)::

        seeds                     {seed: {split: headline_row (+ after-burn-in shares on test), "val": row | None}}
        consistency_max_abs_dmse  max |re-evaluated - recorded| test pm pooled MSE (nan without recorded_mse)
        seed_mean_std             {split: mean_std over the members}
        seed_per_profile          {seed: {metric: {pid: value}}}
        ensembles                 {subset_key: {members, k, split: row, per_profile}}   k = M, M-1, ..., 2
        ens<k>_mean_std           {split: mean_std over the k-subsets}   for 2 <= k < max(M, 3)

    ``extras`` (step 9d) adds ``worst`` ({"seeds" | "ensembles": {label: worst_samples}}) and ``mse_vs_k``
    ({split: {field: mse_vs_k + "observed" (mean over the k-subsets) + "max_abs_dev"}}).
    """
    seeds = list(members)
    if not seeds:
        raise ValueError("no members")
    r: dict[str, Any] = {"seeds": {}, "consistency_max_abs_dmse": 0.0 if recorded_mse is not None else math.nan}
    seed_rows: dict[str, list[dict[str, float]]] = {}
    seed_pp: dict[Any, dict[str, dict[int, float]]] = {}
    worst: dict[str, dict[Any, Any]] = {"seeds": {}, "ensembles": {}}
    for s, yh in members.items():
        rows, summ = evaluate(yh, evals, decimate_splits)
        if recorded_mse is not None and s in recorded_mse:
            d = abs(summ["test"]["pm"]["pooled"]["mse"] - float(recorded_mse[s]))
            r["consistency_max_abs_dmse"] = max(r["consistency_max_abs_dmse"], float(d))
        r["seeds"][s] = {sp: headline_row(summ, sp) for sp in splits_of(summ)}
        r["seeds"][s]["test"].update(shares_after_burn_in(yh, evals))
        r["seeds"][s]["val"] = headline_row(summ, "val") if "val" in summ else None
        seed_pp[s] = {m: per_profile_metric(rows, m) for m in PER_PROFILE_METRICS}
        for sp in splits_of(summ):
            seed_rows.setdefault(sp, []).append(r["seeds"][s][sp])
        if extras:
            worst["seeds"][s] = worst_samples(yh, evals, decimate_splits)
    r["seed_mean_std"] = {sp: mean_std(v) for sp, v in seed_rows.items()}
    r["seed_per_profile"] = seed_pp
    r["ensembles"] = {}
    for k in ensemble_sizes(len(seeds)):
        for sub in member_subsets(seeds, k):
            yh = ensemble_mean([members[s] for s in sub])
            rows, summ = evaluate(yh, evals, decimate_splits)
            key = subset_key(sub)
            r["ensembles"][key] = {"members": list(sub), "k": k,
                                   **{sp: headline_row(summ, sp) for sp in splits_of(summ)},
                                   "per_profile": {m: per_profile_metric(rows, m) for m in PER_PROFILE_METRICS}}
            r["ensembles"][key]["test"].update(shares_after_burn_in(yh, evals))
            if extras:
                worst["ensembles"][key] = worst_samples(yh, evals, decimate_splits)
    for k in range(2, max(len(seeds), 3)):
        subs = [v for v in r["ensembles"].values() if v["k"] == k]
        r[f"ens{k}_mean_std"] = {sp: mean_std([p[sp] for p in subs]) for sp in seed_rows}
    if extras:
        r["worst"] = worst
        if len(seeds) >= 2:
            full = r["ensembles"][subset_key(seeds)]
            r["mse_vs_k"] = {}
            for sp in seed_rows:
                r["mse_vs_k"][sp] = {}
                for f in QUADRATIC_FIELDS:
                    cur = mse_vs_k([r["seeds"][s][sp][f] for s in seeds], full[sp][f])
                    obs = {1: float(np.mean([r["seeds"][s][sp][f] for s in seeds]))}
                    for k in ensemble_sizes(len(seeds)):
                        obs[k] = float(np.mean([v[sp][f] for v in r["ensembles"].values() if v["k"] == k]))
                    cur["observed"] = dict(sorted(obs.items()))
                    cur["max_abs_dev"] = float(max(abs(obs[k] - cur["E"][k]) for k in obs))
                    r["mse_vs_k"][sp][f] = cur
    return r


# ----------------------------------------------------------------------------------------------
# statistical strength: seed intervals and the session bootstrap (audit section 7)
# ----------------------------------------------------------------------------------------------
def seed_ci(values: Sequence[float], conf: float = 0.95) -> tuple[float, float, float]:
    """(mean, lo, hi): mean ± t_{(1+conf)/2, n-1} s / sqrt(n) over seeds (s = sample std, ddof 1); NaN for n < 2."""
    from scipy.stats import t as student_t

    v = np.asarray(list(values), dtype=np.float64)
    if 0 < np.count_nonzero(np.isfinite(v)) < v.size:      # failed in some seeds only (module docstring)
        return math.nan, math.nan, math.nan
    v = v[np.isfinite(v)]
    if v.size == 0:
        return math.nan, math.nan, math.nan
    m = float(v.mean())
    if v.size < 2:
        return m, math.nan, math.nan
    h = float(student_t.ppf(0.5 + conf / 2.0, v.size - 1) * v.std(ddof=1) / math.sqrt(v.size))
    return m, m - h, m + h


def error_stats(y: np.ndarray, yhat: np.ndarray) -> dict[str, dict[str, float]]:
    """Per-profile sufficient statistics: {'pm': {sse, n, linf}, 't4': {sse, n, linf}} (t4 = all four targets: sum
    of squared errors over targets x samples, n = 4 T, L-inf = max over targets)."""
    e = np.asarray(yhat, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    return {"pm": {"sse": float(np.sum(e[:, 0] ** 2)), "n": float(e.shape[0]), "linf": float(np.abs(e[:, 0]).max())},
            "t4": {"sse": float(np.sum(e ** 2)), "n": float(e.size), "linf": float(np.abs(e).max())}}


def stride(x: np.ndarray, factor: int) -> np.ndarray:
    """Every ``factor``-th sample (0, factor, 2 factor, ...) of the complete blocks (subsampling instead of block means)."""
    x = np.asarray(x)
    m = (x.shape[0] // factor) * factor
    return x[:m:factor]


def pooled(stats: Sequence[Mapping[str, float]]) -> dict[str, float]:
    """pooled MSE (sum sse / sum n), per-profile-mean MSE and L-inf max over a list of per-profile stats (NaN when a
    profile's L-inf is NaN)."""
    sse = np.array([s["sse"] for s in stats])
    n = np.array([s["n"] for s in stats])
    li = [float(s["linf"]) for s in stats]
    return {"pooled_mse": float(sse.sum() / n.sum()), "profile_mean_mse": float(np.mean(sse / n)),
            "linf": float(max(li)) if not any(math.isnan(x) for x in li) else math.nan}


def session_bootstrap(per_profile: Sequence[Mapping[str, float]], n_boot: int = 20000, seed: int = 0,
                      conf: float = 0.95) -> dict[str, Any]:
    """Bootstrap over sessions (profiles drawn with replacement, as many as there are) of the seed-averaged
    per-profile stats -> percentile intervals of pooled MSE and L-inf max, plus the leave-one-profile-out ranges.
    With 2 sessions only 3 distinct resamples exist: the interval is essentially [one session, the other]."""
    rng = np.random.default_rng(seed)
    P = len(per_profile)
    sse = np.array([s["sse"] for s in per_profile])
    n = np.array([s["n"] for s in per_profile])
    li = np.array([s["linf"] for s in per_profile])
    idx = rng.integers(0, P, size=(n_boot, P))
    mse_b = sse[idx].sum(1) / n[idx].sum(1)
    linf_b = li[idx].max(1)
    lo, hi = 50.0 * (1.0 - conf), 50.0 * (1.0 + conf)
    out: dict[str, Any] = {"n_sessions": P, "n_boot": n_boot,
                           "pooled_mse": [float(np.percentile(mse_b, lo)), float(np.percentile(mse_b, hi))],
                           "linf": [float(np.percentile(linf_b, lo)), float(np.percentile(linf_b, hi))]}
    if P > 1:
        loo = [pooled([per_profile[j] for j in range(P) if j != i]) for i in range(P)]
        out["loo_pooled_mse"] = [min(x["pooled_mse"] for x in loo), max(x["pooled_mse"] for x in loo)]
        out["loo_linf"] = [min(x["linf"] for x in loo), max(x["linf"] for x in loo)]
    return out


def seed_averaged(per_seed: Sequence[Mapping[int, Mapping[str, float]]]) -> list[dict[str, float]]:
    """[{sse, n, linf}] per profile, averaged over seeds (sse and L-inf; n is common)."""
    pids = sorted(per_seed[0])
    return [{"sse": float(np.mean([d[p]["sse"] for d in per_seed])), "n": float(per_seed[0][p]["n"]),
             "linf": float(np.mean([d[p]["linf"] for d in per_seed]))} for p in pids]


def mcu_cost(n_members: int, params: int = 1355, n_state: int = 73, macs_per_step: int = 3000) -> dict[str, int]:
    """Deployment cost of an M-member ensemble on the M55 (fp32 cell + fp64 state update per member)."""
    return {"members": n_members, "params": n_members * params, "state_values": n_members * n_state,
            "macs_per_step_approx": n_members * macs_per_step}
