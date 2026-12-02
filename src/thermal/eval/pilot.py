"""Step 15 pilot collector: the pre-registered selection signals of a pilot arm and of the
frozen baseline, and the decision rule. Used by ``scripts/15_pilot_collect.py``; non-test data only.

**Signals (every one computed per model = per arm and seed; lower is better unless stated).**

* ``rule`` -- the {58, 71} rule (``scripts/03_collect_results.py``): mean over profile 58 (split hpo)
  and 71 (split val) of the cold-init pm ``linf_robust_after_burn_in`` of the run's ``cold`` folder; tie-breaker
  (difference < ``TIE_K`` = 0.1 K) ``cold_pooled_mse`` = the n-weighted pooled cold-init pm MSE over {58, 71}.
* ``oracle_pooled_mse``, ``oracle_rbi`` -- the same two profiles under the lsq oracle (``oracle`` folder): pooled pm
  MSE (gate (i) of §36.2) and the mean robust L-inf after the burn-in (gate (iv)); the per-profile values and the max
  are kept as well.
* ``J`` -- the restart probe (§36.2 gate (ii), the step-11 definition): cold restarts (every state at T_b(t0),
  ``SFAN.init_state('cold')`` at the window's first row) at t0 = 0 and at the 40 random t0 of step 11 Part A on each of
  58 and 71 (82 restarts), 30-min windows truncated at the profile end, metric = pm robust L-inf over the window
  against the profile-wide median-5 reference with its spike mask (``sfan_runner.oracle_restarts`` with a cold
  ``state_fn``); J = mean over every restart; ``J_start`` (t0 = 0) and ``J_mid`` (t0 > 0) split it; the startup
  breakdown ``bd_<window>_<metric>`` (rotor MAE, max |e| and max under-prediction in [0, 1), [1, 5), [5, 20) min,
  ``eval.saved_state.window_metrics`` through ``restart_windows.cold_restart_rows`` on the same windows) is the mean
  over the restarts. Both functions are run and must agree per restart (``probe_restarts``).
* ``correction_share`` -- gate (iii): mean over the fold-C training sessions under the lsq init of
  mean_t |cbar_pm,t| / r_max (``sfan_runner.correction_share``); compared as a ratio to the base mean (<= 1.5 x).
* ``bb_<init>_<metric>`` -- gate (iii): the backbone-only rotor error (``SFANOutput.y_lin``, corrections zeroed;
  ``sfan_runner.backbone_only_metrics``) on 58 and 71 under ``cold`` and ``lsq``: MAE, max |e| (``linf``) and the
  robust L-inf after the burn-in (``rbi``), mean over the two profiles; ``full_<init>_<metric>`` = the full model on the
  same pass (context).

**Decision rule (§36 header, §36.5, §36.2).** Per signal: difference = arm mean - base mean; threshold = the larger of
the two seed standard deviations (ddof 0; a single-seed arm has sd 0, so the base's sd); "better" when the difference
is below -threshold, "worse" above +threshold, else "indistinguishable"; a non-finite value gives "n/a" (never
better, never "not worse"). Elimination (§36.5): an arm worse than the base on both the {58, 71} rule and J is
dropped. R-A arms (``s15-restart``, ``s15-restart-start``) are judged by the four gates of §36.2 instead: (i)
oracle pooled pm MSE on {58, 71} not worse; (ii) J better; (iii) every backbone-only signal (3 metrics x 2 inits)
not worse AND correction share <= 1.5 x the base mean; (iv) oracle robust L-inf after burn-in on {58, 71} not worse.
A candidate that passes (ii) but fails (i) or (iii) is "reported, not adopted".

**Step 16: the jointly trained initializer (arm protocol ``f0``).** A model trained from its own f0
start is read under that start on the arm side: ``start_signals(rows, 'f0')`` on the arm's ``f0`` folder
(``f0_pooled_mse``, ``f0_rbi``, ... = the ``oracle_*`` signals of the comparable start), the backbone-only signals also
under init 'f0' (``bb_f0_*``; ``BB_INITS_F0``) and ``correction_share_f0`` (the share under init 'f0'). ``protocol_map``
pairs every base key with the arm key it is compared with (arm ``f0_*`` / ``bb_f0_*`` / ``full_f0_*`` against base
``oracle_*`` / ``bb_lsq_*`` / ``full_lsq_*``; the base keeps its lsq folder and init); the arm's own lsq values stay as
context. The gates of §36.21 (``f0_joint_gates`` / ``decide_f0_joint``): (i) the comparable-start pooled pm MSE on
{58, 71} not worse; (ii) J not worse (both sides cold; the R-A gate asked for "better"); (iii) the correction share
under lsq AND under f0 each <= 1.5 x the base's lsq mean, and every backbone-only signal not worse (cold against cold,
the comparable start against lsq); (iv) the comparable-start robust L-inf after the burn-in on {58, 71} not worse; pass
= all four. ``fold_d_candidate``: the first passing arm in the stated order (plan: mix10, then dense5), else none.

**Step 22: the series-state arms (``SERIES_ARMS``; both sides under lsq and cold, arm protocol
``oracle``).** ``series_gates`` / ``decide_series``: (i) ``oracle_pooled_mse`` not worse; (ii) ``J`` not worse; (iii)
every ``BACKBONE_KEYS`` signal not worse AND the correction share <= 1.5 x the base mean; (iv) ``oracle_rbi`` not
worse; pass = all four. One primary signal, ``SERIES_PRIMARY`` = ``bb_lsq_mae`` (the rotor MAE of the linear part alone
under lsq on {58, 71}): an arm ADVANCES to the fold-D read only when it passes all four gates, its primary signal is
"better" and it is ``SERIES_ADVANCE_ARM`` (the context arm is reported and cannot advance under §66). The rule declares
"better" in 14.6 % of comparisons with no true difference (step 21), which is why one signal is named and not "any".

**Test split.** Every per-profile row is read through ``read_nontest_rows``: rows whose split is not hpo / val are
discarded before any value is parsed, and ``assert_nontest`` guards every function that consumes rows; run metadata
is read through a key whitelist that never contains ``splits`` (test aggregates); ``learned_constants.json`` is read
without ``tau_observed_s`` (computed on the test profiles).
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

NONTEST_SPLITS: tuple[str, ...] = ("hpo", "val")
#: The two profiles of the {58, 71} rule and their split in fold C.
RULE_PROFILES: dict[int, str] = {58: "hpo", 71: "val"}
TIE_K: float = 0.1
SHARE_FACTOR: float = 1.5
BETTER, WORSE, SAME, NA = "better", "worse", "indistinguishable", "n/a"
#: R-A arms, judged by the four gates instead of the §36.5 elimination.
RESTART_ARMS: tuple[str, ...] = ("s15-restart", "s15-restart-start")

# step-11 Part A restart set (scripts/11_start_rule.py: HORIZON_S, TS, T0_LO, PROBE_N, PROBE_RNG)
STEP11_HORIZON_S: float = 1800.0
STEP11_TS_S: float = 0.5
STEP11_T0_LO: int = 600
STEP11_PROBE_N: int = 40
STEP11_PROBE_RNG: int = 11000
STEP11_PROBE_RUNS: tuple[str, ...] = tuple(f"sfan__v3-dense__C__oracle__dg-slew1__s{s}" for s in (0, 1, 2))

BB_INITS: dict[str, str] = {"cold": "cold", "lsq": "oracle-lsq"}
BB_METRICS: dict[str, str] = {"mae": "pm_mae", "linf": "pm_linf", "rbi": "pm_linf_robust_after_burn_in"}
BACKBONE_KEYS: tuple[str, ...] = tuple(f"bb_{i}_{m}" for i in BB_INITS for m in BB_METRICS)
FULL_KEYS: tuple[str, ...] = tuple(f"full_{i}_{m}" for i in BB_INITS for m in BB_METRICS)
BREAKDOWN_WINDOWS: tuple[str, ...] = ("0-1", "1-5", "5-20")
BREAKDOWN_METRICS: tuple[str, ...] = ("mae", "max_abs", "max_under")
BREAKDOWN_KEYS: tuple[str, ...] = tuple(f"bd_{w}_{m}" for w in BREAKDOWN_WINDOWS for m in BREAKDOWN_METRICS)
#: metrics.json keys the collector may read (never 'splits'; ``correction_share_f0``: step-16 f0 models only).
META_KEYS: tuple[str, ...] = ("variant", "fold", "seed", "best_epoch", "best_val_score", "train_time_s", "epochs_run",
                              "stopped_early", "n_params", "n_state", "state_layout", "correction_share",
                              "backbone_only", "correction_share_f0")
#: Step 16: arm-side evaluation protocols of the comparable start (``oracle`` = lsq, ``f0`` = the jointly
#: trained initializer); the oracle-folder signals of the start, the backbone-only inits with 'f0' and their keys.
ARM_PROTOCOLS: tuple[str, ...] = ("oracle", "f0")
START_SUFFIXES: tuple[str, ...] = ("pooled_mse", "mse_58", "mse_71", "rbi", "rbi_58", "rbi_71", "rbi_max")
BB_INITS_F0: dict[str, str] = {**BB_INITS, "f0": "f0"}
F0_START_KEYS: tuple[str, ...] = tuple(f"f0_{k}" for k in START_SUFFIXES)
F0_BACKBONE_KEYS: tuple[str, ...] = tuple(f"bb_f0_{m}" for m in BB_METRICS)
F0_FULL_KEYS: tuple[str, ...] = tuple(f"full_f0_{m}" for m in BB_METRICS)
#: Step 22: the series-state arms, their one primary signal and the only arm that may advance to fold D.
SERIES_ARMS: tuple[str, ...] = ("s22-series-cu", "s22-series-all")
SERIES_PRIMARY: str = "bb_lsq_mae"
SERIES_ADVANCE_ARM: str = "s22-series-cu"
#: Fold-D candidate order of §36.21 (the primary candidate first).
F0_JOINT_ORDER: tuple[str, ...] = ("s16-f0joint-mix10", "s16-f0joint-dense5")
#: Numeric columns of a per-profile row that the collector uses.
ROW_FLOATS: tuple[str, ...] = ("n", "mse", "mae", "linf", "linf_robust", "linf_robust_after_burn_in")


# ----------------------------------------------------------------------------------------------
# reading run folders (non-test rows and whitelisted keys only)
# ----------------------------------------------------------------------------------------------
def assert_nontest(rows: Iterable[Mapping[str, Any]], where: str = "") -> None:
    """Raise ``AssertionError`` if any row's split is not hpo / val (the pilot never reads a test row)."""
    bad = sorted({str(r.get("split")) for r in rows if r.get("split") not in NONTEST_SPLITS})
    if bad:
        raise AssertionError(f"non-test rows expected{where}, got split(s) {bad}")


def read_nontest_rows(path: Path | str, target: str = "pm") -> list[dict[str, Any]]:
    """The hpo / val rows of a ``per_profile.csv`` for ``target`` (default pm): every other row is discarded on the
    split column before any of its values is parsed; the kept rows carry ``split``, ``profile_id`` (int),
    ``target``, ``start_class``, ``status`` and the ``ROW_FLOATS`` as floats."""
    out = []
    with open(path, newline="", encoding="utf-8") as fh:
        for raw in csv.DictReader(fh):
            if raw.get("split") not in NONTEST_SPLITS:
                continue
            if raw.get("target") != target:
                continue
            row: dict[str, Any] = {"split": raw["split"], "profile_id": int(float(raw["profile_id"])),
                                   "target": raw["target"], "start_class": raw.get("start_class"),
                                   "status": raw.get("status", "ok")}
            for k in ROW_FLOATS:
                v = raw.get(k, "")
                row[k] = float(v) if v not in ("", None) else math.nan
            out.append(row)
    assert_nontest(out, f" in {path}")
    return out


def read_run_meta(path: Path | str) -> dict[str, Any]:
    """Whitelisted keys (``META_KEYS``) of a run's metrics.json; the test aggregates ('splits') are never returned."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k: d[k] for k in META_KEYS if k in d}


def read_tau(path: Path | str) -> dict[str, Any]:
    """Scheduled time constants of a run's learned_constants.json: tau at 0 and 6,000 rpm (40 degC coolant), their
    min / max over the coolant grid (20-80 degC), tau0, the scheduling bounds and beta (scalar / per pole).
    ``tau_observed_s`` (computed on the test profiles) is not read."""
    c = json.loads(Path(path).read_text(encoding="utf-8"))
    cfg = c.get("config", {})
    grid = c.get("schedule_grid", {})
    speeds = list(grid.get("speed_rpm", []))
    out: dict[str, Any] = {"tau0_s": c.get("tau0_s"), "tau_bounds_s": c.get("tau_bounds_s"),
                           "beta": cfg.get("beta"), "beta_slow": cfg.get("beta_slow"),
                           "beta_slow_from": cfg.get("beta_slow_from"), "beta_per_pole": c.get("beta_per_pole"),
                           "state_layout": c.get("state_layout")}
    at = c.get("tau_at_speed_s", {})
    out["coolant_c"] = at.get("coolant_c")
    out["tau_0rpm_s"], out["tau_6000rpm_s"] = at.get("speed_0rpm"), at.get("speed_6000rpm")
    tau = grid.get("tau_s")
    if tau is not None and 0.0 in speeds and 6000.0 in speeds:
        t = np.asarray(tau, dtype=np.float64)                     # [coolant, speed, pole]
        for rpm in (0, 6000):
            j = speeds.index(float(rpm))
            out[f"tau_{rpm}rpm_coolant_range_s"] = {"min": t[:, j].min(0).tolist(), "max": t[:, j].max(0).tolist(),
                                                    "coolant_c": list(grid.get("coolant_c", []))}
    return out


# ----------------------------------------------------------------------------------------------
# the {58, 71} rule and the oracle signals of the same two profiles
# ----------------------------------------------------------------------------------------------
def _rule_rows(rows: Sequence[Mapping[str, Any]], where: str) -> dict[int, Mapping[str, Any]]:
    assert_nontest(rows, where)
    by: dict[int, Mapping[str, Any]] = {}
    for r in rows:
        if r.get("target", "pm") != "pm":
            continue
        pid = int(r["profile_id"])
        if pid in RULE_PROFILES:
            if r["split"] != RULE_PROFILES[pid]:
                raise ValueError(f"profile {pid} has split {r['split']!r}{where}, expected {RULE_PROFILES[pid]!r}")
            if pid in by:
                raise ValueError(f"profile {pid} appears twice{where}")
            by[pid] = r
    missing = sorted(set(RULE_PROFILES) - set(by))
    if missing:
        raise ValueError(f"profiles {missing} missing{where}")
    return by


def pooled_mse(rows: Iterable[Mapping[str, Any]]) -> float:
    """n-weighted pooled MSE of per-profile rows."""
    rows = list(rows)
    n = np.array([float(r["n"]) for r in rows])
    m = np.array([float(r["mse"]) for r in rows])
    return float((n * m).sum() / n.sum()) if rows and n.sum() > 0 else math.nan


def rule_signals(cold_rows: Sequence[Mapping[str, Any]], oracle_rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """The {58, 71} rule and its tie-breaker (cold rows), the oracle pooled MSE and robust L-inf after burn-in on the
    same two profiles (oracle rows). Rows: pm rows of per_profile.csv (``read_nontest_rows``)."""
    c, o = _rule_rows(cold_rows, " (cold)"), _rule_rows(oracle_rows, " (oracle)")
    pids = sorted(RULE_PROFILES)
    out = {"rule": float(np.mean([c[p]["linf_robust_after_burn_in"] for p in pids])),
           "cold_pooled_mse": pooled_mse(c[p] for p in pids),
           "oracle_pooled_mse": pooled_mse(o[p] for p in pids),
           "oracle_rbi": float(np.mean([o[p]["linf_robust_after_burn_in"] for p in pids])),
           "oracle_rbi_max": float(np.max([o[p]["linf_robust_after_burn_in"] for p in pids]))}
    for p in pids:
        out[f"rule_{p}"] = float(c[p]["linf_robust_after_burn_in"])
        out[f"cold_mse_{p}"] = float(c[p]["mse"])
        out[f"oracle_mse_{p}"] = float(o[p]["mse"])
        out[f"oracle_rbi_{p}"] = float(o[p]["linf_robust_after_burn_in"])
    return out


def start_signals(rows: Sequence[Mapping[str, Any]], prefix: str = "f0") -> dict[str, float]:
    """The start signals of ``rule_signals`` (pooled pm MSE, robust L-inf after the burn-in: mean, max, per profile) on
    the {58, 71} rows of one evaluation folder, keys ``<prefix>_<START_SUFFIXES>`` (step 16: the arm's ``f0`` folder,
    prefix 'f0'; with prefix 'oracle' the values equal ``rule_signals``' oracle keys)."""
    o = _rule_rows(rows, f" ({prefix})")
    pids = sorted(RULE_PROFILES)
    out = {f"{prefix}_pooled_mse": pooled_mse(o[p] for p in pids),
           f"{prefix}_rbi": float(np.mean([o[p]["linf_robust_after_burn_in"] for p in pids])),
           f"{prefix}_rbi_max": float(np.max([o[p]["linf_robust_after_burn_in"] for p in pids]))}
    for p in pids:
        out[f"{prefix}_mse_{p}"] = float(o[p]["mse"])
        out[f"{prefix}_rbi_{p}"] = float(o[p]["linf_robust_after_burn_in"])
    return out


def protocol_map(protocol: str = "oracle") -> dict[str, str]:
    """{base signal key: arm signal key} of the keys whose arm side differs under the arm ``protocol`` (``oracle``:
    none; ``f0``: the start signals of the arm's ``f0`` folder and the backbone-only / full-model signals under init
    'f0' against the base's lsq ones). Every key not listed is compared with itself."""
    if protocol not in ARM_PROTOCOLS:
        raise ValueError(f"unknown arm protocol {protocol!r} (expected one of {ARM_PROTOCOLS})")
    if protocol == "oracle":
        return {}
    out = {f"oracle_{k}": f"f0_{k}" for k in START_SUFFIXES}
    out.update({f"{kind}_lsq_{m}": f"{kind}_f0_{m}" for kind in ("bb", "full") for m in BB_METRICS})
    return out


# ----------------------------------------------------------------------------------------------
# restart probe (J)
# ----------------------------------------------------------------------------------------------
def step11_t0s(pid: int, T: int, n_random: int = STEP11_PROBE_N, rng_base: int = STEP11_PROBE_RNG,
               horizon_s: float = STEP11_HORIZON_S, ts: float = STEP11_TS_S, t0_lo: int = STEP11_T0_LO) -> list[int]:
    """The step-11 generator (``scripts/11_start_rule.py restart_t0s``): t0 = 0 plus ``n_random`` random start steps
    in [5 min, T - 30 min], ``default_rng(rng_base + pid)``; the same set for every model."""
    rng = np.random.default_rng(rng_base + int(pid))
    hi = T - int(round(horizon_s / ts))
    t = [0]
    if hi > t0_lo:
        t += sorted(int(x) for x in rng.integers(t0_lo, hi, size=n_random))
    return t


def stored_step11_t0s(select: Mapping[str, Any], pids: Sequence[int] = tuple(RULE_PROFILES),
                      runs: Sequence[str] = STEP11_PROBE_RUNS) -> dict[int, list[int]]:
    """The probe t0 lists of step 11 Part A (``reports/step11_select.json`` ['A']['restarts'], signal 'probe', rule
    'lsq'), per profile in stored order; raises if the three fold-C seeds do not share one list."""
    lists: dict[tuple[str, int], list[int]] = {}
    for r in select["A"]["restarts"]:
        if r.get("signal") == "probe" and r.get("rule") == "lsq" and r["run"] in runs and int(r["pid"]) in pids:
            lists.setdefault((r["run"], int(r["pid"])), []).append(int(r["t0"]))
    out: dict[int, list[int]] = {}
    for p in pids:
        per_run = [lists.get((run, int(p))) for run in runs]
        if any(v is None for v in per_run):
            raise ValueError(f"step-11 probe restarts of profile {p} missing for some of {list(runs)}")
        if any(v != per_run[0] for v in per_run):
            raise ValueError(f"step-11 probe t0 lists of profile {p} differ between seeds")
        out[int(p)] = list(per_run[0])
    return out


def stored_step11_rows(select: Mapping[str, Any], run: str, rule: str = "lsq") -> dict[tuple[int, int], float]:
    """(pid, t0) -> stored pm_linf_robust of one run and rule of step 11 Part A (probe signal)."""
    return {(int(r["pid"]), int(r["t0"])): float(r["pm_linf_robust"]) for r in select["A"]["restarts"]
            if r.get("signal") == "probe" and r["run"] == run and r.get("rule") == rule}


def probe_restarts(model: Any, inp: Any, t0s: Sequence[int], horizon_s: float = STEP11_HORIZON_S,
                   ts: float = STEP11_TS_S, with_lsq: bool = False, tol_k: float = 1e-4) -> list[dict[str, Any]]:
    """Cold restarts of ``model`` inside one profile (``ProfileInputs``) at the steps ``t0s``, each rolled out for
    ``horizon_s`` (truncated at the profile end). One row per restart: ``pm_linf_robust`` (cold) from
    ``sfan_runner.oracle_restarts`` with a cold state function, the startup breakdown of
    ``restart_windows.cold_restart_rows`` on the same windows (its own ``pm_linf_robust`` must agree within ``tol_k``),
    the window facts of ``oracle_restarts``, and with ``with_lsq`` the lsq-restart ``pm_linf_robust_lsq``."""
    import torch

    from thermal.train import restart_windows as rw
    from thermal.train.sfan_runner import oracle_restarts

    if getattr(inp, "w", None) is not None:
        raise ValueError("the restart probe is defined for profiles without label weights (measures_v2)")
    t0s = [int(t) for t in t0s]
    fns = {"cold": lambda p, tc, ta, y0: model.init_state(p, tc, ta, "cold", y0)}
    if with_lsq:
        fns["lsq"] = lambda p, tc, ta, y0: model.init_state(p, tc, ta, "oracle-lsq", y0)
    with torch.no_grad():
        orows = oracle_restarts(model, inp, t0s, fns, horizon_s)
        crows = rw.cold_restart_rows(model, inp.pid, inp.phi, inp.temps[:, 0], inp.temps[:, 1], inp.y, ts, None,
                                     grid_min=[t * ts / 60.0 for t in t0s], window_s=horizon_s, min_s=ts)
    if [r["t0"] for r in crows] != t0s:
        raise RuntimeError("cold_restart_rows did not reproduce the requested t0 list")
    by = {(r["t0"], r["rule"]): r for r in orows}
    out = []
    for i, (t0, cr) in enumerate(zip(t0s, crows)):
        o = by[(t0, "cold")]
        if not (abs(o["pm_linf_robust"] - cr["pm_linf_robust"]) <= tol_k or
                (not math.isfinite(o["pm_linf_robust"]) and not cr["finite"])):
            raise RuntimeError(f"restart t0 {t0} of profile {inp.pid}: oracle_restarts {o['pm_linf_robust']} vs "
                               f"cold_restart_rows {cr['pm_linf_robust']}")
        row = {"pid": int(inp.pid), "t0": t0, "t0_s": t0 * ts, "n_steps": int(o["n_steps"]),
               "finite": bool(cr["finite"]) and math.isfinite(o["pm_linf_robust"]),
               "pm_linf_robust": float(o["pm_linf_robust"]),
               "pm_linf_robust_check": float(cr["pm_linf_robust"]), "pm_linf": float(o["pm_linf"]),
               "pm_mse": float(o["pm_mse"]), "pm_e0": float(o["pm_e0"]), "n0_rpm": float(o["n0_rpm"]),
               "is0_a": float(o["is0_a"]), "pm_minus_coolant_k": float(o["pm_minus_coolant_k"])}
        for w in BREAKDOWN_WINDOWS:
            row[w] = dict(cr[w])
        if with_lsq:
            row["pm_linf_robust_lsq"] = float(by[(t0, "lsq")]["pm_linf_robust"])
        out.append(row)
    return out


def restart_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """J (mean pm robust L-inf over every restart; +inf when a window is non-finite or no restart exists), J_start
    (t0 = 0), J_mid (t0 > 0), the counts, the breakdown means ``bd_<window>_<metric>`` over the restarts that reach the
    window (``restart_windows.breakdown_means`` semantics) and, when present, J_lsq (lsq restarts, reference)."""
    def jmean(rs: Sequence[Mapping[str, Any]], key: str = "pm_linf_robust") -> float:
        if not rs or not all(r.get("finite", True) for r in rs):
            return math.inf
        v = np.array([float(r[key]) for r in rs], dtype=np.float64)
        return float(v.mean()) if np.isfinite(v).all() else math.inf

    start = [r for r in rows if int(r["t0"]) == 0]
    mid = [r for r in rows if int(r["t0"]) > 0]
    out: dict[str, float] = {"J": jmean(rows), "J_start": jmean(start), "J_mid": jmean(mid),
                             "n_restarts": len(rows), "n_start": len(start), "n_mid": len(mid)}
    for w in BREAKDOWN_WINDOWS:
        for m in BREAKDOWN_METRICS:
            v = np.array([r[w][m] for r in rows if w in r and r[w].get("n", 0) > 0], dtype=np.float64)
            v = v[~np.isnan(v)]
            out[f"bd_{w}_{m}"] = float(v.mean()) if v.size else math.nan
    if rows and all("pm_linf_robust_lsq" in r for r in rows):
        out["J_lsq"] = jmean(rows, "pm_linf_robust_lsq")
    return out


# ----------------------------------------------------------------------------------------------
# backbone-only and correction share
# ----------------------------------------------------------------------------------------------
def backbone_signals(model: Any, inputs: Mapping[int, Any], ts: float = STEP11_TS_S,
                     inits: Mapping[str, str] = BB_INITS) -> dict[str, Any]:
    """``sfan_runner.backbone_only_metrics`` per profile of {58, 71} (one profile per call, as the stored val-only
    key was computed) -> {'per_profile': {pid: <its output>}, 'bb_<init>_<metric>' / 'full_<init>_<metric>': mean over
    the profiles}; ``inits`` = {label: init argument} (step 16: ``BB_INITS_F0`` adds 'f0')."""
    from thermal.train.sfan_runner import backbone_only_metrics

    per = {int(p): backbone_only_metrics(model, [inputs[int(p)]], ts, inits=tuple(inits.values()))
           for p in sorted(RULE_PROFILES)}
    out: dict[str, Any] = {"per_profile": {}}
    for p, d in per.items():
        out["per_profile"][p] = {init: {kind: d[arg][kind] for kind in ("backbone", "full")}
                                 for init, arg in inits.items()}
    for init, arg in inits.items():
        for m, key in BB_METRICS.items():
            out[f"bb_{init}_{m}"] = float(np.mean([per[p][arg]["backbone"][key] for p in per]))
            out[f"full_{init}_{m}"] = float(np.mean([per[p][arg]["full"][key] for p in per]))
    return out


def stored_backbone_check(stored: Mapping[str, Any] | None, ours: Mapping[str, Any], pid: int = 71,
                          inits: Mapping[str, str] = BB_INITS) -> dict[str, Any] | None:
    """Max |stored - ours| over the stored ``backbone_only`` per-profile values of ``pid`` (the validation profile, the
    only one the training run stores) for the ``inits`` (step 16: ``BB_INITS_F0``); None when the run stores none (runs
    before step 15)."""
    if not stored:
        return None
    diffs = {}
    for init, arg in inits.items():
        sp = stored.get(arg, {}).get("per_profile", {}).get(str(pid))
        if sp is None:
            continue
        for kind in ("backbone", "full"):
            for key in BB_METRICS.values():
                diffs[f"{init}/{kind}/{key}"] = abs(float(sp[kind][key]) - float(ours["per_profile"][pid][init][kind][key]))
    return {"pid": pid, "max_abs_diff": max(diffs.values()) if diffs else math.nan, "diffs": diffs}


# ----------------------------------------------------------------------------------------------
# decision rule
# ----------------------------------------------------------------------------------------------
def mean_sd(values: Sequence[float]) -> tuple[float, float]:
    """(mean, population sd, ddof 0) of the values; (nan, nan) for none; non-finite values propagate."""
    v = np.asarray(list(values), dtype=np.float64)
    if v.size == 0:
        return math.nan, math.nan
    if not np.isfinite(v).all():
        return (math.inf if np.isposinf(v).any() and not np.isnan(v).any() else math.nan), math.nan
    return float(v.mean()), float(v.std(ddof=0))


def classify(diff: float, threshold: float) -> str:
    """Lower is better: 'better' if diff < -threshold, 'worse' if diff > threshold, else 'indistinguishable';
    'n/a' when either is not finite."""
    if not (math.isfinite(diff) and math.isfinite(threshold)):
        return NA
    if diff < -threshold:
        return BETTER
    if diff > threshold:
        return WORSE
    return SAME


def compare(arm: Sequence[float], base: Sequence[float]) -> dict[str, Any]:
    """Arm vs base on one signal: means, sds (ddof 0), difference, threshold = max of the two sds, class."""
    arm, base = [float(x) for x in arm], [float(x) for x in base]
    am, asd = mean_sd(arm)
    bm, bsd = mean_sd(base)
    thr = max(bsd, asd) if (math.isfinite(bsd) and math.isfinite(asd)) else math.nan
    diff = am - bm if (math.isfinite(am) and math.isfinite(bm)) else math.nan
    return {"arm_mean": am, "arm_sd": asd, "arm_n": len(arm), "base_mean": bm, "base_sd": bsd,
            "base_n": len(base), "diff": diff, "threshold": thr, "class": classify(diff, thr)}


def rule_tiebreak(arm_rule: float, base_rule: float, arm_mse: float, base_mse: float, tie_k: float = TIE_K
                  ) -> dict[str, Any]:
    """The §20 rule as a ranking of arm vs base (seed means): the lower {58, 71} rule wins unless the difference is
    below ``tie_k``, then the lower cold pooled MSE over {58, 71} wins (equal MSE: the base stays)."""
    d = arm_rule - base_rule
    if not math.isfinite(d):
        return {"diff": d, "tie": False, "winner": NA}
    if abs(d) < tie_k:
        return {"diff": d, "tie": True, "mse_diff": arm_mse - base_mse,
                "winner": "arm" if arm_mse < base_mse else "base"}
    return {"diff": d, "tie": False, "winner": "arm" if d < 0 else "base"}


def not_worse(c: Mapping[str, Any]) -> bool:
    return c["class"] in (BETTER, SAME)


def restart_gates(cmp: Mapping[str, Mapping[str, Any]], share_arm: float, share_base: float,
                  factor: float = SHARE_FACTOR) -> dict[str, Any]:
    """The four gates of §36.2 from the per-signal comparisons ``cmp`` (keys oracle_pooled_mse, J, oracle_rbi and
    ``BACKBONE_KEYS``) and the seed-mean correction shares."""
    bb_fail = [k for k in BACKBONE_KEYS if not not_worse(cmp[k])]
    ratio = share_arm / share_base if (math.isfinite(share_arm) and share_base and math.isfinite(share_base)) \
        else math.nan
    share_ok = bool(math.isfinite(ratio) and ratio <= factor)
    g = {"i": not_worse(cmp["oracle_pooled_mse"]), "ii": cmp["J"]["class"] == BETTER,
         "iii_backbone": not bb_fail, "iii_share": share_ok, "iv": not_worse(cmp["oracle_rbi"])}
    g["iii"] = g["iii_backbone"] and g["iii_share"]
    g["passed"] = g["i"] and g["ii"] and g["iii"] and g["iv"]
    g["backbone_failed"] = bb_fail
    g["share_ratio"] = ratio
    return g


def decide(variant: str, cmp: Mapping[str, Mapping[str, Any]], share_arm: float, share_base: float,
           tie: Mapping[str, Any] | None = None, restart_arm: bool | None = None) -> dict[str, Any]:
    """Verdict of one arm: the §36.5 elimination for every arm (worse on both the rule and J -> dropped) and, for an
    R-A arm (``RESTART_ARMS`` unless ``restart_arm`` says otherwise), the §36.2 gates, which decide it."""
    ra = variant in RESTART_ARMS if restart_arm is None else bool(restart_arm)
    rule_c, j_c = cmp["rule"]["class"], cmp["J"]["class"]
    eliminated = rule_c == WORSE and j_c == WORSE
    out: dict[str, Any] = {"variant": variant, "restart_arm": ra, "rule_class": rule_c, "J_class": j_c,
                           "eliminated": eliminated, "rule_tiebreak": dict(tie) if tie is not None else None}
    if ra:
        g = restart_gates(cmp, share_arm, share_base)
        out["gates"] = g
        if g["passed"]:
            out["verdict"] = "passes the §36.2 gate: seeds 1-2 next, then the test sets once"
        elif g["ii"] and not (g["i"] and g["iii"]):
            failed = [k for k in ("i", "iii") if not g[k]]
            out["verdict"] = f"trades gate(s) {', '.join(failed)} for (ii): reported, not adopted"
        else:
            failed = [k for k in ("i", "ii", "iii", "iv") if not g[k]]
            out["verdict"] = f"fails gate(s) {', '.join(failed)} of §36.2: not adopted"
    else:
        out["verdict"] = ("dropped (§36.5: worse than the base on both the {58, 71} rule and J)" if eliminated else
                          "survives the §36.5 elimination: seeds 1-2 next")
    return out


def f0_joint_gates(cmp: Mapping[str, Mapping[str, Any]], share_lsq: float, share_f0: float, share_base: float,
                   factor: float = SHARE_FACTOR) -> dict[str, Any]:
    """The four fold-C gates of §36.21 from the per-signal comparisons ``cmp`` (keyed by the base keys, the arm side
    already on its comparable start: ``protocol_map('f0')``) and the seed-mean correction shares (arm under lsq and
    under f0, base under lsq): (i) ``oracle_pooled_mse`` not worse; (ii) ``J`` not worse; (iii) every
    ``BACKBONE_KEYS`` signal not worse AND both shares <= ``factor`` x the base mean; (iv) ``oracle_rbi`` not
    worse."""
    def ratio(x: float) -> float:
        return x / share_base if (math.isfinite(x) and share_base and math.isfinite(share_base)) else math.nan

    bb_fail = [k for k in BACKBONE_KEYS if not not_worse(cmp[k])]
    r_lsq, r_f0 = ratio(share_lsq), ratio(share_f0)
    ok_lsq = bool(math.isfinite(r_lsq) and r_lsq <= factor)
    ok_f0 = bool(math.isfinite(r_f0) and r_f0 <= factor)
    g = {"i": not_worse(cmp["oracle_pooled_mse"]), "ii": not_worse(cmp["J"]), "iii_backbone": not bb_fail,
         "iii_share_lsq": ok_lsq, "iii_share_f0": ok_f0, "iii_share": ok_lsq and ok_f0,
         "iv": not_worse(cmp["oracle_rbi"])}
    g["iii"] = g["iii_backbone"] and g["iii_share"]
    g["passed"] = g["i"] and g["ii"] and g["iii"] and g["iv"]
    g["backbone_failed"] = bb_fail
    g["share_ratio"] = r_lsq
    g["share_ratio_f0"] = r_f0
    return g


def decide_f0_joint(variant: str, cmp: Mapping[str, Mapping[str, Any]], share_lsq: float, share_f0: float,
                    share_base: float, tie: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Verdict of one step-16 arm (§36.21): the four gates (``f0_joint_gates``) decide; the §36.5 elimination (worse
    on both the rule and J) is reported as for every arm."""
    rule_c, j_c = cmp["rule"]["class"], cmp["J"]["class"]
    g = f0_joint_gates(cmp, share_lsq, share_f0, share_base)
    out: dict[str, Any] = {"variant": variant, "restart_arm": False, "f0_joint_arm": True, "rule_class": rule_c,
                           "J_class": j_c, "eliminated": rule_c == WORSE and j_c == WORSE,
                           "rule_tiebreak": dict(tie) if tie is not None else None, "gates": g,
                           "protocol": {"arm": "f0 (the arm's f0 folder; init f0)",
                                        "base": "lsq (the base's oracle folder; init oracle-lsq)",
                                        "cold": "cold on both sides"}}
    if g["passed"]:
        out["verdict"] = "passes the §36.21 fold-C gates (i)-(iv): eligible for the fold-D read (one candidate)"
    else:
        failed = [k for k in ("i", "ii", "iii", "iv") if not g[k]]
        out["verdict"] = f"fails gate(s) {', '.join(failed)} of §36.21: reported, not adopted"
    return out


def series_gates(cmp: Mapping[str, Mapping[str, Any]], share_arm: float, share_base: float,
                 factor: float = SHARE_FACTOR) -> dict[str, Any]:
    """The four fold-C gates of §66 from the per-signal comparisons ``cmp`` (both sides under lsq and cold) and the
    seed-mean correction shares: (i) ``oracle_pooled_mse`` not worse; (ii) ``J`` not worse; (iii) every
    ``BACKBONE_KEYS`` signal not worse AND the share <= ``factor`` x the base mean; (iv) ``oracle_rbi`` not worse. Also
    the class of the primary signal (``SERIES_PRIMARY``) with its difference and threshold."""
    bb_fail = [k for k in BACKBONE_KEYS if not not_worse(cmp[k])]
    ratio = share_arm / share_base if (math.isfinite(share_arm) and share_base and math.isfinite(share_base)) \
        else math.nan
    share_ok = bool(math.isfinite(ratio) and ratio <= factor)
    g = {"i": not_worse(cmp["oracle_pooled_mse"]), "ii": not_worse(cmp["J"]), "iii_backbone": not bb_fail,
         "iii_share": share_ok, "iv": not_worse(cmp["oracle_rbi"])}
    g["iii"] = g["iii_backbone"] and g["iii_share"]
    g["passed"] = g["i"] and g["ii"] and g["iii"] and g["iv"]
    g["backbone_failed"] = bb_fail
    g["share_ratio"] = ratio
    p = cmp[SERIES_PRIMARY]
    g["primary"] = {"key": SERIES_PRIMARY, "class": p["class"], "diff": p.get("diff"), "threshold": p.get("threshold")}
    g["primary_better"] = p["class"] == BETTER
    return g


def decide_series(variant: str, cmp: Mapping[str, Mapping[str, Any]], share_arm: float, share_base: float,
                  tie: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Verdict of one step-22 arm (§66): the four gates and the one primary signal decide; the §36.5 elimination is
    reported as for every arm. ``advance`` is True only for ``SERIES_ADVANCE_ARM`` with all four gates passed and the
    primary signal better."""
    rule_c, j_c = cmp["rule"]["class"], cmp["J"]["class"]
    g = series_gates(cmp, share_arm, share_base)
    may = variant == SERIES_ADVANCE_ARM
    advance = bool(may and g["passed"] and g["primary_better"])
    out: dict[str, Any] = {"variant": variant, "restart_arm": False, "series_arm": True, "rule_class": rule_c,
                           "J_class": j_c, "eliminated": rule_c == WORSE and j_c == WORSE,
                           "rule_tiebreak": dict(tie) if tie is not None else None, "gates": g, "advance": advance,
                           "protocol": {"arm": "lsq (the arm's oracle folder; init oracle-lsq)",
                                        "base": "lsq (the base's oracle folder; init oracle-lsq)",
                                        "cold": "cold on both sides"}}
    pc = g["primary"]["class"]
    if advance:
        out["verdict"] = ("ADVANCES: passes the §66 gates (i)-(iv) and the primary signal is better: eligible for the "
                          "fold-D read")
    elif g["passed"] and g["primary_better"]:
        out["verdict"] = ("passes the §66 gates (i)-(iv), primary signal better: reported; this arm cannot advance "
                          "under §66 (a dated amendment first)")
    elif g["passed"]:
        out["verdict"] = f"passes the §66 gates (i)-(iv), primary signal {pc}: reported, not adopted, no fold-D run"
    else:
        failed = [k for k in ("i", "ii", "iii", "iv") if not g[k]]
        out["verdict"] = (f"fails gate(s) {', '.join(failed)} of §66 (primary signal {pc}): reported, not adopted, "
                          "no fold-D run")
    return out


def fold_d_candidate(decisions: Mapping[str, Mapping[str, Any]], order: Sequence[str] = F0_JOINT_ORDER
                     ) -> dict[str, Any]:
    """§36.21: the fold-D candidate = the first arm of ``order`` (then any other arm in the given order) whose gates
    passed; none when no arm passed (nothing adopted, no fold-D run)."""
    names = [v for v in order if v in decisions] + [v for v in decisions if v not in order]
    passed = [v for v in names if (decisions[v].get("gates") or {}).get("passed")]
    return {"order": names, "passed": passed, "candidate": passed[0] if passed else None,
            "text": (f"fold-D candidate: `{passed[0]}`" if passed else
                     "no arm passed: every arm reported, nothing adopted, no fold-D run")}


def summarize(values_by_seed: Sequence[Mapping[str, Any]], keys: Sequence[str]) -> dict[str, dict[str, Any]]:
    """{key: {'values': [...], 'mean', 'sd'}} over the seeds of one model."""
    out = {}
    for k in keys:
        v = [float(d[k]) for d in values_by_seed]
        m, s = mean_sd(v)
        out[k] = {"values": v, "mean": m, "sd": s}
    return out
