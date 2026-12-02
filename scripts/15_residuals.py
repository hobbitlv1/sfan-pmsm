#!/usr/bin/env python
"""Step 15: residual analysis of the trained SFAN v3d rotor-temperature estimator (read-only, no training).

Decides which architecture / initialization hypotheses deserve a pilot. Reads the finished run folders of the
headline matrix (3 folds x 3 seeds), re-runs the nine checkpoints (forward passes only, CPU, 4 threads) and writes

    reports/step15_residuals.json      every number of the report, with its source runs, + the markdown tables
    reports/figures/step15/*.png       figures

The prose report ``reports/step15_residuals.md`` is written by hand around the tables stored in the JSON
(``tables_md``), so a rerun of this script never overwrites it.

Session pools:
    nontest  = (fold-C training sessions + 58 + 71) minus every historical test session {16 20 48 53 60 62 65 72 74}:
               60 sessions, 152 h. The only sessions whose residuals may steer a design choice. The fold-C models were
               trained on all of them except 58 (hpo) and 71 (val); the A' / B' models on all except 58 (val).
    test     = the fold's own test sessions (C: 16 20 48 53 60; A': 60 62 74; B': 65 72): a measurement of the
               frozen baseline, reported in separate tables, never used for the ranking.
Items 2 (correction), 3 (realised residue contributions), 4 (dynamics) and 6 (hot region) run on both pools; item 1
(start-up windows) runs on both pools plus the step-11 non-test restart set; item 5 (sessions) on the test pool, with
the worst non-test sessions listed separately.

Run folders (seeds 0-2; seeds 3-4 exist on every fold and are not used):
    C        reports/runs/sfan__v3-dense__C__<rule>__dg-slew1__s<seed>
    A', B'   reports/runs/sfan__v3d-v1__<fold>__<rule>__dg-slew1__s<seed>     (same sfan_v3d config, 1,355 params)
    rule  =  oracle (lsq) | cold | oracle-pm | oracle-run-steady | oracle-start | oracle-f0 | cold-f0 | sw-lsq | sw-f0
``model.pt`` is copied from the primary (oracle) folder into every rule folder: one checkpoint per fold and seed.

Error convention e = yhat - y (positive = over-prediction); max under-prediction = max(y - yhat).
Seed statistics: mean and population sd (ddof 0, as thermal.eval.metrics.aggregate) over seeds 0-2; the spread
across sessions is reported separately (seed means per session: min / max / sd over sessions).
"""

from __future__ import annotations

import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

torch.set_num_threads(4)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.ndimage import uniform_filter1d  # noqa: E402
from scipy.signal import lfilter  # noqa: E402

from thermal.data.features import PHI_NAMES, physical_scaling_stats  # noqa: E402
from thermal.data.load import REPO_ROOT  # noqa: E402
from thermal.data.targets import peak_mask  # noqa: E402
from thermal.eval.metrics import compute_spike_mask, median5, onepole_error_filter, start_class  # noqa: E402
from thermal.models.sfan import SFAN  # noqa: E402
from thermal.models.sfan_init import window_batch  # noqa: E402
from thermal.train.fold_data import load_fold_data  # noqa: E402
from thermal.train.sfan_runner import (_load_base, base_spec_of, cv_groups_of, operating_point,  # noqa: E402
                                       predict_batch, predict_running_start, prepare_with_sensors,
                                       running_start_state)

T_WALL0, T_CPU0 = time.perf_counter(), time.process_time()

RUNS = REPO_ROOT / "reports" / "runs"
OUT_JSON = REPO_ROOT / "reports" / "step15_residuals.json"
FIG_DIR = REPO_ROOT / "reports" / "figures" / "step15"
TS = 0.5
BURN = 2400                                   # 20-min burn-in in steps
R_MAX = 10.0
SAT_K = 0.8 * R_MAX                           # saturation threshold 8 K
FOLDS = ("C", "A_prime", "B_prime")
LABEL = {"C": "C", "A_prime": "A'", "B_prime": "B'"}
PREFIX = {"C": "sfan__v3-dense__C", "A_prime": "sfan__v3d-v1__A_prime", "B_prime": "sfan__v3d-v1__B_prime"}
CV_RUN = "sfan__v3d-cv{g}__C__oracle__dg-slew1__s0"   # restart set: the five CV models (seed 0), {g} = group 0..4
SEEDS = (0, 1, 2)
POOLS = ("nontest", "test")
RULES = ("oracle", "cold", "oracle-pm", "oracle-run-steady", "oracle-start", "oracle-f0", "cold-f0", "sw-lsq", "sw-f0")
RULE_LABEL = {"oracle": "lsq", "cold": "cold", "oracle-pm": "pm", "oracle-run-steady": "run-steady",
              "oracle-start": "start", "oracle-f0": "f0", "cold-f0": "cold-f0", "sw-lsq": "sw-lsq", "sw-f0": "sw-f0"}
MD_RULES = ("oracle", "cold", "oracle-pm", "oracle-run-steady", "oracle-f0", "cold-f0")   # start == run-steady
WINDOWS = (("0-1 min", 0, 120), ("1-5 min", 120, 600), ("5-20 min", 600, 2400), ("20 min-end", 2400, None))
OUT_NAMES = ("pm", "sw", "st", "sy")
TEST_ALL = (16, 20, 48, 53, 60, 62, 65, 72, 74)
NT_HELD = (58, 71)                            # non-test sessions the fold-C models were not trained on
COL = {"motor_speed": 4, "i_d": 2, "i_q": 3, "coolant": 5, "ambient": 6}   # thermal.data.load.COLUMNS
PHI_IDX = {n: i for i, n in enumerate(PHI_NAMES)}
SPEED_BINS = (0.0, 500.0, 2000.0, 4000.0, 5000.0, 6600.0)
CURRENT_BINS = (0.0, 25.0, 75.0, 150.0, 250.0, 400.0)
# restart sets of step 11 (scripts/11_start_rule.py, declared there): t0 = 0 + random t0 in [5 min, T - 30 min]
H_RESTART = 3600
PROBE_N, PROBE_RNG, CV_N, CV_RNG, T0_LO = 40, 11000, 10, 12000, 600
RESTART_WINDOWS = (("0-1 min", 0, 120), ("1-5 min", 120, 600), ("5-20 min", 600, 2400), ("20-30 min", 2400, 3600))
# post-hoc readout test (analysis 4): extra one-pole time constants [s]; union feature layout
TAU_SLOW = (3600.0, 7200.0, 14400.0)
TAU_FAST = (5.0, 10.0, 20.0)
FEAT_SLICES = {"own": (0, 57), "slow": (57, 78), "fast": (78, 99), "mid": (99, 120), "cu8": (120, 128),
               "cuT8": (128, 136)}
READOUT_SETS = {"own (s, b, cbar_pm: readout refit)": ("own",),
                "own + slow (60/120/240 min)": ("own", "slow"),
                "own + fast (5/10/20 s)": ("own", "fast"),
                "own + in-grid mid-points (control)": ("own", "mid"),
                "own + copper at nominal poles (8)": ("own", "cu8"),
                "own + copper x (T^_sw - 20 °C) at nominal poles (8)": ("own", "cuT8")}
READOUT_SUB = 2                               # every 2nd sample after the burn-in
RIDGE = 1e-3
RIDGES = (1e-3, 1e-2, 1e-1, 1.0)               # lambda / n of the readout ridge (sweep; RIDGE = the primary value)
N_CV = 5

# categorical palette (dataviz reference instance, light mode; fixed order)
C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def log(msg: str) -> None:
    print(f"[{time.perf_counter() - T_WALL0:7.1f} s] {msg}", flush=True)


def run_name(fold: str, rule: str, seed: int) -> str:
    return f"{PREFIX[fold]}__{rule}__dg-slew1__s{seed}"


def run_dir(fold: str, rule: str, seed: int) -> Path:
    return RUNS / run_name(fold, rule, seed)


def fnum(x: Any) -> Any:
    if isinstance(x, (np.floating, float)):
        return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def jsonable(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return fnum(o)


def msd(v: Sequence[float]) -> tuple[float, float]:
    a = np.asarray([x for x in v if x is not None and np.isfinite(x)], dtype=np.float64)
    if a.size == 0:
        return float("nan"), float("nan")
    return float(a.mean()), float(a.std())


def summarize(vals: Mapping[tuple[int, int], float], fold_stat: Callable[[np.ndarray], float] = np.mean
              ) -> dict[str, Any]:
    """vals {(pid, seed): x} -> per-session seed mean / sd, the fold-level statistic per seed (mean +- sd over
    seeds), and the spread across sessions of the seed means (min / max / sd)."""
    pids = sorted({p for p, _ in vals})
    seeds = sorted({s for _, s in vals})
    per = {}
    for p in pids:
        m, sd = msd([vals[(p, s)] for s in seeds if (p, s) in vals])
        per[p] = {"mean": m, "sd": sd}
    fold_by_seed = []
    for s in seeds:
        xs = np.asarray([vals[(p, s)] for p in pids if (p, s) in vals and np.isfinite(vals[(p, s)])])
        if xs.size:
            fold_by_seed.append(float(fold_stat(xs)))
    fm, fsd = msd(fold_by_seed)
    sm = np.asarray([per[p]["mean"] for p in pids if np.isfinite(per[p]["mean"])])
    return {"per_session": per, "fold_by_seed": fold_by_seed, "fold_mean": fm, "fold_seed_sd": fsd,
            "sessions_min": float(sm.min()) if sm.size else float("nan"),
            "sessions_max": float(sm.max()) if sm.size else float("nan"),
            "sessions_median": float(np.median(sm)) if sm.size else float("nan"),
            "sessions_sd": float(sm.std()) if sm.size else float("nan"), "n_sessions": int(sm.size)}


def fmt(x: float, d: int = 2) -> str:
    return "–" if x is None or not np.isfinite(x) else f"{x:.{d}f}"


def fmt_ms(m: float, sd: float, d: int = 2) -> str:
    return f"{fmt(m, d)} ± {fmt(sd, d)}"


def fmt_sum(sm: Mapping[str, Any], d: int = 2) -> str:
    """'fold statistic ± seed sd [session min – max]'."""
    return (f"{fmt(sm['fold_mean'], d)} ± {fmt(sm['fold_seed_sd'], d)} "
            f"[{fmt(sm['sessions_min'], d)}–{fmt(sm['sessions_max'], d)}]")


def md_table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def onepole(x: np.ndarray, tau_s: float, x0: float = 0.0) -> np.ndarray:
    """ZOH one-pole along axis 0, y_t = a y_t-1 + (1 - a) x_t, y_-1 = x0 (scalar)."""
    a = math.exp(-TS / tau_s)
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        y, _ = lfilter([1.0 - a], [1.0, -a], x, zi=np.array([a * x0]))
        return y
    zi = np.full((1, x.shape[1]), a * x0)
    y, _ = lfilter([1.0 - a], [1.0, -a], x, axis=0, zi=zi)
    return y


def corr(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def window_stats(y: np.ndarray, yh: np.ndarray, lo: int, hi: int | None) -> dict[str, float]:
    e = yh[lo:hi] - y[lo:hi]
    if e.size == 0:
        return {"mae": float("nan"), "maxabs": float("nan"), "maxunder": float("nan")}
    return {"mae": float(np.mean(np.abs(e))), "maxabs": float(np.max(np.abs(e))), "maxunder": float(np.max(-e))}


def op_point(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = np.abs(raw[:, COL["motor_speed"]]).astype(np.float64)
    i_s = np.hypot(raw[:, COL["i_d"]], raw[:, COL["i_q"]]).astype(np.float64)
    return n, i_s


# ----------------------------------------------------------------------------------------------
# loading
# ----------------------------------------------------------------------------------------------
def load_preds(fold: str, rule: str, seed: int) -> dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] | None:
    f = run_dir(fold, rule, seed) / "preds.npz"
    if not f.exists():
        return None
    d = np.load(f)
    out = {}
    for k in d.files:
        if k.endswith("/yhat"):
            split, p, _ = k.split("/")
            out[(split, int(p[1:]))] = (d[k.replace("/yhat", "/y")].astype(np.float64), d[k].astype(np.float64))
    return out


def load_per_profile(fold: str, rule: str, seed: int) -> list[dict[str, Any]]:
    f = run_dir(fold, rule, seed) / "per_profile.csv"
    if not f.exists():
        return []
    rows = []
    with f.open() as fh:
        for r in csv.DictReader(fh):
            if r["split"] not in ("test", "val", "hpo"):
                continue                     # B': test@0.25Hz excluded
            rr: dict[str, Any] = {"split": r["split"], "pid": int(r["profile_id"]), "target": r["target"],
                                  "start_class": r["start_class"]}
            for k, v in r.items():
                if k not in ("split", "profile_id", "target", "start_class"):
                    rr[k] = float(v) if v not in ("", None) else float("nan")
            rows.append(rr)
    return rows


class FoldCtx:
    """Fold data, prepared inputs of both pools, models (seeds 0-2), learned constants, novelty references."""

    def __init__(self, fold: str, nt_ids: Sequence[int] | None = None):
        self.fold = fold
        rd = run_dir(fold, "oracle", 0)
        self.spec = base_spec_of(rd)
        self.data = load_fold_data(self.spec.fold, self.spec.dg)
        self.stats = physical_scaling_stats()
        self.train_ids = [int(p) for p in self.data.fold.train]
        self.test = [p for p in self.data.evals if p.split == "test"]
        self.test_ids = [p.pid for p in self.test]
        self.nt_ids = list(nt_ids) if nt_ids is not None else \
            sorted((set(self.train_ids) | set(NT_HELD)) - set(TEST_ALL))
        ids = sorted(set(self.test_ids) | set(self.nt_ids) | set(self.train_ids))
        self.inputs = {p: prepare_with_sensors(self.data.raw[p], p, self.stats) for p in ids}
        self.cls = {p: start_class(float(self.inputs[p].y[0, 0]), float(self.inputs[p].temps[0, 0]),
                                   float(self.inputs[p].temps[0, 1])) for p in ids}
        for p in self.test:
            self.cls[p.pid] = p.start_class          # stored start class of the evaluation (raw coolant)
        self.peaks = {}
        for p in ids:
            pr = self.data.peaks["profiles"].get(str(p))
            self.peaks[p] = peak_mask(self.data.raw[p].shape[0], pr["mask_intervals"]) if pr else None
        self.models: dict[int, SFAN] = {}
        for s in SEEDS:
            m, _, _ = _load_base(run_dir(fold, "oracle", s))
            self.models[s] = m.eval()
        self.consts = {s: json.loads((run_dir(fold, "oracle", s) / "learned_constants.json").read_text())
                       for s in SEEDS}

    def raw(self, pid: int) -> np.ndarray:
        return self.data.raw[pid]

    def pool_ids(self, pool: str) -> list[int]:
        return self.nt_ids if pool == "nontest" else self.test_ids


@torch.no_grad()
def forward_aux(model: SFAN, inputs: Sequence[Any], init: str, keep_states: bool = False) -> dict[int, dict]:
    preds, out, b = predict_batch(model, list(inputs), init, return_aux=True)
    res = {}
    for i, inp in enumerate(inputs):
        n = int(b.lengths[i])
        d = {"yhat": out.y[i, :n].double().numpy(), "ylin": out.y_lin[i, :n].double().numpy(),
             "cbar": out.corrections[i, :n, :4].double().numpy(),
             "rinst": R_MAX * out.aux["rho"][i, :n, :4].double().numpy()}
        if keep_states:
            d["s"] = out.aux["P_states"][i, :n].double().numpy()   # [T, K, J]
            d["b"] = out.aux["b"][i, :n].double().numpy()           # [T, K]
            d["drive"] = out.aux["drive"][i, :n].double().numpy()   # [T, J] loss channels P(t)
            d["g"] = out.aux["g"][i, :n].double().numpy()           # [T, K] schedule g in (-1, 1)
        res[inp.pid] = d
    return res


# ----------------------------------------------------------------------------------------------
# novelty references (per fold; leave-session-out for sessions of the fold's training set)
# ----------------------------------------------------------------------------------------------
SB, CB = np.arange(0, 6750, 250.0), np.arange(0, 380, 10.0)


def novelty_cache(ctx: FoldCtx) -> dict[int, dict[str, np.ndarray]]:
    phis = {p: ctx.inputs[p].phi.astype(np.float64) for p in ctx.train_ids}
    occ_s = {}
    for p in ctx.train_ids:
        n, i = op_point(ctx.raw(p))
        occ_s[p], _, _ = np.histogram2d(n, i, bins=[SB, CB])
    occ_all = sum(occ_s.values())
    allphi = np.concatenate([phis[p] for p in ctx.train_ids])
    ref_full = (np.quantile(allphi, 0.005, axis=0), np.quantile(allphi, 0.995, axis=0), allphi.min(0), allphi.max(0))
    offs = np.cumsum([0] + [phis[p].shape[0] for p in ctx.train_ids])
    pos = {p: (offs[k], offs[k + 1]) for k, p in enumerate(ctx.train_ids)}
    out = {}
    for pid in sorted(set(ctx.nt_ids) | set(ctx.test_ids)):
        if pid in pos:                                            # leave this session out of the reference
            a, b = pos[pid]
            rest = np.concatenate([allphi[:a], allphi[b:]])
            ref = (np.quantile(rest, 0.005, axis=0), np.quantile(rest, 0.995, axis=0), rest.min(0), rest.max(0))
            occ = occ_all - occ_s[pid]
        else:
            ref, occ = ref_full, occ_all
        phi = ctx.inputs[pid].phi.astype(np.float64)
        eps = 1e-9
        nq = ((phi < ref[0] - eps) | (phi > ref[1] + eps)).sum(1)
        nr = ((phi < ref[2] - eps) | (phi > ref[3] + eps)).sum(1)
        n, i = op_point(ctx.raw(pid))
        si = np.clip(np.digitize(n, SB) - 1, 0, occ.shape[0] - 1)
        ci = np.clip(np.digitize(i, CB) - 1, 0, occ.shape[1] - 1)
        out[pid] = {"n_out_q": nq, "n_out_range": nr, "occ": occ[si, ci]}
    return out


NOVELTY_CLASSES = ("in range (0 channels outside q0.5-q99.5)", "1-2 channels outside q0.5-q99.5",
                   ">= 3 channels outside q0.5-q99.5", ">= 1 channel outside train min-max",
                   "(speed, current) cell unseen in training", "(speed, current) cell rare (< 120 train samples)",
                   "(speed, current) cell common")


def novelty_masks(nv: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    return dict(zip(NOVELTY_CLASSES, (nv["n_out_q"] == 0, (nv["n_out_q"] >= 1) & (nv["n_out_q"] <= 2),
                                      nv["n_out_q"] >= 3, nv["n_out_range"] >= 1, nv["occ"] == 0,
                                      (nv["occ"] > 0) & (nv["occ"] < 120), nv["occ"] >= 120)))


# ----------------------------------------------------------------------------------------------
# per-session quantities used by several analyses
# ----------------------------------------------------------------------------------------------
def acf(x: np.ndarray, max_lag: int) -> np.ndarray:
    x = np.asarray(x, np.float64) - np.mean(x)
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    a = np.fft.irfft(f * np.conj(f))[:max_lag + 1]
    return a / a[0]


def acf_times(r: np.ndarray) -> dict[str, float]:
    lags = np.arange(len(r)) * TS
    below = np.flatnonzero(r < 1.0 / math.e)
    t_e = float(lags[below[0]]) if below.size else float("nan")
    zc = np.flatnonzero(r <= 0.0)
    iz = int(zc[0]) if zc.size else len(r)
    t_int = float(np.sum(r[:iz]) * TS)
    taus = np.logspace(0.5, 5.0, 300)
    seg, lg = r[:iz], lags[:iz]
    sse = [float(np.sum((seg - np.exp(-lg / t)) ** 2)) for t in taus]
    return {"tau_1e_s": t_e, "tau_int_s": t_int, "tau_fit_s": float(taus[int(np.argmin(sse))]),
            "first_zero_s": float(iz * TS) if zc.size else float("nan")}


@torch.no_grad()
def readout_features(model: SFAN, fw: Mapping[str, np.ndarray], inp: Any, tau0: np.ndarray) -> np.ndarray:
    """Union regressor matrix [T, 136] of the post-hoc readout test (layout FEAT_SLICES): own spine basis (s, b - T_b,
    cbar_pm), loss channels P_j and boundary T_b filtered at time constants slower / faster than the grid and at
    in-grid mid-points (control), the copper channel at the nominal poles, and copper x (T^_sw - 20 degC)."""
    s = fw["s"].reshape(fw["s"].shape[0], -1)
    P = fw["drive"]
    tb = model.dyn.boundary(torch.as_tensor(inp.temps[:, 0]), torch.as_tensor(inp.temps[:, 1])).double().numpy()

    def bank(taus: Sequence[float]) -> list[np.ndarray]:
        cols = []
        for t in taus:
            cols.append(onepole(P, t, 0.0))
            cols.append((onepole(tb, t, float(tb[0])) - tb)[:, None])
        return cols

    mids = [math.sqrt(tau0[1] * tau0[2]), math.sqrt(tau0[3] * tau0[4]), math.sqrt(tau0[5] * tau0[6])]
    cu = P[:, 0]
    cuT = cu * (fw["yhat"][:, 1] - 20.0) / 100.0
    X = np.concatenate([s, fw["b"] - tb[:, None], fw["cbar"][:, :1]] + bank(TAU_SLOW) + bank(TAU_FAST) + bank(mids) +
                       [np.stack([onepole(cu, t, 0.0) for t in tau0], axis=1),
                        np.stack([onepole(cuT, t, 0.0) for t in tau0], axis=1)], axis=1)
    assert X.shape[1] == FEAT_SLICES["cuT8"][1]
    return X


def suff_stats(X: np.ndarray, r: np.ndarray) -> dict[str, Any]:
    return {"n": float(len(r)), "sx": X.sum(0), "G": X.T @ X, "h": X.T @ r, "sr": float(r.sum()),
            "rr": float(r @ r)}


def cols_of(parts: Sequence[str]) -> np.ndarray:
    return np.concatenate([np.arange(*FEAT_SLICES[p]) for p in parts])


def ridge_from_stats(stats: Sequence[Mapping[str, Any]], cols: np.ndarray, lam: float = RIDGE
                     ) -> tuple[np.ndarray, float]:
    """Ridge on standardised regressors from summed sufficient statistics -> (v, c0): r^ = c0 + x[cols] . v."""
    n = sum(s["n"] for s in stats)
    sx = sum(s["sx"][cols] for s in stats)
    G = sum(s["G"][np.ix_(cols, cols)] for s in stats)
    h = sum(s["h"][cols] for s in stats)
    sr = sum(s["sr"] for s in stats)
    mu, rbar = sx / n, sr / n
    var = np.diag(G) / n - mu ** 2
    sd = np.sqrt(np.maximum(var, 0.0))
    sd[sd < 1e-9] = 1.0
    Szz = (G - n * np.outer(mu, mu)) / np.outer(sd, sd)
    Szr = (h - n * mu * rbar) / sd
    w = np.linalg.solve(Szz + lam * n * np.eye(len(cols)), Szr)
    v = w / sd
    return v, float(rbar - mu @ v)


def sse_of(stats: Sequence[Mapping[str, Any]], cols: np.ndarray, v: np.ndarray, c0: float) -> tuple[float, float, float]:
    """(SSE after subtracting the fitted readout, SSE of the model itself, n) on held-out sufficient statistics."""
    n = sum(s["n"] for s in stats)
    sx = sum(s["sx"][cols] for s in stats)
    G = sum(s["G"][np.ix_(cols, cols)] for s in stats)
    h = sum(s["h"][cols] for s in stats)
    sr = sum(s["sr"] for s in stats)
    rr = sum(s["rr"] for s in stats)
    sse = rr - 2 * c0 * sr - 2 * v @ h + n * c0 ** 2 + 2 * c0 * (v @ sx) + v @ G @ v
    return float(sse), float(rr), float(n)


def session_pass(ctx: FoldCtx, seed: int, pool: str, nov: Mapping[int, Mapping[str, np.ndarray]]) -> dict[str, Any]:
    """Every per-session quantity of items 1 (non-test start windows), 2, 3 (realised contributions), 4, 5 (non-test
    worst sessions) and 6 for one checkpoint on one pool. Large arrays are reduced inside the loop."""
    model = ctx.models[seed]
    fold = ctx.fold
    tau0 = model.dyn.tau0().detach().double().numpy()
    R = model.dyn.R.detach().double().numpy()
    ids = ctx.pool_ids(pool)
    out: dict[str, Any] = defaultdict(list)
    op_acc = np.zeros((len(SPEED_BINS) - 1, len(CURRENT_BINS) - 1, 6))
    nov_acc = {c: np.zeros(7) for c in NOVELTY_CLASSES}
    contrib = {"sum": np.zeros(R.shape[2]), "min": np.full(R.shape[2], np.inf), "max": np.full(R.shape[2], -np.inf),
               "lvl": np.zeros(R.shape[2]), "n": 0}
    hot_y = {"oracle": [], "cold": []}
    g_acc = {"n": 0, "gt95": np.zeros(len(tau0)), "gt99": np.zeros(len(tau0)), "min": np.full(len(tau0), np.inf),
             "max": np.full(len(tau0), -np.inf)}
    hot_e = {"oracle": [], "cold": []}
    stored = {r: load_preds(fold, r, seed) for r in ("oracle", "cold")} if pool == "test" else None
    for i0 in range(0, len(ids), 8):
        chunk = ids[i0:i0 + 8]
        inps = [ctx.inputs[p] for p in chunk]
        fl = forward_aux(model, inps, "oracle-lsq", keep_states=True)
        fc = forward_aux(model, inps, "cold")
        frs = predict_running_start(model, inps, steady_corrections=True) if pool == "nontest" else {}
        for pid in chunk:
            inp = ctx.inputs[pid]
            y = inp.y.astype(np.float64)
            cls = ctx.cls[pid]
            held = pid not in ctx.train_ids
            base = {"fold": fold, "seed": seed, "pid": pid, "pool": pool, "start_class": cls, "held_out": held}
            if stored is not None:
                for rule, fw in (("oracle", fl), ("cold", fc)):
                    out["repro"].append(float(np.abs(stored[rule][("test", pid)][1] - fw[pid]["yhat"]).max()))
            dl, dc = fl[pid], fc[pid]
            # item 1 on the non-test pool: start-up windows (lsq, cold, run-steady)
            if pool == "nontest":
                for rule, yh in (("oracle", dl["yhat"]), ("cold", dc["yhat"]), ("oracle-run-steady", frs[pid])):
                    for wn, lo, hi in WINDOWS:
                        out["win"].append({**base, "rule": rule, "window": wn, **window_stats(y[:, 0], yh[:, 0], lo, hi)})
                el_, ec_ = np.abs(dl["yhat"][:, 0] - y[:, 0]), np.abs(dc["yhat"][:, 0] - y[:, 0])
                t_1_20 = 120 + int(np.argmax(el_[120:2400]))
                wl = window_stats(y[:, 0], dl["yhat"][:, 0], 600, 2400)
                wc = window_stats(y[:, 0], dc["yhat"][:, 0], 600, 2400)
                out["claim"].append({**base, "lsq_t_maxabs_1_20min_s": t_1_20 * TS,
                                     "lsq_maxabs_1_20min": float(el_[t_1_20]),
                                     "lsq_maxabs_0_1min": float(el_[:120].max()),
                                     "lsq_later_peak": bool(el_[t_1_20] > el_[:120].max()),
                                     "lsq_mae_5_20": wl["mae"], "cold_mae_5_20": wc["mae"],
                                     "lsq_gt_cold_mae_5_20": bool(wl["mae"] > wc["mae"]),
                                     "lsq_gt_cold_max_5_20": bool(wl["maxabs"] > wc["maxabs"]),
                                     "cold_maxabs_1_20min": float(ec_[120:2400].max())})
            # item 2: backbone vs full, saturation by window (both inits)
            for rule, d in (("oracle", dl), ("cold", dc)):
                e, el = d["yhat"] - y, d["ylin"] - y
                for o in range(4):
                    for part, sl in (("all", slice(None)), ("after", slice(BURN, None))):
                        if e[sl].shape[0] == 0:
                            continue
                        out["gap"].append({**base, "rule": rule, "out": OUT_NAMES[o], "part": part,
                                           "full_mae": float(np.mean(np.abs(e[sl, o]))),
                                           "full_max": float(np.max(np.abs(e[sl, o]))),
                                           "full_bias": float(np.mean(e[sl, o])),
                                           "lin_mae": float(np.mean(np.abs(el[sl, o]))),
                                           "lin_max": float(np.max(np.abs(el[sl, o]))),
                                           "lin_bias": float(np.mean(el[sl, o])),
                                           "cbar_absmean": float(np.mean(np.abs(d["cbar"][sl, o])))})
                for wn, lo, hi in WINDOWS:
                    if d["cbar"][lo:hi].shape[0] == 0:
                        continue
                    out["sat"].append({**base, "rule": rule, "window": wn,
                                       **{f"sat_cbar_{OUT_NAMES[o]}": float(np.mean(np.abs(d["cbar"][lo:hi, o]) > SAT_K))
                                          for o in range(4)},
                                       **{f"sat_rinst_{OUT_NAMES[o]}": float(np.mean(np.abs(d["rinst"][lo:hi, o]) > SAT_K))
                                          for o in range(4)},
                                       "cbar_pm_absmean": float(np.mean(np.abs(d["cbar"][lo:hi, 0])))})
                # item 6: hot region (both inits)
                ypm, epm = y[:, 0], e[:, 0]
                vt = slice(None)
                top = ypm >= np.quantile(ypm[vt], 0.95)
                ts = int(np.argmax(ypm))
                ysm = uniform_filter1d(ypm, 121, mode="nearest")          # 1-min centred mean of the label
                tsm = int(np.argmax(ysm))
                ehs = uniform_filter1d(d["yhat"][:, 0], 121, mode="nearest") - ysm
                pk = ctx.peaks.get(pid)
                out["hot"].append({**base, "rule": rule, "err_at_argmax_y": float(epm[ts]),
                                   "abs_err_at_argmax_y": float(abs(epm[ts])),
                                   "mean_abs_err_top5pct_y": float(np.abs(epm[top]).mean()),
                                   "mean_signed_err_top5pct_y": float(epm[top].mean()),
                                   "share_under_top5pct_y": float(np.mean(epm[top] < 0)),
                                   "max_under_peaks": float(np.max(-epm[pk])) if pk is not None and pk.any() else float("nan"),
                                   "t_argmax_y_s": ts * TS, "err_at_argmax_y_smooth1min": float(ehs[tsm])})
                hot_y[rule].append(ypm[BURN::4])
                hot_e[rule].append(epm[BURN::4])
            # item 5 (non-test worst sessions): raw and robust-after-burn-in maxima with location
            e = dl["yhat"] - y
            el = dl["ylin"] - y
            er = dl["yhat"][:, 0] - median5(y[:, 0])
            er[compute_spike_mask(y[:, 0])] = 0.0
            if len(er) > BURN:
                t_rob = BURN + int(np.argmax(np.abs(er[BURN:])))
                t_raw = int(np.argmax(np.abs(e[:, 0])))
                out["sess"].append({**base, "mae": float(np.mean(np.abs(e[:, 0]))), "linf": float(np.abs(e[t_raw, 0])),
                                    "n_after": int(len(e) - BURN), "mse_after": float(np.mean(e[BURN:, 0] ** 2)),
                                    "bias_after": float(np.mean(e[BURN:, 0])),
                                    "mse_after_cold": float(np.mean((dc["yhat"][BURN:, 0] - y[BURN:, 0]) ** 2)),
                                    "bias_after_cold": float(np.mean(dc["yhat"][BURN:, 0] - y[BURN:, 0])),
                                    "mean_coolant": float(inp.temps[:, 0].mean()), "mean_ambient": float(inp.temps[:, 1].mean()),
                                    "mean_speed": float(np.abs(ctx.raw(pid)[:, COL["motor_speed"]]).mean()),
                                    "mean_pm": float(y[:, 0].mean()), "hours": float(len(y) * TS / 3600),
                                    "linf_robust_after_burn_in": float(abs(er[t_rob])),
                                    "max_under": float(np.max(-e[:, 0])), "bias": float(e[:, 0].mean()),
                                    "t_raw": t_raw, "t_rob": t_rob})
            # item 2: operating point, novelty, slow-bias correlation, worst decomposition (lsq)
            n_rpm, i_s = op_point(ctx.raw(pid))
            sbin = np.digitize(n_rpm, SPEED_BINS) - 1
            cbin = np.digitize(i_s, CURRENT_BINS) - 1
            cb0 = np.abs(dl["cbar"][:, 0])
            for a in range(op_acc.shape[0]):
                for b in range(op_acc.shape[1]):
                    m = (sbin == a) & (cbin == b)
                    if m.any():
                        op_acc[a, b] += [m.sum(), cb0[m].sum(), (cb0[m] > SAT_K).sum(),
                                         (np.abs(dl["rinst"][m, 0]) > SAT_K).sum(), np.abs(e[m, 0]).sum(),
                                         np.abs(el[m, 0]).sum()]
            for cname, m in novelty_masks(nov[pid]).items():
                nov_acc[cname] += [m.sum(), len(m), cb0[m].sum(), (cb0[m] > SAT_K).sum(), np.abs(e[m, 0]).sum(),
                                   np.abs(el[m, 0]).sum(), np.abs(dl["rinst"][m, 0]).sum()]
            if len(y) > BURN + 600:
                sl = slice(BURN, None)
                c = dl["cbar"][sl, 0]
                lp300 = onepole_error_filter(el[:, 0], 300.0, TS)[sl]
                lp1800 = onepole_error_filter(el[:, 0], 1800.0, TS)[sl]
                cc = c - c.mean()
                out["corr"].append({**base, "corr_cbar_neg_elin": corr(c, -el[sl, 0]),
                                    "corr_cbar_neg_lp300": corr(c, -lp300), "corr_cbar_neg_lp1800": corr(c, -lp1800),
                                    "corr_cbar_neg_hp300": corr(c, -(el[sl, 0] - lp300)),
                                    "corr_efull_lp300": corr(e[sl, 0], lp300),
                                    "slow_share_cbar_300": float(np.var(onepole(cc, 300.0)) / max(np.var(cc), 1e-12)),
                                    "cbar_mean": float(c.mean()), "elin_mean": float(el[sl, 0].mean()),
                                    "efull_mean": float(e[sl, 0].mean()), "cbar_sd": float(c.std()),
                                    "elin_sd": float(el[sl, 0].std()), "efull_sd": float(e[sl, 0].std())})
                for part, lo in (("raw", 0), ("after_burn_in", BURN)):
                    t = lo + int(np.argmax(np.abs(e[lo:, 0])))
                    out["worst"].append({**base, "part": part, "t_s": t * TS, "e_full": float(e[t, 0]),
                                         "e_lin": float(el[t, 0]), "cbar": float(dl["cbar"][t, 0]),
                                         "rinst": float(dl["rinst"][t, 0]), "saturated": bool(abs(dl["cbar"][t, 0]) > SAT_K),
                                         "same_sign": bool(np.sign(e[t, 0]) == np.sign(el[t, 0]))})
            # schedule saturation (lsq inputs; g depends on the inputs only)
            ga = np.abs(dl["g"])
            g_acc["n"] += ga.shape[0]
            g_acc["gt95"] += (ga > 0.95).sum(0)
            g_acc["gt99"] += (ga > 0.99).sum(0)
            g_acc["min"] = np.minimum(g_acc["min"], dl["g"].min(0))
            g_acc["max"] = np.maximum(g_acc["max"], dl["g"].max(0))
            # item 3: realised channel contributions to pm (lsq)
            cj = np.einsum("tkj,kj->tj", dl["s"], R[0])
            contrib["sum"] += cj.sum(0)
            contrib["min"] = np.minimum(contrib["min"], cj.min(0))
            contrib["max"] = np.maximum(contrib["max"], cj.max(0))
            contrib["lvl"] += dl["drive"].sum(0)
            contrib["n"] += cj.shape[0]
            # item 4: residual ACF per output, cross-output correlation (lsq, after burn-in, >= 30 min left)
            if len(y) >= BURN + 3600:
                ea = e[BURN:]
                for o in range(4):
                    out["acf"].append({**base, "out": OUT_NAMES[o], **acf_times(acf(ea[:, o], min(28800, len(ea) // 2)))})
                elp = np.stack([onepole_error_filter(ea[:, o], 300.0, TS) for o in range(4)], axis=1)
                out["xcorr"].append({**base, "corr": np.corrcoef(ea.T), "corr_lp300": np.corrcoef(elp.T)})
            # item 4: readout sufficient statistics (lsq, after burn-in, every 2nd sample)
            if len(y) > BURN + 600:
                X = readout_features(model, dl, inp, tau0)[BURN::READOUT_SUB]
                r = (y[:, 0] - dl["yhat"][:, 0])[BURN::READOUT_SUB]
                out["readout_stats"].append({"pid": pid, **suff_stats(X, r)})
            del dl
        del fl, fc
    out["op_acc"] = op_acc
    out["g_sat"] = {"share_abs_gt_0p95": g_acc["gt95"] / g_acc["n"], "share_abs_gt_0p99": g_acc["gt99"] / g_acc["n"],
                    "g_min": g_acc["min"], "g_max": g_acc["max"]}
    out["nov_acc"] = nov_acc
    out["contrib"] = {"mean": contrib["sum"] / contrib["n"], "min": contrib["min"], "max": contrib["max"],
                      "level_mean": contrib["lvl"] / contrib["n"]}
    for rule in ("oracle", "cold"):
        ya, ea = np.concatenate(hot_y[rule]), np.concatenate(hot_e[rule])
        qs = np.quantile(ya, np.linspace(0, 1, 11))
        out["hot_slope"].append({"fold": fold, "seed": seed, "pool": pool, "rule": rule,
                                 "slope_per_10k": float(np.polyfit(ya, ea, 1)[0] * 10.0),
                                 "decile_mean_err": [float(ea[(ya >= qs[i]) & (ya <= qs[i + 1])].mean()) for i in range(10)],
                                 "decile_edges_c": qs.tolist()})
    return dict(out)


# ----------------------------------------------------------------------------------------------
# 1. start-up windows on the test pool (stored predictions of every rule)
# ----------------------------------------------------------------------------------------------
def analysis1_windows_test(ctxs: Mapping[str, FoldCtx]) -> dict[str, Any]:
    rows, sources, missing, start_vs_steady = [], [], [], []
    for fold, ctx in ctxs.items():
        for rule in RULES:
            for s in SEEDS:
                pr = load_preds(fold, rule, s)
                if pr is None:
                    missing.append(run_name(fold, rule, s))
                    continue
                sources.append(run_name(fold, rule, s))
                for pid in ctx.test_ids:
                    y, yh = pr[("test", pid)]
                    for wn, lo, hi in WINDOWS:
                        rows.append({"fold": fold, "rule": rule, "seed": s, "pid": pid, "pool": "test",
                                     "start_class": ctx.cls[pid], "window": wn, **window_stats(y[:, 0], yh[:, 0], lo, hi)})
                if rule == "oracle-start":
                    ref = load_preds(fold, "oracle-run-steady", s)
                    if ref is not None:
                        start_vs_steady.append(max(float(np.abs(pr[k][1] - ref[k][1]).max()) for k in pr))
    claim = []
    for fold, ctx in ctxs.items():
        for s in SEEDS:
            pl, pc = load_preds(fold, "oracle", s), load_preds(fold, "cold", s)
            for pid in ctx.test_ids:
                y, yl = pl[("test", pid)]
                _, yc = pc[("test", pid)]
                el, ec = np.abs(yl[:, 0] - y[:, 0]), np.abs(yc[:, 0] - y[:, 0])
                t_after = 120 + int(np.argmax(el[120:]))
                t_1_20 = 120 + int(np.argmax(el[120:2400]))
                tc_1_20 = 120 + int(np.argmax(ec[120:2400]))
                wl = {wn: window_stats(y[:, 0], yl[:, 0], lo, hi) for wn, lo, hi in WINDOWS}
                wc = {wn: window_stats(y[:, 0], yc[:, 0], lo, hi) for wn, lo, hi in WINDOWS}
                claim.append({
                    "fold": fold, "seed": s, "pid": pid, "pool": "test", "start_class": ctx.cls[pid],
                    "lsq_t_maxabs_after_1min_s": t_after * TS, "lsq_maxabs_after_1min": float(el[t_after]),
                    "lsq_t_maxabs_1_20min_s": t_1_20 * TS, "lsq_maxabs_1_20min": float(el[t_1_20]),
                    "cold_t_maxabs_1_20min_s": tc_1_20 * TS, "cold_maxabs_1_20min": float(ec[tc_1_20]),
                    "lsq_maxabs_0_1min": wl["0-1 min"]["maxabs"],
                    "lsq_later_peak": bool(el[t_1_20] > wl["0-1 min"]["maxabs"]),
                    "lsq_mae_5_20": wl["5-20 min"]["mae"], "cold_mae_5_20": wc["5-20 min"]["mae"],
                    "lsq_max_5_20": wl["5-20 min"]["maxabs"], "cold_max_5_20": wc["5-20 min"]["maxabs"],
                    "lsq_gt_cold_mae_5_20": bool(wl["5-20 min"]["mae"] > wc["5-20 min"]["mae"]),
                    "lsq_gt_cold_max_5_20": bool(wl["5-20 min"]["maxabs"] > wc["5-20 min"]["maxabs"])})
    return {"rows": rows, "claim": claim, "source_runs": sources, "missing_runs": missing,
            "start_vs_run_steady_max_abs_k": start_vs_steady}


def window_agg(rows: Sequence[Mapping[str, Any]], folds: Sequence[str], rules: Sequence[str]) -> dict[str, Any]:
    agg = {}
    for fold in folds:
        for rule in rules:
            for wn, _, _ in WINDOWS:
                sub = [r for r in rows if r["fold"] == fold and r["rule"] == rule and r["window"] == wn
                       and np.isfinite(r["mae"])]
                if not sub:
                    continue
                key = f"{fold}|{rule}|{wn}"
                agg[key] = {m: summarize({(r["pid"], r["seed"]): r[m] for r in sub}, np.mean if m == "mae" else np.max)
                            for m in ("mae", "maxabs", "maxunder")}
                for c in sorted({r["start_class"] for r in sub}):
                    sc = [r for r in sub if r["start_class"] == c]
                    agg[f"{key}|{c}"] = {m: summarize({(r["pid"], r["seed"]): r[m] for r in sc},
                                                      np.mean if m == "mae" else np.max)
                                         for m in ("mae", "maxabs", "maxunder")}
    return agg


def claim_counts(claim: Sequence[Mapping[str, Any]], folds: Sequence[str]) -> dict[str, Any]:
    counts = {}
    for fold in list(folds) + ["all"]:
        for c in ("all", "warm", "near_coolant", "hot_coolant"):
            sub = [r for r in claim if (fold == "all" or r["fold"] == fold) and (c == "all" or r["start_class"] == c)]
            if not sub:
                continue
            counts[f"{fold}|{c}"] = {
                "n": len(sub), "lsq_gt_cold_mae_5_20": int(sum(r["lsq_gt_cold_mae_5_20"] for r in sub)),
                "lsq_gt_cold_max_5_20": int(sum(r["lsq_gt_cold_max_5_20"] for r in sub)),
                "lsq_later_peak": int(sum(r["lsq_later_peak"] for r in sub)),
                "median_lsq_t_maxabs_1_20min_s": float(np.median([r["lsq_t_maxabs_1_20min_s"] for r in sub]))}
    return counts


def restart_t0s(pid: int, T: int, n_random: int, rng_base: int) -> list[int]:
    """Exactly scripts/11_start_rule.py restart_t0s (declared step-11 restart set)."""
    rng = np.random.default_rng(rng_base + int(pid))
    hi = T - H_RESTART
    t = [0]
    if hi > T0_LO:
        t += sorted(int(x) for x in rng.integers(T0_LO, hi, size=n_random))
    return t


@torch.no_grad()
def analysis1_restarts(ctxC: FoldCtx) -> dict[str, Any]:
    """The step-11 non-test restart set (58/71 probe x 3 fold-C seeds, CV pool x 5 CV models) recomputed per window
    under lsq, cold, run-steady and the free run; reproduction check against step11_select.json (30-min metrics)."""
    sel = json.loads((REPO_ROOT / "reports" / "step11_select.json").read_text())
    stored = {(r["run"], r["pid"], r["t0"], r["rule"]): r for r in sel["A"]["restarts"]}
    groups = cv_groups_of("C")
    sets = [(run_name("C", "oracle", s), [58, 71], "probe", PROBE_N, PROBE_RNG, ctxC.models[s]) for s in SEEDS]
    for g in range(5):
        rn = CV_RUN.format(g=g)
        m, _, _ = _load_base(RUNS / rn)
        sets.append((rn, [int(p) for p in sorted(groups[g]) if int(p) not in TEST_ALL], "cv", CV_N, CV_RNG, m.eval()))
    stats = physical_scaling_stats()
    rows, repro, sources = [], [], []
    for rn, pids, signal, n_rand, rng_base, model in sets:
        sources.append(rn)
        for pid in pids:
            inp = prepare_with_sensors(ctxC.data.raw[pid], pid, stats)
            t0s = restart_t0s(pid, inp.length, n_rand, rng_base)
            wb = window_batch({pid: inp}, [pid] * len(t0s), t0s, H_RESTART)
            fns = {"lsq": lambda p, tc, ta, y0: model.init_state(p, tc, ta, "oracle-lsq", y0),
                   "cold": lambda p, tc, ta, y0: model.init_state(p, tc, ta, "cold"),
                   "run-steady": lambda p, tc, ta, y0: running_start_state(model, p, tc, ta, y0, True)}
            preds, dec = {}, {}
            for rule, fn in fns.items():
                st = fn(wb["phi"][:, 0], wb["coolant"][:, 0], wb["ambient"][:, 0], wb["y0"])
                o = model.forward_profiles(wb["phi"], wb["coolant"], wb["ambient"], wb["mask"], init=st)
                preds[rule] = o.y.double().numpy()
                if rule == "lsq":
                    dec = {"ylin": o.y_lin[..., 0].double().numpy(), "cbar": o.corrections[..., 0].double().numpy()}
            ff = forward_aux(model, [inp], "oracle-lsq")[pid]
            free = ff["yhat"]
            ypm = inp.y[:, 0].astype(np.float64)
            med, spike = median5(ypm), compute_spike_mask(ypm)
            n_rpm, i_s = operating_point(wb["phi"][:, 0])
            lens = wb["mask"].sum(1).tolist()
            for w, t0 in enumerate(t0s):
                n = int(lens[w])
                sl = slice(t0, t0 + n)
                y = ypm[sl]
                cls = start_class(float(inp.y[t0, 0]), float(inp.temps[t0, 0]), float(inp.temps[t0, 1]))
                running = bool(float(n_rpm[w]) > 200.0 or float(i_s[w]) > 20.0)
                el_l, el_f = dec["ylin"][w, :n] - y, ff["ylin"][sl, 0] - y
                cb_l, cb_f = dec["cbar"][w, :n], ff["cbar"][sl, 0]
                for rule in ("lsq", "cold", "run-steady", "free"):
                    yh = free[sl, 0] if rule == "free" else preds[rule][w, :n, 0]
                    er = yh - med[sl]
                    er[spike[sl]] = 0.0
                    rob = float(np.abs(er).max())
                    r = {"run": rn, "signal": signal, "pid": pid, "t0": t0, "rule": rule, "start_class": cls,
                         "session_start": t0 == 0, "running": running, "n_steps": n, "pm_linf_robust_30": rob}
                    for wn, lo, hi in RESTART_WINDOWS:
                        r[wn] = window_stats(y, yh, lo, min(hi, n)) if lo < n else None
                        if rule == "lsq" and lo < n and r[wn] is not None:
                            h = min(hi, n)
                            r[wn].update({"bb_mae_lsq": float(np.mean(np.abs(el_l[lo:h]))),
                                          "bb_mae_free": float(np.mean(np.abs(el_f[lo:h]))),
                                          "cbar_abs_lsq": float(np.mean(np.abs(cb_l[lo:h]))),
                                          "cbar_abs_free": float(np.mean(np.abs(cb_f[lo:h]))),
                                          "spine_state_err": float(np.mean(np.abs(el_l[lo:h] - el_f[lo:h]))),
                                          "cbar_diff": float(np.mean(np.abs(cb_l[lo:h] - cb_f[lo:h]))),
                                          "spine_part_signed": float(np.mean(el_l[lo:h] - el_f[lo:h])),
                                          "cbar_part_signed": float(np.mean(cb_l[lo:h] - cb_f[lo:h]))})
                    rows.append(r)
                    key = (rn, pid, t0, rule)
                    if key in stored:
                        repro.append(abs(stored[key]["pm_linf_robust"] - rob))
    agg = {}

    def add(tag: str, sub: list[dict]) -> None:
        for rule in ("lsq", "cold", "run-steady", "free"):
            rs = [r for r in sub if r["rule"] == rule]
            if not rs:
                continue
            d: dict[str, Any] = {"n": len(rs)}
            for wn, _, _ in RESTART_WINDOWS:
                v = [r[wn] for r in rs if r[wn] is not None]
                if v:
                    mx = np.array([x["maxabs"] for x in v])
                    d[wn] = {"mae_mean": float(np.mean([x["mae"] for x in v])), "maxabs_median": float(np.median(mx)),
                             "maxabs_mean": float(mx.mean()), "maxabs_max": float(mx.max()),
                             "maxunder_max": float(np.max([x["maxunder"] for x in v]))}
            agg[f"{tag}|{rule}"] = d

    for signal in ("probe", "cv", "all"):
        base = [r for r in rows if signal == "all" or r["signal"] == signal]
        add(f"{signal}|all", base)
        for c in ("warm", "near_coolant", "hot_coolant"):
            add(f"{signal}|{c}", [r for r in base if r["start_class"] == c])
        add(f"{signal}|session_starts", [r for r in base if r["session_start"]])
        add(f"{signal}|mid_session", [r for r in base if not r["session_start"]])
    pair = {}
    for tag, filt in (("all", lambda r: True), ("warm", lambda r: r["start_class"] == "warm"),
                      ("near_coolant", lambda r: r["start_class"] == "near_coolant"),
                      ("hot_coolant", lambda r: r["start_class"] == "hot_coolant"),
                      ("session_starts", lambda r: r["session_start"]), ("mid_session", lambda r: not r["session_start"])):
        L = {(r["run"], r["pid"], r["t0"]): r for r in rows if r["rule"] == "lsq" and filt(r)}
        Cd = {(r["run"], r["pid"], r["t0"]): r for r in rows if r["rule"] == "cold" and filt(r)}
        ks = [k for k in L if k in Cd and L[k]["5-20 min"] is not None]
        if ks:
            pair[tag] = {"n": len(ks),
                         "lsq_gt_cold_mae_5_20": int(sum(L[k]["5-20 min"]["mae"] > Cd[k]["5-20 min"]["mae"] for k in ks)),
                         "lsq_gt_cold_max_5_20": int(sum(L[k]["5-20 min"]["maxabs"] > Cd[k]["5-20 min"]["maxabs"]
                                                         for k in ks)),
                         "lsq_later_peak": int(sum(max(L[k]["1-5 min"]["maxabs"], L[k]["5-20 min"]["maxabs"])
                                                   > L[k]["0-1 min"]["maxabs"] for k in ks))}
    decomp = {}
    for tag, filt in (("all", lambda r: True), ("mid_session", lambda r: not r["session_start"]),
                      ("session_starts", lambda r: r["session_start"]), ("warm", lambda r: r["start_class"] == "warm"),
                      ("near_coolant", lambda r: r["start_class"] == "near_coolant"),
                      ("hot_coolant", lambda r: r["start_class"] == "hot_coolant")):
        rs = [r for r in rows if r["rule"] == "lsq" and filt(r)]
        d = {"n": len(rs)}
        for wn, _, _ in RESTART_WINDOWS:
            v = [r[wn] for r in rs if r[wn] is not None]
            d[wn] = {k: float(np.mean([x[k] for x in v])) for k in ("mae", "bb_mae_lsq", "bb_mae_free", "cbar_abs_lsq",
                                                                    "cbar_abs_free", "spine_state_err", "cbar_diff",
                                                                    "spine_part_signed", "cbar_part_signed")}
        decomp[tag] = d
    keys = {(r["run"], r["pid"], r["t0"]) for r in rows}
    return {"n_restarts": len(keys), "agg": agg, "pair_5_20": pair, "source_runs": sources, "decomposition_lsq_vs_free": decomp,
            "repro_vs_step11_select": {"n_matched": len(repro), "max_abs_diff_k": float(max(repro)) if repro else None},
            "class_counts": {c: len({(r["run"], r["pid"], r["t0"]) for r in rows if r["start_class"] == c})
                             for c in ("warm", "near_coolant", "hot_coolant")},
            "stored_whole_window": {"fixed_rules": sel["A"]["fixed_rules"], "subpopulations": sel["A"]["subpopulations"]}}


# ----------------------------------------------------------------------------------------------
# aggregation of the session passes (items 2, 3, 4, 6; item 1 / 5 on the non-test pool)
# ----------------------------------------------------------------------------------------------
def aggregate_passes(ctxs: Mapping[str, FoldCtx], P: Mapping[tuple[str, int, str], Mapping[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for pool in POOLS:
        A: dict[str, Any] = {}
        rows = {k: [r for (f, s, pl), d in P.items() if pl == pool for r in d.get(k, [])]
                for k in ("gap", "sat", "corr", "worst", "acf", "xcorr", "hot", "hot_slope", "sess", "win", "claim")}
        # backbone vs full
        gap = {}
        for fold in ctxs:
            for rule in ("oracle", "cold"):
                for o in OUT_NAMES:
                    for part in ("all", "after"):
                        sub = [r for r in rows["gap"] if r["fold"] == fold and r["rule"] == rule and r["out"] == o
                               and r["part"] == part]
                        if sub:
                            gap[f"{fold}|{rule}|{o}|{part}"] = {
                                k: summarize({(r["pid"], r["seed"]): r[k] for r in sub},
                                             np.max if k.endswith("_max") else np.mean)
                                for k in ("full_mae", "full_max", "full_bias", "lin_mae", "lin_max", "lin_bias",
                                          "cbar_absmean")}
                        if pool == "nontest" and fold == "C":            # 58 / 71 alone (not trained on)
                            sub = [r for r in sub if r["held_out"]]
                            if sub:
                                gap[f"{fold}|{rule}|{o}|{part}|held"] = {
                                    k: summarize({(r["pid"], r["seed"]): r[k] for r in sub},
                                                 np.max if k.endswith("_max") else np.mean)
                                    for k in ("full_mae", "full_max", "full_bias", "lin_mae", "lin_max", "lin_bias")}
        A["gap"] = gap
        sat = {}
        for fold in ctxs:
            for rule in ("oracle", "cold"):
                for wn, _, _ in WINDOWS:
                    sub = [r for r in rows["sat"] if r["fold"] == fold and r["rule"] == rule and r["window"] == wn]
                    if sub:
                        sat[f"{fold}|{rule}|{wn}"] = {k: summarize({(r["pid"], r["seed"]): r[k] for r in sub})
                                                      for k in sub[0] if k.startswith("sat_") or k == "cbar_pm_absmean"}
                sub = [r for r in rows["sat"] if r["fold"] == fold and r["rule"] == rule]
                if sub:                                        # sample-weighted totals per class are not needed here
                    pass
        A["saturation_by_window"] = sat
        op = {}
        for fold in ctxs:
            accs = [P[(fold, s, pool)]["op_acc"] for s in SEEDS]
            tot = sum(accs)
            n_all = accs[0][..., 0].sum()
            for a in range(tot.shape[0]):
                for b in range(tot.shape[1]):
                    n = tot[a, b, 0]
                    op[f"{fold}|{a}|{b}"] = {
                        "speed_rpm": [SPEED_BINS[a], SPEED_BINS[a + 1]], "current_a": [CURRENT_BINS[b], CURRENT_BINS[b + 1]],
                        "sample_share": float(accs[0][a, b, 0] / n_all), "n_per_seed": float(accs[0][a, b, 0]),
                        "cbar_pm_absmean": float(tot[a, b, 1] / n) if n else float("nan"),
                        "sat_cbar_share": float(tot[a, b, 2] / n) if n else float("nan"),
                        "sat_cbar_share_seed_sd": msd([x[a, b, 2] / x[a, b, 0] for x in accs if x[a, b, 0]])[1],
                        "sat_rinst_share": float(tot[a, b, 3] / n) if n else float("nan"),
                        "efull_absmean": float(tot[a, b, 4] / n) if n else float("nan"),
                        "elin_absmean": float(tot[a, b, 5] / n) if n else float("nan")}
            tot_n = sum(x[..., 0].sum() for x in accs)
            op[f"{fold}|total"] = {"sat_cbar_share": float(sum(x[..., 2].sum() for x in accs) / tot_n),
                                   "sat_rinst_share": float(sum(x[..., 3].sum() for x in accs) / tot_n),
                                   "sat_cbar_share_by_seed": [float(x[..., 2].sum() / x[..., 0].sum()) for x in accs],
                                   "cbar_pm_absmean": float(sum(x[..., 1].sum() for x in accs) / tot_n)}
        A["op_bins"] = op
        nov = {}
        for fold in ctxs:
            for cname in NOVELTY_CLASSES:
                accs = [P[(fold, s, pool)]["nov_acc"][cname] for s in SEEDS]
                tot = sum(accs)
                n = tot[0]
                nov[f"{fold}|{cname}"] = {
                    "sample_share": float(accs[0][0] / accs[0][1]), "n_per_seed": float(accs[0][0]),
                    "cbar_pm_absmean": float(tot[2] / n) if n else float("nan"),
                    "cbar_pm_absmean_seed_sd": msd([x[2] / x[0] for x in accs if x[0]])[1],
                    "sat_cbar_share": float(tot[3] / n) if n else float("nan"),
                    "efull_absmean": float(tot[4] / n) if n else float("nan"),
                    "elin_absmean": float(tot[5] / n) if n else float("nan"),
                    "rinst_absmean": float(tot[6] / n) if n else float("nan")}
        A["novelty"] = nov
        ca = {}
        for fold in ctxs:
            sub = [r for r in rows["corr"] if r["fold"] == fold]
            ca[fold] = {k: summarize({(r["pid"], r["seed"]): r[k] for r in sub}) for k in sub[0]
                        if k.startswith(("corr_", "slow_", "cbar_", "elin_", "efull_"))}
        A["slow_bias_corr"] = ca
        wd = {}
        for fold in ctxs:
            for part in ("raw", "after_burn_in"):
                sub = [r for r in rows["worst"] if r["fold"] == fold and r["part"] == part]
                wd[f"{fold}|{part}"] = {"n": len(sub), "n_saturated": int(sum(r["saturated"] for r in sub)),
                                        "n_same_sign": int(sum(r["same_sign"] for r in sub)),
                                        "median_abs_cbar": float(np.median([abs(r["cbar"]) for r in sub])),
                                        "median_abs_elin": float(np.median([abs(r["e_lin"]) for r in sub])),
                                        "median_abs_efull": float(np.median([abs(r["e_full"]) for r in sub]))}
        A["worst_decomposition"] = wd
        # item 3: realised contributions
        A["contrib"] = {f"{f}|{s}": P[(f, s, pool)]["contrib"] for f in ctxs for s in SEEDS}
        # item 4: ACF, cross-correlation
        acf_agg = {}
        for fold in ctxs:
            for o in OUT_NAMES:
                sub = [r for r in rows["acf"] if r["fold"] == fold and r["out"] == o]
                acf_agg[f"{fold}|{o}"] = {k: summarize({(r["pid"], r["seed"]): r[k] for r in sub})
                                          for k in ("tau_1e_s", "tau_int_s", "tau_fit_s")}
        A["acf"] = acf_agg
        A["acf_rows"] = rows["acf"]
        xc = {}
        for fold in ctxs:
            sub = [r for r in rows["xcorr"] if r["fold"] == fold]
            xc[fold] = {"corr_mean": np.mean([r["corr"] for r in sub], axis=0),
                        "corr_lp300_mean": np.mean([r["corr_lp300"] for r in sub], axis=0),
                        "corr_seed_sd": np.std([np.mean([r["corr"] for r in sub if r["seed"] == s], axis=0)
                                                for s in SEEDS], axis=0), "n_sessions": len({r["pid"] for r in sub})}
        A["xcorr"] = xc
        # item 6: hot region
        hot = {}
        for fold in ctxs:
            for rule in ("oracle", "cold"):
                sub = [r for r in rows["hot"] if r["fold"] == fold and r["rule"] == rule]
                h = {k: summarize({(r["pid"], r["seed"]): r[k] for r in sub},
                                  np.max if k == "max_under_peaks" else np.mean)
                     for k in ("err_at_argmax_y", "abs_err_at_argmax_y", "mean_abs_err_top5pct_y",
                               "mean_signed_err_top5pct_y", "share_under_top5pct_y", "max_under_peaks",
                               "err_at_argmax_y_smooth1min")}
                h["n_neg_err_at_argmax"] = int(sum(r["err_at_argmax_y"] < 0 for r in sub))
                h["n_neg_err_at_argmax_smooth1min"] = int(sum(r["err_at_argmax_y_smooth1min"] < 0 for r in sub))
                h["n_rows"] = len(sub)
                sl = [r for r in rows["hot_slope"] if r["fold"] == fold and r["rule"] == rule]
                h["slope_per_10k"] = msd([r["slope_per_10k"] for r in sl])
                h["top_decile_err"] = msd([r["decile_mean_err"][-1] for r in sl])
                h["bottom_decile_err"] = msd([r["decile_mean_err"][0] for r in sl])
                h["decile_mean_err_seed_mean"] = np.mean([r["decile_mean_err"] for r in sl], axis=0)
                h["decile_edges_c_seed0"] = sl[0]["decile_edges_c"]
                hot[f"{fold}|{rule}"] = h
        A["hot"] = hot
        # share of the residual MSE (> 20 min, pm, lsq) that is a per-session constant offset: sum n b^2 / sum n mse
        bs = {}
        for fold in ctxs:
            per_seed, per_seed_c = [], []
            for s in SEEDS:
                sub = [r for r in rows["sess"] if r["fold"] == fold and r["seed"] == s]
                n = np.array([r["n_after"] for r in sub], float)
                per_seed.append(float(np.sum(n * np.array([r["bias_after"] for r in sub]) ** 2) /
                                      np.sum(n * np.array([r["mse_after"] for r in sub]))))
                per_seed_c.append(float(np.sum(n * np.array([r["bias_after_cold"] for r in sub]) ** 2) /
                                        np.sum(n * np.array([r["mse_after_cold"] for r in sub]))))
            pids = sorted({r["pid"] for r in rows["sess"] if r["fold"] == fold})
            bm = {p: np.mean([r["bias_after"] for r in rows["sess"] if r["fold"] == fold and r["pid"] == p]) for p in pids}
            r0 = {r["pid"]: r for r in rows["sess"] if r["fold"] == fold and r["seed"] == SEEDS[0]}
            cor = {k: corr(np.array([bm[p] for p in pids]), np.array([r0[p][k] for p in pids]))
                   for k in ("mean_coolant", "mean_ambient", "mean_speed", "mean_pm", "hours")}
            by_cls = {c: msd([bm[p] for p in pids if ctx_cls(ctxs, fold, p) == c])
                      for c in ("warm", "near_coolant", "hot_coolant")}
            bs[fold] = {"bias_share_of_mse_after_burn_in": msd(per_seed),
                        "bias_share_of_mse_after_burn_in_cold": msd(per_seed_c), "n_sessions": len(sub),
                        "session_bias_sd": float(np.std(list(bm.values()))),
                        "corr_session_bias_with": cor, "session_bias_by_class": by_cls}
        A["bias_share"] = bs
        A["g_sat"] = {f"{f}|{s}": P[(f, s, pool)]["g_sat"] for f in ctxs for s in SEEDS}
        if pool == "nontest":
            A["windows"] = window_agg(rows["win"], list(ctxs), ("oracle", "cold", "oracle-run-steady"))
            A["claim_counts"] = claim_counts(rows["claim"], list(ctxs))
            A["claim_rows"] = rows["claim"]
            # worst non-test sessions (fold-C models), seed mean
            sess = {}
            for fold in ctxs:
                sub = [r for r in rows["sess"] if r["fold"] == fold]
                sm = {k: summarize({(r["pid"], r["seed"]): r[k] for r in sub},
                                   np.max if k in ("linf", "linf_robust_after_burn_in", "max_under") else np.mean)
                      for k in ("mae", "linf", "linf_robust_after_burn_in", "max_under", "bias")}
                sess[fold] = sm
            A["sessions"] = sess
            A["session_rows"] = rows["sess"]
        if pool == "test":
            A["repro_max_abs_k"] = float(max(x for d in P.values() for x in d.get("repro", [0.0])))
        out[pool] = A
    return out


def ctx_cls(ctxs: Mapping[str, FoldCtx], fold: str, pid: int) -> str:
    return ctxs[fold].cls[pid]


def readout_eval(ctxs: Mapping[str, FoldCtx], P: Mapping[tuple[str, int, str], Mapping[str, Any]]) -> dict[str, Any]:
    """Post-hoc readout test from the per-session sufficient statistics: (a) non-test grouped 5-fold CV over the 60
    non-test sessions, (b) fit on the non-test sessions except 58 / 71, score on 58 + 71, (c) fit on all non-test
    sessions, score on the fold's test sessions (separate, labelled)."""
    rows = []
    for fold in ctxs:
        for s in SEEDS:
            nt = P[(fold, s, "nontest")]["readout_stats"]
            te = P[(fold, s, "test")]["readout_stats"]
            pids = [d["pid"] for d in nt]
            grp = {p: k % N_CV for k, p in enumerate(sorted(pids))}
            row: dict[str, Any] = {"fold": fold, "seed": s}
            for name, parts in READOUT_SETS.items():
                cols = cols_of(parts)
                sweep = {}
                for lam in RIDGES:
                    sse = rr = n = 0.0
                    for g in range(N_CV):
                        fit = [d for d in nt if grp[d["pid"]] != g]
                        ho = [d for d in nt if grp[d["pid"]] == g]
                        v, c0 = ridge_from_stats(fit, cols, lam)
                        a, b, c = sse_of(ho, cols, v, c0)
                        sse, rr, n = sse + a, rr + b, n + c
                    fit = [d for d in nt if d["pid"] not in NT_HELD]
                    ho = [d for d in nt if d["pid"] in NT_HELD]
                    v, c0 = ridge_from_stats(fit, cols, lam)
                    a2, b2, c2 = sse_of(ho, cols, v, c0)
                    sweep[str(lam)] = {"nt_cv_rel": sse / rr - 1, "nt_58_71_rel": a2 / b2 - 1}
                sse = rr = n = 0.0
                for g in range(N_CV):
                    fit = [d for d in nt if grp[d["pid"]] != g]
                    ho = [d for d in nt if grp[d["pid"]] == g]
                    v, c0 = ridge_from_stats(fit, cols)
                    a, b, c = sse_of(ho, cols, v, c0)
                    sse, rr, n = sse + a, rr + b, n + c
                fit = [d for d in nt if d["pid"] not in NT_HELD]
                ho = [d for d in nt if d["pid"] in NT_HELD]
                v, c0 = ridge_from_stats(fit, cols)
                a2, b2, c2 = sse_of(ho, cols, v, c0)
                v3, c03 = ridge_from_stats(nt, cols)
                a3, b3, c3 = sse_of(te, cols, v3, c03)
                a4, b4, c4 = sse_of(nt, cols, v3, c03)
                row[name] = {"n_features": int(len(cols)),
                             "nt_cv": {"base_mse": rr / n, "mse": sse / n, "rel": sse / rr - 1},
                             "nt_58_71": {"base_mse": b2 / c2, "mse": a2 / c2, "rel": a2 / b2 - 1},
                             "test": {"base_mse": b3 / c3, "mse": a3 / c3, "rel": a3 / b3 - 1},
                             "nt_in_sample": {"base_mse": b4 / c4, "mse": a4 / c4, "rel": a4 / b4 - 1},
                             "lambda_sweep": sweep}
            rows.append(row)
    agg = {}
    for fold in ctxs:
        sub = [r for r in rows if r["fold"] == fold]
        for name in READOUT_SETS:
            agg[f"{fold}|{name}"] = {
                "n_features": sub[0][name]["n_features"],
                **{f"{ev}_{q}": msd([r[name][ev][q] for r in sub]) for ev in ("nt_cv", "nt_58_71", "test", "nt_in_sample")
                   for q in ("base_mse", "mse", "rel")},
                "lambda_sweep": {lam: {k: msd([r[name]["lambda_sweep"][lam][k] for r in sub])
                                       for k in ("nt_cv_rel", "nt_58_71_rel")} for lam in map(str, RIDGES)}}
    return {"rows": rows, "agg": agg}


# ----------------------------------------------------------------------------------------------
# 3. residues and constants (parameters; no sessions involved)
# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def tau_at(model: SFAN, n_rpm: float, coolant_c: float) -> np.ndarray:
    phi = torch.zeros(1, len(PHI_NAMES))
    phi[0, PHI_IDX["motor_speed"]] = n_rpm / 6500.0
    phi[0, PHI_IDX["n2"]] = (n_rpm / 6500.0) ** 2
    phi[0, PHI_IDX["coolant"]] = coolant_c / 120.0
    g = model.net.schedule(phi)
    return (-model.cfg.ts_s / model.dyn.log_a(g))[0].double().numpy()


def step_response(R_col: np.ndarray, tau: np.ndarray, t: np.ndarray) -> np.ndarray:
    return (R_col[None, :] * (1.0 - np.exp(-t[:, None] / tau[None, :]))).sum(1)


@torch.no_grad()
def residue_stats(model: SFAN) -> dict[str, Any]:
    R = model.dyn.R.detach().double().numpy()            # [O, K, J]
    pi = model.dyn.pi().detach().double().numpy()        # [O, K]
    tau0 = model.dyn.tau0().detach().double().numpy()
    Pi = model.dyn.pi().detach().double()
    gram = Pi @ Pi.T + model.cfg.oracle_ridge * torch.eye(Pi.shape[0], dtype=Pi.dtype)
    t = np.logspace(0, math.log10(4 * 3600), 400)
    sr = step_response(R[0, :, 0], tau0, t)
    dc = R.sum(1)
    under = []
    for j in range(R.shape[2]):
        srj = step_response(R[0, :, j], tau0, t)
        fin = srj[-1]
        under.append(float(-srj.min() / abs(fin)) if (fin != 0 and np.sign(srj.min()) != np.sign(fin)) else 0.0)
    return {
        "R": R, "pi": pi, "tau0_s": tau0, "eta_sigmoid": float(torch.sigmoid(model.dyn.eta)),
        "frac_neg_by_output": (R < 0).reshape(R.shape[0], -1).mean(1),
        "frac_neg_by_channel": (R < 0).transpose(2, 0, 1).reshape(R.shape[2], -1).mean(1),
        "frac_neg_total": float((R < 0).mean()),
        "absmean_by_channel": np.abs(R).transpose(2, 0, 1).reshape(R.shape[2], -1).mean(1),
        "pm_copper_residues": R[0, :, 0], "dc_gain": dc, "pm_copper_dc_k": float(dc[0, 0]),
        "pm_copper_step_min_k": float(sr.min()), "pm_copper_step_t_min_s": float(t[int(np.argmin(sr))]),
        "pm_copper_step_t_zero_cross_s": float(t[np.flatnonzero(sr > 0)[0]]) if (sr > 0).any() else None,
        "pm_step_undershoot_by_channel": under, "pi_cond": float(torch.linalg.cond(gram)),
        "pi_logmean_tau_s": np.exp((pi * np.log(tau0)[None, :]).sum(1)),
        "tau_0rpm_40c": tau_at(model, 0.0, 40.0), "tau_6000rpm_40c": tau_at(model, 6000.0, 40.0)}


def analysis3_residues(ctxs: Mapping[str, FoldCtx]) -> dict[str, Any]:
    per, sources = {}, []
    for fold, ctx in ctxs.items():
        for s in SEEDS:
            st = residue_stats(ctx.models[s])
            lc = ctx.consts[s]["tau_at_speed_s"]
            st["tau_check_vs_learned_constants_max_rel"] = float(max(
                np.max(np.abs(st["tau_0rpm_40c"] / np.asarray(lc["speed_0rpm"]) - 1)),
                np.max(np.abs(st["tau_6000rpm_40c"] / np.asarray(lc["speed_6000rpm"]) - 1))))
            st["tau_observed_test_min_s"] = np.asarray(ctx.consts[s]["tau_observed_s"]["min"])
            st["tau_observed_test_max_s"] = np.asarray(ctx.consts[s]["tau_observed_s"]["max"])
            st["tau_bounds_min_s"] = np.asarray(ctx.consts[s]["tau_bounds_s"]["min"])
            st["tau_bounds_max_s"] = np.asarray(ctx.consts[s]["tau_bounds_s"]["max"])
            per[f"{fold}|{s}"] = st
            sources.append(run_name(fold, "oracle", s))
    rpos = {}
    for s in SEEDS:
        rn = f"sfan__v3d-rpos__C__oracle__dg-slew1__s{s}"
        if (RUNS / rn / "model.pt").exists():
            m, _, _ = _load_base(RUNS / rn)
            st = residue_stats(m.eval())
            rpos[str(s)] = {k: st[k] for k in ("frac_neg_by_output", "frac_neg_by_channel", "frac_neg_total",
                                               "pm_copper_dc_k", "pm_copper_step_min_k", "pm_copper_residues",
                                               "pm_step_undershoot_by_channel", "tau0_s", "dc_gain")}
            sources.append(rn)
    keys = list(per)
    tau0 = np.array([per[k]["tau0_s"] for k in keys])
    t0r = np.array([per[k]["tau_0rpm_40c"] for k in keys])
    t6r = np.array([per[k]["tau_6000rpm_40c"] for k in keys])
    cu = np.array([per[k]["pm_copper_residues"] for k in keys])
    cons = {"tau0_mean_s": tau0.mean(0), "tau0_cv": tau0.std(0) / tau0.mean(0),
            "tau_0rpm_mean_s": t0r.mean(0), "tau_0rpm_cv": t0r.std(0) / t0r.mean(0),
            "tau_6000rpm_mean_s": t6r.mean(0), "tau_6000rpm_cv": t6r.std(0) / t6r.mean(0),
            "ratio_6000_over_0": (t6r / t0r).mean(0),
            "pm_copper_sign_agreement": float(np.mean(np.abs(np.sign(cu).sum(0)) / len(keys))),
            "pm_copper_residue_mean": cu.mean(0), "pm_copper_residue_sd": cu.std(0),
            "pm_copper_dc_by_model": {k: per[k]["pm_copper_dc_k"] for k in keys},
            "slowest_tau_observed_test_s": float(np.max([per[k]["tau_observed_test_max_s"].max() for k in keys])),
            "slowest_tau_bound_s": float(np.max([per[k]["tau_bounds_max_s"].max() for k in keys])),
            "fastest_tau_bound_s": float(np.min([per[k]["tau_bounds_min_s"].min() for k in keys]))}
    return {"per_model": per, "rpos": rpos, "consistency": cons, "source_runs": sources}


def pm_vs_grid(acf_rows: Sequence[Mapping[str, Any]], r3: Mapping[str, Any]) -> dict[str, Any]:
    rows = []
    for r in acf_rows:
        if r["out"] != "pm":
            continue
        st = r3["per_model"][f"{r['fold']}|{r['seed']}"]
        rows.append({"fold": r["fold"], "seed": r["seed"], "pid": r["pid"], "tau_1e_s": r["tau_1e_s"],
                     "tau_fit_s": r["tau_fit_s"], "slowest_bound_s": float(st["tau_bounds_max_s"].max()),
                     "slowest_observed_test_s": float(st["tau_observed_test_max_s"].max()),
                     "fastest_bound_s": float(st["tau_bounds_min_s"].min())})
    return {"n": len(rows),
            "n_tau1e_beyond_slowest_bound": int(sum(b["tau_1e_s"] > b["slowest_bound_s"] for b in rows)),
            "n_tau1e_beyond_slowest_observed": int(sum(b["tau_1e_s"] > b["slowest_observed_test_s"] for b in rows)),
            "n_taufit_beyond_slowest_bound": int(sum(b["tau_fit_s"] > b["slowest_bound_s"] for b in rows)),
            "n_tau1e_below_fastest_bound": int(sum(b["tau_1e_s"] < b["fastest_bound_s"] for b in rows)),
            "rows": rows}


# ----------------------------------------------------------------------------------------------
# 5. test sessions and worst samples
# ----------------------------------------------------------------------------------------------
def worst_context(ctx: FoldCtx, pid: int, t: int, y: np.ndarray) -> dict[str, Any]:
    n, _ = op_point(ctx.raw(pid))
    lo10, lo60 = max(0, t - 1200), max(0, t - 7200)
    dy = (y[min(len(y) - 1, t + 120)] - y[max(0, t - 120)]) / 2.0
    hs = np.flatnonzero(n[:t + 1] >= 4000.0)
    max60 = float(n[lo60:t + 1].max())
    cool = bool(max60 >= 4000.0 and n[t] < 0.5 * max60 and dy < 0)
    spike = bool(compute_spike_mask(y)[t])
    loc = "start-up (< 20 min)" if t < BURN else ("cool-down after high speed" if cool else
                                                    ("label step (spike mask)" if spike else "other"))
    return {"t_s": t * TS, "t_h": t * TS / 3600.0, "speed_rpm": float(n[t]),
            "mean_speed_prev10min": float(n[lo10:t + 1].mean()), "max_speed_prev60min": max60,
            "dy_k_per_min": float(dy), "since_ge4000rpm_s": float((t - hs[-1]) * TS) if hs.size else None,
            "in_spike_mask": spike, "location": loc}


def analysis5_sessions(ctxs: Mapping[str, FoldCtx]) -> dict[str, Any]:
    keys = ("mae", "linf", "linf_robust_after_burn_in", "max_under", "bias")
    table, worst, sources = {}, [], []
    for fold, ctx in ctxs.items():
        for rule in RULES:
            vals: dict[str, dict] = {k: {} for k in keys}
            for s in SEEDS:
                rows = [r for r in load_per_profile(fold, rule, s) if r["target"] == "pm" and r["split"] == "test"]
                if not rows:
                    continue
                sources.append(run_name(fold, rule, s))
                for r in rows:
                    for k in keys:
                        vals[k][(r["pid"], s)] = r[k]
                pr = load_preds(fold, rule, s)
                for part, key in (("raw", "linf"), ("after_burn_in", "linf_robust_after_burn_in")):
                    r = max(rows, key=lambda x: x[key])
                    y, yh = pr[("test", r["pid"])]
                    e = yh[:, 0] - y[:, 0]
                    if part == "raw":
                        t = int(np.argmax(np.abs(e)))
                    else:
                        er = yh[:, 0] - median5(y[:, 0])
                        er[compute_spike_mask(y[:, 0])] = 0.0
                        t = BURN + int(np.argmax(np.abs(er[BURN:])))
                    worst.append({"fold": fold, "rule": rule, "seed": s, "part": part, "pid": r["pid"],
                                  "value": r[key], "e_at_t": float(e[t]), **worst_context(ctx, r["pid"], t, y[:, 0])})
            if vals["mae"]:
                table[f"{fold}|{rule}"] = {k: summarize(vals[k], np.max if k in ("linf", "linf_robust_after_burn_in",
                                                                                 "max_under") else np.mean)
                                           for k in keys}
    return {"table": table, "worst": worst, "source_runs": sorted(set(sources))}


def nontest_worst(ctxs: Mapping[str, FoldCtx], agg_nt: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Top-5 non-test sessions by robust max after burn-in (seed mean, fold-C models) with the seed-0 location."""
    ctx = ctxs["C"]
    rows = agg_nt["session_rows"]
    sm = agg_nt["sessions"]["C"]["linf_robust_after_burn_in"]["per_session"]
    top = sorted(sm, key=lambda p: -sm[p]["mean"])[:5]
    out = []
    for p in top:
        r0 = [r for r in rows if r["fold"] == "C" and r["pid"] == p and r["seed"] == 0][0]
        y = ctx.inputs[p].y[:, 0].astype(np.float64)
        out.append({"pid": p, "start_class": ctx.cls[p], "held_out": p in NT_HELD,
                    "robust_after_burn_in_mean": sm[p]["mean"], "robust_after_burn_in_sd": sm[p]["sd"],
                    "raw_linf_mean": agg_nt["sessions"]["C"]["linf"]["per_session"][p]["mean"],
                    "seed0_robust": worst_context(ctx, p, r0["t_rob"], y),
                    "seed0_raw": worst_context(ctx, p, r0["t_raw"], y)})
    return out


# ----------------------------------------------------------------------------------------------
# tables (markdown, stored in the JSON)
# ----------------------------------------------------------------------------------------------
def build_tables(ctxs, r1, r1b, A, RO, r3, r5, ntw) -> dict[str, str]:
    T: dict[str, str] = {}
    PL = {"nontest": "NON-TEST", "test": "TEST"}
    # item 1 (test pool, stored predictions of every rule)
    for metric in ("mae", "maxabs", "maxunder"):
        rows = []
        for fold in ctxs:
            for rule in MD_RULES:
                cells = [fmt_sum(r1["agg"][f"{fold}|{rule}|{wn}"][metric]) if f"{fold}|{rule}|{wn}" in r1["agg"] else "–"
                         for wn, _, _ in WINDOWS]
                rows.append([LABEL[fold], RULE_LABEL[rule]] + cells)
        T[f"t1_test_windows_{metric}"] = md_table(["TEST fold", "rule"] + [w[0] for w in WINDOWS], rows)
    for pool, agg in (("test", r1["agg"]), ("nontest", A["nontest"]["windows"])):
        rows = []
        for fold in ctxs:
            for c in ("warm", "near_coolant", "hot_coolant"):
                for rule in ("oracle", "cold", "oracle-run-steady", "oracle-f0"):
                    a = [agg.get(f"{fold}|{rule}|{wn}|{c}") for wn, _, _ in WINDOWS]
                    if a[0] is None:
                        continue
                    rows.append([LABEL[fold], c, a[0]["mae"]["n_sessions"], RULE_LABEL[rule]] +
                                [f"{fmt(x['mae']['fold_mean'])} / {fmt(x['maxabs']['fold_mean'])}" if x else "–" for x in a])
        T[f"t1_{pool}_class"] = md_table([f"{PL[pool]} fold (models)", "start class", "sessions", "rule"] +
                                         [f"{w[0]} MAE / max" for w in WINDOWS], rows)
    for pool, cc in (("test", r1["claim_counts"]), ("nontest", A["nontest"]["claim_counts"])):
        rows = []
        for k, v in cc.items():
            fold, c = k.split("|")
            rows.append([LABEL.get(fold, fold), c, v["n"], f"{v['lsq_gt_cold_mae_5_20']}/{v['n']}",
                         f"{v['lsq_gt_cold_max_5_20']}/{v['n']}", f"{v['lsq_later_peak']}/{v['n']}",
                         fmt(v["median_lsq_t_maxabs_1_20min_s"] / 60.0, 1)])
        T[f"t1_{pool}_claim"] = md_table([f"{PL[pool]} fold (models)", "class", "session×seed", "lsq MAE > cold [5,20)",
                                          "lsq max > cold [5,20)", "lsq max in [1,20) > max in [0,1)",
                                          "median t of lsq max in [1,20) [min]"], rows)
    rows = []
    for r in r1["claim"]:
        rows.append([LABEL[r["fold"]], r["seed"], r["pid"], r["start_class"], fmt(r["lsq_maxabs_0_1min"]),
                     f"{fmt(r['lsq_maxabs_1_20min'])} @ {fmt(r['lsq_t_maxabs_1_20min_s'] / 60, 1)}",
                     f"{fmt(r['cold_maxabs_1_20min'])} @ {fmt(r['cold_t_maxabs_1_20min_s'] / 60, 1)}",
                     f"{fmt(r['lsq_mae_5_20'])} / {fmt(r['cold_mae_5_20'])}",
                     f"{fmt(r['lsq_maxabs_after_1min'])} @ {fmt(r['lsq_t_maxabs_after_1min_s'] / 3600, 2)} h"])
    T["t1_test_claim_rows"] = md_table(["TEST fold", "seed", "session", "class", "lsq max [0,1)", "lsq max [1,20) @ min",
                                        "cold max [1,20) @ min", "MAE [5,20) lsq / cold", "lsq max after 1 min @ h"], rows)
    rows = []
    for tag in ("probe|all", "cv|all", "all|warm", "all|near_coolant", "all|hot_coolant", "all|session_starts",
                "all|mid_session"):
        for rule in ("lsq", "cold", "run-steady", "free"):
            a = r1b["agg"].get(f"{tag}|{rule}")
            if a:
                rows.append([tag.replace("|", " / "), rule, a["n"]] +
                            [f"{fmt(a[w]['mae_mean'])} / {fmt(a[w]['maxabs_median'])} / {fmt(a[w]['maxabs_max'])}"
                             if w in a else "–" for w, _, _ in RESTART_WINDOWS])
    T["t1_restarts"] = md_table(["NON-TEST restart set / class", "rule", "n"] +
                                [f"{w[0]}: MAE / median max / max" for w in RESTART_WINDOWS], rows)
    rows = [[k, v["n"], f"{v['lsq_gt_cold_mae_5_20']}/{v['n']}", f"{v['lsq_gt_cold_max_5_20']}/{v['n']}",
             f"{v['lsq_later_peak']}/{v['n']}"] for k, v in r1b["pair_5_20"].items()]
    T["t1_restart_pairs"] = md_table(["NON-TEST restarts", "n", "lsq MAE > cold [5,20)", "lsq max > cold [5,20)",
                                      "lsq max in [1,20) > max in [0,1)"], rows)
    # item 2 per pool
    for pool in POOLS:
        G = A[pool]
        rows = []
        for fold in ctxs:
            for rule in ("oracle", "cold"):
                for o in ("pm", "sw"):
                    for part in ("all", "after"):
                        g = G["gap"].get(f"{fold}|{rule}|{o}|{part}")
                        if not g:
                            continue
                        rows.append([LABEL[fold], RULE_LABEL[rule], o, "whole" if part == "all" else "> 20 min",
                                     fmt_sum(g["full_mae"]), fmt_sum(g["lin_mae"]), fmt_sum(g["full_max"]),
                                     fmt_sum(g["lin_max"]),
                                     f"{fmt(g['full_bias']['fold_mean'])} / {fmt(g['lin_bias']['fold_mean'])}",
                                     fmt(g["cbar_absmean"]["fold_mean"])])
        T[f"t2_{pool}_gap"] = md_table([f"{PL[pool]} fold (models)", "rule", "out", "part", "full MAE", "backbone MAE",
                                        "full max |e|", "backbone max |e|", "bias full / backbone", "mean |cbar|"], rows)
        rows = []
        for fold in ctxs:
            for rule in ("oracle", "cold"):
                cells = []
                for wn, _, _ in WINDOWS:
                    a = G["saturation_by_window"].get(f"{fold}|{rule}|{wn}")
                    cells.append(f"{fmt(100 * a['sat_cbar_pm']['fold_mean'], 2)} / "
                                 f"{fmt(100 * a['sat_rinst_pm']['fold_mean'], 2)} ({fmt(a['cbar_pm_absmean']['fold_mean'])} K)"
                                 if a else "–")
                rows.append([LABEL[fold], RULE_LABEL[rule]] + cells)
        T[f"t2_{pool}_sat_window"] = md_table([f"{PL[pool]} fold (models)", "rule"] +
                                              [f"{w[0]}: % cbar / % r_inst > 8 K (mean |cbar|)" for w in WINDOWS], rows)
        rows = []
        for fold in ctxs:
            for a in range(len(SPEED_BINS) - 1):
                for b in range(len(CURRENT_BINS) - 1):
                    d = G["op_bins"][f"{fold}|{a}|{b}"]
                    if d["n_per_seed"] < 1:
                        continue
                    rows.append([LABEL[fold], f"{SPEED_BINS[a]:.0f}–{SPEED_BINS[a + 1]:.0f}",
                                 f"{CURRENT_BINS[b]:.0f}–{CURRENT_BINS[b + 1]:.0f}", fmt(100 * d["sample_share"], 1),
                                 fmt(d["cbar_pm_absmean"]), fmt(100 * d["sat_cbar_share"], 2),
                                 fmt(100 * d["sat_rinst_share"], 2), fmt(d["efull_absmean"]), fmt(d["elin_absmean"])])
        T[f"t2_{pool}_op"] = md_table([f"{PL[pool]} fold (models)", "speed [rpm]", "i_s [A]", "% samples",
                                       "mean |cbar_pm| [K]", "% |cbar| > 8 K", "% |r_inst| > 8 K", "mean |e| full",
                                       "mean |e| backbone"], rows)
        rows = []
        for fold in ctxs:
            for cname in NOVELTY_CLASSES:
                d = G["novelty"][f"{fold}|{cname}"]
                rows.append([LABEL[fold], cname, fmt(100 * d["sample_share"], 2),
                             fmt_ms(d["cbar_pm_absmean"], d["cbar_pm_absmean_seed_sd"]), fmt(100 * d["sat_cbar_share"], 2),
                             fmt(d["efull_absmean"]), fmt(d["elin_absmean"])])
        T[f"t2_{pool}_novelty"] = md_table([f"{PL[pool]} fold (models)", "novelty class (lsq)", "% samples",
                                            "mean |cbar_pm| [K]", "% |cbar| > 8 K", "mean |e| full",
                                            "mean |e| backbone"], rows)
        rows = []
        for fold in ctxs:
            a = G["slow_bias_corr"][fold]
            rows.append([LABEL[fold]] + [fmt_sum(a[k]) for k in ("corr_cbar_neg_elin", "corr_cbar_neg_lp300",
                                                                 "corr_cbar_neg_lp1800", "corr_cbar_neg_hp300",
                                                                 "corr_efull_lp300", "slow_share_cbar_300")])
        T[f"t2_{pool}_corr"] = md_table([f"{PL[pool]} fold (models)", "r(cbar, −e_bb)", "r(cbar, −LP5min e_bb)",
                                         "r(cbar, −LP30min e_bb)", "r(cbar, −HP5min e_bb)", "r(e_full, LP5min e_bb)",
                                         "slow share of var(cbar)"], rows)
        rows = []
        for fold in ctxs:
            for part in ("raw", "after_burn_in"):
                d = G["worst_decomposition"][f"{fold}|{part}"]
                rows.append([LABEL[fold], part, d["n"], f"{d['n_saturated']}/{d['n']}", f"{d['n_same_sign']}/{d['n']}",
                             fmt(d["median_abs_cbar"]), fmt(d["median_abs_elin"]), fmt(d["median_abs_efull"])])
        T[f"t2_{pool}_worst"] = md_table([f"{PL[pool]} fold (models)", "worst sample per session", "session×seed",
                                          "|cbar| > 8 K", "e_full same sign as e_bb", "median |cbar|", "median |e_bb|",
                                          "median |e_full|"], rows)
    rows = []
    for o in ("pm",):
        for part in ("all", "after"):
            for rule in ("oracle", "cold"):
                g = A["nontest"]["gap"].get(f"C|{rule}|{o}|{part}|held")
                if g:
                    rows.append(["C", RULE_LABEL[rule], "58 + 71", "whole" if part == "all" else "> 20 min",
                                 fmt_sum(g["full_mae"]), fmt_sum(g["lin_mae"]), fmt_sum(g["full_max"]),
                                 fmt_sum(g["lin_max"]), f"{fmt(g['full_bias']['fold_mean'])} / {fmt(g['lin_bias']['fold_mean'])}"])
    T["t2_nontest_gap_held"] = md_table(["NON-TEST fold (models)", "rule", "sessions (not trained on)", "part", "full MAE",
                                         "backbone MAE", "full max |e|", "backbone max |e|", "bias full / backbone"], rows)
    # item 3
    rows = []
    for k, st in r3["per_model"].items():
        fold, s = k.split("|")
        rows.append([LABEL[fold], s, fmt(100 * st["frac_neg_total"], 0),
                     " / ".join(fmt(100 * x, 0) for x in st["frac_neg_by_output"]),
                     " / ".join(fmt(100 * x, 0) for x in st["frac_neg_by_channel"]),
                     fmt(st["pm_copper_dc_k"]), fmt(st["pm_copper_step_min_k"]),
                     "–" if st["pm_copper_step_t_zero_cross_s"] is None else fmt(st["pm_copper_step_t_zero_cross_s"], 0),
                     fmt(st["pi_cond"], 0)])
    for s, st in r3["rpos"].items():
        rows.append(["C rpos (step 10)", s, fmt(100 * st["frac_neg_total"], 0),
                     " / ".join(fmt(100 * x, 0) for x in st["frac_neg_by_output"]),
                     " / ".join(fmt(100 * x, 0) for x in st["frac_neg_by_channel"]),
                     fmt(st["pm_copper_dc_k"]), fmt(st["pm_copper_step_min_k"]), "–", "–"])
    T["t3_residues"] = md_table(["fold", "seed", "% R < 0", "% neg by output pm/sw/st/sy", "% neg by channel cu/l2..l6",
                                 "pm copper DC [K at full i_s²]", "pm copper step min [K]", "copper step > 0 after [s]",
                                 "cond(ΠΠᵀ+λI)"], rows)
    rows = []
    for k, st in r3["per_model"].items():
        fold, s = k.split("|")
        rows.append([LABEL[fold], s, " ".join(fmt(x, 0) for x in st["tau0_s"]),
                     " ".join(fmt(x, 0) for x in st["tau_0rpm_40c"]), " ".join(fmt(x, 0) for x in st["tau_6000rpm_40c"]),
                     " ".join(fmt(x, 0) for x in st["pi_logmean_tau_s"])])
    T["t3_tau"] = md_table(["fold", "seed", "τ0 nominal [s]", "τ at 0 rpm, 40 °C [s]", "τ at 6000 rpm, 40 °C [s]",
                            "π-weighted log-mean τ pm/sw/st/sy [s]"], rows)
    rows = []
    for k, st in r3["per_model"].items():
        fold, s = k.split("|")
        c = A["nontest"]["contrib"][k]
        rows.append([LABEL[fold], s, " ".join(fmt(x, 2) for x in st["pi"][0]), " ".join(fmt(x, 1) for x in c["mean"]),
                     " ".join(fmt(x, 1) for x in c["min"]), " ".join(fmt(x, 2) for x in c["level_mean"])])
    T["t3_nontest_pi_contrib"] = md_table(["fold (models)", "seed", "π_pm over poles 1..8",
                                           "NON-TEST mean pm contribution per channel cu/l2..l6 [K]",
                                           "NON-TEST min pm contribution per channel [K]", "mean channel level P_j"], rows)
    # item 4 per pool
    for pool in POOLS:
        G = A[pool]
        rows = []
        for fold in ctxs:
            for o in OUT_NAMES:
                a = G["acf"][f"{fold}|{o}"]
                rows.append([LABEL[fold], o, a["tau_1e_s"]["n_sessions"]] +
                            [f"{fmt(a[k]['fold_mean'], 0)} ± {fmt(a[k]['fold_seed_sd'], 0)} "
                             f"[median {fmt(a[k]['sessions_median'], 0)}; {fmt(a[k]['sessions_min'], 0)}–"
                             f"{fmt(a[k]['sessions_max'], 0)}]" for k in ("tau_1e_s", "tau_int_s", "tau_fit_s")])
        T[f"t4_{pool}_acf"] = md_table([f"{PL[pool]} fold (models)", "out", "sessions", "τ(1/e) [s]", "τ integral [s]",
                                        "τ one-pole fit [s]"], rows)
        rows = []
        for fold in ctxs:
            c, cl = G["xcorr"][fold]["corr_mean"], G["xcorr"][fold]["corr_lp300_mean"]
            rows.append([LABEL[fold]] + [f"{fmt(c[0, j])} / {fmt(cl[0, j])}" for j in (1, 2, 3)] +
                        [f"{fmt(c[1, 2])} / {fmt(cl[1, 2])}", f"{fmt(c[1, 3])} / {fmt(cl[1, 3])}",
                         f"{fmt(c[2, 3])} / {fmt(cl[2, 3])}"])
        T[f"t4_{pool}_xcorr"] = md_table([f"{PL[pool]} fold (models)", "pm–sw (raw / LP5min)", "pm–st", "pm–sy", "sw–st",
                                          "sw–sy", "st–sy"], rows)
    rows = []
    for fold in ctxs:
        for name in READOUT_SETS:
            a = RO["agg"][f"{fold}|{name}"]
            rows.append([LABEL[fold], name, a["n_features"], fmt(a["nt_cv_base_mse"][0], 3),
                         f"{fmt(100 * a['nt_cv_rel'][0], 1)} ± {fmt(100 * a['nt_cv_rel'][1], 1)} %",
                         f"{fmt(100 * a['nt_58_71_rel'][0], 1)} ± {fmt(100 * a['nt_58_71_rel'][1], 1)} %",
                         f"{fmt(100 * a['nt_in_sample_rel'][0], 1)} %"])
    rows = []
    for fold in ctxs:
        for name in READOUT_SETS:
            a = RO["agg"][f"{fold}|{name}"]["lambda_sweep"]
            rows.append([LABEL[fold], name] + [f"{fmt(100 * a[str(l)]['nt_cv_rel'][0], 1)} / "
                                               f"{fmt(100 * a[str(l)]['nt_58_71_rel'][0], 1)}" for l in RIDGES])
    T["t4_nontest_readout_lambda"] = md_table(["NON-TEST fold (models)", "regressors"] +
                                              [f"λ/n = {l:g}: Δ% CV / Δ% 58+71" for l in RIDGES], rows)
    rows = []
    for fold in ctxs:
        for s in SEEDS:
            g = A["nontest"]["g_sat"][f"{fold}|{s}"]
            rows.append([LABEL[fold], s, " ".join(fmt(100 * x, 1) for x in g["share_abs_gt_0p95"]),
                         " ".join(fmt(x, 2) for x in g["g_min"]), " ".join(fmt(x, 2) for x in g["g_max"])])
    T["t3_nontest_g_sat"] = md_table(["NON-TEST fold (models)", "seed", "% samples |g_k| > 0.95, poles 1..8",
                                      "min g_k", "max g_k"], rows)
    rows = []
    for pool in POOLS:
        for fold in ctxs:
            b = A[pool]["bias_share"][fold]
            rows.append([PL[pool], LABEL[fold], b["n_sessions"], fmt_ms(*b["bias_share_of_mse_after_burn_in"]),
                         fmt_ms(*b["bias_share_of_mse_after_burn_in_cold"]), fmt(b["session_bias_sd"]),
                         " / ".join(fmt(b["corr_session_bias_with"][k]) for k in ("mean_coolant", "mean_ambient",
                                                                                  "mean_speed", "mean_pm"))])
    T["t4_bias_share"] = md_table(["pool", "fold (models)", "sessions", "per-session offset share of pm MSE > 20 min (lsq)",
                                   "same (cold)", "sd of session bias [K]",
                                   "r(session bias, mean coolant / ambient / speed / pm)"], rows)
    rows = []
    for tag, d in r1b["decomposition_lsq_vs_free"].items():
        for wn, _, _ in RESTART_WINDOWS:
            x = d[wn]
            rows.append([tag, d["n"], wn, fmt(x["mae"]), f"{fmt(x['bb_mae_lsq'])} / {fmt(x['bb_mae_free'])}",
                         f"{fmt(x['cbar_abs_lsq'])} / {fmt(x['cbar_abs_free'])}", fmt(x["spine_state_err"]),
                         fmt(x["cbar_diff"]), f"{fmt(x['spine_part_signed'])} / {fmt(x['cbar_part_signed'])}"])
    T["t1_restart_decomposition"] = md_table(["NON-TEST restarts (lsq)", "n", "window", "MAE full (lsq)",
                                              "backbone MAE lsq / free", "mean |cbar| lsq / free",
                                              "mean |y_bb,lsq − y_bb,free| (spine-state error)",
                                              "mean |cbar_lsq − cbar_free|",
                                              "signed spine / correction part of (lsq − free)"], rows)
    T["t4_nontest_readout"] = md_table(["NON-TEST fold (models)", "regressors (ridge)", "n",
                                        "base pm MSE > 20 min [K²]", "Δ MSE, 5-fold CV over non-test sessions",
                                        "Δ MSE on 58 + 71 (fit on the other 58)", "Δ MSE in-sample"], rows)
    rows = []
    for fold in ctxs:
        for name in READOUT_SETS:
            a = RO["agg"][f"{fold}|{name}"]
            rows.append([LABEL[fold], name, a["n_features"], fmt(a["test_base_mse"][0], 3),
                         f"{fmt(100 * a['test_rel'][0], 1)} ± {fmt(100 * a['test_rel'][1], 1)} %"])
    T["t4_test_readout"] = md_table(["TEST fold (models)", "regressors (fit on the 60 non-test sessions)", "n",
                                     "base test pm MSE > 20 min [K²]", "Δ test MSE"], rows)
    # item 5 (test)
    rows = []
    for fold, ctx in ctxs.items():
        for rule in MD_RULES:
            t = r5["table"].get(f"{fold}|{rule}")
            if not t:
                continue
            for pid in ctx.test_ids:
                cell = lambda k: fmt_ms(t[k]["per_session"][pid]["mean"], t[k]["per_session"][pid]["sd"])  # noqa: E731
                rows.append([LABEL[fold], RULE_LABEL[rule], pid, ctx.cls[pid], cell("mae"), cell("linf"),
                             cell("linf_robust_after_burn_in"), cell("max_under"), cell("bias")])
    T["t5_test_sessions"] = md_table(["TEST fold", "rule", "session", "class", "MAE", "raw max |e|",
                                      "robust max > 20 min", "max under-pred.", "bias"], rows)
    rows = []
    for fold in ctxs:
        for rule in MD_RULES:
            for part in ("raw", "after_burn_in"):
                sub = [w for w in r5["worst"] if w["fold"] == fold and w["rule"] == rule and w["part"] == part]
                if sub:
                    rows.append([LABEL[fold], RULE_LABEL[rule], part,
                                 "; ".join(f"s{w['seed']}: p{w['pid']} {fmt(w['value'])} K @ {fmt(w['t_h'], 2)} h "
                                           f"(e {fmt(w['e_at_t'], 1)}, {fmt(w['speed_rpm'], 0)} rpm, max60 "
                                           f"{fmt(w['max_speed_prev60min'], 0)}, {w['location']})" for w in sub)])
    T["t5_test_worst"] = md_table(["TEST fold", "rule", "worst", "per seed: session, value, time, error, speed, max speed "
                                                                 "in the prior 60 min, location"], rows)
    rows = []
    for w in ntw:
        c0, c1 = w["seed0_robust"], w["seed0_raw"]
        rows.append([w["pid"], w["start_class"], "yes" if w["held_out"] else "no (trained on)",
                     fmt_ms(w["robust_after_burn_in_mean"], w["robust_after_burn_in_sd"]), fmt(w["raw_linf_mean"]),
                     f"{fmt(c0['t_h'], 2)} h, {fmt(c0['speed_rpm'], 0)} rpm, max60 {fmt(c0['max_speed_prev60min'], 0)}, "
                     f"{c0['location']}", f"{fmt(c1['t_h'], 2)} h, {c1['location']}"])
    T["t5_nontest_worst"] = md_table(["NON-TEST session (fold-C models)", "class", "held out", "robust max > 20 min",
                                      "raw max |e|", "seed-0 robust worst: time, speed, context", "seed-0 raw worst"], rows)
    # item 6 per pool
    for pool in POOLS:
        rows = []
        for fold in ctxs:
            for rule in ("oracle", "cold"):
                a = A[pool]["hot"][f"{fold}|{rule}"]
                rows.append([LABEL[fold], RULE_LABEL[rule], fmt_sum(a["err_at_argmax_y"]),
                             f"{a['n_neg_err_at_argmax']}/{a['n_rows']}",
                             f"{fmt_sum(a['err_at_argmax_y_smooth1min'])} ({a['n_neg_err_at_argmax_smooth1min']}/{a['n_rows']} < 0)",
                             fmt_sum(a["mean_abs_err_top5pct_y"]),
                             fmt_sum(a["mean_signed_err_top5pct_y"]), fmt_sum(a["max_under_peaks"]),
                             fmt_ms(*a["slope_per_10k"]),
                             f"{fmt(a['bottom_decile_err'][0])} / {fmt(a['top_decile_err'][0])}"])
        T[f"t6_{pool}_hot"] = md_table([f"{PL[pool]} fold (models)", "rule", "signed e at argmax y", "e < 0 at argmax y",
                                        "signed e at the 1-min-mean peak", "|e| top-5 % y", "signed e top-5 % y", "max under-pred. in peak window",
                                        "slope of e vs y > 20 min [K per 10 K]", "mean e lowest / highest y decile"], rows)
    return T


# ----------------------------------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------------------------------
def style(ax) -> None:
    ax.grid(True, color=GRID, lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def fig_windows(ctxs, r1, A) -> None:
    rules = [("oracle", C1), ("cold", C2), ("oracle-run-steady", C3), ("oracle-f0", C4)]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
    panels = [(f, "test", r1["agg"]) for f in ctxs] + [("C", "nontest", A["nontest"]["windows"])]
    for ax, (fold, pool, agg) in zip(axes, panels):
        x = np.arange(len(WINDOWS))
        for k, (rule, col) in enumerate(rules):
            if f"{fold}|{rule}|{WINDOWS[0][0]}" not in agg:
                continue
            m = [agg[f"{fold}|{rule}|{w}"]["maxabs"]["fold_mean"] for w, _, _ in WINDOWS]
            sd = [agg[f"{fold}|{rule}|{w}"]["maxabs"]["fold_seed_sd"] for w, _, _ in WINDOWS]
            ax.errorbar(x + (k - 1.5) * 0.08, m, yerr=sd, color=col, lw=2, marker="o", ms=5, capsize=2,
                        label=RULE_LABEL[rule])
        ax.set_yscale("log")
        ax.set_xticks(x, [w[0] for w in WINDOWS])
        ax.set_title(f"{'TEST' if pool == 'test' else 'NON-TEST (60 sessions)'}, fold-{LABEL[fold]} models",
                     fontsize=9, color=INK)
        style(ax)
    axes[0].set_ylabel("max |e| pm over sessions [K]\n(mean ± sd over 3 seeds)", fontsize=9, color=INK)
    axes[-1].legend(frameon=False, fontsize=8, title="init rule", title_fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_startup_windows.png", dpi=150)
    plt.close(fig)


@torch.no_grad()
def fig_traces(ctxs) -> None:
    ctx = ctxs["C"]
    spec = [(71, 0, 3600, "NON-TEST 71 (held out), first 30 min"),
            (53, 0, 3600, "TEST 53 (warm start), first 30 min"),
            (20, int(2.5 * 7200), int(3.3 * 7200), "TEST 20, cool-down after high speed")]
    fig, axes = plt.subplots(2, 3, figsize=(15, 6), sharex="col")
    for col, (pid, lo, hi, title) in enumerate(spec):
        d = forward_aux(ctx.models[0], [ctx.inputs[pid]], "oracle-lsq")[pid]
        y = ctx.inputs[pid].y[:, 0]
        t = np.arange(len(y))[lo:hi] * TS / 60.0
        ax = axes[0, col]
        ax.plot(t, y[lo:hi], color=INK, lw=1.5, label="measured pm")
        ax.plot(t, d["yhat"][lo:hi, 0], color=C1, lw=1.5, label="full (lsq, C seed 0)")
        ax.plot(t, d["ylin"][lo:hi, 0], color=C2, lw=1.5, label="backbone only")
        ax.set_title(title, fontsize=9, color=INK)
        ax.set_ylabel("°C", fontsize=9)
        style(ax)
        ax2 = axes[1, col]
        ax2.plot(t, d["cbar"][lo:hi, 0], color=C3, lw=1.5, label="correction cbar_pm")
        ax2.plot(t, d["yhat"][lo:hi, 0] - y[lo:hi], color=C1, lw=1.5, label="error full")
        ax2.plot(t, d["ylin"][lo:hi, 0] - y[lo:hi], color=C2, lw=1.5, label="error backbone")
        ax2.axhline(SAT_K, color=INK2, lw=0.8, ls="--")
        ax2.axhline(-SAT_K, color=INK2, lw=0.8, ls="--")
        ax2.set_xlabel("time [min]", fontsize=9)
        ax2.set_ylabel("K", fontsize=9)
        style(ax2)
    axes[0, 0].legend(frameon=False, fontsize=8)
    axes[1, 0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_backbone_vs_full_traces.png", dpi=150)
    plt.close(fig)


def fig_op(ctxs, A) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, fold in zip(axes, ctxs):
        M = np.full((len(SPEED_BINS) - 1, len(CURRENT_BINS) - 1), np.nan)
        N = np.zeros_like(M)
        for a in range(M.shape[0]):
            for b in range(M.shape[1]):
                d = A["nontest"]["op_bins"][f"{fold}|{a}|{b}"]
                N[a, b] = d["sample_share"]
                if d["n_per_seed"] >= 120:
                    M[a, b] = d["cbar_pm_absmean"]
        im = ax.imshow(M.T, origin="lower", cmap="Blues", vmin=0, vmax=np.nanmax(M), aspect="auto")
        for a in range(M.shape[0]):
            for b in range(M.shape[1]):
                if N[a, b] > 0:
                    ax.text(a, b, f"{100 * N[a, b]:.1f}%", ha="center", va="center", fontsize=7,
                            color=INK if (np.isnan(M[a, b]) or M[a, b] < 0.6 * np.nanmax(M)) else "white")
        ax.set_xticks(range(M.shape[0]), [f"{SPEED_BINS[a]:.0f}–{SPEED_BINS[a + 1]:.0f}" for a in range(M.shape[0])],
                      fontsize=7, rotation=20)
        ax.set_yticks(range(M.shape[1]), [f"{CURRENT_BINS[b]:.0f}–{CURRENT_BINS[b + 1]:.0f}" for b in range(M.shape[1])],
                      fontsize=7)
        ax.set_xlabel("speed [rpm]", fontsize=8)
        ax.set_title(f"fold-{LABEL[fold]} models: mean |cbar_pm| [K]", fontsize=9, color=INK)
        fig.colorbar(im, ax=ax, fraction=0.046)
    axes[0].set_ylabel("current i_s [A]", fontsize=8)
    fig.suptitle("NON-TEST sessions (60), lsq init, 3 seeds; cell label = share of samples", fontsize=9, color=INK2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_correction_by_operating_point.png", dpi=150)
    plt.close(fig)


def fig_residues(ctxs, r3) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.4))
    vmax = max(np.abs(r3["per_model"][f"{f}|0"]["R"][0]).max() for f in ctxs)
    for ax, fold in zip(axes[:3], ctxs):
        R = r3["per_model"][f"{fold}|0"]["R"][0]
        im = ax.imshow(R, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_xticks(range(R.shape[1]), ["cu"] + [f"l{j + 1}" for j in range(1, R.shape[1])], fontsize=7)
        ax.set_yticks(range(R.shape[0]), [f"{t:.0f} s" for t in r3["per_model"][f"{fold}|0"]["tau0_s"]], fontsize=7)
        ax.set_title(f"R_pm,k,j fold {LABEL[fold]} seed 0 [K]", fontsize=9, color=INK)
        fig.colorbar(im, ax=ax, fraction=0.046)
    ax = axes[3]
    t = np.logspace(0, math.log10(4 * 3600), 400)
    cols = {"C": C1, "A_prime": C2, "B_prime": C3}
    for k, st in r3["per_model"].items():
        fold = k.split("|")[0]
        ax.plot(t / 60.0, step_response(st["R"][0, :, 0], st["tau0_s"], t), color=cols[fold], lw=1.5,
                label=LABEL[fold] if k.endswith("|0") else None)
    for s, st in r3["rpos"].items():
        ax.plot(t / 60.0, step_response(np.asarray(st["pm_copper_residues"]), np.asarray(st["tau0_s"]), t),
                color=INK2, lw=1.0, ls="--", label="C rpos (step 10)" if s == "0" else None)
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xscale("log")
    ax.set_xlabel("time after a unit copper-loss step [min]", fontsize=8)
    ax.set_ylabel("pm response [K]", fontsize=8)
    ax.set_title("copper → pm step response (nominal τ0)", fontsize=9, color=INK)
    ax.legend(frameon=False, fontsize=7)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_residues.png", dpi=150)
    plt.close(fig)


@torch.no_grad()
def fig_acf(ctxs, r3) -> None:
    """Residual ACF per output, NON-TEST sessions, fold-C models (mean over sessions x seeds)."""
    ctx = ctxs["C"]
    fig, ax = plt.subplots(1, 1, figsize=(6.5, 3.8))
    cols = dict(zip(OUT_NAMES, (C1, C2, C3, C4)))
    curves = {o: [] for o in OUT_NAMES}
    for s in SEEDS:
        ids = [p for p in ctx.nt_ids if ctx.inputs[p].length >= BURN + 2 * 7200]
        for i0 in range(0, len(ids), 8):
            fw = forward_aux(ctx.models[s], [ctx.inputs[p] for p in ids[i0:i0 + 8]], "oracle-lsq")
            for p in ids[i0:i0 + 8]:
                e = (fw[p]["yhat"] - ctx.inputs[p].y)[BURN:]
                for o_i, o in enumerate(OUT_NAMES):
                    curves[o].append(acf(e[:, o_i], 7200))
    for o in OUT_NAMES:
        m = np.mean(curves[o], axis=0)
        lag = np.arange(len(m)) * TS / 60.0
        ax.plot(lag[1:], m[1:], color=cols[o], lw=1.8, label=o)
    st = [r3["per_model"][f"C|{s}"] for s in SEEDS]
    lo = min(x["tau_bounds_min_s"].min() for x in st) / 60.0
    hi = max(x["tau_bounds_max_s"].max() for x in st) / 60.0
    ax.axvspan(lo, hi, color=GRID, alpha=0.6, lw=0)
    ax.axhline(1 / math.e, color=INK2, lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_xlabel("lag [min] (shaded: scheduling bounds τ0·2^±1 of the fold-C poles)", fontsize=8)
    ax.set_ylabel("residual ACF after 20 min", fontsize=8)
    ax.set_title(f"NON-TEST sessions ≥ 2 h 20 min (n = {len(curves['pm']) // 3}), fold-C models, 3 seeds",
                 fontsize=9, color=INK)
    ax.legend(frameon=False, fontsize=8)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_residual_acf.png", dpi=150)
    plt.close(fig)


def fig_restarts(r1b) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
    cols = {"lsq": C1, "cold": C2, "run-steady": C3, "free": C4}
    for ax, tag in zip(axes, ("all|session_starts", "all|mid_session", "all|warm", "all|hot_coolant")):
        x = np.arange(len(RESTART_WINDOWS))
        for k, rule in enumerate(("lsq", "cold", "run-steady", "free")):
            a = r1b["agg"].get(f"{tag}|{rule}")
            if not a:
                continue
            m = [a[w]["maxabs_median"] if w in a else np.nan for w, _, _ in RESTART_WINDOWS]
            ax.plot(x + (k - 1.5) * 0.06, m, color=cols[rule], lw=2, marker="o", ms=5, label=rule)
        ax.set_xticks(x, [w[0] for w in RESTART_WINDOWS])
        n = r1b["agg"].get(f"{tag}|lsq", {}).get("n", 0)
        ax.set_title(f"{tag.split('|')[1]} (n = {n})", fontsize=9, color=INK)
        ax.set_yscale("log")
        style(ax)
    axes[0].set_ylabel("median window max |e| pm [K]", fontsize=8)
    axes[-1].legend(frameon=False, fontsize=8)
    fig.suptitle("NON-TEST restart set of step 11 (58/71 probe × 3 fold-C seeds + CV pool × 5 CV models), recomputed",
                 fontsize=9, color=INK2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_restart_windows.png", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------
def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    log("loading folds and checkpoints")
    ctxC = FoldCtx("C")
    ctxs = {"C": ctxC, **{f: FoldCtx(f, ctxC.nt_ids) for f in FOLDS[1:]}}
    log(f"non-test pool: {len(ctxC.nt_ids)} sessions, {sum(ctxC.inputs[p].length for p in ctxC.nt_ids) * TS / 3600:.1f} h")
    log("1. start-up windows (test, stored predictions)")
    r1 = analysis1_windows_test(ctxs)
    r1["agg"] = window_agg(r1["rows"], list(ctxs), RULES)
    r1["claim_counts"] = claim_counts(r1["claim"], list(ctxs))
    log("1b. restart probe (recompute)")
    r1b = analysis1_restarts(ctxC)
    log(f"   {r1b['n_restarts']} restarts, repro vs step11_select: {r1b['repro_vs_step11_select']}")
    log("novelty references")
    nov = {f: novelty_cache(ctx) for f, ctx in ctxs.items()}
    log("session passes (items 1-nontest, 2, 3, 4, 6)")
    P = {}
    for fold, ctx in ctxs.items():
        for s in SEEDS:
            for pool in POOLS:
                P[(fold, s, pool)] = session_pass(ctx, s, pool, nov[fold])
            log(f"   {fold} s{s} done")
    A = aggregate_passes(ctxs, P)
    log(f"   forward repro max |diff| vs stored test preds: {A['test']['repro_max_abs_k']:.2e} K")
    log("readout test")
    RO = readout_eval(ctxs, P)
    log("3. residues")
    r3 = analysis3_residues(ctxs)
    for pool in POOLS:
        A[pool]["pm_vs_grid"] = pm_vs_grid(A[pool]["acf_rows"], r3)
    log("5. sessions")
    r5 = analysis5_sessions(ctxs)
    ntw = nontest_worst(ctxs, A["nontest"])
    log("tables and figures")
    tables = build_tables(ctxs, r1, r1b, A, RO, r3, r5, ntw)
    fig_windows(ctxs, r1, A)
    fig_traces(ctxs)
    fig_op(ctxs, A)
    fig_residues(ctxs, r3)
    fig_acf(ctxs, r3)
    fig_restarts(r1b)
    nt_sources = sorted({run_name(f, "oracle", s) for f in ctxs for s in SEEDS})
    out = {
        "step": 15, "git_head": "39e5e13", "date": time.strftime("%Y-%m-%d %H:%M %Z"),
        "settings": {"seeds": SEEDS, "windows_steps": WINDOWS, "burn_in_steps": BURN, "ts_s": TS,
                     "saturation_k": SAT_K, "r_max_k": R_MAX, "speed_bins_rpm": SPEED_BINS,
                     "current_bins_a": CURRENT_BINS, "tau_slow_s": TAU_SLOW, "tau_fast_s": TAU_FAST,
                     "readout_ridge": RIDGE, "readout_subsample": READOUT_SUB, "readout_cv_folds": N_CV,
                     "run_prefix": PREFIX, "sd": "population sd (ddof 0) over seeds 0-2",
                     "fold_stat": "fold mean of session MAE / fold max of session maxima, then mean ± sd over seeds; "
                                  "[min–max] = range of the per-session seed means"},
        "pools": {"nontest": {"sessions": ctxC.nt_ids, "hours": sum(ctxC.inputs[p].length for p in ctxC.nt_ids) * TS / 3600,
                              "start_classes": {c: [p for p in ctxC.nt_ids if ctxC.cls[p] == c]
                                                for c in ("warm", "near_coolant", "hot_coolant")},
                              "not_trained_on": {"C": list(NT_HELD), "A_prime": [58], "B_prime": [58]},
                              "source_runs": nt_sources},
                  "test": {f: ctxs[f].test_ids for f in ctxs}},
        "a1_test_windows": {k: v for k, v in r1.items() if k != "rows"},
        "a1_restarts": r1b,
        "pool_results": A,
        "a4_readout": RO,
        "a3_residues": r3, "a5_test_sessions": r5, "a5_nontest_worst": ntw,
        "tables_md": tables,
    }
    out["compute"] = {"wall_s": time.perf_counter() - T_WALL0, "cpu_s": time.process_time() - T_CPU0,
                      "torch_threads": torch.get_num_threads()}
    OUT_JSON.write_text(json.dumps(jsonable(out), indent=1) + "\n", encoding="utf-8")
    log(f"wrote {OUT_JSON} ({OUT_JSON.stat().st_size / 1e6:.1f} MB), figures in {FIG_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
