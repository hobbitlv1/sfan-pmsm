"""Step 15, track T3: saved-state recovery at key-off / key-on, evaluated on the bench standstills (evaluation only).

The product stores the SFAN state in non-volatile memory at key-off and, at key-on, advances it over the off-time in
closed form with idle inputs (``SFAN.hold_state``) before resuming. The public sessions have no key-off events, so the
37 standstills (|n| < 20 rpm and i_s < 3 A for >= 10 min, ``thermal.eval.saved_state``) stand in for them: key-off =
first standstill sample, key-on = last one; every restart policy is scored against the measured rotor temperature
after key-on. Models: the headline checkpoints (fold C ``sfan__v3-dense__C__oracle__dg-slew1__s{0,1,2}``; folds A'/B'
``sfan__v3d-v1__{A_prime,B_prime}__oracle__dg-slew1__s{0,1,2}`` -- the same sfan_v3d model and recipe, the
``v3-dense`` A'/B' folders do not exist, as in ``scripts/11_start_rule.py``); each model's continuous run starts the
session under the lsq oracle rule (the checkpoint's ``oracle`` protocol) and, separately, under the cold rule.

Policies per key-on event (the key-on state stands for the state after step k_on; the run resumes at k_on + 1):

* ``continuous``           the model ran through the standstill with the real inputs (reference);
* ``saved_{keyoff,keyon,interp}``  state at key-off, chained 30-s closed-form holds over the exact off-time with idle
                                   inputs and the boundary temperatures held at their key-off / key-on values or
                                   interpolated linearly (``interp`` = the reference saved variant, declared before
                                   any run: both endpoint temperatures are known at key-on);
* ``saved_interp_x0.5`` / ``_x2``  off-time mis-estimated (hold of 0.5 / 2 x N steps, interpolation over the believed
                                   duration), resume at the true key-on;
* ``corrupt_zero_s`` / ``corrupt_reset_b`` / ``corrupt_noise_s_d{0..4}``  corruption of the restored reference state
                                   at key-on (s <- 0; b <- T_b(key-on); s <- s U(0.8, 1.2), 5 seeded draws);
* ``stale10``              state saved 10 min before key-off, held over off-time + 10 min (interp);
* ``cold``                 every state at T_b(key-on) (the cold restart);
* ``oracle_lsq``           lsq oracle state from the measured temperatures at key-on (labelled benchmark, scale only).

Sweeps (the off-time dependence; [0, 20] min window only): ``sweepA`` -- same real key-on, the state saved Delta before
it (inside the standstill) and held Delta; ``sweepB`` -- the real key-off state held Delta to an artificial key-on at
k_off + Delta inside the standstill (the cold restart re-evaluated at the same instant). Sensitivity (fold C seed 0):
corrections ``'current'`` / ``'none'`` during the hold and ``'frozen'`` without 30-s re-freezing.

    python -I scripts/15_saved_state.py run          # compute -> reports/step15_saved_state.json (rows + summary)
    python -I scripts/15_saved_state.py summarize    # recompute the summary from the stored rows
    python -I scripts/15_saved_state.py report       # json -> reports/step15_saved_state.md + figures
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from thermal.data.features import physical_scaling_stats
from thermal.data.load import REPO_ROOT, load_config, load_profiles, resolve
from thermal.data.splits import load_splits
from thermal.eval import saved_state as ss
from thermal.eval.metrics import compute_spike_mask, median5
from thermal.train.fold_data import DeglitchSpec
from thermal.data.features import deglitch_profile

RUNS = REPO_ROOT / "reports" / "runs"
OUT_JSON = REPO_ROOT / "reports" / "step15_saved_state.json"
OUT_MD = REPO_ROOT / "reports" / "step15_saved_state.md"
FIG_DIR = REPO_ROOT / "reports" / "figures" / "step15_saved_state"

FOLDS = ("C", "A_prime", "B_prime")
LABEL = {"C": "C", "A_prime": "A'", "B_prime": "B'"}
SEEDS = (0, 1, 2)
HEADLINE = {"C": [f"sfan__v3-dense__C__oracle__dg-slew1__s{s}" for s in SEEDS],
            **{f: [f"sfan__v3d-v1__{f}__oracle__dg-slew1__s{s}" for s in SEEDS] for f in ("A_prime", "B_prime")}}
INITS = {"lsq": "oracle-lsq", "cold": "cold"}
DG = DeglitchSpec("slew", 5, 1.0)
THREADS = 4

REF_MODE = "interp"                      # declared reference saved variant
MIS_FACTORS = (0.5, 2.0)
NOISE_DRAWS = 5
NOISE_SEED = 15003
STALE_STEPS = int(round(ss.STALE_S / ss.TS_S))
SWEEP_MIN = (1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 45.0, 60.0, 90.0, 120.0)
SWEEP_WINDOWS = {"0-20": ss.WINDOWS_MIN["0-20"]}
SWEEP_MODES = ("interp", "keyon")       # saved variants of the sweeps: 'saved' (= interp, reference) and 'saved_keyon'
SWEEP_POLICY = {"interp": "saved", "keyon": "saved_keyon"}
HORIZON_20 = int(round(20 * 60 / ss.TS_S))
TS = ss.TS_S
SENS_RUN = ("C", 0)
SENS_VARIANTS = (("current", ss.REFRESH_STEPS), ("none", ss.REFRESH_STEPS), ("frozen", None))
OFF_BINS = ((10.0, 15.0), (15.0, 20.0), (20.0, 35.0), (35.0, 60.0), (60.0, 160.0))
WIN_SHARE = 0.9
PRIMARY_WINDOW = "0-20"


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def _r(x: float, nd: int = 4) -> float | None:
    return None if (x is None or not math.isfinite(float(x))) else round(float(x), nd)


def pack_metrics(m: Mapping[str, Any]) -> dict[str, Any]:
    """window_metrics -> compact {'e0': ., 'w': {window: [mae, max_abs, max_under, bias, n]}}."""
    return {"e0": _r(m["e0"]), "w": {w: [_r(v["mae"]), _r(v["max_abs"]), _r(v["max_under"]), _r(v["bias"]), v["n"]]
                                     for w, v in m.items() if w != "e0"}}


# ----------------------------------------------------------------------------------------------
# compute
# ----------------------------------------------------------------------------------------------
def load_model(primary: str):
    from thermal.train.sfan_runner import _load_base, base_spec_of

    run_dir = RUNS / primary
    if not (run_dir / "done.json").exists():
        raise FileNotFoundError(f"{primary}: not finished")
    model, _, _ = _load_base(run_dir)
    spec = base_spec_of(run_dir)
    if spec.dg != DG or spec.dataset != "measures_v2":
        raise ValueError(f"{primary}: de-glitch {spec.dg} / dataset {spec.dataset} differ from {DG}")
    if tuple(model.cfg.extra_phi_names):
        raise ValueError(f"{primary}: S1 models are out of scope")
    return model.float().eval(), spec


def fold_roles() -> dict[str, dict[str, tuple[int, ...]]]:
    proc = resolve(load_config()["paths"]["processed_dir"])
    folds, _ = load_splits(proc / "splits.json")
    return {f: {k: tuple(getattr(folds[f], k)) for k in ("train", "val", "hpo", "test")} for f in FOLDS}


def role_of(roles: Mapping[str, Sequence[int]], pid: int) -> str:
    for k in ("test", "val", "hpo", "train"):
        if pid in roles[k]:
            return k
    return "unused"


class Session:
    """Inputs, label helpers and standstills of one profile."""

    def __init__(self, pid: int, raw: np.ndarray, segs: Sequence[ss.Standstill], stats) -> None:
        from thermal.train.sfan_runner import prepare_with_sensors

        self.pid = pid
        self.inp = prepare_with_sensors(raw, pid, stats)
        self.segs = list(segs)
        ypm = self.inp.y[:, 0].astype(np.float64)
        self.ypm, self.med, self.spike = ypm, median5(ypm), compute_spike_mask(ypm)
        phi, tc, ta = ss.inputs_tensors(self.inp)
        self.phi, self.tc, self.ta = phi, tc, ta

    def metrics(self, yhat_pm: np.ndarray, k: int, windows=ss.WINDOWS_MIN) -> dict[str, Any]:
        n = yhat_pm.shape[0]
        sl = slice(k, k + n)
        return pack_metrics(ss.window_metrics(yhat_pm, self.ypm[sl], self.med[sl], self.spike[sl], ss.TS_S, windows))

    def temps(self, k: int) -> tuple[float, float]:
        return float(self.inp.temps[k, 0]), float(self.inp.temps[k, 1])


@torch.no_grad()
def keyon_states(model, sess: Session, k: int) -> dict[str, Any]:
    """cold and oracle-lsq states at the key-on sample k."""
    phi, tc, ta = sess.phi[:, k], sess.tc[:, k], sess.ta[:, k]
    y0 = torch.as_tensor(sess.inp.y[k], dtype=torch.float32)[None]
    return {"cold": model.init_state(phi, tc, ta, "cold"),
            "oracle_lsq": model.init_state(phi, tc, ta, "oracle-lsq", y0=y0)}


@torch.no_grad()
def eval_main(model, sess: Session, seg: ss.Standstill, out, y_cont: np.ndarray, stats, sens: bool) -> dict[str, Any]:
    """Every policy of one real key-on event -> {policy: packed metrics}."""
    k_off, k_on, N = seg.k_off, seg.k_on, seg.off_steps
    tc_off, ta_off = sess.temps(k_off)
    tc_on, ta_on = sess.temps(k_on)
    x_off = ss.state_at(model, out, sess.tc, sess.ta, k_off)
    lanes: dict[str, Any] = {}
    for mode in ss.BOUNDARY_MODES:
        lanes[f"saved_{mode}"] = ss.hold_idle(model, x_off, stats, N, tc_off, ta_off, tc_on, ta_on, mode)
    ref = lanes[f"saved_{REF_MODE}"]
    for f in MIS_FACTORS:
        lanes[f"saved_{REF_MODE}_x{f:g}"] = ss.hold_idle(model, x_off, stats, int(round(f * N)), tc_off, ta_off, tc_on,
                                                         ta_on, REF_MODE)
    tb_on = model.dyn.boundary(sess.tc[:, k_on], sess.ta[:, k_on])
    lanes["corrupt_zero_s"] = ss.corrupt_state(ref, "zero_s")
    lanes["corrupt_reset_b"] = ss.corrupt_state(ref, "reset_b", tb_on=tb_on)
    for d in range(NOISE_DRAWS):
        rng = np.random.default_rng([NOISE_SEED, seg.pid, seg.k_off, d])
        lanes[f"corrupt_noise_s_d{d}"] = ss.corrupt_state(ref, "noise_s", rng=rng)
    k_st = k_off - STALE_STEPS
    if k_st >= 0:
        tc_st, ta_st = sess.temps(k_st)
        x_st = ss.state_at(model, out, sess.tc, sess.ta, k_st)
        lanes["stale10"] = ss.hold_idle(model, x_st, stats, N + STALE_STEPS, tc_st, ta_st, tc_on, ta_on, REF_MODE)
    if sens:
        for corr, refresh in SENS_VARIANTS:
            tag = corr if refresh is not None else "frozen1"
            for mode in ss.BOUNDARY_MODES:
                lanes[f"sens_{tag}_{mode}"] = ss.hold_idle(model, x_off, stats, N, tc_off, ta_off, tc_on, ta_on, mode,
                                                           refresh_steps=refresh, correction=corr)
    lanes.update(keyon_states(model, sess, k_on))
    Y = ss.resume(model, sess.inp, k_on, list(lanes.values()))
    res = {"continuous": sess.metrics(y_cont[k_on:, 0], k_on)}
    for i, name in enumerate(lanes):
        res[name] = sess.metrics(Y[i, :, 0], k_on)
    return res


@torch.no_grad()
def eval_sweeps(model, sess: Session, seg: ss.Standstill, out, y_cont: np.ndarray, stats) -> list[dict[str, Any]]:
    """Sweep A (fixed real key-on) and sweep B (fixed real key-off) -> rows."""
    rows = []
    k_off, k_on, N = seg.k_off, seg.k_on, seg.off_steps
    grid = [d for d in SWEEP_MIN if int(round(d * 60 / ss.TS_S)) < N]
    # sweep A: needs data after the real key-on
    if seg.post_steps > 0 and grid:
        tc_on, ta_on = sess.temps(k_on)
        lanes = []
        for d in grid:
            n = int(round(d * 60 / ss.TS_S))
            ks = k_on - n
            x = ss.state_at(model, out, sess.tc, sess.ta, ks)
            for mode in SWEEP_MODES:
                lanes.append(ss.hold_idle(model, x, stats, n, *sess.temps(ks), tc_on, ta_on, mode))
        ko = keyon_states(model, sess, k_on)
        Y = ss.resume(model, sess.inp, k_on, lanes + [ko["cold"]], HORIZON_20)
        cold_m = sess.metrics(Y[-1, :, 0], k_on, SWEEP_WINDOWS)
        cont_m = sess.metrics(y_cont[k_on:k_on + Y.shape[1], 0], k_on, SWEEP_WINDOWS)
        nm = len(SWEEP_MODES)
        for i, d in enumerate(grid):
            r = {"kind": "sweepA", "delta_min": d, "cold": cold_m, "continuous": cont_m}
            for j, mode in enumerate(SWEEP_MODES):
                r[SWEEP_POLICY[mode]] = sess.metrics(Y[nm * i + j, :, 0], k_on, SWEEP_WINDOWS)
            rows.append(r)
    # sweep B: artificial key-on inside the standstill
    x_off = ss.state_at(model, out, sess.tc, sess.ta, k_off)
    tc_off, ta_off = sess.temps(k_off)
    for d in grid:
        n = int(round(d * 60 / ss.TS_S))
        kk = k_off + n
        held = [ss.hold_idle(model, x_off, stats, n, tc_off, ta_off, *sess.temps(kk), mode) for mode in SWEEP_MODES]
        ko = keyon_states(model, sess, kk)
        Y = ss.resume(model, sess.inp, kk, held + [ko["cold"]], HORIZON_20)
        r = {"kind": "sweepB", "delta_min": d, "cold": sess.metrics(Y[-1, :, 0], kk, SWEEP_WINDOWS),
             "continuous": sess.metrics(y_cont[kk:kk + Y.shape[1], 0], kk, SWEEP_WINDOWS)}
        for j, mode in enumerate(SWEEP_MODES):
            r[SWEEP_POLICY[mode]] = sess.metrics(Y[j, :, 0], kk, SWEEP_WINDOWS)
        rows.append(r)
    return rows


def cmd_run(args) -> int:
    t_all = time.perf_counter()
    torch.set_num_threads(THREADS)
    timing: dict[str, float] = {}
    t = time.perf_counter()
    profiles = load_profiles()
    segs = ss.profile_standstills(profiles)
    pids = sorted({s.pid for s in segs})
    log(f"{len(segs)} standstills in {len(pids)} sessions: {pids}")
    stats = physical_scaling_stats()
    sessions = {}
    for pid in pids:
        raw = deglitch_profile(profiles[pid], DG.mode, DG.max_step_k, DG.window)
        sessions[pid] = Session(pid, raw, [s for s in segs if s.pid == pid], stats)
    roles = fold_roles()
    timing["data_s"] = time.perf_counter() - t
    rows: list[dict[str, Any]] = []
    runs = [(f, s) for f in FOLDS for s in SEEDS]
    if args.quick:
        runs = runs[:1]
    for fold, seed in runs:
        t = time.perf_counter()
        primary = HEADLINE[fold][seed]
        model, _ = load_model(primary)
        sens = (fold, seed) == SENS_RUN
        for init_tag, init in INITS.items():
            for pid in (pids if not args.quick else pids[:3]):
                sess = sessions[pid]
                out = ss.continuous_run(model, sess.inp, init)
                y_cont = out.y[0].double().numpy()
                for seg in sess.segs:
                    base = {"fold": fold, "seed": seed, "init": init_tag, "seg": seg.name, "pid": pid,
                            "role": role_of(roles[fold], pid), "off_min": round(seg.off_min, 4)}
                    res = eval_main(model, sess, seg, out, y_cont, stats, sens)
                    for pol, m in res.items():
                        rows.append({**base, "kind": "main", "policy": pol, **m})
                    if not args.no_sweeps:
                        for r in eval_sweeps(model, sess, seg, out, y_cont, stats):
                            for pol in ("saved", "saved_keyon", "cold", "continuous"):
                                rows.append({**base, "kind": r["kind"], "delta_min": r["delta_min"], "policy": pol,
                                             **r[pol]})
        timing[primary] = time.perf_counter() - t
        log(f"{primary}: {timing[primary]:.1f} s ({len(rows)} rows)")
    timing["total_s"] = time.perf_counter() - t_all
    doc = {"meta": meta_block(segs, roles, timing, args), "segments": [s.as_dict() for s in segs], "rows": rows}
    t = time.perf_counter()
    doc["summary"] = summarize(doc)
    timing["summary_s"] = time.perf_counter() - t
    out_path = Path(args.out) if args.out else OUT_JSON
    out_path.write_text(json.dumps(doc, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    log(f"wrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB) in {timing['total_s']:.0f} s")
    return 0


def meta_block(segs, roles, timing, args) -> dict[str, Any]:
    return {
        "created": time.strftime("%Y-%m-%d %H:%M %Z"), "python": sys.version.split()[0], "torch": torch.__version__,
        "machine": platform.machine(), "threads": THREADS, "quick": bool(args.quick),
        "checkpoints": HEADLINE, "inits": INITS, "deglitch": DG.as_dict(),
        "standstill": {"speed_thr_rpm": ss.STANDSTILL_SPEED_RPM, "current_thr_a": ss.STANDSTILL_CURRENT_A,
                       "min_s": ss.STANDSTILL_MIN_S, "n_segments": len(segs),
                       "n_sessions": len({s.pid for s in segs}),
                       "n_with_post": sum(1 for s in segs if s.post_steps > 0)},
        "hold": {"refresh_steps": ss.REFRESH_STEPS, "correction": "frozen", "reference_mode": REF_MODE,
                 "zero_columns": list(ss.ZERO_COLUMNS), "mis_factors": list(MIS_FACTORS),
                 "noise_range": list(ss.NOISE_RANGE), "noise_draws": NOISE_DRAWS, "noise_seed": NOISE_SEED,
                 "stale_steps": STALE_STEPS},
        "windows_min": {k: [a, (None if math.isinf(b) else b)] for k, (a, b) in ss.WINDOWS_MIN.items()},
        "metrics": list(ss.METRICS) + ["n"], "sweep_min": list(SWEEP_MIN),
        "sensitivity_run": HEADLINE[SENS_RUN[0]][SENS_RUN[1]],
        "test_sessions": {f: list(roles[f]["test"]) for f in FOLDS}, "timing_s": timing,
    }


# ----------------------------------------------------------------------------------------------
# summary (every number of the report comes from here)
# ----------------------------------------------------------------------------------------------
MI = {m: i for i, m in enumerate(ss.METRICS)}


def metric_of(row: Mapping[str, Any], window: str, metric: str) -> float:
    if window == "keyon":
        e0 = row.get("e0")
        if e0 is None:
            return float("nan")
        return abs(e0) if metric in ("mae", "max_abs") else (-e0 if metric == "max_under" else e0)
    v = row["w"].get(window)
    if v is None or v[4] == 0 or v[MI[metric]] is None:
        return float("nan")
    return float(v[MI[metric]])


def _mean(x: Sequence[float]) -> float:
    a = np.asarray([v for v in x if math.isfinite(v)], dtype=np.float64)
    return float(a.mean()) if a.size else float("nan")


def _stat(per_seed: Sequence[float], per_seg: Sequence[float], n_events: int) -> dict[str, Any]:
    a = np.asarray([v for v in per_seed if math.isfinite(v)])
    b = np.asarray([v for v in per_seg if math.isfinite(v)])
    return {"mean": _r(a.mean()) if a.size else None, "sd": _r(a.std(ddof=1)) if a.size > 1 else None,
            "seg_min": _r(b.min()) if b.size else None, "seg_med": _r(np.median(b)) if b.size else None,
            "seg_max": _r(b.max()) if b.size else None, "n_events": int(n_events), "n_seg": int(b.size)}


def group_of(row: Mapping[str, Any]) -> str:
    return "test" if row["role"] == "test" else "trainval"


def index_main(rows: Sequence[Mapping[str, Any]]) -> dict[tuple, Mapping[str, Any]]:
    """(init, policy, fold, seed, seg) -> row of the main evaluation."""
    return {(r["init"], r["policy"], r["fold"], r["seed"], r["seg"]): r for r in rows if r["kind"] == "main"}


def noise_mean_row(idx, init, fold, seed, seg) -> dict[str, Any] | None:
    """Pseudo-row 'corrupt_noise_s' = mean over the draws (worst draw: 'corrupt_noise_s_worst', by [0, 20] max)."""
    draws = [idx.get((init, f"corrupt_noise_s_d{d}", fold, seed, seg)) for d in range(NOISE_DRAWS)]
    if any(d is None for d in draws):
        return None
    w = {}
    for win in draws[0]["w"]:
        vals = [d["w"][win] for d in draws]
        w[win] = [(_mean([v[j] for v in vals if v[j] is not None]) if vals[0][j] is not None else None) for j in range(4)]
        w[win].append(vals[0][4])
    return {**draws[0], "policy": "corrupt_noise_s", "e0": _mean([d["e0"] for d in draws]), "w": w}


def with_pseudo(rows: Sequence[Mapping[str, Any]]) -> dict[tuple, Mapping[str, Any]]:
    idx = index_main(rows)
    keys = {(k[0], k[2], k[3], k[4]) for k in idx}
    for init, fold, seed, seg in keys:
        nm = noise_mean_row(idx, init, fold, seed, seg)
        if nm is not None:
            idx[(init, "corrupt_noise_s", fold, seed, seg)] = nm
            draws = [idx[(init, f"corrupt_noise_s_d{d}", fold, seed, seg)] for d in range(NOISE_DRAWS)]
            worst = max(draws, key=lambda r: (metric_of(r, PRIMARY_WINDOW, "max_abs")
                                              if math.isfinite(metric_of(r, PRIMARY_WINDOW, "max_abs")) else -1.0))
            idx[(init, "corrupt_noise_s_worst", fold, seed, seg)] = {**worst, "policy": "corrupt_noise_s_worst"}
    return idx


def aggregate(idx, init: str, policy: str, window: str, metric: str, group: str, segs_post: set[str],
              diff_to: str | None = None) -> dict[str, Any]:
    """Seed mean +- sd of the event mean (events of ``group``) and the spread across events (seed means)."""
    per_seed, per_event = [], {}
    n_events = 0
    for seed in SEEDS:
        vals = []
        for (i, p, fold, s, seg), r in idx.items():
            if i != init or p != policy or s != seed or group_of(r) != group:
                continue
            if window != "keyon" and seg not in segs_post:
                continue
            v = metric_of(r, window, metric)
            if diff_to is not None:
                r2 = idx.get((init, diff_to, fold, seed, seg))
                v = v - metric_of(r2, window, metric) if r2 is not None else float("nan")
            if math.isfinite(v):
                vals.append(v)
                per_event.setdefault((fold, seg) if group == "test" else seg, []).append(v)
        per_seed.append(_mean(vals))
        n_events = max(n_events, len(vals))
    return _stat(per_seed, [_mean(v) for v in per_event.values()], n_events)


MAIN_POLICIES = ("continuous", "saved_keyoff", "saved_keyon", "saved_interp", "saved_interp_x0.5", "saved_interp_x2",
                 "corrupt_zero_s", "corrupt_reset_b", "corrupt_noise_s", "corrupt_noise_s_worst", "stale10", "cold",
                 "oracle_lsq")
SENS_POLICIES = tuple(f"sens_{t}_{m}" for t in ("current", "none", "frozen1") for m in ss.BOUNDARY_MODES)
WINDOWS_ALL = ("keyon", "0-1", "1-5", "5-20", "0-20", "20-end", "0-end")


def test_events(idx, init: str, policies: Sequence[str], windows: Sequence[str], metrics: Sequence[str]
                ) -> list[dict[str, Any]]:
    out = []
    evs = sorted({(k[2], k[4]) for k, r in idx.items() if k[0] == init and r["role"] == "test"},
                 key=lambda x: (FOLDS.index(x[0]), int(x[1].split("@")[0]), int(x[1].split("@")[1])))
    for fold, seg in evs:
        row = {"fold": fold, "seg": seg}
        for p in policies:
            for w in windows:
                for m in metrics:
                    v = [metric_of(idx[(init, p, fold, s, seg)], w, m) for s in SEEDS if (init, p, fold, s, seg) in idx]
                    v = [x for x in v if math.isfinite(x)]
                    row[f"{p}|{w}|{m}"] = [_r(np.mean(v)) if v else None, _r(np.std(v, ddof=1)) if len(v) > 1 else None]
        out.append(row)
    return out


def win_events(idx, init: str, policy: str, window: str = PRIMARY_WINDOW, metric: str = "max_abs",
               segs_post: set[str] | None = None, group: str | None = None) -> list[dict[str, Any]]:
    """One row per (fold, seed, seg) event: off-time, saved - cold, win (saved strictly better)."""
    out = []
    for (i, p, fold, seed, seg), r in idx.items():
        if i != init or p != policy or (segs_post is not None and seg not in segs_post):
            continue
        if group is not None and group_of(r) != group:
            continue
        c = idx.get((init, "cold", fold, seed, seg))
        a, b = metric_of(r, window, metric), metric_of(c, window, metric)
        if math.isfinite(a) and math.isfinite(b):
            out.append({"fold": fold, "seed": seed, "seg": seg, "off_min": r["off_min"], "role": r["role"],
                        "diff": a - b, "win": bool(a < b)})
    return out


def win_summary(ev: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    dm = ss.delta_max_cumulative([e["off_min"] for e in ev], [e["win"] for e in ev], WIN_SHARE)
    bins = []
    for lo, hi in OFF_BINS:
        sel = [e for e in ev if lo <= e["off_min"] < hi]
        bins.append({"lo": lo, "hi": hi, "n": len(sel), "n_seg": len({e["seg"] for e in sel}),
                     "share": _r(np.mean([e["win"] for e in sel])) if sel else None,
                     "median_diff": _r(np.median([e["diff"] for e in sel])) if sel else None})
    per_seg: dict[str, list] = {}
    for e in ev:
        per_seg.setdefault(e["seg"], []).append(e)
    segs = [{"seg": s, "off_min": v[0]["off_min"], "n": len(v), "share": _r(np.mean([e["win"] for e in v])),
             "mean_diff": _r(np.mean([e["diff"] for e in v]))} for s, v in sorted(per_seg.items(),
                                                                                key=lambda kv: kv[1][0]["off_min"])]
    losses = [s for s in segs if s["share"] is not None and s["share"] < 0.5]
    return {"n": len(ev), "share_all": _r(dm["share_all"]), "delta_max_min": dm["delta_max_min"],
            "curve": [[d, n, _r(s)] for d, n, s in dm["curve"]], "bins": bins, "per_seg": segs,
            "segments_lost_by_majority": [s["seg"] for s in losses],
            "shortest_off_lost_min": min((s["off_min"] for s in losses), default=None)}


def sweep_summary(rows: Sequence[Mapping[str, Any]], kind: str, init: str, metric: str = "max_abs",
                  policy: str = "saved") -> dict[str, Any]:
    by: dict[tuple, dict[str, Mapping]] = {}
    for r in rows:
        if r["kind"] != kind or r["init"] != init:
            continue
        by.setdefault((r["fold"], r["seed"], r["seg"], r["delta_min"]), {})[r["policy"]] = r
    grid = []
    for d in SWEEP_MIN:
        ev = []
        for (fold, seed, seg, dd), p in by.items():
            if dd != d or policy not in p or "cold" not in p:
                continue
            a, b = metric_of(p[policy], PRIMARY_WINDOW, metric), metric_of(p["cold"], PRIMARY_WINDOW, metric)
            c = metric_of(p["continuous"], PRIMARY_WINDOW, metric)
            if math.isfinite(a) and math.isfinite(b):
                ev.append((a, b, c, seg, p[policy]["role"]))
        grid.append({"delta_min": d, "n": len(ev), "n_seg": len({e[3] for e in ev}),
                     "share": _r(np.mean([e[0] < e[1] for e in ev])) if ev else None,
                     "saved_mean": _r(np.mean([e[0] for e in ev])) if ev else None,
                     "cold_mean": _r(np.mean([e[1] for e in ev])) if ev else None,
                     "cont_mean": _r(np.nanmean([e[2] for e in ev])) if ev else None,
                     "median_diff": _r(np.median([e[0] - e[1] for e in ev])) if ev else None,
                     "share_test": (_r(np.mean([e[0] < e[1] for e in ev if e[4] == "test"]))
                                    if any(e[4] == "test" for e in ev) else None)})
    dmax = ss.delta_max_monotone([g["delta_min"] for g in grid],
                                 [g["share"] if g["share"] is not None else float("nan") for g in grid], WIN_SHARE)
    return {"grid": grid, "delta_max_min": dmax}


def summarize(doc: Mapping[str, Any]) -> dict[str, Any]:
    rows = doc["rows"]
    idx = with_pseudo(rows)
    segs_post = {s["name"] for s in doc["segments"] if s["post_min"] > 0}
    have_sens = any(k[1].startswith("sens_") for k in idx)
    S: dict[str, Any] = {"segs_post": sorted(segs_post), "windows": list(WINDOWS_ALL), "policies": list(MAIN_POLICIES)}
    S["table"] = {}
    for init in INITS:
        S["table"][init] = {}
        for group in ("trainval", "test"):
            S["table"][init][group] = {p: {w: {m: aggregate(idx, init, p, w, m, group, segs_post) for m in ss.METRICS}
                                           for w in WINDOWS_ALL} for p in MAIN_POLICIES}
    # paired differences to cold, to the reference saved state and to the continuous run ([0, 20] and key-on)
    S["diff"] = {}
    pairs = [(p, "cold") for p in MAIN_POLICIES if p != "cold"] + \
            [(p, f"saved_{REF_MODE}") for p in MAIN_POLICIES if p != f"saved_{REF_MODE}"] + \
            [(p, "continuous") for p in MAIN_POLICIES if p != "continuous"]
    for init in INITS:
        S["diff"][init] = {}
        for group in ("trainval", "test"):
            S["diff"][init][group] = {f"{a}-{b}": {w: {m: aggregate(idx, init, a, w, m, group, segs_post, diff_to=b)
                                                       for m in ("mae", "max_abs", "bias")}
                                                   for w in ("keyon", "0-1", "1-5", "5-20", "0-20", "20-end")}
                                      for a, b in pairs}
    S["test_events"] = {init: test_events(idx, init, ("continuous", "saved_keyoff", "saved_keyon", "saved_interp",
                                                       "cold", "oracle_lsq"),
                                          ("keyon", "0-1", "1-5", "5-20", "0-20"), ("max_abs", "mae", "bias"))
                        for init in INITS}
    # Delta_max on the real events (all, trainval, test) for the three boundary variants
    S["win"] = {}
    for init in INITS:
        S["win"][init] = {}
        for p in ("saved_interp", "saved_keyon", "saved_keyoff", "continuous", "stale10", "saved_interp_x0.5",
                  "saved_interp_x2", "corrupt_zero_s", "corrupt_reset_b", "corrupt_noise_s",
                  "corrupt_noise_s_worst"):
            S["win"][init][p] = {"max_abs": win_summary(win_events(idx, init, p, segs_post=segs_post)),
                                 "mae": win_summary(win_events(idx, init, p, metric="mae", segs_post=segs_post)),
                                 "test_max_abs": win_summary(win_events(idx, init, p, segs_post=segs_post,
                                                                        group="test"))}
    S["win_events"] = {init: {p: win_events(idx, init, p, segs_post=segs_post) for p in ("saved_interp", "saved_keyon")}
                       for init in INITS}
    S["sweeps"] = {kind: {init: {pol: {m: sweep_summary(rows, kind, init, m, pol) for m in ("max_abs", "mae")}
                                 for pol in SWEEP_POLICY.values()} for init in INITS} for kind in ("sweepA", "sweepB")}
    # boundary assumption: which is best, by how much (paired, [0, 20] max and MAE, key-on error)
    S["boundary"] = {}
    for init in INITS:
        S["boundary"][init] = {}
        for group in ("trainval", "test"):
            S["boundary"][init][group] = {
                f"{a}-{b}": {w: {m: aggregate(idx, init, f"saved_{a}", w, m, group, segs_post, diff_to=f"saved_{b}")
                                 for m in ("mae", "max_abs")} for w in ("keyon", "0-1", "0-20")}
                for a, b in (("keyoff", "interp"), ("keyon", "interp"), ("keyoff", "keyon"))}
            best = {}
            for w in ("keyon", "0-20"):
                for m in ("mae", "max_abs"):
                    means = {mode: S["table"][init][group][f"saved_{mode}"][w][m]["mean"] for mode in ss.BOUNDARY_MODES}
                    fin = {k: v for k, v in means.items() if v is not None}
                    best[f"{w}|{m}"] = min(fin, key=fin.get) if fin else None
            S["boundary"][init][group]["best"] = best
    # events where the reference saved state is far from the continuous run (lsq start, seed and fold mean)
    tail = []
    for sg in doc["segments"]:
        if sg["name"] not in segs_post:
            continue
        v = {p: _mean([metric_of(r, PRIMARY_WINDOW, "max_abs") for k, r in idx.items()
                       if k[0] == "lsq" and k[1] == p and k[4] == sg["name"]])
             for p in ("saved_interp", "saved_keyon", "continuous", "cold")}
        tail.append({"seg": sg["name"], "off_min": sg["off_min"], **{p: _r(x) for p, x in v.items()}})
    S["event_means"] = sorted(tail, key=lambda t: -(t["saved_interp"] - t["continuous"]))
    S["init_effect_max_k"] = _r(max(abs((S["table"]["cold"][g][p]["0-20"]["max_abs"]["mean"] or 0.0)
                                        - (S["table"]["lsq"][g][p]["0-20"]["max_abs"]["mean"] or 0.0))
                                    for g in ("trainval", "test") for p in MAIN_POLICIES))
    # coolant swing during the standstills (bench loop changes); ambient weight of T_b per checkpoint
    S["coolant_swing"] = coolant_swings(doc)
    S["ambient_weight"] = {HEADLINE[f][sd]: _r(float(torch.sigmoid(load_model(HEADLINE[f][sd])[0].dyn.eta)), 4)
                           for f in FOLDS for sd in SEEDS if (RUNS / HEADLINE[f][sd] / "model.pt").exists()}
    if have_sens:
        sf, sseed = SENS_RUN
        S["sensitivity"] = {}
        for init in INITS:
            sub = {k: r for k, r in idx.items() if k[2] == sf and k[3] == sseed}
            S["sensitivity"][init] = {}
            for p in SENS_POLICIES + ("saved_keyoff", "saved_keyon", "saved_interp", "cold", "continuous"):
                S["sensitivity"][init][p] = {}
                for w in ("keyon", "0-1", "0-20"):
                    for m in ("mae", "max_abs"):
                        v = [metric_of(r, w, m) for k, r in sub.items() if k[0] == init and k[1] == p
                             and (w == "keyon" or k[4] in segs_post)]
                        v = [x for x in v if math.isfinite(x)]
                        S["sensitivity"][init][p][f"{w}|{m}"] = [_r(np.mean(v)) if v else None, len(v)]
    return S


def coolant_swings(doc) -> list[dict[str, Any]]:
    profiles = load_profiles()
    out = []
    from thermal.data.load import COLUMNS
    c = {n: i for i, n in enumerate(COLUMNS)}
    for s in doc["segments"]:
        a = deglitch_profile(profiles[s["pid"]], DG.mode, DG.max_step_k, DG.window)
        tc = a[s["k_off"]:s["k_on"] + 1, c["coolant"]].astype(np.float64)
        lin = np.linspace(tc[0], tc[-1], tc.shape[0])
        out.append({"seg": s["name"], "tc_off": _r(tc[0], 2), "tc_on": _r(tc[-1], 2), "tc_min": _r(tc.min(), 2),
                    "tc_max": _r(tc.max(), 2), "max_dev_from_linear": _r(np.abs(tc - lin).max(), 2),
                    "pm_off": _r(float(a[s["k_off"], c["pm"]]), 2), "pm_on": _r(float(a[s["k_on"], c["pm"]]), 2)})
    return out


def cmd_summarize(args) -> int:
    doc = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    doc["summary"] = summarize(doc)
    OUT_JSON.write_text(json.dumps(doc, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    log(f"summary rewritten in {OUT_JSON}")
    return 0


def cmd_report(args) -> int:
    doc = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    figures = make_figures(doc)
    OUT_MD.write_text(render(doc, figures), encoding="utf-8")
    log(f"wrote {OUT_MD}")
    return 0


# figure colours: reference categorical slots 1-3 (dataviz skill palette) + neutral greys for references
COL = {"saved": "#2a78d6", "saved_keyon": "#eb6834", "saved_keyoff": "#1baf7a", "cold": "#52514e",
       "continuous": "#0b0b0b", "truth": "#a8a7a2", "oracle_lsq": "#8a8984"}
EXAMPLE = ("C", 0, "60@5450")            # fold, seed, event of the trajectory figure (a test event of fold C)


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6, "legend.frameon": False})
    return plt


def fig_offtime(doc, path: Path) -> None:
    plt = _plt()
    S = doc["summary"]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4), sharey=True)
    for ax, pol, title in zip(axes, ("saved_interp", "saved_keyon"),
                              ("saved, boundary interpolated (reference)", "saved, boundary at key-on values")):
        per = S["win"]["lsq"][pol]["max_abs"]
        ev = [e for e in S["win_events"]["lsq"][pol]]
        for grp, colr, lab in (("trainval", COL["saved"], "train/val session"), ("test", COL["saved_keyon"],
                                                                                 "test session of the model")):
            x = [e["off_min"] for e in ev if (e["role"] == "test") == (grp == "test")]
            y = [e["diff"] for e in ev if (e["role"] == "test") == (grp == "test")]
            ax.scatter(x, y, s=16, color=colr, alpha=0.75, linewidths=0, label=lab)
        ax.axhline(0.0, color="#52514e", lw=1.0)
        ax.set_xscale("log")
        ax.set_xticks([10, 15, 20, 30, 45, 60, 90, 120])
        ax.set_xticklabels(["10", "15", "20", "30", "45", "60", "90", "120"])
        ax.set_xlabel("off-time (min)")
        ax.set_title(f"{title}\nbeats cold in {per['share_all'] * 100:.1f} % of {per['n']} (model, event) pairs",
                     fontsize=9)
    axes[0].set_ylabel("[0, 20] min max |e|: saved - cold (K)")
    axes[0].legend(loc="lower left")
    fig.suptitle("Real key-on events (lsq session start): below 0 = the saved state beats the cold restart",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_sweeps(doc, path: Path) -> None:
    plt = _plt()
    S = doc["summary"]["sweeps"]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8))
    titles = {"sweepA": "sweep A: real key-on, state saved Δ before it",
              "sweepB": "sweep B: real key-off state, key-on at key-off + Δ"}
    for ax, kind in zip(axes, ("sweepA", "sweepB")):
        g = {pol: S[kind]["lsq"][pol]["max_abs"]["grid"] for pol in ("saved", "saved_keyon")}
        x = [r["delta_min"] for r in g["saved"] if r["n"]]
        for pol, lab in (("saved", "saved, interpolated"), ("saved_keyon", "saved, key-on values")):
            ax.plot(x, [r["saved_mean"] for r in g[pol] if r["n"]], color=COL[pol], lw=2, marker="o", ms=4, label=lab)
        ax.plot(x, [r["cold_mean"] for r in g["saved"] if r["n"]], color=COL["cold"], lw=2, ls="--", marker="s",
                ms=4, label="cold restart")
        ax.plot(x, [r["cont_mean"] for r in g["saved"] if r["n"]], color=COL["continuous"], lw=1.2, ls=":",
                label="continuous run")
        for r in g["saved"]:
            if r["n"]:
                ax.annotate(str(r["n_seg"]), (r["delta_min"], 0.5), fontsize=7, ha="center", color="#52514e")
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 10, 20, 45, 90, 120])
        ax.set_xticklabels(["1", "2", "5", "10", "20", "45", "90", "120"])
        ax.set_xlabel("Δ (min); grey numbers = standstills with that Δ")
        ax.set_title(titles[kind], fontsize=9)
        ax.set_ylim(0, None)
    axes[0].set_ylabel("[0, 20] min max |e|, mean over pairs (K)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def example_traces(doc) -> dict[str, Any]:
    """Traces of the example event ``EXAMPLE`` (recomputed: deterministic, same code path as ``run``): everything
    ``fig_example`` draws, as arrays, so that another figure of the same event (the manuscript's copy,
    ``paper/symmetry/make_figures.py``) is drawn from the same numbers. ``Y`` [4, n]: the restarts from the saved
    state with interpolated / key-on / key-off boundary values and the cold restart, row 0 at the key-on sample."""
    fold, seed, name = EXAMPLE
    seg = next(s for s in doc["segments"] if s["name"] == name)
    torch.set_num_threads(THREADS)
    model, _ = load_model(HEADLINE[fold][seed])
    profiles = load_profiles()
    stats = physical_scaling_stats()
    raw = deglitch_profile(profiles[seg["pid"]], DG.mode, DG.max_step_k, DG.window)
    st = ss.Standstill(seg["pid"], seg["k_off"], seg["k_on"], seg["length"])
    sess = Session(seg["pid"], raw, [st], stats)
    out = ss.continuous_run(model, sess.inp, INITS["lsq"])
    y_cont = out.y[0].double().numpy()[:, 0]
    x_off = ss.state_at(model, out, sess.tc, sess.ta, st.k_off)
    tc_off, ta_off = sess.temps(st.k_off)
    tc_on, ta_on = sess.temps(st.k_on)
    lanes = [ss.hold_idle(model, x_off, stats, st.off_steps, tc_off, ta_off, tc_on, ta_on, m)
             for m in ("interp", "keyon", "keyoff")]
    # the held trajectory itself (outputs every 30 s during the hold, interp), for the picture only
    traj_t, traj_y = [st.k_off], [float(model.output_of_state(x_off)[0, 0])]
    x = x_off
    for k, tc, ta in ss.boundary_schedule(st.off_steps, tc_off, ta_off, tc_on, ta_on, "interp"):
        x = ss.hold_idle(model, x, stats, k, tc, ta, tc, ta, "keyoff", refresh_steps=None)
        traj_t.append(traj_t[-1] + k)
        traj_y.append(float(model.output_of_state(x)[0, 0]))
    ko = keyon_states(model, sess, st.k_on)
    H = int(round(30 * 60 / ss.TS_S))
    Y = ss.resume(model, sess.inp, st.k_on, lanes + [ko["cold"]], H)[:, :, 0]
    t0 = max(0, st.k_off - int(round(10 * 60 / ss.TS_S)))
    t1 = st.k_on + Y.shape[1]
    return {"fold": fold, "seed": seed, "name": name, "seg": seg, "st": st, "sess": sess, "y_cont": y_cont,
            "traj_t": traj_t, "traj_y": traj_y, "Y": Y, "t0": t0, "t1": t1}


def fig_example(doc, path: Path) -> dict[str, Any]:
    """Trajectory of one test event (``example_traces``)."""
    plt = _plt()
    tr = example_traces(doc)
    fold, seed, name, seg, st, sess = tr["fold"], tr["seed"], tr["name"], tr["seg"], tr["st"], tr["sess"]
    y_cont, traj_t, traj_y, Y, t0, t1 = tr["y_cont"], tr["traj_t"], tr["traj_y"], tr["Y"], tr["t0"], tr["t1"]
    tm = lambda k: (np.asarray(k) - st.k_on) * ss.TS_S / 60.0  # noqa: E731
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(9.0, 5.0), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    kk = np.arange(t0, t1)
    ax.plot(tm(kk), sess.ypm[t0:t1], color=COL["truth"], lw=2.5, label="measured rotor")
    ax.plot(tm(kk), y_cont[t0:t1], color=COL["continuous"], lw=1.0, label="continuous run (real inputs)")
    ax.plot(tm(traj_t), traj_y, color=COL["saved"], lw=1.0, ls=":", label="held state during the off-time (interp)")
    kon = np.arange(st.k_on, t1)
    for i, (pol, lab) in enumerate((("saved", "saved, interpolated"), ("saved_keyon", "saved, key-on values"),
                                    ("saved_keyoff", "saved, key-off values"))):
        ax.plot(tm(kon), Y[i], color=COL[pol], lw=1.6, label=lab)
    ax.plot(tm(kon), Y[3], color=COL["cold"], lw=1.6, ls="--", label="cold restart")
    ax.axvspan(tm(st.k_off), 0.0, color="#f0efec", zorder=0)
    ax.set_ylabel("rotor temperature (degC)")
    ax.legend(loc="upper right", fontsize=7, ncol=2)
    ax.set_title(f"Session {seg['pid']}, standstill of {seg['off_min']:.1f} min (shaded), model "
                 f"{HEADLINE[fold][seed]} (test session), lsq session start", fontsize=9)
    ax2.plot(tm(kk), sess.inp.temps[t0:t1, 0], color=COL["saved"], lw=1.4, label="coolant (de-glitched)")
    ax2.plot(tm(kk), sess.inp.temps[t0:t1, 1], color=COL["oracle_lsq"], lw=1.4, label="ambient")
    ax2.axvspan(tm(st.k_off), 0.0, color="#f0efec", zorder=0)
    ax2.set_ylabel("degC")
    ax2.set_xlabel("minutes from key-on")
    ax2.legend(loc="upper right", fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return {"fold": fold, "seed": seed, "seg": name}


def make_figures(doc) -> dict[str, str]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for key, fn in (("offtime", fig_offtime), ("sweeps", fig_sweeps), ("example", fig_example)):
        path = FIG_DIR / f"{key}.png"
        fn(doc, path)
        out[key] = str(path.relative_to(REPO_ROOT / "reports"))
    return out


PLABEL = {"continuous": "continuous (reference)", "saved_keyoff": "saved, boundary at key-off (a)",
          "saved_keyon": "saved, boundary at key-on (b)", "saved_interp": "**saved, interpolated (c)**",
          "saved_interp_x0.5": "saved (c), off-time x0.5", "saved_interp_x2": "saved (c), off-time x2",
          "corrupt_zero_s": "corrupt: s <- 0", "corrupt_reset_b": "corrupt: b <- T_b(key-on)",
          "corrupt_noise_s": "corrupt: s x U(0.8,1.2), mean of 5", "corrupt_noise_s_worst":
          "corrupt: s x U(0.8,1.2), worst of 5", "stale10": "stale: saved 10 min early", "cold": "cold restart",
          "oracle_lsq": "oracle-lsq at key-on (scale only)"}


def _f(x, nd: int = 2) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def _ms(st: Mapping[str, Any], nd: int = 2) -> str:
    if st is None or st.get("mean") is None:
        return "n/a"
    return f"{st['mean']:.{nd}f} ± {_f(st['sd'], nd)}" if st.get("sd") is not None else f"{st['mean']:.{nd}f}"


def _rng(st: Mapping[str, Any], nd: int = 1) -> str:
    return "n/a" if st.get("seg_min") is None else f"{st['seg_min']:.{nd}f}–{st['seg_max']:.{nd}f}"


def _pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.1f} %"


def render(doc, figures) -> str:
    S, M = doc["summary"], doc["meta"]
    T = S["table"]
    L = []
    a = L.append
    nseg, nses, npost = (M["standstill"][k] for k in ("n_segments", "n_sessions", "n_with_post"))
    tv, te = T["lsq"]["trainval"], T["lsq"]["test"]
    W = S["win"]["lsq"]
    ref = "saved_interp"
    n_test_ev = te[ref]["0-20"]["max_abs"]["n_events"]
    n_tv_ev = tv[ref]["0-20"]["max_abs"]["n_events"]
    cs = {c["seg"]: c for c in S["coolant_swing"]}
    D = S["diff"]["lsq"]["trainval"]
    Dt = S["diff"]["lsq"]["test"]
    B = S["boundary"]["lsq"]
    SW = S["sweeps"]
    pct = lambda p, k="max_abs": _pct(W[p][k]["share_all"])  # noqa: E731
    rule = f"{100 * WIN_SHARE:.0f} %"
    a("# Step 15, track T3 — saved-state recovery at key-off / key-on (bench standstills)")
    a("")
    a(f"Generated {M['created']} from `reports/step15_saved_state.json` (every number is read from it) by "
      f"`scripts/15_saved_state.py`; {M['timing_s']['total_s']:.0f} s on {M['threads']} CPU threads.")
    a("")
    # ---------------------------------------------------------------- 0
    a("## 0. Setup")
    a("")
    ts = M["test_sessions"]
    a(f"- **Events**: {nseg} standstills (|n| < {M['standstill']['speed_thr_rpm']:g} rpm, i_s < "
      f"{M['standstill']['current_thr_a']:g} A, ≥ {M['standstill']['min_s'] / 60:g} min) in {nses} sessions; key-off = "
      f"first, key-on = last standstill sample. {nseg - npost} end their session and are scored only at the key-on "
      f"sample (*key-on |e|*); {npost} also in the windows after key-on (truncated at the session end).")
    a("- **Models**: C `sfan__v3-dense__C__oracle__dg-slew1__s{0,1,2}`, A'/B' "
      "`sfan__v3d-v1__{A_prime,B_prime}__oracle__dg-slew1__s{0,1,2}` (no `v3-dense` A'/B' folders exist; `v3d-v1` is "
      "the same sfan_v3d model, as in step 11). Continuous runs start each session with the lsq oracle (main) or "
      "cold (§5).")
    a(f"- **Test vs train/val** per model fold (tests C {ts['C']}, A' {ts['A_prime']}, B' {ts['B_prime']}; 60 is "
      f"also an A' test, omitted in the brief): **{n_test_ev} scorable test events** (C 20, C 60, A' 60, A' 74 ×3, "
      f"B' 65); all others are training/validation sessions of the scoring model. *pair* = one (model, event); "
      f"*mean ± sd* = over seeds of the pair mean; *range* = across events.")
    a(f"- **Hold**: the key-on state replaces the state after step k_on; real inputs resume at k_on + 1. The key-off "
      f"state is advanced by chained `hold_state` calls of ≤ {M['hold']['refresh_steps']} steps with idle phi and "
      f"the boundary temperatures (a) at key-off, (b) at key-on, (c) linearly interpolated, on identical pieces. (c) "
      f"was declared the reference before any run; off-time errors, corruptions and the stale case use it.")
    a("- **Corrections `'frozen'`**, re-frozen every 30 s (plan §25 default for chained holds): with τ_r = 10 s the "
      "low-pass settles on the head's correction for the idle input and the evolving state, as the step loop "
      "would; alternatives in §6.")
    a(f"- **Metrics (rotor)**: MAE and bias on all samples; max |e| and max under-prediction as `linf_robust` (med5 "
      f"reference, spike mask excluded). Decision metric: [0, 20] min max |e|; *beats cold* = strictly smaller. "
      f"**Δ_max** = largest off-time d with ≥ {rule} of the pairs with off-time ≤ d beating cold; the same {rule} "
      f"rule marks the corruptions that must force a cold start.")
    a("")
    # ---------------------------------------------------------------- 1
    a("## 1. Restart policies (lsq session start)")
    a("")
    cols = [("keyon", "mae", "key-on |e|"), ("0-1", "max_abs", "[0,1] max"), ("1-5", "max_abs", "[1,5] max"),
            ("5-20", "max_abs", "[5,20] max"), ("20-end", "max_abs", "[20,end] max"), ("0-20", "mae", "[0,20] MAE"),
            ("0-20", "max_under", "[0,20] max under"), ("0-20", "bias", "[0,20] bias"),
            ("0-20", "max_abs", "**[0,20] max**")]

    def policy_table(tab, caption):
        a(caption)
        a("")
        a("| policy | " + " | ".join(c[2] for c in cols) + " | [0,20] max range |")
        a("|---" * (len(cols) + 2) + "|")
        for pol in MAIN_POLICIES:
            cells = [_ms(tab[pol][w][m]) for w, m, _ in cols]
            a(f"| {PLABEL[pol]} | " + " | ".join(cells) + f" | {_rng(tab[pol]['0-20']['max_abs'])} |")
        a("")

    policy_table(tv, f"**Table 1 — train/val events** (K; windows: {n_tv_ev} pairs per seed from "
                     f"{tv[ref]['0-20']['max_abs']['n_seg']} standstills; key-on |e|: "
                     f"{tv[ref]['keyon']['mae']['n_events']} pairs from {tv[ref]['keyon']['mae']['n_seg']} standstills).")
    policy_table(te, f"**Table 2 — test events** (K; windows: {n_test_ev} pairs per seed; key-on |e|: "
                     f"{te[ref]['keyon']['mae']['n_events']}).")
    a("**Table 3 — test events one by one**, [0, 20] min max |e| (K, mean ± sd over seeds).")
    a("")
    pols3 = ("continuous", "saved_interp", "saved_keyon", "saved_keyoff", "cold", "oracle_lsq")
    a("| fold | event | off-time (min) | " + " | ".join(PLABEL[p].replace("**", "") for p in pols3) + " |")
    a("|---" * (len(pols3) + 3) + "|")
    segoff = {sg["name"]: sg for sg in doc["segments"]}
    for r in S["test_events"]["lsq"]:
        if segoff[r["seg"]]["post_min"] <= 0:
            continue
        cells = []
        for p in pols3:
            m, sd = r[f"{p}|0-20|max_abs"]
            cells.append("n/a" if m is None else f"{m:.2f} ± {_f(sd)}")
        a(f"| {LABEL[r['fold']]} | {r['seg']} | {segoff[r['seg']]['off_min']:.1f} | " + " | ".join(cells) + " |")
    a("")
    c0, s0, k0 = tv["cold"], tv[ref], tv["continuous"]
    tail3 = [t for t in S["event_means"] if t["saved_interp"] - t["continuous"] > 3.0]
    a(f"At key-on the rotor is still far above the boundary temperature, so the cold restart starts "
      f"{_ms(c0['keyon']['mae'], 1)} K off (up to {c0['keyon']['mae']['seg_max']:.0f} K) and its [0, 20] min max is "
      f"{_ms(c0['0-20']['max_abs'], 1)} K (test {_ms(te['cold']['0-20']['max_abs'], 1)}). The saved state (c) gives "
      f"{_ms(s0['0-20']['max_abs'])} K (test {_ms(te[ref]['0-20']['max_abs'])}), the continuous run "
      f"{_ms(k0['0-20']['max_abs'])} K (test {_ms(te['continuous']['0-20']['max_abs'])}). The median event gap "
      f"saved − continuous is {_f(D['saved_interp-continuous']['0-20']['max_abs']['seg_med'])} K; the mean is driven "
      f"by the events where (c) exceeds the continuous run by > 3 K — "
      + ", ".join(f"{t['seg']} ({t['saved_interp']:.1f} vs {t['continuous']:.1f} K)" for t in tail3)
      + f" — all with bench coolant-loop moves of "
        f"{min(cs[t['seg']]['tc_max'] - cs[t['seg']]['tc_min'] for t in tail3):.0f}–"
        f"{max(cs[t['seg']]['tc_max'] - cs[t['seg']]['tc_min'] for t in tail3):.0f} K. The lsq oracle at key-on has the "
        f"smallest key-on error ({_ms(tv['oracle_lsq']['keyon']['mae'])} K) but a "
        f"{_ms(tv['oracle_lsq']['0-20']['max_abs'])} K [0, 20] min max: it empties the loss states.")
    a("")
    a(f"![off-time]({figures['offtime']})")
    a("")
    # ---------------------------------------------------------------- 2
    a("## 2. Boundary temperature during the hold")
    a("")
    a("**Table 4 — paired differences between the boundary variants** (K, mean ± sd over seeds; negative = first "
      "variant better) and the share of pairs beating the cold restart ([0, 20] min max).")
    a("")
    a("| comparison | train/val key-on |e| | train/val [0,20] MAE | train/val [0,20] max | test key-on |e| | "
      "test [0,20] MAE | test [0,20] max |")
    a("|---|---|---|---|---|---|---|")
    for k in ("keyoff-interp", "keyon-interp", "keyoff-keyon"):
        x, y = B["trainval"][k], B["test"][k]
        a(f"| {k.replace('-', ' − ')} | {_ms(x['keyon']['mae'])} | {_ms(x['0-20']['mae'])} | "
          f"{_ms(x['0-20']['max_abs'])} | {_ms(y['keyon']['mae'])} | {_ms(y['0-20']['mae'])} | "
          f"{_ms(y['0-20']['max_abs'])} |")
    a("")
    a("| variant | beats cold, all pairs | beats cold, test pairs | events lost by majority of models |")
    a("|---|---|---|---|")
    for p in ("saved_keyoff", "saved_keyon", "saved_interp", "continuous"):
        w = W[p]
        lost = ", ".join(w["max_abs"]["segments_lost_by_majority"]) or "none"
        a(f"| {PLABEL[p].replace('**', '')} | {_pct(w['max_abs']['share_all'])} of {w['max_abs']['n']} | "
          f"{_pct(w['test_max_abs']['share_all'])} of {w['test_max_abs']['n']} | {lost} |")
    a("")
    lost_i = W[ref]["max_abs"]["segments_lost_by_majority"]
    a(f"(a) is clearly worst ({_ms(B['trainval']['keyoff-interp']['0-20']['max_abs'])} K above (c), train/val "
      f"[0, 20] max). (b) and (c) are close on train/val (b − c: key-on |e| "
      f"{_ms(B['trainval']['keyon-interp']['keyon']['mae'])}, [0, 20] max "
      f"{_ms(B['trainval']['keyon-interp']['0-20']['max_abs'])} K); on the test events (c) is better on every metric "
      f"(b − c = {_ms(B['test']['keyon-interp']['0-20']['max_abs'])} K on the [0, 20] max), and (b) leans to "
      f"under-prediction, the unsafe side for derating (max under-prediction {_ms(tv['saved_keyon']['0-20']['max_under'])} "
      f"vs {_ms(tv[ref]['0-20']['max_under'])} K train/val, {_ms(te['saved_keyon']['0-20']['max_under'])} vs "
      f"{_ms(te[ref]['0-20']['max_under'])} K test). Against cold, however, (b) never lost ({pct('saved_keyon')}), "
      f"while (c) ({pct(ref)}) loses on "
      + (" and ".join(f"{k} (coolant {cs[k]['tc_off']:.0f} → {cs[k]['tc_on']:.0f} °C)" for k in lost_i) or "no event")
      + ": the bench heated the loop during the stop, (c) lags the rise, and a state held at the key-on boundary "
        "cannot drift far from the cold-restart state. No endpoint rule follows a non-monotone excursion (66@5416: "
      + f"{cs['66@5416']['tc_off']:.0f} → {cs['66@5416']['tc_min']:.0f} → {cs['66@5416']['tc_on']:.0f} °C; 63@5429: "
        f"{cs['63@5429']['tc_off']:.0f} → {cs['63@5429']['tc_max']:.0f} → {cs['63@5429']['tc_on']:.0f} °C). Ambient "
        f"barely matters: its weight σ(η) in T_b is {min(S['ambient_weight'].values()):.2f}–"
        f"{max(S['ambient_weight'].values()):.2f}.")
    a("")
    a(f"![example]({figures['example']})")
    a("")
    # ---------------------------------------------------------------- 3
    a("## 3. Off-time")
    a("")
    a("**Table 5 — real key-on events by off-time** (share of pairs beating cold and median saved − cold, [0, 20] "
      "min max, K).")
    a("")
    a("| off-time (min) | standstills | pairs | (c) beats cold | (c) median saved − cold | (b) beats cold | "
      "(b) median saved − cold |")
    a("|---|---|---|---|---|---|---|")
    bi, bk = W[ref]["max_abs"]["bins"], W["saved_keyon"]["max_abs"]["bins"]
    for x, y in zip(bi, bk):
        a(f"| {x['lo']:g}–{x['hi']:g} | {x['n_seg']} | {x['n']} | {_pct(x['share'])} | {_f(x['median_diff'])} | "
          f"{_pct(y['share'])} | {_f(y['median_diff'])} |")
    a("")
    a("**Table 6 — off-time sweeps** (mean [0, 20] min max |e| over pairs, K; share = pairs beating cold). Sweep A: "
      "real key-on, state saved Δ before it inside the standstill (already partly relaxed). Sweep B: real key-off "
      "state, artificial key-on at key-off + Δ (the window then covers mostly the rest of the standstill).")
    a("")
    a("| Δ (min) | A: standstills | A: (c) / (b) / cold / continuous | A: share (c) / (b) | B: standstills | "
      "B: (c) / (b) / cold / continuous | B: share (c) / (b) |")
    a("|---|---|---|---|---|---|---|")
    for i, d in enumerate(SWEEP_MIN):
        row = [f"{d:g}"]
        for kind in ("sweepA", "sweepB"):
            gi, gk = SW[kind]["lsq"]["saved"]["max_abs"]["grid"][i], SW[kind]["lsq"]["saved_keyon"]["max_abs"]["grid"][i]
            if not gi["n"]:
                row += ["0", "—", "—"]
                continue
            row += [str(gi["n_seg"]), f"{gi['saved_mean']:.2f} / {gk['saved_mean']:.2f} / {gi['cold_mean']:.2f} / "
                                      f"{gi['cont_mean']:.2f}", f"{_pct(gi['share'])} / {_pct(gk['share'])}"]
        a("| " + " | ".join(row) + " |")
    a("")
    dA = {p: SW["sweepA"]["lsq"][p]["max_abs"]["delta_max_min"] for p in ("saved", "saved_keyon")}
    dB = {p: SW["sweepB"]["lsq"][p]["max_abs"]["delta_max_min"] for p in ("saved", "saved_keyon")}
    curve = W[ref]["max_abs"]["curve"]
    below = [c[0] for c in curve if c[2] is not None and c[2] < WIN_SHARE]
    dip = (min(below), max(below), min((c[0] for c in curve if c[0] > max(below)), default=float("nan"))) \
        if below else (float("nan"),) * 3
    gA_b = [g for g in SW["sweepA"]["lsq"]["saved_keyon"]["max_abs"]["grid"] if g["n"]]
    gA_c = [g for g in SW["sweepA"]["lsq"]["saved"]["max_abs"]["grid"] if g["n"]]
    seg60 = [sg["name"] for sg in doc["segments"] if (sg["k_on"] - sg["k_off"]) > int(round(60 * 60 / TS))]
    a(f"No off-time in the data makes the cold restart better: on the real events the cumulative rule gives "
      f"Δ_max = {_f(W[ref]['max_abs']['delta_max_min'], 1)} min for (c) and "
      f"{_f(W['saved_keyon']['max_abs']['delta_max_min'], 1)} min for (b), the longest scorable off-time. The losses "
      f"of (c) sit at 15 min (the coolant-rise events), so its cumulative share dips below {rule} between "
      f"{dip[0]:.1f} and {dip[1]:.1f} min and recovers from {dip[2]:.1f} min. Sweep A stays ≥ {rule} up to the largest "
      f"Δ with data ({_f(dA['saved'], 0)} min) for both, but (b) degrades with Δ ({gA_b[0]['saved_mean']:.1f} → "
      f"{gA_b[-1]['saved_mean']:.1f} K) while (c) does not ({gA_c[-1]['saved_mean']:.1f} K at "
      f"{gA_c[-1]['delta_min']:.0f} min). Sweep B, the hot-state stress test, gives Δ_max {_f(dB['saved'], 0)} min for "
      f"(c) and {_f(dB['saved_keyon'], 0)} min for (b); from 60 min on it rests on {len(seg60)} standstills ("
      + ", ".join(seg60) + f"), all with coolant ranges of "
      f"{min(cs[k]['tc_max'] - cs[k]['tc_min'] for k in seg60):.0f}–{max(cs[k]['tc_max'] - cs[k]['tc_min'] for k in seg60):.0f} K.")
    a("")
    a(f"![sweeps]({figures['sweeps']})")
    a("")
    # ---------------------------------------------------------------- 4
    a("## 4. Corruption, stale state, wrong off-time")
    a("")
    a("**Table 7 — effect on the [0, 20] min max** (K; train/val; paired differences mean ± sd over seeds; share = "
      "pairs still beating cold).")
    a("")
    a("| case | key-on |e| | [0,20] max | − saved (c) | − cold | beats cold (all) | beats cold (test) |")
    a("|---|---|---|---|---|---|---|")
    for p in ("saved_interp", "saved_interp_x0.5", "saved_interp_x2", "corrupt_noise_s", "corrupt_noise_s_worst",
              "stale10", "corrupt_reset_b", "corrupt_zero_s", "cold"):
        dref = "n/a" if p == ref else _ms(D[f"{p}-{ref}"]["0-20"]["max_abs"])
        dcold = "n/a" if p == "cold" else _ms(D[f"{p}-cold"]["0-20"]["max_abs"])
        w = W.get(p)
        sh = (f"{_pct(w['max_abs']['share_all'])}", f"{_pct(w['test_max_abs']['share_all'])}") if w else ("—", "—")
        a(f"| {PLABEL[p].replace('**', '')} | {_ms(tv[p]['keyon']['mae'])} | {_ms(tv[p]['0-20']['max_abs'])} | "
          f"{dref} | {dcold} | {sh[0]} | {sh[1]} |")
    a("")
    force = [p for p in ("corrupt_zero_s", "corrupt_reset_b", "stale10", "saved_interp_x0.5", "saved_interp_x2",
                         "corrupt_noise_s_worst") if W[p]["max_abs"]["share_all"] < WIN_SHARE]
    a(f"The heat history lives in the loss states: s ← 0 is almost a cold restart "
      f"({_ms(tv['corrupt_zero_s']['0-20']['max_abs'], 1)} K, {pct('corrupt_zero_s')} beat cold); resetting b costs "
      f"{_ms(D['corrupt_reset_b-' + ref]['0-20']['max_abs'], 1)} K; ±20 % noise on s is harmless "
      f"({_ms(D['corrupt_noise_s-' + ref]['0-20']['max_abs'])} K, worst draw "
      f"{_ms(D['corrupt_noise_s_worst-' + ref]['0-20']['max_abs'])} K). A save 10 min before key-off adds "
      f"{_ms(D['stale10-' + ref]['0-20']['max_abs'], 1)} K; a factor-2 off-time error "
      f"{_ms(D['saved_interp_x0.5-' + ref]['0-20']['max_abs'], 1)} K (×0.5, over-prediction) or "
      f"{_ms(D['saved_interp_x2-' + ref]['0-20']['max_abs'], 1)} K (×2, under-prediction). Below the {rule} rule: "
      f"{', '.join(PLABEL[p] for p in force) or 'none'}.")
    a("")
    # ---------------------------------------------------------------- 5
    a("## 5. Cold session start instead of lsq")
    a("")
    a("**Table 8 — [0, 20] min max |e|** (K) with the continuous run started cold at the session start.")
    a("")
    a("| policy | lsq start, train/val | cold start, train/val | lsq start, test | cold start, test |")
    a("|---|---|---|---|---|")
    Tc = T["cold"]
    for p in ("continuous", "saved_keyoff", "saved_keyon", "saved_interp", "stale10", "corrupt_zero_s", "cold"):
        a(f"| {PLABEL[p].replace('**', '')} | {_ms(tv[p]['0-20']['max_abs'])} | {_ms(Tc['trainval'][p]['0-20']['max_abs'])} | "
          f"{_ms(te[p]['0-20']['max_abs'])} | {_ms(Tc['test'][p]['0-20']['max_abs'])} |")
    a("")
    Wc = S["win"]["cold"]
    a(f"Every key-off is ≥ {math.floor(min(sg['k_off'] for sg in doc['segments']) * TS / 60)} min into its session, so the "
      f"start rule is forgotten (≤ {S['init_effect_max_k']:.2f} K change; (c) beats cold in "
      f"{_pct(Wc[ref]['max_abs']['share_all'])}, (b) in {_pct(Wc['saved_keyon']['max_abs']['share_all'])}).")
    a("")
    # ---------------------------------------------------------------- 6
    a("## 6. Sensitivity: corrections during the hold (one checkpoint)")
    a("")
    sens = S.get("sensitivity")
    if sens is None:
        a("Pending: the sensitivity rows are missing from the json.")
    else:
        a(f"`{M['sensitivity_run']}`, lsq start; key-on |e| over its {nseg} events, maxima over the {npost} with data "
          f"after key-on (K).")
        a("")
        a("| corrections | (a) key-on |e| | (a) [0,1] max | (a) [0,20] max | (b) key-on |e| | (b) [0,1] max | "
          "(b) [0,20] max | (c) key-on |e| | (c) [0,1] max | (c) [0,20] max |")
        a("|---|---|---|---|---|---|---|---|---|---|")
        lab = {"main": "'frozen', re-frozen every 30 s (main)", "frozen1": "'frozen', one freeze per hold",
               "current": "'current' (key-off value held)", "none": "'none' (0)"}
        for tag in ("main", "frozen1", "current", "none"):
            cells = []
            for mode in ss.BOUNDARY_MODES:
                pol = f"saved_{mode}" if tag == "main" else f"sens_{tag}_{mode}"
                for k in ("keyon|mae", "0-1|max_abs", "0-20|max_abs"):
                    cells.append(_f(sens["lsq"][pol][k][0]))
            a(f"| {lab[tag]} | " + " | ".join(cells) + " |")
        a("")
        sm = sens["lsq"]
        best = all(sm[f"saved_{m}"]["0-20|max_abs"][0] <= sm[f"sens_{t}_{m}"]["0-20|max_abs"][0]
                   for m in ss.BOUNDARY_MODES for t in ("frozen1", "current", "none"))
        a(("The main setting has the lowest [0, 20] min max for every boundary variant" if best else
           "The main setting is not the best on every variant") +
          f" ((c): {_f(sm['saved_interp']['0-20|max_abs'][0])} K vs {_f(sm['sens_frozen1_interp']['0-20|max_abs'][0])} "
          f"single freeze, {_f(sm['sens_current_interp']['0-20|max_abs'][0])} 'current', "
          f"{_f(sm['sens_none_interp']['0-20|max_abs'][0])} 'none').")
    a("")
    # ---------------------------------------------------------------- 7
    a("## 7. Recommendation")
    a("")
    dsc, dsc_t = D["saved_interp-cold"]["0-20"]["max_abs"], Dt["saved_interp-cold"]["0-20"]["max_abs"]

    def mono(p):
        cur = W[p]["max_abs"]["curve"]
        return ss.delta_max_monotone([c[0] for c in cur], [c[2] for c in cur], WIN_SHARE)

    mono_c, mono_b = mono(ref), mono("saved_keyon")
    a(f"1. **Store the full state at key-off; at key-on advance it with the chained 30-s closed-form hold.** It "
      f"lowers the [0, 20] min max by {-dsc['mean']:.1f} ± {dsc['sd']:.1f} K against the cold restart (test "
      f"{-dsc_t['mean']:.1f} ± {dsc_t['sd']:.1f} K).")
    a(f"2. **Boundary: interpolate between the stored key-off and the measured key-on temperatures (c)** — "
      f"{pct(ref)} of all pairs beat cold but only {pct(ref, 'test_max_abs')} of the {W[ref]['test_max_abs']['n']} "
      f"test pairs ((b): {pct('saved_keyon', 'test_max_abs')}); lowest [0, 20] max on train/val and test, less "
      f"under-prediction than (b); its losses "
      f"need the coolant to be heated during the stop, which a parked vehicle is not expected to do. Key-on values "
      f"(b) are the conservative fallback (never worse than cold here, but biased low after a coolant drop: 60@5450, "
      f"65 in Table 3); never (a). A (b)/(c) switch on the sign of T_c(key-on) − T_c(key-off) is suggested by §2 but "
      f"untested (pre-register before use).")
    a(f"3. **Δ_max (real events): cumulative rule {_f(W[ref]['max_abs']['delta_max_min'], 1)} min for (c) and "
      f"{_f(W['saved_keyon']['max_abs']['delta_max_min'], 1)} min for (b)**, the longest scorable off-time (a data "
      f"bound, not a crossover). Read strictly (≥ {rule} at every threshold, the sweep rule) it is "
      f"{_f(mono_c, 1)} min for (c), because of the two coolant-rise events at 15 min, and "
      f"{_f(mono_b, 1)} min for (b). Sweep B: {_f(dB['saved'], 0)} min (c), {_f(dB['saved_keyon'], 0)} min (b), on "
      f"two to four standstills beyond 45 min. Beyond the data the held state tends to the cold state plus the idle "
      f"loss residue: no support for a hard switch to cold at a fixed off-time.")
    a(f"4. **Checksum policy: one check over the whole state; any failure → cold start.** Partial restores are not "
      f"worth keeping (s ← 0: {pct('corrupt_zero_s')}, b reset: {pct('corrupt_reset_b')} beat cold). A record older "
      f"than key-off is invalid (stale 10 min: {pct('stale10')}; on average still "
      f"{_ms(tv['stale10']['0-20']['max_abs'], 1)} vs {_ms(tv['cold']['0-20']['max_abs'], 1)} K for cold). No "
      f"trusted off-time → cold (×2 error: {pct('saved_interp_x2')}). ±20 % errors in s need no fallback.")
    a("")
    # ---------------------------------------------------------------- 8
    a("## 8. What the public data cannot tell")
    a("")
    pmax = max(sg["off_min"] for sg in doc["segments"] if sg["post_min"] > 0)
    a("- **A bench standstill with the coolant loop running is not a vehicle key-off**: forced convection continues, "
      "there is no soak-back into a rotor whose cooling has stopped, no natural-convection regime, no ambient drift "
      "over hours; the hold inherits poles learned with flow, so the off-time dependence and Δ_max are the bench's.")
    a("- Boundary swings inside standstills are operator setpoint changes; a vehicle's path is slow and monotone.")
    a(f"- Off-times span {min(sg['off_min'] for sg in doc['segments']):.1f}–"
      f"{max(sg['off_min'] for sg in doc['segments']):.0f} min (scorable up to {pmax:.0f} min, two events above "
      f"60 min); overnight and multi-day off-times are **pending** (no data).")
    a(f"- No real NVM write, power cycle, clock or checksum is involved (corruptions are synthetic); only "
      f"{n_test_ev} events are held out from the scoring model.")
    a("")
    return "\n".join(L) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--quick", action="store_true", help="one checkpoint, three sessions (smoke test)")
    r.add_argument("--no-sweeps", action="store_true")
    r.add_argument("--out", default=None, help="json path (default reports/step15_saved_state.json)")
    sub.add_parser("summarize")
    sub.add_parser("report")
    args = ap.parse_args(argv)
    return {"run": cmd_run, "summarize": cmd_summarize, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
