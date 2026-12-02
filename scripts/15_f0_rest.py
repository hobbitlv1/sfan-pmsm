#!/usr/bin/env python
"""Step 15 R-B candidate 1: ``f0-notemp-rest`` -- the step-11 f0 (``dense5-sp``) with inputs only
(ablation ``notemp``: no measured temperature, cold boundary) trained with session starts (variant
``dense5-sp-rest`` of ``configs/init/f0.yaml``: one third of the samples at t0 = 0, state term masked, 30-min
prediction term active; ``thermal.models.sfan_init`` docstring). Frozen SFAN weights; evaluation-time rule.

    python -I scripts/15_f0_rest.py train --set all --jobs 2      # f0 trainings (resumable; never overwrites)
    python -I scripts/15_f0_rest.py evaluate                      # restarts -> reports/step15_f0_rest.json + .md
    python -I scripts/15_f0_rest.py evaluate --no-cv              # 58 / 71 probe only
    python -I scripts/15_f0_rest.py render                        # .md from the .json
    python -I scripts/15_f0_rest.py train --set foldD [--dry-run]  # the specification A: one f0 per fold-D run
    python -I scripts/15_f0_rest.py test-read-d [--dry-run]       # fold-D read -> reports/step15_f0_rest_foldD.*
    python -I scripts/15_f0_rest.py render-test-d                 # fold-D .md from its .json
    python -I scripts/15_f0_rest.py train-one --run RUN --variant dense5-sp-rest --name NAME --max-params N
                                                                  # one f0; --max-params: the specification size ladder

**Fold D (the specification A, R-B2; ``thermal.eval.f0_fold_d``)**: ``train --set foldD`` trains the 36.11 recipe
(``dense5-sp-rest``, temps all, 2 threads) on each finished run ``sfan__{v3d-v1,v3d-rpos}__D__oracle__dg-slew1__s{0,1,2}``
on D's 59 training profiles (exclude = the eight D test sessions, recorded in ``f0_info.json``); every listed run must
hold its ``done.json`` under ``reports/runs`` or nothing is queued. ``test-read-d`` writes the ``oracle-f0rest``
folders of the six runs (after every input is checked and every prediction is made; the runner's lsq prediction must
reproduce the stored ``oracle`` folder), scores ``oracle`` (lsq), ``cold`` and ``oracle-f0rest`` on the eight D sessions
and evaluates the pre-registered rule D1-D4 per variant against its own lsq seeds (``f0_fold_d.decide_d`` /
``decide_both``); done once (refused when the .json exists).

**f0 trainings** (``reports/runs/_step11_f0/``, the step-11 folder layout ``<run>__<variant>-<ablation>``):

* probe (fold-C headline runs ``sfan__v3-dense__C__oracle__dg-slew1__s{0,1,2}``): the candidates
  ``<run>__dense5-sp-rest-notemp`` (inputs only) and ``<run>__dense5-sp-rest`` (temps all: the four measured
  temperatures at t0 as inputs and in the boundary fit, the information set of the oracle benchmark; a
  scope addition) on the fold's full training set (62 profiles, as the step-11 final f0s); the references
  ``<run>__dense5-sp-notemp`` and ``<run>__dense5-sp`` are the stored step-11 final f0s (reused, not retrained).
* cv (the five step-5b CV fold models ``sfan__v3d-cv{g}__C__oracle__dg-slew1__s0``): ``<run>__sel-dense5-sp-notemp``,
  ``<run>__sel-dense5-sp-rest-notemp`` and ``<run>__sel-dense5-sp-rest`` on the CV model's training profiles minus
  every test profile of C, A', B' (the step-11 selection recipe); ``<run>__sel-dense5-sp`` is the stored step-11
  selection f0 (reused). Step 11 trained no notemp f0 for the CV models.

Every training uses 2 torch threads (``F0Config.threads`` overridden; the stored config says 2); nothing else of the
recipe changes.

**Restarts (non-test only; step 11 Part B's selection set)**: the probe = 58 / 71 with each fold-C seed, t0 = 0 plus
the 40 random t0 per profile of step 11 (``11_start_rule.restart_t0s``, verified equal to the stored
``reports/step11_select.json`` lists); the CV signal = every held-out pool profile of the five CV models (test
profiles removed), t0 = 0 plus 10 random t0. Rules: ``cold`` (every state at T_b(t0)), ``lsq`` (reference; uses the
four measured temperatures at t0), ``run-steady`` (the all-steady running start of step 11 A; reference),
``f0-notemp`` (inputs only, trained at t0 >= 5 min), ``f0-rest`` (the inputs-only candidate), ``f0-all`` (the step-11
f0, temps all), ``f0-rest-all`` (temps all with session starts), ``free`` (the continuous run with the full input
history; reference). Per restart: pm robust L-inf over the 30-min
window (``sfan_runner.oracle_restarts`` metrics; J = its mean) and the startup breakdown (rotor MAE,
max |e|, max under-prediction in [0, 1), [1, 5), [5, 20) min; ``eval.saved_state.window_metrics``); start class from
pm(t0) - T_c(t0) (warm > +5 K, hot-coolant < -5 K, else near-coolant; step 11's ``start_class``). The test profiles
of C, A', B' (16, 20, 48, 53, 60, 62, 65, 72, 74) are asserted absent from every restart.

**Reading** (``reports/step15_f0_rest.md``): J = (probe mean + CV mean) / 2 as step 11; per fold-C seed s,
J_s = (probe_s + CV) / 2 (the CV models are one seed); "better / worse" when the 3-seed means differ by more than the
larger of the two seed sds (ddof 0; ``eval.pilot.compare``). Subsets the probe does not populate (warm and
hot-coolant session starts: the probe's six session starts are near-coolant) have no seed replicate: they are read
with the paired, profile-clustered bootstrap 95 % CI of the CV difference (better = the whole CI below 0), which is
also reported for every comparison.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Callable, Mapping, Sequence  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")

from thermal.data.load import REPO_ROOT  # noqa: E402
from thermal.eval import confirm as CF  # noqa: E402
from thermal.eval import f0_fold_d as FD  # noqa: E402
from thermal.eval import pilot as P  # noqa: E402
from thermal.eval.report import markdown_table  # noqa: E402
from thermal.eval.saved_state import window_metrics as startup_metrics  # noqa: E402
from thermal.models.sfan_init import F0Init, f0_config_of, load_f0_yaml, window_batch  # noqa: E402
from thermal.train.logging import _jsonable  # noqa: E402
from thermal.train.restart_windows import BREAKDOWN_METRICS, BREAKDOWN_MIN  # noqa: E402
from thermal.train.sfan_runner import (TS_S, oracle_restarts, predict_inputs, run_f0_training,  # noqa: E402
                                       running_start_state, window_metrics)


def _load_step11():
    spec = importlib.util.spec_from_file_location("step11_start_rule", REPO_ROOT / "scripts" / "11_start_rule.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["step11_start_rule"] = mod
    spec.loader.exec_module(mod)
    return mod


S11 = _load_step11()
RUNS, F0_DIR, CFG = S11.RUNS, S11.F0_DIR, S11.CFG
TEST_ALL = tuple(S11.TEST_ALL)
assert TEST_ALL == (16, 20, 48, 53, 60, 62, 65, 72, 74)
OUT_JSON = REPO_ROOT / "reports" / "step15_f0_rest.json"
OUT_MD = REPO_ROOT / "reports" / "step15_f0_rest.md"
EVAL11_JSON = REPO_ROOT / "reports" / "step11_eval.json"
THREADS = 2
PLAIN, REST, ABL = "dense5-sp", "dense5-sp-rest", "notemp"
RULES = ("cold", "f0-notemp", "f0-rest", "lsq", "run-steady", "f0-all", "f0-rest-all", "free")
RULE_TEXT = {"cold": "cold (all states at T_b(t0); inputs only)",
             "f0-notemp": "f0 notemp (dense5-sp, inputs only, t0 >= 5 min)",
             "f0-rest": "f0 rest notemp (dense5-sp-rest, inputs only; candidate)",
             "lsq": "lsq (4 measured temperatures at t0)",
             "run-steady": "run-steady (all-steady running start; temps)",
             "f0-all": "f0 all (dense5-sp, step 11; temps)",
             "f0-rest-all": "f0 rest all (dense5-sp-rest, temps; candidate)",
             "free": "free run, full input history (reference)"}
#: f0 rules: (variant, ablation) and the expected t0_zero_frac / temps of the loaded checkpoint
F0_RULES = {"f0-notemp": (PLAIN, ABL), "f0-rest": (REST, ABL), "f0-all": (PLAIN, None), "f0-rest-all": (REST, None)}
EXPECT_TEMPS = {"f0-notemp": "none", "f0-rest": "none", "f0-all": "all", "f0-rest-all": "all"}
CLASSES = ("warm", "near-coolant", "hot-coolant")
EXPECT_FRAC = {"f0-notemp": 0.0, "f0-rest": 0.33, "f0-all": 0.0, "f0-rest-all": 0.33}
N_BOOT, BOOT_SEED = 10000, 0


def log(msg: str) -> None:
    print(msg, flush=True)


def stamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M %Z")


# ----------------------------------------------------------------------------------------------
# f0 trainings
# ----------------------------------------------------------------------------------------------
def f0_names(run: str, signal: str) -> dict[str, str]:
    """{rule: f0 folder name} of one model (probe: final-style fold-C f0s; cv: selection-style)."""
    pre = "" if signal == "probe" else "sel-"
    return {rule: f"{run}__{pre}{v}" + ("" if a is None else f"-{a}") for rule, (v, a) in F0_RULES.items()}


def jobs_of(which: str, variants: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """Trainings in priority order (fold C first); stored step-11 f0s are never in the list. ``foldD`` (the specification A;
    not part of 'all'): one f0 per fold-D run of ``variants`` (default both, ``f0_fold_d.foldd_jobs``)."""
    jobs = []
    if which == "foldD":
        return FD.foldd_jobs(tuple(variants or FD.VARIANTS))
    if which in ("probe", "all"):
        for rule in ("f0-rest", "f0-rest-all"):
            for run in S11.HEADLINE["C"]:
                jobs.append({"run": run, "variant": F0_RULES[rule][0], "ablation": F0_RULES[rule][1],
                             "name": f0_names(run, "probe")[rule], "exclude": []})
    if which == "test":            # the single test read: f0 rest all on A' / B'
        for fold in ("A_prime", "B_prime"):
            for run in S11.HEADLINE[fold]:
                jobs.append({"run": run, "variant": REST, "ablation": None, "name": f"{run}__{REST}", "exclude": []})
    if which in ("cv", "all"):
        for rule in ("f0-notemp", "f0-rest", "f0-rest-all"):
            for run in S11.CV_RUNS:
                jobs.append({"run": run, "variant": F0_RULES[rule][0], "ablation": F0_RULES[rule][1],
                             "name": f0_names(run, "cv")[rule], "exclude": list(TEST_ALL)})
    return jobs


def cmd_train_one(args) -> int:
    out = F0_DIR / args.name
    if (out / "f0.pt").exists():
        raise SystemExit(f"{out} exists: never overwritten")
    # the specification (step-17 size ladder): the dense5 f0 grows with the rung (inputs 4 + 14 + J, outputs K J + 5), past
    # the YAML's 500-parameter cap on l / xl / xxl (549 / 741 / 1,135): --max-params raises the cap of this training
    # only (stored in f0.pt / f0_info.json, so F0Init.load rebuilds it); absent = the YAML's cap, unchanged
    over = {"threads": THREADS} if args.max_params is None else {"threads": THREADS, "max_params": args.max_params}
    cfg = replace(f0_config_of(load_f0_yaml(CFG), args.variant, args.ablation), **over)
    info = run_f0_training(RUNS / args.run, cfg, out, args.exclude or (), log=log)
    log(f"[train-one] {args.name}: {info['n_params']} params, {info['n_samples']} samples "
        f"({info.get('n_start_samples', 0)} at t0 = 0), {info['train_time_s']:.0f} s")
    if "__D__" in args.run:                 # fold D (the specification A): the recipe and the distillation set, checked now
        FD.f0_info_ok(json.loads((out / "f0_info.json").read_text()), *FD.parse_d_run(args.run))
    return 0


def cmd_train(args) -> int:
    if args.variants and args.set != "foldD":
        raise SystemExit("--variants applies to --set foldD only")
    all_jobs = jobs_of(args.set, args.variants)
    if args.set == "foldD":                 # every fold-D run must be finished before anything is queued
        miss = FD.missing_runs(RUNS, list(dict.fromkeys(j["run"] for j in all_jobs)))
        if miss:
            raise SystemExit(f"[train] fold D: {len(miss)} run(s) without done.json under {RUNS}: "
                             + ", ".join(miss) + "; nothing queued")
    if args.dry_run:
        log(f"[train] dry run, set {args.set}: {len(all_jobs)} jobs ({THREADS} threads each); nothing is trained")
        body = [[j["run"], j["name"], " ".join(str(x) for x in j["exclude"]) or "–",
                 "exists (skipped)" if (F0_DIR / j["name"]).exists() else "to run"] for j in all_jobs]
        print(markdown_table(["run", "name", "exclude", "f0 folder"], body, "llll"), flush=True)
        return 0
    jobs = [j for j in all_jobs if not (F0_DIR / j["name"]).exists()]
    log(f"[train] {len(jobs)} jobs to run, {args.jobs} in parallel, {THREADS} threads each")
    # a job is claimed by creating its folder (atomic): several launchers can share one queue, a folder that exists
    # (finished, running or failed) is never touched again
    running: list[tuple[subprocess.Popen, dict, float, Any]] = []
    t_all, failed = time.perf_counter(), 0
    env = {**os.environ, **{v: str(THREADS) for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                                      "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}}
    while jobs or running:
        while jobs and len(running) < args.jobs:
            j = jobs.pop(0)
            d = F0_DIR / j["name"]
            try:
                d.mkdir(parents=True, exist_ok=False)
            except FileExistsError:
                log(f"  skip  {j['name']} (claimed elsewhere)")
                continue
            cmd = [sys.executable, "-I", str(Path(__file__).resolve()), "train-one", "--run", j["run"], "--variant",
                   j["variant"], "--name", j["name"]]
            if j["ablation"]:
                cmd += ["--ablation", j["ablation"]]
            if j["exclude"]:
                cmd += ["--exclude"] + [str(x) for x in j["exclude"]]
            fh = open(d / "stdout.txt", "w", encoding="utf-8")
            running.append((subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=REPO_ROOT, env=env), j,
                            time.perf_counter(), fh))
            log(f"  start {j['name']}  ({stamp()})")
        time.sleep(5.0)
        still = []
        for p, j, t, fh in running:
            if p.poll() is None:
                still.append((p, j, t, fh))
                continue
            fh.close()
            failed += p.returncode != 0
            log(f"  done  {j['name']} rc={p.returncode} ({time.perf_counter() - t:.0f} s, {stamp()})")
        running = still
    log(f"[train] finished ({time.perf_counter() - t_all:.0f} s, {failed} failed)")
    return int(failed > 0)


# ----------------------------------------------------------------------------------------------
# restarts
# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def restart_rows(model, inp, t0s: Sequence[int], fns: Mapping[str, Callable], free: np.ndarray) -> list[dict]:
    """One row per (t0, rule): the step-11 window metrics (``sfan_runner.window_metrics``, robust pm reference on the
    whole profile) and the startup breakdown (``saved_state.window_metrics``, windows of ``BREAKDOWN_MIN``)."""
    from thermal.eval.metrics import compute_spike_mask, median5

    H = int(round(S11.HORIZON_S / TS_S))
    t0s = [int(t) for t in t0s]
    wb = window_batch({inp.pid: inp}, [inp.pid] * len(t0s), t0s, H)
    ypm = inp.y[:, 0].astype(np.float64)
    med, spike = median5(ypm), compute_spike_mask(ypm)
    lens = wb["mask"].sum(1).tolist()
    preds = {}
    for rule, fn in fns.items():
        st = fn(wb["phi"][:, 0], wb["coolant"][:, 0], wb["ambient"][:, 0], wb["y0"])
        preds[rule] = model.forward_profiles(wb["phi"], wb["coolant"], wb["ambient"], wb["mask"],
                                             init=st).y.double().numpy()
    rows = []
    for w, t0 in enumerate(t0s):
        n = int(lens[w])
        sl = slice(t0, t0 + n)
        dk = float(inp.y[t0, 0] - inp.temps[t0, 0])
        for rule in (*fns, "free"):
            yh = free[sl] if rule == "free" else preds[rule][w, :n]
            m = window_metrics(yh, inp.y[sl], med[sl], spike[sl])
            bd = startup_metrics(yh[:, 0], ypm[sl], med[sl], spike[sl], TS_S, BREAKDOWN_MIN)
            rows.append({"pid": int(inp.pid), "t0": t0, "t0_s": t0 * TS_S, "n_steps": n, "rule": rule,
                         "pm_minus_coolant_k": dk, "cls": S11.start_class(dk), **m,
                         **{k: bd[k] for k in BREAKDOWN_MIN}})
    return rows


def model_rows(run: str, pids: Sequence[int], signal: str, rng_base: int, n_random: int,
               stored_t0s: Mapping[int, list[int]] | None) -> tuple[list[dict], dict[str, Any]]:
    """Every rule on the restarts of ``pids`` with the model of ``run`` + the cross-check against
    ``oracle_restarts``."""
    assert not set(int(p) for p in pids) & set(TEST_ALL), "a test profile in the restart set"
    model, spec, data = S11.load_run(run)
    names = f0_names(run, signal)
    f0s = {rule: F0Init.load(F0_DIR / nm / "f0.pt", model) for rule, nm in names.items()}
    for rule, f in f0s.items():
        assert f.cfg.temps == EXPECT_TEMPS[rule] and f.cfg.kind == "dense" and f.cfg.hidden == 5, (run, rule)
        assert f.cfg.w_state == f.cfg.w_pred == 1.0 and f.cfg.iterations == 1500, (run, rule)
        assert f.cfg.t0_zero_frac == EXPECT_FRAC[rule], (run, rule, f.cfg.t0_zero_frac)
    fns = {"cold": lambda p, tc, ta, y0: model.init_state(p, tc, ta, "cold", y0),
           "lsq": lambda p, tc, ta, y0: model.init_state(p, tc, ta, "oracle-lsq", y0),
           "run-steady": lambda p, tc, ta, y0: running_start_state(model, p, tc, ta, y0, True)}
    for rule in F0_RULES:
        fns[rule] = (lambda f: (lambda p, tc, ta, y0: f(model, p, tc, ta, y0)))(f0s[rule])
    inp = S11.inputs_of(data, pids)
    rows, dmax = [], 0.0
    for pid in pids:
        x = inp[int(pid)]
        t0s = S11.restart_t0s(int(pid), x.length, n_random, rng_base)
        if stored_t0s is not None:
            assert t0s == stored_t0s[int(pid)], f"t0 list of {pid} differs from reports/step11_select.json"
        free = predict_inputs(model, x, "oracle-lsq")
        rr = restart_rows(model, x, t0s, fns, free)
        chk = {(r["t0"], r["rule"]): r["pm_linf_robust"] for r in oracle_restarts(model, x, t0s, fns, S11.HORIZON_S,
                                                                                  free)}
        for r in rr:
            dmax = max(dmax, abs(r["pm_linf_robust"] - chk[(r["t0"], r["rule"])]))
            rows.append({**r, "run": run, "signal": signal, "seed": int(spec.seed), "cv_group": spec.cv_group})
    fi = {r: json.loads((F0_DIR / nm / "f0_info.json").read_text()) for r, nm in names.items()}
    info = {"run": run, "signal": signal, "f0": {r: str((F0_DIR / nm).relative_to(REPO_ROOT)) for r, nm in names.items()},
            "f0_info": {r: {"train_time_s": d["train_time_s"], "n_train_profiles": len(d["train_ids"]),
                            "excluded_ids": d["excluded_ids"], "n_samples": d["n_samples"],
                            "n_start_samples": d.get("n_start_samples", 0), "start_share": d.get("start_share", 0.0),
                            "n_start_per_profile": d.get("n_start_per_profile", 0), "n_params": d["n_params"],
                            "threads": d["f0_config"]["threads"], "free_window_mse_k2": d["free_window_mse_k2"],
                            "train_ids_in_test_list": sorted(set(int(x) for x in d["train_ids"]) & set(TEST_ALL))}
                        for r, d in fi.items()},
            "max_abs_diff_vs_oracle_restarts_k": dmax}
    return rows, info


def stored_cv_t0s(select: Mapping[str, Any]) -> dict[str, dict[int, list[int]]]:
    """{CV run: {pid: t0 list}} of step 11 Part B (``step11_select.json`` ['B']['restarts'], signal 'cv', rule lsq)."""
    out: dict[str, dict[int, list[int]]] = {}
    for r in select["B"]["restarts"]:
        if r.get("signal") == "cv" and r.get("rule") == "lsq":
            assert int(r["pid"]) not in TEST_ALL
            out.setdefault(r["run"], {}).setdefault(int(r["pid"]), []).append(int(r["t0"]))
    return out


def stored_check(rows: Sequence[Mapping[str, Any]], select: Mapping[str, Any]) -> dict[str, Any]:
    """Our rows vs the stored step-11 rows for the rules that existed there: the probe vs ``step11_eval.json``
    ['probe']['rows'] (58 / 71 only; cold, lsq, run-steady, f0:notemp, f0:all, free), the CV half vs
    ``step11_select.json`` ['B']['restarts'] (signal 'cv'; lsq, run-steady, free, f0:dense5-sp = our f0-all of the CV
    models): max |difference| of pm_linf_robust per rule and signal."""
    m = {"probe": {"cold": "cold", "lsq": "lsq", "f0-notemp": "f0:notemp", "free": "free", "run-steady": "run-steady",
                   "f0-all": "f0:all"},
         "cv": {"lsq": "lsq", "run-steady": "run-steady", "free": "free", "f0-all": "f0:dense5-sp"}}
    stored = {"cv": [r for r in select["B"]["restarts"] if r.get("signal") == "cv"]}
    if EVAL11_JSON.exists():
        stored["probe"] = json.loads(EVAL11_JSON.read_text())["probe"]["rows"]
    out: dict[str, Any] = {}
    for sig, srows in stored.items():
        idx = {}
        for r in srows:
            assert int(r["pid"]) not in TEST_ALL and (sig == "cv" or int(r["pid"]) in S11.PROBE_PIDS)
            idx[(r["run"], int(r["pid"]), int(r["t0"]), r["rule"])] = float(r["pm_linf_robust"])
        d, n = {}, {}
        for r in rows:
            if r["signal"] != sig or r["rule"] not in m[sig]:
                continue
            k = (r["run"], int(r["pid"]), int(r["t0"]), m[sig][r["rule"]])
            if k in idx:
                d[r["rule"]] = max(d.get(r["rule"], 0.0), abs(float(r["pm_linf_robust"]) - idx[k]))
                n[r["rule"]] = n.get(r["rule"], 0) + 1
        if n:
            out[sig] = {"max_abs_diff_k": d, "n_compared": n}
    return out


# ----------------------------------------------------------------------------------------------
# summaries and readings
# ----------------------------------------------------------------------------------------------
def subset(rows: Sequence[Mapping[str, Any]], where: str, cls: str | None) -> list[Mapping[str, Any]]:
    out = [r for r in rows if (where == "all" or (where == "start") == (int(r["t0"]) == 0))]
    return [r for r in out if cls is None or r["cls"] == cls]


def cell(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """J (mean pm robust L-inf), n and the breakdown means (``restart_summary`` semantics) of a set of rows."""
    if not rows:
        return {"n": 0, "J": math.nan}
    out: dict[str, Any] = {"n": len(rows), "J": float(np.mean([r["pm_linf_robust"] for r in rows])),
                           "pm_mse": float(np.mean([r["pm_mse"] for r in rows])),
                           "e0": float(np.mean([r["pm_e0"] for r in rows]))}
    for w in BREAKDOWN_MIN:
        for mt in BREAKDOWN_METRICS:
            v = np.array([r[w][mt] for r in rows if r[w].get("n", 0) > 0], dtype=np.float64)
            v = v[~np.isnan(v)]
            out[f"bd_{w}_{mt}"] = float(v.mean()) if v.size else math.nan
    return out


SUBSETS = [("all", None), ("start", None), ("mid", None)] + [(w, c) for c in CLASSES for w in ("all", "start", "mid")]
METRICS = ["J"] + [f"bd_{w}_mae" for w in BREAKDOWN_MIN]                  # read with the decision rule
SUM_METRICS = METRICS + [f"bd_{w}_max_abs" for w in BREAKDOWN_MIN] + [f"bd_{w}_max_under" for w in BREAKDOWN_MIN] \
    + ["e0"]                                                              # e0 = pm prediction - measured at t0


def sub_key(where: str, cls: str | None) -> str:
    return where if cls is None else f"{cls}:{where}"


def summarize(rows: Sequence[Mapping[str, Any]], seeds: Sequence[int], with_cv: bool) -> dict[str, Any]:
    """{subset: {rule: {'probe_seed': [cell per seed], 'probe': cell, 'cv': cell, 'J': combined, 'J_seed': [...]}}}."""
    out: dict[str, Any] = {}
    for where, cls in SUBSETS:
        key = sub_key(where, cls)
        out[key] = {}
        for rule in RULES:
            rr = [r for r in rows if r["rule"] == rule]
            pr = subset([r for r in rr if r["signal"] == "probe"], where, cls)
            cv = subset([r for r in rr if r["signal"] == "cv"], where, cls) if with_cv else []
            d: dict[str, Any] = {"probe": cell(pr), "probe_seed": [cell([r for r in pr if r["seed"] == s])
                                                                   for s in seeds]}
            if with_cv:
                d["cv"] = cell(cv)
            comb = {}
            for mt in SUM_METRICS:
                ps = [c.get(mt, math.nan) for c in d["probe_seed"]]
                cvv = d["cv"].get(mt, math.nan) if with_cv else math.nan
                if with_cv and d["cv"]["n"] and d["probe"]["n"]:
                    per = [0.5 * (p + cvv) for p in ps]
                elif d["probe"]["n"]:
                    per = ps
                elif with_cv and d["cv"]["n"]:
                    per = [cvv for _ in ps]
                else:
                    per = [math.nan for _ in ps]
                comb[mt] = {"seed": per, "mean": float(np.mean(per)), "sd": float(np.std(per, ddof=0))}
            d["comb"] = comb
            out[key][rule] = d
    return out


def cluster_boot(rows: Sequence[Mapping[str, Any]], a: str, b: str, where: str, cls: str | None,
                 metric: str = "pm_linf_robust") -> dict[str, Any]:
    """Paired CV difference a - b (per restart), profile-clustered bootstrap of the mean (profiles resampled)."""
    def val(r):
        if metric == "pm_linf_robust":
            return float(r[metric])
        w, mt = metric[3:].rsplit("_", 1)
        return float(r[w][mt]) if r[w].get("n", 0) > 0 else math.nan

    by: dict[tuple, dict[str, Mapping]] = {}
    for r in rows:
        if r["signal"] == "cv" and r["rule"] in (a, b):
            by.setdefault((r["run"], int(r["pid"]), int(r["t0"])), {})[r["rule"]] = r
    per_pid: dict[int, list[float]] = {}
    for (run, pid, t0), d in by.items():
        r0 = d[a]
        if (where != "all" and (where == "start") != (t0 == 0)) or (cls is not None and r0["cls"] != cls):
            continue
        x = val(d[a]) - val(d[b])
        if math.isfinite(x):
            per_pid.setdefault(pid, []).append(x)
    if not per_pid:
        return {"n": 0}
    keys = sorted(per_pid)
    point = float(np.mean([x for p in keys for x in per_pid[p]]))
    sums = np.array([np.sum(per_pid[p]) for p in keys], dtype=np.float64)
    cnts = np.array([len(per_pid[p]) for p in keys], dtype=np.float64)
    rng = np.random.default_rng(BOOT_SEED)
    pick = rng.integers(0, len(keys), size=(N_BOOT, len(keys)))          # profiles resampled with replacement
    boots = sums[pick].sum(1) / cnts[pick].sum(1)
    lo, hi = (float(v) for v in np.percentile(boots, [2.5, 97.5]))
    cls_ = P.BETTER if hi < 0 else (P.WORSE if lo > 0 else P.SAME)
    return {"n": int(sum(len(v) for v in per_pid.values())), "n_profiles": len(keys), "diff": point,
            "ci95": [lo, hi], "class": cls_}


COMPARISONS = (("f0-rest", "cold"), ("f0-rest", "f0-notemp"), ("f0-notemp", "cold"),
               ("f0-rest-all", "lsq"), ("f0-rest-all", "f0-all"), ("f0-all", "lsq"), ("f0-rest-all", "run-steady"))


def readings(summary: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], with_cv: bool) -> dict[str, Any]:
    """Per comparison, subset and metric: the seed-sd rule on the per-seed combined values (when the probe
    populates the subset) and the CV bootstrap; 'reading' = the seed-sd class, else the bootstrap class."""
    out: dict[str, Any] = {}
    for a, b in COMPARISONS:
        key = f"{a} vs {b}"
        out[key] = {}
        for where, cls in SUBSETS:
            sk = sub_key(where, cls)
            out[key][sk] = {}
            for mt in METRICS:
                sa, sb = summary[sk][a], summary[sk][b]
                probe_ok = sa["probe"]["n"] > 0
                c = P.compare(sa["comb"][mt]["seed"], sb["comb"][mt]["seed"]) if probe_ok else None
                bt = cluster_boot(rows, a, b, where, cls, "pm_linf_robust" if mt == "J" else mt) if with_cv else \
                    {"n": 0}
                reading = c["class"] if c is not None else (bt["class"] if bt.get("n") else P.NA)
                # the probe half alone (its own 3-seed sd; the combined J_s carry half of it)
                cp = P.compare([q.get(mt, math.nan) for q in sa["probe_seed"]],
                               [q.get(mt, math.nan) for q in sb["probe_seed"]]) if probe_ok else None
                out[key][sk][mt] = {"seed_rule": c, "seed_rule_probe_only": cp, "cv_boot": bt, "reading": reading,
                                    "basis": "seed sd" if c is not None else ("CV bootstrap" if bt.get("n") else "none")}
    return out


def new_f0_compute(infos: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Count and summed training time of the f0s trained by this script (``jobs_of``), from their f0_info.json."""
    names = {j["name"] for j in jobs_of("all")}
    t = {nm: info["f0_info"][r]["train_time_s"] for info in infos for r, nm in
         ((r, Path(path).name) for r, path in info["f0"].items()) if nm in names}
    return {"n_new_f0": len(t), "train_time_s_sum": float(sum(t.values())), "threads_per_job": THREADS}


def cmd_evaluate(args) -> int:
    torch.set_num_threads(THREADS)
    t_start = time.perf_counter()
    select = json.loads(S11.SELECT_JSON.read_text())
    stored = P.stored_step11_t0s(select, pids=S11.PROBE_PIDS, runs=S11.HEADLINE["C"])
    rows, infos = [], []
    for run in S11.HEADLINE["C"]:
        rr, info = model_rows(run, list(S11.PROBE_PIDS), "probe", S11.PROBE_RNG, S11.PROBE_N, stored)
        rows += rr
        infos.append(info)
        log(f"[evaluate] {run}: {len(rr)} rows")
    with_cv = not args.no_cv
    cv_sets = []
    stored_cv = stored_cv_t0s(select)
    if with_cv:
        for run, pids, signal, rng_base, _ in S11.restart_sets():
            if signal != "cv":
                continue
            cv_sets.append({"run": run, "pids": [int(p) for p in pids]})
            rr, info = model_rows(run, pids, "cv", rng_base, S11.CV_N, stored_cv[run])
            rows += rr
            infos.append(info)
            log(f"[evaluate] {run}: {len(rr)} rows")
    assert not {int(r["pid"]) for r in rows} & set(TEST_ALL)
    seeds = list(S11.SEEDS)
    summary = summarize(rows, seeds, with_cv)
    res = {"time": stamp(), "with_cv": with_cv, "rules": RULE_TEXT, "seeds": seeds,
           "probe_pids": list(S11.PROBE_PIDS), "cv_sets": cv_sets, "test_profiles_excluded": list(TEST_ALL),
           "t0_lists_checked_against_step11_select": True, "models": infos,
           "stored_step11_check": stored_check(rows, select),
           "summary": summary, "readings": readings(summary, rows, with_cv),
           "counts": {sk: {sig: summary[sk]["cold"][sig]["n"] for sig in (("probe", "cv") if with_cv else ("probe",))}
                      for sk in summary},
           "compute": new_f0_compute(infos), "eval_time_s": time.perf_counter() - t_start, "rows": rows}
    OUT_JSON.write_text(json.dumps(_jsonable(res), indent=1) + "\n", encoding="utf-8")
    log(f"[evaluate] {len(rows)} rows -> {OUT_JSON.relative_to(REPO_ROOT)} ({res['eval_time_s']:.0f} s)")
    render(res)
    return 0


# ----------------------------------------------------------------------------------------------
# report
# ----------------------------------------------------------------------------------------------
def f(x: Any, nd: int = 2) -> str:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return "–"
    return "–" if not math.isfinite(x) else f"{x:.{nd}f}"


def cvcell(bt: Mapping[str, Any]) -> str:
    """CV paired difference with its bootstrap CI and the restart / profile counts."""
    if not bt.get("n"):
        return "–"
    return f"{f(bt['diff'])} ({f(bt['ci95'][0])}, {f(bt['ci95'][1])}); {bt['n']} / {bt['n_profiles']}"


def ms(d: Mapping[str, Any], nd: int = 2) -> str:
    return f"{f(d['mean'], nd)} ± {f(d['sd'], nd)}"


SHORT = {"cold": "cold", "f0-notemp": "f0 notemp", "f0-rest": "**f0 rest notemp**", "lsq": "lsq",
         "run-steady": "run-steady", "f0-all": "f0 all", "f0-rest-all": "**f0 rest all**", "free": "free"}
READ_ROWS = ("all", "start", "mid", "warm:start", "warm:mid", "near-coolant:start", "hot-coolant:start")
GROUPS = {"inputs only": ("f0-rest vs cold", "f0-rest vs f0-notemp", "f0-notemp vs cold"),
          "temps at t0": ("f0-rest-all vs lsq", "f0-rest-all vs f0-all", "f0-all vs lsq", "f0-rest-all vs run-steady")}


def render(res: Mapping[str, Any]) -> None:
    """Tables of the report (numbers only from ``res``); the prose lives in the .md and is kept between runs."""
    S, R = res["summary"], res["readings"]
    cv = res["with_cv"]
    lines = []
    hdr = ["rule", "J [K]", "session starts [K]", "mid-session [K]", "probe J [K]"] + (["CV J [K]"] if cv else [])
    body = []
    for rule in RULES:
        row = [RULE_TEXT[rule], ms(S["all"][rule]["comb"]["J"]), ms(S["start"][rule]["comb"]["J"]),
               ms(S["mid"][rule]["comb"]["J"]), f(S["all"][rule]["probe"]["J"])]
        if cv:
            row.append(f(S["all"][rule]["cv"]["J"]))
        body.append(row)
    lines += ["**Table 1. J = mean pm robust L∞ over the 30-min window after the restart [K]: (probe + CV) / 2, mean ± "
              "sd over the three fold-C seeds** (the CV half is one model set; the session-start column weights the six "
              "near-coolant probe starts and the CV starts of every class one half each, Table 3 separates the classes)",
              "", markdown_table(hdr, body), ""]
    n = res["counts"]
    lines += [f"Restarts per rule: probe {n['all']['probe']} ({n['start']['probe']} session starts)"
              + (f", CV {n['all']['cv']} ({n['start']['cv']} session starts)" if cv else "") + ".", ""]
    # breakdown
    hdr = ["rule", "subset"] + [f"MAE {w}" for w in BREAKDOWN_MIN] + [f"max \\|e\\| {w}" for w in BREAKDOWN_MIN] \
        + [f"max under {w}" for w in BREAKDOWN_MIN]
    body = []
    for where in ("start", "mid"):
        for rule in RULES:
            c = S[where][rule]["comb"]
            body.append([SHORT[rule], where] + [f(c[f"bd_{w}_{m}"]["mean"]) for m in ("mae", "max_abs", "max_under")
                                                for w in BREAKDOWN_MIN])
    lines += ["**Table 2. Startup breakdown (plan §36.1), windows in minutes after the restart [K]** ((probe + CV) / 2, "
              "seed mean; rotor MAE, robust max \\|e\\| and max under-prediction)", "",
              markdown_table(hdr, body, "ll" + "r" * 9), ""]
    # start classes
    hdr = ["class", "subset", "n probe / CV"] + [SHORT[r] for r in RULES]
    body = []
    for c in CLASSES:
        for where in ("start", "mid"):
            sk = f"{c}:{where}"
            npc = f"{S[sk]['cold']['probe']['n']} / {S[sk]['cold']['cv']['n'] if cv else '–'}"
            body.append([c, where, npc] + [ms(S[sk][rule]["comb"]["J"]) if S[sk][rule]["probe"]["n"]
                                           else f(S[sk][rule]["comb"]["J"]["mean"]) for rule in RULES])
    lines += ["**Table 3. J by start class [K]** (pm(t0) − T_c(t0): warm > +5 K, hot-coolant < −5 K; mean ± seed sd "
              "where the probe populates the cell, CV only otherwise)", "", markdown_table(hdr, body, "lll" + "r" * 8),
              ""]
    # readings
    hdr = ["comparison", "subset", "Δ J [K]", "threshold [K]", "seed-sd class", "CV Δ [K] (95 % CI); n / profiles",
           "CV class", "reading"]
    for g, comps in GROUPS.items():
        body = []
        for comp in comps:
            for sk in READ_ROWS:
                x = R[comp][sk]["J"]
                c, bt = x["seed_rule"], x["cv_boot"]
                body.append([comp, sk, f(c["diff"]) if c else "–", f(c["threshold"]) if c else "–",
                             c["class"] if c else "–",
                             cvcell(bt),
                             bt.get("class", "–") if bt.get("n") else "–", x["reading"]])
        lines += [f"**Table 4{'a' if g == 'inputs only' else 'b'}. Readings on J, {g}** (seed-sd rule on the per-seed "
                  "(probe + CV) / 2 values; CV paired difference with a profile-clustered bootstrap, 10,000 draws)", "",
                  markdown_table(hdr, body, "llrrlrll"), ""]
    # warm class: J and the startup MAE windows
    hdr = ["comparison", "subset", "metric", "a [K]", "b [K]", "Δ [K]", "threshold [K]",
           "CV Δ [K] (95 % CI); n / profiles", "reading"]
    body = []
    for comp in ("f0-rest vs cold", "f0-rest-all vs lsq"):
        a_, b_ = comp.split(" vs ")
        for sk in ("warm:start", "warm:mid"):
            for mt in METRICS:
                x = R[comp][sk][mt]
                c, bt = x["seed_rule"], x["cv_boot"]
                a, b = S[sk][a_]["comb"][mt]["mean"], S[sk][b_]["comb"][mt]["mean"]
                body.append([comp, sk, "J" if mt == "J" else f"MAE {mt[3:-4]} min", f(a), f(b),
                             f(c["diff"]) if c else (f(a - b) if a is not None and b is not None else "–"),
                             f(c["threshold"]) if c else "–",
                             cvcell(bt),
                             f"{x['reading']} ({x['basis']})"])
    lines += ["**Table 5. Warm class: candidate (a) vs its reference (b), J and the startup MAE windows**", "",
              markdown_table(hdr, body, "lll" + "r" * 5 + "l"), ""]
    # start error at t0 by class
    hdr = ["class", "n probe / CV"] + [SHORT[r] for r in RULES]
    body = []
    for c in CLASSES:
        sk = f"{c}:start"
        npc = f"{S[sk]['cold']['probe']['n']} / {S[sk]['cold']['cv']['n'] if cv else '–'}"
        body.append([c, npc] + [f(S[sk][rule]["comb"]["e0"]["mean"]) for rule in RULES])
    lines += ["**Table 6. Session starts: rotor error at t0, e0 = prediction − measured [K]** (by start class; "
              "(probe + CV) / 2 where the probe populates the class, CV only otherwise)", "",
              markdown_table(hdr, body, "ll" + "r" * 8), ""]
    tables = "\n".join(lines)
    start, end = "<!-- tables:begin -->", "<!-- tables:end -->"
    text = OUT_MD.read_text(encoding="utf-8") if OUT_MD.exists() else f"# Step 15 R-B: f0-notemp-rest\n\n{start}\n{end}\n"
    i, j = text.index(start), text.index(end)
    OUT_MD.write_text(text[:i + len(start)] + "\n" + tables + "\n" + text[j:], encoding="utf-8")
    log(f"[render] {OUT_MD}")


# ----------------------------------------------------------------------------------------------
# the single test read (after the non-test selection)
# ----------------------------------------------------------------------------------------------
TEST_TAG = "oracle-f0rest"
TEST_JSON = REPO_ROOT / "reports" / "step15_f0_rest_test.json"
TEST_TAGS = ("oracle", "oracle-f0", TEST_TAG)
TEST_LABEL = {"oracle": "lsq", "oracle-f0": "f0 all (step 11)", TEST_TAG: "**f0 rest all**"}
G4_BOUND = 0.774        # step 11 §0.B: the free run's window-protocol mean + its seed std on B' (0.756 + 0.018)


def _load_f0(model, primary: str, variant: str, frac: float) -> tuple[F0Init, Path]:
    d = F0_DIR / f"{primary}__{variant}"
    f0 = F0Init.load(d / "f0.pt", model)
    assert f0.cfg.temps == "all" and f0.cfg.kind == "dense" and f0.cfg.hidden == 5, (primary, variant)
    assert f0.cfg.t0_zero_frac == frac and f0.cfg.iterations == 1500, (primary, variant)
    info = json.loads((d / "f0_info.json").read_text())
    assert info["excluded_ids"] == [] and info["base_run"] == primary, (primary, variant)
    return f0, d


def test_folders(log_=log) -> dict[str, Any]:
    """Run folders ``<...>__oracle-f0rest__<...>`` (step-1 layout, ``11_start_rule.write_eval_run``) for every headline
    run of C, A', B' with the f0 rest all of that run at t = 0; the step-11 f0 is re-run on the same inputs and must
    reproduce the stored ``oracle-f0`` predictions (the evaluation path check)."""
    from thermal.models.sfan_init import predict_f0

    out: dict[str, Any] = {"folders": {}, "oracle_f0_reproduced_max_abs_k": {}}
    for fold in S11.FOLDS:
        for primary in S11.HEADLINE[fold]:
            model, spec, data = S11.load_run(primary)
            name = spec.run_name(TEST_TAG)
            if (RUNS / name).exists():
                raise SystemExit(f"{name} exists: never overwritten")
            stats = S11.physical_scaling_stats()
            inputs = [S11.prepare_with_sensors(data.raw[q.pid], q.pid, stats) for q in data.evals]
            f0r, d = _load_f0(model, primary, REST, 0.33)
            f0a, _ = _load_f0(model, primary, PLAIN, 0.0)
            t = time.perf_counter()
            with torch.no_grad():
                preds = predict_f0(model, f0r, inputs)
                ref = predict_f0(model, f0a, inputs)
            mx = 0.0
            with np.load(RUNS / spec.run_name("oracle-f0") / "preds.npz") as z:
                for k in z.files:
                    if k.endswith("/yhat"):
                        mx = max(mx, float(np.abs(z[k] - ref[int(k.split("/")[1][1:])]).max()))
            out["oracle_f0_reproduced_max_abs_k"][primary] = mx
            if mx > 1e-4:
                raise AssertionError(f"{primary}: the step-11 f0 does not reproduce oracle-f0 ({mx} K)")
            extra = {"f0.pt": d / "f0.pt", "f0_log.csv": d / "log.csv", "f0_info.json": d / "f0_info.json"}
            S11.write_eval_run(primary, spec, data, TEST_TAG, preds,
                               f"f0 {REST} (all four temperatures; session starts, t0_zero_frac 0.33)", "f0-rest",
                               extra, time.perf_counter() - t)
            out["folders"].setdefault(fold, []).append(name)
            log_(f"[test-read] {name} (oracle-f0 reproduced to {mx:.1e} K)")
    return out


@torch.no_grad()
def test_window(log_=log) -> dict[str, Any]:
    """The pfNDM window protocol on B' (``11_start_rule.window_session``) with f0 rest all and the step-11 f0 as the
    per-window re-initialisation; the free run and the step-11 f0 must reproduce the stored numbers."""
    mod = S11.load_pfndm_module()
    per_seed = []
    for primary in S11.HEADLINE["B_prime"]:
        model, spec, inputs = mod.load_run(primary)
        f0r, _ = _load_f0(model, primary, REST, 0.33)
        f0a, _ = _load_f0(model, primary, PLAIN, 0.0)
        fns = {"f0": lambda p, tc, ta, y0: f0a(model, p, tc, ta, y0),
               "f0rest": lambda p, tc, ta, y0: f0r(model, p, tc, ta, y0)}
        errs: dict[str, dict[int, Any]] = {r: {} for r in ("free", *fns)}
        for pid, inp in inputs.items():
            res = S11.window_session(mod, model, inp, fns, 1, 512)
            for r, e in res["errors"].items():
                errs[r][pid] = e
        rows = {r: {"pooled": mod.pooled_metrics(e), "sessions": {str(q): mod.pooled_metrics({q: x})
                                                                 for q, x in e.items()}} for r, e in errs.items()}
        per_seed.append({"run": primary, "seed": int(spec.seed), "rows": rows})
        log_(f"[test-read window] {primary}: " + ", ".join(f"{r} {rows[r]['pooled']['mse_4t']:.3f} K²" for r in rows))
    agg = {r: {m: mod.mean_std([q["rows"][r]["pooled"][m] for q in per_seed]) for m in mod.METRICS}
           for r in per_seed[0]["rows"]}
    st = json.loads(S11.EVAL_JSON.read_text())["window"]["summary"]
    return {"per_seed": per_seed, "summary": agg,
            "reproduced": {r: abs(agg[r]["mse_4t"][0] - st[r]["mse_4t"][0]) for r in ("free", "f0")},
            "pfndm": mod.PFNDM}


def test_collect(folders: Mapping[str, Any], window: Mapping[str, Any]) -> dict[str, Any]:
    """Per fold and rule: the step-11 headline fields (mean, sd over seeds), per-session pm L-inf and errors; the
    gates G1-G4 of step 11 §0.B for f0 rest all (the step-11 ``collect`` logic: 'seed noise' = the lsq std)."""
    T: dict[str, Any] = {"folds": {}}
    for fold in S11.FOLDS:
        F: dict[str, Any] = {}
        for tag in TEST_TAGS:
            for split in ("test", "test@0.25Hz"):
                rows = [S11.run_row(fold, tag, sd, split) for sd in S11.SEEDS]
                if any(r is None for r in rows):
                    continue
                F.setdefault(tag, {})[split] = {k: S11.ms([r[k] for r in rows]) for k in S11.FIELDS} | {
                    "per_seed": {k: [r[k] for r in rows] for k in S11.FIELDS}}
            F[tag]["per_profile_linf"] = {str(q): S11.ms([S11.per_profile_linf(fold, tag, sd)[q] for sd in S11.SEEDS])
                                          for q in S11.TESTS[fold]}
            pe = [S11.per_profile_errors(fold, tag, sd) for sd in S11.SEEDS]
            F[tag]["per_profile_errors"] = {str(q): {k: S11.ms([x[q][k] for x in pe]) for k in pe[0][q]}
                                            for q in S11.TESTS[fold]}
        T["folds"][fold] = F

    def worse(fold, tag, key, split="test"):
        a, b = T["folds"][fold][tag].get(split), T["folds"][fold]["oracle"].get(split)
        if a is None or b is None:
            return None
        d = a[key][0] - b[key][0]
        return {"delta": d, "noise": b[key][1], "not_worse": bool(d <= b[key][1] + 1e-12)}

    checks: dict[str, Any] = {}
    for tag in ("oracle-f0", TEST_TAG):
        c = {}
        for fold in ("A_prime", "B_prime"):
            for key in ("pooled_mse", "linf_max", "t4_pooled_mse", "t4_linf_max"):
                c[f"{fold}/{key}"] = worse(fold, tag, key)
            if fold == "B_prime":
                for key in ("t4_pooled_mse", "t4_linf_max"):
                    c[f"{fold}/{key}@0.25Hz"] = worse(fold, tag, key, "test@0.25Hz")
        for key in ("rbi_max", "rbi_mean", "pooled_mse"):
            c[f"C/{key}"] = worse("C", tag, key)
        checks[tag] = c
    gates = {}
    for tag, wkey in (("oracle-f0", "f0"), (TEST_TAG, "f0rest")):
        fc = T["folds"]["C"][tag]["test"]
        g = {"G1": {"value": fc["linf_max"][0], "bound": 3.47, "pass": bool(fc["linf_max"][0] <= 3.47)}}
        g["G2"] = {"checks": {k: checks[tag][f"C/{k}"] for k in ("rbi_max", "rbi_mean", "pooled_mse")}}
        g["G2"]["pass"] = all(x["not_worse"] for x in g["G2"]["checks"].values())
        g3 = {k: x for k, x in checks[tag].items() if k.startswith(("A_prime", "B_prime")) and x is not None}
        g["G3"] = {"checks": g3, "pass": all(x["not_worse"] for x in g3.values())}
        wv = window["summary"][wkey]["mse_4t"]
        g["G4"] = {"value": wv[0], "sd": wv[1], "bound": G4_BOUND, "pass": bool(wv[0] <= G4_BOUND)}
        g["all_pass"] = all(g[k]["pass"] for k in ("G1", "G2", "G3", "G4"))
        gates[tag] = g
    T["checks"], T["gates"] = checks, gates
    T["window"] = {r: {k: window["summary"][r][k] for k in ("mse_4t", "linf_4t", "mse_pm", "linf_pm")}
                   for r in window["summary"]}
    T["window_reproduced_abs_k2"] = window["reproduced"]
    T["oracle_f0_reproduced_max_abs_k"] = folders["oracle_f0_reproduced_max_abs_k"]
    T["folders"] = folders["folders"]
    T["f0_training"] = {}
    for fold in ("A_prime", "B_prime"):
        for run in S11.HEADLINE[fold]:
            info = json.loads((F0_DIR / f"{run}__{REST}" / "f0_info.json").read_text())
            T["f0_training"][f"{run}__{REST}"] = {k: info.get(k) for k in (
                "n_samples", "n_start_samples", "n_profiles", "n_params", "macs", "train_time_s")}
    T["f0_training_time_s_sum"] = float(sum(v["train_time_s"] for v in T["f0_training"].values()))
    return T


def render_test(T: Mapping[str, Any]) -> None:
    lbl = {"C": "C (16, 20, 48, 53, 60)", "A_prime": "A' (60, 62, 74)", "B_prime": "B' (65, 72)"}
    hdr = ["fold", "rule", "pm MSE [K²]", "pm L∞ [K]", "pm robust >20 min max / mean [K]", "4-target MSE [K²]",
           "4-target L∞ [K]"]
    body = []
    for fold in S11.FOLDS:
        for tag in TEST_TAGS:
            x = T["folds"][fold][tag]["test"]
            body.append([lbl[fold] if tag == "oracle" else "", TEST_LABEL[tag], ms2(x["pooled_mse"]),
                         ms2(x["linf_max"]), f"{ms2(x['rbi_max'])} / {ms2(x['rbi_mean'])}", ms2(x["t4_pooled_mse"]),
                         ms2(x["t4_linf_max"])])
    q = T["folds"]["B_prime"]
    body.append(["B' at 0.25 Hz", " / ".join(TEST_LABEL[t] for t in TEST_TAGS), "", "", "",
                 " / ".join(ms2(q[t]["test@0.25Hz"]["t4_pooled_mse"], 3) for t in TEST_TAGS),
                 " / ".join(ms2(q[t]["test@0.25Hz"]["t4_linf_max"]) for t in TEST_TAGS)])
    lines = ["**Table T1. Test sessions, mean ± sd over the three seeds**", "", markdown_table(hdr, body, "ll" + "r" * 5), ""]
    hdr = ["fold", "session"] + [TEST_LABEL[t] for t in TEST_TAGS] + ["first 30 min pm MSE [K²] (lsq / f0 all / f0 rest all)"]
    body = []
    for fold in S11.FOLDS:
        F = T["folds"][fold]
        for sess in (str(x) for x in S11.TESTS[fold]):
            body.append([lbl[fold].split(" ")[0], sess] + [ms2(F[t]["per_profile_linf"][sess]) for t in TEST_TAGS]
                        + [" / ".join(f(F[t]["per_profile_errors"][sess]["pm_mse_first30"][0]) for t in TEST_TAGS)])
    lines += ["**Table T2. pm raw L∞ per test session [K]** (mean ± sd over seeds)", "",
              markdown_table(hdr, body, "ll" + "r" * 4), ""]
    hdr = ["gate", "criterion", "f0 all (step 11)", "**f0 rest all**"]
    G = T["gates"]

    def g3txt(tag):
        c = G[tag]["G3"]["checks"]
        bad = [k for k, x in c.items() if not x["not_worse"]]
        return ("pass" if not bad else "FAIL: " + ", ".join(f"{k} {c[k]['delta']:+.3f} (noise {c[k]['noise']:.3f})"
                                                              for k in bad))

    def g2txt(tag):
        c = G[tag]["G2"]["checks"]
        return ("PASS" if G[tag]["G2"]["pass"] else "FAIL") + " (" + ", ".join(
            f"{k} {x['delta']:+.3f} / {x['noise']:.3f}" for k, x in c.items()) + ")"
    body = [["G1", "C pm raw L∞ ≤ 3.47 K"] + [f"{f(G[t]['G1']['value'], 3)} {'PASS' if G[t]['G1']['pass'] else 'FAIL'}"
                                            for t in ("oracle-f0", TEST_TAG)],
            ["G2", "C after burn-in not worse than lsq (Δ / lsq noise)"] + [g2txt(t) for t in ("oracle-f0", TEST_TAG)],
            ["G3", "A', B' not worse than lsq beyond its seed noise"] + [g3txt(t) for t in ("oracle-f0", TEST_TAG)],
            ["G4", f"B' window protocol 4-target MSE ≤ {G4_BOUND} K²"] + [
                f"{f(G[t]['G4']['value'], 3)} ± {f(G[t]['G4']['sd'], 3)} {'PASS' if G[t]['G4']['pass'] else 'FAIL'}"
                for t in ("oracle-f0", TEST_TAG)],
            ["all", ""] + ["PASS" if G[t]["all_pass"] else "FAIL" for t in ("oracle-f0", TEST_TAG)]]
    lines += ["**Table T3. Gates of step 11 §0.B** (Δ = rule − lsq, seed means; noise = lsq's seed sd)", "",
              markdown_table(hdr, body, "llll"), ""]
    hdr = ["check (Δ vs lsq / lsq noise)", "f0 all (step 11)", "**f0 rest all**"]
    body = [[k, f"{T['checks']['oracle-f0'][k]['delta']:+.3f} / {T['checks']['oracle-f0'][k]['noise']:.3f}",
             f"{T['checks'][TEST_TAG][k]['delta']:+.3f} / {T['checks'][TEST_TAG][k]['noise']:.3f}"]
            for k in T["checks"][TEST_TAG] if T["checks"][TEST_TAG][k] is not None]
    lines += ["**Table T4. Every check against lsq (the A'/B' costs of §30)**", "", markdown_table(hdr, body, "lrr"), ""]
    w = T["window"]
    hdr = ["B' window protocol", "4-target MSE [K²]", "4-target L∞ [K]", "pm MSE [K²]", "pm L∞ [K]"]
    body = [[r, ms2(w[r]["mse_4t"], 3), ms2(w[r]["linf_4t"]), ms2(w[r]["mse_pm"], 3), ms2(w[r]["linf_pm"])]
            for r in ("free", "f0", "f0rest")]
    lines += ["**Table T5. pfNDM window protocol on B'** (re-initialised every window from one 4-s block; pfNDM 0.903 K² / "
              "6.59 K)", "", markdown_table(hdr, body), ""]
    tables = "\n".join(lines)
    start, end = "<!-- test:begin -->", "<!-- test:end -->"
    text = OUT_MD.read_text(encoding="utf-8")
    if start not in text:
        text = text.rstrip("\n") + f"\n\n{start}\n{end}\n"
    i, j = text.index(start), text.index(end)
    OUT_MD.write_text(text[:i + len(start)] + "\n" + tables + "\n" + text[j:], encoding="utf-8")
    log(f"[render-test] {OUT_MD}")


def ms2(x: Sequence[float], nd: int = 2) -> str:
    return f"{f(x[0], nd)} ± {f(x[1], nd)}"


def cmd_test_read(args) -> int:
    torch.set_num_threads(THREADS)
    t0 = time.perf_counter()
    if TEST_JSON.exists():
        raise SystemExit(f"{TEST_JSON} exists: the test read is done once")
    folders = test_folders()
    window = test_window()
    T = test_collect(folders, window)
    T.update({"time": stamp(), "runtime_s": time.perf_counter() - t0, "tag": TEST_TAG,
              "authorization": "after the non-test selection (plan 36.11, reference lsq)"})
    TEST_JSON.write_text(json.dumps(_jsonable(T), indent=1) + "\n", encoding="utf-8")
    log(f"[test-read] -> {TEST_JSON.relative_to(REPO_ROOT)} ({T['runtime_s']:.0f} s)")
    render_test(T)
    return 0


def cmd_render_test(args) -> int:
    render_test(json.loads(TEST_JSON.read_text()))
    return 0


def cmd_render(args) -> int:
    render(json.loads(OUT_JSON.read_text()))
    return 0


# ----------------------------------------------------------------------------------------------
# fold D (the specification A, R-B2): the rest-trained start rule against lsq, the switch rule D1-D4
# ----------------------------------------------------------------------------------------------
FOLDD_JSON = REPO_ROOT / "reports" / "step15_f0_rest_foldD.json"
FOLDD_MD = REPO_ROOT / "reports" / "step15_f0_rest_foldD.md"
FOLDD_INIT_ARG = "f0 dense5-sp-rest (fold D; all four temperatures; session starts, t0_zero_frac 0.33)"
#: evaluation-path check: the runner's lsq prediction re-run here vs the stored ``oracle`` folder. The stored folders
#: were written on the GPU PC (Windows, cu128 torch), the re-run happens here (macOS CPU), so float32 differences of
#: the order 1e-3 .. 1e-2 K over a long recursive scan are expected and are NOT a fault; the bound catches a wrong
#: model, data or rule (K-scale differences). The achieved value is recorded per run in the JSON and the md
#: (``lsq_reproduced_max_abs_k``) and is far below the seed spread the gates are read against.
LSQ_REPRO_TOL_K = 0.05
FOLDD_LABEL = {"oracle": "lsq", "cold": "cold", FD.TAG: "**f0-rest**"}


def foldd_plan(variants: Sequence[str]) -> list[dict[str, Any]]:
    """Per variant and seed: the primary (lsq) run, its cold folder, the f0 folder and the folder the read creates."""
    out = []
    for v in variants:
        for s in FD.SEEDS:
            run = CF.d_run_name(v, "oracle", s)
            out.append({"variant": v, "seed": int(s), "primary": run, "cold": FD.eval_name(v, s, "cold"),
                        "f0": FD.f0_name(run), "out": FD.eval_name(v, s, FD.TAG)})
    return out


def foldd_dry_run(plan: Sequence[Mapping[str, Any]]) -> int:
    """What the read would read and create (folder and file existence only; no model, no prediction, no metric)."""
    rel = lambda p: p.relative_to(REPO_ROOT) if p.is_relative_to(REPO_ROOT) else p  # noqa: E731
    log(f"[test-read-d] dry run: nothing is loaded or written (runs {rel(RUNS)}, f0s {rel(F0_DIR)})")
    log(f"  {rel(FOLDD_JSON)}: " + ("EXISTS, the read is done (a real run is refused)" if FOLDD_JSON.exists()
                                     else "absent"))
    for it in plan:
        ok, why = CF.run_set_complete(RUNS, it["primary"], warn=False)
        f0d = F0_DIR / it["f0"]
        have = ", ".join(f"{fn} {'yes' if (f0d / fn).exists() else 'NO'}" for fn in ("f0.pt", "f0_info.json", "log.csv"))
        out = RUNS / it["out"]
        log(f"  {it['variant']} s{it['seed']}")
        log(f"    read    {it['primary']}  (lsq; run set incl. cold: {'complete' if ok else why})")
        log(f"    read    {it['cold']}  (cold)")
        log(f"    read    {rel(f0d)}  ({have})")
        log(f"    create  {it['out']}  ({'EXISTS: refused, never overwritten' if out.exists() else 'absent'})")
    log(f"  create  {rel(FOLDD_JSON)}, {rel(FOLDD_MD)}")
    return 0


def _check_fold_d_data(data) -> None:
    f = data.fold
    if sorted(int(p) for p in f.test) != sorted(CF.D_TEST) or list(f.val) != [71] or list(f.hpo) != [58]:
        raise AssertionError(f"fold-D split: test {f.test}, val {f.val}, hpo {f.hpo}")
    if set(int(p) for p in f.train) & (set(CF.D_TEST) | set(FD.NOT_TRAINED)) or len(f.train) != FD.N_TRAIN:
        raise AssertionError(f"fold-D training split of {len(f.train)} profiles overlaps test / val / hpo")
    ev = sorted(int(p.pid) for p in data.evals if p.split == "test")
    if ev != sorted(CF.D_TEST):
        raise AssertionError(f"fold-D evaluation profiles {ev}")


def _lsq_reproduced(model, inputs: Sequence[Any], folder: str) -> float:
    """max |yhat| difference (K, every target) between the runner's lsq prediction re-run on ``inputs`` (the test
    sessions) and the stored ``oracle`` folder."""
    _, stored = FD.read_test_preds(RUNS / folder / "preds.npz", "D", CF.D_TEST)
    mx = 0.0
    for x in inputs:
        if int(x.pid) in CF.D_TEST:
            yh = predict_inputs(model, x, "oracle-lsq")
            mx = max(mx, float(np.abs(yh - stored[int(x.pid)][1]).max()))
    return mx


def cmd_test_read_d(args) -> int:
    from types import SimpleNamespace

    from thermal.models.sfan_init import predict_f0

    variants = list(dict.fromkeys(args.variants or FD.VARIANTS))
    plan = foldd_plan(variants)
    if args.dry_run:
        return foldd_dry_run(plan)
    if FOLDD_JSON.exists():
        raise SystemExit(f"{FOLDD_JSON} exists: the fold-D read is done once")
    if set(variants) != set(FD.VARIANTS):
        log(f"[test-read-d] partial read ({', '.join(variants)}): the rule needs both variants, adopt is not decidable")
    # phase 0: every input present, no output present (nothing loaded yet)
    problems = []
    for it in plan:
        ok, why = CF.run_set_complete(RUNS, it["primary"])
        if not ok:
            problems.append(f"{it['primary']}: {why}")
        for folder in (it["primary"], it["cold"]):
            for fn in ("metrics.json", "config.yaml"):
                if not (RUNS / folder / fn).exists():
                    problems.append(f"{folder}/{fn} missing")
        for fn in ("f0.pt", "f0_info.json", "log.csv"):
            if not (F0_DIR / it["f0"] / fn).exists():
                problems.append(f"{it['f0']}/{fn} missing")
        exists = (RUNS / it["out"]).exists()
        if exists and not args.score_only:
            problems.append(f"{it['out']} exists: never overwritten")
        if args.score_only and not (RUNS / it["out"] / "metrics.json").exists():
            problems.append(f"{it['out']} not written (--score-only scores existing folders only)")
    if problems:
        raise SystemExit("[test-read-d] refused:\n  " + "\n  ".join(problems))
    torch.set_num_threads(THREADS)
    t_start = time.perf_counter()
    # phase 1: per run the model, the f0 checks, the predictions and the evaluation-path check (nothing written)
    labels: dict[int, np.ndarray] | None = None
    staged, f0_meta, repro = [], {}, {}
    for it in plan:
        model, spec, data = S11.load_run(it["primary"])
        if spec.fold != "D" or spec.variant != it["variant"] or int(spec.seed) != it["seed"] \
                or spec.run_name(FD.TAG) != it["out"]:
            raise AssertionError(f"{it['primary']}: spec {spec.variant} {spec.fold} s{spec.seed}")
        _check_fold_d_data(data)
        lab = {int(p.pid): np.asarray(p.y[:, 0], dtype=np.float64).copy() for p in data.evals if p.split == "test"}
        cls = {int(p.pid): p.start_class for p in data.evals if p.split == "test"}
        if cls != dict(CF.D_CLASSES):
            raise AssertionError(f"fold-D start classes {cls} vs the drawn {CF.D_CLASSES}")
        if labels is None:
            labels = lab
        elif any(not np.array_equal(labels[p], lab[p]) for p in CF.D_TEST):
            raise AssertionError(f"{it['primary']}: fold-D labels differ between runs")
        d = F0_DIR / it["f0"]
        info = json.loads((d / "f0_info.json").read_text(encoding="utf-8"))
        FD.f0_info_ok(info, it["variant"], it["seed"])
        if sorted(int(x) for x in info["train_ids"]) != sorted(int(p) for p in data.fold.train):
            raise AssertionError(f"{it['f0']}: training profiles differ from fold D's training split")
        f0_meta[it["f0"]] = {k: info.get(k) for k in ("n_samples", "n_start_samples", "n_profiles", "n_params",
                                                       "macs", "train_time_s", "excluded_ids")}
        f0_meta[it["f0"]]["n_train_ids"] = len(info["train_ids"])
        if args.score_only:
            del model, data
            continue
        f0 = F0Init.load(d / "f0.pt", model)
        if f0.cfg.to_dict() != info["f0_config"]:
            raise AssertionError(f"{it['f0']}: f0.pt config differs from f0_info.json")
        stats = S11.physical_scaling_stats()
        inputs = [S11.prepare_with_sensors(data.raw[q.pid], q.pid, stats) for q in data.evals]
        t = time.perf_counter()
        with torch.no_grad():
            preds = predict_f0(model, f0, inputs)
            dt = time.perf_counter() - t
            mx = _lsq_reproduced(model, inputs, it["primary"])
        repro[it["primary"]] = mx
        if not mx <= LSQ_REPRO_TOL_K:
            raise AssertionError(f"{it['primary']}: the lsq prediction re-run here differs from the stored oracle "
                                 f"folder by {mx:.3e} K (> {LSQ_REPRO_TOL_K} K); nothing written")
        staged.append((it, spec, SimpleNamespace(evals=data.evals), preds, dt, d))
        log(f"[test-read-d] {it['primary']}: f0 checked, predicted ({dt:.1f} s); lsq reproduced to {mx:.1e} K")
        del model, data, inputs
    # phase 2: the oracle-f0rest folders
    for it, spec, ev, preds, dt, d in staged:
        extra = {"f0.pt": d / "f0.pt", "f0_log.csv": d / "log.csv", "f0_info.json": d / "f0_info.json"}
        S11.write_eval_run(it["primary"], spec, ev, FD.TAG, preds, FOLDD_INIT_ARG, "f0-rest", extra, dt)
        log(f"[test-read-d] wrote {it['out']}")
    # phase 3: rows, summaries, the rule
    res = foldd_result(plan, labels, f0_meta, repro, bool(args.score_only))
    res["runtime_s"] = time.perf_counter() - t_start
    FOLDD_JSON.write_text(json.dumps(_jsonable(res), indent=1) + "\n", encoding="utf-8")
    log(f"[test-read-d] -> {FOLDD_JSON.relative_to(REPO_ROOT)} ({res['runtime_s']:.0f} s)")
    render_test_d(json.loads(FOLDD_JSON.read_text(encoding="utf-8")))
    return 0


def foldd_result(plan: Sequence[Mapping[str, Any]], labels: Mapping[int, np.ndarray],
                 f0_meta: Mapping[str, Any], repro: Mapping[str, float], score_only: bool = False) -> dict[str, Any]:
    """The read's result from the written folders: ``folder_rows`` of lsq, cold and f0-rest per run of ``plan``,
    seed and session summaries, ``decide_d`` per variant (against its own lsq seeds) and ``decide_both``."""
    variants = list(dict.fromkeys(it["variant"] for it in plan))
    rows: dict[str, dict[str, list[dict[str, Any]]]] = {v: {i: [] for i in FD.INITS} for v in variants}
    for it in plan:
        for init in FD.INITS:
            r = FD.folder_rows(RUNS / FD.eval_name(it["variant"], it["seed"], init), labels)
            if r["variant"] != it["variant"] or int(r["seed"]) != it["seed"] or r["init"] != init:
                raise AssertionError(f"{r['run']}: variant {r['variant']} seed {r['seed']} init {r['init']}")
            rows[it["variant"]][init].append(r)
    decisions = {v: FD.decide_d(rows[v][FD.TAG], rows[v]["oracle"]) for v in variants}
    return {"time": stamp(), "plan": "§36.14 A (R-B2)", "variants": variants,
            "seeds": sorted({int(it["seed"]) for it in plan}),
            "sessions_read": list(CF.D_TEST), "classes": {str(p): c for p, c in CF.D_CLASSES.items()},
            "inits": {i: FOLDD_LABEL[i].strip("*") for i in FD.INITS}, "readings_fixed_in_code": list(FD.READINGS),
            "gate_text": FD.GATE_TEXT, "score_only": bool(score_only),
            "folders": {v: {i: [r["run"] for r in rows[v][i]] for i in FD.INITS} for v in variants},
            "f0_training": dict(f0_meta), "f0_training_time_s_sum": float(sum(m.get("train_time_s") or 0.0
                                                                          for m in f0_meta.values())),
            "lsq_reproduced_max_abs_k": dict(repro), "lsq_repro_tol_k": LSQ_REPRO_TOL_K,
            "checks": {r["run"]: r["checks"] for v in variants for i in FD.INITS for r in rows[v][i]},
            "summary": {v: {i: FD.seed_summary(rows[v][i]) for i in FD.INITS} for v in variants},
            "sessions": {v: {i: FD.session_summary(rows[v][i]) for i in FD.INITS} for v in variants},
            "decisions": decisions, "combined": FD.decide_both(decisions), "rows": rows}


def _ms(d: Mapping[str, Any] | None, nd: int = 2) -> str:
    """mean ± sd of a {'mean', 'sd'} dict; '–' when the mean is missing or not finite."""
    if not d or f(d.get("mean"), nd) == "–":
        return "–"
    return f"{f(d.get('mean'), nd)} ± {f(d.get('sd'), nd)}"


def _yes(x: Any) -> str:
    return "PASS" if x else "FAIL"


def render_test_d(R: Mapping[str, Any]) -> None:
    """The fold-D tables (numbers only from the .json); prose outside the markers is kept between renders."""
    S, Q, D = R["summary"], R["sessions"], R["decisions"]
    lines = [f"Fold-D read of {R['time']} (plan {R['plan']}; `scripts/15_f0_rest.py test-read-d`, done once): "
             f"variants {', '.join(f'`{v}`' for v in R['variants'])}, seeds {', '.join(map(str, R['seeds']))}, "
             f"the eight D sessions {', '.join(map(str, R['sessions_read']))}; lsq = `oracle`, cold = `cold`, f0-rest = "
             "`oracle-f0rest`; mean ± sd over the seeds (ddof 0); the decision is the §34 larger-sd rule.", "",
             "Readings fixed in code before the read: " + "; ".join(f"({i + 1}) {t}" for i, t in
                                                                   enumerate(R["readings_fixed_in_code"])) + ".", ""]
    hdr = ["variant", "start", "pm MSE [K²]", "pm L∞ [K]", "pm robust >20 min max / mean [K]", "4-target MSE [K²]",
           "4-target L∞ [K]", "first-20-min pm MAE [K]", "pm MSE 0.25 Hz [K²]", "4-target MSE 0.25 Hz [K²]",
           "4-target L∞ 0.25 Hz [K]"]
    body = []
    for v in R["variants"]:
        for i in FD.INITS:
            x = S[v][i]
            body.append([f"`{v}`" if i == "oracle" else "", FOLDD_LABEL[i], _ms(x["pooled_mse"]), _ms(x["linf_max"]),
                         f"{_ms(x['rbi_max'])} / {_ms(x['rbi_mean'])}", _ms(x["t4_pooled_mse"], 3),
                         _ms(x["t4_linf_max"]), _ms(x["first20_mae"]), _ms(x["pooled_mse_025"]),
                         _ms(x["t4_pooled_mse_025"], 3), _ms(x["t4_linf_max_025"])])
    lines += ["**Table T1-D. Fold D, the eight test sessions pooled, per variant and start**", "",
              markdown_table(hdr, body, "ll" + "r" * 9), ""]
    for v in R["variants"]:
        hdr = ["session", "start class", "h"] + [f"{FOLDD_LABEL[i]} {m}" for i in FD.INITS
                                                 for m in ("L∞", "first-20 max", "rbi")]
        body = []
        for p in R["sessions_read"]:
            q0 = Q[v]["oracle"][str(p)]
            body.append([str(p), R["classes"][str(p)], f(q0["hours"])] + [
                _ms(Q[v][i][str(p)][k]) for i in FD.INITS for k in ("linf", "first20_max_abs", "rbi")])
        lines += [f"**Table T2-D ({v}). pm per session [K]**: raw L∞, first-20-min robust max |e| and robust max after "
                  "the 20-min burn-in (rbi; – for a session shorter than the burn-in)", "",
                  markdown_table(hdr, body, "lll" + "r" * 9), ""]
    hdr = ["variant", "gate", "value", "f0-rest", "lsq", "Δ", "threshold", "verdict", "pass"]
    body = []
    for v in R["variants"]:
        G = D[v]["gates"]
        items = [("D1", G["D1"]), ("D2", G["D2"])] + [("D3", c) for c in G["D3"]["checks"].values()] \
            + [("D3", None), ("D4", G["D4"])]
        for n, (g, x) in enumerate(items):
            if x is None:                   # the D3 summary row
                body.append(["", "D3", "all four", "", "", "", "", "worse / n/a: " + (", ".join(G["D3"]["failed"])
                                                                                    or "none"), _yes(G["D3"]["pass"])])
                continue
            nd = 3 if "t4_pooled" in x["key"] else 2
            verdict = x["verdict"] + (f" ({G['D1']['basis']})" if g == "D1" else "")
            body.append([f"`{v}`" if n == 0 else "", g, x["key"], _ms(x["f0"], nd), _ms(x["lsq"], nd),
                         f(x["delta"], 3), f(x["threshold"], 3), verdict, _yes(x["pass"])])
        body.append(["", "all", "D1–D4", "", "", "", "", "stator-only D3 failure: "
                     + ("yes (owner's judgment)" if D[v]["stator_only_d3_failure"] else "no"), _yes(D[v]["all_pass"])])
    lines += ["**Table T3-D. The pre-registered gates D1–D4 per variant, f0-rest vs that variant's own lsq** "
              "(Δ = f0-rest − lsq, seed means; threshold = the larger seed sd)", "",
              "D1 " + FD.GATE_TEXT["D1"] + "; D2 " + FD.GATE_TEXT["D2"] + "; D3 " + FD.GATE_TEXT["D3"] + "; D4 "
              + FD.GATE_TEXT["D4"] + ".", "", markdown_table(hdr, body, "lll" + "r" * 4 + "ll"), ""]
    hdr = ["variant", "session", "lsq first-20-min max [K]", "lsq rbi [K]", "status"]
    body = []
    for v in R["variants"]:
        ntf = D[v]["gates"]["D1"]["nothing_to_fix"]
        for n, p in enumerate(R["sessions_read"]):
            x = ntf["sessions"][str(p)]
            body.append([f"`{v}`" if n == 0 else "", str(p), f(x["first20_max_abs"]), f(x["rbi"]), x["status"]])
        body.append(["", "nothing to fix", "", "", f"{'yes' if ntf['ok'] else 'no'} ({ntf['n_evaluated']} sessions "
                     f"evaluated; skipped {', '.join(map(str, ntf['skipped'])) or 'none'})"])
    lines += ["**Table T3b-D. D1's \"nothing to fix\" condition on lsq** (seed means; it decides D1 only when D1 is "
              "indistinguishable)", "", markdown_table(hdr, body, "llrrl"), ""]
    cb = R["combined"]
    hdr = ["variant", "D1", "D2", "D3", "D4", "all four", "stator-only D3 failure", "outcome"]
    body = [[f"`{v}`", *(_yes(cb["variants"][v][g]) for g in ("D1", "D2", "D3", "D4")),
             _yes(cb["variants"][v]["all_pass"]), "yes" if cb["variants"][v]["stator_only_d3_failure"] else "no",
             cb["variants"][v]["outcome"]] for v in R["variants"]]
    body.append(["**both**", "", "", "", "", "**adopt**" if cb["adopt"] else "not adopted",
                 "yes" if cb["stator_only_d3_failure"] else "no", f"**{cb['outcome']}**"])
    lines += ["**Table T4-D. Combined verdict** (the rule becomes the declared comparable start rule only if D1–D4 "
              "hold on both variants)", "", markdown_table(hdr, body, "l" + "l" * 7), ""]
    rep = R.get("lsq_reproduced_max_abs_k") or {}
    chk = R.get("checks") or {}
    hdr = ["f0", "samples (at t0 = 0)", "training profiles", "excluded", "params", "train time [s]",
           "lsq re-run vs stored [K]"]
    body = []
    for name, m in R["f0_training"].items():
        run = name[: -len(f"__{FD.REST}")]
        body.append([name, f"{m['n_samples']} ({m['n_start_samples']})", str(m["n_train_ids"]),
                     " ".join(map(str, m["excluded_ids"])), str(m["n_params"]), f(m["train_time_s"], 0),
                     f"{rep[run]:.1e}" if rep.get(run) is not None else "–"])
    worst = {k: max((c[k] or 0.0) for c in chk.values()) if chk else math.nan for k in
             ("stored_max_abs_diff", "label_max_abs_diff", "headline_recomputed_max_abs_diff")}
    lines += ["**Table T5-D. f0 trainings and checks**", "", markdown_table(hdr, body, "l" + "r" * 6), "",
              f"Checks over the {len(chk)} folders read: recomputed per-session metrics vs `per_profile.csv` max "
              f"{worst['stored_max_abs_diff']:.1e}; cached rotor label vs stored y max {worst['label_max_abs_diff']:.1e} K; "
              f"headline fields of `metrics.json` vs recomputed from `preds.npz` max "
              f"{worst['headline_recomputed_max_abs_diff']:.1e}; lsq re-run tolerance {R['lsq_repro_tol_k']} K"
              + (" (score-only read: the predictions were made by the interrupted read)" if R.get("score_only") else "")
              + ".", ""]
    tables = "\n".join(lines)
    start, end = "<!-- foldD:begin -->", "<!-- foldD:end -->"
    text = FOLDD_MD.read_text(encoding="utf-8") if FOLDD_MD.exists() else (
        "# Step 15 R-B2: the rest-trained start rule on fold D (plan §36.14 A)\n\n" f"{start}\n{end}\n")
    if start not in text:
        text = text.rstrip("\n") + f"\n\n{start}\n{end}\n"
    i, j = text.index(start), text.index(end)
    FOLDD_MD.write_text(text[:i + len(start)] + "\n" + tables + "\n" + text[j:], encoding="utf-8")
    log(f"[render-test-d] {FOLDD_MD}")


def cmd_render_test_d(args) -> int:
    render_test_d(json.loads(FOLDD_JSON.read_text(encoding="utf-8")))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--set", choices=("probe", "cv", "all", "test", "foldD"), default="all")
    t.add_argument("--jobs", type=int, default=2)
    t.add_argument("--variants", nargs="+", choices=FD.VARIANTS, default=None,
                   help="fold-D variants (--set foldD only; default both)")
    t.add_argument("--dry-run", action="store_true", help="print the job table and exit; nothing is trained")
    o = sub.add_parser("train-one")
    o.add_argument("--run", required=True)
    o.add_argument("--variant", required=True)
    o.add_argument("--ablation", default=None)
    o.add_argument("--name", required=True)
    o.add_argument("--exclude", nargs="*", type=int, default=[])
    o.add_argument("--max-params", type=int, default=None,
                   help="f0 parameter cap of this training (plan §37.3 size ladder; default: the YAML's max_params)")
    e = sub.add_parser("evaluate")
    e.add_argument("--no-cv", action="store_true")
    sub.add_parser("render")
    sub.add_parser("test-read")
    sub.add_parser("render-test")
    d = sub.add_parser("test-read-d", help="plan 36.14 A: the fold-D read (done once)")
    d.add_argument("--variants", nargs="+", choices=FD.VARIANTS, default=None, help="default both (the rule needs both)")
    d.add_argument("--dry-run", action="store_true", help="list the folders read and created; nothing is loaded")
    d.add_argument("--score-only", action="store_true",
                   help="recovery: the oracle-f0rest folders exist (written by an interrupted read), the .json does not; "
                        "score them without predicting or writing a folder")
    sub.add_parser("render-test-d")
    args = ap.parse_args(argv)
    return {"train": cmd_train, "train-one": cmd_train_one, "evaluate": cmd_evaluate, "render": cmd_render,
            "test-read": cmd_test_read, "render-test": cmd_render_test, "test-read-d": cmd_test_read_d,
            "render-test-d": cmd_render_test_d}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
