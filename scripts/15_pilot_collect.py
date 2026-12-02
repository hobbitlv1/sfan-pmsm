#!/usr/bin/env python
"""Step 15 pilot collector: scores the pilot arms against the frozen baseline with the
pre-registered selection signals -> ``reports/step15_pilot_tables.md`` (+ ``.json``). Forward passes only, CPU.

    python -I scripts/15_pilot_collect.py                                  # every finished s15-* arm, seed 0
    python -I scripts/15_pilot_collect.py --arms s15-beta-ln3 --seeds 0 1 2
    python -I scripts/15_pilot_collect.py --arms s16-f0joint-mix10 s16-f0joint-dense5 --seeds 0 1 2 \
        --base v3d-rpos --arm-protocol f0                                  # the specification fold-C gates

Runs (``reports/runs/``): base = ``sfan__v3-dense__C__{oracle,cold}__dg-slew1__s{0,1,2}`` (the fold-C headline runs
of the frozen baseline); arm = ``sfan__<variant>__C__{oracle,cold}__dg-slew1__s<seed>``. ``--arms`` defaults to every
``sfan__s15-*__C__oracle__dg-slew1__s0`` folder whose ``done.json`` marks a complete run
(``thermal.train.logging.run_complete``) with every evaluation folder written; unfinished or failed runs are skipped
with a printed note. With ``--seeds`` an arm uses the seeds it has finished, and its own seed sd enters the threshold.
The run folders are only read (never written).

``--base`` (default ``v3-dense``) names the base variant (seeds 0-2, ``sfan__<base>__C__{oracle,cold}__dg-slew1__s{0,1,2}``).
``--arm-protocol`` (default ``oracle``): the arms' comparable start. ``f0`` (step 16; arms with a jointly
trained initializer): the arm-side signals of gates (i) and (iv) read the arm's ``f0`` folder, the backbone-only
comparison of the start uses init 'f0' on the arm side, the correction share is also computed under 'f0'
(``correction_share_f0``, checked against metrics.json), while the base keeps its ``oracle`` (lsq) folder and lsq init;
the arm's own lsq values are printed as context rows; the arms are judged by the four gates of §36.21
(``pilot.decide_f0_joint``) and the fold-D candidate is named (``pilot.fold_d_candidate``). Cold-side signals (the
{58, 71} rule, J, cold backbone-only) are the same under both protocols. Output: ``--out-md`` / ``--out-json``; their
defaults are the step-15 files for the default base and protocol, ``reports/step16_f0_joint_pilot.{md,json}`` under
``--arm-protocol f0`` and ``reports/step15_pilot_tables_base-<base>.{md,json}`` for another base under ``oracle`` (the
step-15 tables are never overwritten by a step-16 read).

Signals, decision rule and the test-split exclusion: ``thermal.eval.pilot`` (module docstring). Model loading as
``sfan_runner._load_base``; inputs as at training time (``run_context(base_spec_of(run)).prepare`` on the fold's
de-glitched profiles of ``load_fold_data``). The restart t0 of step 11 Part A are read from
``reports/step11_select.json`` and checked against the step-11 generator. Reproduction checks written to the JSON:
the stored ``correction_share`` and val-only ``backbone_only`` of the step-15 runs, the stored step-11 lsq restart rows
of the three base seeds, and ``oracle_restarts`` vs ``cold_restart_rows`` per restart.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Callable, Mapping, Sequence  # noqa: E402

import torch  # noqa: E402

torch.set_num_threads(2)

from thermal.data.load import REPO_ROOT  # noqa: E402
from thermal.eval import pilot as P  # noqa: E402
from thermal.eval.report import markdown_table  # noqa: E402
from thermal.train.fold_data import load_fold_data  # noqa: E402
from thermal.train.logging import RUNS_DIR, _jsonable, run_complete, run_failed  # noqa: E402
from thermal.train.sfan_runner import (TS_S, _load_base, base_spec_of, correction_share, run_context,  # noqa: E402
                                       state_layout_tag)

FOLD = "C"
DG_TAG = "dg-slew1"
BASE_VARIANT = "v3-dense"
BASE_SEEDS = (0, 1, 2)
OUT_MD = REPO_ROOT / "reports" / "step15_pilot_tables.md"
OUT_JSON = REPO_ROOT / "reports" / "step15_pilot_tables.json"
OUT_F0 = REPO_ROOT / "reports" / "step16_f0_joint_pilot"
OUT_SERIES = REPO_ROOT / "reports" / "step22_series_pilot"      # read once (refused when the JSON exists)
SELECT_JSON = REPO_ROOT / "reports" / "step11_select.json"
#: One-line descriptions (the specification pilot list).
TEXT = {
    BASE_VARIANT: "frozen baseline (sfan_v3d + V1, fold-C headline runs)",
    "s15-restart": "R-A restart-aware training, score A",
    "s15-restart-start": "R-A + v1-start term, score A",
    "s15-beta-ln3": "C2: β = ln 3 for every pole",
    "s15-beta-slow-ln3": "C2: β = ln 3 for poles k ≥ 5",
    "s15-corr-l2-001": "B1 negative control: corr-l2 λ 0.01",
    "s15-underhot05": "v1-under-hot λ 0.5 (expected null)",
    "v3d-rpos": "step-16 default model (sfan_v3d_rpos + V1, fold-C runs)",
    "s16-f0joint-mix10": "§36.21 jointly trained initializer, mix hidden 10",
    "s16-f0joint-dense5": "§36.21 jointly trained initializer, dense hidden 5 (ablation)",
    "s22-series-cu": "§66 series states on the copper channel (primary arm)",
    "s22-series-all": "§66 series states on all six loss channels (context arm)",
}
RULE_KEYS = ("rule", "rule_58", "rule_71", "cold_pooled_mse", "cold_mse_58", "cold_mse_71")
ORACLE_KEYS = ("oracle_pooled_mse", "oracle_mse_58", "oracle_mse_71", "oracle_rbi", "oracle_rbi_58", "oracle_rbi_71",
               "oracle_rbi_max")
J_KEYS = ("J", "J_start", "J_mid", "J_lsq") + P.BREAKDOWN_KEYS
SIGNAL_KEYS = RULE_KEYS + ORACLE_KEYS + J_KEYS + ("correction_share",) + P.BACKBONE_KEYS + P.FULL_KEYS
#: Extra arm signals under --arm-protocol f0 (step 16).
F0_SIGNAL_KEYS = P.F0_START_KEYS + ("correction_share_f0",) + P.F0_BACKBONE_KEYS + P.F0_FULL_KEYS


def log(msg: str) -> None:
    print(msg, flush=True)


def run_name(variant: str, init: str, seed: int) -> str:
    return f"sfan__{variant}__{FOLD}__{init}__{DG_TAG}__s{seed}"


def completeness(root: Path, variant: str, seed: int, extra: Sequence[str] = ()) -> tuple[bool, str]:
    """(complete, reason): the oracle (primary) folder holds a done.json of a finished run and every evaluation
    folder it lists (and the cold folder, and the folders of the ``extra`` inits, e.g. 'f0') holds per_profile.csv."""
    od = root / run_name(variant, "oracle", seed)
    if not od.is_dir():
        return False, "no run folder"
    if run_failed(od, warn=True):
        return False, "failed run (done.json status failed)"
    if not run_complete(od):
        return False, "not finished (no done.json)"
    done = json.loads((od / "done.json").read_text(encoding="utf-8"))
    listed = list(done.get("folders", []))
    for init in extra:
        if run_name(variant, init, seed) not in listed:
            return False, f"evaluation folder {run_name(variant, init, seed)} not listed in done.json"
    for f in listed + [run_name(variant, "cold", seed)]:
        if not (root / f / "per_profile.csv").exists():
            return False, f"evaluation folder {f} incomplete"
    return True, ""


def discover_arms(root: Path, notes: list[str]) -> list[str]:
    """Variants of every ``sfan__s15-*__C__oracle__dg-slew1__s0`` folder with a complete run."""
    arms = []
    for d in sorted(root.glob(f"sfan__s15-*__{FOLD}__oracle__{DG_TAG}__s0")):
        v = d.name.split("__")[1]
        ok, why = completeness(root, v, 0)
        if ok:
            arms.append(v)
        else:
            notes.append(f"{d.name}: {why}; skipped")
            log(f"note: {d.name}: {why}; skipped")
    return arms


# ----------------------------------------------------------------------------------------------
# one model (variant, seed)
# ----------------------------------------------------------------------------------------------
class DataCache:
    """Fold data per de-glitch tag (loaded once)."""

    def __init__(self) -> None:
        self._d: dict[str, Any] = {}

    def get(self, spec: Any) -> Any:
        tag = spec.dg.tag
        if tag not in self._d:
            data = load_fold_data(spec.fold, spec.dg)
            f = data.fold
            if tuple(f.hpo) != (58,) or tuple(f.val) != (71,) or {58, 71} & set(f.test):
                raise AssertionError(f"fold {f.name}: hpo {f.hpo}, val {f.val}, test {f.test} (expected 58 / 71)")
            self._d[tag] = data
        return self._d[tag]


def train_ids_of(spec: Any, data: Any) -> list[int]:
    """Training sessions of the run (as ``run_sfan``): spec.train_ids or the fold's, + val with train_on_val."""
    ids = tuple(spec.train_ids) if spec.train_ids is not None else tuple(data.fold.train)
    if getattr(spec, "train_on_val", False):
        ids = tuple(sorted(set(ids) | set(data.fold.val)))
    if set(ids) & set(data.fold.test):
        raise AssertionError(f"training ids overlap the test split {sorted(set(ids) & set(data.fold.test))}")
    return [int(p) for p in ids]


def model_signals(od: Path, variant: str, seed: int, cache: DataCache, t0s: Mapping[int, Sequence[int]],
                  protocol: str = "oracle") -> dict[str, Any]:
    """The model-based part of ``collect_model`` (forward passes on non-test data): the run's model and spec (checked),
    the correction share (and under 'f0' with protocol f0), the backbone-only signals (``BB_INITS`` or
    ``BB_INITS_F0``) on 58 and 71 and the restart probe J. Returns {'signals', 'bb', 'bb_inits', 'rows', 'n_train',
    'layout', 'spec'}."""
    model, _, _ = _load_base(od)
    if protocol == "f0" and not model.has_f0:
        raise AssertionError(f"{od.name}: --arm-protocol f0 needs a model with a jointly trained initializer")
    spec = base_spec_of(od)
    if spec.fold != FOLD or spec.dg.tag != DG_TAG or spec.variant != variant or int(spec.seed) != int(seed):
        raise AssertionError(f"{od.name}: spec fold {spec.fold} dg {spec.dg.tag} variant {spec.variant} seed {spec.seed}")
    data = cache.get(spec)
    prepare = run_context(spec).prepare
    train = [prepare(data.raw[p], p) for p in train_ids_of(spec, data)]
    probe = {p: prepare(data.raw[p], p) for p in sorted(P.RULE_PROFILES)}
    for p, inp in probe.items():
        if t0s[p] != P.step11_t0s(p, inp.length):
            raise AssertionError(f"profile {p}: step-11 t0 list does not match the generator for T = {inp.length}")

    sig: dict[str, float] = {"correction_share": correction_share(model, train)}
    bb_inits = P.BB_INITS_F0 if protocol == "f0" else P.BB_INITS
    bb = P.backbone_signals(model, probe, TS_S, inits=bb_inits)
    sig.update({k: bb[k] for k in P.BACKBONE_KEYS + P.FULL_KEYS})
    if protocol == "f0":
        sig["correction_share_f0"] = correction_share(model, train, init="f0")
        sig.update({k: bb[k] for k in P.F0_BACKBONE_KEYS + P.F0_FULL_KEYS})
    rows = []
    for p in sorted(P.RULE_PROFILES):
        rows += P.probe_restarts(model, probe[p], t0s[p], with_lsq=True)
    rs = P.restart_summary(rows)
    sig.update({k: rs[k] for k in J_KEYS})
    return {"signals": sig, "bb": bb, "bb_inits": bb_inits, "rows": rows, "restart_summary": rs,
            "n_train": len(train), "layout": state_layout_tag(model), "spec": spec}


def collect_model(root: Path, variant: str, seed: int, cache: DataCache, t0s: Mapping[int, Sequence[int]],
                  step11_rows: Mapping[tuple[int, int], float] | None, protocol: str = "oracle") -> dict[str, Any]:
    """Every signal, fact and reproduction check of one run (non-test data only). ``protocol`` 'f0' (step 16): also
    the start signals of the run's ``f0`` folder, the correction share and the backbone-only signals under init 'f0'
    (``F0_SIGNAL_KEYS``). Folder reads here, forward passes in ``model_signals``."""
    t_start = time.perf_counter()
    if protocol not in P.ARM_PROTOCOLS:
        raise ValueError(f"unknown protocol {protocol!r}")
    od, cd = root / run_name(variant, "oracle", seed), root / run_name(variant, "cold", seed)
    cold_rows, oracle_rows = P.read_nontest_rows(cd / "per_profile.csv"), P.read_nontest_rows(od / "per_profile.csv")
    sig: dict[str, float] = P.rule_signals(cold_rows, oracle_rows)
    fd = root / run_name(variant, "f0", seed)
    if protocol == "f0":
        sig.update(P.start_signals(P.read_nontest_rows(fd / "per_profile.csv"), "f0"))
    meta = P.read_run_meta(od / "metrics.json")
    tau = P.read_tau(od / "learned_constants.json")
    ms = model_signals(od, variant, seed, cache, t0s, protocol)
    sig.update(ms["signals"])
    bb, bb_inits, rows, rs, spec = ms["bb"], ms["bb_inits"], ms["rows"], ms["restart_summary"], ms["spec"]

    checks: dict[str, Any] = {
        "probe_check_max_abs_k": float(max(abs(r["pm_linf_robust"] - r["pm_linf_robust_check"]) for r in rows)),
        "n_train_sessions": ms["n_train"], "n_restarts": rs["n_restarts"], "n_start": rs["n_start"],
        "n_mid": rs["n_mid"]}
    stored_share = meta.get("correction_share")
    if stored_share is not None:
        checks["correction_share_stored"] = float(stored_share)
        checks["correction_share_abs_diff"] = abs(float(stored_share) - sig["correction_share"])
    if protocol == "f0":
        stored_f0 = meta.get("correction_share_f0")
        if stored_f0 is not None:
            checks["correction_share_f0_stored"] = float(stored_f0)
            checks["correction_share_f0_abs_diff"] = abs(float(stored_f0) - sig["correction_share_f0"])
    bbc = P.stored_backbone_check(meta.get("backbone_only"), bb, inits=bb_inits)
    if bbc is not None:
        checks["backbone_only_stored_71"] = bbc
    if step11_rows:
        d = [abs(step11_rows[(r["pid"], r["t0"])] - r["pm_linf_robust_lsq"]) for r in rows]
        checks["step11_lsq_max_abs_k"] = float(max(d))
        checks["step11_lsq_n"] = len(d)
    facts = {"best_epoch": meta.get("best_epoch"), "epochs_run": meta.get("epochs_run"),
             "train_time_s": meta.get("train_time_s"), "n_params": meta.get("n_params"),
             "n_state": meta.get("n_state"), "stopped_early": meta.get("stopped_early"),
             "best_val_score": meta.get("best_val_score"), "state_layout_stored": meta.get("state_layout"),
             "state_layout_model": ms["layout"], "restart_windows": bool(getattr(spec, "restart_windows", False)),
             "select_score": getattr(spec, "select_score", "base")}
    log(f"[{od.name}] rule {sig['rule']:.3f}  J {sig['J']:.3f}  share {sig['correction_share']:.4f}  "
        + (f"share f0 {sig['correction_share_f0']:.4f}  f0 pooled MSE {sig['f0_pooled_mse']:.3f}  "
           if protocol == "f0" else "")
        + f"bb cold rbi {sig['bb_cold_rbi']:.3f}  ({time.perf_counter() - t_start:.0f} s)")
    out = {"run": od.name, "cold_run": cd.name, "variant": variant, "seed": int(seed), "signals": sig,
           "facts": facts, "tau": tau, "checks": checks, "restarts": rows, "backbone_per_profile": bb["per_profile"]}
    if protocol == "f0":
        out["f0_run"] = fd.name
    return out


# ----------------------------------------------------------------------------------------------
# tables
# ----------------------------------------------------------------------------------------------
def fmt(x: Any, nd: int = 3) -> str:
    if x is None:
        return "-"
    x = float(x)
    if math.isnan(x):
        return "-"
    if math.isinf(x):
        return "inf"
    return f"{x:.{nd}f}"


def fms(s: Mapping[str, Any], nd: int = 3) -> str:
    """mean ± sd (sd only with more than one seed)."""
    if len(s["values"]) > 1:
        return f"{fmt(s['mean'], nd)} ± {fmt(s['sd'], nd)}"
    return fmt(s["mean"], nd)


def fdiff(c: Mapping[str, Any], nd: int = 3) -> str:
    d = c["diff"]
    return "-" if not math.isfinite(d) else f"{d:+.{nd}f}"


def label(v: str, seeds: Sequence[int], base_variant: str = BASE_VARIANT, note: str = "") -> str:
    s = ",".join(str(x) for x in seeds)
    return f"{'**base** ' if v == base_variant else ''}`{v}` (s{s}){note}"


def series_read(arms: Sequence[str] | None) -> bool:
    """True for a step-22 read: every named arm is a series arm."""
    return bool(arms) and all(v in P.SERIES_ARMS for v in arms)


def output_paths(base_variant: str, protocol: str, out_md: Path | None, out_json: Path | None,
                 arms: Sequence[str] | None = None) -> tuple[Path, Path]:
    """--out-md / --out-json, else the defaults (module docstring): the step-15 files for the default base and
    protocol, ``OUT_F0`` under the f0 protocol, ``OUT_SERIES`` for a step-22 read (every arm a series arm),
    ``step15_pilot_tables_base-<base>`` otherwise."""
    if protocol == "f0":
        md, js = OUT_F0.with_suffix(".md"), OUT_F0.with_suffix(".json")
    elif series_read(arms):
        md, js = OUT_SERIES.with_suffix(".md"), OUT_SERIES.with_suffix(".json")
    elif base_variant != BASE_VARIANT:
        stem = REPO_ROOT / "reports" / f"step15_pilot_tables_base-{base_variant}"
        md, js = stem.with_suffix(".md"), stem.with_suffix(".json")
    else:
        md, js = OUT_MD, OUT_JSON
    return (out_md if out_md is not None else md), (out_json if out_json is not None else js)


def arm_view(m: Mapping[str, Any]) -> dict[str, Any]:
    """An arm's table entry on its comparable start: the summary keyed by the base keys, each holding the arm key of
    ``m['key_map']`` (``pilot.protocol_map``; empty under the oracle protocol: the entry itself)."""
    km = m.get("key_map") or {}
    if not km:
        return dict(m)
    return {**m, "summary": {k: m["summary"][km.get(k, k)] for k in SIGNAL_KEYS}}


def tables(base: Mapping[str, Any], arms: Mapping[str, Any], checks: Mapping[str, Any],
           base_variant: str = BASE_VARIANT, protocol: str = "oracle") -> list[str]:
    bs = base["summary"]
    f0p = protocol == "f0"
    L: list[str] = []
    models = [(base_variant, base)] + [(v, arm_view(a)) for v, a in arms.items()]
    # step 16: each arm's own lsq values against the base (context rows, never a gate)
    ctx = [(v, {**a, "compare": a.get("compare_context")}) for v, a in arms.items()] if f0p else []
    ctx_note = " — own `oracle` (lsq) folder, context"

    def row(v: str, m: Mapping[str, Any], cells: Callable[[Mapping[str, Any], Mapping[str, Any] | None], list[str]],
            note: str = ""):
        return [label(v, m["seeds"], base_variant, note)] + cells(m["summary"], m.get("compare"))

    # 1. {58, 71} rule
    rows = []
    for v, m in models:
        s, c = m["summary"], m.get("compare")
        r = [label(v, m["seeds"], base_variant), fms(s["rule_58"]), fms(s["rule_71"]), fms(s["rule"])]
        r += [fdiff(c["rule"]), fmt(c["rule"]["threshold"]), c["rule"]["class"]] if c else ["", "", ""]
        r += [fms(s["cold_pooled_mse"])]
        if c:
            tb = m["rule_tiebreak"]
            r += [fdiff(c["cold_pooled_mse"]), ("tie (< 0.1 K), MSE decides: " if tb["tie"] else "") +
                  f"{'arm' if tb['winner'] == 'arm' else 'base'} first"]
        else:
            r += ["", ""]
        rows.append(r)
    L += ["## 1. The {58, 71} rule (cold init, pm robust L∞ after the 20-min burn-in) [K]", "",
          "Rule = mean of 58 (hpo) and 71 (val), `cold` folders; Δ = arm − base; thr = max(base sd, arm sd); "
          "tie-breaker (|Δ rule| < 0.1 K) = pooled cold-init pm MSE over {58, 71} [K²].", "",
          markdown_table(["model", "58", "71", "rule", "Δ", "thr", "class", "cold pooled MSE", "Δ MSE",
                          "§20 ranking vs base"], rows), ""]

    # 2. oracle
    def c2(s, c):
        out = [fms(s["oracle_pooled_mse"])]
        out += ([fdiff(c["oracle_pooled_mse"]), fmt(c["oracle_pooled_mse"]["threshold"]),
                 c["oracle_pooled_mse"]["class"]] if c else ["", "", ""])
        out += [fms(s["oracle_rbi_58"]), fms(s["oracle_rbi_71"]), fms(s["oracle_rbi"])]
        out += ([fdiff(c["oracle_rbi"]), fmt(c["oracle_rbi"]["threshold"]), c["oracle_rbi"]["class"]] if c
                else ["", "", ""])
        return out + [fms(s["oracle_rbi_max"])]
    if f0p:
        L += ["## 2. Comparable start on {58, 71}: gates (i) and (iv) — base `oracle` (lsq) folders, arms `f0` folders",
              "", "Pooled pm MSE [K²] (gate i) and pm robust L∞ after burn-in [K] (gate iv: mean of 58 and 71; max "
              "for reference). The base reads its `oracle` (lsq) folders, every arm its `f0` folders (its comparable "
              "start, plan §36.21); Δ = arm − base. Rows marked *context*: the arm's own `oracle` (lsq) folder against "
              "the base (reported, not a gate).", ""]
    else:
        L += ["## 2. Oracle-lsq (T2) on {58, 71}: gates (i) and (iv)", "",
              "Pooled pm MSE [K²] (gate i) and pm robust L∞ after burn-in [K] (gate iv: mean of 58 and 71; max for "
              "reference), `oracle` folders.", ""]
    L += [markdown_table(["model", "pooled MSE", "Δ", "thr", "class", "rbi 58", "rbi 71", "rbi mean", "Δ", "thr",
                          "class", "rbi max"],
                         [row(v, m, c2) for v, m in models] + [row(v, m, c2, ctx_note) for v, m in ctx]), ""]

    # 3. restart probe J
    def c3(s, c):
        out = [fms(s["J"])]
        out += [fdiff(c["J"]), fmt(c["J"]["threshold"]), c["J"]["class"]] if c else ["", "", ""]
        out += [fms(s["J_start"]), fms(s["J_mid"])]
        out += [fdiff(c["J_start"]), fdiff(c["J_mid"])] if c else ["", ""]
        return out + [fms(s["J_lsq"])]
    n = checks["n_restarts"]
    L += ["## 3. Restart probe J (gate ii): cold restarts on 58 and 71, pm robust L∞ over the 30-min window [K]", "",
          f"{n['total']} restarts per model ({n['start']} at t0 = 0, {n['mid']} mid-session at the step-11 Part A "
          "random t0); J = mean over all; J lsq = the same windows from the lsq oracle state at t0 (reference, "
          "not a gate).", "",
          markdown_table(["model", "J", "Δ", "thr", "class", "J t0 = 0", "J mid", "Δ t0 = 0", "Δ mid", "J lsq (ref)"],
                         [row(v, m, c3) for v, m in models]), ""]

    # 4. startup breakdown
    def c4(s, c):
        out = []
        for k in P.BREAKDOWN_KEYS:
            out.append(fms(s[k], 2) + (f" ({fdiff(c[k], 2)})" if c else ""))
        return out
    names = {"mae": "MAE", "max_abs": "max \\|e\\|", "max_under": "max under"}
    hdr = [f"{w} min {names[m]}" for w in P.BREAKDOWN_WINDOWS for m in P.BREAKDOWN_METRICS]
    L += ["## 4. Startup breakdown of the cold restarts (§36.1) [K]", "",
          "Mean over the restarts of rotor MAE, max |e| and max under-prediction (robust convention) in "
          "[0, 1), [1, 5), [5, 20) min after the restart; arms: (Δ to the base mean).", "",
          markdown_table(["model"] + hdr, [row(v, m, c4) for v, m in models]), ""]

    # 5. correction share
    def c5(s, c, key: str = "correction_share"):
        r = s[key]["mean"] / bs["correction_share"]["mean"]
        return [fms(s[key], 4), f"{r:.3f}", "yes" if r <= P.SHARE_FACTOR else "**no**"]
    rows = [row(v, m, c5) for v, m in models]
    if f0p:
        rows += [[label(v, a["seeds"], base_variant, " — under f0")] + c5(a["summary"], None, "correction_share_f0")
                 for v, a in arms.items()]
    L += ["## 5. Correction share (gate iii): mean over the 62 fold-C training sessions (lsq) of "
          "mean_t |c̄_pm,t| / r_max", ""]
    if f0p:
        L += ["Arms also under their f0 start (rows *under f0*); §36.21: the lsq share and the f0 share each "
              "≤ 1.5 × the base's lsq mean.", ""]
    L += [markdown_table(["model", "share", "ratio to base mean", "≤ 1.5 × base"], rows), ""]

    # 6. backbone-only
    def c6(s, c):
        out = [fms(s[k]) + (f" ({fdiff(c[k])})" if c else "") for k in P.BACKBONE_KEYS]
        if c:
            w = [k for k in P.BACKBONE_KEYS if c[k]["class"] == P.WORSE]
            b = [k for k in P.BACKBONE_KEYS if c[k]["class"] == P.BETTER]
            out.append(("worse: " + ", ".join(w) if w else "none worse") + ("; better: " + ", ".join(b) if b else ""))
        else:
            out.append("")
        return out + [fms(s["full_cold_mae"]), fms(s["full_lsq_mae"])]
    if f0p:
        L += ["## 6. Backbone only (gate iii): corrections zeroed (`SFANOutput.y_lin`), 58 and 71 [K]", "",
              "Mean over 58 and 71 of the rotor MAE, max |e| and robust L∞ after burn-in under the cold init and "
              "under the comparable start (*start* = lsq for the base, f0 for the arms; the class names keep the "
              "base's keys `bb_lsq_*`); arms: (Δ). Rows marked *context*: the arm under lsq. The last two columns: the "
              "full model's MAE on the same pass.", "",
              markdown_table(["model", "cold MAE", "cold max \\|e\\|", "cold rbi", "start MAE", "start max \\|e\\|",
                              "start rbi", "classes", "full cold MAE", "full start MAE"],
                             [row(v, m, c6) for v, m in models] + [row(v, m, c6, ctx_note) for v, m in ctx]), ""]
    else:
        L += ["## 6. Backbone only (gate iii): corrections zeroed (`SFANOutput.y_lin`), 58 and 71 [K]", "",
              "Mean over 58 and 71 of the rotor MAE, max |e| and robust L∞ after burn-in under the cold and the lsq "
              "init; arms: (Δ). The last two columns: the full model's MAE on the same pass.", "",
              markdown_table(["model", "cold MAE", "cold max \\|e\\|", "cold rbi", "lsq MAE", "lsq max \\|e\\|",
                              "lsq rbi", "classes", "full cold MAE", "full lsq MAE"],
                             [row(v, m, c6) for v, m in models]), ""]

    # 7. run facts
    rows = []
    for v, m in models:
        for d in m["per_seed"]:
            f, t = d["facts"], d["tau"]
            beta = (f"{t['beta']:.4f}" if t.get("beta") is not None else "-") + \
                (f"; slow {t['beta_slow']:.4f} from k = {t['beta_slow_from']}" if t.get("beta_slow") is not None else "")
            rows.append([f"`{v}` s{d['seed']}", str(f["best_epoch"]), str(f["epochs_run"]),
                         fmt(float(f["train_time_s"]) / 60.0, 0) if f["train_time_s"] is not None else "-",
                         str(f["n_params"]), str(f["state_layout_stored"] or "(absent)"), str(f["state_layout_model"]),
                         beta])
    L += ["## 7. Run facts", "",
          markdown_table(["run", "best epoch", "epochs run", "train [min]", "params", "state_layout (stored)",
                          "state_layout (model)", "β"], rows), ""]

    # 8. scheduled tau
    rows = []
    for v, m in models:
        for d in m["per_seed"]:
            t = d["tau"]
            K = len(t["tau_0rpm_s"])
            rows.append([f"`{v}` s{d['seed']}"] + [f"{t['tau_0rpm_s'][k]:.0f} / {t['tau_6000rpm_s'][k]:.0f}"
                                                   for k in range(K)])
            rows.append(["  bounds"] +
                        [f"[{t['tau_bounds_s']['min'][k]:.0f}, {t['tau_bounds_s']['max'][k]:.0f}]" for k in range(K)])
    K = len(models[0][1]["per_seed"][0]["tau"]["tau_0rpm_s"])
    L += ["## 8. Scheduled time constants (learned_constants.json) [s]", "",
          "Per pole k = 0 … 7: τ at 0 rpm / τ at 6,000 rpm (coolant 40 °C, other φ channels 0; "
          "`tau_at_speed_s`); second line: the scheduling bounds τ0·exp(∓β_k). The coolant range 20–80 °C at "
          "both speeds is in the JSON. (`tau_observed_s` is not read: it is computed on the test profiles.)", "",
          markdown_table(["run"] + [f"k = {k}" for k in range(K)], rows), ""]
    return L


def verdict_table(arms: Mapping[str, Any], base_variant: str = BASE_VARIANT, protocol: str = "oracle",
                  fold_d: Mapping[str, Any] | None = None) -> list[str]:
    f0p = protocol == "f0"
    rows = []
    for v, a in arms.items():
        d = a["decision"]
        tb = d["rule_tiebreak"]
        g = d.get("gates")
        gate = (lambda k: ("pass" if g[k] else "**fail**") if g else "")
        if g and f0p:
            share = "".join(f" (share {x})" for x in ("lsq", "f0") if not g[f"iii_share_{x}"])
        else:
            share = " (share)" if g and not g["iii_share"] else ""
        rows.append([f"`{v}` (s{','.join(map(str, a['seeds']))})", d["rule_class"],
                     ("tie → " if tb["tie"] else "") + tb["winner"], d["J_class"],
                     "yes" if d["eliminated"] else "no", gate("i"), gate("ii"),
                     (gate("iii") + (f" (bb {', '.join(g['backbone_failed'])})" if g and g["backbone_failed"] else "")
                      + share) if g else "", gate("iv"), d["verdict"]])
    table = markdown_table(["arm", "rule", "§20 ranking", "J", "eliminated", "(i)", "(ii)", "(iii)", "(iv)",
                            "verdict"], rows, align="l" * 10)
    if series_read(list(arms)):
        prim = []
        for v, a in arms.items():
            g = a["decision"]["gates"]["primary"]
            c = a["compare"][g["key"]]
            prim.append([f"`{v}`", f"{c['arm_mean']:.4f} ± {c['arm_sd']:.4f}", f"{c['base_mean']:.4f} ± {c['base_sd']:.4f}",
                         f"{c['diff']:+.4f}", f"{c['threshold']:.4f}", g["class"],
                         "yes" if a["decision"]["advance"] else "no"])
        ptab = markdown_table(["arm", "arm (mean ± sd)", "base (mean ± sd)", "Δ", "threshold", "class", "advances"],
                              prim, align="l" * 7)
        return ["## 9. Verdicts: the four fold-C gates of plan §66 and the one primary signal (the §34 larger-sd rule)",
                "", f"Both sides are read under lsq (`oracle` folders, init oracle-lsq) and cold; base `{base_variant}`. "
                "(i) pooled pm MSE on {58, 71} under lsq not worse; (ii) J not worse (cold restarts); (iii) every "
                "backbone-only signal not worse (three metrics under cold and under lsq) AND the correction share "
                "≤ 1.5 × the base mean; (iv) robust L∞ after burn-in on {58, 71} under lsq not worse. Pass = all "
                f"four. Primary signal: `{P.SERIES_PRIMARY}`, the rotor MAE [K] of the linear part alone under lsq on "
                f"{{58, 71}}. Only `{P.SERIES_ADVANCE_ARM}` can advance to the fold-D read, and only with all four "
                "gates passed and the primary signal better. With no true difference the rule declares \"better\" in "
                "14.6 % and \"worse\" in 14.6 % of comparisons (step 21): a failed gate among nine comparisons is not "
                "evidence that a series state harms.", "", table, "", "Primary signal:", "", ptab, ""]
    if not f0p:
        return ["## 9. Verdicts (provisional: seed-0 pilot; a single-seed arm is compared with the base's seed sd)", "",
                "Rule / J class: the §36 convention (|Δ| > max seed sd). §20 ranking: the rule with its 0.1-K "
                "tie-breaker (reported; the elimination uses the class). Elimination (§36.5): worse on both the rule "
                "and J. Gates (§36.2) apply to the R-A arms only and decide them.", "", table, ""]
    out = ["## 9. Verdicts: the four fold-C gates of plan §36.21 (the §34 larger-sd rule)", "",
           f"Protocols: the base `{base_variant}` is read under lsq (its `oracle` folders, init oracle-lsq) and cold; "
           "every arm under its comparable start f0 (its `f0` folders, init f0) and cold. (i) comparable-start pooled "
           "pm MSE on {58, 71} not worse (arm f0 against base lsq); (ii) J not worse (cold restarts on both sides); "
           "(iii) every backbone-only signal not worse (cold against cold, arm f0 against base lsq) AND the arm's "
           "correction share under lsq and under f0 each ≤ 1.5 × the base's lsq mean; (iv) comparable-start robust "
           "L∞ after burn-in on {58, 71} not worse (arm f0 against base lsq). Pass = all four. The §36.5 "
           "elimination is reported; the gates decide. The arms' own lsq values are context only.", "", table, ""]
    if fold_d is not None:
        out += [f"**Fold D (§36.21: one candidate, order {', '.join(f'`{v}`' for v in fold_d['order'])}):** "
                f"{fold_d['text']}.", ""]
    return out


def checks_section(checks: Mapping[str, Any], base: Mapping[str, Any], arms: Mapping[str, Any],
                   base_variant: str = BASE_VARIANT, protocol: str = "oracle") -> list[str]:
    f0p = protocol == "f0"
    rows = []
    for v, m in [(base_variant, base)] + list(arms.items()):
        for d in m["per_seed"]:
            c = d["checks"]
            bb = c.get("backbone_only_stored_71")
            r = [f"`{v}` s{d['seed']}", f"{c['probe_check_max_abs_k']:.2e}",
                 f"{c['step11_lsq_max_abs_k']:.2e}" if "step11_lsq_max_abs_k" in c else "-",
                 f"{c['correction_share_abs_diff']:.2e}" if "correction_share_abs_diff" in c else "(not stored)"]
            if f0p:
                r.append(f"{c['correction_share_f0_abs_diff']:.2e}" if "correction_share_f0_abs_diff" in c else
                         ("(not stored)" if v != base_variant else "-"))
            rows.append(r + [f"{bb['max_abs_diff']:.2e}" if bb else "(not stored)"])
    hdr = ["run", "J: oracle_restarts vs cold_restart_rows, max \\|Δ\\| [K]", "step-11 lsq rows, max \\|Δ\\| [K]",
           "correction_share vs metrics.json, \\|Δ\\|"]
    if f0p:
        hdr.append("correction_share_f0 vs metrics.json, \\|Δ\\|")
    hdr.append("backbone_only (71) vs metrics.json, max \\|Δ\\|")
    return ["## 10. Reproduction checks", "",
            f"* Restart t0: {checks['t0_source']}", "",
            markdown_table(hdr, rows), ""]


# ----------------------------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", nargs="*", default=None, help="variant names (default: every finished s15-* arm)")
    ap.add_argument("--seeds", nargs="*", type=int, default=[0], help="arm seeds (default 0)")
    ap.add_argument("--base", default=BASE_VARIANT, help="base variant, seeds 0-2 (default %(default)s)")
    ap.add_argument("--arm-protocol", default="oracle", choices=P.ARM_PROTOCOLS,
                    help="the arms' comparable start: oracle (lsq, default) or f0 (plan §36.21)")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--runs-root", type=Path, default=RUNS_DIR)
    ap.add_argument("--out-md", type=Path, default=None, help="default: see the module docstring")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    t_start = time.perf_counter()
    root = Path(args.runs_root)
    base_v, protocol = str(args.base), str(args.arm_protocol)
    f0p = protocol == "f0"
    out_md, out_json = output_paths(base_v, protocol, args.out_md, args.out_json, args.arms)
    if series_read(args.arms) and args.out_json is None and out_json.exists():
        raise SystemExit(f"{out_json} exists: the step-22 fold-C read (plan §66) was made once and is not repeated")
    extra = ("f0",) if f0p else ()
    notes: list[str] = []

    for s in BASE_SEEDS:
        ok, why = completeness(root, base_v, s)
        if not ok:
            raise SystemExit(f"base run {run_name(base_v, 'oracle', s)}: {why}")
    arm_names = discover_arms(root, notes) if args.arms is None else list(args.arms)
    arm_seeds: dict[str, list[int]] = {}
    for v in arm_names:
        if v == base_v:
            continue
        seeds = []
        for s in args.seeds:
            ok, why = completeness(root, v, s, extra)
            if ok:
                seeds.append(int(s))
            else:
                notes.append(f"{run_name(v, 'oracle', s)}: {why}; skipped")
                log(f"note: {run_name(v, 'oracle', s)}: {why}; skipped")
        if seeds:
            arm_seeds[v] = seeds
        else:
            notes.append(f"{v}: no complete seed among {args.seeds}; arm skipped")
            log(f"note: {v}: no complete seed among {args.seeds}; arm skipped")

    select = json.loads(SELECT_JSON.read_text(encoding="utf-8"))
    t0s = P.stored_step11_t0s(select)
    cache = DataCache()

    def collect(v: str, seeds: Sequence[int], step11: bool, proto: str = "oracle") -> dict[str, Any]:
        per = [collect_model(root, v, s, cache, t0s,
                             P.stored_step11_rows(select, run_name(v, "oracle", s)) if step11 else None, proto)
               for s in seeds]
        keys = SIGNAL_KEYS + (F0_SIGNAL_KEYS if proto == "f0" else ())
        return {"variant": v, "text": TEXT.get(v, v), "seeds": list(seeds), "per_seed": per, "protocol": proto,
                "summary": P.summarize([d["signals"] for d in per], keys)}

    base = collect(base_v, BASE_SEEDS, True)
    key_map = P.protocol_map(protocol)
    arms: dict[str, Any] = {}
    for v, seeds in arm_seeds.items():
        a = collect(v, seeds, False, protocol)
        a["key_map"] = dict(key_map)
        a["compare"] = {k: P.compare(a["summary"][key_map.get(k, k)]["values"], base["summary"][k]["values"])
                        for k in SIGNAL_KEYS}
        a["rule_tiebreak"] = P.rule_tiebreak(a["summary"]["rule"]["mean"], base["summary"]["rule"]["mean"],
                                             a["summary"]["cold_pooled_mse"]["mean"],
                                             base["summary"]["cold_pooled_mse"]["mean"])
        if f0p:
            a["compare_context"] = {k: P.compare(a["summary"][k]["values"], base["summary"][k]["values"])
                                    for k in SIGNAL_KEYS}
            a["compare_context"]["correction_share_f0"] = P.compare(a["summary"]["correction_share_f0"]["values"],
                                                                    base["summary"]["correction_share"]["values"])
            a["decision"] = P.decide_f0_joint(v, a["compare"], a["summary"]["correction_share"]["mean"],
                                              a["summary"]["correction_share_f0"]["mean"],
                                              base["summary"]["correction_share"]["mean"], a["rule_tiebreak"])
        elif v in P.SERIES_ARMS:                                    # four gates + one primary signal
            a["decision"] = P.decide_series(v, a["compare"], a["summary"]["correction_share"]["mean"],
                                            base["summary"]["correction_share"]["mean"], a["rule_tiebreak"])
        else:
            ra = v in P.RESTART_ARMS or any(d["facts"]["restart_windows"] for d in a["per_seed"])
            a["decision"] = P.decide(v, a["compare"], a["summary"]["correction_share"]["mean"],
                                     base["summary"]["correction_share"]["mean"], a["rule_tiebreak"], restart_arm=ra)
        arms[v] = a
    fold_d = P.fold_d_candidate({v: a["decision"] for v, a in arms.items()}) if f0p else None

    c0 = base["per_seed"][0]["checks"]
    checks = {"t0_source": ("read from `reports/step11_select.json` (A.restarts, signal probe, rule lsq; one list per "
                            "profile, identical for the three base seeds) and equal to the step-11 generator "
                            "(`scripts/11_start_rule.py` `restart_t0s`: t0 = 0 + 40 draws of "
                            "`default_rng(11000 + pid).integers(600, T − 3600)`, sorted)"),
              "t0s": {str(p): v for p, v in t0s.items()},
              "n_restarts": {"total": c0["n_restarts"], "start": c0["n_start"], "mid": c0["n_mid"]}}
    stamp = time.strftime("%Y-%m-%d %H:%M %Z")
    if f0p:
        md = [f"# Step 16 (plan §36.21): fold-C gates of the jointly trained initializer against `{base_v}`", "",
              f"Generated {stamp} by `scripts/15_pilot_collect.py --base {base_v} --arm-protocol f0` (definitions in "
              f"`src/thermal/eval/pilot.py`). Base = `sfan__{base_v}__C__{{oracle,cold}}__dg-slew1__s{{0,1,2}}` "
              "(mean ± sd, ddof 0), read under lsq (`oracle` folders) and cold; arms = "
              "`sfan__<variant>__C__{oracle,cold,f0}__dg-slew1__s<seed>`, read under their comparable start f0 (`f0` "
              "folders) and cold, their own lsq (`oracle` folders) as context. Every number is on the non-test "
              "profiles only (58 = hpo, 71 = val, the fold-C training sessions for the correction share); no "
              "test-split row or test aggregate of any run is read. Lower is better for every error signal; "
              "class = better / worse / indistinguishable when |Δ| exceeds the larger of the two seed sds.", ""]
    elif series_read(list(arms)):
        md = [f"# Step 22 (plan §66): fold-C gates of the series-state arms against `{base_v}`", "",
              f"Generated {stamp} by `scripts/15_pilot_collect.py --arms {' '.join(arms)} --base {base_v}` "
              "(definitions in `src/thermal/eval/pilot.py`). Base = "
              f"`sfan__{base_v}__C__{{oracle,cold}}__dg-slew1__s{{0,1,2}}` (mean ± sd, ddof 0); arms = "
              "`sfan__<variant>__C__{oracle,cold}__dg-slew1__s<seed>`; both sides read under lsq and cold. Every "
              "number is on the non-test profiles only (58 = hpo, 71 = val, the fold-C training sessions for the "
              "correction share); no test-split row or test aggregate of any run is read. Lower is better for every "
              "error signal; class = better / worse / indistinguishable when |Δ| exceeds the larger of the two seed "
              "sds.", ""]
    else:
        md = ["# Step 15 pilot tables: arms vs the frozen baseline on the pre-registered non-test signals", "",
              f"Generated {stamp} by `scripts/15_pilot_collect.py` (plan §36.2, §36.5, §36.7; definitions in "
              f"`src/thermal/eval/pilot.py`). Base = `sfan__{base_v}__C__{{oracle,cold}}__dg-slew1__s{{0,1,2}}` "
              "(mean ± sd, ddof 0); arms = `sfan__<variant>__C__{oracle,cold}__dg-slew1__s<seed>`. Every number is on "
              "the non-test profiles only (58 = hpo, 71 = val, the fold-C training sessions for the correction share); "
              "no test-split row or test aggregate of any run is read. Lower is better for every error signal; "
              "class = better / worse / indistinguishable when |Δ| exceeds the larger of the two seed sds.", ""]
    if notes:
        md += ["Skipped: " + "; ".join(notes) + ".", ""]
    md += tables(base, arms, checks, base_v, protocol) + verdict_table(arms, base_v, protocol, fold_d) \
        + checks_section(checks, base, arms, base_v, protocol)
    md += [f"Runtime {time.perf_counter() - t_start:.0f} s, {args.threads} torch threads.", ""]
    out_md.write_text("\n".join(md), encoding="utf-8")

    doc = {"generated": stamp, "command": " ".join(sys.argv), "threads": args.threads,
           "settings": {"fold": FOLD, "base_variant": base_v, "base_seeds": list(BASE_SEEDS),
                        "arm_protocol": protocol, "key_map": dict(key_map),
                        "rule_profiles": {str(k): v for k, v in P.RULE_PROFILES.items()}, "tie_k": P.TIE_K,
                        "share_factor": P.SHARE_FACTOR, "horizon_s": P.STEP11_HORIZON_S,
                        "restart_arms": list(P.RESTART_ARMS), "signal_keys": list(SIGNAL_KEYS)},
           "checks": checks, "notes": notes, "base": base, "arms": arms,
           "verdicts": {v: a["decision"] for v, a in arms.items()}}
    if fold_d is not None:
        doc["fold_d"] = fold_d
    out_json.write_text(json.dumps(_jsonable(doc), indent=1) + "\n", encoding="utf-8")
    log(f"wrote {out_md} and {out_json} ({time.perf_counter() - t_start:.0f} s)")
    b = base["summary"]
    log(f"base {base_v}: rule {fms(b['rule'])}  J {fms(b['J'])}  share {fms(b['correction_share'], 4)}  "
        f"bb cold rbi {fms(b['bb_cold_rbi'])}  bb lsq rbi {fms(b['bb_lsq_rbi'])}")
    for v, a in arms.items():
        d = a["decision"]
        log(f"{v}: {d['verdict']}  (rule {d['rule_class']}, J {d['J_class']}"
            + (f", gates {{{', '.join(k + ': ' + str(d['gates'][k]) for k in ('i', 'ii', 'iii', 'iv'))}}}"
               if d.get("gates") else "") + ")")
    if fold_d is not None:
        log(fold_d["text"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
