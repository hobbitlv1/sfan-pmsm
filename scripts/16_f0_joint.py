#!/usr/bin/env python
"""Step 16 gate (v): the fold-D read of the jointly trained initializer, done once.

    python -I scripts/16_f0_joint.py read-d [--candidate s16-f0joint-mix10] [--base v3d-rpos] [--seeds 0 1 2]
                                            [--runs-root reports/runs] [--dry-run]
    python -I scripts/16_f0_joint.py render                     # the markdown again from the JSON

``read-d`` reads, per seed, the candidate's ``f0``, ``oracle`` (lsq) and ``cold`` folders and the base's ``oracle``
(lsq), ``cold`` and ``oracle-f0rest`` folders on fold D (``thermal.eval.f0_joint``: plan, completeness, decision rule)
and writes ``reports/step16_f0_joint_foldD.{json,md}``. Order: ``--dry-run`` lists the folders and their completeness
and stops (nothing is loaded or written; allowed after the read); a real read is refused when the JSON exists (read
once); then every folder is checked for completeness (the two done.json files and the files of every folder) before
anything is opened; then the run specs (config.yaml: variant, fold D, seed; the candidate trained from its f0 start,
``f0_joint`` in its model config); then the fold-D rotor labels from the cache and the rows
(``f0_fold_d.folder_rows``: fold-D test rows only, the label and stored-metric checks). No model is run: every
prediction was written by the training runs (and by ``scripts/15_f0_rest.py test-read-d`` for the base's f0-rest).
The decision (the §34 larger-sd rule, three seeds a side): (v-a) candidate f0 against base lsq, D1-D4 of §36.14 A;
(v-b) candidate f0 against base f0-rest on the first-20-min pm MAE and the pm raw L∞; context: candidate lsq against
base lsq (D1-D4) and candidate cold against base cold (pooled pm MSE, pm raw L∞).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from thermal.data.load import REPO_ROOT
from thermal.eval import confirm as C
from thermal.eval import f0_fold_d as FD
from thermal.eval import f0_joint as F
from thermal.eval.report import markdown_table
from thermal.train.logging import RUNS_DIR, _jsonable

OUT_JSON = REPO_ROOT / "reports" / "step16_f0_joint_foldD.json"
OUT_MD = REPO_ROOT / "reports" / "step16_f0_joint_foldD.md"
SIDE_TEXT = {"cand": "candidate", "base": "base"}
INIT_TEXT = {("cand", "f0"): "**f0 (joint)**", ("cand", "oracle"): "lsq", ("cand", "cold"): "cold",
             ("base", "oracle"): "lsq", ("base", "cold"): "cold", ("base", FD.TAG): "f0-rest"}
#: Keys of the per-seed table (the gate keys of (v-a), (v-b) and the cold context).
SEED_KEYS: tuple[str, ...] = ("linf_max", "first20_mae", "pooled_mse", "t4_pooled_mse", "pooled_mse_025",
                              "t4_pooled_mse_025", "t4_linf_max", "rbi_max")


def log(msg: str) -> None:
    print(msg, flush=True)


def stamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M %Z")


def sides(plan_item: Mapping[str, Any]) -> list[tuple[str, str, Mapping[str, str]]]:
    """(side, variant, {tag: label}) of one plan item."""
    return [("cand", plan_item["candidate"], F.CAND_INITS), ("base", plan_item["base"], F.BASE_INITS)]


# ----------------------------------------------------------------------------------------------
# read-d
# ----------------------------------------------------------------------------------------------
def dry_run(root: Path, plan: Sequence[Mapping[str, Any]]) -> int:
    """The folders the read would read and their completeness (existence only; nothing loaded or written)."""
    log(f"[read-d] dry run: nothing is loaded or written (runs {root})")
    log(f"  {OUT_JSON}: " + ("EXISTS, the read is done (a real run is refused)" if OUT_JSON.exists() else "absent"))
    for it in plan:
        log(f"  seed {it['seed']}")
        for side, _, inits in sides(it):
            for tag, lab in inits.items():
                name = it["folders"][side][tag]
                miss = [f for f in F.FOLDER_FILES if not (root / name / f).exists()]
                log(f"    read    {name}  ({SIDE_TEXT[side]} {lab}; "
                    + ("files present" if not miss else f"missing {', '.join(miss)}") + ")")
    probs = F.completeness_problems(root, plan)
    log("  completeness: " + ("complete" if not probs else f"{len(probs)} problem(s):"))
    for p in probs:
        log(f"    {p}")
    log(f"  create  {OUT_JSON}, {OUT_MD}")
    return 0


def check_specs(root: Path, plan: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """config.yaml of every folder read: variant, fold D and seed of its side; the candidate's primary trained from
    its f0 start (``init_train`` 'f0', ``f0_joint`` in ``model_config``). Returns the recorded run facts."""
    import yaml

    facts: dict[str, Any] = {}
    for it in plan:
        for side, variant, inits in sides(it):
            for tag in inits:
                name = it["folders"][side][tag]
                sp = C.read_spec(root / name)
                if sp.get("variant") != variant or sp.get("fold") != "D" or int(sp.get("seed", -1)) != it["seed"]:
                    raise AssertionError(f"{name}: spec variant {sp.get('variant')} fold {sp.get('fold')} seed "
                                         f"{sp.get('seed')}, expected {variant} D {it['seed']}")
        cfg = yaml.safe_load((root / it["cand_primary"] / "config.yaml").read_text(encoding="utf-8"))
        sp, mc = cfg.get("spec") or {}, cfg.get("model_config") or {}
        if sp.get("init_train") != "f0" or not mc.get("f0_joint"):
            raise AssertionError(f"{it['cand_primary']}: init_train {sp.get('init_train')!r}, f0_joint "
                                 f"{mc.get('f0_joint')!r}: not a jointly trained initializer run")
        facts[it["cand_primary"]] = {"init_train": sp.get("init_train"), "f0_joint": mc.get("f0_joint"),
                                     "epochs": sp.get("epochs"), "min_epochs": sp.get("min_epochs"),
                                     "model_yaml": sp.get("model_yaml"), "loss": sp.get("loss")}
    return facts


def load_labels(root: Path, plan: Sequence[Mapping[str, Any]]) -> dict[int, np.ndarray]:
    """Rotor labels of the eight fold-D test sessions from the cache (the fold data of the candidate's spec; the
    split, the evaluation profiles and the start classes checked)."""
    from thermal.train.fold_data import load_fold_data
    from thermal.train.sfan_runner import base_spec_of

    spec = base_spec_of(root / plan[0]["cand_primary"])
    if spec.fold != "D" or spec.dg.tag != C.DG_TAG:
        raise AssertionError(f"{plan[0]['cand_primary']}: fold {spec.fold}, de-glitch {spec.dg.tag}")
    data = load_fold_data(spec.fold, spec.dg)
    if sorted(int(p) for p in data.fold.test) != sorted(C.D_TEST):
        raise AssertionError(f"fold-D test split {data.fold.test}")
    ev = {int(p.pid): p for p in data.evals if p.split == "test"}
    if sorted(ev) != sorted(C.D_TEST):
        raise AssertionError(f"fold-D evaluation profiles {sorted(ev)}")
    cls = {p: ev[p].start_class for p in ev}
    if cls != dict(C.D_CLASSES):
        raise AssertionError(f"fold-D start classes {cls} vs the drawn {C.D_CLASSES}")
    return {p: np.asarray(ev[p].y[:, 0], dtype=np.float64).copy() for p in C.D_TEST}


def read_rows(root: Path, plan: Sequence[Mapping[str, Any]], labels: Mapping[int, np.ndarray]
              ) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """``f0_fold_d.folder_rows`` of every folder of the plan, {side: {tag: [row per seed]}} (row identity checked)."""
    rows: dict[str, dict[str, list[dict[str, Any]]]] = {"cand": {t: [] for t in F.CAND_INITS},
                                                       "base": {t: [] for t in F.BASE_INITS}}
    for it in plan:
        for side, variant, inits in sides(it):
            for tag in inits:
                r = FD.folder_rows(root / it["folders"][side][tag], labels)
                if r["variant"] != variant or int(r["seed"]) != it["seed"] or r["init"] != tag:
                    raise AssertionError(f"{r['run']}: variant {r['variant']} seed {r['seed']} init {r['init']}")
                rows[side][tag].append(r)
    return rows


def result(plan: Sequence[Mapping[str, Any]], rows: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]],
           facts: Mapping[str, Any], root: Path) -> dict[str, Any]:
    """The read's JSON: the decision (``f0_joint.decide_v``), seed and session summaries, per-seed values, checks."""
    dec = F.decide_v(rows)
    per_seed = {side: {tag: [{"seed": int(r["seed"]), "run": r["run"], **{k: r[k] for k in FD.ROW_KEYS}} for r in rs]
                       for tag, rs in by.items()} for side, by in rows.items()}
    return {"time": stamp(), "plan": "§36.21 gate (v)", "command": " ".join(sys.argv), "runs_root": str(root),
            "candidate": plan[0]["candidate"], "base": plan[0]["base"], "seeds": [it["seed"] for it in plan],
            "sessions_read": list(C.D_TEST), "classes": {str(p): c for p, c in C.D_CLASSES.items()},
            "inits": {"cand": dict(F.CAND_INITS), "base": dict(F.BASE_INITS)}, "gate_text": dict(F.GATE_TEXT),
            "d_gate_text": dict(FD.GATE_TEXT), "readings_fixed_in_code": list(FD.READINGS),
            "folders": {side: {tag: [r["run"] for r in rs] for tag, rs in by.items()} for side, by in rows.items()},
            "run_facts": dict(facts),
            "checks": {r["run"]: r["checks"] for by in rows.values() for rs in by.values() for r in rs},
            "summary": {side: {tag: FD.seed_summary(rs) for tag, rs in by.items()} for side, by in rows.items()},
            "sessions": {side: {tag: FD.session_summary(rs) for tag, rs in by.items()} for side, by in rows.items()},
            "per_seed": per_seed, "decision": dec}


def cmd_read_d(args) -> int:
    root = Path(args.runs_root)
    plan = F.read_plan(args.candidate, args.base, args.seeds)
    if args.dry_run:
        return dry_run(root, plan)
    if OUT_JSON.exists():
        raise SystemExit(f"{OUT_JSON} exists: the fold-D read is done once")
    problems = F.completeness_problems(root, plan)
    if problems:
        raise SystemExit("[read-d] refused (nothing was opened):\n  " + "\n  ".join(problems))
    t_start = time.perf_counter()
    facts = check_specs(root, plan)
    labels = load_labels(root, plan)
    rows = read_rows(root, plan, labels)
    res = result(plan, rows, facts, root)
    res["runtime_s"] = time.perf_counter() - t_start
    OUT_JSON.write_text(json.dumps(_jsonable(res), indent=1) + "\n", encoding="utf-8")
    log(f"[read-d] -> {OUT_JSON} ({res['runtime_s']:.0f} s): {res['decision']['verdict']}")
    render(json.loads(OUT_JSON.read_text(encoding="utf-8")))
    return 0


# ----------------------------------------------------------------------------------------------
# render
# ----------------------------------------------------------------------------------------------
def f(x: Any, nd: int = 2) -> str:
    if x is None:
        return "–"
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "–"
    return f"{v:.{nd}f}" if np.isfinite(v) else "–"


def ms(d: Mapping[str, Any] | None, nd: int = 2) -> str:
    """mean ± sd of a {'mean', 'sd'} dict ('–' when the mean is missing or not finite)."""
    if not d or f(d.get("mean"), nd) == "–":
        return "–"
    return f"{f(d.get('mean'), nd)} ± {f(d.get('sd'), nd)}"


def yes(x: Any) -> str:
    return "PASS" if x else "FAIL"


def d_gate_rows(dec: Mapping[str, Any], name: str) -> list[list[str]]:
    """Rows of a D1-D4 table (``f0_fold_d.decide_d`` output)."""
    G = dec["gates"]
    body = []
    items = [("D1", G["D1"]), ("D2", G["D2"])] + [("D3", c) for c in G["D3"]["checks"].values()] \
        + [("D3", None), ("D4", G["D4"])]
    for n, (g, x) in enumerate(items):
        if x is None:
            body.append(["", "D3", "all four", "", "", "", "", "worse / n/a: " + (", ".join(G["D3"]["failed"]) or "none"),
                         yes(G["D3"]["pass"])])
            continue
        nd = 3 if "t4_pooled" in x["key"] else 2
        verdict = x["verdict"] + (f" ({G['D1']['basis']})" if g == "D1" else "")
        body.append([name if n == 0 else "", g, x["key"], ms(x["f0"], nd), ms(x["lsq"], nd), f(x["delta"], 3),
                     f(x["threshold"], 3), verdict, yes(x["pass"])])
    body.append(["", "all", "D1–D4", "", "", "", "", "stator-only D3 failure: "
                 + ("yes (owner's judgment)" if dec["stator_only_d3_failure"] else "no"), yes(dec["all_pass"])])
    return body


def render(R: Mapping[str, Any]) -> None:
    """The fold-D tables (numbers only from the JSON); prose outside the markers is kept between renders."""
    S, Q, D = R["summary"], R["sessions"], R["decision"]
    cand, base = R["candidate"], R["base"]
    lines = [f"Fold-D read of {R['time']} (plan {R['plan']}; `scripts/16_f0_joint.py read-d`, done once): candidate "
             f"`{cand}` (folders `f0`, `oracle` = lsq, `cold`) against the base `{base}` (folders `oracle` = lsq, "
             f"`cold`, `oracle-f0rest` = the frozen f0-rest), seeds {', '.join(map(str, R['seeds']))}, the eight D "
             f"sessions {', '.join(map(str, R['sessions_read']))}; mean ± sd over the seeds (ddof 0); every decision is "
             "the §34 larger-sd rule.", "",
             "Readings fixed in code (the rows, as for §36.14 A): " + "; ".join(
                 f"({i + 1}) {t}" for i, t in enumerate(R["readings_fixed_in_code"])) + ".", ""]
    # T1: seed means
    hdr = ["side", "start", "pm MSE [K²]", "pm L∞ [K]", "pm robust >20 min max / mean [K]", "4-target MSE [K²]",
           "4-target L∞ [K]", "first-20-min pm MAE [K]", "pm MSE 0.25 Hz [K²]", "4-target MSE 0.25 Hz [K²]",
           "4-target L∞ 0.25 Hz [K]"]
    body = []
    for side, variant in (("cand", cand), ("base", base)):
        for n, tag in enumerate(R["inits"][side]):
            x = S[side][tag]
            body.append([f"`{variant}`" if n == 0 else "", INIT_TEXT[(side, tag)], ms(x["pooled_mse"]),
                         ms(x["linf_max"]), f"{ms(x['rbi_max'])} / {ms(x['rbi_mean'])}", ms(x["t4_pooled_mse"], 3),
                         ms(x["t4_linf_max"]), ms(x["first20_mae"]), ms(x["pooled_mse_025"]),
                         ms(x["t4_pooled_mse_025"], 3), ms(x["t4_linf_max_025"])])
    lines += ["**Table T1. Fold D, the eight test sessions pooled, per side and start (seed means)**", "",
              markdown_table(hdr, body, "ll" + "r" * 9), ""]
    # T1b: per seed
    hdr = ["side", "start", "seed"] + [k for k in SEED_KEYS]
    body = []
    for side, variant in (("cand", cand), ("base", base)):
        for tag in R["inits"][side]:
            for r in R["per_seed"][side][tag]:
                body.append([f"`{variant}`", INIT_TEXT[(side, tag)], str(r["seed"])]
                            + [f(r[k], 3 if "t4_pooled" in k else 2) for k in SEED_KEYS])
    lines += ["**Table T1b. Per seed** (pooled over the eight sessions; L∞ / rbi in K, MSE in K², first-20-min MAE in K)",
              "", markdown_table(hdr, body, "lll" + "r" * len(SEED_KEYS)), ""]
    # T2: per session
    hdr = ["session", "start class", "h"] + [f"{SIDE_TEXT[s]} {INIT_TEXT[(s, t)].strip('*')} {m}"
                                            for s, t in (("cand", "f0"), ("base", "oracle"), ("base", FD.TAG))
                                            for m in ("L∞", "first-20 max")]
    body = []
    for p in R["sessions_read"]:
        q0 = Q["cand"]["f0"][str(p)]
        body.append([str(p), R["classes"][str(p)], f(q0["hours"])] + [
            ms(Q[s][t][str(p)][k]) for s, t in (("cand", "f0"), ("base", "oracle"), ("base", FD.TAG))
            for k in ("linf", "first20_max_abs")])
    lines += ["**Table T2. pm per session [K]**: raw L∞ and first-20-min robust max |e| of the candidate's f0 start, "
              "the base's lsq and the base's f0-rest", "", markdown_table(hdr, body, "lll" + "r" * 6), ""]
    # T3: (v-a)
    hdr = ["read", "gate", "value", "candidate", "base", "Δ", "threshold", "verdict", "pass"]
    lines += [f"**Table T3. Gate (v-a): the candidate's f0 start against the base's lsq, D1–D4 of §36.14 A** "
              "(Δ = candidate − base, seed means; threshold = the larger seed sd; D1's 'nothing to fix' on the base's "
              "lsq rows)", "",
              "D1 " + R["d_gate_text"]["D1"] + "; D2 " + R["d_gate_text"]["D2"] + "; D3 " + R["d_gate_text"]["D3"]
              + "; D4 " + R["d_gate_text"]["D4"] + ".", "",
              markdown_table(hdr, d_gate_rows(D["v_a"], "(v-a) f0 vs lsq"), "lll" + "r" * 4 + "ll"), ""]
    # T4: (v-b)
    vb = D["v_b"]
    body = [["(v-b) f0 vs f0-rest", k, ms(x["arm"], 2), ms(x["base"], 2), f(x["delta"], 3), f(x["threshold"], 3),
             x["verdict"]] for k, x in vb["checks"].items()]
    body.append(["", "both", "", "", "", "", f"**{vb['outcome']}**"])
    lines += ["**Table T4. Gate (v-b): the candidate's f0 start against the base's frozen f0-rest** (" +
              R["gate_text"]["v-b"] + ")", "",
              markdown_table(["read", "value", "candidate", "base", "Δ", "threshold", "verdict"], body, "ll" + "r" * 4
                             + "l"), ""]
    # T5: context
    lines += ["**Table T5. Context, no gate: the candidate's lsq against the base's lsq (D1–D4)**", "",
              markdown_table(hdr, d_gate_rows(D["context_lsq"], "lsq vs lsq"), "lll" + "r" * 4 + "ll"),
              ""]
    cc = D["context_cold"]
    body = [["cold vs cold", k, ms(x["arm"], 2), ms(x["base"], 2), f(x["delta"], 3), f(x["threshold"], 3),
             x["verdict"]] for k, x in cc["checks"].items()]
    lines += ["**Table T6. Context, no gate: the candidate's cold start against the base's cold start**", "",
              markdown_table(["read", "value", "candidate", "base", "Δ", "threshold", "verdict"], body,
                             "ll" + "r" * 4 + "l"), ""]
    # T7: verdict
    body = [["(v-a) f0 vs lsq, D1–D4", yes(D["v_a"]["all_pass"]), D["v_a"]["outcome"]],
            ["(v-b) f0 vs f0-rest", yes(vb["pass"]), vb["outcome"]],
            ["**gate (v)**", "**PASS**" if D["passed"] else "**FAIL**", f"**{D['verdict']}**"]]
    lines += ["**Table T7. Verdict (plan §36.21)**", "", markdown_table(["gate", "result", "outcome"], body, "lll"), ""]
    # T8: facts and checks
    chk = R.get("checks") or {}
    worst = {k: max((c[k] or 0.0) for c in chk.values()) if chk else float("nan") for k in
             ("stored_max_abs_diff", "label_max_abs_diff", "headline_recomputed_max_abs_diff")}
    body = [[run, str(x.get("init_train")), json.dumps(x.get("f0_joint")), str(x.get("epochs")),
             str(x.get("min_epochs")), str(x.get("model_yaml"))] for run, x in (R.get("run_facts") or {}).items()]
    lines += ["**Table T8. Candidate runs and checks**", "",
              markdown_table(["run", "init_train", "f0_joint", "epochs", "min_epochs", "model_yaml"], body, "l" * 6), "",
              f"Checks over the {len(chk)} folders read: recomputed per-session metrics vs `per_profile.csv` max "
              f"{worst['stored_max_abs_diff']:.1e}; cached rotor label vs stored y max {worst['label_max_abs_diff']:.1e} "
              f"K; headline fields of `metrics.json` vs recomputed from `preds.npz` max "
              f"{worst['headline_recomputed_max_abs_diff']:.1e}.", ""]
    tables = "\n".join(lines)
    start, end = "<!-- step16-foldD:begin -->", "<!-- step16-foldD:end -->"
    text = OUT_MD.read_text(encoding="utf-8") if OUT_MD.exists() else (
        "# Step 16: the jointly trained initializer on fold D (plan §36.21 gate (v))\n\n" f"{start}\n{end}\n")
    if start not in text:
        text = text.rstrip("\n") + f"\n\n{start}\n{end}\n"
    i, j = text.index(start), text.index(end)
    OUT_MD.write_text(text[:i + len(start)] + "\n" + tables + "\n" + text[j:], encoding="utf-8")
    log(f"[render] {OUT_MD}")


def cmd_render(args) -> int:
    render(json.loads(OUT_JSON.read_text(encoding="utf-8")))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("read-d", help="plan §36.21 gate (v): the fold-D read (done once)")
    d.add_argument("--candidate", default=F.CANDIDATES[0], choices=F.CANDIDATES)
    d.add_argument("--base", default=F.BASE)
    d.add_argument("--seeds", nargs="+", type=int, default=list(F.SEEDS))
    d.add_argument("--runs-root", default=str(RUNS_DIR))
    d.add_argument("--dry-run", action="store_true", help="list the folders read and their completeness; nothing is "
                   "loaded or written")
    sub.add_parser("render", help="the markdown again from the JSON")
    args = ap.parse_args(argv)
    return {"read-d": cmd_read_d, "render": cmd_render}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
