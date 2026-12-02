#!/usr/bin/env python
"""Step 17: accuracy against size -- the six-rung size ladder of the step-16 default model (``v3d-rpos``)
read in the pre-registered order: completeness, the non-test knee on fold C, the test curves once per fold, the figure.

    python -I scripts/17_size_ladder.py check [--folds C A_prime B_prime] [--seeds 0 1 2]   # existence only
    python -I scripts/17_size_ladder.py knee                  # fold C, {58, 71}, lsq + cold -> reports/step17_size_knee.{json,md}
    python -I scripts/17_size_ladder.py read --fold C         # test curves of one fold -> reports/step17_size_ladder.{json,md}
    python -I scripts/17_size_ladder.py read --fold A_prime
    python -I scripts/17_size_ladder.py read --fold B_prime
    python -I scripts/17_size_ladder.py figure [--points FILE] # reports/figures/step17/size_ladder.png from the JSON

Every subcommand takes ``--runs-root`` (default ``reports/runs``) and ``--reports-dir`` (default ``reports``: the outputs
and ``step17_samples_per_param.json``). Definitions, readings and guards: ``thermal.eval.size_ladder``.

* ``check`` lists, per fold and evaluation folder (``oracle-f0rest``, ``oracle``, ``cold``), the missing folders and
  files of the seven rungs × the seeds (exit 1 when anything is missing); nothing is read but the primaries' done.json.
* ``knee`` (non-test first): refused when ``step17_size_knee.json`` exists (read once) or when any fold-C ``oracle`` /
  ``cold`` folder is incomplete; then every folder's spec (config.yaml) is checked; then the hpo / val rows of
  per_profile.csv (58, 71) are read. No metrics.json, prediction file or test row is opened.
* ``read --fold F``: refused until the knee JSON exists (the plan's order), when fold F is already in
  ``step17_size_ladder.json`` (each fold read once), or when any folder of the 7 rungs × 3 seeds × 3 starts of fold F is
  incomplete; then every spec and f0-rest record is checked before the first metrics.json is opened. The fold's
  result is added under ``folds.<F>`` and ``step17_size_ladder.md`` is re-rendered between its markers (prose outside
  them is kept).
* ``figure``: from ``step17_size_ladder.json`` (every fold read so far); ``--points`` = a JSON list of
  [label, params, mse, linf] or {label, params, mse, linf} for the fold-C panels (the retrained baselines of §37.2 and
  the published models of REPORT §4.1; default: ``size_ladder.EXTRA_POINTS_C``, empty for now).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

from thermal.data.load import REPO_ROOT
from thermal.eval import size_ladder as L
from thermal.train.logging import RUNS_DIR, _jsonable

KNEE_STEM = "step17_size_knee"
LADDER_STEM = "step17_size_ladder"
FIGURE = Path("figures") / "step17" / "size_ladder.png"
MARK_BEGIN, MARK_END = "<!-- step17-size:begin -->", "<!-- step17-size:end -->"


def log(msg: str) -> None:
    print(msg, flush=True)


def stamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M %Z")


def paths(reports_dir: Path | str) -> dict[str, Path]:
    d = Path(reports_dir)
    return {"knee_json": d / f"{KNEE_STEM}.json", "knee_md": d / f"{KNEE_STEM}.md",
            "ladder_json": d / f"{LADDER_STEM}.json", "ladder_md": d / f"{LADDER_STEM}.md",
            "samples": d / L.SAMPLES_JSON, "figure": d / FIGURE}


def write_json(path: Path, doc: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(doc), indent=1) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------------------------
def cmd_check(args) -> int:
    root = Path(args.runs_root)
    log(f"[check] runs root {root}; folds {', '.join(args.folds)}; seeds {', '.join(map(str, args.seeds))}; "
        f"{len(L.RUNGS)} rungs; existence only")
    total = 0
    for fold in args.folds:
        probs = L.completeness_problems(root, (fold,), args.seeds, tuple(L.TAGS))
        n = len(L.RUNGS) * len(args.seeds)
        present = {t: sum((root / L.run_name(r.variant, fold, t, s)).is_dir() for r in L.RUNGS for s in args.seeds)
                   for t in L.TAGS}
        log(f"  fold {fold}: " + ", ".join(f"{t} ({lab}) {present[t]}/{n} folders" for t, lab in L.TAGS.items())
            + (": complete" if not probs else f"; {len(probs)} problem(s):"))
        for p in probs:
            log(f"    {p}")
        total += len(probs)
    P = paths(args.reports_dir)
    log(f"  knee: {P['knee_json']} " + ("exists (done)" if P["knee_json"].exists() else "absent"))
    done = sorted((json.loads(P["ladder_json"].read_text(encoding="utf-8")).get("folds") or {})
                  if P["ladder_json"].exists() else [])
    log(f"  read: folds done {', '.join(done) if done else 'none'}")
    log(f"  samples per parameter: {L.train_rows(P['samples'])['C']['source']}")
    return 1 if total else 0


def cmd_knee(args) -> int:
    P = paths(args.reports_dir)
    if P["knee_json"].exists():
        raise SystemExit(f"{P['knee_json']} exists: the knee is read once")
    t0 = time.perf_counter()
    try:
        K = L.knee(args.runs_root)
    except RuntimeError as e:
        raise SystemExit(f"[knee] {e}")
    K.update({"time": stamp(), "command": " ".join(sys.argv), "runs_root": str(args.runs_root),
              "runtime_s": time.perf_counter() - t0})
    write_json(P["knee_json"], K)
    K = json.loads(P["knee_json"].read_text(encoding="utf-8"))
    P["knee_md"].write_text(L.render_knee(K, K["time"], "scripts/17_size_ladder.py knee") + "\n", encoding="utf-8")
    s1 = K["statements"]["smallest_indistinguishable"]["combined"]
    s2 = K["statements"]["larger_better"]["combined"]
    log(f"[knee] -> {P['knee_json']}, {P['knee_md']}")
    log(f"  statement 1 (combined): {s1['text']}")
    log(f"  statement 2 (combined): {s2['text']}")
    log(f"  {K['fold_d']['text']}")
    return 0


def render_ladder_md(path: Path, doc: dict[str, Any]) -> None:
    """``step17_size_ladder.md``: header + rung table on creation; the tables between the markers re-rendered."""
    tables = L.render_ladder(doc)
    if path.exists():
        text = path.read_text(encoding="utf-8")
    else:
        text = "\n".join([
            "# Step 17 (plan §37.3): accuracy against size — the test curves of the size ladder", "",
            "Six new sizes of the step-16 default model (`s17-size-{xs, s, m, l, xl, xxl}`) and the default "
            "(`v3d-rpos`), recipe §31, seeds 0–2; read by `scripts/17_size_ladder.py read --fold F`, once per fold, "
            "after the non-test knee (`reports/step17_size_knee.md`). Descriptive: nothing is decided on these "
            "numbers and nothing is adopted (plan §37.3 'Decision'). Definitions: `src/thermal/eval/size_ladder.py`.",
            "", L.rung_table(), "", f"{MARK_BEGIN}\n{MARK_END}", ""])
    if MARK_BEGIN not in text:
        text = text.rstrip("\n") + f"\n\n{MARK_BEGIN}\n{MARK_END}\n"
    i, j = text.index(MARK_BEGIN), text.index(MARK_END)
    path.write_text(text[:i + len(MARK_BEGIN)] + "\n" + tables + "\n" + text[j:], encoding="utf-8")


def cmd_read(args) -> int:
    P = paths(args.reports_dir)
    fold = args.fold
    if not P["knee_json"].exists():
        raise SystemExit(f"{P['knee_json']} absent: the non-test knee comes first (plan §37.3)")
    doc = json.loads(P["ladder_json"].read_text(encoding="utf-8")) if P["ladder_json"].exists() else {
        "plan": "§37.3", "rungs": [r.as_dict() for r in L.RUNGS], "caveats": list(L.SPP_CAVEATS), "folds": {}}
    if fold in (doc.get("folds") or {}):
        raise SystemExit(f"fold {fold} is already in {P['ladder_json']}: each fold is read once")
    t0 = time.perf_counter()
    try:
        res = L.read(args.runs_root, fold, samples_json=P["samples"])
    except RuntimeError as e:
        raise SystemExit(f"[read] {e}")
    res.update({"time": stamp(), "command": " ".join(sys.argv), "runs_root": str(args.runs_root),
                "runtime_s": time.perf_counter() - t0})
    doc.setdefault("folds", {})[fold] = res
    write_json(P["ladder_json"], doc)
    render_ladder_md(P["ladder_md"], json.loads(P["ladder_json"].read_text(encoding="utf-8")))
    log(f"[read] fold {fold} -> {P['ladder_json']}, {P['ladder_md']} ({res['runtime_s']:.0f} s)")
    return 0


def cmd_figure(args) -> int:
    P = paths(args.reports_dir)
    if not P["ladder_json"].exists():
        raise SystemExit(f"{P['ladder_json']} absent: no fold has been read")
    doc = json.loads(P["ladder_json"].read_text(encoding="utf-8"))
    pts = json.loads(Path(args.points).read_text(encoding="utf-8")) if args.points else L.EXTRA_POINTS_C
    out = Path(args.out) if args.out else P["figure"]
    L.figure(doc, out, pts)
    log(f"[figure] -> {out} (folds {', '.join(doc.get('folds') or {})}; {len(pts)} extra point(s) on fold C)")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
        p.add_argument("--runs-root", default=str(RUNS_DIR))
        p.add_argument("--reports-dir", default=str(REPO_ROOT / "reports"))
        return p

    c = common(sub.add_parser("check", help="completeness only (existence; nothing is read)"))
    c.add_argument("--folds", nargs="+", default=list(L.FOLDS), choices=L.FOLDS)
    c.add_argument("--seeds", nargs="+", type=int, default=list(L.SEEDS))
    common(sub.add_parser("knee", help="fold C, non-test {58, 71}, lsq and cold (read once)"))
    r = common(sub.add_parser("read", help="the test curves of one fold (once per fold)"))
    r.add_argument("--fold", required=True, choices=L.FOLDS)
    f = common(sub.add_parser("figure", help="the PNG from step17_size_ladder.json"))
    f.add_argument("--points", default=None, help="JSON list of extra fold-C points [label, params, mse, linf]")
    f.add_argument("--out", default=None, help="PNG path (default reports/figures/step17/size_ladder.png)")
    args = ap.parse_args(argv)
    return {"check": cmd_check, "knee": cmd_knee, "read": cmd_read, "figure": cmd_figure}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
