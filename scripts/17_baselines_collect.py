"""Step 17: the combined read of the retrained baselines -> ``reports/step17_baselines.{md,json}``.

One table per fold of every model class retrained under the protocol (GRU and LSTM, fixed recipe and tuned, oracle and
cold; the raw-input TCN, tcn-oracle and tcn-cold; the EWMA-TCN; random forest and HGB, fixed recipe and tuned), beside
SFAN v3d's rows (f0-rest, lsq, cold; read exactly as ``scripts/16_gru_collect.py`` reads them), with each row's
effective parameters, its fold's training samples per parameter and its §34 verdict against SFAN of the matching start
class. Module: ``thermal.eval.baselines_collect`` (the rows, the checks, the reading conventions).

    python -I scripts/17_baselines_collect.py check                    # completeness + specs of every class; exit 1 if not
    python -I scripts/17_baselines_collect.py check --only lstm tcn    # the same for some classes
    python -I scripts/17_baselines_collect.py read                     # every class at once (refused if the JSON exists)
    python -I scripts/17_baselines_collect.py read --only gru          # one class (refused if already in the JSON)
    python -I scripts/17_baselines_collect.py render                   # the markdown from the JSON (no run folder opened)

the specification: "one read per model class after all its folders exist". ``read --only <classes>`` reads whole classes,
merges them into the JSON and re-renders the markdown; a class already in the JSON is never read again; ``read``
without ``--only`` reads every class and is refused when the JSON exists. Every read is refused, before any
``metrics.json`` is opened, when a folder of its classes, an SFAN folder, a recipe file or
``reports/step17_samples_per_param.json`` is missing, or when a folder's ``config.yaml`` disagrees with its row.
Classes: gru, lstm, tcn, ewma_tcn, rf, hgb.

the specification (``--dataset rwth | hust``): the same classes retrained on the step-12 transfer sets (RWTH ``paper``
versions A and S1; HUST ``released`` hust4) -> ``reports/step17_transfer_baselines.{md,json}`` (one JSON for both
datasets), against the step-12 SFAN rows of ``reports/step12_tables.json`` (checked against ``step12_tables.md``), on the
step-12 metrics (``transfer.published_rows``); one read per model class per dataset after all its folders exist::

    python -I scripts/17_baselines_collect.py check --dataset rwth                  # every applicable class
    python -I scripts/17_baselines_collect.py read --dataset hust --only gru tcn rf hgb ewma_tcn
    python -I scripts/17_baselines_collect.py render --dataset rwth                 # both datasets, from the JSON

On RWTH the EWMA-TCN is not applicable (refused by name); ``lstm`` is read whole (ref and the Paderborn-tuned rows), so
it waits for ``configs/model/lstm_hpo_best.yaml`` and its runs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from thermal.eval import baselines_collect as B  # noqa: E402

DEFAULT_RUNS = REPO / "reports" / "runs"
DEFAULT_REPORTS = REPO / "reports"
DEFAULT_CONFIGS = REPO / "configs" / "model"
DEFAULT_SAMPLES = REPO / "reports" / "step17_samples_per_param.json"
DEFAULT_GRID = REPO / "reports" / "runs" / "_matrix" / "step17_static_grid.json"
DEFAULT_STEP12_JSON = REPO / "reports" / "step12_tables.json"
DEFAULT_STEP12_MD = REPO / "reports" / "step12_tables.md"


def log(msg: str) -> None:
    print(msg, flush=True)


def _paths(a: argparse.Namespace) -> tuple[Path, Path]:
    d = Path(a.reports_dir)
    stem = B.OUT_STEM if getattr(a, "dataset", None) is None else B.TRANSFER_OUT_STEM
    return d / f"{stem}.json", d / f"{stem}.md"


# ---- the specification: the transfer read ---------------------------------------------------------------
def cmd_check_transfer(a: argparse.Namespace) -> int:
    try:
        classes = B.transfer_check_classes(a.dataset, a.only)
    except ValueError as e:
        raise SystemExit(str(e))
    comp = B.transfer_completeness(a.dataset, a.runs_root, classes, a.configs_dir, a.tables_json, a.tables_md,
                                   a.grid_json)
    bad = False
    for c in classes:
        probs = comp["classes"][c]
        log(f"{a.dataset} {c}: {'complete' if not probs else f'{len(probs)} problem(s)'} ({comp['n_folders'][c]} folders)")
        for p in probs:
            log(f"  {p}")
        bad |= bool(probs)
    for p in comp["files"]:
        log(f"  {p}")
    bad |= bool(comp["files"])
    ready = [c for c in classes if not comp["classes"][c]]
    if ready and not comp["files"]:
        spec = B.transfer_spec_checks(a.dataset, a.runs_root, ready, a.configs_dir, a.grid_json)
        n_spec = len(spec["problems"])
        log(f"specs of the complete classes {ready}: {'ok' if not n_spec else str(n_spec) + ' problem(s)'}")
        for p in spec["problems"]:
            log(f"  {p}")
        bad |= bool(spec["problems"])
        try:
            B.transfer_sfan(a.dataset, a.tables_json, a.tables_md)
            log("step-12 SFAN rows: the JSON equals the markdown table")
        except ValueError as e:
            log(str(e))
            bad = True
    jp, _ = _paths(a)
    if jp.exists():
        doc = json.loads(jp.read_text(encoding="utf-8"))
        D = (doc.get("datasets") or {}).get(a.dataset) or {}
        log(f"{jp.name}: {a.dataset} classes read {list(D.get('classes') or {})}; pending {D.get('pending')}")
    return 1 if bad else 0


def cmd_read_transfer(a: argparse.Namespace) -> int:
    jp, mp = _paths(a)
    prior = None
    if jp.exists():
        prior = json.loads(jp.read_text(encoding="utf-8"))
        if not a.only and a.dataset in (prior.get("datasets") or {}):
            raise SystemExit(f"{jp}: {a.dataset} already has a read: the full read of a dataset is done once (read "
                             "--only <classes> adds classes not read yet)")
    try:
        doc = B.transfer_read(a.dataset, a.runs_root, a.only, prior, a.configs_dir, a.grid_json, a.tables_json,
                              a.tables_md, command=" ".join(["scripts/17_baselines_collect.py", *sys.argv[1:]]),
                              log=log)
    except (RuntimeError, ValueError) as e:
        raise SystemExit(str(e))
    B.write_outputs_transfer(doc, jp, mp, exclusive=prior is None)
    D = doc["datasets"][a.dataset]
    log(f"wrote {jp} and {mp} ({a.dataset} classes read {list(D['classes'])}; pending {D['pending']})")
    return 0


def cmd_check(a: argparse.Namespace) -> int:
    if a.dataset is not None:
        return cmd_check_transfer(a)
    classes = B.check_classes(a.only)
    comp = B.completeness(a.runs_root, classes, a.configs_dir, a.samples_json)
    bad = False
    for c in classes:
        probs = comp["classes"][c]
        log(f"{c}: {'complete' if not probs else f'{len(probs)} problem(s)'} ({comp['n_folders'][c]} folders)")
        for p in probs:
            log(f"  {p}")
        bad |= bool(probs)
    n_sfan = len(comp["sfan"])
    log(f"SFAN comparison folders: {'complete' if not n_sfan else str(n_sfan) + ' problem(s)'}")
    for p in comp["sfan"] + comp["files"]:
        log(f"  {p}")
    bad |= bool(comp["sfan"] or comp["files"])
    ready = [c for c in classes if not comp["classes"][c]]
    if ready and not comp["files"]:
        spec = B.spec_checks(a.runs_root, ready, a.configs_dir, a.samples_json, a.grid_json)
        n_spec = len(spec["problems"])
        log(f"specs of the complete classes {ready}: {'ok' if not n_spec else str(n_spec) + ' problem(s)'}")
        for p in spec["problems"]:
            log(f"  {p}")
        bad |= bool(spec["problems"])
    jp, _ = _paths(a)
    if jp.exists():
        doc = json.loads(jp.read_text(encoding="utf-8"))
        log(f"{jp.name}: classes read {list(doc.get('classes') or {})}; pending {doc.get('pending')}")
    return 1 if bad else 0


def cmd_read(a: argparse.Namespace) -> int:
    if a.dataset is not None:
        return cmd_read_transfer(a)
    jp, mp = _paths(a)
    prior = None
    if jp.exists():
        if not a.only:
            raise SystemExit(f"{jp} exists: the full read is done once (read --only <classes> adds classes not read yet; "
                             "render re-renders the markdown)")
        prior = json.loads(jp.read_text(encoding="utf-8"))
    try:
        doc = B.read(a.runs_root, a.only, prior, a.configs_dir, a.samples_json, a.grid_json,
                     command=" ".join(["scripts/17_baselines_collect.py", *sys.argv[1:]]), log=log)
    except RuntimeError as e:
        raise SystemExit(str(e))
    B.write_outputs(doc, jp, mp, exclusive=prior is None)
    log(f"wrote {jp} and {mp} (classes read {list(doc['classes'])}; pending {doc['pending']})")
    return 0


def cmd_render(a: argparse.Namespace) -> int:
    jp, mp = _paths(a)
    if not jp.exists():
        raise SystemExit(f"{jp} missing: nothing to render (read first)")
    doc = json.loads(jp.read_text(encoding="utf-8"))
    if a.dataset is not None:                            # both datasets from the one JSON
        mp.write_text(B.transfer_render(doc), encoding="utf-8")
        log(f"rendered {mp} from {jp}")
        return 0
    mp.write_text(B.render(doc), encoding="utf-8")
    log(f"rendered {mp} from {jp} (classes {list(doc.get('classes') or {})}; pending {doc.get('pending')})")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, hlp in (("check", "completeness (existence, done.json) and specs (config.yaml); exit 1 on any problem"),
                      ("read", "read whole classes (all, or --only) and write the JSON and the markdown"),
                      ("render", "the markdown from the JSON (no run folder opened)")):
        p = sub.add_parser(name, help=hlp)
        p.add_argument("--reports-dir", default=str(DEFAULT_REPORTS), help="where step17_baselines.{md,json} live")
        p.add_argument("--dataset", default=None, choices=list(B.TRANSFER_DATASETS),
                       help="plan §37.5: a step-12 transfer dataset (-> step17_transfer_baselines.{md,json})")
        if name != "render":
            p.add_argument("--tables-json", default=str(DEFAULT_STEP12_JSON), help="the step-12 SFAN rows (record)")
            p.add_argument("--tables-md", default=str(DEFAULT_STEP12_MD), help="their markdown (checked)")
        if name != "render":
            p.add_argument("--runs-root", default=str(DEFAULT_RUNS))
            p.add_argument("--only", nargs="+", choices=list(B.CLASSES), default=None,
                           help="model classes (read: each refused if already in the JSON)")
            p.add_argument("--configs-dir", default=str(DEFAULT_CONFIGS), help="the recipe files (configs/model)")
            p.add_argument("--samples-json", default=str(DEFAULT_SAMPLES), help="training rows per fold (plan §37.3)")
            p.add_argument("--grid-json", default=str(DEFAULT_GRID),
                           help="the trees' grid selection (the tuned folders' hyper-parameters are checked against it)")
    a = ap.parse_args(argv)
    return {"check": cmd_check, "read": cmd_read, "render": cmd_render}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
