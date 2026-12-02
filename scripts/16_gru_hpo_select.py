"""the specification: pick the GRU hyper-parameter configuration from the fold-C search by its VALIDATION score only, and
write the winner's config and the jobs file of its 18 confirmation runs. the specification: the same for the LSTM search
(``--arch lstm``: the §36.18 grid with the budget-matched widths 55 / 71 / 110, the same rule).

    python -I scripts/16_gru_hpo_select.py            # ranks reports/runs/gru__hpoNN__C__oracle__dg-slew1__s0, writes the winner
    python -I scripts/16_gru_hpo_select.py --dry-run  # ranking only, writes nothing
    python -I scripts/16_gru_hpo_select.py --arch lstm [--dry-run]   # ranks reports/runs/lstm__hpoNN__C__oracle__dg-slew1__s0

Selection = the lowest ``best_val_score`` of each run's metrics.json (the pooled MSE of the four standardised targets on
the validation session 71, the score the training itself stopped on). Nothing else of metrics.json is read, so no test
number is seen here; ties broken by the smaller parameter count, then the lower index. A configuration whose training
aborted on non-finite losses (done.json status failed) is listed as diverged, is not selectable and is not rerun (the
§36.18 addendum); a missing configuration blocks the selection. Output: configs/model/gru_hpo_best.yaml (the winner with
``variant: hpobest``) and reports/runs/_matrix/step16_gru_best.jobs (folds C, A', B'; seeds 0-2; oracle and cold), read
once later by ``scripts/16_gru_collect.py --gru-variant hpobest``; with ``--arch lstm``: configs/model/lstm_hpo_best.yaml
and reports/runs/_matrix/step17_lstm_best.jobs, read once by ``scripts/16_gru_collect.py --arch lstm --gru-variant
hpobest``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "reports" / "runs"
HPO_DIR = REPO / "configs" / "model" / "gru_hpo"
BEST_CFG = REPO / "configs" / "model" / "gru_hpo_best.yaml"
BEST_JOBS = REPO / "reports" / "runs" / "_matrix" / "step16_gru_best.jobs"
FOLDS = ("C", "A_prime", "B_prime")
#: per architecture: search configs, outputs, the texts written into them (the GRU's are those of step 16, unchanged)
ARCHS: dict[str, dict] = {
    "gru": {"hpo_dir": HPO_DIR, "best_cfg": BEST_CFG, "best_jobs": BEST_JOBS,
            "cfg_head": "# plan §36.18: the GRU search winner ({w}, validation score {s:.6f}), trained with seeds 0-2 on C, A', B' (oracle and cold)\n",
            "selection": "lowest best_val_score on fold C, seed 0, oracle (plan §36.18)",
            "jobs_head": "# plan §36.18: the search winner {w} as variant hpobest; 18 runs; read once by scripts/16_gru_collect.py --gru-variant hpobest",
            "job_tail": "", "diverged": "diverged, not selectable (plan §36.18)"},
    "lstm": {"hpo_dir": REPO / "configs" / "model" / "lstm_hpo", "best_cfg": REPO / "configs" / "model" / "lstm_hpo_best.yaml",
             "best_jobs": REPO / "reports" / "runs" / "_matrix" / "step17_lstm_best.jobs",
             "cfg_head": "# plan §37.2 A: the LSTM search winner ({w}, validation score {s:.6f}), trained with seeds 0-2 on C, A', B' (oracle and cold)\n",
             "selection": "lowest best_val_score on fold C, seed 0, oracle (plan §37.2 A: the §36.18 rule and its addendum)",
             "jobs_head": "# plan §37.2 A: the LSTM search winner {w} as variant hpobest; 18 runs; read once by scripts/16_gru_collect.py --arch lstm --gru-variant hpobest",
             "job_tail": " --device cuda", "diverged": "diverged, not selectable (plan §36.18 addendum, applied by §37.2 A)"},
}


def _rel(p: Path) -> Path:
    """Path relative to the repository root when inside it, else absolute (``--best-cfg`` / ``--best-jobs`` overrides)."""
    p = Path(p).resolve()
    return p.relative_to(REPO) if p.is_relative_to(REPO) else p


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--arch", default="gru", choices=sorted(ARCHS), help="search family (default: gru, plan §36.18; lstm: plan §37.2 A)")
    ap.add_argument("--runs-root", type=Path, default=RUNS, help="where the search run folders are (default: reports/runs)")
    ap.add_argument("--best-cfg", type=Path, default=None, help="winner config to write (default: the arch's)")
    ap.add_argument("--best-jobs", type=Path, default=None, help="confirmation jobs file to write (default: the arch's)")
    a = ap.parse_args(argv)
    A = ARCHS[a.arch]
    runs, best_cfg, best_jobs = Path(a.runs_root), a.best_cfg or A["best_cfg"], a.best_jobs or A["best_jobs"]
    rows = []
    for cfg_path in sorted(A["hpo_dir"].glob("hpo*.yaml")):
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if str(cfg.get("model", "gru")) != a.arch:
            raise SystemExit(f"{cfg_path}: model {cfg.get('model')!r} is not the search family {a.arch!r}")
        name = f"{a.arch}__{cfg['variant']}__C__oracle__dg-slew1__s0"
        d = runs / name
        if not (d / "done.json").exists():
            rows.append((cfg["variant"], float("inf"), None, str(cfg_path.relative_to(REPO)), "missing"))
            continue
        done = json.loads((d / "done.json").read_text(encoding="utf-8"))
        if done.get("status") == "failed":                 # a diverged run has done.json but no metrics.json
            rows.append((cfg["variant"], float("inf"), None, str(cfg_path.relative_to(REPO)), "failed"))
            continue
        if not (d / "metrics.json").exists():
            rows.append((cfg["variant"], float("inf"), None, str(cfg_path.relative_to(REPO)), "missing"))
            continue
        m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        rows.append((cfg["variant"], float(m["best_val_score"]), int(m.get("n_params_total") or 0),
                     str(cfg_path.relative_to(REPO)), f"best epoch {m.get('best_epoch')} / {m.get('epochs_run')}"))
    rows.sort(key=lambda r: (r[1], r[2] if r[2] is not None else 0, r[0]))
    print("| config | val score (4-target standardised MSE, session 71) | params | note |")
    print("| --- | ---: | ---: | --- |")
    for v, s, n, _, note in rows:
        print(f"| {v} | {s:.6f} | {n} | {note} |")
    missing = [r for r in rows if r[4] == "missing"]
    if missing:
        print(f"{len(missing)} configuration(s) missing: the selection waits for the full search", file=sys.stderr)
        return 1
    diverged = [r[0] for r in rows if r[4] == "failed"]
    if diverged:                                         # the specification addendum: a training that aborted on non-finite
        print(f"{A['diverged']}: {', '.join(diverged)}")   # losses has no validation score
    rows = [r for r in rows if r[4] != "failed"]
    if not rows:
        print("every configuration diverged: nothing to select", file=sys.stderr)
        return 1
    winner = rows[0]
    print(f"winner: {winner[0]} (val score {winner[1]:.6f}, {winner[3]})")
    if a.dry_run:
        return 0
    cfg = yaml.safe_load((REPO / winner[3]).read_text(encoding="utf-8"))
    cfg["variant"] = "hpobest"
    cfg["hpo"] = dict(cfg.get("hpo", {}), selected_from=winner[0], selection=A["selection"])
    Path(best_cfg).write_text(A["cfg_head"].format(w=winner[0], s=winner[1])
                              + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    lines = [A["jobs_head"].format(w=winner[0])]
    for fold in FOLDS:
        for seed in (0, 1, 2):
            for init in ("oracle", "cold"):
                lines.append(f"--config {_rel(best_cfg).as_posix()} --fold {fold} --seed {seed} --init {init}{A['job_tail']}")
    Path(best_jobs).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {_rel(best_cfg)} and {_rel(best_jobs)} ({len(lines) - 1} jobs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
