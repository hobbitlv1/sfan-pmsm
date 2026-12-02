#!/usr/bin/env python
"""Step 17: training samples per parameter -- the training rows of every fold divided by the effective
parameter count of every model of the size ladder, of the retrained baselines and of the published models.

    python -I scripts/17_samples_per_param.py                       # -> reports/step17_samples_per_param.{md,json}
    python -I scripts/17_samples_per_param.py --csv X.csv --out DIR/name   # another CSV / output stem (tests)

Deterministic; no model is built and no prediction or metric is read. Training rows per fold from the raw CSV
(``data/raw/measures_v2.csv``, column ``profile_id`` only: one row = one 2-Hz sample); the folds from the code
(``configs/data.yaml`` ``folds`` through ``thermal.data.splits.make_fold``, the function that wrote
``data/processed/splits.json``: train = every session of the CSV not in the fold's test / val / HPO sets). Hours =
rows / 2 / 3,600. Samples per parameter = rows / parameters (a 0.25-Hz model: rows / 8 / parameters, the 8-sample block
means of its rate). Parameter counts: the effective counts of our models (``SFAN.param_counts()['total']``, the masked
schedule weights not counted; ``n_params`` of the baselines' code) and the counts as published (rounded as published).
The two caveats are written into both outputs (``caveats``).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from thermal.data.load import load_config  # noqa: E402
from thermal.data.splits import make_fold  # noqa: E402
from thermal.eval.report import markdown_table  # noqa: E402

CSV = REPO / "data" / "raw" / "measures_v2.csv"
OUT = REPO / "reports" / "step17_samples_per_param"
FOLDS: tuple[str, ...] = ("C", "A_prime", "B_prime", "D")
LABEL = {"C": "C", "A_prime": "A'", "B_prime": "B'", "D": "D"}
RATE_HZ = 2.0

#: (key, model, class, effective parameters, rate divisor (1 = 2 Hz, 8 = 0.25 Hz), own protocol fold, note).
#: Class: ladder = the specification rungs (the default exists); retrained = our baselines under our protocol (§36.14 B, §37.2,
#: step 1); published = the counts as published (REPORT §4.1).
MODELS: tuple[tuple[str, str, str, int, int, str, str], ...] = (
    ("sfan-xs", "SFAN v3d-rpos, rung xs (K 4, J 3, loss 8, dense 5)", "ladder", 408, 1, "C, A', B'", "s17-size-xs"),
    ("sfan-s", "SFAN v3d-rpos, rung s (K 6, J 4, loss 12, dense 8)", "ladder", 775, 1, "C, A', B'", "s17-size-s"),
    ("sfan-m", "SFAN v3d-rpos, rung m (K 8, J 4, loss 16, dense 10)", "ladder", 1097, 1, "C, A', B'", "s17-size-m"),
    ("sfan-default", "SFAN v3d-rpos, default (K 8, J 6, loss 16, dense 10)", "ladder", 1355, 1, "C, A', B', D",
     "v3d-rpos, the headline model (+ 443 for the f0-rest initializer, evaluated once at t = 0)"),
    ("sfan-l", "SFAN v3d-rpos, rung l (K 8, J 8, loss 24, dense 16)", "ladder", 2341, 1, "C, A', B'", "s17-size-l"),
    ("sfan-xl", "SFAN v3d-rpos, rung xl (K 12, J 8, loss 32, dense 24)", "ladder", 4281, 1, "C, A', B'",
     "s17-size-xl"),
    ("sfan-xxl", "SFAN v3d-rpos, rung xxl (K 16, J 10, loss 48, dense 32)", "ladder", 8223, 1, "C, A', B'",
     "s17-size-xxl"),
    ("gru-retrain-cold", "GRU retrain (hidden 83), cold start", "retrained", 24987, 1, "C, A', B'",
     "recurrent + head; §36.14 B fixed recipe and the §36.18 search's winner (same width)"),
    ("gru-retrain-oracle", "GRU retrain (hidden 83), oracle start", "retrained", 24987 + 1577, 1, "C, A', B'",
     "24,987 + 1,577 start map"),
    ("lstm-cold", "LSTM (hidden 71), cold start", "retrained", 24996, 1, "C, A', B'",
     "§37.2 A, budget-matched to the GRU; recurrent + head"),
    ("lstm-oracle", "LSTM (hidden 71), oracle start", "retrained", 24996 + 2698, 1, "C, A', B'",
     "24,996 + 2,698 start map ([h0; c0])"),
    ("tcn-raw-cold", "raw-input TCN, cold (12 levels, kernel 3, 27 channels)", "retrained", 25627, 1, "C, A', B'",
     "§37.2 B; receptive field 8,191 steps"),
    ("tcn-raw-oracle", "raw-input TCN, oracle (+ 4 constant t = 0 temperature channels)", "retrained", 25951, 1,
     "C, A', B'", "§37.2 B"),
    ("ewma-tcn", "EWMA-TCN (step 1, TPEL-style, 108 EWMA features)", "retrained", 7924, 1, "C, A', B'",
     "7.9 k; §37.2 C on the three folds"),
    ("tnn-port", "TNN port (step 1)", "retrained", 506, 1, "C, A'", "our port of the TNN"),
    ("gru-dissertation", "GRU, Kirchgässner dissertation 2024", "published", 24700, 1, "C", "24.7 k as published"),
    ("tnn-dissertation", "TNN, same dissertation", "published", 1800, 1, "C", "1.8 k as published"),
    ("tcn-dissertation", "stateless TCN, same dissertation", "published", 49000, 1, "C", "49 k as published"),
    ("tnn-hpo", "TNN with hyper-parameter search, EAAI 2023", "published", 1500, 1, "A'", "1.5 k as published"),
    ("tnn-small", "TNN small, same paper", "published", 64, 1, "A'", "64 as published"),
    ("pfndm", "pfNDM, IEEE TVT 2025", "published", 15200, 8, "B'", "15.2 k as published; trained at 0.25 Hz"),
    ("complexndm", "complexNDM, arXiv 2511.16093", "published", 8000, 1, "B'",
     "8 k as published; counted at 2 Hz as in plan §37.3"),
)

def caveats(folds: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """The two caveats (session counts from ``fold_table``)."""
    n = " / ".join(str(folds[f]["n_train_sessions"]) for f in folds)
    names = " / ".join(LABEL[f] for f in folds)
    return [f"The 2-Hz rows are strongly autocorrelated, so they are not independent samples: the independent unit is "
            f"the session ({n} training sessions on folds {names}). Samples per parameter is a size ratio, not a "
            "count of independent observations.",
            "The published models were trained on the complement of their own test sets, which may differ from our "
            "training split of the same fold by a validation session (ours holds the fold's validation and HPO "
            "sessions out of training); their ratios are computed with our fold's training rows."]


def session_rows(csv: Path | str) -> dict[int, int]:
    """{profile_id: rows} of the raw CSV (column ``profile_id`` only)."""
    import pandas as pd

    pid = pd.read_csv(csv, usecols=["profile_id"])["profile_id"].to_numpy()
    ids, counts = np.unique(pid.astype(np.int64), return_counts=True)
    return {int(i): int(c) for i, c in zip(ids, counts)}


def fold_table(rows: Mapping[int, int], fold_cfg: Mapping[str, Mapping[str, Sequence[int]]],
               folds: Sequence[str] = FOLDS) -> dict[str, dict[str, Any]]:
    """Per fold: the roles (``make_fold`` over the CSV's sessions) and the training sessions' rows and hours."""
    out = {}
    for name in folds:
        r = fold_cfg[name]
        f = make_fold(name, rows, r.get("test", ()), r.get("val", ()), r.get("hpo", ()) or ())
        n = int(sum(rows[p] for p in f.train))
        out[name] = {"test": list(f.test), "val": list(f.val), "hpo": list(f.hpo), "train": list(f.train),
                     "n_train_sessions": len(f.train), "train_rows": n, "train_hours": n / RATE_HZ / 3600.0}
    return out


def ratio(rows: int, params: int, divisor: int = 1) -> float:
    """Training samples per parameter (``divisor`` 8: the 0.25-Hz block means of a 0.25-Hz model)."""
    return rows / divisor / params


def iround(x: float) -> int:
    """Half-up rounding (no banker's rounding of an exact .5)."""
    return int(math.floor(x + 0.5))


def compute(csv: Path | str = CSV) -> dict[str, Any]:
    rows = session_rows(csv)
    folds = fold_table(rows, load_config()["folds"])
    models = []
    for key, label, cls, params, div, own, note in MODELS:
        models.append({"key": key, "model": label, "class": cls, "params": params,
                       "rate_hz": RATE_HZ / div, "rate_divisor": div, "own_protocol_fold": own, "note": note,
                       "samples_per_param": {f: ratio(folds[f]["train_rows"], params, div) for f in folds}})
    return {"plan": "§37.3", "script": "scripts/17_samples_per_param.py", "csv": Path(csv).name,
            "csv_rows": int(sum(rows.values())), "n_sessions": len(rows), "rate_hz": RATE_HZ,
            "fold_source": "configs/data.yaml folds via thermal.data.splits.make_fold (train = every other session)",
            "folds": folds, "models": models, "caveats": caveats(folds)}


def render(res: Mapping[str, Any]) -> str:
    F = res["folds"]
    lines = ["# Step 17: training samples per parameter (plan §37.3)", "",
             f"Written by `{res['script']}` (deterministic; no model, no prediction, no metric read). Training rows from "
             f"`{res['csv']}` ({res['csv_rows']:,} rows, {res['n_sessions']} sessions, one row = one {res['rate_hz']:g}-Hz "
             f"sample), folds from {res['fold_source']}. Hours = rows / 2 / 3,600. Samples per parameter = training "
             "rows / effective parameters (a 0.25-Hz model: rows / 8, its 8-sample block means), rounded half up.", "",
             "**Caveats (carried with these numbers wherever they appear).**", ""]
    lines += [f"{i}. {c}" for i, c in enumerate(res["caveats"], 1)]
    lines += ["", "**Table S1. Training data per fold**", ""]
    body = [[LABEL[f], ", ".join(map(str, F[f]["test"])), ", ".join(map(str, F[f]["val"])) or "–",
             ", ".join(map(str, F[f]["hpo"])) or "–", F[f]["n_train_sessions"], f"{F[f]['train_rows']:,}",
             f"{F[f]['train_hours']:.1f}"] for f in F]
    lines.append(markdown_table(["fold", "test", "val", "HPO", "training sessions", "training rows", "hours"], body,
                                "llllrrr"))
    lines += ["", "**Table S2. Training samples per parameter** (every model on every fold's training rows; the own "
              "protocol column names the folds a model was or will be trained on)", ""]
    hdr = ["model", "class", "effective parameters", "rate", "own protocol"] + [LABEL[f] for f in F] + ["note"]
    body = []
    for m in res["models"]:
        body.append([m["model"], m["class"], f"{m['params']:,}", f"{m['rate_hz']:g} Hz", m["own_protocol_fold"]]
                    + [f"{iround(m['samples_per_param'][f]):,}" for f in F] + [m["note"]])
    lines.append(markdown_table(hdr, body, "llrll" + "r" * len(F) + "l"))
    lines += ["", "Not listed: the random forest and gradient boosting of §37.2 D (their size column is the number of "
              "leaves, known only after the fits) and the LSTM search widths 55 / 110 of §37.2 A (15,844 / 55,884 "
              "parameters; the selected width is known after the search).", ""]
    for f in F:
        lines.append(f"Training sessions, fold {LABEL[f]} ({F[f]['n_train_sessions']}): "
                     + ", ".join(map(str, F[f]["train"])) + ".")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=str(CSV), help="raw CSV with a profile_id column (default: %(default)s)")
    ap.add_argument("--out", default=str(OUT), help="output stem: <out>.json and <out>.md (default: %(default)s)")
    a = ap.parse_args(argv)
    res = compute(a.csv)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    out.with_suffix(".md").write_text(render(res), encoding="utf-8")
    for f, d in res["folds"].items():
        print(f"fold {LABEL[f]}: {d['n_train_sessions']} training sessions, {d['train_rows']:,} rows, "
              f"{d['train_hours']:.1f} h")
    print(f"-> {out.with_suffix('.json')}, {out.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
