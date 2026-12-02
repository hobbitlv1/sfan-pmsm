#!/usr/bin/env python
"""Step 22: the quantities reported without a gate for the series-state arms, beside the base and the
headline model -> ``reports/step22_series_report.{md,json}``. Reads the stored checkpoints (``model.pt``) only: the
learned constants of each model. No data, no prediction and no row of any split is read.

    python -I scripts/22_series_report.py [--seeds 0 1 2] [--runs-root reports/runs]

Per variant (fold C, the ``oracle`` folder's checkpoint) and seed: the nominal time constants, the effective copper
residues at the nominal poles (``thermal.eval.series``: unique, comparable with the plain residues of a model without
series states) and the response of the linear part to a unit copper step (minimum, final value, times to 10 % and 50 %
of the final value). Variants: ``v3-dense`` (the headline model, signed residues), ``v3d-rpos`` (the base of the arms),
``s22-series-cu`` and ``s22-series-all``; a variant without complete runs is skipped with a note.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from thermal.eval import series as S  # noqa: E402
from thermal.eval.report import markdown_table  # noqa: E402
from thermal.models.sfan import SFAN, SFANConfig  # noqa: E402

VARIANTS: tuple[str, ...] = ("v3-dense", "v3d-rpos", "s22-series-cu", "s22-series-all")
TEXT = {"v3-dense": "headline model (signed residues)", "v3d-rpos": "base of the arms (copper residues >= 0)",
        "s22-series-cu": "arm A: series states on the copper channel", "s22-series-all": "arm B: on all six channels"}
OUT = REPO_ROOT / "reports" / "step22_series_report"


def load_model(run: Path) -> SFAN:
    ck = torch.load(run / "model.pt", weights_only=False, map_location="cpu")
    model = SFAN(SFANConfig.from_dict(ck["config"]))
    model.load_state_dict(ck["state_dict"])
    return model.eval()


def ms(values: Sequence[float], nd: int = 2) -> str:
    v = np.asarray(values, dtype=float)
    return f"{v.mean():.{nd}f} ± {v.std():.{nd}f}"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--runs-root", type=Path, default=REPO_ROOT / "reports" / "runs")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    notes: list[str] = []
    reps: dict[str, list[dict[str, Any]]] = {}
    for v in VARIANTS:
        per = []
        for s in a.seeds:
            run = a.runs_root / f"sfan__{v}__C__oracle__dg-slew1__s{s}"
            if not (run / "model.pt").is_file():
                notes.append(f"{run.name}: no model.pt, skipped")
                continue
            r = S.series_report(load_model(run))
            r["seed"] = s
            per.append(r)
        if per:
            reps[v] = per
    outs = next(iter(reps.values()))[0]["outputs"]
    K = len(next(iter(reps.values()))[0]["tau0_s"])
    stamp = time.strftime("%Y-%m-%d %H:%M %Z")
    md = ["# Step 22 (plan §66): effective copper residues and the copper step response", "",
          f"Generated {stamp} by `scripts/22_series_report.py` from the stored fold-C checkpoints (the `oracle` "
          "folder's `model.pt`; learned constants only, no data and no prediction read). Seed mean ± sd (ddof 0) over "
          f"the seeds {a.seeds}. Definitions: `src/thermal/eval/series.py`.", ""]
    if notes:
        md += ["Skipped: " + "; ".join(notes) + ".", ""]
    md += ["## 1. Nominal time constants [min]", "",
           markdown_table(["variant"] + [f"pole {k + 1}" for k in range(K)],
                          [[f"`{v}`"] + [ms([r["tau0_s"][k] / 60.0 for r in per]) for k in range(K)]
                           for v, per in reps.items()], align="l" + "r" * K), ""]
    for oi, o in enumerate(outs):
        md += [f"## 2.{oi + 1} Effective copper residues at the nominal poles, output `{o}` [K per unit loss]", "",
               markdown_table(["variant"] + [f"pole {k + 1}" for k in range(K)] + ["negative (per seed)", "sum"],
                              [[f"`{v}`"] + [ms([r["R_eff_copper"][oi][k] for r in per]) for k in range(K)]
                               + [", ".join(str(r["n_negative_R_eff_copper"][oi]) for r in per),
                                  ms([r["dc_gain_copper_k"][oi] for r in per])]
                               for v, per in reps.items()], align="l" + "r" * (K + 2)), ""]
    md += ["## 3. Response of the linear part to a unit copper step at the nominal poles", "",
           "Minimum below zero = a dip before the rise. Times from the step to the first sample at or above 10 % and "
           "50 % of the final value.", ""]
    for oi, o in enumerate(outs):
        md += [f"Output `{o}`:", "",
               markdown_table(["variant", "minimum [K]", "final value [K]", "t10 [s]", "t50 [min]"],
                              [[f"`{v}`", ms([r["copper_step"]["min_k"][oi] for r in per]),
                                ms([r["copper_step"]["final_k"][oi] for r in per]),
                                ms([r["copper_step"]["t10_s"][oi] for r in per], 1),
                                ms([r["copper_step"]["t50_s"][oi] / 60.0 for r in per])]
                               for v, per in reps.items()], align="l" + "r" * 4), ""]
    md += ["## 4. Variants", ""] + [f"- `{v}`: {TEXT[v]}, seeds {[r['seed'] for r in per]}" for v, per in reps.items()]
    md += [""]
    a.out.with_suffix(".md").write_text("\n".join(md), encoding="utf-8")
    a.out.with_suffix(".json").write_text(json.dumps({"generated": stamp, "seeds": a.seeds, "notes": notes,
                                                      "variants": reps}, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {a.out.with_suffix('.md')} and {a.out.with_suffix('.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
