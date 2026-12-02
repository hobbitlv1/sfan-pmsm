#!/usr/bin/env python
"""Step 21: how often the manuscript's decision rule declares a difference that is not there.

    python -I scripts/21_decision_rule.py                 # -> reports/step21_decision_rule.{md,json}
    python -I scripts/21_decision_rule.py --trials 200000 --out DIR/name   # fewer trials / another stem (tests)

The rule (manuscript, "Metrics and Decision Rules"): two arms of three seeds each are "better" or "worse"
only when their means differ by more than the larger of the two seed standard deviations in the population form
(ddof 0); otherwise they are "indistinguishable". A published number carries no seed spread here, so a margin against
it inside the seed sd of this work is a tie (one arm against a constant).

A property of the rule alone: no model is built, no data and no prediction are read. With n seeds per arm, equal true
means, normal seed noise of sd sigma and equal variances, n s^2 / sigma^2 is chi-square with n - 1 degrees of freedom;
for n = 3 that is an exponential law, P(s < d) = 1 - exp(-3 d^2 / (2 sigma^2)), and with E[exp(-t Z^2)] =
(1 + 2 t)^(-1/2) for a standard normal Z the rate has a closed form:

    two arms       D ~ N(0, 2 sigma^2 / 3):  E[(1 - exp(-Z^2))^2]  = 1 - 2 / sqrt(3) + 1 / sqrt(5)  = 0.2925
    one arm, const D ~ N(0, sigma^2 / 3):    E[1 - exp(-Z^2 / 2)]  = 1 - 1 / sqrt(2)                = 0.2929

The simulation reproduces both, and gives what has no closed form here: unequal variances, heavy-tailed noise, and the
probability that a true difference is declared in its direction. ``count_verdict_cells`` counts the verdict cells of
the manuscript's tables (cells made of the rule's words only), so that the statement on the number of comparisons has
a count behind it. Deterministic (one Generator, seeded per case).
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "reports" / "step21_decision_rule"
MANUSCRIPT = REPO / "paper" / "symmetry" / "main.tex"
N_SEEDS = 3
TRIALS = 4_000_000
SEED = 21
CHUNK = 500_000
VERDICT_WORDS: frozenset[str] = frozenset({"better", "worse", "tie", "indistinguishable", "indist."})
FILLER_WORDS: frozenset[str] = frozenset({"mixed"})

# (key, description, true difference in units of the seed sd, sd of arm b over sd of arm a, noise, one arm?)
CASES: tuple[tuple[str, str, float, float, str, bool], ...] = (
    ("null", "two arms, equal means, normal noise, equal variances", 0.0, 1.0, "normal", False),
    ("null_const", "one arm against a constant equal to its true mean, normal noise", 0.0, 1.0, "normal", True),
    ("null_ratio2", "two arms, equal means, normal noise, sd ratio 2", 0.0, 2.0, "normal", False),
    ("null_ratio4", "two arms, equal means, normal noise, sd ratio 4", 0.0, 4.0, "normal", False),
    ("null_t3", "two arms, equal means, Student-t noise (3 degrees of freedom), equal variances", 0.0, 1.0, "t3",
     False),
    ("delta1", "two arms, true difference of 1 seed sd, normal noise, equal variances", 1.0, 1.0, "normal", False),
    ("delta2", "two arms, true difference of 2 seed sd, normal noise, equal variances", 2.0, 1.0, "normal", False),
    ("delta3", "two arms, true difference of 3 seed sd, normal noise, equal variances", 3.0, 1.0, "normal", False),
)


def closed_form_two_arms() -> float:
    """Rate of a declared difference for two arms of three seeds: equal means, normal noise, equal variances."""
    return 1.0 - 2.0 / math.sqrt(3.0) + 1.0 / math.sqrt(5.0)


def closed_form_one_arm() -> float:
    """Rate at which a three-seed mean lies farther from its true mean than its own population sd (normal noise)."""
    return 1.0 - 1.0 / math.sqrt(2.0)


def declares(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The §34 rule on seed values ``a``, ``b`` of shape (..., n): -1 = a lower beyond the larger sd, +1 = a higher
    beyond it, 0 = indistinguishable (|difference of means| <= the larger population sd, as in the project's code)."""
    d = a.mean(axis=-1) - b.mean(axis=-1)
    thr = np.maximum(a.std(axis=-1), b.std(axis=-1))
    return np.where(np.abs(d) <= thr, 0, np.sign(d)).astype(np.int8)


def declares_const(a: np.ndarray, c: float) -> np.ndarray:
    """The §0.3 rule against a number without spread: -1 / +1 only when |mean(a) - c| > the population sd of a."""
    d = a.mean(axis=-1) - c
    return np.where(np.abs(d) <= a.std(axis=-1), 0, np.sign(d)).astype(np.int8)


def _noise(rng: np.random.Generator, shape: tuple[int, int], noise: str) -> np.ndarray:
    if noise == "normal":
        return rng.standard_normal(shape)
    if noise == "t3":  # unit variance: Var(t_3) = 3
        return rng.standard_t(3, size=shape) / math.sqrt(3.0)
    raise ValueError(f"unknown noise {noise!r}")


def simulate(trials: int, seed: int, delta: float = 0.0, sd_ratio: float = 1.0, noise: str = "normal",
             one_arm: bool = False, n_seeds: int = N_SEEDS) -> dict[str, Any]:
    """Monte Carlo of the rule. Arm a has true mean 0 and sd 1; arm b has true mean ``delta`` and sd ``sd_ratio``
    (so a is truly lower when delta > 0). ``one_arm``: a against the constant ``delta``. Returns the rates of
    'a lower', 'a higher' and of any declared difference, with the binomial standard error of the last."""
    if trials <= 0 or n_seeds < 2:
        raise ValueError("trials must be positive and n_seeds at least 2")
    rng = np.random.default_rng(seed)
    low = high = done = 0
    while done < trials:
        m = min(CHUNK, trials - done)
        a = _noise(rng, (m, n_seeds), noise)
        v = declares_const(a, delta) if one_arm else declares(a, delta + sd_ratio * _noise(rng, (m, n_seeds), noise))
        low += int((v < 0).sum())
        high += int((v > 0).sum())
        done += m
    p = (low + high) / trials
    return {"trials": trials, "seed": seed, "n_seeds": n_seeds, "delta_sd": delta, "sd_ratio": sd_ratio, "noise": noise,
            "one_arm": one_arm, "rate_any": p, "rate_a_lower": low / trials, "rate_a_higher": high / trials,
            "se_any": math.sqrt(p * (1.0 - p) / trials)}


def _plain(cell: str) -> str:
    s = re.sub(r"\\(?:textbf|emph|textit)\{([^{}]*)\}", r"\1", cell)
    s = re.sub(r"\\[a-zA-Z]+\*?(?:\{[^{}]*\})*", " ", s)
    return re.sub(r"\s+", " ", re.sub(r"[{}$~]", " ", s)).strip().lower()


def count_verdict_cells(tex: str) -> dict[str, Any]:
    """Verdict cells of the manuscript's tables: cells whose words, split on '/', are all words of the rule (with at
    least one of them). Returns the count per table label, the number of cells and the number of single verdicts."""
    per: dict[str, dict[str, int]] = {}
    for m in re.finditer(r"\\begin\{table\}.*?\\end\{table\}", tex, flags=re.S):
        block = m.group(0)
        lab = re.search(r"\\label\{(tab:[^}]*)\}", block)
        body = re.search(r"\\begin\{tabularx?\}(.*?)\\end\{tabularx?\}", block, flags=re.S)
        if not body:
            continue
        cells = verdicts = 0
        for row in re.split(r"\\\\", body.group(1)):
            for cell in row.split("&"):
                parts = [p.strip() for p in _plain(cell).split("/")]
                if all(p in VERDICT_WORDS | FILLER_WORDS for p in parts) and any(p in VERDICT_WORDS for p in parts):
                    cells += 1
                    verdicts += sum(p in VERDICT_WORDS for p in parts)
        if cells:
            per[lab.group(1) if lab else f"table@{m.start()}"] = {"cells": cells, "verdicts": verdicts}
    return {"per_table": per, "tables": len(per), "cells": sum(v["cells"] for v in per.values()),
            "verdicts": sum(v["verdicts"] for v in per.values())}


def build(trials: int = TRIALS, seed: int = SEED, manuscript: Path | None = MANUSCRIPT) -> dict[str, Any]:
    cases = {}
    for i, (key, desc, delta, ratio, noise, one_arm) in enumerate(CASES):
        cases[key] = {"description": desc, **simulate(trials, seed + i, delta, ratio, noise, one_arm)}
    doc: dict[str, Any] = {
        "rule": "better / worse only when |difference of the two three-seed means| > the larger of the two seed sds "
                "(ddof 0); against a number without spread: > the seed sd of this work",
        "closed_form": {"two_arms": closed_form_two_arms(), "one_arm_const": closed_form_one_arm(),
                        "two_arms_expr": "1 - 2/sqrt(3) + 1/sqrt(5)", "one_arm_const_expr": "1 - 1/sqrt(2)"},
        "cases": cases,
    }
    if manuscript is not None and Path(manuscript).is_file():
        doc["verdict_cells"] = count_verdict_cells(Path(manuscript).read_text(encoding="utf-8"))
    return doc


def _pct(x: float, nd: int = 1) -> str:
    return f"{100.0 * x:.{nd}f}%"


def render(doc: dict[str, Any]) -> str:
    cf, cases = doc["closed_form"], doc["cases"]
    n = cases["null"]["trials"]
    out = ["# Step 21: the decision rule under no true difference (plan §48)", "",
           f"Rule: {doc['rule']}.", "",
           "A property of the rule alone; no model, no data, no test read. Three seeds per arm; arm a has true mean 0 "
           "and sd 1, arm b true mean = the stated difference and sd = the stated ratio.", "",
           "## Closed form (equal true means, normal seed noise, equal variances)", "",
           f"- two arms: {cf['two_arms_expr']} = {cf['two_arms']:.4f} ({_pct(cf['two_arms'])}); "
           f"{_pct(cf['two_arms'] / 2.0)} in each direction",
           f"- one arm against a constant: {cf['one_arm_const_expr']} = {cf['one_arm_const']:.4f} "
           f"({_pct(cf['one_arm_const'])})", "",
           f"## Simulation ({n:,} comparisons per case)", "",
           "| case | declared, any direction | a lower | a higher | standard error |",
           "| --- | ---: | ---: | ---: | ---: |"]
    for c in cases.values():
        out.append(f"| {c['description']} | {_pct(c['rate_any'])} | {_pct(c['rate_a_lower'])} | "
                   f"{_pct(c['rate_a_higher'])} | {_pct(c['se_any'], 2)} |")
    alt = [cases[k]["rate_any"] for k in ("null_ratio2", "null_ratio4", "null_t3")]
    out += ["", f"Reading. With no true difference the rule declares one in {_pct(cases['null']['rate_any'], 0)} of "
            "comparisons: it is a screen at roughly one seed sd, not a test at the 5% level. Unequal variances and "
            f"heavy-tailed noise change the rate little ({_pct(min(alt))} to {_pct(max(alt))} in the three cases "
            "above). A true difference of one seed sd is declared in its direction "
            f"in {_pct(cases['delta1']['rate_a_lower'], 0)} of comparisons, of two in "
            f"{_pct(cases['delta2']['rate_a_lower'], 0)}, of three in {_pct(cases['delta3']['rate_a_lower'], 0)}. "
            "Seed noise in the manuscript's tables is neither independent across cells (the same runs feed several "
            "cells) nor known to be normal, so these rates describe the rule, not the tables."]
    vc = doc.get("verdict_cells")
    if vc:
        out += ["", "## Verdict cells in the manuscript's tables", "",
                f"{vc['cells']} cells in {vc['tables']} tables carry {vc['verdicts']} single verdicts (a cell such as "
                "'better / worse' carries two). No correction for the number of comparisons is applied in the "
                "manuscript.", "", "| table | cells | verdicts |", "| --- | ---: | ---: |"]
        out += [f"| {k} | {v['cells']} | {v['verdicts']} |" for k, v in vc["per_table"].items()]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trials", type=int, default=TRIALS)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--manuscript", type=Path, default=MANUSCRIPT)
    ap.add_argument("--out", type=Path, default=OUT, help="output stem (.json and .md are added)")
    args = ap.parse_args(argv)
    doc = build(args.trials, args.seed, args.manuscript)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    args.out.with_suffix(".md").write_text(render(doc), encoding="utf-8")
    null = doc["cases"]["null"]
    print(f"two arms, no true difference: {_pct(null['rate_any'], 2)} declared (closed form "
          f"{_pct(doc['closed_form']['two_arms'], 2)}); wrote {args.out}.{{json,md}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
