"""Step 16 gate (v): the fold-D read of the jointly trained initializer (one candidate, ``s16-f0joint-mix10``
or, when it failed the fold-C gates and the ablation passed them, ``s16-f0joint-dense5``) against the step-16 default
model ``v3d-rpos``. The pure part of ``scripts/16_f0_joint.py read-d``: the folder plan, the completeness check (run
before any prediction is opened), the decision rule. No model is run here; the rows come from
``f0_fold_d.folder_rows`` (its fold-D guards unchanged: fold-D test sessions only, the cached rotor label equal to the
stored one, the stored metrics recomputed).

**Folders (seeds 0-2 each).** Candidate ``confirm.d_run_name(candidate, init, seed)`` for init ``f0`` (its comparable
start), ``oracle`` (lsq) and ``cold``, all three written by the training run and listed in its ``done.json``; base
``v3d-rpos`` for ``oracle`` (lsq) and ``cold`` (the training run) and ``oracle-f0rest`` (the frozen rest-trained start
rule, written by ``scripts/15_f0_rest.py test-read-d``; not listed in the training run's ``done.json``, so it is
checked by its files).

**Decision rule (the §34 larger-sd rule throughout, ``confirm.larger_sd``: difference of the seed means against the
larger of the two seed sds, ddof 0; lower is better on every key).**

* (v-a) candidate f0 against base lsq: D1-D4 of §36.14 A (``f0_fold_d.decide_d`` with ``arm_init='f0'``,
  ``same_variant=False``; D1's "nothing to fix" condition on the base's lsq rows) must pass.
* (v-b) candidate f0 against base f0-rest, the declared comparable rule: ``first20_mae`` (pooled first-20-min pm MAE)
  and ``linf_max`` (pooled pm raw L-inf) both not worse and at least one better = pass; indistinguishable on both =
  "reported, not adopted"; worse (or n/a) on either = fail.
* Gate (v) = (v-a) and (v-b).
* Context, no gate: candidate lsq against base lsq (D1-D4, ``decide_d`` with both inits 'oracle'), candidate cold
  against base cold on ``pooled_mse`` and ``linf_max``.

**What the outcome means (fixed before the runs).** A pass makes the candidate the default of future
training runs and triggers the dated amendment 36.22 before any launch (published folds read once under f0, lsq and
cold; nothing in the paper changes by itself). A fail at any gate: the candidate enters the ablation record, nothing
is adopted, rpos and f0-rest stay.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from thermal.eval import confirm as C
from thermal.eval import f0_fold_d as FD
from thermal.eval import pilot as P

#: Candidates of §36.21 (the primary first) and the base.
CANDIDATES: tuple[str, ...] = ("s16-f0joint-mix10", "s16-f0joint-dense5")
BASE: str = "v3d-rpos"
SEEDS: tuple[int, ...] = (0, 1, 2)
#: Folder tags read per side (tag -> label).
CAND_INITS: dict[str, str] = {"f0": "f0", "oracle": "lsq", "cold": "cold"}
BASE_INITS: dict[str, str] = {"oracle": "lsq", "cold": "cold", FD.TAG: "f0-rest"}
#: Folders of each side written by the training run (listed in its done.json).
CAND_LISTED: tuple[str, ...] = ("oracle", "cold", "f0")
BASE_LISTED: tuple[str, ...] = ("oracle", "cold")
#: Files every folder read must hold (``folder_rows`` reads config.yaml, metrics.json, per_profile.csv, preds.npz).
FOLDER_FILES: tuple[str, ...] = ("config.yaml", "metrics.json", "per_profile.csv", "preds.npz")
#: (v-b) and the cold context: keys.
VB_KEYS: tuple[str, ...] = ("first20_mae", "linf_max")
COLD_KEYS: tuple[str, ...] = ("pooled_mse", "linf_max")
GATE_TEXT: dict[str, str] = {
    "v-a": "candidate f0 against base lsq: D1-D4 of §36.14 A (f0_fold_d.decide_d)",
    "v-b": "candidate f0 against base f0-rest: first-20-min pm MAE and pm raw L∞ both not worse, at least one better; "
           "indistinguishable on both = reported, not adopted",
    "ctx-lsq": "context: candidate lsq against base lsq (D1-D4)",
    "ctx-cold": "context: candidate cold against base cold (pooled pm MSE, pm raw L∞)",
}


# ----------------------------------------------------------------------------------------------
# the plan of the read and the completeness check
# ----------------------------------------------------------------------------------------------
def read_plan(candidate: str = CANDIDATES[0], base: str = BASE, seeds: Sequence[int] = SEEDS) -> list[dict[str, Any]]:
    """Per seed: the two primaries and every folder read, {'cand' | 'base': {tag: folder name}}."""
    if candidate not in CANDIDATES:
        raise ValueError(f"candidate {candidate!r} not in {CANDIDATES}")
    if candidate == base:
        raise ValueError("the candidate and the base must differ")
    out = []
    for s in seeds:
        s = int(s)
        folders = {"cand": {t: C.d_run_name(candidate, t, s) for t in CAND_INITS},
                   "base": {t: C.d_run_name(base, t, s) for t in BASE_INITS}}
        out.append({"seed": s, "candidate": candidate, "base": base, "cand_primary": C.d_run_name(candidate, "oracle", s),
                    "base_primary": C.d_run_name(base, "oracle", s), "folders": folders})
    return out


def completeness_problems(root: Path | str, plan: Sequence[Mapping[str, Any]]) -> list[str]:
    """Every reason the read cannot start (empty = complete), from folder and file existence and the two done.json
    files only (no prediction or metric is opened): each primary finished and not failed with its training-run
    folders listed in done.json (``confirm.run_set_complete``), and every folder read holding ``FOLDER_FILES``."""
    root = Path(root)
    problems = []
    for it in plan:
        for primary, listed in ((it["cand_primary"], CAND_LISTED), (it["base_primary"], BASE_LISTED)):
            ok, why = C.run_set_complete(root, primary, listed, warn=False)
            if not ok:
                problems.append(f"{primary}: {why}")
        for name in [n for side in ("cand", "base") for n in it["folders"][side].values()]:
            missing = [f for f in FOLDER_FILES if not (root / name / f).exists()]
            if missing:
                problems.append(f"{name}: {', '.join(missing)} missing")
    return list(dict.fromkeys(problems))


# ----------------------------------------------------------------------------------------------
# the decision rule
# ----------------------------------------------------------------------------------------------
def _cmp(arm_rows: Sequence[Mapping[str, Any]], base_rows: Sequence[Mapping[str, Any]], key: str) -> dict[str, Any]:
    a = [float(r[key]) for r in arm_rows]
    b = [float(r[key]) for r in base_rows]
    c = C.larger_sd(a, b)
    return {"key": key, "arm": {"values": a, "mean": c["arm_mean"], "sd": c["arm_sd"]},
            "base": {"values": b, "mean": c["base_mean"], "sd": c["base_sd"]}, "delta": c["diff"],
            "threshold": c["threshold"], "verdict": c["class"], "degenerate": c["degenerate"]}


def _pair(arm_rows: Sequence[Mapping[str, Any]], arm_init: str, base_rows: Sequence[Mapping[str, Any]],
          base_init: str) -> tuple[str, str, list[int]]:
    v_a, s_a = FD._check_rows(arm_rows, arm_init, f"candidate ({arm_init})")
    v_b, s_b = FD._check_rows(base_rows, base_init, f"base ({base_init})")
    if s_a != s_b:
        raise ValueError(f"candidate seeds {s_a} vs base seeds {s_b}")
    if v_a == v_b:
        raise ValueError(f"candidate and base rows of the same variant {v_a!r}")
    return v_a, v_b, s_a


def decide_vb(cand_f0_rows: Sequence[Mapping[str, Any]], base_rest_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """(v-b): candidate f0 (init 'f0') against base f0-rest (init ``oracle-f0rest``) on ``VB_KEYS``."""
    v_a, v_b, seeds = _pair(cand_f0_rows, "f0", base_rest_rows, FD.TAG)
    checks = {k: _cmp(cand_f0_rows, base_rest_rows, k) for k in VB_KEYS}
    cls = [checks[k]["verdict"] for k in VB_KEYS]
    not_worse = all(c in (P.BETTER, P.SAME) for c in cls)
    if not_worse and P.BETTER in cls:
        outcome, ok = "pass", True
    elif all(c == P.SAME for c in cls):
        outcome, ok = "indistinguishable on both: reported, not adopted", False
    else:
        bad = ", ".join(f"{k} {checks[k]['verdict']}" for k in VB_KEYS if checks[k]["verdict"] not in (P.BETTER, P.SAME))
        outcome, ok = f"fail ({bad})", False
    return {"variant": v_a, "base_variant": v_b, "seeds": seeds, "checks": checks, "pass": ok, "outcome": outcome}


def context_cold(cand_cold_rows: Sequence[Mapping[str, Any]], base_cold_rows: Sequence[Mapping[str, Any]]
                 ) -> dict[str, Any]:
    """Context: candidate cold against base cold on ``COLD_KEYS`` (classes only, no gate)."""
    v_a, v_b, seeds = _pair(cand_cold_rows, "cold", base_cold_rows, "cold")
    return {"variant": v_a, "base_variant": v_b, "seeds": seeds,
            "checks": {k: _cmp(cand_cold_rows, base_cold_rows, k) for k in COLD_KEYS}}


def decide_v(rows: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]]) -> dict[str, Any]:
    """Gate (v) of §36.21 from the per-seed ``folder_rows`` {'cand': {tag: rows}, 'base': {tag: rows}} (tags
    ``CAND_INITS`` / ``BASE_INITS``): (v-a), (v-b), the verdict, and the two context reads."""
    cand, base = rows["cand"], rows["base"]
    va = FD.decide_d(cand["f0"], base["oracle"], arm_init="f0", base_init="oracle", same_variant=False)
    vb = decide_vb(cand["f0"], base[FD.TAG])
    ctx_lsq = FD.decide_d(cand["oracle"], base["oracle"], arm_init="oracle", base_init="oracle", same_variant=False)
    ctx_cold = context_cold(cand["cold"], base["cold"])
    if va["variant"] != vb["variant"] or va["base_variant"] != vb["base_variant"]:
        raise ValueError("(v-a) and (v-b) read different variants")
    passed = bool(va["all_pass"] and vb["pass"])
    if passed:
        verdict = ("gate (v) passes ((v-a) D1-D4 against lsq and (v-b) against f0-rest): per §36.21 the candidate "
                   "becomes the default of future training runs and amendment 36.22 comes before any launch; nothing "
                   "in the paper changes by itself")
    else:
        failed = [n for n, ok in (("v-a", va["all_pass"]), ("v-b", vb["pass"])) if not ok]
        verdict = (f"gate (v) not passed ({', '.join(failed)}): reported, not adopted; the candidate enters the "
                   "ablation record, rpos and f0-rest stay")
    return {"candidate": va["variant"], "base": va["base_variant"], "seeds": va["seeds"], "v_a": va, "v_b": vb,
            "passed": passed, "verdict": verdict, "context_lsq": ctx_lsq, "context_cold": ctx_cold}


def fmt_class(c: str) -> str:
    """Bold for a failing class (worse / n/a) in the report."""
    return f"**{c}**" if c in (P.WORSE, P.NA) else c
