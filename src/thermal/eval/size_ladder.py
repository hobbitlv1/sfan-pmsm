"""Step 17: accuracy against model size and training samples per parameter -- the reading side of the
six-rung size ladder of the step-16 default model (``sfan_v3d_rpos``, variant ``v3d-rpos``). Used by
``scripts/17_size_ladder.py``; no model is run here.

**Rungs (``RUNGS``: the table of §37.3 as data).** Six new sizes ``s17-size-{xs, s, m, l, xl, xxl}`` and the default
``v3d-rpos``; the four size keys ``K``, ``J``, ``loss_hidden``, ``dense_hidden`` varied together; effective parameters
(``param_counts()['total']``) and states (K·J + K + 5 + (J + 1) + 5) as the plan states them. ``Rung.f0_params`` = the
parameter count of the rung's f0-rest (the 36.11 recipe ``dense5-sp-rest``: one tanh layer of width 5 on the input
width 4 + 14 + J, output width K·J + 5): (4 + 14 + J + 1)·5 + (5 + 1)·(K·J + 5), 443 for the default (equal to the
stored ``f0_info.json`` of the default's fold-D f0-rest runs).

**Folders.** ``run_name(variant, fold, tag, seed)`` = ``sfan__<variant>__<fold>__<tag>__dg-slew1__s<seed>``; tags
``oracle`` (lsq) and ``cold`` (written by the training run and listed in its primary's ``done.json``) and
``oracle-f0rest`` (written by the f0-rest distillation, not listed in ``done.json``: checked by its files, ``f0_info.json``
included). ``completeness_problems`` lists every reason a read cannot start from folder / file existence and the
primaries' ``done.json`` only (nothing else is opened).

**Knee (``knee``; the specification "Non-test first").** Fold C only, every rung, seeds 0-2, under lsq (``oracle``) and
``cold``: per rung and seed the pooled pm MSE and the pm robust L-inf after the 20-min burn-in on {58 (hpo), 71 (val)}
with the reader and the definitions of ``eval.pilot`` (``read_nontest_rows``: rows whose split is not hpo / val are
dropped on the split column before any value is parsed; ``start_signals``: the n-weighted pooled MSE and the
per-profile ``linf_robust_after_burn_in`` of 58 and 71, mean and max). The knee reads ``config.yaml`` (spec and model
config, checked against the rung) and ``per_profile.csv`` of the ``oracle`` and ``cold`` folders of fold C and nothing
else: no ``metrics.json`` (its ``splits`` block holds the test aggregates), no ``preds.npz``. Verdicts against the
default by the §34 rule (``pilot.compare``: difference of the seed means against the larger of the two seed sds,
ddof 0; better / worse / indistinguishable, n/a when non-finite). The two statements whose form the plan fixed: "the
smallest rung indistinguishable from the default on {58, 71} on both signals" and "whether any larger rung is better
than the default beyond the larger sd on both signals", each per start (lsq, cold) and combined (``READINGS``).

**Read (``read``; the test curves, once per fold).** Per rung, seed and start (f0-rest = ``oracle-f0rest``, lsq =
``oracle``, cold): the test aggregates of the run's ``metrics.json`` through ``ensemble.headline_row(splits, 'test')``
-- pooled pm MSE (``pooled_mse``), pm raw L-inf (``linf_max``), 4-target pooled MSE (``t4_pooled_mse``) and 4-target
L-inf (``t4_linf_max``, max over targets and sessions) -- and the seed mean ± sd (ddof 0, ``confirm.summarize_seeds``);
beside them parameters, states, the f0-rest parameters and the fold's training samples per parameter. Before any
``metrics.json`` is opened: completeness (all three folders of every rung and seed), the spec of every folder
(``config.yaml``), the f0-rest recipe (``f0_info.json``: the 36.11 recipe, its base run, fold, seed, parameter count and
training sessions disjoint from the fold's test sessions). After opening: variant / fold / seed / init of
``metrics.json``, ``param_counts['total']`` and ``n_state`` against the table, the test sessions of the aggregate
against the fold's. Descriptive: no verdict and nothing adopted (the specification "Decision").

**Training samples per parameter.** Training rows of the fold (``reports/step17_samples_per_param.json`` key
``folds.<fold>.train_rows`` when that file exists, else the constants: C 1,149,194, A' 1,178,135,
B' 1,242,039, with a note) divided by the effective parameter count; the two caveats of §37.3 (``SPP_CAVEATS``) travel
with every table that shows it.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml

from thermal.eval import confirm as C
from thermal.eval import pilot as P
from thermal.eval.ensemble import headline_row

# ----------------------------------------------------------------------------------------------
# the rungs (the specification table)
# ----------------------------------------------------------------------------------------------
DEFAULT: str = "default"
DEFAULT_VARIANT: str = "v3d-rpos"
MODEL_YAML: str = "configs/model/sfan_v3d_rpos.yaml"
TAU_SPAN_S: tuple[float, float] = (30.0, 2400.0)
R_INIT_TOTAL_K: float = 16.0
F0_HIDDEN: int = 5
F0_ROWS: int = 4                       # the four measured temperatures (temps all)
N_PHI: int = 14
N_CORR: int = 5


@dataclass(frozen=True)
class Rung:
    """One rung of the §37.3 table."""

    name: str
    variant: str
    K: int
    J: int
    loss_hidden: int
    dense_hidden: int
    params: int                        # effective, param_counts()['total']
    states: int

    @property
    def states_formula(self) -> int:
        """K·J + K + 5 + (J + 1) + 5 (the plan's state count)."""
        return self.K * self.J + self.K + 5 + (self.J + 1) + 5

    @property
    def f0_params(self) -> int:
        """Parameters of the rung's f0-rest (dense, hidden 5; input 4 + 14 + J, output K·J + 5)."""
        n_in, n_out = F0_ROWS + N_PHI + self.J, self.K * self.J + N_CORR
        return (n_in + 1) * F0_HIDDEN + (F0_HIDDEN + 1) * n_out

    @property
    def is_default(self) -> bool:
        return self.name == DEFAULT

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "variant": self.variant, "K": self.K, "J": self.J, "loss_hidden": self.loss_hidden,
                "dense_hidden": self.dense_hidden, "params": self.params, "states": self.states,
                "f0_params": self.f0_params}


#: Ascending in parameters (the order of the plan's table).
RUNGS: tuple[Rung, ...] = (
    Rung("xs", "s17-size-xs", 4, 3, 8, 5, 408, 30),
    Rung("s", "s17-size-s", 6, 4, 12, 8, 775, 45),
    Rung("m", "s17-size-m", 8, 4, 16, 10, 1097, 55),
    Rung(DEFAULT, DEFAULT_VARIANT, 8, 6, 16, 10, 1355, 73),
    Rung("l", "s17-size-l", 8, 8, 24, 16, 2341, 91),
    Rung("xl", "s17-size-xl", 12, 8, 32, 24, 4281, 127),
    Rung("xxl", "s17-size-xxl", 16, 10, 48, 32, 8223, 197),
)
RUNG_BY_NAME: dict[str, Rung] = {r.name: r for r in RUNGS}
SMALLER: tuple[str, ...] = tuple(r.name for r in RUNGS if r.params < RUNG_BY_NAME[DEFAULT].params)
LARGER: tuple[str, ...] = tuple(r.name for r in RUNGS if r.params > RUNG_BY_NAME[DEFAULT].params)
#: The plan's fold-C samples-per-parameter column (rounded), a check of the table.
PLAN_SPP_C: dict[str, int] = {"xs": 2817, "s": 1483, "m": 1048, DEFAULT: 848, "l": 491, "xl": 268, "xxl": 140}

# ----------------------------------------------------------------------------------------------
# folds, folders, signals
# ----------------------------------------------------------------------------------------------
FOLDS: tuple[str, ...] = ("C", "A_prime", "B_prime")
FOLD_LABEL: dict[str, str] = {"C": "C", "A_prime": "A'", "B_prime": "B'"}
SEEDS: tuple[int, ...] = (0, 1, 2)
KNEE_FOLD: str = "C"
#: Evaluation folders (tag -> start label), in the order of the read's tables.
TAGS: dict[str, str] = {"oracle-f0rest": "f0-rest", "oracle": "lsq", "cold": "cold"}
F0_TAG: str = "oracle-f0rest"
KNEE_TAGS: dict[str, str] = {"oracle": "lsq", "cold": "cold"}
#: Folders the training run writes and lists in the primary's done.json.
LISTED: tuple[str, ...] = ("oracle", "cold")
FOLDER_FILES: tuple[str, ...] = ("config.yaml", "metrics.json", "per_profile.csv", "preds.npz")
F0_FILES: tuple[str, ...] = ("f0_info.json",)
#: Knee signals (``pilot.start_signals`` suffixes): pooled pm MSE and the mean robust L-inf after burn-in on {58, 71}.
KNEE_SIGNALS: tuple[str, ...] = ("pooled_mse", "rbi")
KNEE_KEYS: tuple[str, ...] = P.START_SUFFIXES
KNEE_STARTS: tuple[str, ...] = ("lsq", "cold")
#: Test metrics of the read (``ensemble.headline_row`` fields).
READ_KEYS: tuple[str, ...] = ("pooled_mse", "linf_max", "t4_pooled_mse", "t4_linf_max")
READ_TEXT: dict[str, str] = {"pooled_mse": "pm MSE [K²]", "linf_max": "pm L∞ [K]",
                             "t4_pooled_mse": "4-target MSE [K²]", "t4_linf_max": "4-target L∞ [K]"}
#: Fold test sessions (never read by the knee).
TEST_SESSIONS: dict[str, tuple[int, ...]] = dict(C.HISTORICAL_TEST)
#: Training rows per fold from the raw CSV, sessions and hours: the fallback of ``train_rows``.
TRAIN_ROWS: dict[str, int] = {"C": 1_149_194, "A_prime": 1_178_135, "B_prime": 1_242_039}
TRAIN_SESSIONS: dict[str, int] = {"C": 62, "A_prime": 63, "B_prime": 66}
TRAIN_HOURS: dict[str, float] = {"C": 159.6, "A_prime": 163.6, "B_prime": 172.5}
SAMPLES_JSON: str = "step17_samples_per_param.json"
SPP_CAVEATS: tuple[str, ...] = (
    "the 2-Hz rows are strongly autocorrelated, so the independent unit is the session (62 / 63 / 66 training "
    "sessions in C / A' / B')",
    "the published models were trained on the complement of their own test sets, which may differ from ours by a "
    "validation session",
)
#: The 36.11 f0-rest recipe as stored in ``f0_info.json`` ['f0_config'] (threads recorded, not checked).
F0_EXPECT: dict[str, Any] = {"kind": "dense", "hidden": F0_HIDDEN, "temps": "all", "use_p0": True, "t0_zero_frac": 0.33,
                             "iterations": 1500, "w_state": 1.0, "w_pred": 1.0}
#: Readings fixed in code before any run (the plan leaves them open); printed in the reports.
READINGS: tuple[str, ...] = (
    "robust L∞ after burn-in on {58, 71} = the mean of the two profiles' `linf_robust_after_burn_in` (the {58, 71}-rule "
    "and gate-(iv) convention of `eval.pilot`); the max of the two is reported beside it",
    "statement 1: over the rungs smaller than the default (xs, s, m, ascending), the first whose class is "
    "'indistinguishable' on both signals; a smaller rung 'better' on a signal is listed separately, not counted as "
    "indistinguishable; none = the knee is the default itself",
    "statement 2: over the rungs larger than the default (l, xl, xxl), every rung whose class is 'better' on both "
    "signals",
    "both statements are evaluated per start (lsq, cold) and combined = under both starts (all four comparisons: two "
    "signals × two starts); the plan's {58, 71} read names both starts and no governing one, so the combined reading "
    "decides whether a larger rung becomes a fold-D candidate, and the per-start readings are reported beside it",
    "a non-finite comparison (class n/a) is never 'indistinguishable' and never 'better'",
)
DECISION_TEXT: str = ("Nothing adopted; the default stays (plan §37.3). A larger rung better than the default on "
                      "{58, 71} beyond the larger sd on both signals becomes a candidate for a later confirmation on "
                      "fold D only (the D1–D4 form of 36.14 A, a dated amendment before any fold-D run); its A' and "
                      "B' reads here are its single reads of those folds.")


def run_name(variant: str, fold: str, tag: str, seed: int) -> str:
    """Run folder ``sfan__<variant>__<fold>__<tag>__dg-slew1__s<seed>`` (``sfan_runner.RunSpec.run_name``)."""
    return f"sfan__{variant}__{fold}__{tag}__{C.DG_TAG}__s{int(seed)}"


def folder_plan(folds: Sequence[str] = FOLDS, seeds: Sequence[int] = SEEDS, tags: Sequence[str] = tuple(TAGS)
                ) -> list[dict[str, Any]]:
    """One item per (fold, rung, seed): the primary (``oracle``) and the folder of every tag."""
    for f in folds:
        if f not in FOLDS:
            raise ValueError(f"unknown fold {f!r} (expected one of {FOLDS})")
    for t in tags:
        if t not in TAGS:
            raise ValueError(f"unknown evaluation folder tag {t!r} (expected one of {tuple(TAGS)})")
    out = []
    for f in folds:
        for r in RUNGS:
            for s in seeds:
                out.append({"fold": f, "rung": r.name, "variant": r.variant, "seed": int(s),
                            "primary": run_name(r.variant, f, "oracle", s),
                            "folders": {t: run_name(r.variant, f, t, s) for t in tags}})
    return out


def completeness_problems(runs_root: Path | str, folds: Sequence[str] = FOLDS, seeds: Sequence[int] = SEEDS,
                          tags: Sequence[str] = tuple(TAGS)) -> list[str]:
    """Every reason a read cannot start (empty = complete): per fold, rung and seed the primary finished and not
    failed (``confirm.run_set_complete``), the training-run folders among ``tags`` listed in its done.json, and every
    folder of ``tags`` holding ``FOLDER_FILES`` (+ ``F0_FILES`` for ``oracle-f0rest``). Existence only: nothing but the
    primaries' done.json is opened."""
    root = Path(runs_root)
    problems: list[str] = []
    for it in folder_plan(folds, seeds, tags):
        prim = it["primary"]
        prim_missing = not (root / prim).is_dir()
        if any(t in LISTED for t in tags):
            ok, why = C.run_set_complete(root, prim, (), warn=False)
            if not ok:
                problems.append(f"{prim}: {why}")
            else:
                try:
                    listed = json.loads((root / prim / "done.json").read_text(encoding="utf-8")).get("folders")
                except (OSError, ValueError, AttributeError):
                    listed = None
                for t in tags:
                    if t in LISTED and listed is not None and it["folders"][t] not in listed:
                        problems.append(f"{it['folders'][t]}: not listed in {prim}/done.json")
        for t, name in it["folders"].items():
            if name == prim and prim_missing and any(x in LISTED for x in tags):
                continue                                     # reported once above ("no run folder")
            need = FOLDER_FILES + (F0_FILES if t == F0_TAG else ())
            missing = [f for f in need if not (root / name / f).exists()]
            if missing:
                problems.append(f"{name}: {', '.join(missing)} missing" if (root / name).is_dir()
                                else f"{name}: no folder")
    return list(dict.fromkeys(problems))


# ----------------------------------------------------------------------------------------------
# spec checks (config.yaml, f0_info.json; never metrics.json)
# ----------------------------------------------------------------------------------------------
def read_config_facts(run_dir: Path | str) -> dict[str, Any]:
    """The spec and model-config keys of a folder's ``config.yaml`` that identify a rung (nothing else is kept)."""
    with open(Path(run_dir) / "config.yaml", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    sp, mc = cfg.get("spec") or {}, cfg.get("model_config") or {}
    out = {k: sp.get(k) for k in ("variant", "fold", "seed", "model_yaml", "epochs", "min_epochs", "device", "loss",
                                  "init_train")}
    out.update({k: mc.get(k) for k in ("K", "J", "loss_hidden", "dense_hidden", "R_init_total_k")})
    tau = mc.get("tau0_init_s")
    out["n_tau0"] = len(tau) if isinstance(tau, list) else None
    out["tau0_range_s"] = [float(tau[0]), float(tau[-1])] if isinstance(tau, list) and tau else None
    return out


def check_folder_spec(run_dir: Path | str, rung: Rung, fold: str, seed: int) -> dict[str, Any]:
    """``config.yaml`` of one folder against its rung, fold and seed (variant, fold, seed, the rpos YAML, K, J,
    loss_hidden, dense_hidden -- null accepted for the default only, whose existing runs store the YAML's null --,
    R_init_total_k 16 K, the pole grid re-derived over 30-2,400 s with K poles). Raises ``AssertionError``; returns the
    facts."""
    rd = Path(run_dir)
    f = read_config_facts(rd)
    bad = []
    if f["variant"] != rung.variant:
        bad.append(f"variant {f['variant']!r} (expected {rung.variant!r})")
    if f["fold"] != fold:
        bad.append(f"fold {f['fold']!r} (expected {fold!r})")
    if f["seed"] is None or int(f["seed"]) != int(seed):
        bad.append(f"seed {f['seed']!r} (expected {seed})")
    if not str(f["model_yaml"] or "").endswith(Path(MODEL_YAML).name):
        bad.append(f"model_yaml {f['model_yaml']!r} (expected {MODEL_YAML})")
    for k in ("K", "J", "loss_hidden"):
        if f[k] is None or int(f[k]) != getattr(rung, k):
            bad.append(f"{k} {f[k]!r} (expected {getattr(rung, k)})")
    if f["dense_hidden"] is None:
        if not rung.is_default:
            bad.append(f"dense_hidden null (expected {rung.dense_hidden})")
    elif int(f["dense_hidden"]) != rung.dense_hidden:
        bad.append(f"dense_hidden {f['dense_hidden']!r} (expected {rung.dense_hidden})")
    if f["R_init_total_k"] is not None and abs(float(f["R_init_total_k"]) - R_INIT_TOTAL_K) > 1e-9:
        bad.append(f"R_init_total_k {f['R_init_total_k']!r} (expected {R_INIT_TOTAL_K})")
    if f["n_tau0"] is not None:
        lo, hi = f["tau0_range_s"]
        if f["n_tau0"] != rung.K or abs(lo - TAU_SPAN_S[0]) > 1e-6 * TAU_SPAN_S[0] \
                or abs(hi - TAU_SPAN_S[1]) > 1e-6 * TAU_SPAN_S[1]:
            bad.append(f"pole grid {f['n_tau0']} poles over {lo:.3f}-{hi:.3f} s (expected {rung.K} over "
                       f"{TAU_SPAN_S[0]:g}-{TAU_SPAN_S[1]:g} s)")
    if bad:
        raise AssertionError(f"{rd.name}: " + "; ".join(bad))
    return f


def check_f0_info(run_dir: Path | str, rung: Rung, fold: str, seed: int) -> dict[str, Any]:
    """``f0_info.json`` of an ``oracle-f0rest`` folder: the 36.11 recipe (``F0_EXPECT``), base run = the rung's
    primary, fold, seed, parameter count = ``rung.f0_params``, training sessions disjoint from the fold's test
    sessions. Raises ``AssertionError``; returns the recorded facts."""
    rd = Path(run_dir)
    info = json.loads((rd / "f0_info.json").read_text(encoding="utf-8"))
    cfg = info.get("f0_config") or {}
    bad = [f"f0_config.{k} {cfg.get(k)!r} (expected {v!r})" for k, v in F0_EXPECT.items() if cfg.get(k) != v]
    prim = run_name(rung.variant, fold, "oracle", seed)
    if info.get("base_run") != prim:
        bad.append(f"base_run {info.get('base_run')!r} (expected {prim!r})")
    if info.get("fold") != fold:
        bad.append(f"fold {info.get('fold')!r} (expected {fold!r})")
    if info.get("seed") is None or int(info["seed"]) != int(seed):
        bad.append(f"seed {info.get('seed')!r} (expected {seed})")
    if info.get("n_params") is None or int(info["n_params"]) != rung.f0_params:
        bad.append(f"n_params {info.get('n_params')!r} (expected {rung.f0_params})")
    leak = sorted(set(int(p) for p in info.get("train_ids") or []) & set(TEST_SESSIONS[fold]))
    if leak:
        bad.append(f"f0 training sessions include test sessions {leak}")
    if bad:
        raise AssertionError(f"{rd.name}: f0_info.json: " + "; ".join(bad))
    return {"n_params": int(info["n_params"]), "n_profiles": info.get("n_profiles"), "threads": cfg.get("threads"),
            "train_time_s": info.get("train_time_s"), "base_run": info.get("base_run")}


# ----------------------------------------------------------------------------------------------
# the knee (fold C, non-test sessions 58 and 71 only)
# ----------------------------------------------------------------------------------------------
def knee_signals(per_profile_csv: Path | str, label: str) -> dict[str, float]:
    """``KNEE_KEYS`` of one folder: ``pilot.read_nontest_rows`` (test rows dropped on the split column before any
    value is parsed) and ``pilot.start_signals`` on 58 (hpo) and 71 (val)."""
    rows = P.read_nontest_rows(per_profile_csv)
    P.assert_nontest(rows, f" ({per_profile_csv})")
    s = P.start_signals(rows, label)
    return {k: float(s[f"{label}_{k}"]) for k in KNEE_KEYS}


def statement_smallest(compare: Mapping[str, Mapping[str, Mapping[str, Mapping[str, Any]]]],
                       starts: Sequence[str]) -> dict[str, Any]:
    """Statement 1 under ``starts`` (``READINGS`` 2, 4, 5): the smallest rung below the default whose class is
    'indistinguishable' on both signals under every start of ``starts``."""
    def cls(r: str) -> list[str]:
        return [compare[r][st][sg]["class"] for st in starts for sg in KNEE_SIGNALS]

    indist = [r for r in SMALLER if all(c == P.SAME for c in cls(r))]
    better = [{"rung": r, "start": st, "signal": sg} for r in SMALLER for st in starts for sg in KNEE_SIGNALS
              if compare[r][st][sg]["class"] == P.BETTER]
    smallest = indist[0] if indist else None
    contiguous = bool(smallest is not None and all(r in indist for r in SMALLER[SMALLER.index(smallest):]))
    if smallest is None:
        text = ("no smaller rung is indistinguishable from the default on both signals: the knee is the default "
                f"({RUNG_BY_NAME[DEFAULT].params:,} parameters)")
    else:
        text = (f"`{smallest}` ({RUNG_BY_NAME[smallest].params:,} parameters) is the smallest rung indistinguishable "
                "from the default on both signals"
                + ("" if contiguous else "; not every rung between it and the default is indistinguishable"))
    return {"starts": list(starts), "smallest": smallest, "indistinguishable": indist, "contiguous": contiguous,
            "smaller_better": better, "text": text}


def statement_larger(compare: Mapping[str, Mapping[str, Mapping[str, Mapping[str, Any]]]],
                     starts: Sequence[str]) -> dict[str, Any]:
    """Statement 2 under ``starts`` (``READINGS`` 3, 4, 5): every rung above the default whose class is 'better' on
    both signals under every start of ``starts``; the rungs better on some signal only are listed beside."""
    def cls(r: str) -> list[str]:
        return [compare[r][st][sg]["class"] for st in starts for sg in KNEE_SIGNALS]

    better = [r for r in LARGER if all(c == P.BETTER for c in cls(r))]
    partly = [{"rung": r, "start": st, "signal": sg} for r in LARGER if r not in better for st in starts
              for sg in KNEE_SIGNALS if compare[r][st][sg]["class"] == P.BETTER]
    if better:
        text = ("larger rung(s) better than the default beyond the larger sd on both signals: "
                + ", ".join(f"`{r}`" for r in better))
    else:
        text = "no larger rung is better than the default beyond the larger sd on both signals"
    if partly:
        text += "; better on part of the signals only: " + ", ".join(
            f"`{d['rung']}` ({d['start']} {d['signal']})" for d in partly)
    return {"starts": list(starts), "better": better, "any": bool(better), "better_partly": partly, "text": text}


def knee(runs_root: Path | str, seeds: Sequence[int] = SEEDS) -> dict[str, Any]:
    """The non-test knee read of §37.3 (module docstring): fold C, every rung and seed, lsq and cold. Refuses (raises
    ``RuntimeError``) unless every ``oracle`` and ``cold`` folder is complete; checks every folder's spec before any
    per_profile.csv is opened; reads config.yaml and the hpo / val rows of per_profile.csv only."""
    root = Path(runs_root)
    seeds = [int(s) for s in seeds]
    problems = completeness_problems(root, (KNEE_FOLD,), seeds, tuple(KNEE_TAGS))
    if problems:
        raise RuntimeError("knee refused (nothing was read):\n  " + "\n  ".join(problems))
    plan = folder_plan((KNEE_FOLD,), seeds, tuple(KNEE_TAGS))
    facts: dict[str, Any] = {}
    for it in plan:                                          # every spec before any row
        r = RUNG_BY_NAME[it["rung"]]
        for t, name in it["folders"].items():
            facts[name] = check_folder_spec(root / name, r, KNEE_FOLD, it["seed"])
    per_seed: dict[str, dict[str, list[dict[str, Any]]]] = {r.name: {st: [] for st in KNEE_STARTS} for r in RUNGS}
    for it in plan:
        for t, st in KNEE_TAGS.items():
            name = it["folders"][t]
            sig = knee_signals(root / name / "per_profile.csv", st)
            per_seed[it["rung"]][st].append({"seed": it["seed"], "run": name, **sig})
    summary = {r: {st: C.summarize_seeds(per_seed[r][st], KNEE_KEYS) for st in KNEE_STARTS} for r in per_seed}
    base = summary[DEFAULT]
    compare = {r.name: {st: {sg: P.compare(summary[r.name][st][sg]["values"], base[st][sg]["values"])
                             for sg in KNEE_SIGNALS} for st in KNEE_STARTS} for r in RUNGS if not r.is_default}
    statements = {
        "smallest_indistinguishable": {**{st: statement_smallest(compare, (st,)) for st in KNEE_STARTS},
                                       "combined": statement_smallest(compare, KNEE_STARTS)},
        "larger_better": {**{st: statement_larger(compare, (st,)) for st in KNEE_STARTS},
                          "combined": statement_larger(compare, KNEE_STARTS)},
    }
    cand = statements["larger_better"]["combined"]["better"]
    fold_d = {"candidates": list(cand),
              "text": ("candidate(s) for a later confirmation on fold D only (a dated amendment before any fold-D "
                       "run): " + ", ".join(f"`{r}`" for r in cand)) if cand else
              "no fold-D candidate: no larger rung is better than the default on both signals under both starts"}
    return {"plan": "§37.3 (knee, non-test)", "fold": KNEE_FOLD, "seeds": seeds,
            "profiles": {str(p): s for p, s in P.RULE_PROFILES.items()}, "starts": dict(KNEE_TAGS),
            "signals": list(KNEE_SIGNALS), "keys": list(KNEE_KEYS), "readings": list(READINGS),
            "rungs": [r.as_dict() for r in RUNGS], "smaller": list(SMALLER), "larger": list(LARGER),
            "run_facts": facts, "per_seed": per_seed, "summary": summary, "compare": compare,
            "statements": statements, "fold_d": fold_d, "decision": DECISION_TEXT}


# ----------------------------------------------------------------------------------------------
# the read (test curves, once per fold)
# ----------------------------------------------------------------------------------------------
def train_rows(samples_json: Path | str | None = None) -> dict[str, dict[str, Any]]:
    """Training rows per fold: ``folds.<fold>.train_rows`` (also accepted: ``rows``; optional ``train_sessions``,
    ``train_hours``) of ``samples_json`` when the file exists, else the §37.3 constants; each entry carries ``source``
    and, when the file's value differs from the plan's, a ``note``."""
    path = Path(samples_json) if samples_json is not None else None
    doc = json.loads(path.read_text(encoding="utf-8")) if path is not None and path.exists() else None
    out: dict[str, dict[str, Any]] = {}
    for f in FOLDS:
        e: dict[str, Any] = {"rows": TRAIN_ROWS[f], "sessions": TRAIN_SESSIONS[f], "hours": TRAIN_HOURS[f]}
        entry = ((doc or {}).get("folds") or {}).get(f)
        v = entry.get("train_rows", entry.get("rows")) if isinstance(entry, Mapping) else None
        if v is not None:
            e["rows"], e["source"] = int(v), path.name
            for k, key in (("sessions", "train_sessions"), ("hours", "train_hours")):
                if entry.get(key) is not None:
                    e[k] = entry[key]
            if int(v) != TRAIN_ROWS[f]:
                e["note"] = f"differs from the plan's {TRAIN_ROWS[f]:,}"
        else:
            why = ("no file given" if path is None else f"{path.name} absent" if doc is None
                   else f"{path.name} has no folds.{f}.train_rows")
            e["source"] = f"constants of plan §37.3 ({why})"
        out[f] = e
    return out


def _check_metrics_meta(m: Mapping[str, Any], name: str, rung: Rung, fold: str, seed: int, tag: str) -> dict[str, Any]:
    """Run metadata of an opened metrics.json against the folder (after the spec checks)."""
    bad = []
    for k, v in (("variant", rung.variant), ("fold", fold)):
        if m.get(k) != v:
            bad.append(f"{k} {m.get(k)!r} (expected {v!r})")
    if m.get("seed") is None or int(m["seed"]) != int(seed):
        bad.append(f"seed {m.get('seed')!r} (expected {seed})")
    if m.get("init", tag) != tag:
        bad.append(f"init {m.get('init')!r} (expected {tag!r})")
    pc = m.get("param_counts") or {}
    params = pc.get("total", m.get("n_params"))
    if params is None or int(params) != rung.params:
        bad.append(f"effective parameters {params!r} (expected {rung.params})")
    if m.get("n_state") is None or int(m["n_state"]) != rung.states:
        bad.append(f"n_state {m.get('n_state')!r} (expected {rung.states})")
    if bad:
        raise AssertionError(f"{name}: metrics.json: " + "; ".join(bad))
    return {"params": int(params), "n_state": int(m["n_state"]), "best_epoch": m.get("best_epoch"),
            "epochs_run": m.get("epochs_run"), "train_time_s": m.get("train_time_s")}


def _check_test_sessions(splits: Mapping[str, Any], name: str, test_ids: Sequence[int]) -> None:
    """The pm test aggregate covers exactly the fold's test sessions (``by_start_class`` profile ids; without it,
    ``n_profiles``)."""
    pm = (splits.get("test") or {}).get("pm") or {}
    by = pm.get("by_start_class")
    if by:
        ids = sorted(int(p) for c in by.values() for p in (c.get("profiles") or []))
        if ids != sorted(test_ids):
            raise AssertionError(f"{name}: test aggregate over sessions {ids}, expected {sorted(test_ids)}")
    elif pm.get("n_profiles") != len(test_ids):
        raise AssertionError(f"{name}: test aggregate over {pm.get('n_profiles')} sessions, expected {len(test_ids)}")


def read(runs_root: Path | str, fold: str, seeds: Sequence[int] = SEEDS,
         samples_json: Path | str | None = None) -> dict[str, Any]:
    """The test read of one fold (module docstring). Refuses (raises ``RuntimeError``) unless every folder of every
    rung and seed is complete; every spec (config.yaml) and f0-rest record (f0_info.json) is checked before the first
    metrics.json is opened."""
    if fold not in FOLDS:
        raise ValueError(f"unknown fold {fold!r} (expected one of {FOLDS})")
    root = Path(runs_root)
    seeds = [int(s) for s in seeds]
    problems = completeness_problems(root, (fold,), seeds, tuple(TAGS))
    if problems:
        raise RuntimeError(f"read of fold {fold} refused (nothing was read):\n  " + "\n  ".join(problems))
    plan = folder_plan((fold,), seeds, tuple(TAGS))
    facts: dict[str, Any] = {}
    f0_facts: dict[str, Any] = {}
    for it in plan:                                          # pass 1: specs, before any metrics.json
        r = RUNG_BY_NAME[it["rung"]]
        for t, name in it["folders"].items():
            facts[name] = check_folder_spec(root / name, r, fold, it["seed"])
        f0_facts[it["folders"][F0_TAG]] = check_f0_info(root / it["folders"][F0_TAG], r, fold, it["seed"])
    rows_info = train_rows(samples_json)[fold]
    test_ids = sorted(TEST_SESSIONS[fold])
    rungs: dict[str, Any] = {}
    meta: dict[str, Any] = {}
    for r in RUNGS:
        per: dict[str, list[dict[str, Any]]] = {TAGS[t]: [] for t in TAGS}
        for it in [x for x in plan if x["rung"] == r.name]:
            for t, st in TAGS.items():                       # pass 2: the test aggregates
                name = it["folders"][t]
                m = json.loads((root / name / "metrics.json").read_text(encoding="utf-8"))
                meta[name] = _check_metrics_meta(m, name, r, fold, it["seed"], t)
                _check_test_sessions(m.get("splits") or {}, name, test_ids)
                h = headline_row(m["splits"], "test")
                per[st].append({"seed": it["seed"], "run": name, **{k: float(h[k]) for k in READ_KEYS}})
        rungs[r.name] = {**r.as_dict(), "samples_per_param": rows_info["rows"] / r.params,
                         "f0_params_stored": sorted({f0_facts[x["folders"][F0_TAG]]["n_params"]
                                                     for x in plan if x["rung"] == r.name}),
                         "per_seed": per, "summary": {st: C.summarize_seeds(v, READ_KEYS) for st, v in per.items()}}
    return {"plan": "§37.3 (test curves)", "fold": fold, "seeds": seeds, "test_sessions": test_ids,
            "train": rows_info, "starts": dict(TAGS), "keys": list(READ_KEYS), "caveats": list(SPP_CAVEATS),
            "rungs": rungs, "run_facts": facts, "f0_facts": f0_facts, "metrics_meta": meta}


# ----------------------------------------------------------------------------------------------
# rendering
# ----------------------------------------------------------------------------------------------
def fmt(x: Any, nd: int = 2) -> str:
    if x is None:
        return "–"
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "–"
    if math.isnan(v):
        return "–"
    if math.isinf(v):
        return "inf"
    return f"{v:.{nd}f}"


def ms(d: Mapping[str, Any] | None, nd: int = 2) -> str:
    """mean ± sd of a {'mean', 'sd'} dict."""
    if not d or fmt(d.get("mean"), nd) == "–":
        return "–"
    return f"{fmt(d.get('mean'), nd)} ± {fmt(d.get('sd'), nd)}"


def fdiff(c: Mapping[str, Any] | None, nd: int = 3) -> str:
    if not c or c.get("diff") is None or not math.isfinite(float(c["diff"])):
        return "–"
    return f"{float(c['diff']):+.{nd}f}"


def _table(header: Sequence[str], rows: Sequence[Sequence[Any]], align: str | None = None) -> str:
    from thermal.eval.report import markdown_table
    return markdown_table(header, rows, align)


def rung_table(train: Mapping[str, Mapping[str, Any]] | None = None, fold: str = KNEE_FOLD) -> str:
    """The §37.3 table (sizes, parameters, states, f0-rest parameters, training samples per parameter of ``fold``)."""
    n = (train or {}).get(fold, {}).get("rows", TRAIN_ROWS[fold])
    rows = [[f"**`{r.name}`**" if r.is_default else f"`{r.name}`", f"`{r.variant}`", r.K, r.J, r.loss_hidden,
             r.dense_hidden, f"{r.params:,}", r.states, f"{r.f0_params:,}", f"{n / r.params:,.0f}"] for r in RUNGS]
    return _table(["rung", "variant", "K", "J", "loss_hidden", "dense_hidden", "parameters (effective)", "states",
                   "f0-rest parameters", f"training samples per parameter, fold {FOLD_LABEL[fold]}"], rows,
                  "ll" + "r" * 8)


def render_knee(K: Mapping[str, Any], stamp: str = "", command: str = "") -> str:
    """Markdown of the knee read (numbers only from the knee dict / JSON)."""
    L = ["# Step 17 (plan §37.3): the size ladder's knee on fold C, non-test sessions {58, 71}", "",
         f"Generated {stamp} by `{command or 'scripts/17_size_ladder.py knee'}` (definitions in "
         "`src/thermal/eval/size_ladder.py`). Runs `sfan__<variant>__C__{oracle,cold}__dg-slew1__s{"
         + ",".join(map(str, K["seeds"])) + "}` of the seven rungs; every number comes from the hpo / val rows of "
         "`per_profile.csv` (58 = hpo, 71 = val; `eval.pilot.read_nontest_rows`, test rows dropped on the split column "
         "before any value is parsed) and the specs from `config.yaml`; no `metrics.json`, prediction file or test row "
         "is opened. Lower is better; Δ = rung − default (seed means, ddof 0); thr = the larger of the two seed sds; "
         "class by the §34 rule.", "",
         "Readings fixed in code: " + "; ".join(f"({i + 1}) {t}" for i, t in enumerate(K["readings"])) + ".", "",
         "## 1. The rungs", "", rung_table(), "",
         "Training samples per parameter, two caveats: " + "; ".join(f"({i + 1}) {t}" for i, t in
                                                                     enumerate(SPP_CAVEATS)) + ".", ""]
    S, Cm = K["summary"], K["compare"]
    for n, (tag, st) in enumerate(K["starts"].items()):
        rows = []
        for r in RUNGS:
            s = S[r.name][st]
            c = Cm.get(r.name, {}).get(st) if not r.is_default else None
            row = [f"**`{r.name}`**" if r.is_default else f"`{r.name}`", f"{r.params:,}", ms(s["pooled_mse"], 3)]
            row += [fdiff(c["pooled_mse"]), fmt(c["pooled_mse"]["threshold"], 3), c["pooled_mse"]["class"]] if c \
                else ["", "", ""]
            row += [ms(s["rbi"], 3)]
            row += [fdiff(c["rbi"]), fmt(c["rbi"]["threshold"], 3), c["rbi"]["class"]] if c else ["", "", ""]
            row += [ms(s["rbi_max"], 3), ms(s["mse_58"], 3), ms(s["mse_71"], 3), ms(s["rbi_58"], 3), ms(s["rbi_71"], 3)]
            rows.append(row)
        L += [f"## {n + 2}. {st} (`{tag}` folders) on {{58, 71}}", "",
              "Pooled pm MSE [K²] (n-weighted over 58 and 71) and pm robust L∞ after the 20-min burn-in [K] (mean of "
              "58 and 71; max beside); per-profile values at the right.", "",
              _table(["rung", "parameters", "pooled MSE", "Δ", "thr", "class", "robust L∞ (mean)", "Δ", "thr", "class",
                      "robust L∞ (max)", "MSE 58", "MSE 71", "robust L∞ 58", "robust L∞ 71"], rows,
                     "lr" + "rrrl" + "rrrl" + "r" * 5), ""]
    st1, st2 = K["statements"]["smallest_indistinguishable"], K["statements"]["larger_better"]
    L += ["## 4. The knee statements (form fixed by plan §37.3)", "",
          "**Statement 1 — the smallest rung indistinguishable from the default on {58, 71} on both signals.**", ""]
    L += [f"* {k}: {st1[k]['text']}" + (f"; better than the default on: " + ", ".join(
        f"`{d['rung']}` ({d['start']} {d['signal']})" for d in st1[k]["smaller_better"]) if st1[k]["smaller_better"]
                                         else "") + "." for k in (*KNEE_STARTS, "combined")]
    L += ["", "**Statement 2 — whether any larger rung is better than the default beyond the larger sd on both "
              "signals.**", ""]
    L += [f"* {k}: {st2[k]['text']}." for k in (*KNEE_STARTS, "combined")]
    L += ["", "(*combined* = under both starts, all four comparisons; reading 4.)", "",
          "## 5. Decision (fixed by plan §37.3)", "", K["decision"], "", f"**Read:** {K['fold_d']['text']}.", ""]
    rows = []
    for r in RUNGS:
        by = {st: {d["seed"]: d for d in K["per_seed"][r.name][st]} for st in KNEE_STARTS}
        for s in K["seeds"]:
            rows.append([f"`{r.name}`", str(s)] + [fmt(by[st][s][k], 3) for st in KNEE_STARTS
                                                    for k in ("pooled_mse", "rbi", "rbi_max")])
    L += ["## 6. Per seed", "",
          _table(["rung", "seed"] + [f"{st} {k}" for st in KNEE_STARTS for k in ("pooled MSE", "robust L∞ mean",
                                                                                 "robust L∞ max")], rows,
                 "ll" + "r" * 6), ""]
    return "\n".join(L)


def render_ladder(doc: Mapping[str, Any]) -> str:
    """Markdown tables of the test curves of every fold read so far (numbers only from the JSON)."""
    L: list[str] = []
    for fold in [f for f in FOLDS if f in (doc.get("folds") or {})]:
        R = doc["folds"][fold]
        tr = R["train"]
        L += [f"## Fold {FOLD_LABEL[fold]} — test sessions {', '.join(map(str, R['test_sessions']))}"
              + (" (descriptive panel)" if fold != KNEE_FOLD else ""), "",
              f"Read {R.get('time', '')} (`scripts/17_size_ladder.py read --fold {fold}`, once). Seeds "
              f"{', '.join(map(str, R['seeds']))}, mean ± sd (ddof 0). Training rows {tr['rows']:,} "
              f"({tr['sessions']} sessions, {tr['hours']} h; source: {tr['source']}"
              + (f"; {tr['note']}" if tr.get("note") else "") + "). Starts: f0-rest = `oracle-f0rest`, lsq = `oracle`, "
              "cold = `cold`. Metrics: `ensemble.headline_row(metrics.json['splits'], 'test')` at 2 Hz.", ""]
        rows = []
        for r in RUNGS:
            x = R["rungs"][r.name]
            for n, st in enumerate(R["starts"].values()):
                s = x["summary"][st]
                rows.append(([f"**`{r.name}`**" if r.is_default else f"`{r.name}`", f"{r.params:,}", str(r.states),
                              f"{r.f0_params:,}",
                              f"{x['samples_per_param']:,.0f}"] if n == 0 else ["", "", "", "", ""])
                            + [st] + [ms(s[k], 3 if k == "t4_pooled_mse" else 2) for k in READ_KEYS])
        L += [_table(["rung", "parameters", "states", "f0-rest parameters", "training samples per parameter",
                      "start"] + [READ_TEXT[k] for k in READ_KEYS], rows, "lrrrrl" + "r" * len(READ_KEYS)), "",
              "Training samples per parameter, two caveats: " + "; ".join(f"({i + 1}) {t}" for i, t in
                                                                          enumerate(R["caveats"])) + ".", ""]
    return "\n".join(L)


# ----------------------------------------------------------------------------------------------
# figure
# ----------------------------------------------------------------------------------------------
#: Extra fold-C points (label, parameters, pm MSE [K²], pm L∞ [K]): the retrained baselines of §37.2 and the
#: published models of REPORT §4.1, entered when those reads exist (placeholder: empty).
EXTRA_POINTS_C: tuple[tuple[str, float, float, float], ...] = ()
START_STYLE: dict[str, dict[str, Any]] = {"f0-rest": {"color": "#4c72b0", "marker": "o"},
                                          "lsq": {"color": "#55a868", "marker": "s"},
                                          "cold": {"color": "#c44e52", "marker": "^"}}


def _points(extra: Sequence[Any]) -> list[tuple[str, float, float, float]]:
    """(label, params, mse, linf) from tuples or {'label', 'params', 'mse', 'linf'} dicts (None -> NaN)."""
    def num(v: Any) -> float:
        return math.nan if v is None else float(v)

    out = []
    for p in extra:
        lab, n, mse, linf = ((p["label"], p["params"], p.get("mse"), p.get("linf")) if isinstance(p, Mapping) else p)
        out.append((str(lab), float(n), num(mse), num(linf)))
    return out


def figure(doc: Mapping[str, Any], path: Path | str, extra_points: Sequence[Any] = EXTRA_POINTS_C) -> Path:
    """PNG: pooled pm MSE (top) and pm raw L∞ (bottom) against the effective parameters (log x), one column per fold
    read (C first; A' and B' descriptive), one line with seed-sd error bars per start; ``extra_points`` (label, params,
    mse, linf) as labelled points on the fold-C panels only."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter, NullLocator

    folds = [f for f in FOLDS if f in (doc.get("folds") or {})]
    if not folds:
        raise ValueError("no fold has been read: nothing to plot")
    pts = _points(extra_points)
    fig, axes = plt.subplots(2, len(folds), figsize=(5.2 * len(folds), 7.2), squeeze=False)
    x = np.array([r.params for r in RUNGS], dtype=np.float64)
    for j, fold in enumerate(folds):
        R = doc["folds"][fold]
        for i, (key, lab) in enumerate((("pooled_mse", "pooled pm MSE [K²]"), ("linf_max", "pm raw L∞ [K]"))):
            ax = axes[i, j]
            for st in R["starts"].values():
                m = np.array([np.nan if R["rungs"][r.name]["summary"][st][key]["mean"] is None
                              else R["rungs"][r.name]["summary"][st][key]["mean"] for r in RUNGS], dtype=np.float64)
                sd = np.array([0.0 if R["rungs"][r.name]["summary"][st][key]["sd"] is None
                               else R["rungs"][r.name]["summary"][st][key]["sd"] for r in RUNGS], dtype=np.float64)
                ax.errorbar(x, m, yerr=sd, label=st, capsize=3, lw=1.2, ms=4, **START_STYLE.get(st, {}))
            ax.axvline(RUNG_BY_NAME[DEFAULT].params, color="#888888", ls=":", lw=1)
            if fold == KNEE_FOLD:
                for lab_p, n, mse, linf in pts:
                    v = mse if key == "pooled_mse" else linf
                    if math.isfinite(v):
                        ax.scatter([n], [v], color="#333333", marker="D", s=22, zorder=3)
                        ax.annotate(lab_p, (n, v), textcoords="offset points", xytext=(4, 3), fontsize=6.5)
            ax.set_xscale("log")
            ticks = sorted(set(x.tolist()) | ({n for _, n, _, _ in pts if not x.min() <= n <= x.max()}
                                               if fold == KNEE_FOLD else set()))
            ax.set_xticks(ticks, [f"{int(v):,}" for v in ticks], fontsize=6.5, rotation=45)
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_xlabel("effective parameters")
            ax.set_ylabel(lab)
            ax.grid(alpha=0.3, which="both")
            ax.set_title(f"fold {FOLD_LABEL[fold]}" + ("" if fold == KNEE_FOLD else " (descriptive)"), fontsize=9)
            if i == 0 and j == 0:
                ax.legend(fontsize=7, title="start", title_fontsize=7)
        top = axes[0, j].secondary_xaxis("top")
        top.set_xticks(x, [r.name for r in RUNGS], fontsize=6.5, rotation=45)
        top.xaxis.set_minor_locator(NullLocator())
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path
