#!/usr/bin/env python
"""Step 17 (implementation note 37.3 items (2)-(3)): the f0-rest initializers of the size ladder and their
``oracle-f0rest`` evaluation folders -- one f0 per run with the 36.11 recipe, distilled from the fold's training
sessions only, and the evaluation folder written by the step-11 writer, for the reader ``scripts/17_size_ladder.py``.

    python -I scripts/17_f0_rest_ladder.py plan  [--runs-root R] [--only TOKEN ...]     # the 63 runs, nothing loaded
    python -I scripts/17_f0_rest_ladder.py train [--runs-root R] [--only TOKEN ...] [--parallel N] [--dry-run]
    python -I scripts/17_f0_rest_ladder.py write [--runs-root R] [--only TOKEN ...] [--dry-run]
    python -I scripts/17_f0_rest_ladder.py check [--runs-root R] [--only TOKEN ...]     # completeness, exit 1 if not
    python -I scripts/17_f0_rest_ladder.py train-one --run PRIMARY [--runs-root R]      # one f0 (used by train)

``--runs-root`` (default ``reports/runs``) holds the run folders; ``--f0-dir`` (default ``<runs-root>/_step11_f0``, the
step-11 / fold-D layout) the f0 folders ``<primary>__dense5-sp-rest``. ``--only`` takes rungs (``xs``, ``s``, ``m``,
``default``, ``l``, ``xl``, ``xxl``), variants (``s17-size-xs``, ``v3d-rpos``, ...) and folds (``C``, ``A_prime``,
``B_prime``); a run is selected when it matches one of the given rungs (if any) and one of the given folds (if any).

**Runs (63).** The six new rungs ``s17-size-{xs,s,m,l,xl,xxl}`` (``sfan_runner.STEP17_VARIANTS``) and the default
``v3d-rpos`` (its nine runs had no ``oracle-f0rest`` folder on C / A' / B'), folds C, A_prime,
B_prime, seeds 0-2; primary ``sfan__<variant>__<fold>__oracle__dg-slew1__s<seed>``, evaluation folder
``sfan__<variant>__<fold>__oracle-f0rest__dg-slew1__s<seed>``.

**Recipe (36.11, unchanged).** ``configs/init/f0.yaml`` base + variant ``dense5-sp-rest`` (dense, hidden 5, temps all,
1,500 iterations, w_state = w_pred = 1, t0_zero_frac 0.33), 2 torch threads (as every f0-rest training), no ablation.
The dense5 f0 grows with the rung: inputs 4 + 14 + J, outputs K·J + 5, parameters 5·(19 + J) + 6·(K·J + 5): xs 212,
s 289, m 337, default 443, l 549, xl 741, xxl 1,135. Cap (``max_params``): each new rung's own count (implementation
note 37.3 (2), the ``--max-params`` of ``15_f0_rest.py train-one``); the default keeps the YAML's 500 (its 443-parameter
f0 is the fold-D one, no raised cap). Both are stored in ``f0_info.json`` (``n_params``, ``f0_config.max_params``).

**Distillation sessions (as 36.14 A for fold D).** ``sfan_runner.run_f0_training`` distils on the run's fold training
split (``splits.json``: C 62, A' 63, B' 66 sessions) minus ``exclude``; ``exclude`` = the fold's test sessions (removed
twice: absent from the training split and listed). Before training, the fold's roles are checked against the constants
below (test = ``confirm.HISTORICAL_TEST``; validation / HPO per fold); after training, the written ``f0_info.json``
must hold ``train_ids`` = the fold's training split exactly, none of the fold's test, validation or HPO sessions,
``excluded_ids`` = the test sessions, the recipe above in full, ``n_params`` = the rung's count; the same record is
checked again before an evaluation folder is written. Fold C's training split contains 62, 65, 72 and 74 (test
sessions of A' / B'): they are fold C's training sessions, as for the training run itself and the headline f0s.

**train** trains, for every selected run whose primary is finished (``done.json``, not failed) and whose f0 folder does
not exist, one f0; a folder is claimed by creating it (atomic), so a folder that exists (finished, running or failed)
is never trained again: a failed training leaves a folder without ``f0.pt`` (see its ``stdout.txt`` / ``error.txt``),
reported by ``check``; delete it by hand to retry. ``--parallel 1`` trains in this process, ``N > 1`` runs N
``train-one`` subprocesses (2 threads each).

**write** writes, for every selected run with a complete f0 and no ``oracle-f0rest`` folder, that folder with
``11_start_rule.write_eval_run`` (the writer of the headline and fold-D ``oracle-f0rest`` folders; its run root set to
``--runs-root`` for the call): the primary's metadata with init ``oracle-f0rest``, ``config.yaml``, ``metrics.json``,
``per_profile.csv``, ``preds.npz`` on the primary's evaluation sessions (``sfan_runner.eval_profiles_for``: every
held-out session of a real run; the spec's ``eval_ids`` / ``truncate`` of a smoke run, as its ``oracle`` folder),
``model.pt`` / ``learned_constants.json`` / ``log.csv`` copied from the primary, ``f0.pt``, ``f0_log.csv`` and
``f0_info.json`` copied from the f0 folder; ``init_arg`` names the f0's parameter count and cap. Phase 0 checks every
selected f0 record before anything is loaded; per run, the f0 is reloaded and checked, and the lsq prediction re-run
here must reproduce the stored ``oracle`` folder on the run's non-test evaluation sessions (validation / HPO) within
0.05 K (the fold-D tolerance; only those prediction keys are read); then the folder is written. Existing folders are
never overwritten. Only folder names and that reproduction delta are printed: no metric.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from dataclasses import dataclass, replace  # noqa: E402
from functools import lru_cache  # noqa: E402
from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402
from typing import Any, Callable, Mapping, Sequence  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from thermal.data.features import physical_scaling_stats  # noqa: E402
from thermal.data.load import REPO_ROOT, load_config, resolve  # noqa: E402
from thermal.data.splits import load_splits  # noqa: E402
from thermal.eval import confirm as CF  # noqa: E402
from thermal.eval.report import markdown_table  # noqa: E402
from thermal.models.sfan_init import F0Config, F0Init, f0_config_of, load_f0_yaml, predict_f0  # noqa: E402
from thermal.train.fold_data import load_fold_data  # noqa: E402
from thermal.train.logging import RUNS_DIR, run_status  # noqa: E402
from thermal.train.sfan_runner import (_STEP17_SIZES, STEP17_VARIANTS, RunSpec, _load_base, _truncate,  # noqa: E402
                                       base_spec_of, eval_profiles_for, extra_phi_of, model_config_dict,
                                       predict_inputs, prepare_with_sensors, run_f0_training)

# ----------------------------------------------------------------------------------------------
# constants
# ----------------------------------------------------------------------------------------------
CFG = REPO_ROOT / "configs" / "init" / "f0.yaml"
F0_SUBDIR = "_step11_f0"
REST = "dense5-sp-rest"                 # the 36.11 f0-rest variant (temps all: no ablation)
TAG = "oracle-f0rest"
THREADS = 2
RECIPE_ITERATIONS = 1500                # the 36.11 recipe (configs/init/f0.yaml base, asserted)
#: Iterations used by this driver: the recipe's. Tests replace it on the module (a truncated smoke); no CLI flag
#: sets it.
ITERATIONS = RECIPE_ITERATIONS
FOLDS: tuple[str, ...] = ("C", "A_prime", "B_prime")
SEEDS: tuple[int, ...] = (0, 1, 2)
DEFAULT_RUNG, DEFAULT_VARIANT = "default", "v3d-rpos"
#: Rungs in ascending size (the default in its place).
RUNG_ORDER: tuple[str, ...] = ("xs", "s", "m", DEFAULT_RUNG, "l", "xl", "xxl")
#: Fold roles expected in splits.json (asserted before any training or writing): test = confirm.HISTORICAL_TEST.
FOLD_ROLES: dict[str, dict[str, Any]] = {
    "C": {"test": (16, 20, 48, 53, 60), "val": (71,), "hpo": (58,), "n_train": 62},
    "A_prime": {"test": (60, 62, 74), "val": (58, 65, 72), "hpo": (), "n_train": 63},
    "B_prime": {"test": (65, 72), "val": (58,), "hpo": (), "n_train": 66},
}
FOLDER_FILES: tuple[str, ...] = ("config.yaml", "metrics.json", "per_profile.csv", "preds.npz")
OUT_FILES: tuple[str, ...] = FOLDER_FILES + ("f0_info.json", "f0.pt")
F0_FILES: tuple[str, ...] = ("f0.pt", "f0_info.json", "log.csv")
#: lsq re-run vs the stored ``oracle`` folder (non-test sessions), K: the fold-D tolerance of ``15_f0_rest.py``.
LSQ_REPRO_TOL_K = 0.05


def log(msg: str) -> None:
    print(msg, flush=True)


def stamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M %Z")


def _load_step11():
    """``scripts/11_start_rule.py`` (its ``write_eval_run``), shared with ``15_f0_rest.py`` under the same name."""
    if "step11_start_rule" in sys.modules:
        return sys.modules["step11_start_rule"]
    spec = importlib.util.spec_from_file_location("step11_start_rule", REPO_ROOT / "scripts" / "11_start_rule.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["step11_start_rule"] = mod
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------------------------------------
# rungs, runs, recipe
# ----------------------------------------------------------------------------------------------
def f0_param_count(K: int, J: int) -> int:
    """Parameters of the dense5 f0-rest of a (K, J) model: (4 + 14 + J + 1)·5 + (5 + 1)·(K·J + 5) = 5·(19 + J) +
    6·(K·J + 5)."""
    return 5 * (19 + J) + 6 * (K * J + 5)


@lru_cache(maxsize=None)
def yaml_recipe() -> F0Config:
    """The 36.11 recipe as the YAML gives it (base + ``dense5-sp-rest``, no ablation), checked."""
    cfg = f0_config_of(load_f0_yaml(CFG), REST, None)
    want = {"kind": "dense", "hidden": 5, "temps": "all", "use_p0": True, "t0_zero_frac": 0.33,
            "iterations": RECIPE_ITERATIONS, "w_state": 1.0, "w_pred": 1.0, "max_params": 500}
    got = {k: getattr(cfg, k) for k in want}
    if got != want:
        raise AssertionError(f"configs/init/f0.yaml {REST}: {got} differs from the 36.11 recipe {want}")
    return cfg


@dataclass(frozen=True)
class Rung:
    name: str
    variant: str
    K: int
    J: int

    @property
    def n_f0(self) -> int:
        return f0_param_count(self.K, self.J)

    @property
    def cap(self) -> int:
        """``max_params`` of the rung's f0: its own count (implementation note 37.3 (2)); the default keeps the
        YAML's."""
        return yaml_recipe().max_params if self.name == DEFAULT_RUNG else self.n_f0


def _default_size() -> tuple[int, int]:
    mc = model_config_dict(RunSpec.from_variant(DEFAULT_VARIANT))
    return int(mc["K"]), int(mc["J"])


def rungs() -> dict[str, Rung]:
    """{rung: Rung} in ``RUNG_ORDER`` (sizes from ``sfan_runner._STEP17_SIZES`` and the default's YAML)."""
    out = {}
    for name in RUNG_ORDER:
        if name == DEFAULT_RUNG:
            K, J = _default_size()
            out[name] = Rung(name, DEFAULT_VARIANT, K, J)
        else:
            v = f"s17-size-{name}"
            if v not in STEP17_VARIANTS:
                raise AssertionError(f"{v} not registered in sfan_runner.STEP17_VARIANTS")
            K, J, _, _ = _STEP17_SIZES[name]
            out[name] = Rung(name, v, int(K), int(J))
    return out


def recipe_config(rung: Rung) -> F0Config:
    """The f0 config of a rung's training: the YAML recipe, 2 threads, the rung's cap (and ``ITERATIONS``)."""
    cfg = replace(yaml_recipe(), threads=THREADS, max_params=rung.cap)
    return cfg if ITERATIONS == RECIPE_ITERATIONS else replace(cfg, iterations=int(ITERATIONS))


def ladder_items(folds: Sequence[str] = FOLDS, seeds: Sequence[int] = SEEDS) -> list[dict[str, Any]]:
    """The runs, fold-major (C first), rungs ascending, seeds 0-2: names of the primary, its companions, the f0
    folder and the evaluation folder written here."""
    out = []
    for f in folds:
        for r in rungs().values():
            for s in seeds:
                spec = RunSpec.from_variant(r.variant, fold=f, seed=int(s))
                prim = spec.run_name("oracle")
                out.append({"fold": f, "rung": r.name, "variant": r.variant, "seed": int(s), "K": r.K, "J": r.J,
                            "n_f0": r.n_f0, "cap": r.cap, "primary": prim, "cold": spec.run_name("cold"),
                            "oracle_pm": spec.run_name("oracle-pm"), "out": spec.run_name(TAG),
                            "f0": f"{prim}__{REST}"})
    return out


def select(items: Sequence[Mapping[str, Any]], only: Sequence[str] | None) -> list[dict[str, Any]]:
    """Runs matching ``only`` (rungs / variants and folds; see the module docstring)."""
    if not only:
        return [dict(it) for it in items]
    rs = rungs()
    by_variant = {r.variant: r.name for r in rs.values()}
    want_r, want_f = set(), set()
    for tok in only:
        if tok in rs:
            want_r.add(tok)
        elif tok in by_variant:
            want_r.add(by_variant[tok])
        elif tok in FOLDS:
            want_f.add(tok)
        else:
            raise SystemExit(f"--only {tok!r}: not a rung {tuple(rs)}, a variant {tuple(by_variant)} or a fold {FOLDS}")
    return [dict(it) for it in items if (not want_r or it["rung"] in want_r) and (not want_f or it["fold"] in want_f)]


def find_item(primary: str) -> dict[str, Any]:
    for it in ladder_items():
        if it["primary"] == primary:
            return it
    raise SystemExit(f"{primary!r} is not a primary run of the f0-rest ladder")


# ----------------------------------------------------------------------------------------------
# fold sessions
# ----------------------------------------------------------------------------------------------
@lru_cache(maxsize=None)
def fold_roles(fold: str) -> dict[str, tuple[int, ...]]:
    """{train, val, hpo, test} of ``fold`` from ``splits.json``, checked against ``FOLD_ROLES`` and
    ``confirm.HISTORICAL_TEST``; the training split disjoint from the other roles."""
    if fold not in FOLD_ROLES:
        raise ValueError(f"fold {fold!r} is not a ladder fold {FOLDS}")
    cfg = load_config()
    folds, _ = load_splits(resolve(cfg["paths"]["processed_dir"]) / "splits.json")
    f = folds[fold]
    roles = {r: tuple(sorted(int(p) for p in getattr(f, r))) for r in ("train", "val", "hpo", "test")}
    check_roles(fold, roles)
    return roles


def check_roles(fold: str, roles: Mapping[str, Sequence[int]]) -> None:
    exp = FOLD_ROLES[fold]
    bad = [f"{r} {tuple(roles[r])} (expected {tuple(exp[r])})" for r in ("test", "val", "hpo")
           if tuple(sorted(roles[r])) != tuple(exp[r])]
    if tuple(sorted(roles["test"])) != tuple(sorted(CF.HISTORICAL_TEST[fold])):
        bad.append(f"test {tuple(roles['test'])} differs from confirm.HISTORICAL_TEST {CF.HISTORICAL_TEST[fold]}")
    held = set(roles["test"]) | set(roles["val"]) | set(roles["hpo"])
    if set(roles["train"]) & held:
        bad.append(f"training split overlaps test / val / hpo: {sorted(set(roles['train']) & held)}")
    if len(roles["train"]) != exp["n_train"] or len(set(roles["train"])) != len(roles["train"]):
        bad.append(f"{len(roles['train'])} training sessions (expected {exp['n_train']})")
    if bad:
        raise AssertionError(f"fold {fold}: " + "; ".join(bad))


def distill_ids(fold: str) -> list[int]:
    """The f0's distillation sessions: the fold's training split (the test sessions are excluded as well)."""
    r = fold_roles(fold)
    ids = [p for p in r["train"] if p not in set(r["test"])]
    held = set(r["test"]) | set(r["val"]) | set(r["hpo"])
    assert not set(ids) & held and ids == list(r["train"]), fold
    return ids


def check_f0_record(info: Mapping[str, Any], item: Mapping[str, Any]) -> None:
    """``AssertionError`` unless ``info`` (an ``f0_info.json``) is the ladder f0 of ``item``: base run, fold, seed, no
    CV group; ``train_ids`` = the fold's training split (none of its test / val / hpo sessions); ``excluded_ids`` = its
    test sessions; ``f0_config`` = ``recipe_config`` of the rung in full; ``n_params`` = the rung's count <= the cap."""
    r = fold_roles(item["fold"])
    rung = rungs()[item["rung"]]
    bad = []
    for k, v in (("base_run", item["primary"]), ("fold", item["fold"]), ("cv_group", None)):
        if info.get(k) != v:
            bad.append(f"{k} {info.get(k)!r} (expected {v!r})")
    if info.get("seed") is None or int(info["seed"]) != int(item["seed"]):
        bad.append(f"seed {info.get('seed')!r} (expected {item['seed']})")
    train = [int(x) for x in info.get("train_ids") or []]
    for role in ("test", "val", "hpo"):
        leak = sorted(set(train) & set(r[role]))
        if leak:
            bad.append(f"{role} session(s) {leak} in the f0 training sessions")
    if train != distill_ids(item["fold"]):
        bad.append(f"train_ids ({len(train)}) differ from the fold's training split ({len(r['train'])})")
    if sorted(int(x) for x in info.get("excluded_ids") or []) != sorted(r["test"]):
        bad.append(f"excluded_ids {info.get('excluded_ids')} (expected {sorted(r['test'])})")
    want = recipe_config(rung).to_dict()
    if info.get("f0_config") != want:
        got = info.get("f0_config") or {}
        diff = {k: got.get(k) for k in want if got.get(k) != want[k]}
        bad.append(f"f0_config differs from the recipe at {diff} (expected {({k: want[k] for k in diff})})")
    if info.get("n_params") is None or int(info["n_params"]) != rung.n_f0 or rung.n_f0 > rung.cap:
        bad.append(f"n_params {info.get('n_params')!r} (expected {rung.n_f0}, cap {rung.cap})")
    if bad:
        raise AssertionError(f"f0 of {item['primary']}: " + "; ".join(bad))


def check_spec(spec: RunSpec, model_cfg: Mapping[str, Any] | None, item: Mapping[str, Any]) -> None:
    """The run's spec (and model config, when given) is the ladder run ``item``."""
    bad = []
    for k, v in (("variant", item["variant"]), ("fold", item["fold"]), ("seed", item["seed"]), ("arch", "sfan"),
                 ("cv_group", None), ("dataset", "measures_v2")):
        if getattr(spec, k) != v:
            bad.append(f"{k} {getattr(spec, k)!r} (expected {v!r})")
    if spec.run_name("oracle") != item["primary"]:
        bad.append(f"run name {spec.run_name('oracle')!r}")
    if extra_phi_of(spec)[0]:
        bad.append(f"extra phi channels {extra_phi_of(spec)[0]} (the f0 path prepares none)")
    if model_cfg is not None and (int(model_cfg["K"]), int(model_cfg["J"])) != (item["K"], item["J"]):
        bad.append(f"K, J {model_cfg['K']}, {model_cfg['J']} (expected {item['K']}, {item['J']})")
    if bad:
        raise AssertionError(f"{item['primary']}: " + "; ".join(bad))


# ----------------------------------------------------------------------------------------------
# status (existence only)
# ----------------------------------------------------------------------------------------------
def _files(d: Path, files: Sequence[str]) -> str:
    if not d.is_dir():
        return "absent"
    return "yes" if all((d / f).exists() for f in files) else "incomplete"


def status(root: Path, f0_root: Path, it: Mapping[str, Any]) -> dict[str, str]:
    """oracle (done / failed / running / absent), cold, oracle-pm, f0 (yes / claimed / absent), oracle-f0rest."""
    prim = root / it["primary"]
    st = run_status(prim) if prim.is_dir() else "absent"
    f0d = f0_root / it["f0"]
    f0 = "absent" if not f0d.is_dir() else ("yes" if all((f0d / f).exists() for f in F0_FILES) else "claimed")
    return {"oracle": {"missing": "running"}.get(st, st), "cold": _files(root / it["cold"], FOLDER_FILES),
            "oracle-pm": _files(root / it["oracle_pm"], FOLDER_FILES), "f0": f0,
            "oracle-f0rest": _files(root / it["out"], OUT_FILES)}


def _complete(s: Mapping[str, str]) -> bool:
    return s["oracle"] == "done" and all(s[k] == "yes" for k in ("cold", "oracle-pm", "f0", "oracle-f0rest"))


def _roots(args) -> tuple[Path, Path]:
    root = Path(args.runs_root)
    return root, (Path(args.f0_dir) if args.f0_dir else root / F0_SUBDIR)


def _rel(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


# ----------------------------------------------------------------------------------------------
# plan / check
# ----------------------------------------------------------------------------------------------
def network_counts() -> dict[str, int]:
    """f0 parameters of every rung counted on the network (an untrained model of the variant; nothing loaded)."""
    from thermal.train.sfan_runner import build_model

    out = {}
    for name, r in rungs().items():
        model = build_model(RunSpec.from_variant(r.variant))
        out[name] = F0Init(recipe_config(r), model).n_params
    return out


def print_rungs(counts: Mapping[str, int] | None = None) -> None:
    body = []
    for name, r in rungs().items():
        body.append([name, r.variant, r.K, r.J, 4 + 14 + r.J, r.K * r.J + 5, f"{r.n_f0:,}",
                     "–" if counts is None else f"{counts[name]:,}", f"{r.cap:,}" + (" (YAML)" if name == DEFAULT_RUNG
                                                                                       else "")])
    print(markdown_table(["rung", "variant", "K", "J", "f0 in", "f0 out", "f0 params 5(19+J)+6(KJ+5)", "network",
                          "cap"], body, "llrrrrrrr"), flush=True)


def print_folds() -> None:
    body = []
    for f in FOLDS:
        r = fold_roles(f)
        body.append([f, len(distill_ids(f)), " ".join(map(str, r["test"])), " ".join(map(str, r["val"])) or "–",
                     " ".join(map(str, r["hpo"])) or "–", " ".join(map(str, r["test"]))])
    print(markdown_table(["fold", "distillation sessions (= training split)", "test (asserted absent)",
                          "val (asserted absent)", "hpo (asserted absent)", "exclude (listed)"], body, "lrllll"),
          flush=True)


def print_runs(root: Path, f0_root: Path, items: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    sts = [status(root, f0_root, it) for it in items]
    body = [[it["fold"], it["rung"], it["seed"], it["primary"], s["oracle"], s["cold"], s["oracle-pm"], s["f0"],
             s["oracle-f0rest"]] for it, s in zip(items, sts)]
    print(markdown_table(["fold", "rung", "seed", "primary", "oracle", "cold", "oracle-pm", "f0", "oracle-f0rest"],
                         body, "llrllllll"), flush=True)
    return sts


def cmd_plan(args) -> int:
    root, f0_root = _roots(args)
    items = select(ladder_items(), args.only)
    log(f"[plan] runs root {_rel(root)}, f0 folders {_rel(f0_root)}; {len(items)} runs "
        f"({len(ladder_items())} in the ladder: 6 new rungs + the default, 3 folds, 3 seeds); recipe {REST}, "
        f"{yaml_recipe().iterations} iterations (this driver: {ITERATIONS}), {THREADS} threads; nothing is loaded")
    print_rungs(network_counts())
    print_folds()
    sts = print_runs(root, f0_root, items)
    log(f"[plan] f0 present {sum(s['f0'] == 'yes' for s in sts)}, oracle-f0rest present "
        f"{sum(s['oracle-f0rest'] == 'yes' for s in sts)} of {len(items)}")
    return 0


def cmd_check(args) -> int:
    root, f0_root = _roots(args)
    items = select(ladder_items(), args.only)
    sts = print_runs(root, f0_root, items)
    keys = ("oracle", "cold", "oracle-pm", "f0", "oracle-f0rest")
    good = {"oracle": "done"}
    summ = {k: sum(s[k] == good.get(k, "yes") for s in sts) for k in keys}
    log("[check] " + ", ".join(f"{k} {v}/{len(items)}" for k, v in summ.items()))
    pairs = list(zip(items, sts))
    odd = [f"{it['out']}: f0 {s['f0']}" for it, s in pairs if s["oracle-f0rest"] != "absent" and s["f0"] != "yes"]
    odd += [f"{it['f0']}: claimed without f0.pt (running or failed)" for it, s in pairs if s["f0"] == "claimed"]
    odd += [f"{it['out']}: incomplete" for it, s in pairs if s["oracle-f0rest"] == "incomplete"]
    for x in odd:
        log(f"  ! {x}")
    done = sum(_complete(s) for s in sts)
    log(f"[check] complete {done}/{len(items)}")
    return 0 if done == len(items) else 1


# ----------------------------------------------------------------------------------------------
# train
# ----------------------------------------------------------------------------------------------
def train_one(root: Path, f0_root: Path, item: Mapping[str, Any], log_: Callable[[str], None] = log
              ) -> dict[str, Any]:
    """One f0 for the ladder run ``item`` (``sfan_runner.run_f0_training``); its record checked after training."""
    out = f0_root / item["f0"]
    if (out / "f0.pt").exists():
        raise SystemExit(f"{out} holds an f0: never overwritten")
    run_dir = root / item["primary"]
    if run_status(run_dir) != "done":
        raise SystemExit(f"{item['primary']}: not finished ({run_status(run_dir)})")
    import yaml

    mc = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8")).get("model_config")
    check_spec(base_spec_of(run_dir), mc, item)
    rung = rungs()[item["rung"]]
    cfg = recipe_config(rung)
    test = fold_roles(item["fold"])["test"]
    ids = distill_ids(item["fold"])
    log_(f"[train-one] {item['f0']}: {rung.n_f0} params (cap {rung.cap}), {cfg.iterations} iterations, {cfg.threads} "
         f"threads, {len(ids)} training sessions of fold {item['fold']}, exclude {list(test)}")
    t = time.perf_counter()
    info = run_f0_training(run_dir, cfg, out, test, log=log_)
    check_f0_record(json.loads((out / "f0_info.json").read_text(encoding="utf-8")), item)
    log_(f"[train-one] {item['f0']}: {info['n_params']} params, {info['n_samples']} samples "
         f"({info.get('n_start_samples', 0)} at t0 = 0), {time.perf_counter() - t:.0f} s; record checked")
    return info


def _train_jobs(root: Path, f0_root: Path, items: Sequence[Mapping[str, Any]]
                ) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    jobs, skip = [], {"f0 exists": [], "f0 claimed (running or failed)": [], "primary not finished": []}
    for it in items:
        s = status(root, f0_root, it)
        if s["f0"] == "yes":
            skip["f0 exists"].append(it["f0"])
        elif s["f0"] == "claimed":
            skip["f0 claimed (running or failed)"].append(it["f0"])
        elif s["oracle"] != "done":
            skip["primary not finished"].append(f"{it['primary']} ({s['oracle']})")
        else:
            jobs.append(dict(it))
    return jobs, skip


def cmd_train(args) -> int:
    root, f0_root = _roots(args)
    jobs, skip = _train_jobs(root, f0_root, select(ladder_items(), args.only))
    log(f"[train] {len(jobs)} f0 trainings to run ({_rel(f0_root)}), "
        + ", ".join(f"{k}: {len(v)}" for k, v in skip.items()))
    if args.dry_run:
        body = [[j["fold"], j["rung"], j["seed"], j["f0"], j["n_f0"], j["cap"]] for j in jobs]
        print(markdown_table(["fold", "rung", "seed", "f0 folder", "params", "cap"], body, "llrlrr"), flush=True)
        for k, v in skip.items():
            for x in v:
                log(f"  skip ({k}) {x}")
        return 0
    if not jobs:
        return 0
    for f in sorted({j["fold"] for j in jobs}):                 # the sessions, checked before anything starts
        distill_ids(f)
    f0_root.mkdir(parents=True, exist_ok=True)
    t_all, failed = time.perf_counter(), 0
    if args.parallel <= 1:
        for j in jobs:
            d = f0_root / j["f0"]
            try:
                d.mkdir(exist_ok=False)                          # the claim
            except FileExistsError:
                log(f"  skip  {j['f0']} (claimed elsewhere)")
                continue
            t = time.perf_counter()
            try:
                train_one(root, f0_root, j)
            except (Exception, SystemExit) as e:  # noqa: BLE001 -- recorded, the folder stays claimed
                failed += 1
                (d / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
                log(f"  FAILED {j['f0']}: {e!r}")
                continue
            log(f"  done  {j['f0']} ({time.perf_counter() - t:.0f} s, {stamp()})")
    else:
        failed = _launch(root, f0_root, jobs, args.parallel)
    log(f"[train] finished ({time.perf_counter() - t_all:.0f} s, {failed} failed)")
    return int(failed > 0)


def _launch(root: Path, f0_root: Path, jobs: Sequence[Mapping[str, Any]], n: int) -> int:
    """N ``train-one`` subprocesses at a time (2 threads each); a job is claimed by creating its f0 folder."""
    env = {**os.environ, **{v: str(THREADS) for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                      "VECLIB_MAXIMUM_THREADS")}}
    queue, running, failed = list(jobs), [], 0
    while queue or running:
        while queue and len(running) < n:
            j = queue.pop(0)
            d = f0_root / j["f0"]
            try:
                d.mkdir(exist_ok=False)
            except FileExistsError:
                log(f"  skip  {j['f0']} (claimed elsewhere)")
                continue
            cmd = [sys.executable, "-I", str(Path(__file__).resolve()), "train-one", "--runs-root", str(root),
                   "--f0-dir", str(f0_root), "--run", j["primary"]]
            fh = open(d / "stdout.txt", "w", encoding="utf-8")
            running.append((subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=REPO_ROOT, env=env), j,
                            time.perf_counter(), fh))
            log(f"  start {j['f0']}  ({stamp()})")
        time.sleep(2.0)
        still = []
        for p, j, t, fh in running:
            if p.poll() is None:
                still.append((p, j, t, fh))
                continue
            fh.close()
            failed += p.returncode != 0
            log(f"  done  {j['f0']} rc={p.returncode} ({time.perf_counter() - t:.0f} s, {stamp()})")
        running = still
    return failed


def cmd_train_one(args) -> int:
    root, f0_root = _roots(args)
    torch.set_num_threads(THREADS)
    train_one(root, f0_root, find_item(args.run))
    return 0


# ----------------------------------------------------------------------------------------------
# write
# ----------------------------------------------------------------------------------------------
def _stored_nontest(path: Path, keys: Sequence[str]) -> dict[str, np.ndarray]:
    """The listed ``<split>/p<pid>/yhat`` arrays of a ``preds.npz`` (non-test keys only; nothing else is read)."""
    if any(k.startswith("test") for k in keys):
        raise AssertionError("a test key requested")
    with np.load(path, allow_pickle=False) as z:
        missing = [k for k in keys if k not in z.files]
        if missing:
            raise AssertionError(f"{path}: {missing} absent")
        return {k: np.asarray(z[k], dtype=np.float64) for k in keys}


def write_one(root: Path, f0_root: Path, item: Mapping[str, Any], data_cache: dict, log_: Callable[[str], None] = log
              ) -> dict[str, Any]:
    """The ``oracle-f0rest`` folder of one run (module docstring); returns {folder, lsq delta, seconds}."""
    S11 = _load_step11()
    out = root / item["out"]
    if out.exists():
        raise SystemExit(f"{item['out']} exists: never overwritten")
    run_dir, f0d = root / item["primary"], f0_root / item["f0"]
    if run_status(run_dir) != "done":
        raise SystemExit(f"{item['primary']}: not finished")
    model, _, mc = _load_base(run_dir)
    spec = base_spec_of(run_dir)
    check_spec(spec, mc, item)
    key = (spec.fold, spec.dg.tag)
    if key not in data_cache:
        data_cache[key] = load_fold_data(spec.fold, spec.dg)
    data = data_cache[key]
    roles = {r: tuple(sorted(int(p) for p in getattr(data.fold, r))) for r in ("train", "val", "hpo", "test")}
    check_roles(item["fold"], roles)
    info = json.loads((f0d / "f0_info.json").read_text(encoding="utf-8"))
    check_f0_record(info, item)
    f0 = F0Init.load(f0d / "f0.pt", model)
    if f0.cfg.to_dict() != info["f0_config"] or f0.n_params != item["n_f0"]:
        raise AssertionError(f"{item['f0']}: f0.pt ({f0.n_params} params) differs from its f0_info.json")
    evals = eval_profiles_for(spec, data)
    stats = physical_scaling_stats()
    inputs = [prepare_with_sensors(_truncate(data.raw[p.pid], spec.truncate), p.pid, stats) for p in evals]
    t = time.perf_counter()
    with torch.no_grad():
        preds = predict_f0(model, f0, inputs)
        dt = time.perf_counter() - t
        nontest = [(p, x) for p, x in zip(evals, inputs) if p.split != "test"]
        keys = [f"{p.split}/p{p.pid:03d}/yhat" for p, _ in nontest]
        stored = _stored_nontest(run_dir / "preds.npz", keys)
        delta = 0.0
        for (p, x), k in zip(nontest, keys):
            delta = max(delta, float(np.abs(predict_inputs(model, x, "oracle-lsq") - stored[k]).max()))
    if not nontest:
        raise AssertionError(f"{item['primary']}: no non-test evaluation session to check the lsq path on")
    if not delta <= LSQ_REPRO_TOL_K:
        raise AssertionError(f"{item['primary']}: the lsq prediction re-run here differs from the stored oracle folder "
                             f"on the non-test sessions by {delta:.3e} K (> {LSQ_REPRO_TOL_K} K); nothing written")
    bad = [pid for pid, y in preds.items() if not np.isfinite(y).all()]
    if bad:
        raise AssertionError(f"{item['primary']}: non-finite f0-rest predictions on {len(bad)} session(s)")
    if out.exists():
        raise SystemExit(f"{item['out']} exists: never overwritten")
    init_arg = (f"f0 {REST} (all four temperatures; session starts, t0_zero_frac 0.33; {item['n_f0']} parameters, cap "
                f"{item['cap']}; distilled on the {len(info['train_ids'])} training sessions of fold {item['fold']})")
    extra = {"f0.pt": f0d / "f0.pt", "f0_log.csv": f0d / "log.csv", "f0_info.json": f0d / "f0_info.json"}
    saved = S11.RUNS
    S11.RUNS = root                                    # the writer's run root, for this call only
    try:
        name = S11.write_eval_run(item["primary"], spec, SimpleNamespace(evals=evals), TAG, preds, init_arg, "f0-rest",
                                  extra, dt)
    finally:
        S11.RUNS = saved
    if name != item["out"]:
        raise AssertionError(f"wrote {name}, expected {item['out']}")
    log_(f"[write] {name} ({len(evals)} sessions; lsq reproduced on {len(nontest)} non-test sessions to {delta:.1e} K; "
         f"f0 {item['n_f0']} params, cap {item['cap']})")
    return {"folder": name, "lsq_nontest_max_abs_k": delta, "predict_s": dt}


def _write_jobs(root: Path, f0_root: Path, items: Sequence[Mapping[str, Any]]
                ) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    jobs, skip = [], {"folder exists": [], "no f0": [], "primary not finished": []}
    for it in items:
        s = status(root, f0_root, it)
        if s["oracle-f0rest"] != "absent":
            skip["folder exists"].append(f"{it['out']} ({s['oracle-f0rest']})")
        elif s["f0"] != "yes":
            skip["no f0"].append(f"{it['f0']} ({s['f0']})")
        elif s["oracle"] != "done":
            skip["primary not finished"].append(it["primary"])
        else:
            jobs.append(dict(it))
    return jobs, skip


def cmd_write(args) -> int:
    root, f0_root = _roots(args)
    jobs, skip = _write_jobs(root, f0_root, select(ladder_items(), args.only))
    log(f"[write] {len(jobs)} {TAG} folders to write under {_rel(root)}, "
        + ", ".join(f"{k}: {len(v)}" for k, v in skip.items()))
    if args.dry_run:
        for j in jobs:
            log(f"  create {j['out']}  (f0 {j['f0']}, {j['n_f0']} params, cap {j['cap']})")
        for k, v in skip.items():
            for x in v:
                log(f"  skip ({k}) {x}")
        return 0
    problems = []                                      # phase 0: every record before anything is loaded or written
    for j in jobs:
        try:
            check_f0_record(json.loads((f0_root / j["f0"] / "f0_info.json").read_text(encoding="utf-8")), j)
        except (AssertionError, OSError, ValueError) as e:
            problems.append(str(e))
        for f in ("model.pt", "config.yaml", "metrics.json", "preds.npz"):
            if not (root / j["primary"] / f).exists():
                problems.append(f"{j['primary']}/{f} missing")
    if problems:
        raise SystemExit("[write] refused, nothing written:\n  " + "\n  ".join(problems))
    torch.set_num_threads(THREADS)
    cache: dict = {}
    t_all = time.perf_counter()
    for j in jobs:
        write_one(root, f0_root, j, cache)
    log(f"[write] {len(jobs)} folders written ({time.perf_counter() - t_all:.0f} s, {stamp()})")
    return 0


# ----------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, only: bool = True):
        p.add_argument("--runs-root", default=str(RUNS_DIR), help="run folders (default reports/runs)")
        p.add_argument("--f0-dir", default=None, help=f"f0 folders (default <runs-root>/{F0_SUBDIR})")
        if only:
            p.add_argument("--only", nargs="+", default=None, help="rungs / variants and folds")
        return p

    common(sub.add_parser("plan", help="the runs, f0 counts and caps, distillation sessions, what exists"))
    t = common(sub.add_parser("train", help="one f0 per finished run without one (never retrains)"))
    t.add_argument("--parallel", type=int, default=2, help="1 = in this process; N > 1 = N train-one subprocesses")
    t.add_argument("--dry-run", action="store_true", help="list the trainings; nothing is trained")
    w = common(sub.add_parser("write", help=f"the {TAG} folder of every run with an f0 (never overwrites)"))
    w.add_argument("--dry-run", action="store_true", help="list the folders; nothing is loaded or written")
    common(sub.add_parser("check", help="completeness of oracle / cold / oracle-pm / f0 / oracle-f0rest"))
    o = common(sub.add_parser("train-one", help="one f0 (the run must be a ladder primary)"), only=False)
    o.add_argument("--run", required=True)
    args = ap.parse_args(argv)
    return {"plan": cmd_plan, "train": cmd_train, "write": cmd_write, "check": cmd_check,
            "train-one": cmd_train_one}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
