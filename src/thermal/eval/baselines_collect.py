"""Step 17: the combined read of the retrained baselines -- one table of every model class retrained under
the protocol, beside SFAN v3d of the matching start class, with the §34 verdict of each row. Used by
``scripts/17_baselines_collect.py``; no model is run here.

**What the plan fixes (§37.2 "Common to every model").** Folds C, A', B', seeds 0-2, the metric code of
``eval.metrics`` (through ``eval.ensemble.headline_row``): pooled pm MSE, pm raw L-inf, 4-target MSE and L-inf, the
per-session maxima per seed; one read per model class after all its folders exist
(``reports/step17_baselines.{md,json}``, refusing to overwrite); starts: oracle (a trained start map from the t = 0
standardised temperatures and phi(0): the lsq information set) and cold (zero state); stateless models belong to the
cold class; verdicts by §34 -- oracle-class rows against SFAN v3d f0-rest and lsq, cold-class rows against SFAN v3d
cold; every row carries its effective parameter count and its fold's training samples per parameter (§37.3). Nothing
to adopt.

**Model classes (``CLASSES``; the ``--only`` names) and their run folders (``ROWS``; names fixed by the implementation
notes and built by the producers' own name functions).**

* ``gru``: ``gru__{ref,hpobest}__<fold>__{oracle,cold}__dg-slew1__s<seed>`` (step 16; ``gru_runner.gru_run_name``).
* ``lstm``: ``lstm__{ref,hpobest}__<fold>__{oracle,cold}__dg-slew1__s<seed>`` (implementation note 37.2 A).
* ``tcn``: ``tcn__oracle__<fold>__oracle__...`` and ``tcn__cold__<fold>__cold__...`` (note 37.2 B: variant = init).
* ``ewma_tcn``: ``ewma_tcn__tpel__<fold>__cold__dg-slew1__s<seed>`` (37.2 C addendum; ``anchors.trained_run_name``).
* ``rf``, ``hgb``: ``{rf,hgb}__{ref,tuned}__<fold>__cold__dg-slew1__s<seed>`` (``static_baselines.run_folder_name``).

**Reading order (every check before the first ``metrics.json`` is opened).** (1) Completeness (``completeness``):
every expected folder of the classes read exists, holds a finished, not failed ``done.json`` that lists it
(``confirm.run_set_complete`` with the run's own init), ``config.yaml``, ``metrics.json``, ``per_profile.csv`` and
``preds.npz``; the 27 SFAN folders hold ``metrics.json`` and ``preds.npz``; the recipe files of the classes
(``configs/model/{gru,lstm}_ref.yaml``, ``{gru,lstm}_hpo_best.yaml``, ``tcn_{cold,oracle}.yaml``) and
``reports/step17_samples_per_param.json`` exist. Existence and ``done.json`` status only. (2) Specs (``spec_checks``):
each folder's ``config.yaml`` against its row (fold, seed, init, architecture, variant, width, the ``dg-slew1``
de-glitch, the recipe's parameter count), the trees' ``done.json`` (leaves, serialized bytes; no test number is
stored there), the tuned trees' hyper-parameters (identical across the nine folders; equal to the grid winner when
the grid JSON is given), and the expected counts against ``step17_samples_per_param.json`` where it lists the model.
(3) The read: the SFAN comparison rows and every row's seeds through ``scripts/16_gru_collect.py`` itself
(``read_folder``, ``summarise``, ``msd``: the same folders and functions as the step-16 report, so the SFAN numbers
are the step-16 report's), then the counts the runs report against the expected ones (a mismatch refuses the read).

**Parameters (the "parameters" column).** GRU / LSTM: recurrent cell + head (``n_params`` of the recipe file, else
``baselines.{gru,lstm}_param_formula`` at its width) plus, for the oracle start, the start map Linear(18 -> state)
= 19 H (GRU) or 19 * 2 H (LSTM: [h0; c0]); effective = both (26,564 and 27,694 at the recipe widths, as
``step17_samples_per_param.json``). TCN: the whole network (25,627 cold, 25,951 oracle; no start map). EWMA-TCN 7,924.
Trees: the number of leaves (labelled "leaves"; per seed, mean ± sd) and the serialized bytes. Training samples per
parameter = the fold's training rows (``size_ladder.train_rows``) / the effective count (trees: / the seed-mean leaf
count; they were fitted on every 10th of those rows, shown beside).

**Verdicts (§34; ``pilot.compare``).** Per row, fold and comparator: the row's three-seed values against SFAN's,
difference of the means against the larger of the two seed sds (ddof 0); "better" (lower error than SFAN by more
than the threshold), "worse", "indistinguishable", "n/a" (non-finite). Signals: pooled pm MSE and pm raw L-inf
(primary, the §34 pair), 4-target MSE and L-inf (secondary). The B' 0.25-Hz values are shown, not judged.

**Staged reads.** A read covers whole classes; a class already in the JSON is never read again; a read of every class
refuses when the JSON exists. Each read re-reads the SFAN rows and refuses when they differ from the stored ones. The
markdown is rendered from the JSON (``render``), pending classes named.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import yaml

from thermal.eval import pilot as P
from thermal.eval import size_ladder as L
from thermal.eval.confirm import run_set_complete
from thermal.models.baselines import (GRU_N_INPUTS, GRU_N_TARGETS, TCN_PARAMS_COLD, TCN_PARAMS_ORACLE,
                                      gru_param_formula, lstm_param_formula)
from thermal.train import static_baselines as SB
from thermal.train.anchors import trained_run_name
from thermal.train.fold_data import DeglitchSpec
from thermal.train.gru_runner import gru_run_name
from thermal.train.logging import _jsonable, run_status

REPO: Path = Path(__file__).resolve().parents[3]
GRU_COLLECT_PATH: Path = REPO / "scripts" / "16_gru_collect.py"
PLAN: str = "§37.2 (the retrained baselines under the protocol: one table, verdicts by §34)"
SCRIPT: str = "scripts/17_baselines_collect.py"
SCHEMA_VERSION: int = 1
OUT_STEM: str = "step17_baselines"

FOLDS: tuple[str, ...] = ("C", "A_prime", "B_prime")
FOLD_LABEL: dict[str, str] = {"C": "C (16, 20, 48, 53, 60)", "A_prime": "A' (60, 62, 74)", "B_prime": "B' (65, 72)"}
FOLD_SHORT: dict[str, str] = {"C": "C", "A_prime": "A'", "B_prime": "B'"}
SEEDS: tuple[int, ...] = (0, 1, 2)
DG: DeglitchSpec = DeglitchSpec("slew", 5, 1.0)                      # tag dg-slew1, every run of the block
CLASSES: tuple[str, ...] = ("gru", "lstm", "tcn", "ewma_tcn", "rf", "hgb")
CLASS_TEXT: dict[str, str] = {"gru": "GRU", "lstm": "LSTM", "tcn": "raw-input TCN", "ewma_tcn": "EWMA-TCN",
                              "rf": "random forest", "hgb": "histogram gradient boosting"}
#: test metrics of every row (``ensemble.headline_row`` fields)
KEYS: tuple[str, ...] = ("pooled_mse", "linf_max", "t4_pooled_mse", "t4_linf_max")
KEY_TEXT: dict[str, str] = {"pooled_mse": "pm MSE", "linf_max": "pm L∞", "t4_pooled_mse": "4-target MSE",
                            "t4_linf_max": "4-target L∞"}
#: §34's primary pair, then the secondary signals
PRIMARY_KEYS: tuple[str, ...] = ("pooled_mse", "linf_max")
SECONDARY_KEYS: tuple[str, ...] = ("t4_pooled_mse", "t4_linf_max")
SPLIT_LOW: str = "test@0.25Hz"
#: SFAN evaluation-folder init (``16_gru_collect.SFAN_ROWS``) -> comparator name
SFAN_COMPARATOR: dict[str, str] = {"oracle-f0rest": "f0-rest", "oracle": "lsq", "cold": "cold"}
COMPARATORS: dict[str, tuple[str, ...]] = {"oracle": ("f0-rest", "lsq"), "cold": ("cold",)}
EWMA_TCN_PARAMS: int = 7_924                                         # the specification addendum
START_MAP_INPUTS: int = GRU_N_TARGETS + GRU_N_INPUTS                 # [y(0) standardised (4), phi(0) (14)]
FOLDER_FILES: tuple[str, ...] = ("config.yaml", "metrics.json", "per_profile.csv", "preds.npz")
SFAN_FILES: tuple[str, ...] = ("metrics.json", "preds.npz")          # what read_folder needs of an SFAN folder
#: top-level keys of a run's metrics.json kept beside ``read_folder``'s facts (never ``splits``)
FACT_KEYS: tuple[str, ...] = (
    "fold", "seed", "init", "variant", "model", "arch", "n_params", "n_params_h0_map", "n_params_total",
    "n_params_unit", "n_leaves", "serialized_bytes", "n_train_rows", "train_samples_per_leaf", "n_state",
    "receptive_field_steps", "best_epoch", "epochs_run", "stopped_early", "best_val_score", "train_time_s", "device")
RULE_TEXT: str = (
    "§34 larger-sd rule: a row is called better / worse than its SFAN comparator only when the three-seed means "
    "differ by more than the larger of the two seed sds (ddof 0); otherwise indistinguishable; n/a when a value is "
    "not finite. The verdict is the row's: better = lower error than SFAN. Oracle-class rows (GRU / LSTM oracle, "
    "tcn-oracle: the lsq information set) against SFAN v3d f0-rest and against SFAN v3d lsq; cold-class rows (GRU / "
    "LSTM cold, tcn-cold, EWMA-TCN, RF, HGB) against SFAN v3d cold. Signals: pooled pm MSE and pm raw L∞ (primary), "
    "4-target MSE and L∞ (secondary); the B' 0.25-Hz values are shown, not judged.")
DECISION_TEXT: str = (
    "Nothing to adopt (plan §37.2 \"Decision\"): a \"retrained baselines\" table of the ablation record (REPORT §5.8, "
    "the paper's ablation section), the GRU rows moved into it; no row of this read is placed beside the published "
    "numbers (plan §37).")
EWMA_TCN_NOTES: tuple[str, ...] = (
    "inputs: the EWMA-TCN keeps the step-1 YAML (`configs/model/ewma_tcn_baseline.yaml`, unchanged): 108 EWMA "
    "features of the 12 TPEL inputs (7 raw + 5 derived), not the 14 φ channels of the common paragraph (plan 37.2 C "
    "addendum, deviation 1)",
    "early stopping: the step-1 recipe (plateau schedule, patience 15 on the validation pm robust-L∞ composite, best "
    "weights restored) stopped every run after 16–19 epochs with the best epoch at 0–3 (plan 37.2 C addendum: seven "
    "of the nine rows are the weights after one epoch); the recipe was pre-registered unchanged and is kept",
)
TREE_NOTES: tuple[str, ...] = (
    "the \"parameters\" of a tree model are its leaves (RF: over the 200 trees; HGB: over every boosting tree of the "
    "four per-target models), so labelled, with the serialized bytes (`len(pickle.dumps(model))`) beside: a size, not "
    "a count of trained weights comparable with a network's",
    "training samples per leaf use the fold's training rows like every other row (plan §37.3); the trees were fitted "
    "on every 10th of those rows (plan §37.2 D), whose ratio is shown beside (\"fitted rows / leaf\")",
    "HGB with early stopping off draws no random numbers below 200,000 rows, so its three seeds give one model "
    "(`static_baselines` reading 5): its seed sd is 0 and its verdict threshold is SFAN's sd alone",
)
PARAM_NOTES: tuple[str, ...] = (
    "effective parameters of an oracle row include its start map (Linear(18 → state): GRU 19·H, LSTM 19·2H for "
    "[h₀; c₀]); the tcn-oracle has no start map (its 324 first-level weights on the four constant t = 0 channels are "
    "inside its 25,951); cold rows have none",
    "the SFAN rows' count is their metrics.json `n_params` (the f0-rest initializer, evaluated once at t = 0, is not "
    "counted)",
)


# ----------------------------------------------------------------------------------------------
# the rows
# ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class RowSpec:
    """One row of the table: a model class, its variant and its start (the init slot of the run name)."""

    cls: str
    variant: str
    start: str
    label: str

    @property
    def key(self) -> str:
        return f"{self.cls}/{self.variant}/{self.start}"

    @property
    def start_class(self) -> str:
        return "oracle" if self.start == "oracle" else "cold"

    def run(self, fold: str, seed: int) -> str:
        """The run folder of ``fold`` and ``seed`` (the producer's own name function)."""
        if self.cls in ("gru", "lstm", "tcn"):
            return gru_run_name(fold, self.start, seed, DG, arch=self.cls, variant=self.variant)
        if self.cls == "ewma_tcn":
            return trained_run_name({"model": "ewma_tcn", "variant": self.variant, "init": self.start}, fold, seed, DG)
        if self.cls in SB.MODELS:
            return SB.run_folder_name(self.cls, self.variant, fold, seed, DG)
        raise ValueError(f"unknown model class {self.cls!r}")

    def runs(self, fold: str, seeds: Sequence[int] = SEEDS) -> list[str]:
        return [self.run(fold, s) for s in seeds]


ROWS: tuple[RowSpec, ...] = (
    RowSpec("gru", "ref", "oracle", "GRU (fixed recipe, §36.14 B), oracle start"),
    RowSpec("gru", "ref", "cold", "GRU (fixed recipe, §36.14 B), cold start (h₀ = 0)"),
    RowSpec("gru", "hpobest", "oracle", "GRU (tuned on validation, §36.18), oracle start"),
    RowSpec("gru", "hpobest", "cold", "GRU (tuned on validation, §36.18), cold start (h₀ = 0)"),
    RowSpec("lstm", "ref", "oracle", "LSTM (fixed recipe, §37.2 A), oracle start"),
    RowSpec("lstm", "ref", "cold", "LSTM (fixed recipe, §37.2 A), cold start (h₀ = c₀ = 0)"),
    RowSpec("lstm", "hpobest", "oracle", "LSTM (tuned on validation, §37.2 A), oracle start"),
    RowSpec("lstm", "hpobest", "cold", "LSTM (tuned on validation, §37.2 A), cold start (h₀ = c₀ = 0)"),
    RowSpec("tcn", "oracle", "oracle", "TCN, raw input (§37.2 B), tcn-oracle (t = 0 temperatures as four constant inputs)"),
    RowSpec("tcn", "cold", "cold", "TCN, raw input (§37.2 B), tcn-cold (zero padding before t = 0)"),
    RowSpec("ewma_tcn", "tpel", "cold", "EWMA-TCN (step-1 recipe, §37.2 C)ᵃ"),
    RowSpec("rf", "ref", "cold", "random forest (fixed recipe, §37.2 D)ᵇ"),
    RowSpec("rf", "tuned", "cold", "random forest (tuned on val 71, §37.2 D)ᵇ"),
    RowSpec("hgb", "ref", "cold", "HGB (fixed recipe, §37.2 D)ᵇ"),
    RowSpec("hgb", "tuned", "cold", "HGB (tuned on val 71, §37.2 D)ᵇ"),
)
ROW_BY_KEY: dict[str, RowSpec] = {r.key: r for r in ROWS}
#: the recipe file of each GRU / LSTM / TCN variant (relative to the configs folder, ``configs/model``)
RECIPE_FILES: dict[tuple[str, str], str] = {
    ("gru", "ref"): "gru_ref.yaml", ("gru", "hpobest"): "gru_hpo_best.yaml",
    ("lstm", "ref"): "lstm_ref.yaml", ("lstm", "hpobest"): "lstm_hpo_best.yaml",
    ("tcn", "cold"): "tcn_cold.yaml", ("tcn", "oracle"): "tcn_oracle.yaml"}
#: rows whose effective count ``step17_samples_per_param.json`` lists (checked when the width is the listed one)
SAMPLES_KEYS: dict[tuple[str, str], tuple[str, int | None]] = {
    ("gru", "cold"): ("gru-retrain-cold", 83), ("gru", "oracle"): ("gru-retrain-oracle", 83),
    ("lstm", "cold"): ("lstm-cold", 71), ("lstm", "oracle"): ("lstm-oracle", 71),
    ("tcn", "cold"): ("tcn-raw-cold", None), ("tcn", "oracle"): ("tcn-raw-oracle", None),
    ("ewma_tcn", "cold"): ("ewma-tcn", None)}


def rows_of(classes: Iterable[str]) -> list[RowSpec]:
    cl = set(classes)
    return [r for r in ROWS if r.cls in cl]


def check_classes(classes: Iterable[str] | None) -> list[str]:
    """The classes in ``CLASSES`` order (None = all); unknown names raise ``ValueError``."""
    if classes is None:
        return list(CLASSES)
    cl = list(dict.fromkeys(classes))
    bad = [c for c in cl if c not in CLASSES]
    if bad:
        raise ValueError(f"unknown model class(es) {bad} (expected some of {CLASSES})")
    return [c for c in CLASSES if c in cl]


# ----------------------------------------------------------------------------------------------
# scripts/16_gru_collect.py, imported read-only (its read_folder / summarise / msd and its SFAN rows)
# ----------------------------------------------------------------------------------------------
_G16: Any = None


def gru_collect() -> Any:
    """The module ``scripts/16_gru_collect.py`` (loaded once, under a private name)."""
    global _G16
    if _G16 is None:
        name = "_step17_baselines_gru_collect"
        spec = importlib.util.spec_from_file_location(name, GRU_COLLECT_PATH)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        _G16 = mod
    return _G16


class _Runs:
    """Point ``16_gru_collect``'s ``RUNS`` at a runs root (and its ``ARCH`` at its default ``gru``, so that
    ``read_folder`` keeps the step-16 fact keys) for the duration of a read; restored afterwards."""

    def __init__(self, runs_root: Path | str) -> None:
        self.root = Path(runs_root)

    def __enter__(self) -> Any:
        self.m = gru_collect()
        self.saved = (self.m.RUNS, self.m.ARCH)
        self.m.RUNS, self.m.ARCH = self.root, "gru"
        return self.m

    def __exit__(self, *exc: Any) -> None:
        self.m.RUNS, self.m.ARCH = self.saved


def sfan_folders(fold: str) -> dict[str, list[str]]:
    """{SFAN init: the three run folders} of ``fold`` (``16_gru_collect.SFAN_BASE`` / ``SFAN_ROWS``)."""
    g = gru_collect()
    return {init: [g.SFAN_BASE[fold].format(init=init, seed=s) for s in g.SEEDS] for _, init in g.SFAN_ROWS}


def _per_seed(rows: Sequence[Mapping[str, Any]], names: Sequence[str], split: str) -> list[dict[str, Any]]:
    return [{"seed": s, "run": n, **{k: float(r[split][k]) for k in KEYS}}
            for s, n, r in zip(SEEDS, names, rows) if split in r]


def read_sfan(runs_root: Path | str) -> dict[str, Any]:
    """The SFAN comparison rows exactly as ``16_gru_collect.collect`` builds them (per fold: ``rows`` /
    ``per_session`` / ``facts`` keyed by its labels, the same ``read_folder`` / ``summarise`` / ``msd`` calls), plus
    the per-seed values (``per_seed``) that the verdicts use and the comparator name of each label."""
    out: dict[str, Any] = {"source": "scripts/16_gru_collect.py (read_folder, summarise, msd; SFAN_BASE, SFAN_ROWS)",
                           "labels": {}, "folds": {}}
    with _Runs(runs_root) as g:
        for label, init in g.SFAN_ROWS:
            out["labels"][SFAN_COMPARATOR[init]] = label
        for fold in FOLDS:
            F: dict[str, Any] = {"rows": {}, "per_session": {}, "facts": {}, "per_seed": {}}
            for label, init in g.SFAN_ROWS:
                names = [g.SFAN_BASE[fold].format(init=init, seed=s) for s in g.SEEDS]
                rows = [g.read_folder(n, fold) for n in names]
                F["rows"][label] = {"init": init, "runs": names, "test": g.summarise(rows, "test")}
                if any(SPLIT_LOW in r for r in rows):
                    F["rows"][label][SPLIT_LOW] = g.summarise(rows, SPLIT_LOW)
                F["per_session"][label] = {str(pid): g.msd([r["per_session_linf"][pid] for r in rows])
                                           for pid in g.TESTS[fold]}
                F["facts"][label] = [r["facts"] for r in rows]
                F["per_seed"][label] = {"test": _per_seed(rows, names, "test"),
                                        SPLIT_LOW: _per_seed(rows, names, SPLIT_LOW)}
            out["folds"][fold] = F
    return out


# ----------------------------------------------------------------------------------------------
# completeness (existence and done.json status only)
# ----------------------------------------------------------------------------------------------
def recipe_files(classes: Iterable[str]) -> list[tuple[str, str, str]]:
    """(class, variant, file name) of every recipe file the classes need."""
    cl = set(classes)
    return [(c, v, f) for (c, v), f in RECIPE_FILES.items() if c in cl]


def folder_problems(runs_root: Path | str, name: str, start: str) -> list[str]:
    """Why one model folder cannot be read (empty = complete): the folder, its finished and not failed done.json
    listing it (``confirm.run_set_complete`` with its own init), and ``FOLDER_FILES``."""
    root = Path(runs_root)
    d = root / name
    if not d.is_dir():
        return [f"{name}: no folder"]
    st = run_status(d)
    if st == "missing":
        return [f"{name}: not finished (no done.json)"]
    if st == "failed":
        return [f"{name}: failed run (done.json status failed)"]
    out = []
    ok, why = run_set_complete(root, name, inits=(start,), warn=False)
    if not ok:
        out.append(f"{name}: {why}")
    missing = [f for f in FOLDER_FILES if not (d / f).exists()]
    if missing:
        out.append(f"{name}: {', '.join(missing)} missing")
    return list(dict.fromkeys(out))


def completeness(runs_root: Path | str, classes: Iterable[str] | None = None, configs_dir: Path | str | None = None,
                 samples_json: Path | str | None = None) -> dict[str, Any]:
    """{"classes": {class: [problems]}, "sfan": [problems], "files": [problems], "n_folders": {class: n}}: every
    reason the read of ``classes`` cannot start. Opens nothing but done.json (status)."""
    cl = check_classes(classes)
    cdir = Path(configs_dir) if configs_dir is not None else REPO / "configs" / "model"
    root = Path(runs_root)
    out: dict[str, Any] = {"classes": {}, "sfan": [], "files": [], "n_folders": {}}
    for c in cl:
        probs: list[str] = []
        n = 0
        for _, v, f in recipe_files([c]):
            if not (cdir / f).exists():
                probs.append(f"{cdir / f}: missing (the recipe of {c} {v}" +
                             (", written by the search's selection" if v == "hpobest" else "") + ")")
        for r in rows_of([c]):
            for fold in FOLDS:
                for name in r.runs(fold):
                    n += 1
                    probs += folder_problems(root, name, r.start)
        out["classes"][c] = probs
        out["n_folders"][c] = n
    for fold in FOLDS:
        for init, names in sfan_folders(fold).items():
            for name in names:
                missing = [f for f in SFAN_FILES if not (root / name / f).exists()]
                if missing:
                    out["sfan"].append(f"{name}: {', '.join(missing)} missing" if (root / name).is_dir()
                                       else f"{name}: no folder")
    sj = Path(samples_json) if samples_json is not None else REPO / "reports" / L.SAMPLES_JSON
    if not sj.exists():
        out["files"].append(f"{sj}: missing (training rows per fold, plan §37.3)")
    return out


def problems_of(comp: Mapping[str, Any]) -> list[str]:
    return [p for c in comp["classes"].values() for p in c] + list(comp["sfan"]) + list(comp["files"])


# ----------------------------------------------------------------------------------------------
# specs (config.yaml, recipe files, the trees' done.json; never metrics.json)
# ----------------------------------------------------------------------------------------------
def _load_yaml(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def recipe_params(cls: str, variant: str, configs_dir: Path | str) -> dict[str, Any]:
    """Expected counts of a GRU / LSTM / TCN variant from its recipe file: width, cell + head, the oracle start map.
    ``n_params: null`` (the GRU search files at 64 / 128) -> the formula at the file's width; a stated count that
    differs from the formula raises ``ValueError``."""
    path = Path(configs_dir) / RECIPE_FILES[(cls, variant)]
    cfg = _load_yaml(path)
    if cfg.get("model") != cls:
        raise ValueError(f"{path.name}: model {cfg.get('model')!r}, expected {cls!r}")
    if cls == "tcn":
        want = TCN_PARAMS_ORACLE if variant == "oracle" else TCN_PARAMS_COLD
        if cfg.get("variant") != variant or cfg.get("init") != variant or cfg.get("n_params") != want:
            raise ValueError(f"{path.name}: variant {cfg.get('variant')!r}, init {cfg.get('init')!r}, n_params "
                             f"{cfg.get('n_params')!r} (plan §37.2 B: {variant}, {variant}, {want})")
        return {"file": path.name, "width": int(cfg["channels"]), "base": want, "start_map": 0}
    if cfg.get("variant") != variant:
        raise ValueError(f"{path.name}: variant {cfg.get('variant')!r}, expected {variant!r}")
    h = int(cfg["hidden"])
    formula = (gru_param_formula if cls == "gru" else lstm_param_formula)(GRU_N_INPUTS, h, GRU_N_TARGETS)
    stated = cfg.get("n_params")
    if stated is not None and int(stated) != formula:
        raise ValueError(f"{path.name}: n_params {stated}, the {cls} formula at hidden {h} gives {formula}")
    state = h if cls == "gru" else 2 * h
    return {"file": path.name, "width": h, "base": formula, "start_map": (START_MAP_INPUTS + 1) * state,
            "n_params_stated": stated, "hpo_index": (cfg.get("hpo") or {}).get("index")}


def _close(a: Any, b: Any) -> bool:
    try:
        return math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=0.0)
    except (TypeError, ValueError):
        return False


def _same_params(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    return set(a) == set(b) and all(_close(a[k], b[k]) if isinstance(b[k], (int, float)) else a[k] == b[k]
                                    for k in b)


def _check_config(cfg: Mapping[str, Any], r: RowSpec, fold: str, seed: int, exp: Mapping[str, Any] | None
                  ) -> list[str]:
    """Spec of one folder's config.yaml against its row."""
    bad: list[str] = []
    sp = cfg.get("spec") or {}

    def want(where: Mapping[str, Any], key: str, value: Any, label: str | None = None) -> None:
        got = where.get(key)
        ok = _close(got, value) if isinstance(value, float) else got == value
        if not ok:
            bad.append(f"{label or key} {got!r} (expected {value!r})")

    want(sp, "fold", fold)
    want(sp, "seed", seed)
    want(sp, "init", r.start)
    want(sp, "variant", r.variant)
    if r.cls in ("gru", "lstm", "tcn"):
        want(sp, "arch", r.cls)
        want(sp, "hidden", exp["width"] if exp else None, "hidden (width)")
        want(sp, "deglitch", DG.mode)
        want(sp, "deglitch_max_step_k", float(DG.max_step_k))
        mc = cfg.get("model_config") or {}
        if mc.get("n_params") is not None and int(mc["n_params"]) != int(exp["base"]):
            bad.append(f"model_config n_params {mc['n_params']} (expected {exp['base']})")
    elif r.cls == "ewma_tcn":
        want(sp, "arch", "ewma_tcn")
        dg = cfg.get("deglitch") or {}
        want(dg, "mode", DG.mode, "deglitch mode")
        want(dg, "max_step_k", float(DG.max_step_k), "deglitch max_step_k")
    else:                                                          # rf / hgb (static_baselines.run_static)
        want(sp, "model", r.cls)
        want(sp, "deglitch", DG.mode)
        want(sp, "deglitch_max_step_k", float(DG.max_step_k))
        if r.variant == "ref" and not _same_params(sp.get("params") or {}, SB.REF_PARAMS[r.cls]):
            bad.append(f"params {sp.get('params')!r} (the fixed recipe {SB.REF_PARAMS[r.cls]!r})")
    return bad


def _tree_size(done: Mapping[str, Any]) -> dict[str, Any] | None:
    try:
        n, b = int(done["n_params"]), int(done["serialized_bytes"])
    except (KeyError, TypeError, ValueError):
        return None
    if done.get("n_params_unit") != "leaves" or n <= 0 or b <= 0:
        return None
    return {"leaves": n, "serialized_bytes": b, "n_train_rows": done.get("n_train_rows")}


def spec_checks(runs_root: Path | str, classes: Iterable[str] | None = None, configs_dir: Path | str | None = None,
                samples_json: Path | str | None = None, grid_json: Path | str | None = None) -> dict[str, Any]:
    """Expected counts per row (``expected``), the trees' sizes per folder (``tree_sizes``), the tuned trees'
    hyper-parameters (``tree_params``) and every spec problem (``problems``), from the recipe files, each folder's
    config.yaml and the trees' done.json. Call after ``completeness`` reports nothing; opens no metrics.json."""
    cl = check_classes(classes)
    cdir = Path(configs_dir) if configs_dir is not None else REPO / "configs" / "model"
    root = Path(runs_root)
    sj = Path(samples_json) if samples_json is not None else REPO / "reports" / L.SAMPLES_JSON
    models = {m["key"]: m for m in (json.loads(sj.read_text(encoding="utf-8")).get("models") or [])} \
        if sj.exists() else {}
    problems: list[str] = []
    expected: dict[str, dict[str, Any]] = {}
    tree_sizes: dict[str, dict[str, Any]] = {}
    tree_params: dict[str, Any] = {}
    for r in rows_of(cl):
        exp: dict[str, Any] | None = None
        if r.cls in ("gru", "lstm", "tcn"):
            try:
                rp = recipe_params(r.cls, r.variant, cdir)
            except (OSError, ValueError, KeyError, TypeError) as e:
                problems.append(f"{r.key}: recipe file: {e}")
                rp = None
            if rp is not None:
                sm = rp["start_map"] if r.start == "oracle" else 0
                exp = {"unit": "parameters", "width": rp["width"], "base": rp["base"], "start_map": sm,
                       "effective": rp["base"] + sm, "source": f"configs/model/{rp['file']}"}
                if rp.get("hpo_index") is not None:
                    exp["hpo_index"] = rp["hpo_index"]
        elif r.cls == "ewma_tcn":
            exp = {"unit": "parameters", "width": None, "base": EWMA_TCN_PARAMS, "start_map": 0,
                   "effective": EWMA_TCN_PARAMS, "source": "plan §37.2 C addendum (7,924; no start map)"}
        else:
            exp = {"unit": "leaves", "source": "each run's done.json / metrics.json (n_params = leaves)"}
        if exp is not None and exp["unit"] == "parameters":
            key, width = SAMPLES_KEYS.get((r.cls, r.start), (None, None))
            if key is not None and (width is None or width == exp["width"]):
                m = models.get(key)
                if m is None:
                    problems.append(f"{r.key}: {sj.name} lists no model {key!r}")
                elif int(m["params"]) != int(exp["effective"]):
                    problems.append(f"{r.key}: {sj.name} {key} has {m['params']} parameters, expected "
                                    f"{exp['effective']}")
        if exp is not None:
            expected[r.key] = exp
        seen_params: dict[str, Any] = {}
        for fold in FOLDS:
            for seed, name in zip(SEEDS, r.runs(fold)):
                d = root / name
                try:
                    cfg = _load_yaml(d / "config.yaml")
                except (OSError, yaml.YAMLError) as e:
                    problems.append(f"{name}: config.yaml unreadable ({e})")
                    continue
                if exp is not None or r.cls in SB.MODELS:
                    problems += [f"{name}: config.yaml: {b}" for b in _check_config(cfg, r, fold, seed, exp)]
                if r.cls in SB.MODELS:
                    seen_params[name] = (cfg.get("spec") or {}).get("params")
                    try:
                        done = json.loads((d / "done.json").read_text(encoding="utf-8"))
                    except (OSError, ValueError) as e:
                        problems.append(f"{name}: done.json unreadable ({e})")
                        continue
                    size = _tree_size(done)
                    if size is None:
                        problems.append(f"{name}: done.json carries no leaves / serialized bytes (n_params, "
                                        "n_params_unit 'leaves', serialized_bytes)")
                    else:
                        tree_sizes[name] = size
        if r.cls in SB.MODELS and r.variant == "tuned" and seen_params:
            distinct = {json.dumps(v, sort_keys=True) for v in seen_params.values()}
            if len(distinct) != 1:
                problems.append(f"{r.key}: the tuned folders disagree on the hyper-parameters ({len(distinct)} sets)")
            p0 = next(iter(seen_params.values()))
            tree_params[r.key] = {"params": p0, "grid_json": None}
            gj = Path(grid_json) if grid_json is not None else None
            if gj is not None and gj.exists():
                try:
                    win = SB.tuned_params(gj, r.cls)
                except (OSError, ValueError, KeyError) as e:
                    problems.append(f"{r.key}: grid JSON {gj.name}: {e}")
                else:
                    tree_params[r.key]["grid_json"] = gj.name
                    off = [n for n, v in seen_params.items() if not isinstance(v, Mapping) or not _same_params(v, win)]
                    if off:
                        problems.append(f"{r.key}: hyper-parameters of {off} differ from the grid winner {win!r}")
            else:
                tree_params[r.key]["note"] = "grid JSON not given or absent: the winner was not cross-checked"
    return {"expected": expected, "tree_sizes": tree_sizes, "tree_params": tree_params,
            "problems": list(dict.fromkeys(problems))}


# ----------------------------------------------------------------------------------------------
# the read
# ----------------------------------------------------------------------------------------------
def _facts(run_dir: Path) -> dict[str, Any]:
    """Top-level fact keys of a run's metrics.json (``FACT_KEYS``; never ``splits``)."""
    m = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    return {k: m[k] for k in FACT_KEYS if k in m}


def _ms(values: Sequence[float]) -> dict[str, Any]:
    m, s = P.mean_sd(values)
    return {"values": [float(v) for v in values], "mean": m, "sd": s}


def _post_checks(r: RowSpec, fold: str, names: Sequence[str], facts: Sequence[Mapping[str, Any]],
                 exp: Mapping[str, Any] | None, sizes: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """What the opened runs report (init, fold, seed, counts) against the row; problems refuse the read."""
    bad: list[str] = []
    for seed, name, f in zip(SEEDS, names, facts):
        for k, v in (("init", r.start), ("fold", fold), ("seed", seed)):
            if k in f and f[k] != v:
                bad.append(f"{name}: metrics.json {k} {f[k]!r} (expected {v!r})")
        if r.cls in SB.MODELS:
            size = sizes.get(name) or {}
            if f.get("n_params") != size.get("leaves") or f.get("serialized_bytes") != size.get("serialized_bytes"):
                bad.append(f"{name}: metrics.json leaves / bytes {f.get('n_params')!r} / {f.get('serialized_bytes')!r}, "
                           f"done.json {size.get('leaves')!r} / {size.get('serialized_bytes')!r}")
        elif exp is not None:
            h0 = f.get("n_params_h0_map", 0) or 0
            if f.get("n_params") != exp["base"] or int(h0) != exp["start_map"]:
                bad.append(f"{name}: metrics.json n_params {f.get('n_params')!r} + start map {h0!r}, expected "
                           f"{exp['base']} + {exp['start_map']}")
    return bad


def _verdicts(row_seeds: Sequence[Mapping[str, Any]], sfan_seeds: Mapping[str, Sequence[Mapping[str, Any]]],
              start_class: str) -> dict[str, dict[str, Any]]:
    """{comparator: {key: pilot.compare(row, SFAN)}} on the test split (the §34 rule)."""
    out: dict[str, dict[str, Any]] = {}
    for comp in COMPARATORS[start_class]:
        base = sfan_seeds[comp]
        out[comp] = {k: P.compare([_num(s[k]) for s in row_seeds], [_num(s[k]) for s in base]) for k in KEYS}
    return out


def _num(x: Any) -> float:
    """A stored value as a float (null in the JSON form = a non-finite value -> nan)."""
    return math.nan if x is None else float(x)


def read_rows(runs_root: Path | str, classes: Iterable[str], sfan: Mapping[str, Any], spec: Mapping[str, Any],
              train: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """The rows of ``classes`` (per class, fold and row key), through ``16_gru_collect.read_folder`` and
    ``summarise``; raises ``RuntimeError`` (nothing returned) when an opened run disagrees with its row."""
    root = Path(runs_root)
    out: dict[str, Any] = {}
    problems: list[str] = []
    with _Runs(root) as g:
        for c in check_classes(classes):
            C_: dict[str, Any] = {"folds": {f: {} for f in FOLDS}}
            for r in rows_of([c]):
                exp = spec["expected"].get(r.key)
                for fold in FOLDS:
                    names = r.runs(fold)
                    rows = [g.read_folder(n, fold, require_init=r.start) for n in names]
                    facts = [{**x["facts"], **_facts(root / n)} for x, n in zip(rows, names)]
                    problems += _post_checks(r, fold, names, facts, exp, spec["tree_sizes"])
                    rows_fold = int(train[fold]["rows"])
                    if r.cls in SB.MODELS:
                        leaves = [int(spec["tree_sizes"][n]["leaves"]) for n in names]
                        nbytes = [int(spec["tree_sizes"][n]["serialized_bytes"]) for n in names]
                        lv = _ms(leaves)
                        fitted = [f.get("train_samples_per_leaf") for f in facts]
                        params = {"unit": "leaves", "per_seed": leaves, "mean": lv["mean"], "sd": lv["sd"],
                                  "effective": lv["mean"], "serialized_bytes": _ms(nbytes),
                                  "fitted_rows_per_leaf": _ms([float(x) for x in fitted])
                                  if all(isinstance(x, (int, float)) for x in fitted) else None,
                                  "hyperparameters": (spec.get("tree_params") or {}).get(r.key, {}).get("params")
                                  if r.variant == "tuned" else dict(SB.REF_PARAMS[r.cls])}
                    else:
                        params = dict(exp)
                    seeds_test = _per_seed(rows, names, "test")
                    entry: dict[str, Any] = {
                        "key": r.key, "class": r.cls, "variant": r.variant, "start": r.start,
                        "start_class": r.start_class, "label": r.label, "runs": names, "params": params,
                        "train_rows": rows_fold, "samples_per_param": rows_fold / float(params["effective"]),
                        "per_seed": {"test": seeds_test, SPLIT_LOW: _per_seed(rows, names, SPLIT_LOW)},
                        "test": g.summarise(rows, "test")}
                    if any(SPLIT_LOW in x for x in rows):
                        entry[SPLIT_LOW] = g.summarise(rows, SPLIT_LOW)
                    entry["per_session"] = {str(pid): g.msd([x["per_session_linf"][pid] for x in rows])
                                            for pid in g.TESTS[fold]}
                    entry["per_session_per_seed"] = {str(pid): [float(x["per_session_linf"][pid]) for x in rows]
                                                     for pid in g.TESTS[fold]}
                    entry["facts"] = facts
                    sf = sfan["folds"][fold]["per_seed"]
                    lab = sfan["labels"]
                    entry["verdicts"] = _verdicts(seeds_test, {k: sf[v]["test"] for k, v in lab.items()},
                                                  r.start_class)
                    C_["folds"][fold][r.key] = entry
            out[c] = C_
    if problems:
        raise RuntimeError("read refused (the opened runs disagree with their rows; nothing written):\n  "
                           + "\n  ".join(dict.fromkeys(problems)))
    return out


def plain(x: Any) -> Any:
    """The JSON form (``logging._jsonable``: NaN / inf -> null, tuples -> lists) read back."""
    return json.loads(json.dumps(_jsonable(x)))


def new_doc(train: Mapping[str, Any], samples_json: Path | str) -> dict[str, Any]:
    g = gru_collect()
    return {"plan": PLAN, "script": SCRIPT, "schema_version": SCHEMA_VERSION, "folds": list(FOLDS),
            "seeds": list(SEEDS), "test_sessions": {f: list(g.TESTS[f]) for f in FOLDS}, "keys": list(KEYS),
            "verdict_keys": {"primary": list(PRIMARY_KEYS), "secondary": list(SECONDARY_KEYS)},
            "comparators": {k: list(v) for k, v in COMPARATORS.items()}, "rule": RULE_TEXT,
            "decision": DECISION_TEXT, "train_rows": dict(train), "samples_json": _rel(samples_json),
            "caveats": list(L.SPP_CAVEATS), "row_order": [r.key for r in ROWS], "classes_all": list(CLASSES),
            "sfan": None, "classes": {}, "reads": []}


def _rel(p: Path | str) -> str:
    q = Path(p).resolve()
    try:
        return str(q.relative_to(REPO))
    except ValueError:
        return str(q)


def read(runs_root: Path | str, classes: Iterable[str] | None, prior: Mapping[str, Any] | None = None,
         configs_dir: Path | str | None = None, samples_json: Path | str | None = None,
         grid_json: Path | str | None = None, command: str = "", log: Callable[[str], Any] = print) -> dict[str, Any]:
    """One read of ``classes`` (None = every class), merged into ``prior`` (the existing JSON, or None). Refuses
    (``RuntimeError``; nothing opened beyond done.json / config.yaml) when a class is already read, when anything is
    missing, or when a spec disagrees; returns the merged document in its JSON form."""
    cl = check_classes(classes)
    sj = Path(samples_json) if samples_json is not None else REPO / "reports" / L.SAMPLES_JSON
    if prior is not None:
        done = [c for c in cl if c in (prior.get("classes") or {})]
        if done:
            raise RuntimeError(f"read refused: class(es) {done} already in the JSON (one read per model class)")
    comp = completeness(runs_root, cl, configs_dir, sj)
    probs = problems_of(comp)
    if probs:
        raise RuntimeError(f"read of {cl} refused (nothing was read):\n  " + "\n  ".join(probs))
    spec = spec_checks(runs_root, cl, configs_dir, sj, grid_json)
    if spec["problems"]:
        raise RuntimeError(f"read of {cl} refused at the spec checks (no metrics.json opened):\n  "
                           + "\n  ".join(spec["problems"]))
    train = L.train_rows(sj)
    t0 = time.perf_counter()
    sfan = plain(read_sfan(runs_root))
    doc = plain(prior) if prior is not None else plain(new_doc(train, sj))
    if doc.get("sfan") is None:
        doc["sfan"] = sfan
        sfan_note = "first read"
    elif {k: doc["sfan"][k] for k in ("labels", "folds")} != {k: sfan[k] for k in ("labels", "folds")}:
        raise RuntimeError("read refused: the SFAN comparison rows differ from the ones stored by the earlier read "
                           "(the SFAN folders changed); nothing written")
    else:
        sfan_note = "re-read, identical to the stored rows"
    if plain(train) != doc.get("train_rows"):
        raise RuntimeError("read refused: the training rows per fold differ from the stored ones; nothing written")
    rows = plain(read_rows(runs_root, cl, doc["sfan"], spec, train))
    stamp = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    for c in cl:
        doc["classes"][c] = {"time": stamp, "runs_root": _rel(runs_root), "command": command,
                             "row_keys": [r.key for r in rows_of([c])], "folds": rows[c]["folds"],
                             "tree_params": plain({k: v for k, v in spec["tree_params"].items()
                                                   if ROW_BY_KEY[k].cls == c})}
    doc["reads"].append({"time": stamp, "classes": cl, "sfan": sfan_note, "command": command,
                         "runtime_s": time.perf_counter() - t0})
    doc["pending"] = [c for c in CLASSES if c not in doc["classes"]]
    log(f"read {cl}: {sum(len(rows_of([c])) for c in cl)} rows x {len(FOLDS)} folds x {len(SEEDS)} seeds "
        f"({time.perf_counter() - t0:.1f} s); SFAN rows: {sfan_note}")
    return doc


def write_outputs(doc: Mapping[str, Any], json_path: Path | str, md_path: Path | str, exclusive: bool) -> None:
    """Render first (a render error leaves nothing spent), then the JSON (``exclusive``: create only; else an
    atomic replace) and the markdown."""
    jp, mp = Path(json_path), Path(md_path)
    md = render(doc)
    text = json.dumps(_jsonable(doc), indent=1) + "\n"
    jp.parent.mkdir(parents=True, exist_ok=True)
    if exclusive:
        with open(jp, "x", encoding="utf-8") as fh:
            fh.write(text)
    else:
        tmp = jp.with_name(jp.name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, jp)
    mp.write_text(md, encoding="utf-8")


# ----------------------------------------------------------------------------------------------
# rendering (from the JSON form)
# ----------------------------------------------------------------------------------------------
def fnum(x: Any, nd: int = 2) -> str:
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


def fms(d: Mapping[str, Any] | None, nd: int = 2) -> str:
    if not d or fnum(d.get("mean"), nd) == "–":
        return "–"
    return f"{fnum(d.get('mean'), nd)} ± {fnum(d.get('sd'), nd)}"


def _count(v: Any) -> str:
    try:
        return f"{int(round(float(v))):,}"
    except (TypeError, ValueError):
        return "–"


def params_text(p: Mapping[str, Any]) -> str:
    if p.get("unit") == "leaves":
        sd = p.get("sd")
        return f"{_count(p.get('mean'))} leaves" + (f" (sd {_count(sd)})" if sd else "")
    if p.get("start_map"):
        return f"{_count(p.get('effective'))} ({_count(p.get('base'))} + {_count(p.get('start_map'))})"
    return _count(p.get("effective"))


def verdict_cell(c: Mapping[str, Any] | None) -> str:
    """'worse (+5.18 > 0.33)' / 'indistinguishable (+0.01 ≤ 0.20)' / 'n/a'."""
    if not c:
        return "–"
    cls = c.get("class") or P.NA
    d, t = c.get("diff"), c.get("threshold")
    if cls == P.NA or d is None or t is None:
        return "n/a"
    rel = "≤" if cls == P.SAME else ">"
    return f"{cls} ({float(d):+.2f}; {rel} {float(t):.2f})"


def _short(c: Mapping[str, Any] | None) -> str:
    return {P.BETTER: "better", P.WORSE: "worse", P.SAME: "indist.", P.NA: "n/a"}.get((c or {}).get("class"), "–")


def _table(header: Sequence[str], rows: Sequence[Sequence[Any]], align: Sequence[str]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join(align) + " |"]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return out


def _read_rows(doc: Mapping[str, Any], fold: str) -> list[dict[str, Any]]:
    """The read rows of ``fold`` in the table order."""
    out = []
    for key in doc.get("row_order") or [r.key for r in ROWS]:
        c = key.split("/")[0]
        e = ((doc.get("classes") or {}).get(c) or {}).get("folds", {}).get(fold, {}).get(key)
        if e is not None:
            out.append(e)
    return out


def _sfan_params(doc: Mapping[str, Any], fold: str, label: str) -> Any:
    facts = doc["sfan"]["folds"][fold]["facts"].get(label) or []
    vals = {f.get("n_params") for f in facts}
    return next(iter(vals)) if len(vals) == 1 else None


def render(doc: Mapping[str, Any]) -> str:
    """The markdown of a (possibly partial) read, from its JSON form."""
    doc = plain(doc)
    read_cls = [c for c in CLASSES if c in (doc.get("classes") or {})]
    pending = [c for c in CLASSES if c not in read_cls]
    train = doc["train_rows"]
    sf = doc["sfan"]
    labels = sf["labels"]
    L_: list[str] = [
        "# Step 17, plan §37.2: the baselines retrained under the protocol, against SFAN v3d", "",
        "Read per model class (plan §37.2: one read per model class, after all its folders exist) by "
        f"`{SCRIPT}`: " + "; ".join(f"{CLASS_TEXT[c]} (`{c}`) {doc['classes'][c]['time']}" for c in read_cls)
        + "." + (f" **Pending (not read yet): {', '.join(f'`{c}`' for c in pending)}** — this table is partial."
                 if pending else " Every model class is read.") ,
        "",
        "Seed mean ± sd (ddof 0) over seeds 0–2; the SFAN metric code (`thermal.eval.ensemble.headline_row` on each "
        "run's metrics.json) through `scripts/16_gru_collect.py` itself (`read_folder`, `summarise`): the SFAN rows "
        "are the step-16 report's (same folders, same functions); every model row is read by the same functions. "
        "Inputs: the 14 φ channels at 2 Hz with the slew de-glitch (`dg-slew1`), the four standardised targets "
        "(the EWMA-TCN and the trees: see the notes). " + DECISION_TEXT, "",
        f"**Verdict rule.** {RULE_TEXT}", ""]
    # ---- B0: parameters and samples per parameter
    L_ += ["**Table B0. Parameters and training samples per parameter** (training rows of the fold / effective "
           f"parameters; rows from `{doc.get('samples_json')}` via `size_ladder.train_rows`, plan §37.3)", ""]
    hdr = ["model", "start class", "parameters (effective)"] + [
        f"samples / parameter, {FOLD_SHORT[f]} ({_count(train[f]['rows'])} rows, {train[f].get('sessions', '–')} "
        "sessions)" for f in FOLDS]
    body = []
    first_fold = FOLDS[0]
    for e in _read_rows(doc, first_fold):
        per_fold = []
        for f in FOLDS:
            ef = (doc["classes"][e["class"]]["folds"][f]).get(e["key"])
            per_fold.append(fnum(ef["samples_per_param"], 1) + (" / leaf" if e["params"].get("unit") == "leaves"
                                                                else "") if ef else "–")
        body.append([e["label"], e["start_class"], params_text(e["params"])] + per_fold)
    for comp, label in labels.items():
        n = _sfan_params(doc, first_fold, label)
        body.append([label, "oracle (lsq information)" if comp != "cold" else "cold", _count(n) if n else "–"]
                    + [fnum(train[f]["rows"] / float(n), 1) if n else "–" for f in FOLDS])
    L_ += _table(hdr, body, ["---", "---", "---:"] + ["---:"] * len(FOLDS)) + [""]
    tree_rows = [e for e in _read_rows(doc, first_fold) if e["params"].get("unit") == "leaves"]
    if tree_rows:
        L_ += ["**Table B0b. Tree sizes per fold** (leaves and serialized bytes, seed mean ± sd; fitted rows per "
               "leaf = every 10th training row / leaves)", ""]
        tb = []
        for f in FOLDS:
            for e0 in tree_rows:
                e = doc["classes"][e0["class"]]["folds"][f][e0["key"]]
                p = e["params"]
                tb.append([FOLD_SHORT[f], e["label"], f"{_count(p['mean'])} ± {_count(p['sd'])}",
                           f"{fnum((p['serialized_bytes']['mean'] or 0) / 1e6, 1)} ± "
                           f"{fnum((p['serialized_bytes']['sd'] or 0) / 1e6, 1)}",
                           fms(p.get("fitted_rows_per_leaf"), 1), fnum(e["samples_per_param"], 1),
                           json.dumps(p.get("hyperparameters"), sort_keys=True) if p.get("hyperparameters") else "–"])
        L_ += _table(["fold", "model", "leaves", "serialized [MB]", "fitted rows / leaf", "training rows / leaf",
                      "hyper-parameters"], tb, ["---", "---", "---:", "---:", "---:", "---:", "---"]) + [""]
    # ---- B1-B3: one table per fold
    for i, f in enumerate(FOLDS):
        L_ += [f"**Table B{i + 1}. Fold {FOLD_LABEL[f]}: test sessions, pooled** (pm MSE / raw L∞, 4-target MSE / L∞; "
               "verdict of the row against SFAN v3d on pm MSE / pm L∞)", ""]
        body = []
        sfr = sf["folds"][f]["rows"]
        for comp, label in labels.items():
            s = sfr[label]["test"]
            n = _sfan_params(doc, f, label)
            body.append([label, "SFAN (comparator)", _count(n) if n else "–",
                         fnum(train[f]["rows"] / float(n), 1) if n else "–", fms(s["pooled_mse"]),
                         fms(s["linf_max"]), fms(s["t4_pooled_mse"], 3), fms(s["t4_linf_max"]), "–", "–", "–"])
        for e in _read_rows(doc, f):
            s, v = e["test"], e["verdicts"]
            cells = []
            for comp in ("f0-rest", "lsq", "cold"):
                cells.append(f"{_short(v[comp]['pooled_mse'])} / {_short(v[comp]['linf_max'])}" if comp in v else "–")
            body.append([e["label"], e["start_class"], params_text(e["params"]),
                         fnum(e["samples_per_param"], 1), fms(s["pooled_mse"]), fms(s["linf_max"]),
                         fms(s["t4_pooled_mse"], 3), fms(s["t4_linf_max"])] + cells)
        L_ += _table(["model", "start class", "parameters", "samples / parameter", "pm MSE [K²]", "pm L∞ [K]",
                      "4-target MSE [K²]", "4-target L∞ [K]", "vs SFAN f0-rest", "vs SFAN lsq", "vs SFAN cold"],
                     body, ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---", "---", "---"]) + [""]
    # ---- B4: B' at 0.25 Hz
    fb = "B_prime"
    low = [(lab, r[SPLIT_LOW]) for lab, r in sf["folds"][fb]["rows"].items() if SPLIT_LOW in r]
    low += [(e["label"], e[SPLIT_LOW]) for e in _read_rows(doc, fb) if SPLIT_LOW in e]
    if low:
        L_ += ["**Table B4. B' at 0.25 Hz** (the pfNDM / complexNDM rate, where the folder has it; 4-target MSE / L∞, "
               "pm MSE / L∞; shown, not judged)", ""]
        L_ += _table(["model", "4-target MSE [K²]", "4-target L∞ [K]", "pm MSE [K²]", "pm L∞ [K]"],
                     [[lab, fms(s["t4_pooled_mse"], 3), fms(s["t4_linf_max"]), fms(s["pooled_mse"], 3),
                       fms(s["linf_max"])] for lab, s in low], ["---", "---:", "---:", "---:", "---:"])
        missing = [e["label"] for e in _read_rows(doc, fb) if SPLIT_LOW not in e]
        L_ += ([""] + [f"No 0.25-Hz split in the folders of: {'; '.join(missing)}."] if missing else []) + [""]
    # ---- B5: verdict summary
    L_ += ["**Table B5. Retrained baselines against SFAN v3d** (§34 verdict of the row; cell = verdict (Δ = row − SFAN "
           "seed mean; |Δ| against the threshold = the larger of the two seed sds, ddof 0); primary signals pm MSE [K²] "
           "and pm raw L∞ [K])", ""]
    body = []
    for e0 in _read_rows(doc, first_fold):
        for comp in COMPARATORS[e0["start_class"]]:
            cells = []
            for f in FOLDS:
                e = doc["classes"][e0["class"]]["folds"][f][e0["key"]]
                cells += [verdict_cell(e["verdicts"][comp]["pooled_mse"]), verdict_cell(e["verdicts"][comp]["linf_max"])]
            body.append([e0["label"], f"SFAN {comp}"] + cells)
    hdr = ["model", "against"] + [f"{FOLD_SHORT[f]}: {KEY_TEXT[k]}" for f in FOLDS for k in PRIMARY_KEYS]
    L_ += _table(hdr, body, ["---", "---"] + ["---"] * (2 * len(FOLDS))) + [""]
    L_ += ["**Table B5b. The same on the secondary signals** (4-target MSE [K²] and 4-target L∞ [K])", ""]
    body = []
    for e0 in _read_rows(doc, first_fold):
        for comp in COMPARATORS[e0["start_class"]]:
            cells = []
            for f in FOLDS:
                e = doc["classes"][e0["class"]]["folds"][f][e0["key"]]
                cells += [verdict_cell(e["verdicts"][comp][k]) for k in SECONDARY_KEYS]
            body.append([e0["label"], f"SFAN {comp}"] + cells)
    hdr = ["model", "against"] + [f"{FOLD_SHORT[f]}: {KEY_TEXT[k]}" for f in FOLDS for k in SECONDARY_KEYS]
    L_ += _table(hdr, body, ["---", "---"] + ["---"] * (2 * len(FOLDS))) + [""]
    # ---- B6: per-session maxima
    L_ += ["**Table B6. pm raw L∞ per test session [K]** (seed mean ± sd; per seed in the JSON)", ""]
    for f in FOLDS:
        pids = [str(p) for p in doc["test_sessions"][f]]
        body = [[lab] + [fms({"mean": per[p][0], "sd": per[p][1]}) for p in pids]
                for lab, per in sf["folds"][f]["per_session"].items()]
        body += [[e["label"]] + [fms({"mean": e["per_session"][p][0], "sd": e["per_session"][p][1]}) for p in pids]
                 for e in _read_rows(doc, f)]
        L_ += _table([f"{FOLD_LABEL[f]}: model"] + pids, body, ["---"] + ["---:"] * len(pids)) + [""]
    # ---- B7: training facts
    L_ += ["**Table B7. Training facts per run** (best epoch / epochs run; validation score as each recipe defines "
           "it; the trees have no epochs)", ""]
    body = []
    for f in FOLDS:
        for e in _read_rows(doc, f):
            for s, fa in zip(doc["seeds"], e["facts"]):
                be, er = fa.get("best_epoch"), fa.get("epochs_run")
                body.append([FOLD_SHORT[f], e["label"], s, "–" if be is None and er is None else f"{be} / {er}",
                             fnum(fa.get("best_val_score"), 6), _count(fa.get("n_params")) +
                             (" leaves" if fa.get("n_params_unit") == "leaves" else ""),
                             fnum(fa.get("train_time_s"), 0), fa.get("device") or "–"])
    L_ += _table(["fold", "model", "seed", "best epoch / epochs run", "best val score", "n_params (run)",
                  "train time [s]", "device"], body,
                 ["---", "---", "---:", "---:", "---:", "---:", "---:", "---"]) + [""]
    # ---- notes
    L_ += ["**Notes.**", ""]
    if "ewma_tcn" in read_cls:
        be = {f: " / ".join(str(fa.get("best_epoch")) for fa in
                            doc["classes"]["ewma_tcn"]["folds"][f]["ewma_tcn/tpel/cold"]["facts"]) for f in FOLDS}
        L_ += [f"- ᵃ EWMA-TCN, {EWMA_TCN_NOTES[0]}.",
               f"- ᵃ EWMA-TCN, {EWMA_TCN_NOTES[1]}. Best epochs read from the runs (seeds 0 / 1 / 2): "
               + "; ".join(f"{FOLD_SHORT[f]} {be[f]}" for f in FOLDS) + "."]
    if any(c in read_cls for c in SB.MODELS):
        L_ += [f"- ᵇ Trees: {t}." for t in TREE_NOTES]
        for c in SB.MODELS:
            tp = ((doc["classes"].get(c) or {}).get("tree_params") or {}).get(f"{c}/tuned/cold")
            if tp:
                L_ += [f"- ᵇ {CLASS_TEXT[c]} tuned: hyper-parameters {json.dumps(tp.get('params'), sort_keys=True)}"
                       + (f" (equal to the winner in `{tp['grid_json']}`)" if tp.get("grid_json") else
                          f" ({tp.get('note', 'grid winner not cross-checked')})") + "."]
    L_ += [f"- Parameters: {t}." for t in PARAM_NOTES]
    L_ += [f"- Samples-per-parameter caveat (plan §37.3): {t}." for t in doc.get("caveats") or L.SPP_CAVEATS]
    L_ += ["- Reads: " + "; ".join(f"{r['time']} {r['classes']} (SFAN rows: {r['sfan']})" for r in doc["reads"])
           + ".", ""]
    return "\n".join(L_) + "\n"


# ==============================================================================================
# the transfer read (``--dataset rwth | hust``) -> reports/step17_transfer_baselines.{md,json}
# ==============================================================================================
# The 37.2 models retrained on the step-12 transfer sets (RWTH ``paper``: versions A and S1; HUST ``released``: hust4)
# under the unchanged step-12 contracts, read once per model class per dataset after all its folders exist, beside the
# step-12 SFAN rows of the matching start class (oracle-class rows against SFAN lsq, cold-class rows against SFAN cold;
# §34 larger-sd rule) on the step-12 comparison metrics (``transfer.published_rows``, the code of
# ``reports/step12_tables.json``): RWTH rotor MAE / RMSE / L-inf over {32, 34} concatenated (primary MAE and L-inf);
# HUST rotor MSE / L-inf over {6, 15} concatenated (primary) and the four-node mean MSE / max L-inf of hust4
# (secondary); the HUST held-out session 14 (split ``hpo``) shown, not judged.
#
# Readings fixed here (before any transfer folder existed):
#   * the SFAN comparison rows are taken from the step-12 record, not re-read ("nothing of step 12 is
#     re-read"): ``reports/step12_tables.json`` (per-seed values; the generator of ``step12_tables.md``), each cell
#     checked against the markdown table's text (``sfan_md_check``) before the first read; the SFAN parameter counts
#     from the same JSON's timing rows;
#   * every model row's metrics come from its own run folder (``preds.npz`` through ``transfer.load_run`` /
#     ``published_rows``, ts 1 s: the float32 storage the step-12 SFAN rows were computed from), checked against the
#     run's metrics.json written at training time in float64 (pooled MAE / MSE, max L-inf; 1e-4 absolute + 1e-5
#     relative, the float32 storage): a mismatch refuses the read;
#   * training rows per set = every row of the fold's training sessions in the processed arrays
#     (``data/processed/<dataset>/profiles.npz`` lengths of the ``splits.json`` train ids);
#   * a class is read whole (all its rows of the dataset: both versions on RWTH); ``lstm`` therefore waits for its tuned
#     rows (``lstm_hpo_best.yaml`` written by the PC chain), as the specification says; ``ewma_tcn`` on RWTH is not applicable.
TRANSFER_PLAN: str = ("§37.5 (the retrained baselines of §37.2 on the step-12 transfer datasets, under the step-12 "
                      "contracts; verdicts by §34 against the step-12 SFAN rows)")
TRANSFER_OUT_STEM: str = "step17_transfer_baselines"
TRANSFER_SCHEMA_VERSION: int = 1
TRANSFER_DATASETS: tuple[str, ...] = ("rwth", "hust")
TRANSFER_CLASSES: tuple[str, ...] = CLASSES
TRANSFER_TAGS: dict[str, tuple[str, ...]] = {"rwth": ("rwthA", "rwthS1"), "hust": ("hust4",)}
TRANSFER_TEST: dict[str, tuple[int, ...]] = {"rwth": (32, 34), "hust": (6, 15)}
TRANSFER_SFAN_VARIANT: dict[str, str] = {"rwthA": "v3d-rwth-A", "rwthS1": "v3d-rwth-S1", "hust4": "v3d-hust4"}
#: step-12 init of each comparator (``oracle`` = the lsq rule at t = 0) and its table label
TRANSFER_SFAN_INITS: dict[str, tuple[str, str]] = {"lsq": ("oracle", "lsq t=0"), "cold": ("cold", "cold")}
TRANSFER_COMPARATOR: dict[str, str] = {"oracle": "lsq", "cold": "cold"}
TRANSFER_NOT_APPLICABLE: dict[str, dict[str, str]] = {
    "rwth": {"ewma_tcn": "not applicable: RWTH logs no voltages, so the 12 TPEL inputs of the EWMA-TCN do not exist "
                         "(plan §37.5)"}}
#: (key, text) of the metrics per dataset; the primary pair and the secondary pair (HUST) of the §34 verdicts
TRANSFER_KEYS: dict[str, tuple[str, ...]] = {
    "rwth": ("rotor_mae", "rotor_rmse", "rotor_linf", "rotor_mse", "stator_mae", "stator_linf"),
    "hust": ("rotor_mse", "rotor_linf", "node_mean_mse", "node_max_linf", "rotor_mae")}
TRANSFER_PRIMARY: dict[str, tuple[str, ...]] = {"rwth": ("rotor_mae", "rotor_linf"), "hust": ("rotor_mse", "rotor_linf")}
TRANSFER_SECONDARY: dict[str, tuple[str, ...]] = {"rwth": (), "hust": ("node_mean_mse", "node_max_linf")}
TRANSFER_KEY_TEXT: dict[str, str] = {
    "rotor_mae": "rotor MAE [K]", "rotor_rmse": "rotor RMSE [K]", "rotor_linf": "rotor L∞ [K]",
    "rotor_mse": "rotor MSE [K²]", "stator_mae": "stator MAE [K]", "stator_linf": "stator L∞ [K]",
    "node_mean_mse": "4-node mean MSE [K²]", "node_max_linf": "4-node max L∞ [K]"}
TRANSFER_RECIPE_FILES: dict[tuple[str, str], str] = {**RECIPE_FILES, ("ewma_tcn", "tpel"): "ewma_tcn_baseline.yaml"}
#: the recipe keys a transfer folder's spec must carry from its recipe file ("recipes transferred, not retuned")
_RECIPE_SPEC_KEYS: tuple[tuple[str, str], ...] = (
    ("lr", "lr"), ("weight_decay", "weight_decay"), ("epochs", "epochs"), ("eval_every", "eval_every"),
    ("patience", "patience"), ("min_epochs", "min_epochs"), ("grad_clip", "grad_clip"))
TRANSFER_RULE_TEXT: str = (
    "§34 larger-sd rule: a row is called better / worse than its SFAN comparator only when the three-seed means differ "
    "by more than the larger of the two seed sds (ddof 0); otherwise indistinguishable; n/a when a value is not "
    "finite; better = lower error than SFAN. Oracle-class rows (GRU / LSTM oracle, tcn-oracle: the measured outputs at "
    "t = 0, the step-12 lsq information set) against SFAN v3d lsq t=0; cold-class rows (GRU / LSTM cold, tcn-cold, "
    "EWMA-TCN, RF, HGB) against SFAN v3d cold; RWTH version A rows against SFAN v3d-rwth-A, version S1 rows against SFAN "
    "v3d-rwth-S1, HUST rows against SFAN v3d-hust4. Signals: RWTH rotor MAE and L∞ over {32, 34} concatenated; HUST "
    "rotor MSE and L∞ over {6, 15} concatenated (primary), the four-node mean MSE and max L∞ of hust4 (secondary).")
TRANSFER_DECISION_TEXT: str = (
    "Nothing adopted (plan §37.5 \"Decision\"): the rows go into the retrained-baselines record (REPORT §5.8 and §9.3; "
    "the paper: a second block of the retrained-baselines table or a table of its own beside `tab:transfer`); the "
    "step-12 SFAN rows and the published numbers are not re-read and not moved, and no retrained row is placed beside "
    "a published number (the 37.2 rule).")
TRANSFER_CAVEATS: tuple[str, ...] = (
    "the recipes were tuned on Paderborn and are transferred, not retuned (every tuned row: the GRU's §36.18 winner, "
    "the HGB grid winner of 37.2 D; the RF winner is its fixed recipe); no search ran on these datasets",
    "RWTH's test cycles 32 and 34 are inferred, not named by the paper (step 12 §0.2)",
    "the HUST LSTM published row (Liu 2024) is on the authors' own test cycle, not on sessions 6 + 15 (step 12 §0.11); "
    "it is not a comparator here",
    "the small sets show the recurrent models' overfitting (a few training rows per parameter, and the rows are strongly "
    "autocorrelated: the independent unit is the cycle / session, 35 on RWTH, 12 on HUST), which is part of what the "
    "comparison measures",
    "the EWMA spans (840, 1320, 3360, 6360 samples) and the EWMA-TCN window (32 samples) are unchanged in samples: at "
    "Ts = 1 s they span twice the time of the 2-Hz Paderborn set (plan §37.5: \"the EWMA spans unchanged\")",
    "the S1 oracle start map and the S1 tcn-oracle see phi(0), which includes the measured winding temperature at t = 0",
)


@dataclass(frozen=True)
class TransferRowSpec:
    """One row of a transfer table: class, variant, start (the init slot) and the transfer set's tag."""

    cls: str
    variant: str
    start: str
    tag: str
    label: str

    @property
    def key(self) -> str:
        return f"{self.tag}/{self.cls}/{self.variant}/{self.start}"

    @property
    def start_class(self) -> str:
        return "oracle" if self.start == "oracle" else "cold"

    @property
    def comparator(self) -> str:
        return TRANSFER_COMPARATOR[self.start_class]

    def run(self, seed: int) -> str:
        """The run folder of ``seed`` (the producers' own name functions)."""
        from thermal.train.gru_runner import TRANSFER_SETS

        if self.cls in ("gru", "lstm", "tcn"):
            return gru_run_name(self.tag, self.start, seed, TRANSFER_SETS[self.tag].dg, arch=self.cls,
                                variant=self.variant)
        if self.cls == "ewma_tcn":
            from thermal.train.anchors import transfer_ewma_tcn_name

            return transfer_ewma_tcn_name({"model": "ewma_tcn", "variant": self.variant, "init": self.start}, self.tag,
                                          seed)
        if self.cls in SB.MODELS:
            return SB.transfer_run_name(self.cls, self.variant, self.tag, seed)
        raise ValueError(f"unknown model class {self.cls!r}")

    def runs(self, seeds: Sequence[int] = SEEDS) -> list[str]:
        return [self.run(s) for s in seeds]


def transfer_rows(dataset: str) -> list[TransferRowSpec]:
    """The rows of a dataset in table order (GRU / LSTM / TCN on every version; the trees on RWTH A and
    hust4; the EWMA-TCN on hust4 only)."""
    if dataset not in TRANSFER_DATASETS:
        raise ValueError(f"unknown transfer dataset {dataset!r} ({TRANSFER_DATASETS})")
    out: list[TransferRowSpec] = []
    for tag in TRANSFER_TAGS[dataset]:
        v = {"rwthA": "RWTH A", "rwthS1": "RWTH S1", "hust4": "HUST hust4"}[tag]
        out += [TransferRowSpec("gru", "ref", "oracle", tag, f"GRU (fixed recipe), oracle start [{v}]"),
                TransferRowSpec("gru", "ref", "cold", tag, f"GRU (fixed recipe), cold start [{v}]"),
                TransferRowSpec("gru", "hpobest", "oracle", tag, f"GRU (Paderborn-tuned), oracle start [{v}]"),
                TransferRowSpec("gru", "hpobest", "cold", tag, f"GRU (Paderborn-tuned), cold start [{v}]"),
                TransferRowSpec("lstm", "ref", "oracle", tag, f"LSTM (fixed recipe), oracle start [{v}]"),
                TransferRowSpec("lstm", "ref", "cold", tag, f"LSTM (fixed recipe), cold start [{v}]"),
                TransferRowSpec("lstm", "hpobest", "oracle", tag, f"LSTM (Paderborn-tuned), oracle start [{v}]"),
                TransferRowSpec("lstm", "hpobest", "cold", tag, f"LSTM (Paderborn-tuned), cold start [{v}]"),
                TransferRowSpec("tcn", "oracle", "oracle", tag, f"TCN raw input, tcn-oracle [{v}]"),
                TransferRowSpec("tcn", "cold", "cold", tag, f"TCN raw input, tcn-cold [{v}]")]
        if tag == "hust4":
            out.append(TransferRowSpec("ewma_tcn", "tpel", "cold", tag, f"EWMA-TCN (step-1 recipe) [{v}]"))
        if tag in SB.TRANSFER_TAGS:
            out += [TransferRowSpec("rf", "ref", "cold", tag, f"random forest (fixed recipe) [{v}]"),
                    TransferRowSpec("rf", "tuned", "cold", tag, f"random forest (Paderborn-tuned = fixed) [{v}]"),
                    TransferRowSpec("hgb", "ref", "cold", tag, f"HGB (fixed recipe) [{v}]"),
                    TransferRowSpec("hgb", "tuned", "cold", tag, f"HGB (Paderborn-tuned, 63 / 0.03) [{v}]")]
    return out


def transfer_check_classes(dataset: str, classes: Iterable[str] | None) -> list[str]:
    """The applicable classes of ``dataset`` in ``TRANSFER_CLASSES`` order (None = all applicable); unknown or not
    applicable names raise ``ValueError``."""
    na = TRANSFER_NOT_APPLICABLE.get(dataset, {})
    if classes is None:
        return [c for c in TRANSFER_CLASSES if c not in na]
    cl = list(dict.fromkeys(classes))
    bad = [c for c in cl if c not in TRANSFER_CLASSES]
    if bad:
        raise ValueError(f"unknown model class(es) {bad} (expected some of {TRANSFER_CLASSES})")
    nab = [c for c in cl if c in na]
    if nab:
        raise ValueError(f"{nab} on {dataset}: {'; '.join(na[c] for c in nab)}")
    return [c for c in TRANSFER_CLASSES if c in cl]


def transfer_rows_of(dataset: str, classes: Iterable[str]) -> list[TransferRowSpec]:
    cl = set(classes)
    return [r for r in transfer_rows(dataset) if r.cls in cl]


def transfer_train_rows(dataset: str, processed_dir: Path | str | None = None) -> dict[str, Any]:
    """Training rows of the set's fold: every row of its training sessions in the processed arrays (``splits.json``
    train ids, ``profiles.npz`` lengths)."""
    from thermal.data import external
    from thermal.train.gru_runner import TRANSFER_SETS

    t = TRANSFER_SETS[TRANSFER_TAGS[dataset][0]]
    folds = external.load_folds(dataset, processed_dir)
    fold = folds[t.fold]
    prof = external.load_profiles(dataset, processed_dir)
    rows = int(sum(int(prof[p].shape[0]) for p in fold.train))
    return {"fold": t.fold, "rows": rows, "sessions": len(fold.train), "hours": rows * t.ts_s / 3600.0,
            "train_ids": [int(p) for p in fold.train], "val_ids": [int(p) for p in fold.val],
            "test_ids": [int(p) for p in fold.test], "hpo_ids": [int(p) for p in fold.hpo],
            "source": f"data/processed/{dataset}/splits.json (fold {t.fold}) + profiles.npz lengths"}


# ---- the SFAN comparison rows (the step-12 record) ---------------------------------------------
def _md_section_rows(md: str, heading_prefix: str) -> list[list[str]]:
    """Table rows (cells stripped) of the first markdown section whose heading starts with ``heading_prefix``."""
    lines = md.splitlines()
    out: list[list[str]] = []
    inside = False
    for ln in lines:
        if ln.startswith("### "):
            if inside:
                break
            inside = ln.startswith(heading_prefix)
            continue
        if inside and ln.startswith("|") and not ln.startswith("| ---"):
            out.append([c.strip() for c in ln.strip().strip("|").split("|")])
    return out


def transfer_sfan(dataset: str, tables_json: Path | str, tables_md: Path | str) -> dict[str, Any]:
    """{tag: {comparator: {"label", "init", "seeds", "values": {key: [3 seeds]}, "mean_sd": {key: [mean, sd]},
    "n_params"}}} of the step-12 SFAN rows from ``step12_tables.json``, every cell checked against
    ``step12_tables.md`` (``ValueError`` on any difference)."""
    from thermal.train.transfer_report import _ms as step12_cell

    doc = json.loads(Path(tables_json).read_text(encoding="utf-8"))
    md = Path(tables_md).read_text(encoding="utf-8")
    timing = {r["name"]: r for r in doc.get("timing", {}).get("rows", [])}
    out: dict[str, Any] = {}
    problems: list[str] = []
    if dataset == "rwth":
        rows = doc["rwth_paper"]["rows"]
        md_rows = _md_section_rows(md, "### RWTH, fold `paper` (")
    else:
        rows = doc["hust_released"]["rows"]
        md_rows = _md_section_rows(md, "### HUST, fold `released` (test 6 + 15 concatenated)")
    for tag in TRANSFER_TAGS[dataset]:
        variant = TRANSFER_SFAN_VARIANT[tag]
        out[tag] = {}
        for comp, (init, init_label) in TRANSFER_SFAN_INITS.items():
            hits = [r for r in rows if r.get("variant") == variant and r.get("init") == init
                    and str(r.get("model", "")).startswith("SFAN")]
            if len(hits) != 1:
                problems.append(f"{tag} {comp}: {len(hits)} rows of SFAN {variant} / {init} in the step-12 JSON")
                continue
            r = hits[0]
            if dataset == "rwth":
                vals = {"rotor_mae": r["rotor"]["mae"]["values"], "rotor_rmse": r["rotor"]["rmse"]["values"],
                        "rotor_linf": r["rotor"]["linf"]["values"], "rotor_mse": r["rotor"]["mse"]["values"],
                        "stator_mae": r["stator"]["mae"]["values"], "stator_linf": r["stator"]["linf"]["values"]}
                cells = {"rotor_mae": 3, "rotor_rmse": 4, "rotor_linf": 5, "rotor_mse": 10}
            else:
                nodes = r["nodes"]
                vals = {"rotor_mse": nodes["rotor"]["mse"]["values"], "rotor_linf": nodes["rotor"]["linf"]["values"],
                        "rotor_mae": nodes["rotor"]["mae"]["values"],
                        "node_mean_mse": r["node_mean_mse"]["values"], "node_max_linf": r["node_max_linf"]["values"]}
                for n in nodes:
                    vals[f"{n}_mse"] = nodes[n]["mse"]["values"]
                    vals[f"{n}_linf"] = nodes[n]["linf"]["values"]
                cells = {}
            seeds = [int(s) for s in r.get("seeds", [])]
            if seeds != list(SEEDS) or any(len(v) != len(SEEDS) for v in vals.values()):
                problems.append(f"{tag} {comp}: seeds {seeds} / value counts {[len(v) for v in vals.values()]}")
            mrow = [m for m in md_rows if len(m) > 2 and m[0] == r["model"] and m[1] == init_label]
            if len(mrow) != 1:
                problems.append(f"{tag} {comp}: {len(mrow)} markdown rows '{r['model']} | {init_label}'")
            else:
                m = mrow[0]
                if dataset == "rwth":
                    for k, j in cells.items():
                        if m[j] != step12_cell(vals[k]):
                            problems.append(f"{tag} {comp} {k}: markdown {m[j]!r}, JSON {step12_cell(vals[k])!r}")
                    st = f"{step12_cell(vals['stator_mae'])} / {step12_cell(vals['stator_linf'])}"
                    if m[11] != st:
                        problems.append(f"{tag} {comp} stator: markdown {m[11]!r}, JSON {st!r}")
                else:
                    rot = f"{step12_cell(vals['rotor_mse'])} / {step12_cell(vals['rotor_linf'])}"
                    nm = (f"{step12_cell(vals['node_mean_mse'])} / {step12_cell(vals['node_max_linf'])} "
                          f"({len(r.get('targets') or nodes)})")
                    if m[3] != rot:
                        problems.append(f"{tag} {comp} rotor: markdown {m[3]!r}, JSON {rot!r}")
                    if m[6] != nm:
                        problems.append(f"{tag} {comp} node mean: markdown {m[6]!r}, JSON {nm!r}")
            names = [f"sfan__{variant}__{TRANSFER_SETS_FOLD[dataset]}__oracle__dg-slew2__s{s}" for s in SEEDS]
            npar = {timing[n]["n_params"] for n in names if n in timing}
            out[tag][comp] = {"label": f"SFAN {variant} ({init_label}; step 12)", "model": r["model"], "init": init,
                              "init_label": init_label, "seeds": seeds,
                              "values": {k: [float(x) for x in v] for k, v in vals.items()},
                              "mean_sd": {k: list(P.mean_sd(v)) for k, v in vals.items()},
                              "n_params": next(iter(npar)) if len(npar) == 1 else None,
                              "source": "reports/step12_tables.json (checked against reports/step12_tables.md)"}
    if problems:
        raise ValueError("the step-12 SFAN rows disagree with their markdown table:\n  " + "\n  ".join(problems))
    return out


TRANSFER_SETS_FOLD: dict[str, str] = {"rwth": "paper", "hust": "released"}


# ---- completeness and specs (done.json, config.yaml; never metrics.json / preds.npz) ------------
def transfer_completeness(dataset: str, runs_root: Path | str, classes: Iterable[str] | None = None,
                          configs_dir: Path | str | None = None, tables_json: Path | str | None = None,
                          tables_md: Path | str | None = None, grid_json: Path | str | None = None
                          ) -> dict[str, Any]:
    """{"classes": {class: [problems]}, "files": [problems], "n_folders": {class: n}}: every reason the read cannot
    start (folder, finished and not failed done.json listing it, the four run files; the recipe files; the step-12
    tables; the trees' grid JSON). Opens nothing but done.json (status)."""
    cl = transfer_check_classes(dataset, classes)
    cdir = Path(configs_dir) if configs_dir is not None else REPO / "configs" / "model"
    root = Path(runs_root)
    out: dict[str, Any] = {"classes": {}, "files": [], "n_folders": {}}
    for c in cl:
        probs: list[str] = []
        n = 0
        for (cc, v), f in TRANSFER_RECIPE_FILES.items():
            if cc == c and not (cdir / f).exists():
                probs.append(f"{cdir / f}: missing (the recipe of {c} {v}" +
                             (", written by the Paderborn search's selection (the PC chain)" if v == "hpobest" else "")
                             + ")")
        if c in SB.MODELS:
            gj = Path(grid_json) if grid_json is not None else REPO / "reports" / "runs" / "_matrix" / \
                "step17_static_grid.json"
            if not gj.exists():
                probs.append(f"{gj}: missing (the Paderborn grid winners of the tuned trees)")
        for r in transfer_rows_of(dataset, [c]):
            for name in r.runs():
                n += 1
                probs += folder_problems(root, name, r.start)
        out["classes"][c] = probs
        out["n_folders"][c] = n
    for p in (tables_json or REPO / "reports" / "step12_tables.json", tables_md or REPO / "reports" /
              "step12_tables.md"):
        if not Path(p).exists():
            out["files"].append(f"{p}: missing (the step-12 SFAN rows)")
    return out


def transfer_problems_of(comp: Mapping[str, Any]) -> list[str]:
    return [p for c in comp["classes"].values() for p in c] + list(comp["files"])


def _transfer_expected(r: TransferRowSpec, cdir: Path) -> dict[str, Any]:
    """Expected counts of a GRU / LSTM / TCN / EWMA-TCN row (recipe width; the formulas at the set's widths)."""
    from thermal.train.gru_runner import TRANSFER_SETS, GRUSpec, transfer_param_counts

    if r.cls == "ewma_tcn":
        return {"unit": "parameters", "width": None, "base": EWMA_TCN_PARAMS, "start_map": 0,
                "effective": EWMA_TCN_PARAMS, "source": "configs/model/ewma_tcn_baseline.yaml (7,924; no start map)"}
    cfg = _load_yaml(cdir / TRANSFER_RECIPE_FILES[(r.cls, r.variant)])
    if cfg.get("model") != r.cls or cfg.get("variant") != r.variant:
        raise ValueError(f"{TRANSFER_RECIPE_FILES[(r.cls, r.variant)]}: model / variant {cfg.get('model')!r} / "
                         f"{cfg.get('variant')!r}, expected {r.cls!r} / {r.variant!r}")
    t = TRANSFER_SETS[r.tag]
    width = int(cfg["channels"]) if r.cls == "tcn" else int(cfg["hidden"])
    spec = GRUSpec(arch=r.cls, init=r.start, variant=r.variant, hidden=width, dataset=t.dataset, version=t.version,
                   fold=t.fold, input_names=t.input_names)
    pc = transfer_param_counts(spec)
    return {"unit": "parameters", "width": width, "base": pc["base"], "start_map": pc["start_map"],
            "effective": pc["effective"], "n_inputs": pc["n_inputs"], "n_outputs": pc["n_outputs"],
            "source": f"configs/model/{TRANSFER_RECIPE_FILES[(r.cls, r.variant)]} (width) + the formulas at the "
                      "set's input width and output count", "recipe": cfg}


def _transfer_check_config(cfg: Mapping[str, Any], r: TransferRowSpec, seed: int, exp: Mapping[str, Any] | None,
                           grid_params: Mapping[str, Any] | None) -> list[str]:
    from thermal.train.gru_runner import TRANSFER_SETS

    t = TRANSFER_SETS[r.tag]
    bad: list[str] = []
    sp = cfg.get("spec") or {}

    def want(where: Mapping[str, Any], key: str, value: Any, label: str | None = None) -> None:
        got = where.get(key)
        ok = _close(got, value) if isinstance(value, float) else got == value
        if not ok:
            bad.append(f"{label or key} {got!r} (expected {value!r})")

    for k, v in (("dataset", t.dataset), ("version", t.version), ("fold", t.fold), ("seed", seed), ("init", r.start),
                 ("variant", r.variant)):
        want(sp, k, v)
    dg = t.dg
    if r.cls in ("gru", "lstm", "tcn"):
        want(sp, "arch", r.cls)
        want(sp, "hidden", exp["width"] if exp else None, "hidden (width)")
        want(sp, "deglitch", dg.mode)
        want(sp, "deglitch_max_step_k", float(dg.max_step_k))
        want(sp, "config_path", f"configs/model/{TRANSFER_RECIPE_FILES[(r.cls, r.variant)]}")
        if list(sp.get("input_names") or []) != list(t.input_names):
            bad.append(f"input_names {sp.get('input_names')!r} (expected {list(t.input_names)!r})")
        rec = (exp or {}).get("recipe") or {}
        tr = rec.get("train") or {}
        for sk, rk in _RECIPE_SPEC_KEYS:
            if rk in tr:
                want(sp, sk, float(tr[rk]) if isinstance(tr[rk], float) else tr[rk], f"{sk} (recipe)")
        if r.cls != "tcn":
            want(sp, "tbptt", int(rec.get("tbptt", 512)), "tbptt (recipe)")
        want(sp, "batch_size", int(rec.get("batch_sessions", 8)), "batch_size (recipe)")
        mc = cfg.get("model_config")                     # the recipe file as the CLI read it (None in library calls)
        if mc is not None and (mc.get("model"), mc.get("variant")) != (r.cls, r.variant):
            bad.append(f"model_config model / variant {mc.get('model')!r} / {mc.get('variant')!r}")
    elif r.cls == "ewma_tcn":
        want(sp, "arch", "ewma_tcn")
        want(sp, "transfer", r.tag)
        d = cfg.get("deglitch") or {}
        want(d, "mode", dg.mode, "deglitch mode")
        want(d, "max_step_k", float(dg.max_step_k), "deglitch max_step_k")
        y = _load_yaml(REPO / "configs" / "model" / "ewma_tcn_baseline.yaml")
        m = dict(cfg.get("model") or {})
        for k in ("window", "stride", "batch_size", "model_kwargs", "variant"):
            if m.get(k) != y.get(k):
                bad.append(f"model {k} {m.get(k)!r} (the step-1 YAML {y.get(k)!r})")
        mt, yt = dict(m.get("train") or {}), dict(y.get("train") or {})
        for k in ("epochs", "optimizer", "lr", "schedule", "patience", "score_metric", "eval_every"):
            if mt.get(k) != yt.get(k):
                bad.append(f"train {k} {mt.get(k)!r} (the step-1 YAML {yt.get(k)!r})")
    else:
        want(sp, "model", r.cls)
        want(sp, "transfer", r.tag)
        want(sp, "deglitch", dg.mode)
        want(sp, "deglitch_max_step_k", float(dg.max_step_k))
        want(sp, "row_step", SB.TRANSFER_ROW_STEP)
        exp_p = SB.REF_PARAMS[r.cls] if r.variant == "ref" else grid_params
        if exp_p is None or not _same_params(sp.get("params") or {}, exp_p):
            bad.append(f"params {sp.get('params')!r} (expected {exp_p!r})")
    return bad


def transfer_spec_checks(dataset: str, runs_root: Path | str, classes: Iterable[str] | None = None,
                         configs_dir: Path | str | None = None, grid_json: Path | str | None = None
                         ) -> dict[str, Any]:
    """Expected counts per row, the trees' sizes per folder and every spec problem, from the recipe files, each
    folder's config.yaml and the trees' done.json. Call after ``transfer_completeness``; opens no metrics.json."""
    cl = transfer_check_classes(dataset, classes)
    cdir = Path(configs_dir) if configs_dir is not None else REPO / "configs" / "model"
    gj = Path(grid_json) if grid_json is not None else REPO / "reports" / "runs" / "_matrix" / "step17_static_grid.json"
    root = Path(runs_root)
    problems: list[str] = []
    expected: dict[str, Any] = {}
    tree_sizes: dict[str, Any] = {}
    for r in transfer_rows_of(dataset, cl):
        exp: dict[str, Any] | None = None
        grid_params = None
        if r.cls in SB.MODELS:
            exp = {"unit": "leaves", "source": "each run's done.json / metrics.json (n_params = leaves)"}
            if r.variant == "tuned":
                try:
                    grid_params = SB.tuned_params(gj, r.cls)
                except (OSError, ValueError, KeyError) as e:
                    problems.append(f"{r.key}: grid JSON {gj.name}: {e}")
                exp["hyperparameters"] = grid_params
            else:
                exp["hyperparameters"] = dict(SB.REF_PARAMS[r.cls])
        else:
            try:
                exp = _transfer_expected(r, cdir)
            except (OSError, ValueError, KeyError, TypeError) as e:
                problems.append(f"{r.key}: recipe file: {e}")
        if exp is not None:
            expected[r.key] = {k: v for k, v in exp.items() if k != "recipe"}
        for seed, name in zip(SEEDS, r.runs()):
            d = root / name
            try:
                cfg = _load_yaml(d / "config.yaml")
            except (OSError, yaml.YAMLError) as e:
                problems.append(f"{name}: config.yaml unreadable ({e})")
                continue
            problems += [f"{name}: config.yaml: {b}" for b in _transfer_check_config(cfg, r, seed, exp, grid_params)]
            if r.cls in SB.MODELS:
                try:
                    done = json.loads((d / "done.json").read_text(encoding="utf-8"))
                except (OSError, ValueError) as e:
                    problems.append(f"{name}: done.json unreadable ({e})")
                    continue
                size = _tree_size(done)
                if size is None:
                    problems.append(f"{name}: done.json carries no leaves / serialized bytes")
                else:
                    tree_sizes[name] = size
    return {"expected": expected, "tree_sizes": tree_sizes, "problems": list(dict.fromkeys(problems))}


# ---- the read --------------------------------------------------------------------------------
def transfer_run_values(run_dir: Path | str, dataset: str) -> dict[str, Any]:
    """One folder's step-12 comparison metrics (``transfer.published_rows`` on the test split, and on ``hpo`` for HUST)
    with the cross-check against its metrics.json (``RuntimeError`` on a mismatch); no prediction is printed."""
    from thermal.train.transfer import load_run, published_rows

    run = load_run(run_dir)
    m = run["metrics"]
    ts = float(m.get("ts_s", 1.0))
    pr = published_rows(run, "test", ts)
    tg = pr.get("targets") or {}
    if [int(p) for p in pr.get("profiles", [])] != list(TRANSFER_TEST[dataset]):
        raise RuntimeError(f"{Path(run_dir).name}: test profiles {pr.get('profiles')}, expected "
                           f"{list(TRANSFER_TEST[dataset])}")
    bad = []
    for t, v in tg.items():
        c = v["concat"]
        agg = (m.get("splits") or {}).get("test", {}).get(t) or {}
        ref = {"mae": (agg.get("pooled") or {}).get("mae"), "mse": (agg.get("pooled") or {}).get("mse"),
               "linf": ((agg.get("metrics") or {}).get("linf") or {}).get("max")}
        for k, x in ref.items():
            # preds.npz holds float32 (the step-12 SFAN rows were computed from the same float32 storage)
            if x is None or not math.isclose(float(c[k]), float(x), rel_tol=1e-5, abs_tol=1e-4):
                bad.append(f"{t} {k}: preds {c[k]!r}, metrics.json {x!r}")
    if bad:
        raise RuntimeError(f"{Path(run_dir).name}: the step-12 metrics differ from metrics.json: " + "; ".join(bad))
    out: dict[str, Any] = {"targets": list(tg)}
    rot = tg["rotor"]["concat"]
    out.update({"rotor_mae": rot["mae"], "rotor_rmse": rot["rmse"], "rotor_linf": rot["linf"], "rotor_mse": rot["mse"],
                "rotor_bias": rot["bias"], "rotor_linf_robust_after_burn_in": rot["linf_robust_after_burn_in"]})
    out["per_cycle"] = {p: {k: tg["rotor"]["per_profile"][p][k] for k in ("mae", "linf", "bias")}
                        for p in tg["rotor"]["per_profile"]}
    if dataset == "rwth":
        st = tg["stator"]["concat"]
        out.update({"stator_mae": st["mae"], "stator_linf": st["linf"]})
    else:
        out.update({"node_mean_mse": pr["node_mean_mse"], "node_max_linf": pr["node_max_linf"]})
        for t, v in tg.items():
            out[f"{t}_mse"] = v["concat"]["mse"]
            out[f"{t}_linf"] = v["concat"]["linf"]
        hp = published_rows(run, "hpo", ts)
        if hp:
            hr = hp["targets"]["rotor"]["concat"]
            out["hpo"] = {"profiles": [int(p) for p in hp["profiles"]], "rotor_mse": hr["mse"], "rotor_mae": hr["mae"],
                          "rotor_linf": hr["linf"], "node_mean_mse": hp["node_mean_mse"],
                          "node_max_linf": hp["node_max_linf"]}
    return out


def _transfer_facts(run_dir: Path) -> dict[str, Any]:
    m = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    keys = FACT_KEYS + ("dataset", "version", "transfer", "outputs", "ts_s")
    return {k: m[k] for k in keys if k in m}


def _transfer_post_checks(r: TransferRowSpec, names: Sequence[str], facts: Sequence[Mapping[str, Any]],
                          exp: Mapping[str, Any] | None, sizes: Mapping[str, Mapping[str, Any]]) -> list[str]:
    from thermal.train.gru_runner import TRANSFER_SETS

    t = TRANSFER_SETS[r.tag]
    bad: list[str] = []
    for seed, name, f in zip(SEEDS, names, facts):
        for k, v in (("init", r.start), ("fold", t.fold), ("seed", seed), ("dataset", t.dataset), ("transfer", r.tag)):
            if f.get(k) != v:
                bad.append(f"{name}: metrics.json {k} {f.get(k)!r} (expected {v!r})")
        if list(f.get("outputs") or []) != list(t.outputs):
            bad.append(f"{name}: metrics.json outputs {f.get('outputs')!r} (expected {list(t.outputs)!r})")
        if r.cls in SB.MODELS:
            size = sizes.get(name) or {}
            if f.get("n_params") != size.get("leaves") or f.get("serialized_bytes") != size.get("serialized_bytes"):
                bad.append(f"{name}: metrics.json leaves / bytes {f.get('n_params')!r} / {f.get('serialized_bytes')!r}, "
                           f"done.json {size.get('leaves')!r} / {size.get('serialized_bytes')!r}")
        elif exp is not None:
            h0 = f.get("n_params_h0_map", 0) or 0
            if f.get("n_params") != exp["base"] or int(h0) != exp["start_map"]:
                bad.append(f"{name}: metrics.json n_params {f.get('n_params')!r} + start map {h0!r}, expected "
                           f"{exp['base']} + {exp['start_map']}")
    return bad


def transfer_read_rows(dataset: str, runs_root: Path | str, classes: Iterable[str], sfan: Mapping[str, Any],
                       spec: Mapping[str, Any], train: Mapping[str, Any]) -> dict[str, Any]:
    """The rows of ``classes`` (per class, row key): per-seed values, seed mean ± sd, verdicts; ``RuntimeError``
    (nothing returned) when an opened run disagrees with its row."""
    root = Path(runs_root)
    out: dict[str, Any] = {}
    problems: list[str] = []
    keys = TRANSFER_KEYS[dataset]
    judged = TRANSFER_PRIMARY[dataset] + TRANSFER_SECONDARY[dataset]
    for c in transfer_check_classes(dataset, classes):
        rows: dict[str, Any] = {}
        for r in transfer_rows_of(dataset, [c]):
            exp = spec["expected"].get(r.key)
            names = r.runs()
            facts = [_transfer_facts(root / n) for n in names]
            problems += _transfer_post_checks(r, names, facts, exp, spec["tree_sizes"])
            try:
                vals = [transfer_run_values(root / n, dataset) for n in names]
            except RuntimeError as e:
                problems.append(str(e))
                continue
            if r.cls in SB.MODELS:
                leaves = [int(spec["tree_sizes"][n]["leaves"]) for n in names]
                nbytes = [int(spec["tree_sizes"][n]["serialized_bytes"]) for n in names]
                lv = _ms(leaves)
                params = {"unit": "leaves", "per_seed": leaves, "mean": lv["mean"], "sd": lv["sd"],
                          "effective": lv["mean"], "serialized_bytes": _ms(nbytes),
                          "hyperparameters": (exp or {}).get("hyperparameters")}
            else:
                params = dict(exp)
            all_keys = list(keys) + [k for k in vals[0] if k.endswith(("_mse", "_linf")) and k not in keys]
            per_seed = [{"seed": s, "run": n, **{k: float(v[k]) for k in all_keys if k in v}}
                        for s, n, v in zip(SEEDS, names, vals)]
            summary = {k: _ms([float(v[k]) for v in vals]) for k in all_keys if all(k in v for v in vals)}
            sf = sfan[r.tag][r.comparator]
            verdicts = {k: P.compare([float(v[k]) for v in vals], sf["values"][k]) for k in judged}
            entry: dict[str, Any] = {
                "key": r.key, "class": r.cls, "variant": r.variant, "start": r.start, "start_class": r.start_class,
                "tag": r.tag, "label": r.label, "runs": names, "params": params, "train_rows": int(train["rows"]),
                "samples_per_param": int(train["rows"]) / float(params["effective"]), "per_seed": per_seed,
                "test": summary, "comparator": r.comparator, "verdicts": verdicts,
                "per_cycle": {p: {k: _ms([float(v["per_cycle"][p][k]) for v in vals]) for k in ("mae", "linf", "bias")}
                              for p in vals[0]["per_cycle"]},
                "facts": facts}
            if dataset == "hust" and all("hpo" in v for v in vals):
                entry["hpo"] = {"profiles": vals[0]["hpo"]["profiles"],
                                **{k: _ms([float(v["hpo"][k]) for v in vals]) for k in
                                   ("rotor_mse", "rotor_mae", "rotor_linf", "node_mean_mse", "node_max_linf")}}
            rows[r.key] = entry
        out[c] = {"rows": rows}
    if problems:
        raise RuntimeError("read refused (the opened runs disagree with their rows; nothing written):\n  "
                           + "\n  ".join(dict.fromkeys(problems)))
    return out


def transfer_new_doc() -> dict[str, Any]:
    return {"plan": TRANSFER_PLAN, "script": SCRIPT, "schema_version": TRANSFER_SCHEMA_VERSION, "seeds": list(SEEDS),
            "rule": TRANSFER_RULE_TEXT, "decision": TRANSFER_DECISION_TEXT, "caveats": list(TRANSFER_CAVEATS),
            "keys": {d: list(TRANSFER_KEYS[d]) for d in TRANSFER_DATASETS},
            "verdict_keys": {d: {"primary": list(TRANSFER_PRIMARY[d]), "secondary": list(TRANSFER_SECONDARY[d])}
                             for d in TRANSFER_DATASETS},
            "datasets": {}, "reads": []}


def transfer_read(dataset: str, runs_root: Path | str, classes: Iterable[str] | None,
                  prior: Mapping[str, Any] | None = None, configs_dir: Path | str | None = None,
                  grid_json: Path | str | None = None, tables_json: Path | str | None = None,
                  tables_md: Path | str | None = None, processed_dir: Path | str | None = None, command: str = "",
                  log: Callable[[str], Any] = print) -> dict[str, Any]:
    """One read of ``classes`` (None = every applicable class) of ``dataset``, merged into ``prior``. Refuses
    (``RuntimeError``; nothing opened beyond done.json / config.yaml) when a class of the dataset is already read,
    when anything is missing or a spec disagrees; returns the merged document in its JSON form."""
    cl = transfer_check_classes(dataset, classes)
    tj = Path(tables_json) if tables_json is not None else REPO / "reports" / "step12_tables.json"
    tm = Path(tables_md) if tables_md is not None else REPO / "reports" / "step12_tables.md"
    if prior is not None:
        done = [c for c in cl if c in ((prior.get("datasets") or {}).get(dataset) or {}).get("classes", {})]
        if done:
            raise RuntimeError(f"read refused: class(es) {done} of {dataset} already in the JSON (one read per model "
                               "class per dataset)")
    comp = transfer_completeness(dataset, runs_root, cl, configs_dir, tj, tm, grid_json)
    probs = transfer_problems_of(comp)
    if probs:
        raise RuntimeError(f"read of {dataset} {cl} refused (nothing was read):\n  " + "\n  ".join(probs))
    spec = transfer_spec_checks(dataset, runs_root, cl, configs_dir, grid_json)
    if spec["problems"]:
        raise RuntimeError(f"read of {dataset} {cl} refused at the spec checks (no metrics.json opened):\n  "
                           + "\n  ".join(spec["problems"]))
    try:
        sfan = plain(transfer_sfan(dataset, tj, tm))
    except ValueError as e:
        raise RuntimeError(str(e))
    train = plain(transfer_train_rows(dataset, processed_dir))
    t0 = time.perf_counter()
    doc = plain(prior) if prior is not None else plain(transfer_new_doc())
    D = doc["datasets"].setdefault(dataset, None)
    if D is None:
        D = doc["datasets"][dataset] = {"tags": list(TRANSFER_TAGS[dataset]), "test_sessions":
                                        list(TRANSFER_TEST[dataset]), "train": train, "sfan": sfan, "classes": {},
                                        "not_applicable": dict(TRANSFER_NOT_APPLICABLE.get(dataset, {})),
                                        "row_order": [r.key for r in transfer_rows(dataset)]}
        sfan_note = "first read"
    else:
        if D.get("sfan") != sfan:
            raise RuntimeError("read refused: the step-12 SFAN rows differ from the ones stored by the earlier read")
        if D.get("train") != train:
            raise RuntimeError("read refused: the training rows differ from the stored ones")
        sfan_note = "re-read, identical to the stored rows"
    rows = plain(transfer_read_rows(dataset, runs_root, cl, D["sfan"], spec, D["train"]))
    stamp = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    for c in cl:
        D["classes"][c] = {"time": stamp, "runs_root": _rel(runs_root), "command": command,
                           "row_keys": [r.key for r in transfer_rows_of(dataset, [c])], "rows": rows[c]["rows"]}
    D["pending"] = [c for c in TRANSFER_CLASSES if c not in D["classes"]
                    and c not in TRANSFER_NOT_APPLICABLE.get(dataset, {})]
    doc["reads"].append({"time": stamp, "dataset": dataset, "classes": cl, "sfan": sfan_note, "command": command,
                         "runtime_s": time.perf_counter() - t0})
    log(f"read {dataset} {cl}: {len(transfer_rows_of(dataset, cl))} rows x {len(SEEDS)} seeds "
        f"({time.perf_counter() - t0:.1f} s); SFAN rows: {sfan_note}")
    return doc


# ---- rendering ---------------------------------------------------------------------------------
def _t_rows(D: Mapping[str, Any], tag: str | None = None) -> list[dict[str, Any]]:
    out = []
    for key in D.get("row_order") or []:
        if tag is not None and not key.startswith(f"{tag}/"):
            continue
        c = key.split("/")[1]
        e = ((D.get("classes") or {}).get(c) or {}).get("rows", {}).get(key)
        if e is not None:
            out.append(e)
    return out


def _vshort(v: Mapping[str, Any] | None) -> str:
    return _short(v)


def transfer_render(doc: Mapping[str, Any]) -> str:
    """The markdown of the transfer read (both datasets, as far as read), from its JSON form."""
    doc = plain(doc)
    L_: list[str] = [
        "# Step 17, plan §37.5: the retrained baselines on the two transfer datasets, against SFAN v3d (step 12)", "",
        "The models of plan §37.2 retrained on the step-12 transfer sets under the unchanged step-12 contracts "
        "(`thermal.data.external`: Ts 1 s, the 2 K/step slew limiter, the φ sets and physical limits, the folds RWTH "
        "`paper` (test {32, 34}, val {25}, 35 training cycles) and HUST `released` (test {6, 15}, val {13}, held out "
        "{14}, 12 training sessions)), read once per model class per dataset by "
        f"`{SCRIPT} read --dataset <rwth|hust>`; metrics through `thermal.train.transfer.published_rows` (the code of "
        "`reports/step12_tables.json`), seed mean ± sd (ddof 0) over seeds 0–2. " + TRANSFER_DECISION_TEXT, "",
        f"**Verdict rule.** {TRANSFER_RULE_TEXT}", ""]
    for ds in TRANSFER_DATASETS:
        D = (doc.get("datasets") or {}).get(ds)
        title = {"rwth": "RWTH 48 V drive cycles, fold `paper`", "hust": "HUST 13-node IPMSM, fold `released`"}[ds]
        if D is None:
            L_ += [f"## {title}", "", "Not read yet.", ""]
            continue
        read_cls = [c for c in TRANSFER_CLASSES if c in D["classes"]]
        pend = D.get("pending") or []
        tr = D["train"]
        L_ += [f"## {title}", "",
               "Classes read: " + "; ".join(f"{CLASS_TEXT[c]} (`{c}`) {D['classes'][c]['time']}" for c in read_cls)
               + "." + (f" **Pending (not read yet): {', '.join(f'`{c}`' for c in pend)}.**" if pend else "")
               + "".join(f" {CLASS_TEXT[c]}: {t}." for c, t in (D.get("not_applicable") or {}).items()), "",
               f"Training rows: {_count(tr['rows'])} ({tr['sessions']} sessions, {fnum(tr['hours'], 1)} h at 1 s; "
               f"{tr['source']}).", ""]
        for tag in D["tags"]:
            sf = D["sfan"][tag]
            rows = _t_rows(D, tag)
            L_ += [f"### {tag}", ""]
            if ds == "rwth":
                hdr = ["model", "start class", "parameters", "samples / parameter", "rotor MAE [K]", "rotor RMSE [K]",
                       "rotor L∞ [K]", "MAE 32 / 34", "L∞ 32 / 34", "stator MAE / L∞", "verdict MAE / L∞"]
            else:
                hdr = ["model", "start class", "parameters", "samples / parameter", "rotor MSE [K²]", "rotor L∞ [K]",
                       "4-node mean MSE [K²]", "4-node max L∞ [K]", "held-out 14 rotor MSE / L∞",
                       "verdict rotor MSE / L∞", "verdict 4-node MSE / L∞"]
            body = []
            for comp, s in sf.items():
                ms = {k: {"mean": v[0], "sd": v[1]} for k, v in s["mean_sd"].items()}
                n = s.get("n_params")
                base = [s["label"], "SFAN comparator (" + ("oracle" if comp == "lsq" else "cold") + ")",
                        _count(n) if n else "–", fnum(tr["rows"] / float(n), 1) if n else "–"]
                if ds == "rwth":
                    body.append(base + [fms(ms["rotor_mae"]), fms(ms["rotor_rmse"]), fms(ms["rotor_linf"]), "–", "–",
                                        f"{fms(ms['stator_mae'])} / {fms(ms['stator_linf'])}", "–"])
                else:
                    body.append(base + [fms(ms["rotor_mse"]), fms(ms["rotor_linf"]), fms(ms["node_mean_mse"]),
                                        fms(ms["node_max_linf"]), "–", "–", "–"])
            for e in rows:
                s, v = e["test"], e["verdicts"]
                base = [e["label"], e["start_class"], params_text(e["params"]),
                        fnum(e["samples_per_param"], 1) + (" / leaf" if e["params"].get("unit") == "leaves" else "")]
                if ds == "rwth":
                    pc = e["per_cycle"]
                    body.append(base + [fms(s["rotor_mae"]), fms(s["rotor_rmse"]), fms(s["rotor_linf"]),
                                        " / ".join(fnum(pc[p]["mae"]["mean"]) for p in sorted(pc, key=int)),
                                        " / ".join(fnum(pc[p]["linf"]["mean"]) for p in sorted(pc, key=int)),
                                        f"{fms(s['stator_mae'])} / {fms(s['stator_linf'])}",
                                        f"{_vshort(v['rotor_mae'])} / {_vshort(v['rotor_linf'])} (vs {e['comparator']})"])
                else:
                    hp = e.get("hpo") or {}
                    body.append(base + [fms(s["rotor_mse"]), fms(s["rotor_linf"]), fms(s["node_mean_mse"]),
                                        fms(s["node_max_linf"]),
                                        f"{fms(hp.get('rotor_mse'))} / {fms(hp.get('rotor_linf'))}" if hp else "–",
                                        f"{_vshort(v['rotor_mse'])} / {_vshort(v['rotor_linf'])} (vs {e['comparator']})",
                                        f"{_vshort(v['node_mean_mse'])} / {_vshort(v['node_max_linf'])}"])
            L_ += _table(hdr, body, ["---", "---"] + ["---:"] * (len(hdr) - 3) + ["---"]) + [""]
            if ds == "hust" and rows:
                nodes = [n for n in rows[0]["test"] if n.endswith("_mse") and n not in ("rotor_mse", "node_mean_mse")]
                nb = []
                for comp, s in sf.items():
                    nb.append([s["label"]] + [f"{fnum(s['mean_sd'][n][0])} / {fnum(s['mean_sd'][n[:-4] + '_linf'][0])}"
                                              for n in nodes])
                for e in rows:
                    nb.append([e["label"]] + [f"{fnum(e['test'][n]['mean'])} / {fnum(e['test'][n[:-4] + '_linf']['mean'])}"
                                              for n in nodes])
                L_ += [f"Per node, {tag} (MSE [K²] / L∞ [K] over 6 + 15 concatenated, seed means):", ""]
                L_ += _table(["model"] + [n[:-4] for n in nodes], nb, ["---"] + ["---:"] * len(nodes)) + [""]
        # verdict details
        L_ += [f"**Verdicts, {title}** (cell = verdict (Δ = row − SFAN seed mean; |Δ| against the threshold = the "
               "larger of the two seed sds, ddof 0))", ""]
        judged = TRANSFER_PRIMARY[ds] + TRANSFER_SECONDARY[ds]
        body = []
        for e in _t_rows(D):
            body.append([e["label"], f"SFAN {e['comparator']}"] + [verdict_cell(e["verdicts"][k]) for k in judged])
        L_ += _table(["model", "against"] + [TRANSFER_KEY_TEXT[k] for k in judged], body,
                     ["---", "---"] + ["---"] * len(judged)) + [""]
        trees = [e for e in _t_rows(D) if e["params"].get("unit") == "leaves"]
        if trees:
            L_ += [f"**Tree sizes, {title}** (leaves and serialized bytes, seed mean ± sd; every training row)", ""]
            L_ += _table(["model", "leaves", "serialized [MB]", "training rows / leaf", "hyper-parameters"],
                         [[e["label"], f"{_count(e['params']['mean'])} ± {_count(e['params']['sd'])}",
                           f"{fnum((e['params']['serialized_bytes']['mean'] or 0) / 1e6, 1)} ± "
                           f"{fnum((e['params']['serialized_bytes']['sd'] or 0) / 1e6, 1)}",
                           fnum(e["samples_per_param"], 2), json.dumps(e["params"].get("hyperparameters"),
                                                                     sort_keys=True)] for e in trees],
                         ["---", "---:", "---:", "---:", "---"]) + [""]
        L_ += [f"**Training facts, {title}** (best epoch / epochs run; validation score as each recipe defines it)", ""]
        body = []
        for e in _t_rows(D):
            for s, fa in zip(doc["seeds"], e["facts"]):
                be, er = fa.get("best_epoch"), fa.get("epochs_run")
                body.append([e["label"], s, "–" if be is None and er is None else f"{be} / {er}",
                             fnum(fa.get("best_val_score"), 6), fnum(fa.get("train_time_s"), 0)])
        L_ += _table(["model", "seed", "best epoch / epochs run", "best val score", "train time [s]"], body,
                     ["---", "---:", "---:", "---:", "---:"]) + [""]
    L_ += ["**Notes.**", ""]
    L_ += [f"- Caveat: {t}." for t in doc.get("caveats") or TRANSFER_CAVEATS]
    L_ += ["- SFAN comparators: the step-12 record (`reports/step12_tables.json`, per-seed values; every cell checked "
           "against `reports/step12_tables.md` before the read), not re-read; their parameter counts from the same "
           "JSON's timing rows.",
           "- Parameters of an oracle GRU / LSTM row include its start map Linear(O + F → state); the tcn-oracle has no "
           "start map (its first-level weights on the O constant t = 0 channels are inside its count); trees: leaves.",
           "- Samples per parameter = every row of the fold's training sessions / the effective count (trees: / the "
           "seed-mean leaves; fitted on every row).",
           "- Reads: " + "; ".join(f"{r['time']} {r['dataset']} {r['classes']} (SFAN rows: {r['sfan']})"
                                   for r in doc.get("reads") or []) + ".", ""]
    return "\n".join(L_) + "\n"


def write_outputs_transfer(doc: Mapping[str, Any], json_path: Path | str, md_path: Path | str, exclusive: bool) -> None:
    """``write_outputs`` with the transfer renderer: render first, then the JSON (``exclusive``: create only; else an
    atomic replace) and the markdown."""
    jp, mp = Path(json_path), Path(md_path)
    md = transfer_render(doc)
    text = json.dumps(_jsonable(doc), indent=1) + "\n"
    jp.parent.mkdir(parents=True, exist_ok=True)
    if exclusive:
        with open(jp, "x", encoding="utf-8") as fh:
            fh.write(text)
    else:
        tmp = jp.with_name(jp.name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, jp)
    mp.write_text(md, encoding="utf-8")
