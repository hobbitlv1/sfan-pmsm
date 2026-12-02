"""Step 17: random forest and histogram gradient boosting, static baselines under the protocol.

The block, pre-registered (the study specification, quoted verbatim):

    **D. Random forest and histogram gradient boosting (static).** Features per step: φ (14) plus the 108 EWMA features
    of step 1 (`thermal.models.baselines.ewma_features`) = 122; targets the four standardized temperatures; training
    rows: every 10th row of the fold's training sessions (deterministic; fold C 114,919 rows); test sessions scored on
    every row. *RF:* scikit-learn `RandomForestRegressor`, multi-output, `n_estimators` 200, `min_samples_leaf` 20,
    `max_features` 1/3, `random_state` = seed. *HGB:* `HistGradientBoostingRegressor` per target, `max_iter` 500,
    `learning_rate` 0.05, `max_leaf_nodes` 31, early stopping off, `random_state` = seed. These are the fixed recipes;
    *tuned:* one 3 × 3 grid per model (RF: `min_samples_leaf` {5, 20, 80} × `max_features` {1/3, 2/3, 1}; HGB:
    `max_leaf_nodes` {15, 31, 63} × `learning_rate` {0.03, 0.1, 0.3}), fold C, seed 0, selection by the pooled MSE of
    the four standardized targets on the validation session 71 (no test row read by anyone before the final read), the
    winner on C / A' / B' × seeds 0–2. *Size:* the number of leaves (the "parameter" column of a tree model, so
    labelled) and the serialized bytes; both will be megabytes, which is the deployability statement. Cold class only:
    a static model has no start (as the dissertation's MLP and LASSO).

**Readings the text leaves open, fixed here before any run:**

1. *Data path* = the GRU runner's (``thermal.train.gru_runner``, imported read-only): ``FoldData`` with the ``dg-slew1``
   de-glitch, φ = ``gru_inputs`` (``prepare_profile`` of the de-glitched profile with the physical-limit scaling, the 14
   ``features.PHI_NAMES``), targets standardised with the fold's (mean, std) of ``stats_<fold>.json``
   (``gru_runner.target_standardisation``); predictions unscaled to degC before any metric; ``check_roles`` on the
   training and validation ids.
2. *EWMA features* = step 1's (``train.anchors._ewma_tcn_setup``): ``baselines.ewma_features(raw, EWMA_INPUTS12)`` of
   each de-glitched session (pandas ``ewm(adjust=True)``: the state starts from the session's first sample, the cold
   class), standardised by the mean / std (ddof 0; std < 1e-12 -> 1) over EVERY row of the fold's training sessions
   (not only the subsampled rows), as step 1 did. Column order: ``PHI_NAMES`` then ``ewma_feature_names()`` (named
   ``phi:*`` and ``ewma:*``: seven raw channels are in both sets, φ with the physical scaling, EWMA standardised).
3. *Training rows* = rows 0, 10, 20, ... of each training session (``subsample_index``): sum of ceil(T_i / 10) over the
   sessions (fold C: 114,947; the plan's 114,919 is the pooled 1,149,194 / 10, rounded down).
4. *Fractions* = floats: ``max_features`` 1/3, 2/3 and 1.0 (all 122 features; the integer 1 would be one feature).
5. *HGB per target* = ``sklearn.multioutput.MultiOutputRegressor`` of one ``HistGradientBoostingRegressor`` (each target
   its own model, the same hyper-parameters and ``random_state``); every other estimator argument at the scikit-learn
   default (recorded in config.yaml). With early stopping off and fewer than 200,000 rows HGB draws no random numbers
   (no binning subsample, no validation split), so its three seeds give the same model: reported, not changed.
6. *Grid* = fold C, seed 0, the 9 configurations in row-major order of the listed tuples (index 0..8); score = pooled
   MSE of the four standardised targets over every row of the validation session 71 (sum of squared standardised errors
   / (n x 4), the GRU's ``make_selection_fn`` score); only session 71 is featurised and predicted (no test row is
   computed); ties by the smaller fitted model (fewer leaves), then the lower index; a non-finite score is not
   selectable. The RF recipe point (20, 1/3) lies in its grid; if it wins, "tuned" = "ref" (both folders written).
7. *Size* = ``n_leaves`` (RF: leaves over the 200 trees; HGB: leaves over every boosting tree, per target and in all)
   = the ``n_params`` column, labelled ``n_params_unit: leaves``; ``serialized_bytes`` = ``len(pickle.dumps(model))``
   (highest protocol; the model is never written to the repository).
8. *Run folder* ``reports/runs/<rf|hgb>__<ref|tuned>__<fold>__cold__dg-slew1__s<seed>/``: config.yaml (``spec`` with
   variant, fold, seed, cv_group / cv_val None: ``eval.confirm.read_spec``), metrics.json, per_profile.csv, preds.npz
   and log.csv of ``eval.evaluate.write_run`` (every held-out session of the fold, every row; B' also
   ``test@0.25Hz``), done.json written last (``{"primary", "folders": [own name], "wall_s", "train_time_s", ...}``).
   ``best_val_score`` = the same score on the fold's own validation sessions (C {71}, A' {58, 65, 72}, B' {58}): a
   recorded fact, not a selection. A folder that exists is never re-fitted: complete -> skipped, incomplete -> refused.

**The step-12 transfer datasets (pre-registered; ``run_static_transfer``).** RWTH
version A (``rwthA``) and HUST ``hust4`` (the transfer sets of ``gru_runner.TRANSFER_SETS``: the step-12 contracts of
``thermal.data.external``, ``dg-slew2``, Ts 1 s). Readings fixed here, before any run:

S1. *Features* = phi (the set's channels, ``external.prepare_inputs``: saturated, scaled by the dataset's physical
    limits) + the EWMA features of step 1 with the spans unchanged in samples (840, 1320, 3360, 6360: at Ts = 1 s twice
    the time spans of the 2-Hz Paderborn set): RWTH -- the EWMA block of its 7 phi channels (``ewma_block``: the pandas
    computation of ``baselines.ewma_features`` on a given channel matrix, [x | EWMA | EW-std] = 63) -> 7 + 63 = 70
    features; HUST -- the 108-feature step-1 set (``baselines.ewma_features`` unchanged, its 12 TPEL channels from the
    HUST columns u_d, u_q, i_d, i_q, motor_speed, coolant, ambient placed by NAME into the measures_v2 column layout,
    ``mv2_input_layout``, after the step-12 input saturation ``external.saturate``: the C contract applies before every
    feature) -> 14 + 108 = 122. EWMA standardisation over every training row (as step 1); names ``phi:*`` / ``ewma:*``.
S2. *Rows* = EVERY row of the fold's training sessions (``TRANSFER_ROW_STEP`` 1; the specification: the sets are ten times
    smaller than Paderborn); every held-out session (test, val, hpo) scored on every row.
S3. *Targets* = the set's outputs standardised over every training row (``gru_runner.transfer_target_stats``, ddof 0).
S4. *Recipes* = the fixed ones (``REF_PARAMS``) and the Paderborn grid winners read from the existing selection JSON
    (``tuned_params``; RF = the fixed recipe, HGB 63 leaves / 0.03): no new search. Seeds 0-2.
S5. *Run folder* ``<rf|hgb>__<ref|tuned>__<tag>__cold__dg-slew2__s<seed>`` (``run_folder_name`` with the set's tag in
    the fold slot and its de-glitch); config.yaml's ``spec`` holds dataset, version and the real fold; metrics.json
    ``dataset`` / ``version`` / ``transfer`` / ``outputs`` / ``ts_s``; ``write_run`` with the set's outputs and ts 1.0.
"""

from __future__ import annotations

import json
import math
import pickle
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from thermal.data.features import PHI_NAMES, physical_scaling_stats
from thermal.data.load import TARGET_COLUMNS
from thermal.eval.evaluate import write_run
from thermal.models.baselines import EWMA_INPUTS7, EWMA_INPUTS12, EWMA_SPANS, ewma_feature_names, ewma_features
from thermal.train.fold_data import DeglitchSpec, FoldData, load_fold_data
from thermal.train.gru_runner import check_roles, gru_inputs, target_standardisation
from thermal.train.logging import RUNS_DIR, RunDir, run_complete, run_name
from thermal.train.sfan_runner import FOLD_DECIMATE

PLAN: str = "§37.2 D"
TS_S: float = 0.5
ROW_STEP: int = 10
MODELS: tuple[str, ...] = ("rf", "hgb")
VARIANTS: tuple[str, ...] = ("ref", "tuned")
FOLDS: tuple[str, ...] = ("C", "A_prime", "B_prime")
SEEDS: tuple[int, ...] = (0, 1, 2)
INIT: str = "cold"
DG: DeglitchSpec = DeglitchSpec("slew", 5, 1.0)
GRID_FOLD: str = "C"
GRID_SEED: int = 0
GRID_VAL_IDS: tuple[int, ...] = (71,)
SCORE: str = ("pooled MSE of the four standardised targets over every row of the validation session(s) "
              "(sum of squared standardised errors / (n x 4))")
TIE_RULE: str = "lowest score; ties by the smaller fitted model (fewer leaves), then the lower grid index"

#: the fixed recipes
REF_PARAMS: dict[str, dict[str, Any]] = {
    "rf": {"n_estimators": 200, "min_samples_leaf": 20, "max_features": 1.0 / 3.0},
    "hgb": {"max_iter": 500, "learning_rate": 0.05, "max_leaf_nodes": 31, "l2_regularization": 0.0},
}
#: the two grid axes per model, in the order of the plan (index = row-major over these tuples)
GRID_AXES: dict[str, tuple[tuple[str, tuple[Any, ...]], ...]] = {
    "rf": (("min_samples_leaf", (5, 20, 80)), ("max_features", (1.0 / 3.0, 2.0 / 3.0, 1.0))),
    "hgb": (("max_leaf_nodes", (15, 31, 63)), ("learning_rate", (0.03, 0.1, 0.3))),
}


def grid_configs(model: str) -> list[dict[str, Any]]:
    """The 9 configurations of a model's grid (row-major: first axis outer), each the recipe with the two axes set."""
    (k1, v1), (k2, v2) = GRID_AXES[model]
    return [{**REF_PARAMS[model], k1: a, k2: b} for a in v1 for b in v2]


def feature_names() -> list[str]:
    """The 122 feature names: ``phi:<name>`` of the 14 phi channels, then ``ewma:<name>`` of the 108 EWMA features of
    step 1 (prefixed: seven raw channels, e.g. ``i_d`` and ``coolant``, appear in both sets, scaled differently)."""
    names = [f"phi:{n}" for n in PHI_NAMES] + [f"ewma:{n}" for n in ewma_feature_names(EWMA_INPUTS12, EWMA_SPANS)]
    if len(names) != 122 or len(set(names)) != 122:
        raise AssertionError(f"expected 122 distinct feature names, got {len(names)}")
    return names


def subsample_index(n_rows: int, step: int = ROW_STEP) -> np.ndarray:
    """Rows 0, step, 2 step, ... of one session (deterministic; ceil(n_rows / step) rows)."""
    return np.arange(0, int(n_rows), int(step), dtype=np.int64)


def run_folder_name(model: str, variant: str, fold: str, seed: int, dg: DeglitchSpec = DG) -> str:
    """``<rf|hgb>__<ref|tuned>__<fold>__cold__<dg tag>__s<seed>`` (the GRU convention, ``logging.run_name``)."""
    if model not in MODELS or variant not in VARIANTS:
        raise ValueError(f"unknown model / variant {model!r} / {variant!r}")
    return run_name([model, variant, fold, INIT, dg.tag, f"s{int(seed)}"])


# ----------------------------------------------------------------------------------------------
# features
# ----------------------------------------------------------------------------------------------
@dataclass
class StaticFold:
    """The 122-feature design of one fold: subsampled training rows, full held-out sessions, target statistics."""

    fold: str
    names: list[str]
    train_ids: tuple[int, ...]
    X_train: np.ndarray                    # [N, 122] float32
    Y_train: np.ndarray                    # [N, 4] float32, standardised
    n_rows_full: int                       # every row of the training sessions
    eval_X: dict[int, np.ndarray]          # pid -> [T, 122] float32 (every row)
    eval_y: dict[int, np.ndarray]          # pid -> [T, 4] float64, degC
    mean: np.ndarray                       # [4] target mean (fold statistics)
    std: np.ndarray                        # [4] target std
    ewma_mu: np.ndarray                    # [108]
    ewma_sd: np.ndarray                    # [108]
    step: int = ROW_STEP

    @property
    def n_train_rows(self) -> int:
        return int(self.X_train.shape[0])


def build_static_fold(data: FoldData, eval_ids: Sequence[int] | None = None, step: int = ROW_STEP,
                      val_ids: Sequence[int] | None = None) -> StaticFold:
    """Features of the fold's training sessions (every ``step``-th row) and of the held-out sessions ``eval_ids``
    (default: every session of ``data.evals``; every row). ``val_ids`` (default the fold's validation sessions present
    in ``eval_ids``) are checked against the training and test ids (``gru_runner.check_roles``)."""
    mean, std = target_standardisation(data.stats)
    phys = physical_scaling_stats()
    train_ids = tuple(int(p) for p in data.fold.train)
    ev_ids = [int(p.pid) for p in data.evals] if eval_ids is None else [int(p) for p in eval_ids]
    vids = [int(p) for p in (val_ids if val_ids is not None else data.fold.val) if int(p) in ev_ids]
    check_roles(train_ids, vids, data)
    if set(ev_ids) & set(train_ids):
        raise AssertionError(f"held-out sessions in the training set: {sorted(set(ev_ids) & set(train_ids))}")

    ew_train = {p: ewma_features(data.raw[p], EWMA_INPUTS12) for p in train_ids}
    full = np.concatenate([ew_train[p] for p in train_ids])          # as _ewma_tcn_setup: every training row
    mu, sd = full.mean(axis=0), full.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    n_full = int(full.shape[0])
    del full

    def design(pid: int, ew: np.ndarray):
        inp = gru_inputs(data.raw[pid], pid, mean, std, phys)
        z = ((ew - mu) / sd).astype(np.float32)
        X = np.concatenate([np.asarray(inp.phi, dtype=np.float32), z], axis=1)
        return X, inp

    Xs, Ys = [], []
    for p in train_ids:
        X, inp = design(p, ew_train.pop(p))
        idx = subsample_index(X.shape[0], step)
        Xs.append(X[idx])
        Ys.append(np.asarray(inp.y_std, dtype=np.float32)[idx])
    eval_X: dict[int, np.ndarray] = {}
    eval_y: dict[int, np.ndarray] = {}
    for p in ev_ids:
        X, inp = design(p, ewma_features(data.raw[p], EWMA_INPUTS12))
        eval_X[p] = X
        eval_y[p] = np.asarray(inp.y, dtype=np.float64)
    names = feature_names()
    X_train = np.ascontiguousarray(np.concatenate(Xs), dtype=np.float32)
    if X_train.shape[1] != len(names):
        raise AssertionError(f"feature width {X_train.shape[1]} != {len(names)}")
    return StaticFold(str(data.fold.name), names, train_ids, X_train,
                      np.ascontiguousarray(np.concatenate(Ys), dtype=np.float32), n_full, eval_X, eval_y,
                      mean, std, mu, sd, int(step))


# ----------------------------------------------------------------------------------------------
# models
# ----------------------------------------------------------------------------------------------
def make_model(model: str, params: Mapping[str, Any], seed: int, n_jobs: int | None = -1):
    """Unfitted estimator: RF multi-output, or one HGB per target (``MultiOutputRegressor``)."""
    if model == "rf":
        from sklearn.ensemble import RandomForestRegressor

        return RandomForestRegressor(n_estimators=int(params["n_estimators"]),
                                     min_samples_leaf=int(params["min_samples_leaf"]),
                                     max_features=float(params["max_features"]), random_state=int(seed), n_jobs=n_jobs)
    if model == "hgb":
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.multioutput import MultiOutputRegressor

        return MultiOutputRegressor(HistGradientBoostingRegressor(
            max_iter=int(params["max_iter"]), learning_rate=float(params["learning_rate"]),
            max_leaf_nodes=int(params["max_leaf_nodes"]), l2_regularization=float(params["l2_regularization"]),
            early_stopping=False, random_state=int(seed)))
    raise ValueError(f"unknown model {model!r} (rf|hgb)")


def _is_per_target(est: Any) -> bool:
    from sklearn.multioutput import MultiOutputRegressor

    return isinstance(est, MultiOutputRegressor)


def estimator_params(est: Any) -> dict[str, Any]:
    """Every constructor argument of the estimator (HGB: of the per-target estimator), plain values only."""
    inner = est.estimator if _is_per_target(est) else est
    out: dict[str, Any] = {}
    for k, v in inner.get_params(deep=False).items():
        out[k] = v if (v is None or isinstance(v, (bool, int, float, str))) else repr(v)
    return out


def leaf_counts(est: Any, targets: Sequence[str] = TARGET_COLUMNS) -> dict[str, Any]:
    """``n_leaves`` (total) and its parts: RF per tree (sum, nodes); HGB per target (leaves over every boosting tree;
    ``targets`` names the per-target models: the four Paderborn targets, a transfer set's outputs)."""
    if not _is_per_target(est):
        per_tree = [int(e.tree_.n_leaves) for e in est.estimators_]
        return {"n_leaves": int(sum(per_tree)), "n_trees": len(per_tree),
                "n_nodes": int(sum(int(e.tree_.node_count) for e in est.estimators_)),
                "n_leaves_per_tree_mean": float(np.mean(per_tree)), "n_leaves_per_tree_max": int(max(per_tree))}
    per_target = [int(sum(t.get_n_leaf_nodes() for it in e._predictors for t in it)) for e in est.estimators_]
    n_iter = [int(e.n_iter_) for e in est.estimators_]
    return {"n_leaves": int(sum(per_target)), "n_leaves_per_target": dict(zip(targets, per_target)),
            "n_iter_per_target": dict(zip(targets, n_iter)), "n_trees": int(sum(n_iter))}


def serialized_bytes(est: Any) -> int:
    """Size of the fitted model as a pickle (highest protocol), in memory."""
    return len(pickle.dumps(est, protocol=pickle.HIGHEST_PROTOCOL))


def predict_degc(est: Any, X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """[T, 4] prediction in degC (the model predicts the standardised targets)."""
    out = np.asarray(est.predict(np.asarray(X, dtype=np.float32)), dtype=np.float64).reshape(X.shape[0], -1)
    return out * np.asarray(std, dtype=np.float64) + np.asarray(mean, dtype=np.float64)


def val_score(preds: Mapping[int, np.ndarray], ys: Mapping[int, np.ndarray], std: np.ndarray,
              ids: Sequence[int]) -> float:
    """Pooled MSE of the standardised targets over every row and target of ``ids`` (+inf on a non-finite value)."""
    sd = np.asarray(std, dtype=np.float64)
    se, n = 0.0, 0
    for p in ids:
        yh, y = np.asarray(preds[p], dtype=np.float64), np.asarray(ys[p], dtype=np.float64)
        if yh.shape != y.shape or not (np.isfinite(yh).all() and np.isfinite(y).all()):
            return math.inf
        se += float((((yh - y) / sd) ** 2).sum())
        n += int(y.size)
    return se / n if n else math.inf


def select_winner(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The grid row with the lowest finite ``val_score``; ties by fewer ``n_leaves``, then the lower ``index``."""
    ok = [r for r in rows if isinstance(r.get("val_score"), (int, float)) and math.isfinite(float(r["val_score"]))]
    if not ok:
        raise ValueError("no grid configuration has a finite validation score")
    return dict(min(ok, key=lambda r: (float(r["val_score"]), int(r["n_leaves"]), int(r["index"]))))


def fit_one(model: str, params: Mapping[str, Any], seed: int, sf: StaticFold, n_jobs: int | None = -1
            ) -> tuple[Any, float]:
    """(fitted estimator, fit wall time in s)."""
    est = make_model(model, params, seed, n_jobs)
    t0 = time.perf_counter()
    est.fit(sf.X_train, sf.Y_train)
    return est, time.perf_counter() - t0


# ----------------------------------------------------------------------------------------------
# grid (fold C, seed 0, validation session 71 only)
# ----------------------------------------------------------------------------------------------
def run_grid(model: str, sf: StaticFold, val_ids: Sequence[int] = GRID_VAL_IDS, seed: int = GRID_SEED,
             n_jobs: int | None = -1, log: Callable[[str], Any] = print,
             configs: Sequence[Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """Fit every grid configuration on the fold's training rows and score it on ``val_ids`` only; returns the rows and
    the winner (``select_winner``). ``sf`` must hold no session but ``val_ids`` (no test row is ever computed)."""
    if set(sf.eval_X) != set(int(p) for p in val_ids):
        raise AssertionError(f"the grid scores the validation session(s) {list(val_ids)} only; features exist for "
                             f"{sorted(sf.eval_X)}")
    rows: list[dict[str, Any]] = []
    for i, params in enumerate(configs if configs is not None else grid_configs(model)):
        est, fit_s = fit_one(model, params, seed, sf, n_jobs)
        t1 = time.perf_counter()
        preds = {p: predict_degc(est, sf.eval_X[p], sf.mean, sf.std) for p in val_ids}
        pred_s = time.perf_counter() - t1
        score = val_score(preds, sf.eval_y, sf.std, val_ids)
        lc = leaf_counts(est)
        nbytes = serialized_bytes(est)
        rows.append({"index": i, "params": dict(params), "val_score": score, "n_leaves": lc["n_leaves"],
                     "serialized_bytes": nbytes, "fit_time_s": fit_s, "predict_time_s": pred_s,
                     **({"n_leaves_per_target": lc["n_leaves_per_target"]} if "n_leaves_per_target" in lc else {})})
        log(f"[grid {model} {i}] {_fmt_params(model, params)}: val score {score:.6f}, leaves {lc['n_leaves']:,}, "
            f"{nbytes / 1e6:.1f} MB, fit {fit_s:.1f} s")
        del est
    return {"axes": {k: list(v) for k, v in GRID_AXES[model]}, "order": "row-major (first axis outer)",
            "fixed": {k: v for k, v in REF_PARAMS[model].items() if k not in dict(GRID_AXES[model])},
            "rows": rows, "winner": select_winner(rows)}


def _fmt_params(model: str, params: Mapping[str, Any]) -> str:
    if model == "rf":
        return f"min_samples_leaf {params['min_samples_leaf']}, max_features {params['max_features']:.4g}"
    return f"max_leaf_nodes {params['max_leaf_nodes']}, learning_rate {params['learning_rate']:g}"


def write_grid_json(path: Path | str, doc: Mapping[str, Any]) -> None:
    """Write the selection JSON; refuses to overwrite (exclusive create)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "x", encoding="utf-8") as fh:
        fh.write(json.dumps(_plain(doc), indent=1) + "\n")


def tuned_params(grid_json: Path | str, model: str) -> dict[str, Any]:
    """The winner's parameters of ``model`` in the selection JSON."""
    p = Path(grid_json)
    if not p.exists():
        raise FileNotFoundError(f"{p}: no grid selection yet (run the grid first)")
    doc = json.loads(p.read_text(encoding="utf-8"))
    return dict(doc["models"][model]["winner"]["params"])


def _plain(x: Any) -> Any:
    if isinstance(x, Mapping):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (float, np.floating)):
        v = float(x)
        return v if math.isfinite(v) else None
    return x


# ----------------------------------------------------------------------------------------------
# one fit = one run folder
# ----------------------------------------------------------------------------------------------
def folder_state(runs_root: Path | str, name: str) -> str:
    """``done`` (complete done.json), ``incomplete`` (the folder exists without one / failed) or ``absent``."""
    d = Path(runs_root) / name
    if run_complete(d):
        return "done"
    return "incomplete" if d.exists() else "absent"


def run_static(model: str, variant: str, params: Mapping[str, Any], seed: int, data: FoldData,
               sf: StaticFold | None = None, runs_root: Path | str = RUNS_DIR, n_jobs: int | None = -1,
               log: Callable[[str], Any] = print, grid_json: str | None = None) -> dict[str, Any]:
    """Fit one configuration on one fold and write its run folder (every held-out session, every row); refuses a
    folder that exists. Returns {"metrics": metrics.json content, "_done": done.json}. Prints no test number."""
    t_start = time.perf_counter()
    fold = str(data.fold.name)
    if data.deglitch != DG:
        raise ValueError(f"fold data de-glitch {data.deglitch} differs from the recipe's {DG}")
    name = run_folder_name(model, variant, fold, seed, data.deglitch)
    if (Path(runs_root) / name).exists():
        raise FileExistsError(f"{Path(runs_root) / name} exists: a configuration is fitted once (never re-run)")
    sf = sf or build_static_fold(data)
    evals = list(data.evals)
    if set(sf.eval_X) != {int(p.pid) for p in evals}:
        raise AssertionError("the static fold does not hold every held-out session of the fold")
    val_ids = [int(p) for p in data.fold.val if int(p) in sf.eval_X]

    est, fit_s = fit_one(model, params, seed, sf, n_jobs)
    t1 = time.perf_counter()
    preds = {p.pid: predict_degc(est, sf.eval_X[p.pid], sf.mean, sf.std) for p in evals}
    pred_s = time.perf_counter() - t1
    vscore = val_score(preds, sf.eval_y, sf.std, val_ids)
    lc = leaf_counts(est)
    nbytes = serialized_bytes(est)
    est_params = estimator_params(est)
    sk_version = __import__("sklearn").__version__
    del est

    meta = {
        "run_name": name, "group": name.rsplit("__s", 1)[0], "model": model, "arch": model, "variant": variant,
        "fold": fold, "seed": int(seed), "init": INIT, "init_train": INIT, "init_arg": INIT, "oracle_rule": None,
        "start": "none (static model; the EWMA features start from each session's first sample: the cold class)",
        "deglitch": data.deglitch.as_dict(),
        "scaling": "phi: physical limits (features.PHYSICAL_LIMITS); EWMA features: (x - mean) / std over every row of "
                   "the fold's training sessions; targets: (y - mean) / std of the fold's training profiles "
                   f"(stats_{fold}.json)",
        "target_mean": dict(zip(TARGET_COLUMNS, sf.mean.tolist())),
        "target_std": dict(zip(TARGET_COLUMNS, sf.std.tolist())),
        "input_names": list(sf.names), "n_features": len(sf.names), "loss": "squared error (scikit-learn), "
        "standardised targets", "selection": ("fixed recipe (plan §37.2 D)" if variant == "ref" else
                                              f"grid winner on fold C seed 0, val 71 ({grid_json})"),
        "hyperparameters": dict(params), "estimator_params": est_params,
        "val_ids": val_ids, "best_val_score": vscore, "val_score_definition": SCORE,
        "n_params": lc["n_leaves"], "n_params_unit": "leaves", "n_params_h0_map": 0, "n_params_total": lc["n_leaves"],
        "n_leaves": lc["n_leaves"], "leaf_counts": lc, "serialized_bytes": nbytes, "serialized_format":
        f"pickle protocol {pickle.HIGHEST_PROTOCOL} (len(pickle.dumps(model)), scikit-learn {sk_version})",
        "n_train_rows": sf.n_train_rows, "n_train_rows_full": sf.n_rows_full, "row_step": sf.step,
        "train_samples_per_leaf": sf.n_train_rows / max(lc["n_leaves"], 1),
        "train_ids": list(sf.train_ids), "n_train_sessions": len(sf.train_ids), "device": "cpu",
        "n_jobs": n_jobs, "train_time_s": fit_s, "predict_time_s": pred_s, "best_epoch": None, "epochs_run": None,
        "stopped_early": False, "n_nonfinite_loss": 0, "weights": "the fitted model (no epochs)",
        "sklearn_version": sk_version, "primary_run": name, "plan": PLAN,
    }
    spec = {"model": model, "arch": model, "variant": variant, "fold": fold, "seed": int(seed), "init": INIT,
            "params": dict(params), "row_step": sf.step, "n_jobs": n_jobs, "deglitch": data.deglitch.mode,
            "deglitch_window": data.deglitch.window, "deglitch_max_step_k": data.deglitch.max_step_k,
            "grid_json": grid_json, "cv_group": None, "cv_val": None}
    config = {"spec": spec, "estimator_params": est_params, "features": {
        "phi": list(PHI_NAMES), "ewma": {"channels": list(EWMA_INPUTS12), "spans": list(EWMA_SPANS),
                                         "mean": sf.ewma_mu.tolist(), "std": sf.ewma_sd.tolist()}},
        "fold": fold, "seed": int(seed), "deglitch": data.deglitch.as_dict(), "eval_init": INIT,
        "command": " ".join(sys.argv)}
    log_rows = [{"epoch": 0, "fit_time_s": fit_s, "predict_time_s": pred_s, "val_score": vscore,
                 "n_leaves": lc["n_leaves"], "serialized_bytes": nbytes, "n_train_rows": sf.n_train_rows}]
    metrics = write_run(RunDir(name, runs_root), meta, config, preds, evals, TARGET_COLUMNS,
                        FOLD_DECIMATE.get(fold), log_rows, ts=TS_S)
    done = {"primary": name, "folders": [name], "wall_s": time.perf_counter() - t_start, "train_time_s": fit_s,
            "epochs_run": None, "arch": model, "variant": variant, "init": INIT, "fold": fold, "seed": int(seed),
            "n_params": lc["n_leaves"], "n_params_unit": "leaves", "serialized_bytes": nbytes,
            "n_train_rows": sf.n_train_rows}
    (Path(runs_root) / name / "done.json").write_text(json.dumps(_plain(done), indent=1) + "\n", encoding="utf-8")
    log(f"[{name}] val score {vscore:.6f} (val {val_ids}), leaves {lc['n_leaves']:,}, {nbytes / 1e6:.1f} MB, "
        f"{sf.n_train_rows:,} training rows, fit {fit_s:.1f} s, predict {pred_s:.1f} s, "
        f"wall {done['wall_s']:.1f} s")
    return {"metrics": metrics, "_done": done}


def load_data(fold: str) -> FoldData:
    """``load_fold_data`` with the recipe's de-glitch (``dg-slew1``)."""
    return load_fold_data(fold, DG)


# ----------------------------------------------------------------------------------------------
# the step-12 transfer datasets (module docstring S1-S5)
# ----------------------------------------------------------------------------------------------
TRANSFER_PLAN: str = "§37.5"
TRANSFER_ROW_STEP: int = 1
#: the transfer sets of the trees (RWTH version A; HUST hust4)
TRANSFER_TAGS: tuple[str, ...] = ("rwthA", "hust4")
TRANSFER_DATASET_TAG: dict[str, str] = {"rwth": "rwthA", "hust": "hust4"}


def ewma_block(base: np.ndarray, spans: Sequence[int] = EWMA_SPANS) -> np.ndarray:
    """[x | EWMA at every span | EW-std at every span] of a channel matrix [T, C]: the computation of
    ``baselines.ewma_features`` (pandas ``ewm(span, adjust=True)``, the first EW-std set to 0) on given channels."""
    import pandas as pd

    base = np.asarray(base, dtype=np.float64)
    df = pd.DataFrame(base)
    mus = [df.ewm(span=s, adjust=True).mean().to_numpy() for s in spans]
    sds = [df.ewm(span=s, adjust=True).std().fillna(0.0).to_numpy() for s in spans]
    return np.concatenate([base] + mus + sds, axis=1)


def mv2_input_layout(raw: np.ndarray, ds: Any) -> np.ndarray:
    """float64 [T, len(measures_v2 COLUMNS)] holding the seven measures_v2 input columns (u_d, u_q, i_d, i_q,
    motor_speed, coolant, ambient) of a step-12 profile, placed by NAME (every other column 0): the layout that
    ``baselines.ewma_features`` / ``ewma_channels`` index. Call on the saturated profile (``external.saturate``)."""
    from thermal.data.load import COLUMNS

    x = np.asarray(raw, dtype=np.float64)
    out = np.zeros((x.shape[0], len(COLUMNS)), dtype=np.float64)
    for c in EWMA_INPUTS7:
        out[:, COLUMNS.index(c)] = x[:, ds.col(c)]
    return out


def transfer_ewma_features(raw: np.ndarray, tset: Any) -> tuple[np.ndarray, list[str]]:
    """(EWMA features [T, n], names) of one de-glitched profile of a transfer set (module docstring S1): RWTH the
    EWMA block of its scaled phi channels (63), HUST the 108-feature step-1 set from the saturated HUST columns."""
    from thermal.data import external

    ds = tset.spec
    if tset.dataset == "hust":
        x = mv2_input_layout(external.saturate(raw, ds), ds)
        return ewma_features(x, EWMA_INPUTS12), ewma_feature_names(EWMA_INPUTS12, EWMA_SPANS)
    phi = external.scaled_phi(raw, ds)
    names = list(ds.phi_names)
    return ewma_block(phi), ewma_feature_names(names, EWMA_SPANS)


def transfer_feature_names(tset: Any) -> list[str]:
    """``phi:<name>`` of the set's phi channels, then ``ewma:<name>`` of its EWMA features (RWTH 70, HUST 122)."""
    ew = ewma_feature_names(EWMA_INPUTS12, EWMA_SPANS) if tset.dataset == "hust" else \
        ewma_feature_names(list(tset.spec.phi_names), EWMA_SPANS)
    names = [f"phi:{n}" for n in tset.input_names] + [f"ewma:{n}" for n in ew]
    if len(set(names)) != len(names):
        raise AssertionError("duplicate transfer feature names")
    return names


def build_transfer_static_fold(data: FoldData, tset: Any, eval_ids: Sequence[int] | None = None,
                               step: int = TRANSFER_ROW_STEP) -> StaticFold:
    """``StaticFold`` of a transfer set (module docstring S1-S3): every ``step``-th row (1 = every row) of the fold's
    training sessions, every row of the held-out sessions ``eval_ids`` (default every session of ``data.evals``)."""
    from thermal.train.gru_runner import transfer_inputs, transfer_target_stats

    if tset.sensors:
        raise ValueError(f"the trees run on version A / hust4 only (plan §37.5), not {tset.tag}")
    mean, std = transfer_target_stats(data, tset)
    train_ids = tuple(int(p) for p in data.fold.train)
    ev_ids = [int(p.pid) for p in data.evals] if eval_ids is None else [int(p) for p in eval_ids]
    vids = [int(p) for p in data.fold.val if int(p) in ev_ids]
    check_roles(train_ids, vids, data)
    if set(ev_ids) & set(train_ids):
        raise AssertionError(f"held-out sessions in the training set: {sorted(set(ev_ids) & set(train_ids))}")
    ew_train = {p: transfer_ewma_features(data.raw[p], tset)[0] for p in train_ids}
    full = np.concatenate([ew_train[p] for p in train_ids])
    mu, sd = full.mean(axis=0), full.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    n_full = int(full.shape[0])
    del full

    def design(pid: int, ew: np.ndarray):
        inp = transfer_inputs(data.raw[pid], pid, tset, mean, std)
        z = ((ew - mu) / sd).astype(np.float32)
        return np.concatenate([np.asarray(inp.phi, dtype=np.float32), z], axis=1), inp

    Xs, Ys = [], []
    for p in train_ids:
        X, inp = design(p, ew_train.pop(p))
        idx = subsample_index(X.shape[0], step)
        Xs.append(X[idx])
        Ys.append(np.asarray(inp.y_std, dtype=np.float32)[idx])
    eval_X: dict[int, np.ndarray] = {}
    eval_y: dict[int, np.ndarray] = {}
    for p in ev_ids:
        X, inp = design(p, transfer_ewma_features(data.raw[p], tset)[0])
        eval_X[p] = X
        eval_y[p] = np.asarray(inp.y, dtype=np.float64)
    names = transfer_feature_names(tset)
    X_train = np.ascontiguousarray(np.concatenate(Xs), dtype=np.float32)
    if X_train.shape[1] != len(names):
        raise AssertionError(f"feature width {X_train.shape[1]} != {len(names)}")
    return StaticFold(str(data.fold.name), names, train_ids, X_train,
                      np.ascontiguousarray(np.concatenate(Ys), dtype=np.float32), n_full, eval_X, eval_y,
                      mean, std, mu, sd, int(step))


def transfer_set_of(tag: str) -> Any:
    """The transfer set of a tree tag (``TRANSFER_TAGS``)."""
    from thermal.train.gru_runner import TRANSFER_SETS

    if tag not in TRANSFER_TAGS:
        raise ValueError(f"the trees run on {TRANSFER_TAGS} (plan §37.5), not {tag!r}")
    return TRANSFER_SETS[tag]


def transfer_run_name(model: str, variant: str, tag: str, seed: int) -> str:
    """``<rf|hgb>__<ref|tuned>__<tag>__cold__dg-slew2__s<seed>`` (``run_folder_name`` with the set's tag and de-glitch)."""
    return run_folder_name(model, variant, tag, seed, transfer_set_of(tag).dg)


def load_transfer(tag: str) -> FoldData:
    """``external.load_fold_data`` of a tree tag's set (``gru_runner.load_transfer_data``)."""
    from thermal.train.gru_runner import load_transfer_data

    return load_transfer_data(transfer_set_of(tag))


def run_static_transfer(model: str, variant: str, params: Mapping[str, Any], seed: int, data: FoldData, tag: str,
                        sf: StaticFold | None = None, runs_root: Path | str = RUNS_DIR, n_jobs: int | None = -1,
                        log: Callable[[str], Any] = print, grid_json: str | None = None) -> dict[str, Any]:
    """``run_static`` on a transfer set (module docstring S1-S5): fit one configuration, write its run folder (every
    held-out session, every row); refuses a folder that exists. Prints no test number."""
    t_start = time.perf_counter()
    tset = transfer_set_of(tag)
    if data.deglitch != tset.dg or str(data.fold.name) != tset.fold or \
            tuple((data.extra or {}).get("outputs") or ()) != tuple(tset.outputs):
        raise ValueError(f"fold data ({data.fold.name}, {data.deglitch}) is not the transfer set {tag}")
    name = transfer_run_name(model, variant, tag, seed)
    if (Path(runs_root) / name).exists():
        raise FileExistsError(f"{Path(runs_root) / name} exists: a configuration is fitted once (never re-run)")
    sf = sf or build_transfer_static_fold(data, tset)
    evals = list(data.evals)
    if set(sf.eval_X) != {int(p.pid) for p in evals}:
        raise AssertionError("the static fold does not hold every held-out session of the fold")
    val_ids = [int(p) for p in data.fold.val if int(p) in sf.eval_X]
    outs = list(tset.outputs)

    est, fit_s = fit_one(model, params, seed, sf, n_jobs)
    t1 = time.perf_counter()
    preds = {p.pid: predict_degc(est, sf.eval_X[p.pid], sf.mean, sf.std) for p in evals}
    pred_s = time.perf_counter() - t1
    vscore = val_score(preds, sf.eval_y, sf.std, val_ids)
    lc = leaf_counts(est, outs)
    nbytes = serialized_bytes(est)
    est_params = estimator_params(est)
    sk_version = __import__("sklearn").__version__
    del est

    fold = tset.fold
    meta = {
        "run_name": name, "group": name.rsplit("__s", 1)[0], "model": model, "arch": model, "variant": variant,
        "fold": fold, "seed": int(seed), "init": INIT, "init_train": INIT, "init_arg": INIT, "oracle_rule": None,
        "dataset": tset.dataset, "version": tset.version, "transfer": tag, "outputs": outs, "ts_s": tset.ts_s,
        "start": "none (static model; the EWMA features start from each session's first sample: the cold class)",
        "deglitch": data.deglitch.as_dict(),
        "scaling": f"phi: physical limits of {tset.dataset}; EWMA features (spans in samples, unchanged): (x - mean) / "
                   "std over every row of the fold's training sessions; targets: (y - mean) / std (ddof 0) over every "
                   "row of the fold's training sessions",
        "target_mean": dict(zip(outs, sf.mean.tolist())), "target_std": dict(zip(outs, sf.std.tolist())),
        "input_names": list(sf.names), "n_features": len(sf.names),
        "loss": "squared error (scikit-learn), standardised targets",
        "selection": ("fixed recipe (plan §37.2 D)" if variant == "ref" else
                      f"Paderborn grid winner (fold C, seed 0, val 71; {grid_json}), transferred, not retuned"),
        "hyperparameters": dict(params), "estimator_params": est_params,
        "val_ids": val_ids, "best_val_score": vscore, "val_score_definition": SCORE,
        "n_params": lc["n_leaves"], "n_params_unit": "leaves", "n_params_h0_map": 0, "n_params_total": lc["n_leaves"],
        "n_leaves": lc["n_leaves"], "leaf_counts": lc, "serialized_bytes": nbytes, "serialized_format":
        f"pickle protocol {pickle.HIGHEST_PROTOCOL} (len(pickle.dumps(model)), scikit-learn {sk_version})",
        "n_train_rows": sf.n_train_rows, "n_train_rows_full": sf.n_rows_full, "row_step": sf.step,
        "train_samples_per_leaf": sf.n_train_rows / max(lc["n_leaves"], 1),
        "train_ids": list(sf.train_ids), "n_train_sessions": len(sf.train_ids), "device": "cpu",
        "n_jobs": n_jobs, "train_time_s": fit_s, "predict_time_s": pred_s, "best_epoch": None, "epochs_run": None,
        "stopped_early": False, "n_nonfinite_loss": 0, "weights": "the fitted model (no epochs)",
        "sklearn_version": sk_version, "primary_run": name,
        "plan": f"{TRANSFER_PLAN} (the 37.2 D trees on the step-12 transfer set {tag})",
    }
    spec = {"model": model, "arch": model, "variant": variant, "fold": fold, "seed": int(seed), "init": INIT,
            "dataset": tset.dataset, "version": tset.version, "transfer": tag,
            "params": dict(params), "row_step": sf.step, "n_jobs": n_jobs, "deglitch": data.deglitch.mode,
            "deglitch_window": data.deglitch.window, "deglitch_max_step_k": data.deglitch.max_step_k,
            "grid_json": grid_json, "cv_group": None, "cv_val": None}
    ew = {"spans": list(EWMA_SPANS), "mean": sf.ewma_mu.tolist(), "std": sf.ewma_sd.tolist()}
    ew["channels"] = list(EWMA_INPUTS12) if tset.dataset == "hust" else [f"phi:{n}" for n in tset.spec.phi_names]
    config = {"spec": spec, "estimator_params": est_params, "features": {"phi": list(tset.input_names), "ewma": ew},
              "fold": fold, "seed": int(seed), "deglitch": data.deglitch.as_dict(), "eval_init": INIT,
              "command": " ".join(sys.argv)}
    log_rows = [{"epoch": 0, "fit_time_s": fit_s, "predict_time_s": pred_s, "val_score": vscore,
                 "n_leaves": lc["n_leaves"], "serialized_bytes": nbytes, "n_train_rows": sf.n_train_rows}]
    metrics = write_run(RunDir(name, runs_root), meta, config, preds, evals, outs, None, log_rows, ts=tset.ts_s)
    done = {"primary": name, "folders": [name], "wall_s": time.perf_counter() - t_start, "train_time_s": fit_s,
            "epochs_run": None, "arch": model, "variant": variant, "init": INIT, "fold": fold, "seed": int(seed),
            "dataset": tset.dataset, "version": tset.version, "transfer": tag,
            "n_params": lc["n_leaves"], "n_params_unit": "leaves", "serialized_bytes": nbytes,
            "n_train_rows": sf.n_train_rows}
    (Path(runs_root) / name / "done.json").write_text(json.dumps(_plain(done), indent=1) + "\n", encoding="utf-8")
    log(f"[{name}] val score {vscore:.6f} (val {val_ids}), leaves {lc['n_leaves']:,}, {nbytes / 1e6:.1f} MB, "
        f"{sf.n_train_rows:,} training rows, fit {fit_s:.1f} s, predict {pred_s:.1f} s, wall {done['wall_s']:.1f} s")
    return {"metrics": metrics, "_done": done}
