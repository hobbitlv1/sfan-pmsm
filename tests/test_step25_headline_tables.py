"""Step 25: ``scripts/25_headline_tables.py``, the collection of the comparison table and of the rows
declared start, lsq and cold of the start-rule table of the headline form. Made-up folders and made-up records only:
the folders are written by the repository's own writer ``eval.evaluate.write_run`` from random arrays labelled with the
folds' test session numbers. One test reads the tracked records ``reports/step17_size_ladder.json`` and
``reports/step25_headline_bprime.json`` of this worktree (records of reads already made); one reads the submitted
``paper/symmetry/main.tex`` (``git show`` of the submission commit) to check the constants copied from it. No run
folder of the record is opened.

Covered: the printed form, the constants against the manuscript and the B' read tool, the identity checks of a folder
(wrong variant in config.yaml and in metrics.json, wrong seed, epochs_run 330, the run set, an incomplete folder, an
unfinished run, wrong test sessions, the early-stopped B' seed 0), every kind of cell against a direct numpy computation
on the made-up arrays (tab:rules lsq and cold, the lsq value and its seed 95 % interval, the session bootstrap, the
f0-rest and window cells from the records), the verdict words and bold marks on made-up numbers (lower, tie, point,
higher), a missing source (exit 2, the cell reported missing and never filled from another source), the cross-check
(exit 3 on a mismatch), the plan stage (nothing opened), ASCII-only outputs, and the declared-start cells and verdict
words of the tracked records."""

from __future__ import annotations

import importlib.util
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import t as student_t

from thermal.data.load import REPO_ROOT, TARGET_COLUMNS
from thermal.eval import size_ladder as SL
from thermal.eval.evaluate import EvalProfile, write_run
from thermal.train.logging import RunDir


def _load():
    name = "step25_headline_tables_under_test"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / "25_headline_tables.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


T = _load()
FOLDS, SEEDS = T.FOLDS, T.SEEDS
VAL = {"C": 71, "A_prime": 58, "B_prime": 58}            # one non-test session per folder (never scored here)
NOISE = {"lsq": 0.6, "cold": 1.4}


# ------------------------------------------------------------------------------------------------
# made-up folders
# ------------------------------------------------------------------------------------------------
def _arrays(fold: str, start: str, seed: int) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """{pid: (y, yhat)} for the fold's test sessions and one validation session; float32 values held in float64 (the
    precision of preds.npz), lengths not multiples of 8. The labels and lengths depend on the fold and session only
    (as in real runs), the predictions on the start and the seed too."""
    out = {}
    for i, pid in enumerate(T.TEST_IDS[fold] + (VAL[fold],)):
        n = 2600 + 37 * i
        steps = np.random.default_rng(1000 * FOLDS.index(fold) + pid).normal(0, 0.05, size=(n, 4))
        y = 40.0 + np.cumsum(steps, axis=0)
        rng = np.random.default_rng(100_000 + 1000 * FOLDS.index(fold) + 100 * (start == "cold") + 10 * seed + i)
        yhat = y + rng.normal(0, NOISE[start] + 0.1 * seed + 0.05 * i, size=(n, 4))
        out[pid] = (y.astype(np.float32).astype(np.float64), yhat.astype(np.float32).astype(np.float64))
    return out


def _config(fold: str, seed: int, variant: str, min_epochs: int) -> dict:
    tau = [30.0] + [float(x) for x in np.geomspace(30.0, 2400.0, 8)[1:-1]] + [2400.0]
    return {"spec": {"variant": variant, "fold": fold, "seed": seed, "model_yaml": "configs/model/sfan_v3d_rpos.yaml",
                     "epochs": 800, "min_epochs": min_epochs},
            "model_config": {"K": 8, "J": 6, "loss_hidden": 16, "dense_hidden": None, "R_init_total_k": 16.0,
                             "tau0_init_s": tau}}


def _done(root: Path, fold: str, seed: int, epochs_run: int = 800) -> None:
    prim = root / SL.run_name(T.VARIANT, fold, "oracle", seed)
    prim.mkdir(parents=True, exist_ok=True)
    folders = [SL.run_name(T.VARIANT, fold, t, seed) for t in ("oracle", "cold", "oracle-pm")]
    (prim / "done.json").write_text(json.dumps({"primary": prim.name, "folders": folders, "epochs_run": epochs_run}),
                                    encoding="utf-8")


def _write_folder(root: Path, fold: str, start: str, seed: int, arrays=None, *, variant: str = "v3d-rpos",
                  meta_variant: str | None = None, cfg_seed: int | None = None, epochs_run: int = 800,
                  min_epochs: int | None = None, test_ids=None) -> dict:
    """One evaluation folder written by ``write_run`` (config.yaml, metrics.json, per_profile.csv, preds.npz); the lsq
    folder is the run's primary and gets its done.json."""
    arrays = arrays if arrays is not None else _arrays(fold, start, seed)
    tests = T.TEST_IDS[fold] if test_ids is None else tuple(test_ids)
    arrays = {p: a for p, a in arrays.items() if p in tests or p == VAL[fold]}
    profs = [EvalProfile(p, "test" if p in tests else "val", y, "near_coolant", None) for p, (y, _) in arrays.items()]
    meta = {"variant": meta_variant or variant, "fold": fold, "seed": seed, "init": T.START_TAG[start],
            "param_counts": {"total": 1355}, "n_state": 73, "epochs_run": epochs_run, "best_epoch": 700}
    cfg = _config(fold, seed if cfg_seed is None else cfg_seed, variant,
                  T.RUN_SET_MIN_EPOCHS[fold] if min_epochs is None else min_epochs)
    write_run(RunDir(T.folder_name(fold, start, seed), root), meta, cfg, {p: yh for p, (_, yh) in arrays.items()},
              profs, TARGET_COLUMNS, {"test": 8} if fold == "B_prime" else None)
    if start == "lsq":
        _done(root, fold, seed, epochs_run)
    return arrays


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    """Every lsq and cold folder of the three folds (fold C under its own root), and the made-up arrays."""
    base = tmp_path_factory.mktemp("tree")
    roots = {"C": base / "runs_c", "A_prime": base / "runs_ab", "B_prime": base / "runs_ab"}
    arrays = {}
    for fold in FOLDS:
        for start in ("lsq", "cold"):
            for s in SEEDS:
                arrays[(fold, start, s)] = _write_folder(roots[fold], fold, start, s)
    return {"base": base, "rc": roots["C"], "rab": roots["A_prime"], "arrays": arrays}


def _copy_tree(tree, dst: Path) -> dict:
    shutil.copytree(tree["rc"], dst / "runs_c")
    shutil.copytree(tree["rab"], dst / "runs_ab")
    return {"rc": dst / "runs_c", "rab": dst / "runs_ab"}


# ------------------------------------------------------------------------------------------------
# made-up records and direct numpy computations
# ------------------------------------------------------------------------------------------------
def _three(m: float, s: float) -> list[float]:
    """Three values with mean m and population sd s."""
    d = s * math.sqrt(1.5)
    return [m - d, m, m + d]


def _blocks(x: np.ndarray) -> np.ndarray:
    n = (x.shape[0] // 8) * 8
    return x[:n].reshape(-1, 8, x.shape[1]).mean(axis=1)


def _direct(arrays: dict[int, tuple[np.ndarray, np.ndarray]], fold: str) -> dict[str, float]:
    """The numbers of one seed computed with numpy from the made-up arrays: 2 Hz (rotor and four targets) and the
    four-target numbers at 0.25 Hz (block means of label and prediction)."""
    test = [arrays[p] for p in T.TEST_IDS[fold]]
    e = np.concatenate([yh - y for y, yh in test])
    eb = np.concatenate([_blocks(yh) - _blocks(y) for y, yh in test])
    return {"pooled_mse": float(np.mean(e[:, 0] ** 2)), "linf_max": float(np.abs(e[:, 0]).max()),
            "t4_pooled_mse": float(np.mean(e ** 2)), "t4_linf_max": float(np.abs(e).max()),
            "t4_pooled_mse@0.25": float(np.mean(eb ** 2)), "t4_linf_max@0.25": float(np.abs(eb).max())}


def _ladder(path: Path, f0: dict, tree=None, shift: dict | None = None) -> Path:
    """A made-up size-ladder record: f0-rest rows of every fold (``f0`` = {fold: {field: [3 values]}}) and, with
    ``tree``, the lsq and cold rows of the made-up folders (B' seed 0 as the ladder's early-stopped run: 330 epochs,
    other values)."""
    shift = shift or {}
    folds = {}
    for fold in FOLDS:
        meta, per, summ = {}, {}, {}
        per["f0-rest"] = [{"seed": s, "run": SL.run_name(T.VARIANT, fold, "oracle-f0rest", s),
                           **{k: f0[fold][k][s] for k in SL.READ_KEYS}} for s in SEEDS]
        summ["f0-rest"] = {k: {"values": v, "mean": float(np.mean(v)), "sd": float(np.std(v))}
                           for k, v in f0[fold].items()}
        meta.update({SL.run_name(T.VARIANT, fold, "oracle-f0rest", s): {"epochs_run": 800} for s in SEEDS})
        if tree is not None:
            for start in ("lsq", "cold"):
                rows = []
                for s in SEEDS:
                    d = _direct(tree["arrays"][(fold, start, s)], fold)
                    early = fold == "B_prime" and s == 0
                    rows.append({"seed": s, "run": T.folder_name(fold, start, s),
                                 **{k: d[k] + (1.0 if early else 0.0) + shift.get((fold, start, s, k), 0.0)
                                    for k in SL.READ_KEYS}})
                    meta[T.folder_name(fold, start, s)] = {"epochs_run": 330 if early else 800}
                per[start] = rows
        folds[fold] = {"fold": fold, "test_sessions": list(T.TEST_IDS[fold]),
                       "rungs": {"default": {"variant": T.VARIANT, "per_seed": per, "summary": summ}},
                       "metrics_meta": meta}
    path.write_text(json.dumps({"folds": folds}), encoding="utf-8")
    return path


def _f0_values(seed_base: float = 0.0) -> dict:
    """Made-up f0-rest per-seed values of every fold."""
    return {f: {"pooled_mse": _three(0.5 + i + seed_base, 0.05), "linf_max": _three(3.0 + i, 0.2),
                "t4_pooled_mse": _three(0.6 + i, 0.04), "t4_linf_max": _three(5.0 + 0.1 * i, 0.3)}
            for i, f in enumerate(FOLDS)}


def _bprime(path: Path, vals: dict | None = None, **edit) -> Path:
    """A made-up record of the B' read: every key of its ``NUMBERS``."""
    vals = vals or {k: _three(1.0 + 0.1 * i, 0.02 + 0.01 * i) for i, (k, *_) in enumerate(T.B.NUMBERS)}
    doc = {"fold": "B_prime", "seeds": [0, 1, 2], "test_sessions": [65, 72], "runs_root": "reports/runs_minep800",
           "runs": [{"seed": s, "primary": SL.run_name(T.VARIANT, "B_prime", "oracle", s)} for s in SEEDS],
           "folders": {str(s): {"meta": {"epochs_run": 800}} for s in SEEDS},
           "per_seed": {str(s): {k: v[s] for k, v in vals.items()} for s in SEEDS},
           "summary": {k: {"values": v, "mean": float(np.mean(v)), "sd": float(np.std(v))} for k, v in vals.items()}}
    doc.update(edit)
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def _round2(path: Path, tree, shift: dict | None = None) -> Path:
    """A made-up record: rotor MSE and L-inf of the lsq and cold folders of A' and B'."""
    shift = shift or {}
    doc = {}
    for fold in ("A_prime", "B_prime"):
        for start, tag in T.START_TAG.items():
            for field, label in T.ROUND2_LABEL.items():
                doc[f"{fold}/{tag}/{label}"] = {"rpos": [_direct(tree["arrays"][(fold, start, s)], fold)[field]
                                                         + shift.get((fold, start, s, field), 0.0) for s in SEEDS]}
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def _args(rc: Path, rab: Path, ladder: Path, bprime: Path, round2: Path, rep: Path) -> list[str]:
    rep.mkdir(parents=True, exist_ok=True)
    return ["--runs-root-c", str(rc), "--runs-root-ab", str(rab), "--ladder-json", str(ladder), "--bprime-json",
            str(bprime), "--round2-json", str(round2), "--reports-dir", str(rep)]


def _record(rep: Path) -> tuple[dict, str]:
    js = (rep / f"{T.OUT_STEM}.json").read_text(encoding="utf-8")
    md = (rep / f"{T.OUT_STEM}.md").read_text(encoding="utf-8")
    assert all(ord(ch) < 128 for ch in js) and all(ord(ch) < 128 for ch in md)          # ASCII only
    assert not list(rep.glob("*.tmp*"))
    return json.loads(js), md


# ------------------------------------------------------------------------------------------------
# printed form and constants
# ------------------------------------------------------------------------------------------------
def test_format_like_keeps_the_layout_and_the_decimals():
    assert T.format_like("0.50 +- 0.06", (0.49397, 0.051585)) == "0.49 +- 0.05"
    assert T.format_like("0.810 +- 0.019", (0.80768, 0.013013)) == "0.808 +- 0.013"
    assert T.format_like("7.11 [4.12, 10.11]", (7.0, 3.5, 10.554)) == "7.00 [3.50, 10.55]"
    assert T.format_like("0.713--0.931", (0.7, 0.95)) == "0.700--0.950"
    assert T.format_like("0.798 +- 0.045 / 7.12 +- 0.26", (0.8295, 0.082, 6.9047, 0.5652)) == \
        "0.830 +- 0.082 / 6.90 +- 0.57"
    with pytest.raises(ValueError):
        T.format_like("0.50 +- 0.06", (1.0,))


SUBMITTED_COMMIT = "b8b5bc5"          # the files of the submission (the manuscript's tables change in the revision)


def _submitted_tex() -> str:
    res = subprocess.run(["git", "-C", str(REPO_ROOT), "show", f"{SUBMITTED_COMMIT}:paper/symmetry/main.tex"],
                         capture_output=True, text=True, encoding="utf-8")
    if res.returncode != 0:
        pytest.skip(f"the submitted manuscript (commit {SUBMITTED_COMMIT}) is not available: {res.stderr.strip()}")
    return res.stdout


def test_constants_against_the_manuscript_and_the_b_prime_tool():
    """Every submitted cell, verdict sentence and published comparator is the text of paper/symmetry/main.tex as
    submitted (commit ``SUBMITTED_COMMIT``); the B' comparators are those of the B' read tool; the verdict function is
    the B' tool's."""
    tex = _submitted_tex()

    def latex(text: str, bold: bool = False) -> str:
        s = text.replace(" +- ", " $\\pm$ ")
        return f"\\textbf{{{s}}}" if bold else s

    for (fold, start, metric), (text, bold) in T.SUBMITTED_SOTA.items():
        assert latex(text, bold) in tex, (fold, start, metric)
    for text in T.SUBMITTED_NOTE_B.values():
        assert text in tex
    for sentence in T.SUBMITTED_VERDICT.values():
        assert sentence in tex
    for start, label in T.RULES_LABEL.items():
        for metrics in (("pm_mse", "pm_linf"), ("t4_mse", "t4_linf")):
            row = label + " & " + " & ".join(latex(T.SUBMITTED_RULES[(start, m, f)]) for f in FOLDS for m in metrics)
            assert row + " \\\\" in tex, row
    rows = {("C", "pm_mse"): ("rotor MSE [\\Ksq{}] & 2.2 & 2.2 & 10.4", (2.2, 2.2, 10.4)),
            ("C", "pm_linf"): ("rotor worst case \\Linf{} [K] & 4.1 & 6.7 & 24.3", (4.1, 6.7, 24.3)),
            ("C", "t4_mse"): ("four-target MSE [\\Ksq{}] & 1.15 & -- & --", (1.15,)),
            ("C", "t4_linf"): ("four-target worst case \\Linf{} [K] & 5.46 & -- & --", (5.46,)),
            ("A_prime", "pm_mse"): ("rotor MSE [\\Ksq{}] & 3.77 (text 3.63) & 4.34 & -- & --", (3.77, 4.34)),
            ("A_prime", "pm_linf"): ("rotor worst case \\Linf{} [K] & 5.7 (text 5.83) & 6.02 & -- & --", (5.7, 6.02)),
            ("A_prime", "t4_mse"): ("four-target MSE [\\Ksq{}] & -- & 2.87 & 3.18 $^{a}$ & 2.68", (2.87, 3.18, 2.68)),
            ("A_prime", "t4_linf"): ("four-target worst case \\Linf{} [K] & -- & 6.02 $^{a}$ & 5.84 & 10.16",
                                     (6.02, 5.84, 10.16)),
            ("B_prime", "t4_mse"): ("MSE [\\Ksq{}] & 0.903 $\\pm$ 0.13 & 1.07 $\\pm$ 0.08", (0.903, 1.07)),
            ("B_prime", "t4_linf"): ("worst case \\Linf{} [K] & 6.59 & 5.63 $\\pm$ 0.63", (6.59, 5.63))}
    for fold, metric, _, P, p in T.PUBLISHED:
        line, published = rows[(fold, metric)]
        assert line in tex, line
        assert P == min(published), (fold, metric)
    assert {(f, m): (P, p) for f, m, _, P, p in T.PUBLISHED}[("B_prime", "t4_mse")] == \
        (T.B.PFNDM_MSE_K2, T.B.PFNDM_MSE_SPREAD_K2)
    assert {(f, m): (P, p) for f, m, _, P, p in T.PUBLISHED}[("B_prime", "t4_linf")] == \
        (T.B.COMPLEXNDM_LINF_K, T.B.COMPLEXNDM_LINF_SPREAD_K)
    assert all(p is None for f, _, _, _, p in T.PUBLISHED if f != "B_prime")
    assert T.verdict is T.B.verdict
    assert len(T.cell_specs()) == 63 and len({c["id"] for c in T.cell_specs()}) == 63


# ------------------------------------------------------------------------------------------------
# identity checks of a folder
# ------------------------------------------------------------------------------------------------
IDENTITY_CASES = [
    # (fold, start, seed, writer options, extra step, expected text in the problems)
    ("A_prime", "lsq", 1, {"variant": "v3d-v1"}, None, ["variant 'v3d-v1'"]),
    ("A_prime", "lsq", 1, {"meta_variant": "v3d-v1"}, None, ["metrics.json", "variant 'v3d-v1'"]),
    ("C", "cold", 2, {"cfg_seed": 1}, None, ["seed 1 (expected 2)"]),
    ("C", "lsq", 0, {"epochs_run": 330}, None, ["epochs_run 330"]),
    ("A_prime", "cold", 0, {"min_epochs": 100}, None, ["min_epochs 100 (expected 800"]),
    ("C", "lsq", 1, {"min_epochs": 800}, None, ["min_epochs 800 (expected 100"]),
    ("B_prime", "lsq", 0, {"epochs_run": 330, "min_epochs": 100}, None, ["epochs_run 330", "min_epochs 100"]),
    ("A_prime", "lsq", 2, {}, "drop_preds", ["preds.npz missing (incomplete folder)"]),
    ("B_prime", "cold", 1, {}, "no_done", ["is not complete"]),
    ("A_prime", "cold", 1, {"test_ids": (60, 62)}, None, ["test aggregate over sessions [60, 62]"]),
]


@pytest.mark.parametrize("fold,start,seed,opts,step,want", IDENTITY_CASES)
def test_identity_checks_refuse(tmp_path, fold, start, seed, opts, step, want):
    root = tmp_path / "runs"
    _write_folder(root, fold, start, seed, **opts)
    if start == "cold" and step != "no_done":
        _done(root, fold, seed)
    if step == "drop_preds":
        (root / T.folder_name(fold, start, seed) / "preds.npz").unlink()
    ident, problems = T.folder_identity(root, fold, start, seed)
    assert ident is None and problems
    text = " | ".join(problems)
    for w in want:
        assert w in text, text


def test_identity_check_passes_and_returns_the_facts(tmp_path):
    root = tmp_path / "runs"
    _write_folder(root, "B_prime", "cold", 2)
    _done(root, "B_prime", 2)
    ident, problems = T.folder_identity(root, "B_prime", "cold", 2)
    assert problems == [] and ident["name"] == T.folder_name("B_prime", "cold", 2)
    assert ident["meta"]["epochs_run"] == 800 and ident["config"]["min_epochs"] == 800
    assert set(ident["splits"]) == {"test", "test@0.25Hz", "val"}
    assert T.folder_identity(root, "B_prime", "cold", 1) == (None, [f"{T.folder_name('B_prime', 'cold', 1)}: no "
                                                                   f"folder under {T.B.rel(root)}"])


# ------------------------------------------------------------------------------------------------
# end to end: every kind of cell against numpy
# ------------------------------------------------------------------------------------------------
def test_collect_every_cell_against_numpy(tree, tmp_path, capsys):
    f0 = _f0_values()
    a = _args(tree["rc"], tree["rab"], _ladder(tmp_path / "ladder.json", f0, tree), _bprime(tmp_path / "b.json"),
              _round2(tmp_path / "r2.json", tree), tmp_path / "rep")
    assert T.main(["collect", *a]) == 0
    rec, md = _record(tmp_path / "rep")
    out = capsys.readouterr().out
    assert md.strip() in out
    by = {c["id"]: c for c in rec["cells"]}
    assert rec["missing"] == [] and all(c["status"] == T.OK for c in rec["cells"])
    for fold in FOLDS:
        for start in ("lsq", "cold"):
            per = [_direct(tree["arrays"][(fold, start, s)], fold) for s in SEEDS]
            for metric in T.METRICS:                         # tab:rules: metrics.json, headline_row, ms (ddof 0)
                key = T.FIELD[metric] + ("@0.25" if fold == "B_prime" and metric.startswith("t4") else "")
                v = np.array([p[key] for p in per])
                c = by[f"rules.{start}.{metric}.{fold}"]
                assert c["values"]["per_seed"] == pytest.approx(v.tolist(), rel=1e-12)
                assert c["values"]["mean"] == pytest.approx(float(v.mean()), rel=1e-12)
                assert c["values"]["sd"] == pytest.approx(float(v.std(ddof=0)), rel=1e-9)
                assert c["printed"] == T.format_like(c["submitted"], (c["values"]["mean"], c["values"]["sd"]))
                assert c["source"]["folders"] == [T.folder_name(fold, start, s) for s in SEEDS]
        per = [_direct(tree["arrays"][(fold, "lsq", s)], fold) for s in SEEDS]
        for metric in T.SOTA_ROWS[fold]:                     # tab:sota lsq: seed mean [seed 95 % interval]
            if metric == "window":
                continue
            key = T.FIELD[metric] + ("@0.25" if fold == "B_prime" else "")
            v = np.array([p[key] for p in per])
            h = student_t.ppf(0.975, 2) * v.std(ddof=1) / math.sqrt(3)
            c = by[f"sota.{fold}.lsq.{metric}"]
            assert (c["values"]["mean"], c["values"]["lo"], c["values"]["hi"]) == \
                pytest.approx((v.mean(), v.mean() - h, v.mean() + h), rel=1e-12)
            assert c["printed"].endswith("]") and "[" in c["printed"] and not c["bold"]
    # note b: the session bootstrap, by its definition (seed-averaged per-session sse and n, sessions drawn with
    # replacement, 20,000 draws, generator seed 0, percentiles 2.5 and 97.5)
    for (fold, metric) in T.SUBMITTED_NOTE_B:
        cols = slice(0, 1) if metric == "pm_mse" else slice(0, 4)
        sse, n = [], []
        for p in sorted(T.TEST_IDS[fold]):
            es = []
            for s in SEEDS:
                y, yh = tree["arrays"][(fold, "lsq", s)][p]
                if fold == "B_prime":
                    y, yh = _blocks(y), _blocks(yh)
                es.append(float(np.sum((yh - y)[:, cols] ** 2)))
            sse.append(np.mean(es))
            n.append(float((yh - y)[:, cols].size))
        sse, n = np.array(sse), np.array(n)
        idx = np.random.default_rng(0).integers(0, len(sse), size=(20000, len(sse)))
        b = sse[idx].sum(1) / n[idx].sum(1)
        c = by[f"noteb.{fold}.{metric}"]
        assert (c["values"]["lo"], c["values"]["hi"]) == pytest.approx(
            (np.percentile(b, 2.5), np.percentile(b, 97.5)), rel=1e-12)
        assert "--" in c["printed"]
    # f0-rest from the records: C and A' from the ladder, B' from the B' read (never the ladder's B' rows)
    for fold in ("C", "A_prime"):
        for metric in T.METRICS:
            v = np.array(f0[fold][T.FIELD[metric]])
            for cid in (f"sota.{fold}.f0-rest.{metric}", f"rules.f0-rest.{metric}.{fold}"):
                assert by[cid]["values"]["mean"] == pytest.approx(float(v.mean()), rel=1e-15)
                assert by[cid]["values"]["sd"] == pytest.approx(float(v.std(ddof=0)), rel=1e-12)
    bdoc = json.loads((tmp_path / "b.json").read_text(encoding="utf-8"))
    for metric, key in T.BPRIME_KEY.items():
        assert by[f"rules.f0-rest.{metric}.B_prime"]["values"]["mean"] == bdoc["summary"][key]["mean"]
        assert "b.json" in by[f"rules.f0-rest.{metric}.B_prime"]["source"]["file"]
    w = by["sota.B_prime.f0-rest.window"]["values"]
    assert (w["mse"]["mean"], w["linf"]["sd"]) == (bdoc["summary"]["win_f0rest_mse_4t"]["mean"],
                                                  bdoc["summary"]["win_f0rest_linf_4t"]["sd"])
    w = by["sota.B_prime.lsq.window"]["values"]
    assert (w["mse"]["mean"], w["linf"]["mean"]) == (bdoc["summary"]["win_free_mse_4t"]["mean"],
                                                    bdoc["summary"]["win_free_linf_4t"]["mean"])
    # the cross-check: every compared value matches; the ladder's B' seed 0 (330 epochs, another run) is skipped
    cc = rec["cross_check"]
    assert cc["status"] == T.MATCH and cc["max_abs_diff"] < 1e-12
    assert cc["n_compared"] == 4 * 2 * (3 + 3 + 2) + 2 * 2 * 2 * 3
    assert sum("epochs_run 330" in n for n in cc["notes"]) == 2
    assert rec["folders"][T.folder_name("B_prime", "lsq", 0)]["meta"]["epochs_run"] == 800
    assert "## 3. Start-rule table" in md and "MISSING" not in md


# ------------------------------------------------------------------------------------------------
# verdicts and bold marks on made-up numbers
# ------------------------------------------------------------------------------------------------
def test_verdict_words_and_bold_marks(tmp_path, capsys):
    f0 = _f0_values()
    f0["C"]["pooled_mse"] = _three(1.0, 0.1)          # 2.2 - 1.0 = 1.2 > 0.1: lower, bold
    f0["C"]["linf_max"] = _three(4.0, 0.25)           # 4.1 - 4.0 = 0.1 <= 0.25: tie, not bold
    f0["C"]["t4_pooled_mse"] = _three(1.5, 0.1)       # 1.15 - 1.5 = -0.35 < -0.1: higher, the published value bold
    f0["C"]["t4_linf_max"] = _three(5.0, 0.5)         # 0.46 <= 0.5: tie
    vals = {k: _three(1.0, 0.05) for k, *_ in T.B.NUMBERS}
    vals["t4_mse_025hz"] = _three(0.85, 0.01)         # 0.903 - 0.85 = 0.053: > s, <= p 0.13: point, not bold
    vals["t4_linf_025hz"] = _three(4.8, 0.2)          # 5.63 - 4.8 = 0.83 > p 0.63: lower, bold
    vals["win_f0rest_mse_4t"] = _three(5.0, 0.01)     # far worse than pfNDM: still "none"
    empty = tmp_path / "empty"
    empty.mkdir()
    a = _args(empty, empty, _ladder(tmp_path / "ladder.json", f0), _bprime(tmp_path / "b.json", vals),
              tmp_path / "absent.json", tmp_path / "rep")
    assert T.main(["collect", *a]) == T.EXIT_MISSING              # every lsq and cold cell is missing here
    rec, md = _record(tmp_path / "rep")
    lab = {(v["fold"], v["metric"]): v for v in rec["verdicts"]}
    assert [lab[("C", m)]["label"] for m in T.METRICS] == ["lower", "tie", "higher", "tie"]
    assert [lab[("A_prime", m)]["label"] for m in T.METRICS] == ["lower"] * 4
    assert [lab[("B_prime", m)]["label"] for m in ("t4_mse", "t4_linf", "window")] == ["point", "lower", "none"]
    assert lab[("B_prime", "t4_mse")]["inside_published_spread"] is True
    assert lab[("C", "t4_mse")]["margin"] == pytest.approx(1.15 - 1.5)
    by = {c["id"]: c for c in rec["cells"]}
    assert [by[f"sota.C.f0-rest.{m}"]["bold"] for m in T.METRICS] == [True, False, False, False]
    assert lab[("C", "t4_mse")]["bold"] == "published" and lab[("C", "pm_linf")]["bold"] is None
    assert [by[f"sota.B_prime.f0-rest.{m}"]["bold"] for m in ("t4_mse", "t4_linf", "window")] == [False, True, False]
    assert not any(c["bold"] for c in rec["cells"] if c["start"] != "f0-rest" or c["table"] != "tab:sota")
    assert "**1.00 +- 0.10**" in md and "**GRU (dissertation): 1.15**" in md
    words = rec["verdict_words"]
    assert words["C"]["agrees"] is False and words["A_prime"]["agrees"] is True and words["B_prime"]["agrees"] is True
    assert [lab[("C", m)]["agrees"] for m in T.METRICS] == [True, False, False, True]
    assert "DIFFERS" in md and "expected rotor MSE lower" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------------
# a missing source, the cross-check, the plan stage
# ------------------------------------------------------------------------------------------------
def test_missing_source_is_reported_and_never_filled_from_another_source(tree, tmp_path):
    r = _copy_tree(tree, tmp_path)
    shutil.rmtree(r["rab"] / T.folder_name("A_prime", "cold", 1))
    (r["rc"] / T.folder_name("C", "lsq", 2) / "preds.npz").unlink()
    a = _args(r["rc"], r["rab"], _ladder(tmp_path / "ladder.json", _f0_values(), tree), tmp_path / "no_bprime.json",
              _round2(tmp_path / "r2.json", tree), tmp_path / "rep")
    assert T.main(["collect", *a]) == T.EXIT_MISSING
    rec, md = _record(tmp_path / "rep")
    by = {c["id"]: c for c in rec["cells"]}
    want_missing = ({f"rules.cold.{m}.A_prime" for m in T.METRICS}
                    | {f"rules.lsq.{m}.C" for m in T.METRICS} | {f"sota.C.lsq.{m}" for m in T.METRICS}
                    | {"noteb.C.pm_mse", "noteb.C.t4_mse"}
                    | {f"rules.f0-rest.{m}.B_prime" for m in T.METRICS}
                    | {"sota.B_prime.f0-rest.t4_mse", "sota.B_prime.f0-rest.t4_linf", "sota.B_prime.f0-rest.window",
                       "sota.B_prime.lsq.window"})
    assert set(rec["missing"]) == want_missing
    for cid in want_missing:
        assert by[cid]["status"] == T.MISSING and by[cid]["printed"] is None and by[cid]["values"] is None
        assert by[cid]["reason"]
    assert "no folder" in by["rules.cold.pm_mse.A_prime"]["reason"]
    assert "preds.npz missing" in by["sota.C.lsq.pm_mse"]["reason"]
    assert "no_bprime.json" in by["rules.f0-rest.pm_mse.B_prime"]["reason"]
    # the ladder holds f0-rest rows of B' too: they are never used
    assert by["rules.f0-rest.pm_mse.B_prime"]["source"]["file"].endswith("no_bprime.json")
    lab = {(v["fold"], v["metric"]): v["label"] for v in rec["verdicts"]}
    assert lab[("B_prime", "t4_mse")] == "missing" and lab[("B_prime", "window")] == "none"
    assert all(by[c]["status"] == T.OK for c in ("rules.lsq.pm_mse.A_prime", "rules.cold.pm_mse.C",
                                                 "sota.A_prime.lsq.t4_mse", "sota.C.f0-rest.pm_mse"))
    assert md.count("MISSING") >= len(want_missing) and "## 5. Missing cells" in md
    assert rec["exit_code"] == T.EXIT_MISSING


def test_cross_check_mismatch_exits_3(tree, tmp_path, capsys):
    a = _args(tree["rc"], tree["rab"], _ladder(tmp_path / "ladder.json", _f0_values(), tree),
              _bprime(tmp_path / "b.json"),
              _round2(tmp_path / "r2.json", tree, {("B_prime", "cold", 0, "linf_max"): 0.01}), tmp_path / "rep")
    assert T.main(["collect", *a]) == T.EXIT_MISMATCH == 3
    rec, md = _record(tmp_path / "rep")
    bad = [r for r in rec["cross_check"]["rows"] if r["result"] == T.MISMATCH]
    assert [(r["fold"], r["start"], r["seed"], r["field"]) for r in bad] == [("B_prime", "cold", 0, "linf_max")]
    assert bad[0]["value"] - bad[0]["got"] == pytest.approx(0.01)
    assert rec["missing"] == [] and "MISMATCH" in md and "cross-check MISMATCH" in capsys.readouterr().out
    # a difference inside half a unit of the third decimal is a match
    a2 = _args(tree["rc"], tree["rab"], _ladder(tmp_path / "ladder2.json", _f0_values(), tree,
                                                {("C", "lsq", 1, "t4_pooled_mse"): 4e-4}),
               _bprime(tmp_path / "b.json"), _round2(tmp_path / "r2b.json", tree), tmp_path / "rep2")
    assert T.main(["collect", *a2]) == 0


def test_plan_stage_opens_nothing(tree, tmp_path, monkeypatch, capsys):
    def boom(*a, **k):
        raise AssertionError("a file was opened by the plan stage")

    class NoJson:
        loads = staticmethod(boom)

    monkeypatch.setattr(T, "json", NoJson)
    for mod, fn in ((T.ens, "load_preds"), (T.SL, "check_folder_spec"), (T.CF, "run_set_complete"),
                    (T.SL, "read_config_facts")):
        monkeypatch.setattr(mod, fn, boom)
    a = _args(tree["rc"], tree["rab"], tmp_path / "ladder.json", tmp_path / "b.json", tmp_path / "r2.json",
              tmp_path / "rep")
    assert T.main(["plan", *a]) == 0
    out = capsys.readouterr().out
    assert T.folder_name("B_prime", "cold", 2) in out and "| yes |" in out and "ABSENT" in out
    assert "expected tie" in out and "63 cells" in out
    assert not (tmp_path / "rep" / f"{T.OUT_STEM}.json").exists()


# ------------------------------------------------------------------------------------------------
# the tracked records of this worktree: the declared-start cells and their verdict words
# ------------------------------------------------------------------------------------------------
LADDER = REPO_ROOT / "reports" / "step17_size_ladder.json"
BPRIME = REPO_ROOT / "reports" / "step25_headline_bprime.json"


@pytest.mark.skipif(not (LADDER.exists() and BPRIME.exists()), reason="tracked records missing")
def test_tracked_records_give_the_declared_start_cells_of_the_plan(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    a = _args(empty, empty, LADDER, BPRIME, tmp_path / "absent.json", tmp_path / "rep")
    assert T.main(["collect", *a]) == T.EXIT_MISSING                # no run folder here: lsq and cold missing
    rec, md = _record(tmp_path / "rep")
    by = {c["id"]: c for c in rec["cells"]}

    def ms(cid: str, nd: int) -> str:
        v = by[cid]["values"]
        return f"{v['mean']:.{nd}f} +- {v['sd']:.{nd}f}"

    plan = {("C", "pm_mse", 2): "0.49 +- 0.05", ("C", "pm_linf", 2): "3.25 +- 0.23",
            ("C", "t4_mse", 3): "0.579 +- 0.047", ("C", "t4_linf", 2): "5.05 +- 0.42",
            ("A_prime", "pm_mse", 2): "1.07 +- 0.05", ("A_prime", "pm_linf", 2): "5.52 +- 0.15",
            ("A_prime", "t4_mse", 3): "0.950 +- 0.040", ("A_prime", "t4_linf", 2): "5.55 +- 0.19",
            ("B_prime", "t4_mse", 3): "0.808 +- 0.013", ("B_prime", "t4_linf", 2): "4.80 +- 0.20",
            ("B_prime", "pm_mse", 2): "0.76 +- 0.09", ("B_prime", "pm_linf", 2): "4.40 +- 0.09"}
    for (fold, metric, nd), text in plan.items():
        assert ms(f"rules.f0-rest.{metric}.{fold}", nd) == text, (fold, metric)
    assert by["sota.C.f0-rest.t4_mse"]["printed"] == "0.58 +- 0.05"             # the submitted cell's decimals
    assert by["sota.B_prime.f0-rest.window"]["printed"] == "0.829 +- 0.082 / 6.90 +- 0.57"
    assert by["sota.B_prime.lsq.window"]["printed"] == "0.761 +- 0.008 / 4.80 +- 0.20"
    lab = {(v["fold"], v["metric"]): v for v in rec["verdicts"]}
    assert [lab[("C", m)]["label"] for m in T.METRICS] == ["lower", "lower", "lower", "tie"]
    assert [lab[("A_prime", m)]["label"] for m in T.METRICS] == ["lower"] * 4
    assert [lab[("B_prime", m)]["label"] for m in ("t4_mse", "t4_linf", "window")] == ["point", "lower", "none"]
    assert all(w["agrees"] for w in rec["verdict_words"].values())
    assert [by[f"sota.C.f0-rest.{m}"]["bold"] for m in T.METRICS] == [True, True, True, False]
    assert [by[f"sota.B_prime.f0-rest.{m}"]["bold"] for m in ("t4_mse", "t4_linf")] == [False, True]
    assert {c["id"] for c in rec["cells"] if c["status"] != T.OK} == {
        c["id"] for c in rec["cells"] if c["start"] in ("lsq", "cold") and c["kind"] != "window"}
