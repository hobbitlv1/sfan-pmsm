"""Step 25: ``scripts/25_headline_bprime_read.py``, the one read of fold B' of the headline form
under the declared start. Synthetic arrays and made-up folders only: no model, no run folder of the record, no
session 65 or 72 of the dataset (the session numbers appear only as labels of made-up arrays).

Covered: the verdict rule on a table of made-up cases (every branch, both boundaries, the precedence of
"tie", the window case without touching a number), the manifest and checksum checks, the plan-heading check, the seed
statistics against numpy, the cross-check (match, mismatch, not available), the read marker (written before any
metric file is opened, a second read refuses, an unfinished read is reported), the end-to-end read on made-up
metrics files with a synthetic window protocol (exit 0 on a match, exit 3 and a MISMATCH record on a mismatch), and
the write stage (refused after a marker, existing folders never rewritten)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from thermal.data.load import REPO_ROOT, TARGET_COLUMNS
from thermal.eval.ensemble import headline_row
from thermal.eval.evaluate import EvalProfile, evaluate_predictions
from thermal.train.logging import _jsonable

torch.set_num_threads(2)


def _load():
    name = "step25_headline_bprime_read_under_test"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / "25_headline_bprime_read.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


T = _load()
SPLITS_JSON = REPO_ROOT / "data" / "processed" / "splits.json"
needs_splits = pytest.mark.skipif(not SPLITS_JSON.exists(), reason="data/processed/splits.json missing")


# ------------------------------------------------------------------------------------------------
# the verdict rule
# ------------------------------------------------------------------------------------------------
# (m, s, P, p, label, inside); binary fractions, so every boundary is exact
VERDICT_CASES = [
    (0.75, 0.25, 1.0, None, "tie", None),          # margin = +s: tie (boundary)
    (1.25, 0.25, 1.0, None, "tie", None),          # margin = -s: tie (boundary)
    (1.0, 0.0, 1.0, 0.5, "tie", True),             # margin 0 = s 0: tie
    (0.875, 0.25, 1.0, 0.5, "tie", True),          # inside s and inside p: tie has precedence over point
    (0.5, 0.25, 1.0, 0.5, "point", True),          # margin = p > s: point (boundary of p)
    (0.625, 0.25, 1.0, 0.5, "point", True),        # s < margin < p: point
    (0.25, 0.25, 1.0, 0.5, "lower", False),        # margin > p: lower
    (0.5, 0.25, 1.0, None, "lower", None),         # margin > s, no published spread: lower
    (1.5, 0.25, 1.0, 0.5, "higher", True),         # margin = -p < -s: higher, inside the spread
    (2.0, 0.25, 1.0, 0.5, "higher", False),        # higher, outside the spread
    (2.0, 0.25, 1.0, None, "higher", None),        # higher, no spread
    (math.nan, 0.25, 1.0, 0.5, "n/a", None),       # not finite: no rule applies
    (0.5, math.inf, 1.0, 0.5, "n/a", None),
]


@pytest.mark.parametrize("m,s,P,p,label,inside", VERDICT_CASES)
def test_verdict_table(m, s, P, p, label, inside):
    v = T.verdict(m, s, P, p)
    assert v["label"] == label
    assert v["inside_published_spread"] == inside
    if label != "n/a":
        assert v["margin"] == P - m


def test_verdict_reproduces_the_submitted_b_prime_cells():
    """the specification: "Applied to the submitted numbers these rules reproduce every verdict cell of the submitted table"
    (fold B': MSE 0.810 +- 0.019 against pfNDM, point; worst case 4.69 +- 0.25 against complexNDM, lower)."""
    assert T.verdict(0.810, 0.019, T.PFNDM_MSE_K2, T.PFNDM_MSE_SPREAD_K2)["label"] == "point"
    assert T.verdict(4.69, 0.25, T.COMPLEXNDM_LINF_K, T.COMPLEXNDM_LINF_SPREAD_K)["label"] == "lower"
    assert (T.PFNDM_MSE_K2, T.PFNDM_MSE_SPREAD_K2, T.COMPLEXNDM_LINF_K, T.COMPLEXNDM_LINF_SPREAD_K) == \
        (0.903, 0.13, 5.63, 0.63)


class _Untouchable:
    """Any arithmetic, comparison or conversion raises: proves that a value is never looked at."""

    def _boom(self, *a, **k):
        raise AssertionError("a number of the window cell was looked at")

    __float__ = __int__ = __index__ = __bool__ = __abs__ = __neg__ = _boom
    __add__ = __radd__ = __sub__ = __rsub__ = __mul__ = __rmul__ = __truediv__ = __rtruediv__ = _boom
    __lt__ = __le__ = __gt__ = __ge__ = __eq__ = __ne__ = _boom
    __hash__ = None


def test_verdict_window_is_none_without_looking_at_numbers():
    x = _Untouchable()
    v = T.verdict(x, x, x, x, window=True)
    assert v["label"] == "none" and v["margin"] is None
    labels = [c["label"] for c in T.verdicts_of({"t4_mse_025hz": {"mean": 0.5, "sd": 0.25},
                                                 "t4_linf_025hz": {"mean": 5.0, "sd": 0.25}})]
    assert labels[-1] == "none" and len(labels) == 3


# ------------------------------------------------------------------------------------------------
# manifest, plan heading, seed statistics, cross-check (pure)
# ------------------------------------------------------------------------------------------------
def _manifest_doc(model: dict[int, str] | None = None, f0: dict[int, str] | None = None) -> dict:
    model = model or {s: hashlib.md5(f"m{s}".encode()).hexdigest() for s in (0, 1, 2)}
    f0 = f0 or {s: hashlib.sha256(f"f{s}".encode()).hexdigest() for s in (1, 2)}
    return {"f0_sha256": {str(s): v for s, v in f0.items()}, "model_md5": {str(s): v for s, v in model.items()}}


def test_manifest_parsing(tmp_path):
    good = tmp_path / "good.json"
    doc = _manifest_doc()
    doc["model_md5"]["0"] = doc["model_md5"]["0"].upper()                   # case does not matter
    good.write_text(json.dumps(doc), encoding="utf-8")
    m = T.load_manifest(good)
    assert sorted(m["f0_sha256"]) == [1, 2] and sorted(m["model_md5"]) == [0, 1, 2]
    assert m["model_md5"][0] == doc["model_md5"]["0"].lower()
    bad_cases = {
        "missing seed": lambda d: d["model_md5"].pop("2"),
        "extra seed": lambda d: d["f0_sha256"].__setitem__("0", "0" * 64),
        "extra key": lambda d: d.__setitem__("other", {}),
        "short digest": lambda d: d["model_md5"].__setitem__("1", "abc"),
        "not hex": lambda d: d["f0_sha256"].__setitem__("1", "z" * 64),
        "md5 in place of sha256": lambda d: d["f0_sha256"].__setitem__("2", "a" * 32),
    }
    for what, edit in bad_cases.items():
        d = _manifest_doc()
        edit(d)
        p = tmp_path / "bad.json"
        p.write_text(json.dumps(d), encoding="utf-8")
        with pytest.raises(ValueError, match="manifest"):
            T.load_manifest(p)
    (tmp_path / "nojson.json").write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="manifest"):
        T.load_manifest(tmp_path / "nojson.json")


def test_plan_heading(tmp_path):
    ok = tmp_path / "plan_ok.md"
    ok.write_text("## 71. x\n\n### 71.12 Addendum (a)\n\ntext\n\n### 71.13 Addendum: y\n",
                  encoding="utf-8")
    assert T.plan_heading_present(ok)
    for text in ("## 71. x\n### 71.12 Addendum\n", "the 71.13 Addendum is cited in prose: ### 71.13 Addendum\n",
                 "#### 71.13 Addendum\n", ""):
        p = tmp_path / "plan_bad.md"
        p.write_text(text, encoding="utf-8")
        assert not T.plan_heading_present(p), text


def test_seed_summary_against_numpy():
    rng = np.random.default_rng(3)
    per_seed = {s: {k: float(rng.normal(1.0, 0.3)) for k, *_ in T.NUMBERS} for s in (2, 0, 1)}
    S = T.seed_summary(per_seed)
    assert set(S) == {k for k, *_ in T.NUMBERS}
    for k in S:
        v = np.array([per_seed[s][k] for s in (0, 1, 2)])
        assert S[k]["values"] == v.tolist()
        assert S[k]["mean"] == pytest.approx(float(np.mean(v)), rel=1e-15, abs=0)
        assert S[k]["sd"] == pytest.approx(float(np.std(v, ddof=0)), rel=1e-12, abs=0)    # population form
        assert S[k]["sd"] != pytest.approx(float(np.std(v, ddof=1)), rel=1e-6)


def _ladder_rows(new: dict[int, dict[str, float]], shift: dict[tuple[int, str], float] | None = None) -> dict:
    shift = shift or {}
    return {s: {"seed": s, "run": f"run{s}", **{f: new[s][k] + shift.get((s, f), 0.0) for k, f, _ in T.CROSS_KEYS}}
            for s in new}


def test_cross_check_logic():
    new = {s: {"pm_mse_2hz": 1.0 + s, "pm_linf_2hz": 4.0 + s, "t4_mse_2hz": 0.9 + s, "t4_linf_2hz": 5.0 + s}
           for s in (0, 1, 2)}
    assert T.cross_check(new, _ladder_rows(new))["status"] == T.MATCH
    # inside half a unit of the printed decimal: a match (3 decimals for the 4-target MSE, 2 for the others)
    near = T.cross_check(new, _ladder_rows(new, {(1, "t4_pooled_mse"): 0.0004, (2, "linf_max"): -0.004}))
    assert near["status"] == T.MATCH
    far = T.cross_check(new, _ladder_rows(new, {(2, "t4_pooled_mse"): 0.0006}))
    assert far["status"] == T.MISMATCH
    bad = [r for r in far["rows"] if r["result"] == T.MISMATCH]
    assert [(r["seed"], r["key"]) for r in bad] == [(2, "t4_mse_2hz")]
    assert bad[0]["ladder"] == pytest.approx(2.9006) and bad[0]["new"] == pytest.approx(2.9)
    # seed 0 is never compared (its run differs from the ladder's early-stopped run)
    assert T.cross_check(new, _ladder_rows(new, {(0, "pooled_mse"): 5.0}))["status"] == T.MATCH
    assert {r["seed"] for r in far["rows"]} == {1, 2}
    assert T.cross_check(new, None)["status"] == T.NOT_AVAILABLE
    assert T.cross_check(new, {0: _ladder_rows(new)[0], 1: _ladder_rows(new)[1]})["status"] == T.NOT_AVAILABLE


# ------------------------------------------------------------------------------------------------
# made-up folders
# ------------------------------------------------------------------------------------------------
def _write(p: Path, data: bytes | str) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, str):
        p.write_text(data, encoding="utf-8")
    else:
        p.write_bytes(data)
    return p


def _f0_info(it: dict) -> dict:
    return {"base_run": it["primary"], "fold": "B_prime", "seed": it["seed"], "cv_group": None,
            "train_ids": T.L17.distill_ids("B_prime"), "excluded_ids": [65, 72],
            "f0_config": T.L17.recipe_config(T.L17.rungs()["default"]).to_dict(), "n_params": 443}


def _config_yaml(seed: int) -> str:
    tau = [30.0] + [float(x) for x in np.geomspace(30.0, 2400.0, 8)[1:-1]] + [2400.0]
    return yaml.safe_dump({"spec": {"variant": "v3d-rpos", "fold": "B_prime", "seed": seed,
                                    "model_yaml": "configs/model/sfan_v3d_rpos.yaml"},
                           "model_config": {"K": 8, "J": 6, "loss_hidden": 16, "dense_hidden": None,
                                            "R_init_total_k": 16.0, "tau0_init_s": tau}})


def _synthetic_metrics(seed: int) -> tuple[dict, dict[int, tuple[np.ndarray, np.ndarray]]]:
    """metrics.json of a made-up evaluation folder: evaluate_predictions on random arrays labelled 65 and 72 (lengths
    not multiples of 8), the B' decimation {"test": 8}; returns the document and the arrays."""
    rng = np.random.default_rng(10 + seed)
    arrays, profs, preds = {}, [], {}
    for pid, n in ((65, 3001), (72, 2803)):
        y = 40.0 + np.cumsum(rng.normal(0, 0.05, size=(n, 4)), axis=0)
        yhat = y + rng.normal(0, 0.8 + 0.1 * seed, size=(n, 4))
        arrays[pid] = (y, yhat)
        profs.append(EvalProfile(pid, "test", y, "near_coolant", None))
        preds[pid] = yhat
    _, summary = evaluate_predictions(preds, profs, TARGET_COLUMNS, decimate_splits={"test": 8})
    doc = {"variant": "v3d-rpos", "fold": "B_prime", "seed": seed, "init": "oracle-f0rest",
           "param_counts": {"total": 1355}, "n_state": 73, "targets": list(TARGET_COLUMNS), "splits": summary}
    return doc, arrays


def _tree(root: Path, metrics: str = "real", eval_seeds=(0, 1, 2)) -> dict:
    """A made-up repository corner: runs root, initializer folder, evaluation folders (``eval_seeds``), reports
    folder, plan file, manifest. ``metrics``: 'real' = synthetic metrics.json files, 'sentinel' = a file that is not
    JSON (any parse of it fails)."""
    runs, f0d, reports = root / "runs", root / "runs" / "_step11_f0", root / "reports"
    reports.mkdir(parents=True)
    plan = _write(root / "plan.md", "## 71. headline\n\n### 71.13 Addendum: decisions\n")
    model_md5, f0_sha = {}, {}
    arrays = {}
    for it in T.run_items():
        s = it["seed"]
        prim, f0 = runs / it["primary"], f0d / it["f0"]
        _write(prim / "done.json", json.dumps({"epochs_run": 800}))
        mbytes = f"model of seed {s}".encode() * 50
        _write(prim / "model.pt", mbytes)
        _write(prim / "config.yaml", _config_yaml(s))
        _write(prim / "metrics.json", "{}")
        _write(prim / "preds.npz", b"")
        fbytes = f"f0 of seed {s}".encode() * 20
        info = json.dumps(_f0_info(it), indent=1)
        _write(f0 / "f0.pt", fbytes)
        _write(f0 / "f0_info.json", info)
        _write(f0 / "log.csv", "it,loss\n")
        model_md5[s] = hashlib.md5(mbytes).hexdigest()
        f0_sha[s] = hashlib.sha256(fbytes).hexdigest()
        if s in eval_seeds:
            ev = runs / it["out"]
            _write(ev / "config.yaml", _config_yaml(s))
            if metrics == "real":
                doc, arrays[s] = _synthetic_metrics(s)
                _write(ev / "metrics.json", json.dumps(_jsonable(doc)))
            else:
                _write(ev / "metrics.json", "NOT JSON: never opened before the marker")
            _write(ev / "per_profile.csv", "")
            _write(ev / "preds.npz", b"")
            _write(ev / "f0_info.json", info)
            _write(ev / "f0.pt", fbytes)
            _write(ev / "model.pt", mbytes)
    manifest = _write(root / "manifest.json", json.dumps(_manifest_doc(model_md5, {1: f0_sha[1], 2: f0_sha[2]})))
    args = ["--runs-root", str(runs), "--f0-dir", str(f0d), "--reports-dir", str(reports), "--plan-file", str(plan),
            "--manifest", str(manifest)]
    return {"runs": runs, "f0": f0d, "reports": reports, "plan": plan, "manifest": manifest, "args": args,
            "arrays": arrays, "marker": reports / T.MARKER_NAME, "out_json": reports / f"{T.OUT_STEM}.json",
            "out_md": reports / f"{T.OUT_STEM}.md"}


def _fake_window(P, it, log_=None):
    """Synthetic window rows built by the step-9c functions (no model)."""
    pf = T.pfndm()
    r = np.random.default_rng(100 + it["seed"])
    rows = {}
    for row in ("free", "f0rest"):
        e = {pid: pf.errors_from_blocks(np.arange(w) + 16, r.normal(0, 1.0, size=(w, 128, 4)), np.zeros((w, 128, 4)))
             for pid, w in ((65, 5), (72, 3))}
        rows[row] = {"pooled": pf.pooled_metrics(e), "sessions": {str(q): pf.pooled_metrics({q: x})
                                                                  for q, x in e.items()}}
    return {"run": it["primary"], "seed": it["seed"], "rows": rows, "n_windows": {"65": 5, "72": 3}}


def _expected(arrays: dict[int, tuple[np.ndarray, np.ndarray]]) -> dict[str, float]:
    """The folder numbers computed directly with numpy from the made-up arrays."""
    e2 = np.concatenate([yh - y for y, yh in arrays.values()])
    blocks = []
    for y, yh in arrays.values():
        n = (y.shape[0] // 8) * 8
        blocks.append(yh[:n].reshape(-1, 8, 4).mean(1) - y[:n].reshape(-1, 8, 4).mean(1))
    eb = np.concatenate(blocks)
    return {"pm_mse_2hz": float(np.mean(e2[:, 0] ** 2)), "pm_linf_2hz": float(np.abs(e2[:, 0]).max()),
            "t4_mse_2hz": float(np.mean(e2 ** 2)), "t4_linf_2hz": float(np.abs(e2).max()),
            "t4_mse_025hz": float(np.mean(eb ** 2)), "t4_linf_025hz": float(np.abs(eb).max())}


# ------------------------------------------------------------------------------------------------
# check
# ------------------------------------------------------------------------------------------------
@needs_splits
def test_check_passes_and_names_every_failure(tmp_path, capsys):
    t = _tree(tmp_path / "ok", metrics="sentinel")
    assert T.main(["check", *t["args"]]) == 0
    # (c) a wrong initializer checksum (seed 1) and a wrong model checksum (seed 0)
    t2 = _tree(tmp_path / "c", metrics="sentinel")
    it1, it0 = T.run_items()[1], T.run_items()[0]
    (t2["f0"] / it1["f0"] / "f0.pt").write_bytes(b"another initializer")
    (t2["runs"] / it0["primary"] / "model.pt").write_bytes(b"another model")
    capsys.readouterr()
    assert T.main(["check", *t2["args"]]) == 1
    out = capsys.readouterr().out
    assert f"(c) {it1['f0']}/f0.pt SHA-256" in out and f"(c) {it0['primary']}/model.pt MD5" in out
    assert f"(e) {it1['out']}/f0.pt is not a byte copy" in out
    (t2["runs"] / it0["out"] / "model.pt").write_bytes(b"another model")      # the copy in the evaluation folder
    capsys.readouterr()
    assert T.main(["check", *t2["args"]]) == 1
    assert f"(e) {it0['out']}/model.pt MD5" in capsys.readouterr().out
    # (a) no heading, (b) a record of another run, (c) no manifest
    t3 = _tree(tmp_path / "ab", metrics="sentinel")
    t3["plan"].write_text("### 71.12 Addendum\n", encoding="utf-8")
    it2 = T.run_items()[2]
    info = json.loads((t3["f0"] / it2["f0"] / "f0_info.json").read_text(encoding="utf-8"))
    info["base_run"] = it1["primary"]
    (t3["f0"] / it2["f0"] / "f0_info.json").write_text(json.dumps(info), encoding="utf-8")
    capsys.readouterr()
    assert T.main(["check", *t3["args"][:-2]]) == 1
    out = capsys.readouterr().out
    assert "(a) " in out and "(b) f0 of " + it2["primary"] in out and "(c) no manifest given" in out
    # an incomplete evaluation folder fails, an absent one does not
    t4 = _tree(tmp_path / "e", metrics="sentinel", eval_seeds=(1, 2))
    assert T.main(["check", *t4["args"]]) == 0
    (t4["runs"] / it1["out"] / "preds.npz").unlink()
    assert T.main(["check", *t4["args"]]) == 1


# ------------------------------------------------------------------------------------------------
# the read marker
# ------------------------------------------------------------------------------------------------
@needs_splits
def test_marker_is_written_before_any_metric_file_and_a_second_read_refuses(tmp_path, monkeypatch, capsys):
    t = _tree(tmp_path, metrics="sentinel")
    opened = []

    def boom(path):
        opened.append(Path(path).name)
        assert t["marker"].exists(), "a metric file was opened before the read marker"
        raise RuntimeError("the metric loader was reached")

    monkeypatch.setattr(T, "load_metrics", boom)
    with pytest.raises(RuntimeError, match="metric loader was reached"):
        T.main(["read", *t["args"]])
    assert opened == ["metrics.json"]
    assert t["marker"].exists() and not t["out_json"].exists() and not t["out_md"].exists()
    mk = json.loads(t["marker"].read_text(encoding="utf-8"))
    assert mk["status"] == "started" and mk["host"] and mk["time"]
    assert mk["evaluation_folders"] == [it["out"] for it in T.run_items()]
    assert sorted(mk["checksums"]) == ["0", "1", "2"]
    assert mk["checksums"]["1"]["f0_sha256"] == mk["manifest"]["f0_sha256"]["1"]
    assert not list(t["reports"].glob("*.tmp*"))
    before = t["marker"].read_bytes()
    capsys.readouterr()
    assert T.main(["read", *t["args"]]) == 1                    # refused: the read is made once
    out = capsys.readouterr().out
    assert "UNFINISHED" in out and opened == ["metrics.json"]
    assert t["marker"].read_bytes() == before
    assert T.main(["check", *t["args"]]) == 1
    assert T.main(["write", *t["args"]]) == 1


def test_create_marker_never_replaces(tmp_path):
    p = tmp_path / "m.json"
    T.create_marker(p, {"a": 1})
    with pytest.raises(T.MarkerExists):
        T.create_marker(p, {"a": 2})
    assert json.loads(p.read_text(encoding="utf-8")) == {"a": 1}
    assert sorted(x.name for x in tmp_path.iterdir()) == ["m.json"]


# ------------------------------------------------------------------------------------------------
# the read, end to end on made-up metrics files (window protocol synthetic)
# ------------------------------------------------------------------------------------------------
def _ladder_json(path: Path, arrays_by_seed: dict, shift: dict[tuple[int, str], float] | None = None) -> None:
    shift = shift or {}
    rows = []
    for s in (0, 1, 2):
        doc, _ = _synthetic_metrics(s)
        h = headline_row(doc["splits"], "test")
        rows.append({"seed": s, "run": f"sfan__v3d-rpos__B_prime__oracle-f0rest__dg-slew1__s{s}",
                     **{f: float(h[f]) + shift.get((s, f), 0.0)
                        for f in ("pooled_mse", "linf_max", "t4_pooled_mse", "t4_linf_max")}})
    rows[0]["pooled_mse"] += 1.0                                # seed 0: the ladder's other run, never compared
    path.write_text(json.dumps({"folds": {"B_prime": {"rungs": {"default": {"per_seed": {"f0-rest": rows}}}}}}),
                    encoding="utf-8")


@needs_splits
def test_read_end_to_end_match(tmp_path, monkeypatch, capsys):
    t = _tree(tmp_path)
    _ladder_json(t["reports"] / T.LADDER_JSON_NAME, t["arrays"])
    monkeypatch.setattr(T, "window_seed", _fake_window)
    capsys.readouterr()
    assert T.main(["read", *t["args"]]) == 0
    out = capsys.readouterr().out
    rec = json.loads(t["out_json"].read_text(encoding="utf-8"))
    assert t["out_md"].read_text(encoding="utf-8").strip() in out              # the Markdown is printed
    assert rec["cross_check"]["status"] == T.MATCH and len(rec["cross_check"]["rows"]) == 8
    for s in (0, 1, 2):
        want = _expected(t["arrays"][s])
        got = rec["per_seed"][str(s)]
        for k, v in want.items():
            assert got[k] == pytest.approx(v, rel=1e-12, abs=1e-12), (s, k)
        w = _fake_window(None, T.run_items()[s])["rows"]
        assert got["win_f0rest_mse_4t"] == pytest.approx(w["f0rest"]["pooled"]["mse_4t"], rel=1e-15)
        assert got["win_free_linf_4t"] == pytest.approx(w["free"]["pooled"]["linf_4t"], rel=1e-15)
    for k, *_ in T.NUMBERS:
        v = np.array([rec["per_seed"][str(s)][k] for s in (0, 1, 2)])
        assert rec["summary"][k]["mean"] == pytest.approx(float(v.mean()), rel=1e-14)
        assert rec["summary"][k]["sd"] == pytest.approx(float(v.std(ddof=0)), rel=1e-12)
    S = rec["summary"]
    labels = {v["cell"]: v["label"] for v in rec["verdicts"]}
    assert labels[T.WINDOW_CELL] == "none"
    assert labels["MSE (four targets, 0.25 Hz)"] == T.verdict(S["t4_mse_025hz"]["mean"], S["t4_mse_025hz"]["sd"],
                                                             0.903, 0.13)["label"]
    assert labels["worst case (four targets, 0.25 Hz)"] == T.verdict(S["t4_linf_025hz"]["mean"],
                                                                    S["t4_linf_025hz"]["sd"], 5.63, 0.63)["label"]
    assert T.main(["read", *t["args"]]) == 1                    # the second read refuses
    md = t["out_md"].read_text(encoding="utf-8")
    assert all(ord(c) < 128 for c in md) and all(ord(c) < 128 for c in t["out_json"].read_text(encoding="utf-8"))


@needs_splits
def test_read_end_to_end_mismatch_exits_3(tmp_path, monkeypatch, capsys):
    t = _tree(tmp_path)
    _ladder_json(t["reports"] / T.LADDER_JSON_NAME, t["arrays"], {(2, "linf_max"): 0.02})
    monkeypatch.setattr(T, "window_seed", _fake_window)
    assert T.main(["read", *t["args"]]) == T.EXIT_MISMATCH == 3
    rec = json.loads(t["out_json"].read_text(encoding="utf-8"))
    cc = rec["cross_check"]
    assert cc["status"] == T.MISMATCH
    bad = [r for r in cc["rows"] if r["result"] == T.MISMATCH]
    assert [(r["seed"], r["key"]) for r in bad] == [(2, "pm_linf_2hz")]
    assert bad[0]["ladder"] - bad[0]["new"] == pytest.approx(0.02)
    assert "MISMATCH" in t["out_md"].read_text(encoding="utf-8")
    assert t["marker"].exists()
    assert T.main(["read", *t["args"]]) == 1                    # the read counts as made: nothing is retried


# ------------------------------------------------------------------------------------------------
# the write stage (the ladder's writer replaced: no model is evaluated here)
# ------------------------------------------------------------------------------------------------
@needs_splits
def test_write_calls_the_ladder_writer_for_absent_folders_only(tmp_path, monkeypatch):
    t = _tree(tmp_path, metrics="sentinel", eval_seeds=(1, 2))
    calls = []

    def fake_write_one(root, f0_root, item, cache, log_=None):
        calls.append((Path(root), Path(f0_root), item["out"]))
        return {"folder": item["out"], "lsq_nontest_max_abs_k": 1e-4, "predict_s": 0.0}

    monkeypatch.setattr(T.L17, "write_one", fake_write_one)
    assert T.main(["write", *t["args"]]) == 0
    assert calls == [(t["runs"], t["f0"], T.run_items()[0]["out"])]
    t["marker"].write_text("{}", encoding="utf-8")
    calls.clear()
    assert T.main(["write", *t["args"]]) == 1                   # refused after a read marker
    assert calls == []
