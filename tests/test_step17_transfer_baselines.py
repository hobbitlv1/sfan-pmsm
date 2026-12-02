"""Step 17: the retrained baselines of §37.2 on the step-12 transfer datasets (RWTH ``paper`` versions A and
S1, HUST ``released`` hust4) -- the transfer sets and their spec keys, the parameter counts at the sets' widths, the
recipes transferred unchanged, the data path (``thermal.data.external`` only), the trees' features, the EWMA-TCN on
HUST, the run names (producers = jobs files = collector), the collector's SFAN rows (the step-12 record checked against
its markdown) and its read on FABRICATED folders, and truncated smoke runs of every path (skip without the processed
transfer caches). The Paderborn paths' own tests are unchanged (``test_gru_baseline.py``, ``test_step17_lstm.py``,
``test_step17_tcn.py``, ``test_step17_static.py``, ``test_step17_ewma_tcn.py``, ``test_step17_baselines_collect.py``)."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import shlex
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from thermal.data.load import COLUMNS, REPO_ROOT
from thermal.models.baselines import EWMA_INPUTS12, GRUBaseline, RawTCN, ewma_channels, ewma_features
from thermal.train import gru_runner as G
from thermal.train import static_baselines as S

CFG = REPO_ROOT / "configs" / "model"
MATRIX = REPO_ROOT / "reports" / "runs" / "_matrix"
RECIPES = ("gru_ref", "gru_hpo_best", "lstm_ref", "tcn_cold", "tcn_oracle")
#: counts stated by the implementation (the specification "counts stated by the implementation note")
COUNTS = {  # (tag, arch, init): (base, start map)
    ("rwthA", "gru", "oracle"): (23_076, 830), ("rwthA", "gru", "cold"): (23_076, 0),
    ("rwthS1", "gru", "oracle"): (23_325, 913), ("rwthS1", "gru", "cold"): (23_325, 0),
    ("hust4", "gru", "oracle"): (24_987, 1_577), ("hust4", "gru", "cold"): (24_987, 0),
    ("rwthA", "lstm", "oracle"): (22_864, 1_420), ("rwthA", "lstm", "cold"): (22_864, 0),
    ("rwthS1", "lstm", "oracle"): (23_148, 1_562), ("rwthS1", "lstm", "cold"): (23_148, 0),
    ("hust4", "lstm", "oracle"): (24_996, 2_698), ("hust4", "lstm", "cold"): (24_996, 0),
    ("rwthA", "tcn", "oracle"): (25_166, 0), ("rwthA", "tcn", "cold"): (25_004, 0),
    ("rwthS1", "tcn", "oracle"): (25_247, 0), ("rwthS1", "tcn", "cold"): (25_085, 0),
    ("hust4", "tcn", "oracle"): (25_951, 0), ("hust4", "tcn", "cold"): (25_627, 0),
}
DS_OF = {"rwthA": ("rwth", "A"), "rwthS1": ("rwth", "S1"), "hust4": ("hust", "hust4")}


def _have(ds: str) -> bool:
    d = REPO_ROOT / "data" / "processed" / ds
    return (d / "profiles.npz").exists() and (d / "splits.json").exists()


needs_rwth = pytest.mark.skipif(not _have("rwth"), reason="data/processed/rwth missing")
needs_hust = pytest.mark.skipif(not _have("hust"), reason="data/processed/hust missing")


def _load_script(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _spec(cfg: str, tag: str, init: str | None = None, **kw) -> G.GRUSpec:
    ds, v = DS_OF[tag]
    raw = yaml.safe_load((CFG / f"{cfg}.yaml").read_text(encoding="utf-8"))
    init = init or str(raw.get("init", "oracle"))
    return G.load_spec(CFG / f"{cfg}.yaml", dataset=ds, version=v, init=init, **kw)


# ----------------------------------------------------------------------------------------------
# transfer sets, specs, names
# ----------------------------------------------------------------------------------------------
def test_transfer_sets_are_the_step12_contracts() -> None:
    from thermal.data import external

    a, s1, h = G.TRANSFER_SETS["rwthA"], G.TRANSFER_SETS["rwthS1"], G.TRANSFER_SETS["hust4"]
    assert (a.dataset, a.version, a.fold, a.outputs, a.sensors) == ("rwth", "A", "paper", ("rotor", "stator"), ())
    assert (s1.fold, s1.sensors, s1.input_names[-1]) == ("paper", ("stator",), "stator")
    assert a.input_names == external.RWTH_PHI and len(s1.input_names) == 8
    assert (h.dataset, h.fold, h.outputs) == ("hust", "released", external.HUST4)
    assert h.input_names == tuple(external.DATASETS["hust"].phi_names) and len(h.input_names) == 14
    for t in (a, s1, h):
        assert t.ts_s == 1.0 and t.dg.tag == "dg-slew2" and (t.dg.mode, t.dg.max_step_k) == ("slew", 2.0)
    assert G.transfer_set("rwth") is a and G.transfer_set("hust") is h and G.transfer_set("rwth", "S1") is s1
    with pytest.raises(ValueError):
        G.transfer_set("rwth", "hust4")


def test_paderborn_spec_keeps_its_keys_and_names() -> None:
    sp = G.load_spec(CFG / "gru_ref.yaml", fold="B_prime", seed=2, init="cold")
    d = sp.as_dict()
    assert "dataset" not in d and "version" not in d and sp.transfer is None
    assert sp.primary_name == "gru__ref__B_prime__cold__dg-slew1__s2"
    assert G.train_config(sp).metric_ts_s == 0.5


@pytest.mark.parametrize("tag", ["rwthA", "rwthS1", "hust4"])
def test_transfer_spec_keys_and_names(tag: str) -> None:
    t = G.TRANSFER_SETS[tag]
    sp = _spec("gru_ref", tag, "oracle", seed=1)
    d = sp.as_dict()
    assert (d["dataset"], d["version"], d["fold"]) == (t.dataset, t.version, t.fold)
    assert tuple(d["input_names"]) == t.input_names and d["deglitch_max_step_k"] == 2.0
    assert sp.primary_name == f"gru__ref__{tag}__oracle__dg-slew2__s1" == G.gru_run_name(tag, "oracle", 1, t.dg)
    assert G.train_config(sp).metric_ts_s == 1.0
    assert G.check_transfer_spec(sp) is t
    with pytest.raises(ValueError):
        G.load_spec(CFG / "gru_ref.yaml", dataset=t.dataset, version=t.version, fold="C")
    with pytest.raises(ValueError):
        G.load_spec(CFG / "gru_ref.yaml", dataset=t.dataset, version=t.version, input_names=("a",) * 7)


@pytest.mark.parametrize("cfg", RECIPES)
def test_recipes_are_transferred_unchanged(cfg: str) -> None:
    """Every recipe key of a transfer spec equals the Paderborn spec of the same file (not retuned)."""
    keys = ("arch", "variant", "hidden", "epochs", "eval_every", "patience", "min_epochs", "lr", "weight_decay",
            "grad_clip", "tbptt", "batch_size", "config_path", "init")
    pad = G.load_spec(CFG / f"{cfg}.yaml", fold="C", seed=0)
    for tag in DS_OF:
        tr = _spec(cfg, tag, None, seed=0)
        assert {k: getattr(tr, k) for k in keys} == {k: getattr(pad, k) for k in keys}
        assert G.train_config(tr).__dict__ | {"metric_ts_s": 0.5} == G.train_config(pad).__dict__
    if cfg == "gru_hpo_best":
        assert pad.lr == 3e-4


@pytest.mark.parametrize("key", sorted(COUNTS))
def test_counts_at_the_set_widths(key) -> None:
    tag, arch, init = key
    cfg = {"gru": "gru_ref", "lstm": "lstm_ref", "tcn": f"tcn_{init}"}[arch]
    sp = _spec(cfg, tag, init, seed=0)
    torch.manual_seed(0)
    m = G.build_model(sp)
    c = m.param_count()
    G.check_param_count(sp, c)
    base = c["total"] if arch == "tcn" else c["recurrent_head"]
    assert (base, c["h0_map"]) == COUNTS[key]
    pc = G.transfer_param_counts(sp)
    assert (pc["base"], pc["start_map"], pc["effective"]) == (*COUNTS[key], sum(COUNTS[key]))
    if arch == "tcn":
        assert c["receptive_field_steps"] == 8_191


def test_hust_models_are_shape_identical_to_paderborn() -> None:
    """hust4 has 14 phi channels and 4 outputs: the seeded weights equal the Paderborn construction's."""
    for cfg, init in (("gru_ref", "oracle"), ("lstm_ref", "cold"), ("tcn_oracle", "oracle")):
        torch.manual_seed(3)
        a = G.build_model(_spec(cfg, "hust4", init, seed=3)).state_dict()
        torch.manual_seed(3)
        b = G.build_model(G.load_spec(CFG / f"{cfg}.yaml", fold="C", seed=3, init=init)).state_dict()
        assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_width_keyword_is_additive() -> None:
    names7 = tuple(f"x{i}" for i in range(7))
    with pytest.raises(ValueError):
        GRUBaseline(names7, 83, 2, "oracle")
    with pytest.raises(ValueError):
        RawTCN(names7, "cold", n_targets=2)
    assert GRUBaseline(names7, 83, 2, "cold", n_inputs=7).param_count()["recurrent_head"] == 23_076
    assert RawTCN(names7, "cold", n_targets=2, n_phi=7).param_count()["total"] == 25_004
    with pytest.raises(ValueError):
        GRUBaseline(names7, 83, 2, "cold", n_inputs=8)


def test_rnn_oracle_start_uses_the_set_outputs_and_phi() -> None:
    sp = _spec("lstm_ref", "rwthS1", "oracle", seed=0)
    torch.manual_seed(0)
    m = G.build_model(sp)
    init = torch.randn(3, 2 + 8)
    h = m.initial_state(init)
    assert h.shape == (3, 142)
    out, hT = m(torch.randn(3, 20, 8), h)
    assert out.shape == (3, 20, 2) and hT.shape == (3, 142)


# ----------------------------------------------------------------------------------------------
# data path
# ----------------------------------------------------------------------------------------------
@needs_rwth
def test_rwth_inputs_and_targets() -> None:
    from thermal.data import external
    from thermal.data.features import slew_limit

    s1 = G.TRANSFER_SETS["rwthS1"]
    data = G.load_transfer_data(s1)
    assert data.deglitch == s1.dg and data.fold.name == "paper"
    assert tuple(data.fold.test) == (32, 34) and tuple(data.fold.val) == (25,) and len(data.fold.train) == 35
    mean, std = G.transfer_target_stats(data, s1)
    y = np.concatenate([data.raw[p][:, [s1.spec.col("rotor"), s1.spec.col("stator")]].astype(np.float64)
                        for p in data.fold.train])
    assert y.shape[0] == 120_122
    np.testing.assert_allclose(mean, y.mean(axis=0), rtol=1e-12)
    np.testing.assert_allclose(std, y.std(axis=0), rtol=1e-12)
    raw = data.raw[25]
    inp = G.transfer_inputs(raw, 25, s1, mean, std)
    assert inp.phi.shape == (raw.shape[0], 8) and inp.y.shape == (raw.shape[0], 2) and inp.init.shape == (10,)
    sensor = slew_limit(raw[:, s1.spec.col("stator")].astype(np.float64), 2.0) / 180.0
    np.testing.assert_allclose(inp.phi[:, 7], sensor.astype(np.float32))
    np.testing.assert_allclose(inp.phi[:, :7], external.scaled_phi(raw, s1.spec).astype(np.float32))
    a = G.transfer_inputs(raw, 25, G.TRANSFER_SETS["rwthA"], mean, std)
    np.testing.assert_array_equal(a.phi, inp.phi[:, :7])
    ev = {p.pid: p.split for p in data.evals}
    assert ev == {32: "test", 34: "test", 25: "val"}


@needs_hust
def test_hust_inputs_and_held_out_split() -> None:
    h = G.TRANSFER_SETS["hust4"]
    data = G.load_transfer_data(h)
    assert {p.pid: p.split for p in data.evals} == {6: "test", 15: "test", 13: "val", 14: "hpo"}
    assert len(data.fold.train) == 12 and sum(data.raw[p].shape[0] for p in data.fold.train) == 75_027
    mean, std = G.transfer_target_stats(data, h)
    inp = G.transfer_inputs(data.raw[13], 13, h, mean, std)
    assert inp.phi.shape[1] == 14 and inp.y.shape[1] == 4 and inp.init.shape == (18,)


# ----------------------------------------------------------------------------------------------
# trees and the EWMA features
# ----------------------------------------------------------------------------------------------
def test_ewma_block_is_the_step1_computation(rng) -> None:
    T = 3000
    raw = np.zeros((T, len(COLUMNS)), dtype=np.float32)
    for j, c in enumerate(COLUMNS):
        raw[:, j] = (50.0 + 20.0 * rng.standard_normal(T)).astype(np.float32)
    np.testing.assert_array_equal(S.ewma_block(ewma_channels(raw)), ewma_features(raw))


def test_mv2_layout_places_the_hust_inputs_by_name(rng) -> None:
    from thermal.data import external

    ds = external.dataset_spec("hust")
    T = 500
    raw = (rng.standard_normal((T, len(ds.columns))) * 30.0).astype(np.float32)
    x = S.mv2_input_layout(raw, ds)
    for c in ("u_d", "u_q", "i_d", "i_q", "motor_speed", "coolant", "ambient"):
        np.testing.assert_array_equal(x[:, COLUMNS.index(c)], raw[:, ds.col(c)].astype(np.float64))
    assert not x[:, [COLUMNS.index(c) for c in ("torque", "pm", "stator_winding")]].any()
    assert ewma_features(x, EWMA_INPUTS12).shape == (T, 108)


def test_transfer_feature_names_and_run_names() -> None:
    assert len(S.transfer_feature_names(G.TRANSFER_SETS["rwthA"])) == 70
    assert len(S.transfer_feature_names(G.TRANSFER_SETS["hust4"])) == 122
    assert S.transfer_run_name("rf", "tuned", "rwthA", 2) == "rf__tuned__rwthA__cold__dg-slew2__s2"
    with pytest.raises(ValueError):
        S.transfer_run_name("rf", "ref", "rwthS1", 0)                # the trees: version A / hust4 only


@needs_rwth
def test_rwth_static_fold_every_row() -> None:
    data = S.load_transfer("rwthA")
    sf = S.build_transfer_static_fold(data, G.TRANSFER_SETS["rwthA"])
    assert sf.X_train.shape == (120_122, 70) and sf.n_rows_full == 120_122 and sf.step == 1
    assert sorted(sf.eval_X) == [25, 32, 34] and sf.Y_train.shape == (120_122, 2)
    np.testing.assert_allclose(sf.Y_train.astype(np.float64).mean(axis=0), 0.0, atol=1e-4)


@needs_hust
def test_hust_static_fold_and_saturation() -> None:
    from thermal.data import external

    h = G.TRANSFER_SETS["hust4"]
    data = S.load_transfer("hust4")
    ew, names = S.transfer_ewma_features(data.raw[4], h)
    assert ew.shape[1] == 108 and len(names) == 108
    x = S.mv2_input_layout(external.saturate(data.raw[4], h.spec), h.spec)
    assert np.abs(x[:, COLUMNS.index("u_d")]).max() <= 180.0 + 1e-9         # the saturated glitch (row 1013)
    sf = S.build_transfer_static_fold(data, h)
    assert sf.X_train.shape == (75_027, 122) and sorted(sf.eval_X) == [6, 13, 14, 15]


# ----------------------------------------------------------------------------------------------
# CLIs, jobs files, names (producers = collector)
# ----------------------------------------------------------------------------------------------
def _jobs(ds: str) -> tuple[list[list[str]], list[list[str]]]:
    p = MATRIX / f"step17_transfer_{ds}.jobs"
    if not p.is_file():
        pytest.skip(f"{p} not present (untracked)")
    lines = p.read_text(encoding="utf-8").splitlines()
    run = [shlex.split(x) for x in lines if x.strip() and not x.startswith("#")]
    pend = [shlex.split(x[len("#PENDING lstm_hpo_best "):]) for x in lines if x.startswith("#PENDING lstm_hpo_best ")]
    return run, pend


def _print_name(args: list[str]) -> str:
    mod = _load_script("_s16_transfer", "scripts/16_gru_baseline.py")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert mod.main([*args, "--print-name"]) == 0
    return buf.getvalue().strip().splitlines()[-1]


@pytest.mark.parametrize("ds", ["rwth", "hust"])
def test_jobs_files_are_the_collector_rows(ds: str) -> None:
    from thermal.eval import baselines_collect as B

    run, pend = _jobs(ds)
    # two states of the (untracked) jobs files: the 18 LSTM Paderborn-tuned lines carry the prefix
    # "#PENDING lstm_hpo_best " until configs/model/lstm_hpo_best.yaml exists; the prefix was removed
    n_all, n_pend = {"rwth": (60, 12), "hust": (30, 6)}[ds]
    assert (len(run), len(pend)) in {(n_all - n_pend, n_pend), (n_all, 0)}
    names = [_print_name(a) for a in run]
    assert len(set(names)) == len(names) and all(a[a.index("--device") + 1] == "cpu" for a in run)
    rows = [r for r in B.transfer_rows(ds) if r.cls in ("gru", "lstm", "tcn")]
    tuned = {n for r in rows if (r.cls, r.variant) == ("lstm", "hpobest") for n in r.runs()}
    want = {n for r in rows for n in r.runs()} - (tuned if pend else set())
    assert set(names) == want
    if pend:
        assert {_print_name([x if x != "configs/model/lstm_hpo_best.yaml" else "configs/model/lstm_ref.yaml"
                             for x in a]).replace("__ref__", "__hpobest__") for a in pend} == tuned
    else:
        assert all("configs/model/lstm_hpo_best.yaml" in a for a in run if _print_name(a).startswith("lstm__hpobest__"))


def test_cli_refusals_and_dry_run() -> None:
    mod = _load_script("_s16_transfer2", "scripts/16_gru_baseline.py")
    with pytest.raises(SystemExit):
        mod.main(["--dataset", "hust", "--fold", "paper", "--print-name"])
    with pytest.raises(SystemExit):
        mod.main(["--version", "S1", "--print-name"])
    anchors = _load_script("_s01_transfer", "scripts/01_run_anchors.py")
    with pytest.raises(SystemExit):
        anchors.main(["--model", "ewma_tcn", "--dataset", "rwth", "--print-name"])
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        anchors.main(["--model", "ewma_tcn", "--dataset", "hust", "--seed", "2", "--print-name"])
    assert buf.getvalue().strip() == "ewma_tcn__tpel__hust4__cold__dg-slew2__s2"
    st = _load_script("_s17_static_transfer", "scripts/17_static_baselines.py")
    assert st.main(["grid", "--dataset", "rwth"]) == 1


@needs_hust
def test_cli_dry_run_hust(capsys, tmp_path) -> None:
    # --runs-root points at an empty folder: the real run folder of this spec exists once the batch has run,
    # and the script would print "skip (done)" instead of the spec
    mod = _load_script("_s16_transfer3", "scripts/16_gru_baseline.py")
    assert mod.main(["--config", "configs/model/tcn_oracle.yaml", "--dataset", "hust", "--seed", "1", "--dry-run",
                     "--runs-root", str(tmp_path)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["run"] == "tcn__oracle__hust4__oracle__dg-slew2__s1"
    assert out["expected_counts"]["effective"] == 25_951 and out["hpo_ids"] == [14]


# ----------------------------------------------------------------------------------------------
# the collector
# ----------------------------------------------------------------------------------------------
def test_collector_rows_and_not_applicable() -> None:
    from thermal.eval import baselines_collect as B

    rw, hu = B.transfer_rows("rwth"), B.transfer_rows("hust")
    assert (len(rw), len(hu)) == (24, 15) and 3 * (len(rw) + len(hu)) == 117
    assert {r.cls for r in rw} == {"gru", "lstm", "tcn", "rf", "hgb"} and "ewma_tcn" in {r.cls for r in hu}
    assert not [r for r in rw if r.cls in ("rf", "hgb") and r.tag != "rwthA"]
    assert B.transfer_check_classes("rwth", None) == ["gru", "lstm", "tcn", "rf", "hgb"]
    with pytest.raises(ValueError):
        B.transfer_check_classes("rwth", ["ewma_tcn"])
    r = [x for x in hu if x.cls == "ewma_tcn"][0]
    assert r.runs() == [f"ewma_tcn__tpel__hust4__cold__dg-slew2__s{s}" for s in (0, 1, 2)]
    assert {x.comparator for x in rw if x.start == "oracle"} == {"lsq"}


def test_collector_sfan_rows_are_the_step12_record(tmp_path) -> None:
    from thermal.eval import baselines_collect as B

    tj, tm = REPO_ROOT / "reports" / "step12_tables.json", REPO_ROOT / "reports" / "step12_tables.md"
    if not (tj.exists() and tm.exists()):
        pytest.skip("step-12 tables missing")
    rw, hu = B.transfer_sfan("rwth", tj, tm), B.transfer_sfan("hust", tj, tm)
    r2 = lambda v: tuple(round(x, 2) for x in v)  # noqa: E731
    # the plan's quotation (§37.5)
    assert r2(rw["rwthA"]["lsq"]["mean_sd"]["rotor_mae"]) == (1.55, 0.19)
    assert r2(rw["rwthA"]["lsq"]["mean_sd"]["rotor_linf"]) == (3.50, 0.09)
    assert r2(rw["rwthA"]["cold"]["mean_sd"]["rotor_mae"]) == (1.87, 0.03)
    assert r2(rw["rwthS1"]["cold"]["mean_sd"]["rotor_linf"]) == (3.84, 0.27)
    assert r2(hu["hust4"]["lsq"]["mean_sd"]["rotor_mse"]) == (2.40, 0.27)
    assert r2(hu["hust4"]["cold"]["mean_sd"]["rotor_linf"]) == (4.91, 0.13)
    assert (rw["rwthA"]["lsq"]["n_params"], rw["rwthS1"]["cold"]["n_params"], hu["hust4"]["lsq"]["n_params"]) == \
        (1_039, 1_065, 1_355)
    bad = tmp_path / "bad.md"
    bad.write_text(tm.read_text(encoding="utf-8").replace("| 2.40 ± 0.27 / 3.85 ± 0.12 |", "| 2.41 ± 0.27 / 3.85 ± 0.12 |"),
                   encoding="utf-8")
    with pytest.raises(ValueError):
        B.transfer_sfan("hust", tj, bad)


def _fabricate_tree_folders(root: Path, model: str, variant: str, params: dict, offset: float) -> list[str]:
    """Run folders of one tree row on hust4 written by eval.evaluate.write_run from synthetic predictions."""
    from thermal.eval.evaluate import EvalProfile, write_run
    from thermal.train.logging import RunDir

    h = G.TRANSFER_SETS["hust4"]
    rng = np.random.default_rng(7)
    evals = [EvalProfile(p, s, 40.0 + rng.standard_normal((n, 4)), "near_coolant", None)
             for p, s, n in ((6, "test", 300), (15, "test", 200), (13, "val", 150), (14, "hpo", 100))]
    names = []
    for seed in (0, 1, 2):
        name = S.transfer_run_name(model, variant, "hust4", seed)
        preds = {e.pid: e.y + offset + 0.1 * seed + 0.05 * rng.standard_normal(e.y.shape) for e in evals}
        meta = {"run_name": name, "model": model, "arch": model, "variant": variant, "fold": "released",
                "seed": seed, "init": "cold", "dataset": "hust", "version": "hust4", "transfer": "hust4",
                "outputs": list(h.outputs), "ts_s": 1.0, "n_params": 1000 + seed, "n_params_unit": "leaves",
                "serialized_bytes": 50_000 + seed, "best_epoch": None, "epochs_run": None, "train_time_s": 1.0}
        spec = {"model": model, "arch": model, "variant": variant, "fold": "released", "seed": seed, "init": "cold",
                "dataset": "hust", "version": "hust4", "transfer": "hust4", "params": params, "row_step": 1,
                "deglitch": "slew", "deglitch_window": 5, "deglitch_max_step_k": 2.0}
        write_run(RunDir(name, root), meta, {"spec": spec}, preds, evals, h.outputs, None, ts=1.0)
        (root / name / "done.json").write_text(json.dumps(
            {"primary": name, "folders": [name], "n_params": 1000 + seed, "n_params_unit": "leaves",
             "serialized_bytes": 50_000 + seed}), encoding="utf-8")
        names.append(name)
    return names


@needs_hust
def test_collector_read_on_fabricated_folders(tmp_path) -> None:
    from thermal.eval import baselines_collect as B

    tj, tm = REPO_ROOT / "reports" / "step12_tables.json", REPO_ROOT / "reports" / "step12_tables.md"
    gj = REPO_ROOT / "reports" / "runs" / "_matrix" / "step17_static_grid.json"
    if not (tj.exists() and tm.exists() and gj.exists()):
        pytest.skip("step-12 tables or the grid JSON missing")
    root = tmp_path / "runs"
    comp = B.transfer_completeness("hust", root, ["hgb"], None, tj, tm, gj)
    assert len(B.transfer_problems_of(comp)) == 6                         # no folder yet
    _fabricate_tree_folders(root, "hgb", "ref", dict(S.REF_PARAMS["hgb"]), 1.0)
    names = _fabricate_tree_folders(root, "hgb", "tuned", S.tuned_params(gj, "hgb"), 3.0)
    assert not B.transfer_problems_of(B.transfer_completeness("hust", root, ["hgb"], None, tj, tm, gj))
    assert not B.transfer_spec_checks("hust", root, ["hgb"], None, gj)["problems"]
    doc = B.transfer_read("hust", root, ["hgb"], None, grid_json=gj, tables_json=tj, tables_md=tm, log=lambda m: None)
    D = doc["datasets"]["hust"]
    e = D["classes"]["hgb"]["rows"]["hust4/hgb/ref/cold"]
    assert e["comparator"] == "cold" and e["train_rows"] == 75_027
    assert e["params"]["unit"] == "leaves" and e["params"]["mean"] == 1001.0
    assert set(e["verdicts"]) == {"rotor_mse", "rotor_linf", "node_mean_mse", "node_max_linf"}
    assert e["hpo"]["profiles"] == [14] and D["pending"] == ["gru", "lstm", "tcn", "ewma_tcn", "rf"]
    md = B.transfer_render(doc)
    assert "HGB (fixed recipe) [HUST hust4]" in md and "SFAN v3d-hust4 (cold; step 12)" in md
    with pytest.raises(RuntimeError):                                     # one read per class per dataset
        B.transfer_read("hust", root, ["hgb"], doc, grid_json=gj, tables_json=tj, tables_md=tm, log=lambda m: None)
    # a metrics.json that disagrees with the predictions refuses the read
    m = json.loads((root / names[0] / "metrics.json").read_text(encoding="utf-8"))
    m["splits"]["test"]["rotor"]["pooled"]["mse"] += 0.5
    (root / names[0] / "metrics.json").write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(RuntimeError):
        B.transfer_read("hust", root, ["hgb"], None, grid_json=gj, tables_json=tj, tables_md=tm, log=lambda m: None)


# ----------------------------------------------------------------------------------------------
# truncated smoke runs of every path (real transfer caches)
# ----------------------------------------------------------------------------------------------
@needs_rwth
@needs_hust
def test_smoke_runs_every_path(tmp_path) -> None:
    from thermal.train.anchors import run_trained_transfer

    root = tmp_path / "runs"
    for cfg, tag, init in (("gru_ref", "rwthA", "oracle"), ("lstm_ref", "rwthS1", "cold"),
                           ("tcn_oracle", "hust4", "oracle")):
        sp = _spec(cfg, tag, init, seed=0, epochs=2, eval_every=1, truncate=800, threads=1)
        res = G.run_gru(sp, runs_root=root, log=lambda m: None)
        m = res[init]
        t = G.TRANSFER_SETS[tag]
        assert m["targets"] == list(t.outputs) and m["transfer"] == tag and m["fold"] == t.fold
        assert (m["n_params"], m["n_params_h0_map"]) == COUNTS[(tag, sp.arch, init)]
        assert (root / sp.primary_name / "done.json").exists()
        cfgy = yaml.safe_load((root / sp.primary_name / "config.yaml").read_text(encoding="utf-8"))
        assert cfgy["spec"]["dataset"] == t.dataset and cfgy["spec"]["version"] == t.version
        mpt = torch.load(root / sp.primary_name / "model.pt", weights_only=False)
        assert mpt["config"]["transfer"] == tag and mpt["config"]["targets"] == list(t.outputs)
    for tag, model in (("rwthA", "rf"), ("hust4", "hgb")):
        data = S.load_transfer(tag)
        sf = S.build_transfer_static_fold(data, G.TRANSFER_SETS[tag])
        params = dict(S.REF_PARAMS[model]) | ({"n_estimators": 5} if model == "rf" else {"max_iter": 5})
        r = S.run_static_transfer(model, "ref", params, 0, data, tag, sf, root, n_jobs=1, log=lambda m: None)
        assert r["metrics"]["targets"] == list(G.TRANSFER_SETS[tag].outputs)
        with pytest.raises(FileExistsError):
            S.run_static_transfer(model, "ref", params, 0, data, tag, sf, root, n_jobs=1, log=lambda m: None)
    cfg = yaml.safe_load((CFG / "ewma_tcn_baseline.yaml").read_text(encoding="utf-8"))
    cfg.update({"init": "cold"})
    cfg["train"] = dict(cfg["train"], epochs=1, num_threads=1)
    m = run_trained_transfer(cfg, "hust4", 0, runs_root=root)
    assert m["n_params"] == 7_924 and m["targets"] == ["rotor", "active_wind", "slotside", "outer_yoke"]
    assert sorted(m["splits"]) == ["hpo", "test", "val"]
    done = json.loads((root / "ewma_tcn__tpel__hust4__cold__dg-slew2__s0" / "done.json").read_text(encoding="utf-8"))
    assert "summary" not in done and done["transfer"] == "hust4"
