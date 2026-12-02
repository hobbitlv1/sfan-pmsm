"""Step 17 ("LSTM (E1's sibling)"): ``arch: lstm`` of ``GRUBaseline`` / ``gru_runner`` -- parameter
counts, the [h; c] start rules, the TBPTT path with the carried state, the recipe files (ref and the 22-configuration
grid), the CLI and the launcher, the search selection (``16_gru_hpo_select.py --arch lstm``) and the collector
(``16_gru_collect.py --arch lstm``) on FABRICATED folders only, and a 2-epoch smoke run on truncated fold-C validation /
HPO sessions (skips without data/processed/). The GRU path's own tests: ``tests/test_gru_baseline.py`` (unchanged)."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from thermal.data.features import PHI_NAMES
from thermal.data.load import REPO_ROOT, TARGET_COLUMNS
from thermal.models.baselines import (GRU_PARAMS, LSTM_HIDDEN, LSTM_PARAMS, GRUBaseline, OracleH0, gru_param_formula,
                                      lstm_param_formula)
from thermal.train import gru_runner as G

LSTM_REF = REPO_ROOT / "configs" / "model" / "lstm_ref.yaml"
GRU_REF = REPO_ROOT / "configs" / "model" / "gru_ref.yaml"
LSTM_HPO = REPO_ROOT / "configs" / "model" / "lstm_hpo"
GRU_HPO = REPO_ROOT / "configs" / "model" / "gru_hpo"
MATRIX = REPO_ROOT / "reports" / "runs" / "_matrix"
WIDTHS = {64: 55, 83: 71, 128: 110}                       # GRU width -> its budget-matched LSTM width


def _load_script(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _inputs(pid: int, T: int, rng: np.random.Generator) -> G.GRUInputs:
    from thermal.data.load import COLUMNS

    raw = np.zeros((T, len(COLUMNS)), dtype=np.float32)
    for j, c in enumerate(COLUMNS):
        scale = {"motor_speed": 3000.0, "coolant": 40.0, "ambient": 25.0}.get(c, 60.0)
        raw[:, j] = scale * (0.5 + 0.2 * rng.standard_normal(T))
    return G.gru_inputs(raw, pid, np.full(4, 60.0), np.array([19.0, 29.0, 23.0, 20.0]))


def _lstm(init: str = "oracle", hidden: int = LSTM_HIDDEN) -> GRUBaseline:
    return GRUBaseline(PHI_NAMES, hidden=hidden, init=init, arch="lstm")


# ----------------------------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------------------------
def test_parameter_counts_are_the_plan_numbers() -> None:
    assert lstm_param_formula(14, 71, 4) == 4 * 71 * (14 + 71 + 2) + 4 * 72 == 24_996 == LSTM_PARAMS
    assert [lstm_param_formula(14, h, 4) for h in (55, 71, 110)] == [15_844, 24_996, 55_884]
    for h, rh in ((55, 15_844), (71, 24_996), (110, 55_884)):
        m = _lstm("oracle", h)
        c = m.param_count()
        assert set(c) == {"lstm", "head", "recurrent_head", "h0_map", "total"}
        assert c["recurrent_head"] == rh == c["lstm"] + c["head"] and c["head"] == 4 * (h + 1)
        assert c["h0_map"] == 19 * 2 * h and c["total"] == rh + 19 * 2 * h
        assert c["total"] == sum(p.numel() for p in m.parameters() if p.requires_grad)
        cold = _lstm("cold", h).param_count()
        assert cold["h0_map"] == 0 and cold["total"] == rh
    assert _lstm().param_count()["h0_map"] == 2_698
    # the budget match, "within 1.4 %" of the GRU's 64 / 83 / 128 (15,620 / 24,987 / 55,812): 1.43 % /
    # 0.04 % / 0.13 %, i.e. 1.4 % at the plan's one decimal
    for g, w in WIDTHS.items():
        assert round(100 * abs(lstm_param_formula(14, w, 4) / gru_param_formula(14, g, 4) - 1), 1) <= 1.4


def test_gru_counts_and_defaults_unchanged() -> None:
    assert GRU_PARAMS == 24_987
    m = GRUBaseline(PHI_NAMES)
    assert m.arch == "gru" and m.state_size == 83 and isinstance(m.gru, torch.nn.GRU) and not hasattr(m, "lstm")
    c = m.param_count()
    assert c == {"gru": 24_651, "head": 336, "recurrent_head": 24_987, "h0_map": 1_577, "total": 24_987 + 1_577}
    assert list(m.state_dict()) == ["gru.weight_ih_l0", "gru.weight_hh_l0", "gru.bias_ih_l0", "gru.bias_hh_l0",
                                    "head.weight", "head.bias", "h0_oracle.lin.weight", "h0_oracle.lin.bias"]
    assert G.GRUSpec().arch == "gru" and G.load_spec().arch == "gru"
    assert G.load_spec(REPO_ROOT / "configs" / "model" / "gru_hpo_best.yaml").primary_name == \
        "gru__hpobest__C__oracle__dg-slew1__s0"
    with pytest.raises(ValueError):
        GRUBaseline(PHI_NAMES, arch="tcn")


def test_lstm_state_layout_is_h_then_c() -> None:
    torch.manual_seed(0)
    m = _lstm("cold")
    assert m.state_size == 142 and isinstance(m.lstm, torch.nn.LSTM) and not hasattr(m, "gru")
    assert list(m.state_dict())[:4] == ["lstm.weight_ih_l0", "lstm.weight_hh_l0", "lstm.bias_ih_l0", "lstm.bias_hh_l0"]
    x = torch.randn(3, 40, 14)
    h0, c0 = torch.randn(3, 71), torch.randn(3, 71)
    with torch.no_grad():
        y, s = m(x, torch.cat([h0, c0], dim=-1))
        ref, (h_n, c_n) = m.lstm(x, (h0[None], c0[None]))
    assert y.shape == (3, 40, 4) and s.shape == (3, 142)
    assert torch.equal(y, m.head(ref)) and torch.equal(s[:, :71], h_n[0]) and torch.equal(s[:, 71:], c_n[0])


def test_cold_start_is_zero_for_h_and_c() -> None:
    m = _lstm("cold")
    feat = torch.randn(5, 18)
    s0 = m.initial_state(feat)
    assert s0.shape == (5, 142) and torch.count_nonzero(s0) == 0 and m.h0_oracle is None
    x = torch.randn(5, 30, 14)
    with torch.no_grad():
        assert torch.equal(m(x)[0], m(x, s0)[0])
    with pytest.raises(RuntimeError):
        m.make_h0_oracle(feat[:, :4], feat[:, 4:])


def test_oracle_start_maps_t0_to_h0_and_c0(rng) -> None:
    torch.manual_seed(1)
    m = _lstm("oracle")
    assert isinstance(m.h0_oracle, OracleH0) and m.h0_oracle.lin.in_features == 18
    assert m.h0_oracle.lin.out_features == 142
    a = _inputs(1, 400, rng)
    s = m.initial_state(torch.from_numpy(a.init)[None])
    assert s.shape == (1, 142) and torch.count_nonzero(s[:, :71]) > 0 and torch.count_nonzero(s[:, 71:]) > 0
    assert torch.allclose(s, m.make_h0_oracle(torch.from_numpy(a.y_std[:1]), torch.from_numpy(a.phi[:1])))
    assert np.array_equal(a.init, np.concatenate([a.y_std[0], a.phi[0]]))          # t = 0 information only
    # the GRU's start map keeps its width
    assert GRUBaseline(PHI_NAMES).h0_oracle.lin.out_features == 83


def test_tbptt_with_carried_state_reproduces_full_sequence() -> None:
    torch.manual_seed(2)
    m = _lstm("oracle")
    x = torch.randn(2, 1300, 14)
    s0 = m.initial_state(torch.randn(2, 18))
    with torch.no_grad():
        full, s_full = m(x, s0)
        outs, s = [], s0
        for t0 in range(0, x.shape[1], 512):
            o, s = m.step(x[:, t0:t0 + 512], s.detach())
            outs.append(o)
    chunked = torch.cat(outs, dim=1)
    assert float((chunked - full).abs().max()) < 1e-5 and float((s - s_full).abs().max()) < 1e-5


def test_session_batches_carry_the_lstm_state_over_whole_sessions(rng) -> None:
    """The training path (``SessionBatches`` + ``tbptt_step``) with the LSTM: chunk outputs equal the full-session
    forward on the real samples; the loss is finite and back-propagates into the cell and the start map."""
    torch.manual_seed(3)
    m = _lstm("oracle")
    inputs = {p: _inputs(p, T, rng) for p, T in ((1, 1100), (2, 700), (3, 1300), (4, 90))}
    sb = G.SessionBatches(inputs, batch_size=2, tbptt=512, seed=0)
    outs: dict[int, list[np.ndarray]] = {p: [] for p in inputs}
    carry = None
    with torch.no_grad():
        for ch in sb(0):
            h = m.initial_state(torch.from_numpy(ch.init)) if ch.first else carry
            o, carry = m.step(torch.from_numpy(ch.x), h)
            assert carry.shape == (len(ch.ids), 142)
            for b, p in enumerate(ch.ids):
                outs[p].append(o[b].numpy()[ch.mask[b]])
        for p, it in inputs.items():
            full, _ = m(torch.from_numpy(it.phi)[None], m.initial_state(torch.from_numpy(it.init)[None]))
            got = np.concatenate(outs[p])
            assert got.shape == (it.phi.shape[0], 4) and float(np.abs(got - full[0].numpy()).max()) < 1e-5
    ch = next(iter(sb(0)))
    t = lambda a: torch.from_numpy(np.asarray(a))  # noqa: E731
    batch = G.SeqBatch(t(ch.x), t(ch.y), t(ch.mask), ch.ids, ch.lengths, t(ch.init), True, 0)
    loss, s_new = G.tbptt_step(m, batch, None)
    loss.backward()
    assert torch.isfinite(loss) and s_new.shape == (len(ch.ids), 142)
    assert m.lstm.weight_hh_l0.grad is not None and m.h0_oracle.lin.weight.grad.abs().sum() > 0


# ----------------------------------------------------------------------------------------------
# recipe files
# ----------------------------------------------------------------------------------------------
def test_lstm_ref_is_the_gru_recipe_with_the_lstm_cell() -> None:
    lc = yaml.safe_load(LSTM_REF.read_text(encoding="utf-8"))
    gc = yaml.safe_load(GRU_REF.read_text(encoding="utf-8"))
    assert (lc["model"], lc["variant"], lc["hidden"], lc["n_params"]) == ("lstm", "ref", 71, LSTM_PARAMS)
    assert {k for k in set(lc) | set(gc) if lc.get(k) != gc.get(k)} == {"model", "hidden", "n_params"}
    assert "Step 17" in LSTM_REF.read_text(encoding="utf-8").splitlines()[0]
    spec, gspec = G.load_spec(LSTM_REF), G.load_spec(GRU_REF)
    assert spec.arch == "lstm" and spec.primary_name == "lstm__ref__C__oracle__dg-slew1__s0"
    diff = {k for k in spec.as_dict() if spec.as_dict()[k] != gspec.as_dict()[k]}
    assert diff == {"arch", "hidden", "config_path"} and spec.config_path == "configs/model/lstm_ref.yaml"
    assert G.train_config(spec) == G.train_config(gspec)
    with pytest.raises(ValueError):
        G.GRUSpec.from_config({**lc, "model": "tcn"})


def test_param_check_per_arch() -> None:
    lspec = G.load_spec(LSTM_REF)
    G.check_param_count(lspec, G.build_model(lspec).param_count())
    with pytest.raises(AssertionError):
        G.check_param_count(lspec, {"recurrent_head": GRU_PARAMS})
    G.check_param_count(G.load_spec(GRU_REF), {"recurrent_head": GRU_PARAMS})
    with pytest.raises(AssertionError):
        G.check_param_count(G.load_spec(GRU_REF), {"recurrent_head": LSTM_PARAMS})
    G.check_param_count(G.load_spec(LSTM_REF, hidden=55), {"recurrent_head": 15_844})    # search widths: unchecked
    assert G.build_model(G.load_spec(LSTM_HPO / "hpo05.yaml")).param_count()["recurrent_head"] == 55_884


def test_lstm_grid_mirrors_the_gru_grid() -> None:
    """22 files; index i = 1 + 6 i_lr + 2 i_hidden + i_wd over lr {3e-4, 1e-3, 3e-3} x hidden {55, 71, 110} x wd {0,
    1e-4} at TBPTT 512, then 19-22 = TBPTT {256, 1024} x wd at lr 1e-3, hidden 71; the GRU file of the same index with
    its width mapped (64 / 83 / 128 -> 55 / 71 / 110); every other key = lstm_ref.yaml's."""
    ref = yaml.safe_load(LSTM_REF.read_text(encoding="utf-8"))
    files = sorted(LSTM_HPO.glob("hpo*.yaml"))
    assert [f.name for f in files] == [f"hpo{i:02d}.yaml" for i in range(1, 23)]
    expect = [(lr, h, wd, 512) for lr in (3e-4, 1e-3, 3e-3) for h in (55, 71, 110) for wd in (0.0, 1e-4)]
    expect += [(1e-3, 71, wd, tb) for tb in (256, 1024) for wd in (0.0, 1e-4)]
    for i, f in enumerate(files, 1):
        c = yaml.safe_load(f.read_text(encoding="utf-8"))
        g = yaml.safe_load((GRU_HPO / f.name).read_text(encoding="utf-8"))
        assert list(c) == list(g) and list(c["train"]) == list(g["train"])                # the same keys, same order
        got = (c["train"]["lr"], c["hidden"], c["train"]["weight_decay"], c["tbptt"])
        assert got == expect[i - 1], (f.name, got)
        assert got == (g["train"]["lr"], WIDTHS[g["hidden"]], g["train"]["weight_decay"], g["tbptt"])
        assert c["hpo"]["index"] == i and c["hpo"]["grid"] == dict(zip(("lr", "hidden", "wd", "tbptt"), got))
        assert (c["model"], c["variant"]) == ("lstm", f"hpo{i:02d}")
        assert c["n_params"] == lstm_param_formula(14, c["hidden"], 4)
        rest = {k for k in set(c) | set(ref) if c.get(k) != ref.get(k)}
        rest -= {"variant", "hidden", "tbptt", "n_params", "train", "hpo"}
        assert not rest, (f.name, rest)
        assert {k for k in c["train"] if c["train"][k] != ref["train"][k]} <= {"lr", "weight_decay"}
        assert G.load_spec(f).primary_name == f"lstm__hpo{i:02d}__C__oracle__dg-slew1__s0"
    nine = yaml.safe_load((LSTM_HPO / "hpo09.yaml").read_text(encoding="utf-8"))    # = the fixed recipe
    assert {k: v for k, v in nine.items() if k not in ("variant", "hpo")} == \
        {k: v for k, v in ref.items() if k != "variant"}


# ----------------------------------------------------------------------------------------------
# command line, launcher, jobs files
# ----------------------------------------------------------------------------------------------
def test_cli_print_name_and_dry_run_counts(tmp_path, capsys, processed_ready) -> None:
    cli = _load_script("_lstm17_cli", "scripts/16_gru_baseline.py")
    assert cli.main(["--config", str(LSTM_REF), "--fold", "B_prime", "--seed", "2", "--init", "cold",
                     "--print-name"]) == 0
    assert capsys.readouterr().out.strip() == "lstm__ref__B_prime__cold__dg-slew1__s2"
    assert cli.main(["--config", "configs/model/lstm_hpo/hpo18.yaml", "--print-name"]) == 0
    assert capsys.readouterr().out.strip() == "lstm__hpo18__C__oracle__dg-slew1__s0"
    assert cli.main(["--config", "configs/model/lstm_ref.yaml", "--fold", "A_prime", "--seed", "1", "--device", "cuda",
                     "--runs-root", str(tmp_path), "--dry-run"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["run"] == "lstm__ref__A_prime__oracle__dg-slew1__s1" and d["spec"]["device"] == "cuda"
    assert d["param_counts"] == {"lstm": 24_708, "head": 288, "recurrent_head": 24_996, "h0_map": 2_698,
                                 "total": 27_694}
    assert cli.main(["--print-name"]) == 0                                               # the default stays the GRU
    assert capsys.readouterr().out.strip() == "gru__ref__C__oracle__dg-slew1__s0"


def test_launcher_resolves_lstm_jobs(tmp_path) -> None:
    jobs = tmp_path / "step17_lstm.jobs"
    jobs.write_text("# LSTM\n--config configs/model/lstm_ref.yaml --fold C --seed 0 --init oracle --device cuda\n"
                    "--config configs/model/lstm_hpo/hpo07.yaml --fold C --seed 0 --init oracle --device cuda\n",
                    encoding="utf-8")
    done = tmp_path / "runs" / "lstm__ref__C__oracle__dg-slew1__s0"
    done.mkdir(parents=True)
    (done / "done.json").write_text("{}", encoding="utf-8")
    out = subprocess.run([sys.executable, "-I", "-X", "utf8", str(REPO_ROOT / "scripts" / "15_gpu_jobs.py"), str(jobs),
                          "--script", "scripts/16_gru_baseline.py", "--runs-root", str(tmp_path / "runs"), "--dry-run"],
                         capture_output=True, text=True, cwd=REPO_ROOT, timeout=120)
    assert out.returncode == 0, out.stderr
    assert "skip (done) lstm__ref__C__oracle__dg-slew1__s0" in out.stdout and "1 job(s) to run" in out.stdout
    assert ("lstm__hpo07__C__oracle__dg-slew1__s0 <- --config configs/model/lstm_hpo/hpo07.yaml --fold C --seed 0 "
            "--init oracle --device cuda --threads 1") in out.stdout


def _job_lines(name: str) -> list[str]:
    p = MATRIX / name
    if not p.exists():                                    # reports/runs/ is git-ignored: the files live on this machine
        pytest.skip(f"{p} not present")
    return [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]


def test_jobs_files_are_the_registered_runs() -> None:
    ref = _job_lines("step17_lstm_ref.jobs")
    assert ref == [f"--config configs/model/lstm_ref.yaml --fold {f} --seed {s} --init {i} --device cuda"
                   for f in ("C", "A_prime", "B_prime") for s in (0, 1, 2) for i in ("oracle", "cold")]
    hpo = _job_lines("step17_lstm_hpo.jobs")
    assert hpo == [f"--config configs/model/lstm_hpo/hpo{n:02d}.yaml --fold C --seed 0 --init oracle --device cuda"
                   for n in range(1, 23)]


# ----------------------------------------------------------------------------------------------
# selection and collector on fabricated folders (no real run folder is opened)
# ----------------------------------------------------------------------------------------------
def _fake_search(root: Path, arch: str, scores: dict[int, float | None], skip: tuple[int, ...] = ()) -> None:
    """22 fabricated search folders: ``None`` = diverged (failed done.json); metrics.json holds the selection keys
    only."""
    width = {1: 55, 2: 55, 3: 71, 4: 71, 5: 110, 6: 110}
    for i in range(1, 23):
        if i in skip:
            continue
        d = root / f"{arch}__hpo{i:02d}__C__oracle__dg-slew1__s0"
        d.mkdir(parents=True)
        s = scores.get(i, 0.01)
        if s is None:
            (d / "done.json").write_text(json.dumps({"primary": d.name, "status": "failed"}), encoding="utf-8")
            continue
        (d / "done.json").write_text(json.dumps({"primary": d.name, "folders": [d.name]}), encoding="utf-8")
        h = width[(i - 1) % 6 + 1] if i <= 18 else 71
        (d / "metrics.json").write_text(json.dumps({"best_val_score": s, "n_params_total": lstm_param_formula(14, h, 4)
                                                    + 38 * h, "best_epoch": 5, "epochs_run": 105}), encoding="utf-8")


def test_hpo_select_lstm_rule(tmp_path, capsys) -> None:
    sel = _load_script("_lstm17_select", "scripts/16_gru_hpo_select.py")
    assert sel.ARCHS["gru"]["best_cfg"] == sel.BEST_CFG and sel.ARCHS["gru"]["hpo_dir"] == sel.HPO_DIR
    assert sel.ARCHS["lstm"]["best_jobs"] == MATRIX / "step17_lstm_best.jobs"
    runs = tmp_path / "runs"
    # hpo05 (hidden 110) and hpo21 (hidden 71) tie: the smaller parameter count wins; hpo13 / hpo15 diverged (no score)
    _fake_search(runs, "lstm", {5: 0.001, 21: 0.001, 13: None, 15: None})
    cfg, jobs = tmp_path / "lstm_hpo_best.yaml", tmp_path / "step17_lstm_best.jobs"
    args = ["--arch", "lstm", "--runs-root", str(runs), "--best-cfg", str(cfg), "--best-jobs", str(jobs)]
    assert sel.main(args) == 0
    out = capsys.readouterr().out
    assert "winner: hpo21" in out and "diverged, not selectable" in out and "hpo13, hpo15" in out
    best = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    assert (best["model"], best["variant"], best["hidden"], best["tbptt"]) == ("lstm", "hpobest", 71, 1024)
    assert best["hpo"]["selected_from"] == "hpo21" and "§37.2 A" in cfg.read_text(encoding="utf-8").splitlines()[0]
    lines = [ln for ln in jobs.read_text(encoding="utf-8").splitlines() if not ln.startswith("#")]
    assert len(lines) == 18
    assert lines[0] == f"--config {cfg.resolve().as_posix()} --fold C --seed 0 --init oracle --device cuda"
    assert G.load_spec(cfg).primary_name == "lstm__hpobest__C__oracle__dg-slew1__s0"
    # a missing configuration blocks the selection (nothing written)
    runs2 = tmp_path / "runs2"
    _fake_search(runs2, "lstm", {}, skip=(7,))
    cfg2 = tmp_path / "none.yaml"
    assert sel.main(["--arch", "lstm", "--runs-root", str(runs2), "--best-cfg", str(cfg2), "--best-jobs",
                     str(tmp_path / "none.jobs")]) == 1 and not cfg2.exists()
    capsys.readouterr()
    # the GRU folders are not the LSTM search (and vice versa)
    runs3 = tmp_path / "runs3"
    _fake_search(runs3, "gru", {})
    assert sel.main(["--arch", "lstm", "--runs-root", str(runs3), "--dry-run"]) == 1


def _fab_run(root: Path, name: str, fold: str, k: int, meta: dict | None = None, done: bool = False) -> None:
    """A fabricated evaluation folder (random smooth targets, no data) written by the SFAN metric code."""
    from thermal.eval.evaluate import EvalProfile, write_run
    from thermal.train.logging import RunDir
    from thermal.train.sfan_runner import FOLD_DECIMATE

    tests = {"C": (16, 20, 48, 53, 60), "A_prime": (60, 62, 74), "B_prime": (65, 72)}[fold]
    r = np.random.default_rng(k)
    profs, preds = [], {}
    for pid in tests:
        y = 50 + np.cumsum(0.02 * r.standard_normal((2600, 4)), axis=0)
        profs.append(EvalProfile(pid, "test", y, "cold", np.zeros(2600, dtype=bool)))
        preds[pid] = y + 0.5 * r.standard_normal((2600, 4))
    m = {"best_epoch": 10, "epochs_run": 110, "stopped_early": True, "n_params": 24_996, "n_params_h0_map": 2_698,
         "train_time_s": 3.0, "device": "cuda", "best_val_score": 0.001, "val_ids": [71], **(meta or {})}
    write_run(RunDir(name, root), m, {"spec": {}}, preds, profs, TARGET_COLUMNS, FOLD_DECIMATE.get(fold))
    if done:
        (root / name / "done.json").write_text(json.dumps({"primary": name, "folders": [name]}), encoding="utf-8")


def test_collector_lstm_on_fabricated_folders(tmp_path) -> None:
    col = _load_script("_lstm17_collect", "scripts/16_gru_collect.py")
    pairs = (("gru", "ref"), ("gru", "hpobest"), ("lstm", "ref"), ("lstm", "hpobest"))
    assert [col.output_stem(a, v) for a, v in pairs] == \
        ["step16_gru_baseline", "step16_gru_hpobest", "step17_lstm_ref", "step17_lstm_hpobest"]
    root = tmp_path / "runs"
    k = 0
    for fold in col.FOLDS:
        for seed in col.SEEDS:
            for _, init in col.SFAN_ROWS:
                k += 1
                _fab_run(root, col.SFAN_BASE[fold].format(init=init, seed=seed), fold, k)
            for init in ("oracle", "cold"):
                k += 1
                _fab_run(root, f"lstm__ref__{fold}__{init}__dg-slew1__s{seed}", fold, k,
                         {"init": init, "n_params_h0_map": 2_698 if init == "oracle" else 0}, done=True)
    col.RUNS = root
    md, js = tmp_path / "lstm.md", tmp_path / "lstm.json"
    with contextlib.redirect_stdout(io.StringIO()):
        assert col.main(["--arch", "lstm", "--out-md", str(md), "--out-json", str(js)]) == 0
    res = json.loads(js.read_text(encoding="utf-8"))
    assert res["borrowed"] == {} and res["plan"].startswith("§37.2 A")
    for fold in col.FOLDS:
        rows = res["folds"][fold]["rows"]
        lstm = [lab for lab in rows if lab.startswith("LSTM")]
        assert len(rows) == 5 and len(lstm) == 2
        assert rows[lstm[1]]["runs"] == [f"lstm__ref__{fold}__cold__dg-slew1__s{s}" for s in col.SEEDS]
        assert len(res["folds"][fold]["facts"][lstm[0]]) == 3
    text = md.read_text(encoding="utf-8")
    assert text.startswith("# Step 17, plan §37.2 A")
    assert "24,996 parameters (+ 2,698 for the oracle start map)" in text
    assert "dissertation, borrowed" not in text and "**Table G3. LSTM training facts per run**" in text
    assert text.count("| C | oracle |") == 3 and text.count("| B_prime | cold |") == 3
    with pytest.raises(SystemExit):                       # the read is done once
        col.main(["--arch", "lstm", "--out-md", str(md), "--out-json", str(js)])


# ----------------------------------------------------------------------------------------------
# smoke run (real fold C, truncated; validation / HPO sessions only)
# ----------------------------------------------------------------------------------------------
def test_smoke_run_lstm(real_profiles, tmp_path, capsys) -> None:
    from thermal.eval.confirm import read_spec, run_set_complete
    from thermal.train.fold_data import load_fold_data
    from thermal.train.logging import FILES, load_preds, run_complete

    t0 = time.perf_counter()
    spec0 = G.load_spec(LSTM_REF)
    data = load_fold_data("C", spec0.dg)
    for init in ("oracle", "cold"):
        spec = G.load_spec(LSTM_REF, init=init, epochs=2, eval_every=1, threads=1, train_ids=(4, 6), eval_ids=(71, 58),
                           truncate=600)
        res = G.run_gru(spec, runs_root=tmp_path, data=data, log=lambda m: None)
        name = spec.primary_name
        run = tmp_path / name
        assert name == f"lstm__ref__C__{init}__dg-slew1__s0" and run_complete(run)
        for f in FILES + ("done.json", "model.pt", "best.pt"):
            assert (run / f).exists(), (init, f)
        done = json.loads((run / "done.json").read_text(encoding="utf-8"))
        assert done["primary"] == name and done["folders"] == [name] and res["_done"] == done
        assert run_set_complete(tmp_path, name, inits=(init,)) == (True, "")
        assert read_spec(run) == {"variant": "ref", "fold": "C", "seed": 0, "cv_group": None, "cv_val": None}
        met = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
        assert (met["model"], met["init"], met["n_params"], met["n_state"], met["epochs_run"]) == \
            ("lstm", init, 24_996, 142, 2)
        assert met["n_params_h0_map"] == (2_698 if init == "oracle" else 0) and met["val_ids"] == [71]
        assert met["plan"].startswith("§37.2 A") and set(met["param_counts"]) >= {"lstm", "recurrent_head"}
        assert math.isfinite(met["best_val_score"]) and set(met["splits"]) == {"val", "hpo"}
        preds, targets = load_preds(run / "preds.npz")
        assert targets == list(TARGET_COLUMNS) and preds["val/p071/yhat"].shape == (600, 4)
        assert np.isfinite(preds["val/p071/yhat"]).all() and np.isfinite(preds["hpo/p058/yhat"]).all()
        ck = torch.load(run / "model.pt", weights_only=False)
        assert ck["arch"] == "lstm" and "lstm.weight_hh_l0" in ck["state_dict"]
        log = (run / "log.csv").read_text(encoding="utf-8").splitlines()
        assert len(log) == 3 and all(math.isfinite(float(r.split(",")[5])) for r in log[1:])
    cli = _load_script("_lstm17_smoke", "scripts/16_gru_baseline.py")
    assert cli.main(["--config", str(LSTM_REF), "--init", "cold", "--runs-root", str(tmp_path)]) == 0
    assert capsys.readouterr().out.strip() == "skip (done) lstm__ref__C__cold__dg-slew1__s0"
    print(f"LSTM smoke run: {time.perf_counter() - t0:.1f} s", file=sys.stderr)
