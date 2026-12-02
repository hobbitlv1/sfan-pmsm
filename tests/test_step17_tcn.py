"""Step 17 ("A raw-input TCN at the GRU budget"): ``baselines.RawTCN`` and ``arch: tcn`` of
``gru_runner`` -- parameter counts and receptive field, causality (a perturbation at step s changes the outputs at s ..
s + 8,190 only), a window of 8,190 steps of left context reproducing the full pass, the oracle's constant channels, the
whole-session training pass (lanes, masked loss), the recipe files and their refusals, the CLI and the launcher, the
jobs file, the collector (``16_gru_collect.py --arch tcn``) on FABRICATED folders only, and a 3-epoch smoke run of both
variants on truncated fold-C validation / HPO sessions (skips without data/processed/). The GRU and LSTM paths' own
tests: ``tests/test_gru_baseline.py``, ``tests/test_step17_lstm.py`` (unchanged)."""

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
from thermal.models.baselines import (GRU_PARAMS, RNN_ARCHS, TCN_PARAMS_COLD, TCN_PARAMS_ORACLE, TCN_RECEPTIVE_FIELD,
                                      GRUBaseline, RawTCN, receptive_field, tcn_dilations, tcn_param_formula)
from thermal.train import gru_runner as G

TCN_COLD = REPO_ROOT / "configs" / "model" / "tcn_cold.yaml"
TCN_ORACLE = REPO_ROOT / "configs" / "model" / "tcn_oracle.yaml"
TCN_CFG = {"cold": TCN_COLD, "oracle": TCN_ORACLE}
GRU_REF = REPO_ROOT / "configs" / "model" / "gru_ref.yaml"
LSTM_REF = REPO_ROOT / "configs" / "model" / "lstm_ref.yaml"
MATRIX = REPO_ROOT / "reports" / "runs" / "_matrix"
RF = 8_191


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


def _tcn(init: str = "cold", seed: int = 0, double: bool = False) -> RawTCN:
    torch.manual_seed(seed)
    m = RawTCN(PHI_NAMES, init)
    return m.double() if double else m


# ----------------------------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------------------------
def test_parameter_counts_and_receptive_field_are_the_plan_numbers() -> None:
    assert tcn_param_formula(14) == 3 * 14 * 27 + 27 + 11 * (3 * 27 * 27 + 27) + 4 * 27 + 4 == 25_627 == TCN_PARAMS_COLD
    assert tcn_param_formula(18) == 3 * 18 * 27 + 27 + 11 * (3 * 27 ** 2 + 27) + 4 * 27 + 4 == 25_951 == TCN_PARAMS_ORACLE
    assert tcn_dilations() == tuple(2 ** i for i in range(12)) and tcn_dilations()[-1] == 2048
    assert receptive_field() == 1 + 2 * (2 ** 12 - 1) == RF == TCN_RECEPTIVE_FIELD
    assert round(RF * 0.5 / 60, 1) == 68.3                                          # minutes at 2 Hz
    assert round(100 * (TCN_PARAMS_COLD / GRU_PARAMS - 1), 1) == 2.6                # "+2.6 % of the GRU's 24,987"
    for init, n_in, total in (("cold", 14, 25_627), ("oracle", 18, 25_951)):
        m = _tcn(init)
        c = m.param_count()
        assert c == {"tcn": total - 112, "head": 112, "h0_map": 0, "total": total, "receptive_field_steps": RF}
        assert total == sum(p.numel() for p in m.parameters() if p.requires_grad)
        assert m.n_inputs == n_in and m.state_size == 0 and m.receptive_field == RF and m.arch == "tcn"
        assert len(m.convs) == 12 and m.head.in_features == 27 and m.head.out_features == 4
        assert m.convs[0].weight.shape == (27, n_in, 3)
        assert all(cv.weight.shape == (27, 27, 3) for cv in m.convs[1:])
        assert [cv.dilation[0] for cv in m.convs] == list(tcn_dilations()) and all(cv.padding == (0,) for cv in m.convs)
        assert list(m.state_dict()) == [f"convs.{i}.{k}" for i in range(12) for k in ("weight", "bias")] + \
            ["head.weight", "head.bias"]
    assert _tcn("oracle").param_count()["total"] - _tcn("cold").param_count()["total"] == 3 * 4 * 27


def test_seeded_construction_is_deterministic() -> None:
    a, b = _tcn("oracle", 3), _tcn("oracle", 3)
    assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))
    assert not torch.equal(_tcn("oracle", 4).convs[0].weight, a.convs[0].weight)


def test_inputs_inits_and_the_rnn_classes() -> None:
    with pytest.raises(ValueError):
        RawTCN(PHI_NAMES[:13])
    with pytest.raises(ValueError):
        RawTCN(PHI_NAMES[:13] + ("i_d",))
    with pytest.raises(ValueError):
        RawTCN(PHI_NAMES, "lsq")
    assert RNN_ARCHS == ("gru", "lstm")                                             # the TCN is not a GRUBaseline
    with pytest.raises(ValueError):
        GRUBaseline(PHI_NAMES, arch="tcn")


@pytest.mark.parametrize("init", ["cold", "oracle"])
def test_causality_and_the_receptive_field(init: str) -> None:
    """A perturbation of every input channel at step s changes the output at s and s + 8,190 and leaves every output
    before s and after s + 8,190 bit-identical (float64)."""
    m = _tcn(init, 5, double=True)
    g = torch.Generator().manual_seed(1)
    T, s = 9_000, 300
    x = torch.randn(1, T, 14, generator=g, dtype=torch.float64)
    t0 = torch.randn(1, 4, generator=g, dtype=torch.float64)
    x2 = x.clone()
    x2[:, s] += 3.0 * torch.randn(14, generator=g, dtype=torch.float64)
    with torch.no_grad():
        y, none = m(x, t0)
        y2, _ = m(x2, t0)
    assert none is None and y.shape == (1, T, 4)
    d = (y2 - y).abs().amax(dim=-1)[0]
    assert torch.equal(y[:, :s], y2[:, :s])                                         # nothing before the change
    assert torch.equal(y[:, s + RF:], y2[:, s + RF:])                               # nothing beyond the field
    assert d[s] > 0 and d[s + RF - 1] > 0                                           # the change reaches both ends
    changed = torch.nonzero(d > 0).flatten()
    assert int(changed.min()) == s and int(changed.max()) == s + RF - 1


@pytest.mark.parametrize("dtype,tol", [(torch.float64, 1e-12), (torch.float32, 1e-5)])
def test_a_window_with_8190_steps_of_left_context_reproduces_the_full_pass(dtype, tol) -> None:
    """Chunking along time with an overlap of RF - 1 = 8,190 steps (or from t = 0) gives the full-session pass (to
    rounding: CPU kernels may differ by length); the runner predicts in one full pass all the same."""
    m = _tcn("oracle", 6).to(dtype)
    g = torch.Generator().manual_seed(2)
    T = 20_000
    x = torch.randn(1, T, 14, generator=g).to(dtype)
    t0 = torch.randn(1, 4, generator=g).to(dtype)
    with torch.no_grad():
        full, _ = m(x, t0)
        parts = []
        for a in range(0, T, 3_000):
            b = min(T, a + 3_000)
            lo = max(0, a - (RF - 1))
            out, _ = m(x[:, lo:b], t0)
            parts.append(out[:, a - lo:])
        chunked = torch.cat(parts, dim=1)
        short, _ = m(x[:, 1_000:6_000], t0)                    # too little context: the field reaches t < 1,000
    assert chunked.shape == full.shape and float((chunked - full).abs().max()) <= tol
    assert float((short[:, -1] - full[:, 5_999]).abs().max()) > 1e-6


def test_oracle_appends_the_t0_temperatures_as_constant_channels(rng) -> None:
    m = _tcn("oracle", 7)
    a = _inputs(1, 500, rng)
    init = torch.from_numpy(a.init)[None]
    temps0 = m.initial_state(init)
    assert temps0.shape == (1, 4) and torch.equal(temps0, torch.from_numpy(a.y_std[:1]))      # t = 0 only
    phi = torch.from_numpy(a.phi)[None]
    f = m.features(phi, temps0)
    assert f.shape == (1, 500, 18) and torch.equal(f[..., :14], phi)
    assert torch.equal(f[..., 14:], temps0[:, None, :].expand(1, 500, 4))
    with torch.no_grad():
        y, _ = m(phi, temps0)
        y_other, _ = m(phi, temps0 + 0.5)
    assert float((y - y_other).abs().amin(dim=-1).min()) > 0                        # the start reaches every step
    with pytest.raises(ValueError):
        m(phi)
    cold = _tcn("cold", 7)
    with torch.no_grad():
        assert torch.equal(cold(phi)[0], cold(phi, temps0 + 9.0)[0])                # the cold variant ignores it
    assert torch.equal(cold.features(phi), phi)


def test_right_padding_never_reaches_a_real_output(rng) -> None:
    m = _tcn("oracle", 8)
    its = [_inputs(p, T, rng) for p, T in ((1, 1_500), (2, 700), (3, 90))]
    x, _, mask, lengths = G.pad_profiles([it.phi for it in its], [it.y_std for it in its])
    x[~mask] = 1e3                                                                 # garbage in the padded steps
    init = torch.from_numpy(np.stack([it.init for it in its]))
    with torch.no_grad():
        out, _ = m(torch.from_numpy(x), m.initial_state(init))
        for b, it in enumerate(its):
            own, _ = m(torch.from_numpy(it.phi)[None], m.initial_state(torch.from_numpy(it.init)[None]))
            assert float((out[b, :lengths[b]] - own[0]).abs().max()) < 1e-5


# ----------------------------------------------------------------------------------------------
# training path
# ----------------------------------------------------------------------------------------------
def test_whole_session_batches_are_the_gru_lanes_unchunked(rng) -> None:
    inputs = {p: _inputs(p, T, rng) for p, T in ((1, 1_100), (2, 700), (3, 1_300), (4, 90), (5, 2_000))}
    wb = G.WholeSessionBatches(inputs, batch_size=2, seed=3)
    sb = G.SessionBatches(inputs, batch_size=2, tbptt=512, seed=3)
    assert wb.tbptt is None and wb.n_chunks() == 3 == len(sb.lanes(0))
    for epoch in (0, 1, 7):
        got = list(wb(epoch))
        assert [b.ids for b in got] == sb.lanes(epoch) == wb.lanes(epoch)
        for b in got:
            assert b.first and b.t0 == 0 and b.x.shape[1] == max(inputs[p].phi.shape[0] for p in b.ids)
            assert b.init.shape == (len(b.ids), 18) and b.mask.sum() == sum(inputs[p].phi.shape[0] for p in b.ids)


def test_whole_session_step_masks_the_padding_and_trains_every_level(rng) -> None:
    m = _tcn("oracle", 9)
    its = [_inputs(p, T, rng) for p, T in ((1, 1_200), (2, 400))]
    x, y, mask, lengths = G.pad_profiles([it.phi for it in its], [it.y_std for it in its])
    t = torch.from_numpy
    batch = G.SeqBatch(t(x), t(y), t(mask), (1, 2), lengths, t(np.stack([it.init for it in its])), True, 0)
    loss, carry = G.whole_session_step(m, batch, "ignored")
    assert carry is None and torch.isfinite(loss)
    with torch.no_grad():
        out, _ = m(t(x), m.initial_state(batch.init))
        want = sum(float(((out[b, :n] - t(y)[b, :n]) ** 2).sum()) for b, n in enumerate(lengths)) / (lengths.sum() * 4)
    assert abs(float(loss.detach()) - want) < 1e-5 * max(1.0, want)
    y2 = y.copy()
    y2[~mask] = 77.0
    x2 = x.copy()
    x2[~mask] = -5.0
    loss2, _ = G.whole_session_step(m, G.SeqBatch(t(x2), t(y2), t(mask), (1, 2), lengths, batch.init, True, 0), None)
    assert abs(float(loss2.detach()) - float(loss.detach())) < 1e-6 * max(1.0, float(loss.detach()))
    loss.backward()
    assert all(cv.weight.grad is not None and float(cv.weight.grad.abs().sum()) > 0 for cv in m.convs)
    assert float(m.convs[0].weight.grad[:, 14:].abs().sum()) > 0                  # the constant start channels learn


# ----------------------------------------------------------------------------------------------
# recipe files and spec
# ----------------------------------------------------------------------------------------------
def test_tcn_configs_are_the_plan_and_the_gru_recipe() -> None:
    gc = yaml.safe_load(GRU_REF.read_text(encoding="utf-8"))
    cc, oc = (yaml.safe_load(p.read_text(encoding="utf-8")) for p in (TCN_COLD, TCN_ORACLE))
    assert {k for k in set(cc) | set(oc) if cc.get(k) != oc.get(k)} == {"variant", "init", "n_params"}
    for v, c in (("cold", cc), ("oracle", oc)):
        assert (c["model"], c["variant"], c["init"]) == ("tcn", v, v)
        assert (c["channels"], c["levels"], c["kernel"], c["receptive_field"]) == (27, 12, 3, RF)
        assert c["n_params"] == (25_627 if v == "cold" else 25_951) and c["tbptt"] is None and "hidden" not in c
        assert tuple(c["inputs"]) == PHI_NAMES and tuple(c["targets"]) == TARGET_COLUMNS
        assert c["train"] == gc["train"] and c["deglitch"] == gc["deglitch"]
        assert (c["loss"], c["selection"], c["batch_sessions"]) == ("mse-std4", "val-mse4-std", 8)
        assert "Step 17" in TCN_CFG[v].read_text(encoding="utf-8").splitlines()[0]
        spec, gspec = G.load_spec(TCN_CFG[v]), G.load_spec(GRU_REF)
        assert spec.primary_name == f"tcn__{v}__C__{v}__dg-slew1__s0"
        assert (spec.arch, spec.init, spec.variant, spec.hidden, spec.tbptt) == ("tcn", v, v, 27, None)
        diff = {k for k in spec.as_dict() if spec.as_dict()[k] != gspec.as_dict()[k]}
        assert diff == {"arch", "variant", "hidden", "tbptt", "config_path"} | ({"init"} if v == "cold" else set())
        assert G.train_config(spec) == G.train_config(gspec)                        # Adam 1e-3, clip 1, 800, 5, 20, 0
        m = G.build_model(spec)
        assert isinstance(m, RawTCN) and m.init == v
        G.check_param_count(spec, m.param_count())
    assert G.load_spec(TCN_ORACLE, fold="B_prime", seed=2).primary_name == "tcn__oracle__B_prime__oracle__dg-slew1__s2"


def test_tcn_config_refusals() -> None:
    cc = yaml.safe_load(TCN_COLD.read_text(encoding="utf-8"))
    lc = yaml.safe_load(LSTM_REF.read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="init"):
        G.load_spec(TCN_COLD, init="oracle")                                        # the init is the config's
    with pytest.raises(ValueError):
        G.GRUSpec.from_config({**lc, "model": "tcn"})                               # a recurrent recipe is no TCN
    bad = [{"tbptt": 512}, {"levels": 11}, {"kernel": 2}, {"channels": 32}, {"n_params": 25_951}, {"hidden": 27},
           {"variant": "ref"}, {"init": "oracle"}]
    for b in bad:
        with pytest.raises(ValueError):
            G.GRUSpec.from_config({**cc, **b})
    no_tbptt = {k: v for k, v in cc.items() if k != "tbptt"}
    with pytest.raises(ValueError):
        G.GRUSpec.from_config(no_tbptt)
    with pytest.raises(ValueError):
        G.GRUSpec.from_config(cc, tbptt=512)
    with pytest.raises(ValueError):
        G.GRUSpec.from_config(cc, hidden=32)
    spec = G.load_spec(TCN_COLD)
    with pytest.raises(AssertionError):
        G.check_param_count(spec, {"total": TCN_PARAMS_ORACLE, "h0_map": 0, "receptive_field_steps": RF})
    with pytest.raises(AssertionError):
        G.check_param_count(spec, {"total": TCN_PARAMS_COLD, "h0_map": 0, "receptive_field_steps": 4_095})
    G.check_param_count(G.load_spec(TCN_ORACLE), {"total": TCN_PARAMS_ORACLE, "h0_map": 0, "receptive_field_steps": RF})
    assert G.load_spec(GRU_REF).arch == "gru" and G.load_spec(LSTM_REF).arch == "lstm"


# ----------------------------------------------------------------------------------------------
# command line, launcher, jobs file
# ----------------------------------------------------------------------------------------------
def test_cli_print_name_and_dry_run(tmp_path, capsys, processed_ready) -> None:
    cli = _load_script("_tcn17_cli", "scripts/16_gru_baseline.py")
    assert cli.main(["--config", str(TCN_COLD), "--fold", "B_prime", "--seed", "2", "--print-name"]) == 0
    assert capsys.readouterr().out.strip() == "tcn__cold__B_prime__cold__dg-slew1__s2"
    for v, total, h1 in (("cold", 25_627, 25_515), ("oracle", 25_951, 25_839)):
        assert cli.main(["--config", f"configs/model/tcn_{v}.yaml", "--fold", "A_prime", "--seed", "1", "--device", "cuda",
                         "--runs-root", str(tmp_path), "--dry-run"]) == 0
        d = json.loads(capsys.readouterr().out)
        assert d["run"] == f"tcn__{v}__A_prime__{v}__dg-slew1__s1" and d["spec"]["device"] == "cuda"
        assert d["param_counts"] == {"tcn": h1, "head": 112, "h0_map": 0, "total": total, "receptive_field_steps": RF}
        assert (d["spec"]["arch"], d["spec"]["hidden"], d["spec"]["tbptt"], d["spec"]["epochs"]) == ("tcn", 27, None, 800)
        assert d["val_ids"] == [58, 65, 72] and d["n_train_sessions"] == 63
    with pytest.raises(ValueError):
        cli.main(["--config", str(TCN_COLD), "--init", "oracle", "--runs-root", str(tmp_path), "--dry-run"])
    capsys.readouterr()
    assert cli.main(["--print-name"]) == 0                                           # the default stays the GRU
    assert capsys.readouterr().out.strip() == "gru__ref__C__oracle__dg-slew1__s0"


def test_launcher_resolves_tcn_jobs(tmp_path) -> None:
    jobs = tmp_path / "step17_tcn.jobs"
    jobs.write_text("# TCN\n--config configs/model/tcn_oracle.yaml --fold C --seed 0 --device cuda\n"
                    "--config configs/model/tcn_cold.yaml --fold A_prime --seed 2 --device cuda\n", encoding="utf-8")
    done = tmp_path / "runs" / "tcn__oracle__C__oracle__dg-slew1__s0"
    done.mkdir(parents=True)
    (done / "done.json").write_text("{}", encoding="utf-8")
    out = subprocess.run([sys.executable, "-I", "-X", "utf8", str(REPO_ROOT / "scripts" / "15_gpu_jobs.py"), str(jobs),
                          "--script", "scripts/16_gru_baseline.py", "--runs-root", str(tmp_path / "runs"), "--dry-run"],
                         capture_output=True, text=True, cwd=REPO_ROOT, timeout=120)
    assert out.returncode == 0, out.stderr
    assert "skip (done) tcn__oracle__C__oracle__dg-slew1__s0" in out.stdout and "1 job(s) to run" in out.stdout
    assert ("tcn__cold__A_prime__cold__dg-slew1__s2 <- --config configs/model/tcn_cold.yaml --fold A_prime --seed 2 "
            "--device cuda --threads 1") in out.stdout


def test_jobs_file_is_the_registered_runs() -> None:
    p = MATRIX / "step17_tcn.jobs"
    if not p.exists():                                    # reports/runs/ is git-ignored: the file lives on this machine
        pytest.skip(f"{p} not present")
    text = p.read_text(encoding="utf-8").splitlines()
    lines = [ln for ln in text if ln.strip() and not ln.startswith("#")]
    assert lines == [f"--config configs/model/tcn_{v}.yaml --fold {f} --seed {s} --device cuda"
                     for f in ("C", "A_prime", "B_prime") for s in (0, 1, 2) for v in ("oracle", "cold")]
    assert text[0].startswith("# plan §37.2 B") and "--arch tcn" in text[0]


# ----------------------------------------------------------------------------------------------
# collector on fabricated folders (no real run folder is opened)
# ----------------------------------------------------------------------------------------------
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
    m = {"best_epoch": 10, "epochs_run": 110, "stopped_early": True, "n_params": 1_355, "n_params_h0_map": 0,
         "train_time_s": 3.0, "device": "cuda", "best_val_score": 0.001, "val_ids": [71], **(meta or {})}
    write_run(RunDir(name, root), m, {"spec": {}}, preds, profs, TARGET_COLUMNS, FOLD_DECIMATE.get(fold))
    if done:
        (root / name / "done.json").write_text(json.dumps({"primary": name, "folders": [name]}), encoding="utf-8")


def test_collector_tcn_on_fabricated_folders(tmp_path) -> None:
    col = _load_script("_tcn17_collect", "scripts/16_gru_collect.py")
    assert col.output_stem("tcn", "ref") == "step17_tcn" and col.output_stem("lstm", "ref") == "step17_lstm_ref"
    assert col.output_stem("gru", "ref") == "step16_gru_baseline"
    root = tmp_path / "runs"
    k = 0
    for fold in col.FOLDS:
        for seed in col.SEEDS:
            for _, init in col.SFAN_ROWS:
                k += 1
                _fab_run(root, col.SFAN_BASE[fold].format(init=init, seed=seed), fold, k)
            for v in ("oracle", "cold"):
                k += 1
                _fab_run(root, f"tcn__{v}__{fold}__{v}__dg-slew1__s{seed}", fold, k,
                         {"init": v, "n_params": 25_951 if v == "oracle" else 25_627, "n_state": 0,
                          "receptive_field_steps": RF, "chunks_per_epoch": 8}, done=True)
    col.RUNS = root
    md, js = tmp_path / "tcn.md", tmp_path / "tcn.json"
    with pytest.raises(SystemExit):                       # a TCN run's variant is its init: no variant selector
        col.main(["--arch", "tcn", "--gru-variant", "hpobest", "--out-md", str(md), "--out-json", str(js)])
    with contextlib.redirect_stdout(io.StringIO()):
        assert col.main(["--arch", "tcn", "--out-md", str(md), "--out-json", str(js)]) == 0
    res = json.loads(js.read_text(encoding="utf-8"))
    assert res["borrowed"] == {} and res["plan"].startswith("§37.2 B")
    sp = res["samples_per_param"]["variants"]
    assert (sp["cold"]["params"], sp["oracle"]["params"]) == (25_627, 25_951)
    assert sp["cold"]["train_rows"]["C"] == 1_149_194 and round(sp["cold"]["samples_per_param"]["C"], 1) == 44.8
    assert len(res["samples_per_param"]["caveats"]) == 2
    for fold in col.FOLDS:
        rows = res["folds"][fold]["rows"]
        tcn = [lab for lab in rows if lab.startswith("TCN")]
        assert len(rows) == 5 and len(tcn) == 2
        assert "lsq information class" in tcn[0] and "cold class" in tcn[1]
        assert rows[tcn[0]]["runs"] == [f"tcn__oracle__{fold}__oracle__dg-slew1__s{s}" for s in col.SEEDS]
        assert rows[tcn[1]]["runs"] == [f"tcn__cold__{fold}__cold__dg-slew1__s{s}" for s in col.SEEDS]
        facts = res["folds"][fold]["facts"][tcn[0]]
        assert len(facts) == 3 and facts[0]["receptive_field_steps"] == RF and facts[0]["n_state"] == 0
    text = md.read_text(encoding="utf-8")
    assert text.startswith("# Step 17, plan §37.2 B")
    assert "tcn-oracle (25,951 parameters" in text and "tcn-cold (25,627 parameters" in text
    assert "receptive field 8,191 steps (68.3 min)" in text and "**Table G0." in text and "**Table G3. TCN" in text
    assert "dissertation, borrowed" not in text
    assert text.count("| C | tcn-oracle |") == 4 and text.count("| B_prime | tcn-cold |") == 4   # G0 + 3 seeds in G3
    with pytest.raises(SystemExit):                       # the read is done once
        col.main(["--arch", "tcn", "--out-md", str(md), "--out-json", str(js)])
    md.unlink()
    col.RUNS = tmp_path / "nowhere"                       # --render-only opens no run folder
    with contextlib.redirect_stdout(io.StringIO()):
        assert col.main(["--arch", "tcn", "--render-only", "--out-md", str(md), "--out-json", str(js)]) == 0
    assert md.read_text(encoding="utf-8") == text and json.loads(js.read_text(encoding="utf-8"))["time"] == res["time"]


# ----------------------------------------------------------------------------------------------
# smoke run (real fold C, truncated; validation / HPO sessions only)
# ----------------------------------------------------------------------------------------------
def test_smoke_run_tcn(real_profiles, tmp_path, capsys) -> None:
    from thermal.eval.confirm import read_spec, run_set_complete
    from thermal.train.fold_data import load_fold_data
    from thermal.train.logging import FILES, load_preds, run_complete

    t0 = time.perf_counter()
    data = load_fold_data("C", G.load_spec(TCN_COLD).dg)
    for v, total in (("cold", 25_627), ("oracle", 25_951)):
        spec = G.load_spec(TCN_CFG[v], epochs=3, eval_every=1, threads=1, train_ids=(4, 6), eval_ids=(71, 58),
                           truncate=3_000)
        res = G.run_gru(spec, runs_root=tmp_path, data=data, log=lambda m: None,
                        model_cfg=yaml.safe_load(TCN_CFG[v].read_text(encoding="utf-8")))       # as the CLI passes it
        name = spec.primary_name
        run = tmp_path / name
        assert name == f"tcn__{v}__C__{v}__dg-slew1__s0" and run_complete(run)
        for f in FILES + ("done.json", "model.pt", "best.pt"):
            assert (run / f).exists(), (v, f)
        done = json.loads((run / "done.json").read_text(encoding="utf-8"))
        assert done["primary"] == name and done["folders"] == [name] and res["_done"] == done
        assert run_set_complete(tmp_path, name, inits=(v,)) == (True, "")
        assert read_spec(run) == {"variant": v, "fold": "C", "seed": 0, "cv_group": None, "cv_val": None}
        met = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
        assert (met["model"], met["arch"], met["init"], met["n_params"], met["n_params_total"], met["n_state"]) == \
            ("tcn", "tcn", v, total, total, 0)
        assert (met["n_params_h0_map"], met["receptive_field_steps"], met["tbptt"], met["epochs_run"]) == (0, RF, None, 3)
        assert met["plan"].startswith("§37.2 B") and met["chunks_per_epoch"] == 1 and met["val_ids"] == [71]
        assert met["loss"] == "mse-std4" and met["n_inputs"] == (18 if v == "oracle" else 14)
        assert "receptive_field_steps" not in met["param_counts"] and met["param_counts"]["total"] == total
        assert math.isfinite(met["best_val_score"]) and set(met["splits"]) == {"val", "hpo"}
        preds, targets = load_preds(run / "preds.npz")
        assert targets == list(TARGET_COLUMNS) and preds["val/p071/yhat"].shape == (3_000, 4)
        assert np.isfinite(preds["val/p071/yhat"]).all() and np.isfinite(preds["hpo/p058/yhat"]).all()
        ck = torch.load(run / "model.pt", weights_only=False)
        assert ck["arch"] == "tcn" and ck["config"]["receptive_field_steps"] == RF and "convs.11.weight" in ck["state_dict"]
        m = RawTCN(ck["config"]["input_names"], ck["config"]["init"], ck["config"]["channels"], ck["config"]["levels"],
                   ck["config"]["kernel"], ck["config"]["n_targets"])
        m.load_state_dict(ck["state_dict"])                                         # the checkpoint rebuilds the model
        cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
        assert cfg["spec"]["arch"] == "tcn" and cfg["model_config"]["levels"] == 12
        log = (run / "log.csv").read_text(encoding="utf-8").splitlines()
        assert len(log) == 4 and all(math.isfinite(float(r.split(",")[5])) for r in log[1:])
        assert all(math.isfinite(float(r.split(",")[2])) for r in log[1:])         # train_loss
    cli = _load_script("_tcn17_smoke", "scripts/16_gru_baseline.py")
    assert cli.main(["--config", str(TCN_ORACLE), "--runs-root", str(tmp_path)]) == 0
    assert capsys.readouterr().out.strip() == "skip (done) tcn__oracle__C__oracle__dg-slew1__s0"
    print(f"TCN smoke run: {time.perf_counter() - t0:.1f} s", file=sys.stderr)
