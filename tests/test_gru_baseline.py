"""Step 16 (E1): the GRU baseline -- model, start rules, TBPTT path, selection score, CLI, launcher,
and a 2-epoch smoke run on truncated fold-C sessions (validation / HPO sessions only; skips without data/processed/)."""

from __future__ import annotations

import importlib.util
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
from thermal.data.load import COLUMNS, REPO_ROOT, TARGET_COLUMNS
from thermal.models.baselines import GRU_PARAMS, GRUBaseline, OracleH0, gru_param_formula
from thermal.train import gru_runner as G
from thermal.train.adapters import ProfileArrays
from thermal.train.loop import TrainConfig

CFG_PATH = REPO_ROOT / "configs" / "model" / "gru_ref.yaml"


def _load_script(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _raw(T: int, rng: np.random.Generator) -> np.ndarray:
    """Synthetic cached profile [T, 12] (plausible magnitudes; nothing physical)."""
    raw = np.zeros((T, len(COLUMNS)), dtype=np.float32)
    for j, c in enumerate(COLUMNS):
        scale = {"motor_speed": 3000.0, "coolant": 40.0, "ambient": 25.0}.get(c, 60.0)
        raw[:, j] = scale * (0.5 + 0.2 * rng.standard_normal(T))
    return raw


def _inputs(pid: int, T: int, rng: np.random.Generator) -> G.GRUInputs:
    mean, std = np.full(4, 60.0), np.array([19.0, 29.0, 23.0, 20.0])
    return G.gru_inputs(_raw(T, rng), pid, mean, std)


# ----------------------------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------------------------
def test_parameter_count_is_the_recipe() -> None:
    assert gru_param_formula(14, 83, 4) == 3 * (83 * (14 + 83) + 2 * 83) + 4 * (83 + 1) == 24_987 == GRU_PARAMS
    m = GRUBaseline(PHI_NAMES, init="oracle")
    c = m.param_count()
    assert c["recurrent_head"] == 24_987 and c["gru"] == 24_651 and c["head"] == 336
    assert c["h0_map"] == 83 * (4 + 14) + 83 == 1_577 and c["total"] == 24_987 + 1_577
    assert c["total"] == sum(p.numel() for p in m.parameters() if p.requires_grad)
    cold = GRUBaseline(PHI_NAMES, init="cold").param_count()
    assert cold["h0_map"] == 0 and cold["total"] == 24_987


def test_inputs_are_the_14_phi_channels() -> None:
    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    assert tuple(cfg["inputs"]) == PHI_NAMES and len(cfg["inputs"]) == 14 and cfg["hidden"] == 83
    assert cfg["n_params"] == GRU_PARAMS and tuple(cfg["targets"]) == TARGET_COLUMNS
    spec = G.load_spec()
    assert spec.primary_name == "gru__ref__C__oracle__dg-slew1__s0" and spec.dg.tag == "dg-slew1"
    tc = G.train_config(spec)
    assert (tc.optimizer, tc.lr, tc.weight_decay, tc.schedule, tc.epochs, tc.eval_every, tc.patience,
            tc.grad_clip, tc.ema_decay, tc.restore_best) == ("adam", 1e-3, 0.0, "constant", 800, 5, 20, 1.0, None, True)
    assert (spec.tbptt, spec.batch_size) == (512, 8)
    with pytest.raises(ValueError):
        GRUBaseline(PHI_NAMES[:13])
    with pytest.raises(ValueError):
        GRUBaseline(PHI_NAMES[:13] + ("i_d",))
    with pytest.raises(ValueError):
        GRUBaseline(PHI_NAMES, init="lsq")
    with pytest.raises(ValueError):
        G.build_model(G.GRUSpec(input_names=tuple(reversed(PHI_NAMES))))


def test_forward_shapes_and_default_start() -> None:
    torch.manual_seed(0)
    m = GRUBaseline(PHI_NAMES, init="cold")
    x = torch.randn(3, 50, 14)
    y, h = m(x)
    assert y.shape == (3, 50, 4) and h.shape == (3, 83)
    y0, h0 = m(x, torch.zeros(3, 83))
    assert torch.equal(y, y0) and torch.equal(h, h0)


def test_cold_start_is_zero() -> None:
    m = GRUBaseline(PHI_NAMES, init="cold")
    feat = torch.randn(5, 18)
    h0 = m.initial_state(feat)
    assert h0.shape == (5, 83) and torch.count_nonzero(h0) == 0 and m.h0_oracle is None
    with pytest.raises(RuntimeError):
        m.make_h0_oracle(feat[:, :4], feat[:, 4:])


def test_oracle_start_uses_t0_only(rng) -> None:
    torch.manual_seed(1)
    m = GRUBaseline(PHI_NAMES, init="oracle")
    raw = _raw(400, rng)
    mean, std = np.full(4, 60.0), np.array([19.0, 29.0, 23.0, 20.0])
    a = G.gru_inputs(raw, 1, mean, std)
    later = raw.copy()
    later[1:] += 7.0 * rng.standard_normal(later[1:].shape).astype(np.float32)   # every column, every t >= 1
    b = G.gru_inputs(later, 1, mean, std)
    assert not np.allclose(a.phi[1:], b.phi[1:]) and not np.allclose(a.y_std[1:], b.y_std[1:])
    assert np.array_equal(a.init, b.init)
    assert np.array_equal(a.init, np.concatenate([a.y_std[0], a.phi[0]]))
    ha = m.initial_state(torch.from_numpy(a.init)[None])
    hb = m.initial_state(torch.from_numpy(b.init)[None])
    assert torch.equal(ha, hb) and torch.count_nonzero(ha) > 0
    assert torch.allclose(ha, m.make_h0_oracle(torch.from_numpy(a.y_std[:1]), torch.from_numpy(a.phi[:1])))
    first = raw.copy()
    first[0] += 3.0
    c = G.gru_inputs(first, 1, mean, std)
    assert not torch.allclose(ha, m.initial_state(torch.from_numpy(c.init)[None]))
    assert isinstance(m.h0_oracle, OracleH0)


def test_tbptt_with_carried_state_reproduces_full_sequence() -> None:
    torch.manual_seed(2)
    m = GRUBaseline(PHI_NAMES, init="oracle")
    x = torch.randn(2, 1300, 14)
    h0 = m.initial_state(torch.randn(2, 18))
    with torch.no_grad():
        full, h_full = m(x, h0)
        outs, h = [], h0
        for t0 in range(0, x.shape[1], 512):
            o, h = m.step(x[:, t0:t0 + 512], h.detach())
            outs.append(o)
    chunked = torch.cat(outs, dim=1)
    assert float((chunked - full).abs().max()) < 1e-5 and float((h - h_full).abs().max()) < 1e-5


def test_session_batches_carry_the_state_over_whole_sessions(rng) -> None:
    """The training path (``SessionBatches`` + ``tbptt_step``) sees every session whole, from its own start, with
    the state carried chunk to chunk: its chunk outputs equal the full-session forward on the real samples."""
    torch.manual_seed(3)
    m = GRUBaseline(PHI_NAMES, init="oracle")
    inputs = {p: _inputs(p, T, rng) for p, T in ((1, 1100), (2, 700), (3, 1300), (4, 90))}
    sb = G.SessionBatches(inputs, batch_size=2, tbptt=512, seed=0)
    lanes = sb.lanes(0)
    assert sorted(p for ids in lanes for p in ids) == [1, 2, 3, 4] and sb.n_chunks() == 3 + 2
    outs: dict[int, list[np.ndarray]] = {p: [] for p in inputs}
    carry = None
    n = 0
    with torch.no_grad():
        for ch in sb(0):
            h = m.initial_state(torch.from_numpy(ch.init)) if ch.first else carry
            o, carry = m.step(torch.from_numpy(ch.x), h)
            loss, _ = G.tbptt_step(m, G.SeqBatch(torch.from_numpy(ch.x), torch.from_numpy(ch.y),
                                                 torch.from_numpy(ch.mask), ch.ids, ch.lengths,
                                                 torch.from_numpy(ch.init), ch.first, ch.t0),
                                   None if ch.first else h)
            assert torch.isfinite(loss)
            for b, p in enumerate(ch.ids):
                outs[p].append(o[b].numpy()[ch.mask[b]])
            n += 1
        assert n == sb.n_chunks()
        for p, it in inputs.items():
            full, _ = m(torch.from_numpy(it.phi)[None], m.initial_state(torch.from_numpy(it.init)[None]))
            got = np.concatenate(outs[p])
            assert got.shape == (it.phi.shape[0], 4)
            assert float(np.abs(got - full[0].numpy()).max()) < 1e-5


def test_tbptt_step_loss_ignores_padding(rng) -> None:
    torch.manual_seed(4)
    m = GRUBaseline(PHI_NAMES, init="cold")
    inputs = {1: _inputs(1, 300, rng), 2: _inputs(2, 120, rng)}
    sb = G.SessionBatches(inputs, batch_size=2, tbptt=512, seed=0)
    (ch,) = list(sb(0))
    t = lambda a: torch.from_numpy(np.asarray(a))  # noqa: E731
    b = G.SeqBatch(t(ch.x), t(ch.y), t(ch.mask), ch.ids, ch.lengths, t(ch.init), True, 0)
    loss, _ = G.tbptt_step(m, b, None)
    y2 = b.y.clone()
    y2[1, 120:] = 1e6                                     # padded samples of the short lane
    loss2, _ = G.tbptt_step(m, G.SeqBatch(b.x, y2, b.mask, b.ids, b.lengths, b.init, True, 0), None)
    with torch.no_grad():
        out, _ = m(b.x)
        e = ((out - b.y) ** 2)[b.mask]
    assert torch.equal(loss, loss2) and abs(float(loss.detach()) - float(e.mean())) < 1e-6


def test_selection_score_is_pooled_standardised_mse(rng) -> None:
    std = np.array([2.0, 4.0, 1.0, 5.0])
    profs = [ProfileArrays(1, np.zeros((10, 14), np.float32), 50 + rng.standard_normal((10, 4)), {}),
             ProfileArrays(2, np.zeros((30, 14), np.float32), 60 + rng.standard_normal((30, 4)), {})]
    off = {1: rng.standard_normal((10, 4)), 2: rng.standard_normal((30, 4))}
    fn = G.make_selection_fn(np.zeros(4), std)
    model = torch.nn.Linear(1, 1)
    score, info = fn(model, lambda m, p: p.y + off[p.pid], profs, TrainConfig())
    se = sum(float(((off[p] / std) ** 2).sum()) for p in (1, 2))
    assert abs(score - se / (40 * 4)) < 1e-12 and score == info["val_mse4_std"]
    assert abs(info["val_mse4_k2"] - sum(float((off[p] ** 2).sum()) for p in (1, 2)) / 160) < 1e-12
    assert abs(info["val_mse"] - np.mean([np.mean(off[p][:, 0] ** 2) for p in (1, 2)])) < 1e-12

    def bad(m, p):
        y = p.y + off[p.pid]
        if p.pid == 2:
            y[3, 1] = np.nan
        return y

    score, info = fn(model, bad, profs, TrainConfig())
    assert math.isinf(score) and info["val_n_failed_profiles"] == 1 and math.isnan(info["val_mse"])


# ----------------------------------------------------------------------------------------------
# command line and launcher
# ----------------------------------------------------------------------------------------------
def test_cli_print_name_and_refuses_a_finished_run(tmp_path, capsys) -> None:
    cli = _load_script("_gru16_cli", "scripts/16_gru_baseline.py")
    assert cli.main(["--fold", "B_prime", "--seed", "2", "--init", "cold", "--print-name"]) == 0
    assert capsys.readouterr().out.strip() == "gru__ref__B_prime__cold__dg-slew1__s2"
    d = tmp_path / "gru__ref__C__oracle__dg-slew1__s1"
    d.mkdir()
    (d / "done.json").write_text(json.dumps({"primary": d.name, "folders": [d.name]}), encoding="utf-8")
    assert cli.main(["--fold", "C", "--seed", "1", "--init", "oracle", "--runs-root", str(tmp_path)]) == 0
    assert capsys.readouterr().out.strip() == f"skip (done) {d.name}"
    (d / "done.json").write_text(json.dumps({"primary": d.name, "status": "failed"}), encoding="utf-8")
    assert cli.main(["--fold", "C", "--seed", "1", "--init", "oracle", "--runs-root", str(tmp_path)]) == 1
    assert "skip (FAILED" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main(["--fold", "D", "--seed", "0", "--print-name"])          # the recipe's folds only


def test_launcher_runs_any_script(tmp_path) -> None:
    jobs = tmp_path / "step16_gru.jobs"
    jobs.write_text("# GRU E1\n--fold C --seed 0 --init oracle\n--fold A_prime --seed 1 --init cold\n",
                    encoding="utf-8")
    done = tmp_path / "runs" / "gru__ref__C__oracle__dg-slew1__s0"
    done.mkdir(parents=True)
    (done / "done.json").write_text("{}", encoding="utf-8")
    out = subprocess.run([sys.executable, "-I", "-X", "utf8", str(REPO_ROOT / "scripts" / "15_gpu_jobs.py"), str(jobs),
                          "--script", "scripts/16_gru_baseline.py", "--runs-root", str(tmp_path / "runs"),
                          "--dry-run"], capture_output=True, text=True, cwd=REPO_ROOT, timeout=120)
    assert out.returncode == 0, out.stderr
    assert "skip (done) gru__ref__C__oracle__dg-slew1__s0" in out.stdout
    assert "1 job(s) to run" in out.stdout and "script scripts/16_gru_baseline.py" in out.stdout
    assert "gru__ref__A_prime__cold__dg-slew1__s1 <- --fold A_prime --seed 1 --init cold --device cuda --threads 1" \
        in out.stdout
    launcher = _load_script("_gpu_jobs15", "scripts/15_gpu_jobs.py")
    assert launcher.DEFAULT_SCRIPT == "scripts/02b_train_sfan.py"
    assert launcher.script_path() == REPO_ROOT / "scripts" / "02b_train_sfan.py"


# ----------------------------------------------------------------------------------------------
# smoke run (real fold C, truncated; validation / HPO sessions only)
# ----------------------------------------------------------------------------------------------
def test_smoke_run_writes_the_run_folder_contract(real_profiles, tmp_path, capsys) -> None:
    from thermal.eval.confirm import read_spec, run_set_complete
    from thermal.train.fold_data import load_fold_data
    from thermal.train.logging import FILES, load_preds, run_complete

    t0 = time.perf_counter()
    data = load_fold_data("C", G.load_spec().dg)
    for init in ("oracle", "cold"):
        spec = G.load_spec(init=init, epochs=2, eval_every=1, threads=1, train_ids=(4, 6), eval_ids=(71, 58),
                           truncate=600)
        res = G.run_gru(spec, runs_root=tmp_path, data=data, log=lambda m: None)
        name = spec.primary_name
        run = tmp_path / name
        assert name == f"gru__ref__C__{init}__dg-slew1__s0" and run_complete(run)
        for f in FILES + ("done.json", "model.pt", "best.pt"):
            assert (run / f).exists(), (init, f)
        done = json.loads((run / "done.json").read_text(encoding="utf-8"))
        assert done["primary"] == name and done["folders"] == [name] and res["_done"] == done
        assert run_set_complete(tmp_path, name, inits=(init,)) == (True, "")
        assert read_spec(run) == {"variant": "ref", "fold": "C", "seed": 0, "cv_group": None, "cv_val": None}
        met = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
        assert met["init"] == init and met["n_params"] == 24_987 and met["epochs_run"] == 2
        assert met["n_params_h0_map"] == (1_577 if init == "oracle" else 0) and met["val_ids"] == [71]
        assert set(met["splits"]) == {"val", "hpo"} and met["targets"] == list(TARGET_COLUMNS)
        preds, targets = load_preds(run / "preds.npz")
        assert targets == list(TARGET_COLUMNS) and set(preds) == {"val/p071/y", "val/p071/yhat", "hpo/p058/y",
                                                                  "hpo/p058/yhat"}
        assert preds["val/p071/yhat"].shape == (600, 4) and np.isfinite(preds["val/p071/yhat"]).all()
        log = (run / "log.csv").read_text(encoding="utf-8").splitlines()
        assert len(log) == 3 and all(math.isfinite(float(r.split(",")[5])) for r in log[1:])   # val_score column
    cli = _load_script("_gru16_smoke", "scripts/16_gru_baseline.py")
    assert cli.main(["--fold", "C", "--seed", "0", "--init", "cold", "--runs-root", str(tmp_path)]) == 0
    assert capsys.readouterr().out.strip() == "skip (done) gru__ref__C__cold__dg-slew1__s0"
    print(f"smoke run: {time.perf_counter() - t0:.1f} s", file=sys.stderr)
