"""Step 17: the step-1 EWMA-TCN on folds C, A', B' x seeds 0-2 with the current de-glitch (dg-slew1),
cold class. The fold / seed / init options and the run names, the run-folder schema of a two-epoch truncated training
on a tiny synthetic fold (readable by the step-16 GRU collector), the step-1 parameter count, the run-once guard."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from thermal.data.load import COLUMNS, REPO_ROOT
from thermal.data.splits import Fold
from thermal.eval.evaluate import eval_profiles
from thermal.train.anchors import EWMA_TCN_INITS, run_trained, trained_run_name
from thermal.train.fold_data import DeglitchSpec, FoldData
from thermal.train.logging import FILES, run_complete

CFG_PATH = REPO_ROOT / "configs" / "model" / "ewma_tcn_baseline.yaml"
FOLDS = ("C", "A_prime", "B_prime")
SEEDS = (0, 1, 2)
STEP1_PARAMS = 7924                                  # reports/step1_anchors.md; tests/test_anchor_models.py
#: the folds' held-out roles
ROLES = {"C": {"val": (71,), "test": (16, 20, 48, 53, 60)},
         "A_prime": {"val": (58, 65, 72), "test": (60, 62, 74)},
         "B_prime": {"val": (58,), "test": (65, 72)}}


def _cfg(**train) -> dict:
    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    cfg["train"].update(train)
    return cfg


def _load_script(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------------------------------------
# options, names, the unchanged recipe
# ----------------------------------------------------------------------------------------------
def test_config_is_the_step1_recipe() -> None:
    cfg = _cfg()
    assert cfg["model"] == "ewma_tcn" and cfg["variant"] == "tpel" and cfg["window"] == 32 and cfg["stride"] == 4
    assert cfg["model_kwargs"] == {"channels": 16, "kernel": 2, "shared_dilations": [1, 2], "head_dilations": [4, 8]}
    t = cfg["train"]
    assert (t["optimizer"], t["lr"], t["schedule"], t["patience"], t["device"], t["num_threads"]) == \
        ("adam", 0.001, "plateau", 15, "cpu", 4)
    assert "init" not in cfg                          # the label comes from the command line (--init cold)


def test_current_deglitch_is_the_gru_and_sfan_one() -> None:
    gru = yaml.safe_load((REPO_ROOT / "configs" / "model" / "gru_ref.yaml").read_text(encoding="utf-8"))["deglitch"]
    dg = DeglitchSpec("slew")                         # 01_run_anchors.py --deglitch slew (window 5, --max-step 1.0)
    assert dg.as_dict() == gru and dg.tag == "dg-slew1"


@pytest.mark.parametrize("fold", FOLDS)
@pytest.mark.parametrize("seed", SEEDS)
def test_run_names_of_the_nine_runs(fold: str, seed: int) -> None:
    cfg = {**_cfg(), "init": "cold"}
    assert trained_run_name(cfg, fold, seed, DeglitchSpec("slew")) == f"ewma_tcn__tpel__{fold}__cold__dg-slew1__s{seed}"


def test_step1_names_unchanged_and_labels_checked() -> None:
    cfg = _cfg()
    assert EWMA_TCN_INITS == ("na", "cold")
    assert trained_run_name(cfg, "C", 0, DeglitchSpec()) == "ewma_tcn__tpel__C__na__dg-none__s0"    # step 1's folder
    with pytest.raises(ValueError):
        trained_run_name({**cfg, "init": "oracle"}, "C", 0, DeglitchSpec("slew"))   # a stateless model has no start


def test_folds_resolve_with_their_validation_and_test_sessions(real_profiles) -> None:
    from thermal.data.load import load_config, resolve
    from thermal.data.splits import load_splits

    folds, _ = load_splits(resolve(load_config()["paths"]["processed_dir"]) / "splits.json")
    for name, roles in ROLES.items():
        f = folds[name]
        assert tuple(f.val) == roles["val"] and tuple(f.test) == roles["test"]
        assert not (set(f.val) | set(f.test)) & set(f.train)


@pytest.mark.parametrize("fold", FOLDS)
def test_cli_parses_fold_seed_init_and_refuses_an_existing_folder(tmp_path: Path, fold: str) -> None:
    cli = _load_script("run_anchors_01", "scripts/01_run_anchors.py")
    name = f"ewma_tcn__tpel__{fold}__cold__dg-slew1__s2"
    (tmp_path / name).mkdir()
    with pytest.raises(FileExistsError):                # before any data is loaded or any file is written
        cli.main(["--model", "ewma_tcn", "--fold", fold, "--seed", "2", "--init", "cold", "--deglitch", "slew",
                  "--refuse-existing", "--runs-root", str(tmp_path)])
    assert list((tmp_path / name).iterdir()) == []


# ----------------------------------------------------------------------------------------------
# a two-epoch truncated training on a tiny synthetic fold (the B' roles, so the GRU collector's test ids apply)
# ----------------------------------------------------------------------------------------------
def _synthetic_profile(T: int, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(T) / 600.0
    c = {k: i for i, k in enumerate(COLUMNS)}
    x = np.zeros((T, len(COLUMNS)), dtype=np.float32)
    x[:, c["u_d"]] = -50 + 20 * np.sin(t + rng.uniform(0, 3))
    x[:, c["u_q"]] = 80 + 30 * np.sin(0.7 * t + rng.uniform(0, 3))
    x[:, c["i_d"]] = -60 + 40 * np.sin(1.3 * t + rng.uniform(0, 3))
    x[:, c["i_q"]] = 30 + 50 * np.sin(0.4 * t + rng.uniform(0, 3))
    x[:, c["motor_speed"]] = 2000 + 1500 * np.sin(0.2 * t + rng.uniform(0, 3))
    x[:, c["coolant"]] = 25 + 5 * np.sin(0.05 * t)
    x[:, c["ambient"]] = 24 + rng.normal(0, 0.1, T)
    x[:, c["torque"]] = x[:, c["i_q"]] * 0.5
    load = np.convolve(np.abs(x[:, c["i_q"]]), np.ones(400) / 400, mode="same")
    for k, g in (("pm", 0.4), ("stator_winding", 0.6), ("stator_tooth", 0.5), ("stator_yoke", 0.3)):
        x[:, c[k]] = x[:, c["coolant"]] + g * load + rng.normal(0, 0.2, T)
    return x


def _synthetic_fold(T: int = 2600) -> FoldData:
    rng = np.random.default_rng(0)
    fold = Fold("B_prime", train=(1, 2, 3), val=(58,), hpo=(), test=(65, 72))
    raw = {p: _synthetic_profile(T, rng) for p in (1, 2, 3, 58, 65, 72)}
    evals = eval_profiles(fold, raw, None, ("test", "val"))
    return FoldData(fold, raw, None, None, evals, DeglitchSpec("slew"))


@pytest.fixture(scope="module")
def synthetic_run(tmp_path_factory) -> tuple[Path, dict, dict]:
    root = tmp_path_factory.mktemp("runs")
    cfg = {**_cfg(epochs=2, max_batches_per_epoch=2, num_threads=1), "init": "cold"}
    m = run_trained(cfg, "B_prime", 1, DeglitchSpec("slew"), data=_synthetic_fold(), runs_root=root)
    return root, cfg, m


def test_truncated_run_writes_the_folder_schema(synthetic_run) -> None:
    root, _, m = synthetic_run
    name = "ewma_tcn__tpel__B_prime__cold__dg-slew1__s1"
    run = root / name
    assert m["run_name"] == name
    for f in (*FILES, "best.pt", "done.json"):
        assert (run / f).exists(), f
    assert run_complete(run)
    met = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    assert (met["arch"], met["model"], met["init"], met["fold"], met["seed"]) == ("ewma_tcn", "ewma_tcn", "cold",
                                                                                  "B_prime", 1)
    assert met["n_params"] == met["n_params_total"] == STEP1_PARAMS and met["n_params_h0_map"] == 0
    assert met["epochs_run"] == 2 and 0 <= met["best_epoch"] <= 1 and met["device"] == "cpu"
    assert met["val_ids"] == [58] and met["deglitch"] == {"mode": "slew", "window": 5, "max_step_k": 1.0}
    assert {"test", "val", "test@0.25Hz"} <= set(met["splits"])
    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    assert cfg["spec"]["init"] == "cold" and cfg["spec"]["arch"] == "ewma_tcn" and cfg["spec"]["fold"] == "B_prime"
    assert cfg["model"]["model_kwargs"]["channels"] == 16 and cfg["train"]["epochs"] == 2

    done = json.loads((run / "done.json").read_text(encoding="utf-8"))
    assert done["primary"] == name and done["folders"] == [name]
    assert (done["arch"], done["init"], done["n_params"], done["epochs_run"]) == ("ewma_tcn", "cold", STEP1_PARAMS, 2)
    assert done["best_epoch"] == met["best_epoch"] and done["wall_s"] >= done["train_time_s"] > 0
    t = done["summary"]["test"]
    for k in ("pooled_mse", "linf_max", "rbi_max", "t4_pooled_mse", "t4_linf_max"):
        assert np.isfinite(t[k]), k
    assert t["pooled_mse"] == pytest.approx(met["splits"]["test"]["pm"]["pooled"]["mse"])
    ps = done["per_session_linf"]["test"]
    assert set(ps["pm"]) == set(ps["t4"]) == {"65", "72"}
    assert max(ps["pm"].values()) == pytest.approx(t["linf_max"])
    assert max(ps["t4"].values()) == pytest.approx(t["t4_linf_max"])
    assert all(ps["t4"][p] >= ps["pm"][p] for p in ps["pm"])


def test_truncated_run_is_read_by_the_gru_collector(synthetic_run, monkeypatch) -> None:
    root, _, _ = synthetic_run
    col = _load_script("gru_collect_16", "scripts/16_gru_collect.py")
    monkeypatch.setattr(col, "RUNS", root)
    r = col.read_folder("ewma_tcn__tpel__B_prime__cold__dg-slew1__s1", "B_prime", require_init="cold")
    done = json.loads((root / r["run"] / "done.json").read_text(encoding="utf-8"))
    assert r["facts"]["n_params"] == STEP1_PARAMS and r["facts"]["init"] == "cold" and r["facts"]["val_ids"] == [58]
    assert r["test"]["pooled_mse"] == pytest.approx(done["summary"]["test"]["pooled_mse"])
    assert "test@0.25Hz" in r and set(r["per_session_linf"]) == {65, 72}
    for pid, v in r["per_session_linf"].items():            # float32 preds.npz vs float64 evaluation rows
        assert v == pytest.approx(done["per_session_linf"]["test"]["pm"][str(pid)], abs=1e-3)


def test_parameter_count_is_step1s(synthetic_run) -> None:
    from thermal.models.ewma_tcn import EwmaTCN, n_params
    from thermal.train.anchors import _ewma_tcn_setup

    _, cfg, m = synthetic_run
    model, *_ = _ewma_tcn_setup(cfg, _synthetic_fold(), 0)
    mk = cfg["model_kwargs"]
    ref = EwmaTCN(108, mk["channels"], mk["kernel"], tuple(mk["shared_dilations"]), tuple(mk["head_dilations"]))
    assert n_params(model) == n_params(ref) == m["n_params"] == STEP1_PARAMS


def test_refuse_existing_after_a_run(synthetic_run) -> None:
    root, cfg, _ = synthetic_run
    before = sorted(p.name for p in (root / "ewma_tcn__tpel__B_prime__cold__dg-slew1__s1").iterdir())
    with pytest.raises(FileExistsError):
        run_trained(cfg, "B_prime", 1, DeglitchSpec("slew"), data=_synthetic_fold(), runs_root=root,
                    refuse_existing=True)
    assert sorted(p.name for p in (root / "ewma_tcn__tpel__B_prime__cold__dg-slew1__s1").iterdir()) == before
