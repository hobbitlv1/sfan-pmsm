"""End-to-end smoke tests of the step-1 runners on the real fold C (skip without data/processed/)."""

from __future__ import annotations

import json
import math

import yaml

from thermal.data.load import REPO_ROOT
from thermal.train.logging import FILES


def test_ridge_foster_run_writes_all_artefacts(real_profiles, tmp_path) -> None:
    from thermal.train.anchors import run_closed_form

    cfg = yaml.safe_load((REPO_ROOT / "configs/model/ridge_foster.yaml").read_text())
    m = run_closed_form(cfg, "C", runs_root=tmp_path)
    run = tmp_path / m["run_name"]
    for f in FILES:
        assert (run / f).exists(), f
    met = json.loads((run / "metrics.json").read_text())
    pm = met["splits"]["test"]["pm"]
    assert pm["n_profiles"] == 5 and set(pm["by_start_class"]) == {"warm", "near_coolant"}
    assert 0 < pm["metrics"]["linf"]["max"] < 50 and math.isfinite(pm["pooled"]["mse"])
    assert met["n_params"] == 4 * 81 and set(met["alpha_per_target"]) == {"pm", "stator_winding", "stator_tooth",
                                                                          "stator_yoke"}


def test_tnn_runner_smoke(real_profiles, tmp_path) -> None:
    from thermal.train.anchors import run_trained

    cfg = yaml.safe_load((REPO_ROOT / "configs/model/tnn_ref.yaml").read_text())
    cfg["init"] = "cold"
    cfg["train"].update({"epochs": 1, "max_batches_per_epoch": 2, "num_threads": 1})
    m = run_trained(cfg, "C", 0, runs_root=tmp_path)
    assert m["n_params"] == 506 and m["epochs_run"] == 1 and m["init"] == "cold"
    log = (tmp_path / m["run_name"] / "log.csv").read_text().splitlines()
    assert len(log) == 2 and log[1].split(",")[3] == "2"          # header + 1 epoch with 2 TBPTT chunks
