"""Run artefact convention (evaluate -> write_run -> load_runs) and the markdown tables of report.py."""

from __future__ import annotations

import json

import numpy as np

from thermal.data.splits import Fold
from thermal.eval.evaluate import EvalProfile, evaluate_predictions, write_run
from thermal.eval.report import headline, load_runs, per_profile_table, summary_table
from thermal.train.logging import FILES, RunDir, load_preds


def _profiles(rng: np.random.Generator) -> list[EvalProfile]:
    out = []
    for pid, split, sc in ((1, "test", "warm"), (2, "test", "near_coolant"), (3, "val", "near_coolant")):
        y = 40 + rng.standard_normal((3000, 4)).cumsum(axis=0) * 0.05
        out.append(EvalProfile(pid, split, y, sc, None))
    return out


def test_write_and_load_runs(tmp_path, rng: np.random.Generator) -> None:
    profs = _profiles(rng)
    for seed, off in ((0, 1.0), (1, 2.0)):
        preds = {p.pid: p.y + off for p in profs}
        name = f"toy__C__s{seed}"
        write_run(RunDir(name, tmp_path), {"run_name": name, "group": "toy__C", "n_params": 10,
                                           "train_time_s": 1.0, "seed": seed},
                  {"model": "toy"}, preds, profs, decimate_splits={"test": 8},
                  log_rows=[{"epoch": 0, "train_loss": 0.1}])
        for f in FILES:
            assert (tmp_path / name / f).exists()
    m = json.loads((tmp_path / "toy__C__s0" / "metrics.json").read_text())
    assert m["splits"]["test"]["pm"]["metrics"]["linf"]["max"] == 1.0
    assert "test@0.25Hz" in m["splits"] and "mean4" in m["splits"]["val"]
    preds, targets = load_preds(tmp_path / "toy__C__s1" / "preds.npz")
    assert targets[0] == "pm" and preds["test/p001/yhat"].shape == (3000, 4)

    runs = load_runs(tmp_path)
    assert [r.group for r in runs] == ["toy__C", "toy__C"]
    h = headline(runs[1])
    assert h["linf_max"] == 2.0 and h["bias"] == 2.0 and h["warm_linf"] == 2.0 and h["t4_linf"] == 2.0
    tab = summary_table(runs)
    assert "toy__C" in tab and "1.50 ± 0.50" in tab                  # L-inf mean +- std over the 2 seeds
    pp = per_profile_table(runs, metric="linf")
    assert "| 1 | 2 |" in pp.splitlines()[0].replace("run group ", "")


def test_evaluate_predictions_rows(rng: np.random.Generator) -> None:
    profs = _profiles(rng)
    rows, summary = evaluate_predictions({p.pid: p.y for p in profs}, profs)
    assert len(rows) == 3 * 5 and summary["test"]["pm"]["n_profiles"] == 2
    assert summary["test"]["pm"]["metrics"]["mse"]["max"] == 0.0
    assert set(summary) == {"test", "val"}
    assert Fold("x", (1,), (), (), (2,)).role_of(2) == "test"
