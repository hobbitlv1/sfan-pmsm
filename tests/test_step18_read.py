"""Step 18: the selection rule of the development read and the §34 verdict helper of scripts/18_rwth_anchoring.py."""

from __future__ import annotations

import importlib.util
import math

from thermal.data.load import REPO_ROOT


def _mod():
    spec = importlib.util.spec_from_file_location("s18", REPO_ROOT / "scripts" / "18_rwth_anchoring.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _row(mse, mse_sd=0.1, linf=5.0, linf_sd=0.5, stator=1.0, stator_sd=0.1, n=15, failed=0):
    ms = lambda m, s: {"mean": m, "sd": s, "n": n, "n_failed": failed, "values": []}  # noqa: E731
    return {"mse": ms(mse, mse_sd), "mae": ms(1.0, 0.1), "linf": ms(linf, linf_sd), "bias": ms(0.0, 0.1),
            "stator_mae": ms(stator, stator_sd), "stator_bias": ms(0.0, 0.1)}


def test_mean_sd_and_larger_sd_verdict():
    m = _mod()
    a = m.mean_sd([1.0, 2.0, 3.0])
    assert a["mean"] == 2.0 and abs(a["sd"] - math.sqrt(2.0 / 3.0)) < 1e-12 and a["n_failed"] == 0      # ddof 0
    f = m.mean_sd([1.0, math.nan, 3.0])
    assert math.isnan(f["mean"]) and f["n_failed"] == 1
    v = m.larger_sd_verdict({"mean": 1.0, "sd": 0.2}, {"mean": 1.5, "sd": 0.1})
    assert v["class"] == "better" and v["threshold"] == 0.2 and abs(v["diff"] + 0.5) < 1e-12
    assert m.larger_sd_verdict({"mean": 1.4, "sd": 0.2}, {"mean": 1.5, "sd": 0.1})["class"] == "indistinguishable"
    assert m.larger_sd_verdict({"mean": 1.9, "sd": 0.2}, {"mean": 1.5, "sd": 0.1})["class"] == "worse"
    assert m.larger_sd_verdict({"mean": math.nan, "sd": 0.2}, {"mean": 1.5, "sd": 0.1})["class"] == "n/a"


def test_selection_rule_of_plan_38_3():
    m = _mod()
    base_a, base_s = _row(2.97, 0.91, linf=5.25, linf_sd=0.70, stator=2.0, stator_sd=0.2), _row(2.31, 0.47, linf=4.53, linf_sd=0.5, stator=2.0, stator_sd=0.2)
    def cv(a2, s3, s1s3):
        return {"v3d-rwth-A": {"oracle": base_a}, "v3d-rwth-S1": {"oracle": base_s},
                "v3d-rwth-A2": {"oracle": a2}, "v3d-rwth-S3": {"oracle": s3}, "v3d-rwth-S1S3": {"oracle": s1s3}}
    # A2 better on MSE beyond the larger sd, L-inf not worse -> selected; S3 better; S1S3 better but higher MSE -> not read
    sel = m.select(cv(_row(1.5, 0.3, linf=5.0), _row(1.2, 0.2, linf=4.0, stator=2.0), _row(1.4, 0.2, linf=4.0, stator=2.0)))
    assert sel["selected"] == ["v3d-rwth-A2", "v3d-rwth-S3"] and not sel["null_outcome"]
    assert sel["arms"]["v3d-rwth-S1S3"]["status"].startswith("passes_not_read")
    # the stability gate: an arm with a worse L-inf beyond the larger sd is not selected even with a better MSE
    sel = m.select(cv(_row(1.5, 0.3, linf=6.5, linf_sd=0.3), _row(3.0, 0.2), _row(3.0, 0.2)))
    assert sel["arms"]["v3d-rwth-A2"]["status"] == "fails_gate" and sel["null_outcome"]
    # a non-finite run fails the gate; an S arm whose stator MAE worsens beyond the larger sd is not selected
    sel = m.select(cv(_row(1.5, 0.3, failed=1), _row(1.2, 0.2, stator=2.6, stator_sd=0.2), _row(3.0, 0.2)))
    assert sel["arms"]["v3d-rwth-A2"]["status"] == "fails_gate" and sel["arms"]["v3d-rwth-S3"]["status"] == "not_better"
    assert sel["null_outcome"]
    # indistinguishable MSE -> not better; a tie goes to the base
    sel = m.select(cv(_row(2.5, 0.9), _row(2.1, 0.5), _row(2.0, 0.5)))
    assert sel["null_outcome"] and all(r["status"] == "not_better" for r in sel["arms"].values())
    # incomplete rows (fewer than 15 runs) -> incomplete, never selected
    sel = m.select(cv(_row(1.0, 0.1, n=14), _row(1.0, 0.1), _row(1.0, 0.1)))
    assert sel["arms"]["v3d-rwth-A2"]["status"] == "incomplete" and "v3d-rwth-A2" not in sel["selected"]
