"""Step 4b (loss versions on sfan_v3d): config plumbing of every arm, the warm-up identity that makes the per-seed
comparison paired, the job list of the runner, the collect script on synthetic run folders and the paired-difference
helper."""

from __future__ import annotations

import importlib.util
import json
import math
import re
from dataclasses import asdict

import numpy as np
import pytest
import torch
import yaml

from thermal.data.load import REPO_ROOT
from thermal.losses.composite import CompositeLoss, load_loss_config, preset

SCRIPT = REPO_ROOT / "scripts" / "04_collect_results.py"
RUNNER = REPO_ROOT / "scripts" / "04_run_matrix.sh"
BASE_KEYS = {"loss", "loss_mean_head", "ramp", "term/base", "term/mae", "term/peak", "pm/mse_k2", "pm/mae_k", "pm/sm_k",
             "pm/linf_k", "pm/linf_max_k", "stator_winding/mse_k2", "peak/spike_share"}
#: arm -> (logged keys only this arm has, expected differences to preset V1 as {section.key: value})
ARM_SPECS: dict[str, tuple[set[str], dict[str, object]]] = {
    "v3d-v1": (set(), {}),
    "v3d-mse": (set(), {"mean.lambda1": 0.0, "peak.lambda2": 0.0}),
    "v3d-v4": ({"term/ewma", "pm/ebar_ms_k2", "pm/ebar_sm_k"}, {"error_filter.enabled": True}),
    "v3d-v2hot": ({"weights/mean"}, {"hot_region.enabled": True}),
    "v3d-dro": ({"dro/q_max", "dro/q_min"}, {"dro.enabled": True}),
    "v3d-l005": (set(), {"peak.lambda2": 0.05}),
    "v3d-l02": (set(), {"peak.lambda2": 0.2}),
    "v3d-top5": (set(), {"peak.topk_frac": 0.05}),
    "v3d-lse": ({"beta_per_k"}, {"peak.mode": "lse"}),
    "v3d-strong": (set(), {"peak.lambda2": 0.5, "peak.topk_frac": 0.01}),
    "v3d-v4dro": ({"term/ewma", "pm/ebar_ms_k2", "pm/ebar_sm_k", "dro/q_max", "dro/q_min"},
                  {"error_filter.enabled": True, "dro.enabled": True}),
}
ARM_ONLY_KEYS = set().union(*[k for k, _ in ARM_SPECS.values()])


def _collect_module():
    spec = importlib.util.spec_from_file_location("collect_04", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _flat(d: dict, prefix: str = "") -> dict[str, object]:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def _batch(seed: int = 0, B: int = 3, T: int = 600):
    g = torch.Generator().manual_seed(seed)
    t = torch.linspace(0, 1, T)
    y = 40.0 + 50.0 * torch.sin(3.0 * t)[None, :, None] * torch.rand(B, 1, 4, generator=g) + 5 * torch.rand(B, 1, 4, generator=g)
    pred = y + 2.0 * torch.randn(B, T, 4, generator=g)
    mask = torch.ones(B, T, dtype=torch.bool)
    mask[1, 450:] = False                                    # one shorter profile
    return pred.requires_grad_(True), y, mask, torch.tensor([4, 47, 58])


# ----------------------------------------------------------------------------------------------
# config plumbing of every arm
# ----------------------------------------------------------------------------------------------
def test_registry_covers_every_arm_with_the_v3d_model():
    from thermal.models.sfan import SFANConfig
    from thermal.train.sfan_runner import STEP4B_LOSSES, VARIANTS, RunSpec, model_config_dict

    assert set(STEP4B_LOSSES) == set(ARM_SPECS)
    ref = SFANConfig.from_dict(model_config_dict(RunSpec.from_variant("v3-dense"))).to_dict()   # = arm V1 (step 3)
    for v in STEP4B_LOSSES:
        spec = RunSpec.from_variant(v, seed=2)
        assert VARIANTS[v]["model_yaml"] == "configs/model/sfan_v3d.yaml"
        assert spec.epochs == 800 and spec.loss == STEP4B_LOSSES[v]
        assert SFANConfig.from_dict(model_config_dict(spec)).to_dict() == ref, v       # same model -> paired seeds
        assert spec.primary_name == f"sfan__{v}__C__oracle__dg-slew1__s2"
        # identical recipe to the V1 runs except the loss
        d_ref, d = RunSpec.from_variant("v3-dense").as_dict(), spec.as_dict()
        diff = {k for k in d if d[k] != d_ref[k]} - {"variant", "seed", "model", "model_yaml", "loss"}
        assert not diff, (v, diff)


@pytest.mark.parametrize("variant", sorted(ARM_SPECS))
def test_arm_loss_builds_logs_and_differs_from_v1_only_where_intended(variant):
    from thermal.train.sfan_runner import RunSpec, build_loss

    loss_fn, cfg = build_loss(RunSpec.from_variant(variant))
    assert isinstance(loss_fn, CompositeLoss)
    v1 = _flat(asdict(preset("v1")))
    got = _flat(asdict(cfg))
    diff = {k: got[k] for k in v1 if got[k] != v1[k] and k.split(".")[0] not in ("version", "name", "status")}
    assert diff == ARM_SPECS[variant][1]
    pred, y, mask, ids = _batch()
    for epoch in (0, 5, 30, 200):
        loss_fn.set_epoch(epoch)
        loss, logs = loss_fn(pred, y, mask, profile_ids=ids)
        assert torch.isfinite(loss)
        assert BASE_KEYS <= set(logs), BASE_KEYS - set(logs)
        own = ARM_SPECS[variant][0]
        assert own <= set(logs), (variant, own - set(logs))
        assert not ((ARM_ONLY_KEYS - own) & set(logs)), (variant, (ARM_ONLY_KEYS - own) & set(logs))
        loss.backward()
        assert torch.isfinite(pred.grad).all() and pred.grad[1, 450:].abs().max() == 0
        pred.grad = None
    if variant == "v3d-lse":
        assert logs["beta_per_k"] == pytest.approx(4.0)
    if variant == "v3d-dro":
        assert logs["dro/q_max"] > 1.0 > logs["dro/q_min"]


def test_new_loss_yamls_are_additive_and_presets_unchanged():
    d = REPO_ROOT / "configs" / "loss"
    for v in ("v1", "v2", "v3", "v4"):
        assert load_loss_config(d / f"{v}.yaml").to_dict() == preset(v).to_dict()
    for f in ("v1-dro", "v2-hot", "v1-l005", "v1-l02", "v1-top5", "v1-lse", "v1-strong", "v4-dro"):
        raw = yaml.safe_load((d / f"{f}.yaml").read_text())
        assert {"version", "name", "status"} <= set(raw)
        cfg = load_loss_config(d / f"{f}.yaml")                 # strict parse: unknown keys would raise
        assert cfg.upper.loss == "none"                         # no arm trains the upper head jointly (step 5: V3)
    assert load_loss_config(d / "v2-hot.yaml").hot_region.enabled


def test_warmup_is_the_base_term_in_every_arm():
    """r = 0 during the 10 warm-up epochs: every arm's loss equals the plain a-weighted MSE on the same batch, which
    is why the training loss of the first 10 epochs must coincide with V1's at the same seed (pairing check)."""
    from thermal.train.sfan_runner import STEP4B_LOSSES, RunSpec, build_loss

    pred, y, mask, ids = _batch(1)
    vals = {}
    for v in STEP4B_LOSSES:
        loss_fn, _ = build_loss(RunSpec.from_variant(v))
        for epoch in range(10):
            loss_fn.set_epoch(epoch)
            vals[(v, epoch)] = float(loss_fn(pred, y, mask, profile_ids=ids)[0].detach())
    e = (pred - y).detach()
    a = torch.tensor([1.0, 0.3, 0.3, 0.3])
    per = torch.stack([((e[b, mask[b]] ** 2).mean(0) * a).sum() for b in range(3)]).mean()
    for k, val in vals.items():
        assert val == pytest.approx(float(per), rel=1e-6), k
    loss_fn, _ = build_loss(RunSpec.from_variant("v3d-strong"))
    loss_fn.set_epoch(10)
    assert float(loss_fn(pred, y, mask)[0].detach()) > float(per) * (1 + 1e-4)          # ramp starts at epoch 10


def test_runner_job_list_names_registered_variants():
    from thermal.train.sfan_runner import STEP4B_LOSSES

    text = RUNNER.read_text()
    jobs = re.findall(r"^--variant (\S+) --seed (\d)$", text, flags=re.M)
    assert jobs and all(v in STEP4B_LOSSES for v, _ in jobs)
    assert len(set(jobs)) == len(jobs)
    main = {"v3d-mse", "v3d-v4", "v3d-v2hot", "v3d-dro"}
    assert {(v, s) for v in main for s in "012"} <= set(jobs)
    assert ("v3d-v1", "0") not in jobs                                       # V1 = reused step-3 runs
    assert {("v3d-strong", "1"), ("v3d-strong", "2"), ("v3d-v4dro", "0")} <= set(jobs)   # second wave (extra)
    first = [v for v, s in jobs[:5]]
    assert set(first) == main | {"v3d-strong"}                                # highest value first


def test_runner_smoke_dro_arm_writes_terms(real_profiles, tmp_path):
    """A 2-epoch DRO run on 3 short profiles: run folders complete, train_terms.csv carries the DRO weights and the
    model config equals the V1 arm's."""
    from thermal.train.sfan_runner import RunSpec, run_sfan

    spec = RunSpec.from_variant("v3d-dro", epochs=2, min_epochs=0, eval_every=1, train_ids=(4, 47, 6),
                                eval_ids=(16, 71, 58), truncate=2600, figures=False, batch_size=2)
    res = run_sfan(spec, runs_root=tmp_path, log=lambda m: None)
    assert set(res) == {"oracle", "cold", "oracle-pm", "_done"}
    terms = (tmp_path / spec.primary_name / "train_terms.csv").read_text().splitlines()
    head = terms[0].split(",")
    assert {"dro/q_max", "dro/q_min", "pm/mse_k2", "pm/sm_k"} <= set(head)
    cfg = yaml.safe_load((tmp_path / spec.primary_name / "config.yaml").read_text())
    assert cfg["loss"]["dro"]["enabled"] is True and cfg["spec"]["loss"] == "configs/loss/v1-dro.yaml"
    assert res["oracle"]["n_params"] == 1355


# ----------------------------------------------------------------------------------------------
# paired-comparison helper
# ----------------------------------------------------------------------------------------------
def test_paired_diff_helper():
    m = _collect_module()
    p = m.paired_diff({0: 3.0, 1: 2.0, 2: 5.0}, {0: 4.0, 1: 2.5, 2: 4.0})
    assert p["seeds"] == [0, 1, 2] and p["diffs"] == pytest.approx([-1.0, -0.5, 1.0])
    assert p["mean"] == pytest.approx(-1 / 6) and p["std"] == pytest.approx(np.std([-1.0, -0.5, 1.0]))
    assert (p["n"], p["n_better"], p["n_worse"]) == (3, 2, 1)
    p = m.paired_diff({0: 3.0, 3: 1.0}, {0: 2.0, 1: 9.0})                   # only common seeds
    assert p["seeds"] == [0] and p["mean"] == pytest.approx(1.0) and math.isnan(p["std"]) and p["n_worse"] == 1
    p = m.paired_diff({0: float("nan"), 1: 1.0}, {0: 1.0, 1: 1.0})          # NaN seeds dropped; ties are neither
    assert p["seeds"] == [1] and (p["n_better"], p["n_worse"]) == (0, 0)
    p = m.paired_diff({5: 1.0}, {0: 1.0})
    assert p["n"] == 0 and math.isnan(p["mean"])
    assert m.fmt_paired(m.paired_diff({0: 1.0, 1: 2.0}, {0: 2.0, 1: 2.0})) == "-0.50 ± 0.50 (1/2)"
    assert m.fmt_paired(m.paired_diff({}, {})) == "-"


# ----------------------------------------------------------------------------------------------
# collect script on synthetic run folders
# ----------------------------------------------------------------------------------------------
PIDS = {"test": (16, 20), "hpo": (58,), "val": (71,)}
T_SYN = 3000


def _make_arm(root, variant: str, seed: int, bias: float, noise: float, log_offset: float = 0.0, loss_name: str = "x"):
    """Three evaluation folders of one synthetic run: pm error = bias + noise * N(0, 1) (+ a 6 K bump on 20)."""
    from thermal.eval.evaluate import EvalProfile, write_run
    from thermal.train.logging import RunDir

    rng = np.random.default_rng(1000 * seed + 7)
    t = np.arange(T_SYN) * 0.5
    profs, base_pred = [], {}
    for split, ids in PIDS.items():
        for pid in ids:
            y = np.stack([60 + 30 * np.sin(t / 900 + pid), 70 + 20 * np.sin(t / 700), 65 + 10 * np.cos(t / 800),
                          50 + 5 * np.sin(t / 500)], axis=1)
            y[2800, 0] += 6.0                                                   # one label spike (after burn-in)
            profs.append(EvalProfile(pid, split, y, "near_coolant", None))
            e = rng.normal(0.0, 1.0, (T_SYN, 4))
            base_pred[pid] = (y, e)
    out = {}
    for init, extra in (("oracle", 0.0), ("oracle-pm", 0.1), ("cold", 0.5)):
        name = f"sfan__{variant}__C__{init}__dg-slew1__s{seed}"
        run = RunDir(name, root)
        preds = {}
        for pid, (y, e) in base_pred.items():
            yh = y + bias + extra + noise * e
            if pid == 20:
                yh[2600:2700, 0] -= 6.0                                         # hot-region under-prediction
            preds[pid] = yh
        meta = {"run_name": name, "group": name.rsplit("__s", 1)[0], "init": init, "n_params": 1355, "best_epoch": 799,
                "epochs_run": 800, "train_time_s": 3600.0, "epoch_time_s_median": 4.5, "loss_version": variant}
        cfg = {"loss": {"name": loss_name}, "spec": {"variant": variant}}
        out[init] = write_run(run, meta, cfg, preds, profs)
        if init == "oracle":
            with open(run.file("log.csv"), "w") as fh:
                fh.write("epoch,lr,train_loss,n_batches,epoch_time_s,val_linf_robust_after_burn_in\n")
                for ep in range(20):
                    tl = 100.0 / (ep + 1) + (log_offset if ep >= 10 else 0.0)
                    fh.write(f"{ep},0.003,{tl},8,4.5,{'' if ep % 5 else 5.0 - 0.1 * ep}\n")
            keys = ["epoch", "loss", "pm/mse_k2", "pm/mae_k", "pm/sm_k", "pm/linf_max_k"]
            if variant.endswith("dro"):
                keys += ["dro/q_max", "dro/q_min"]
            with open(run.file("train_terms.csv"), "w") as fh:
                fh.write(",".join(keys) + "\n")
                for ep in range(20):
                    fh.write(",".join(str(ep) if k == "epoch" else f"{1.0 + 1.0 / (ep + 1):.4f}" for k in keys) + "\n")
            run.file("stdout.txt").write_text("# provenance\n"
                                              f"# {'ab' * 20}  src/thermal/models/sfan.py\nspec: {{}}\n")
            run.file("done.json").write_text(json.dumps({"primary": name}))
            agg = {"pooled_mse": 0.5 + bias, "rbi_max": 4.0 + noise, "rbi_p90": 3.0 + noise, "rbi_mean": 2.0 + bias,
                   "topk2_mean": 1.5 + noise, "mae_mean": 0.6, "linf_robust_max": 5.0, "max_under": 4.0, "topk2_max": 3.0,
                   "worst_profile": 74}
            run.file("train_fit.json").write_text(json.dumps({"aggregate": agg, "per_profile": []}))
    return out


def test_collect_on_synthetic_run_folders(tmp_path):
    m = _collect_module()
    root = tmp_path / "runs"
    root.mkdir()
    for s in (0, 1):
        _make_arm(root, "v3-dense", s, bias=0.2, noise=1.0)
        _make_arm(root, "v3d-mse", s, bias=0.4, noise=1.0)
        _make_arm(root, "v3d-dro", s, bias=0.2, noise=0.8, log_offset=0.5)
    _make_arm(root, "v3d-strong", 0, bias=0.1, noise=0.5)
    _make_arm(root, "v3d-combo-x", 0, bias=0.3, noise=1.0, loss_name="V1 + V4, λ2 0.2")
    # an unfinished run (no done.json in the primary folder) and a non-arm variant are ignored
    _make_arm(root, "v3d-v4", 0, bias=0.0, noise=0.1)
    (root / "sfan__v3d-v4__C__oracle__dg-slew1__s0" / "done.json").unlink()
    _make_arm(root, "v3", 0, bias=0.0, noise=0.1)

    out_md = tmp_path / "step4b_tables.md"
    summ = m.build(root, out_md, tmp_path / "fig")
    assert list(summ["arms"]) == ["v3-dense", "v3d-mse", "v3d-dro", "v3d-strong", "v3d-combo-x"]
    assert summ["arms"]["v3d-combo-x"]["label"] == "V1 + V4, λ2 0.2 [v3d-combo-x]"
    text = out_md.read_text()
    for sec in ("## 0. Runs", "## 1.1 Headline, oracle init (rule lsq)", "## 1.3 Headline, cold init", "## 3. Selection rule",
                "## 4. Distribution of |e|", "## 5. Paired per-seed comparison against V1", "## 9. Logged training"):
        assert sec in text, sec
    js = json.loads(out_md.with_suffix(".json").read_text())
    assert js["figures"] and all((tmp_path / "fig" / f).exists() for f in js["figures"])

    # paired differences equal the per-seed differences of the headline numbers
    from thermal.eval.report import headline, load_run

    for key, init, src in (("o_mse", "oracle", "pooled_mse"), ("c_rbi", "cold", "rbi_max"), ("o_under", "oracle", "under_max")):
        d = summ["paired"]["diff"]["v3d-mse"][key]
        exp = [headline(load_run(root / f"sfan__v3d-mse__C__{init}__dg-slew1__s{s}"))[src] -
               headline(load_run(root / f"sfan__v3-dense__C__{init}__dg-slew1__s{s}"))[src] for s in (0, 1)]
        assert d["seeds"] == [0, 1] and d["diffs"] == pytest.approx(exp)
    assert summ["paired"]["diff"]["v3d-mse"]["o_mse"]["n_worse"] == 2              # larger bias -> worse MSE
    assert summ["paired"]["diff"]["v3d-strong"]["o_mse"]["seeds"] == [0]

    # selection rule = mean over 58 / 71 of the cold robust L-inf after burn-in, per seed then averaged
    run_c = load_run(root / "sfan__v3d-mse__C__cold__dg-slew1__s1")
    df = run_c.per_profile
    exp_rule = df[(df.target == "pm") & df.split.isin(["hpo", "val"])]["linf_robust_after_burn_in"].mean()
    assert summ["rule"]["summary"]["v3d-mse"]["per_seed"][1] == pytest.approx(exp_rule)
    assert summ["rule"]["winner_any_seeds"] == "v3d-strong"                         # smallest noise + bias (1 seed)
    assert summ["rule"]["winner_seeds"] == 2                                        # verdict among the 2-seed arms
    assert summ["rule"]["winner"] == "v3d-dro"                                      # least noise of the 2-seed arms
    assert summ["rule"]["winner_3seed"] is None                                     # nothing has 3 seeds here

    # |e| quantiles from preds.npz (pooled over the test profiles) match numpy
    run_o = load_run(root / "sfan__v3d-dro__C__oracle__dg-slew1__s0")
    data = np.load(run_o.path / "preds.npz")
    e = np.concatenate([np.abs(data[f"test/p{p:03d}/yhat"][:, 0] - data[f"test/p{p:03d}/y"][:, 0]) for p in (16, 20)])
    q = m.abs_err_quantiles(run_o)
    assert q["p99.9"] == pytest.approx(np.quantile(e, 0.999)) and q["max"] == pytest.approx(e.max()) and q["n"] == e.size
    qr = m.abs_err_quantiles(run_o, robust=True, after_burn_in=True)
    assert qr["n"] < 2 * (T_SYN - m.BURN_IN_STEPS) and qr["max"] >= 6.0 - 4 * 0.8 * 1.0

    # in-sample fit (train_fit.json) enters the paired comparison
    d = summ["paired"]["diff"]["v3d-dro"]
    assert d["tr_rbi_max"]["diffs"] == pytest.approx([-0.2, -0.2]) and d["tr_mse"]["diffs"] == pytest.approx([0.0, 0.0])
    assert "## 8. In-sample fit per arm" in text and "74, 74" in text

    # warm-up identity: identical logs -> 0; DRO's log differs only after epoch 10 -> still 0 over the warm-up
    st = summ["status"]
    assert st["v3d-mse/s0"]["warmup_identity_max_abs"] == 0.0
    assert st["v3d-dro/s1"]["warmup_identity_max_abs"] == 0.0
    assert st["v3d-dro/s1"]["sfan_sha1"] == "ab" * 20


def test_train_fit_helpers(real_profiles):
    """In-sample fit script: top-k statistic by hand, per-profile rows and aggregates on two short training profiles."""
    from types import SimpleNamespace

    from thermal.models.sfan import SFAN, SFANConfig
    from thermal.train.sfan_runner import RunSpec, model_config_dict

    spec = importlib.util.spec_from_file_location("train_fit_04", REPO_ROOT / "scripts" / "04_train_fit.py")
    tf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tf)
    ae = np.arange(100.0)
    keep = np.ones(100, dtype=bool)
    keep[99] = False                                                           # masked step is never selected
    assert tf.topk_mean(ae, keep, 0.02) == pytest.approx(97.5)                 # ceil(0.02 * 99) = 2 -> (98 + 97) / 2
    assert tf.topk_mean(ae, keep, 0.0001) == pytest.approx(98.0)
    torch.manual_seed(0)
    model = SFAN(SFANConfig.from_dict(model_config_dict(RunSpec.from_variant("v3d-v1")))).eval()
    data = SimpleNamespace(fold=SimpleNamespace(train=(4, 47)),
                           raw={4: real_profiles[4][:3000], 47: real_profiles[47][:2600]})
    rows = tf.fit_rows(model, data)
    n = [len(data.raw[4]), len(data.raw[47])]                                  # 47 is shorter than 2600 steps
    assert [r["profile_id"] for r in rows] == [4, 47] and [r["n"] for r in rows] == n
    agg = tf.aggregate_rows(rows)
    assert agg["rbi_max"] == pytest.approx(np.nanmax([r["linf_robust_after_burn_in"] for r in rows]))
    assert agg["pooled_mse"] == pytest.approx((n[0] * rows[0]["mse"] + n[1] * rows[1]["mse"]) / sum(n))
    assert all(math.isfinite(v) for k, v in agg.items() if k != "worst_profile")
