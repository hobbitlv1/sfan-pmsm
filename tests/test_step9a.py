"""Step 9a (cross-fold headline numbers, ensembles, SOTA comparison): ensemble averaging on synthetic predictions, the
0.25-Hz block-mean evaluation and the 4-target aggregates, the compare_sota renderer (same protocol only, footnotes),
the globally normalised group-DRO, the step-9 run registry / runner job list, and runner artefacts of a tiny A'/B' run
(multi-profile early stopping, 0.25-Hz split, train + val)."""

from __future__ import annotations

import csv
import importlib.util
import math
import re
import shutil
import subprocess

import numpy as np
import pytest
import torch

from thermal.data.load import REPO_ROOT, TARGET_COLUMNS
from thermal.eval import compare_sota as cs
from thermal.eval import ensemble as ens
from thermal.eval.evaluate import EvalProfile, evaluate_predictions
from thermal.eval.metrics import decimate_mean, profile_metrics
from thermal.train.logging import RunDir

RUNNER = REPO_ROOT / "scripts" / "09_run_matrix.sh"


def _profiles(rng, n: int = 3, T: int = 4000) -> tuple[list[EvalProfile], dict[int, np.ndarray]]:
    t = np.arange(T) * 0.5
    profs, y = [], {}
    for i in range(n):
        Y = np.stack([40 + 20 * np.sin(t / (900 + 100 * i + 50 * k)) for k in range(4)], axis=1)
        y[100 + i] = Y
        profs.append(EvalProfile(100 + i, "test", Y, "near_coolant" if i else "warm", None))
    return profs, y


# ----------------------------------------------------------------------------------------------
# ensembles
# ----------------------------------------------------------------------------------------------
def test_ensemble_mean_is_member_average_and_checks_members(rng):
    a = {1: rng.normal(size=(50, 4)), 2: rng.normal(size=(30, 4))}
    b = {1: rng.normal(size=(50, 4)), 2: rng.normal(size=(30, 4))}
    c = {1: rng.normal(size=(50, 4)), 2: rng.normal(size=(30, 4))}
    m = ens.ensemble_mean([a, b, c])
    for p in (1, 2):
        np.testing.assert_allclose(m[p], (a[p] + b[p] + c[p]) / 3.0, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(ens.ensemble_mean([a])[1], a[1])
    with pytest.raises(ValueError):
        ens.ensemble_mean([a, {1: b[1]}])                       # different profile sets
    with pytest.raises(ValueError):
        ens.ensemble_mean([a, {1: b[1][:40], 2: b[2]}])         # different lengths
    with pytest.raises(ValueError):
        ens.ensemble_mean([])
    assert ens.member_subsets([0, 1, 2], 2) == [(0, 1), (0, 2), (1, 2)]
    assert ens.member_subsets([0, 1, 2], 3) == [(0, 1, 2)]
    with pytest.raises(ValueError):
        ens.member_subsets([0, 1], 3)


def test_ensemble_mse_never_exceeds_mean_member_mse(rng):
    """Jensen: the MSE of the mean prediction <= the mean of the member MSEs (per profile and pooled)."""
    profs, y = _profiles(rng)
    members = [{p: y[p] + rng.normal(0.3 * k, 1.0 + 0.2 * k, size=y[p].shape) for p in y} for k in range(3)]
    member_mse = [ens.evaluate(m, profs)[1]["test"]["pm"]["pooled"]["mse"] for m in members]
    e_mse = ens.evaluate(ens.ensemble_mean(members), profs)[1]["test"]["pm"]["pooled"]["mse"]
    assert e_mse <= np.mean(member_mse) + 1e-12
    row = ens.headline_row(ens.evaluate(ens.ensemble_mean(members), profs)[1])
    assert set(ens.HEADLINE_FIELDS) <= set(row) and "t4_pooled_mse" in row


def test_preds_roundtrip_through_run_folder(tmp_path, rng):
    """write_preds (run convention) -> load_preds -> member_yhat gives back the predictions (float32 storage)."""
    profs, y = _profiles(rng, n=2, T=300)
    yhat = {p: y[p] + rng.normal(size=y[p].shape) for p in y}
    run = RunDir("sfan__x__B_prime__oracle__dg-slew1__s0", tmp_path)
    run.write_preds({f"test/p{p:03d}/{k}": v for p in y for k, v in (("y", y[p]), ("yhat", yhat[p]))}, TARGET_COLUMNS)
    back = ens.member_yhat(ens.load_preds(run.path))
    for p in y:
        np.testing.assert_allclose(back[p], yhat[p].astype(np.float32), rtol=0, atol=0)


def test_shares_after_burn_in(rng):
    profs, y = _profiles(rng, n=2, T=4000)                      # 2000 s > 20-min burn-in
    yhat = {p: y[p].copy() for p in y}
    b = 2400
    yhat[100][b:b + 100, 0] += 3.0                               # 100 samples of 3 K after the burn-in
    yhat[100][:50, 0] += 10.0                                    # start transient: not counted after the burn-in
    s = ens.shares_after_burn_in(yhat, profs)
    n_after = 4000 - b
    assert s["gt2p5_bi"] == pytest.approx(0.5 * 100 / n_after)
    assert s["gt5_bi"] == 0.0


def test_mcu_cost():
    c = ens.mcu_cost(3)
    assert c["params"] == 3 * 1355 and c["state_values"] == 3 * 73 and c["members"] == 3


# ----------------------------------------------------------------------------------------------
# 0.25-Hz block means and 4-target aggregates
# ----------------------------------------------------------------------------------------------
def test_quarter_hz_block_mean_evaluation(rng):
    profs, y = _profiles(rng, n=2, T=4003)                      # incomplete last block dropped
    yhat = {p: y[p] + rng.normal(0, 0.2, size=y[p].shape) for p in y}
    yhat[101][1001, 0] += 8.0                                    # one-sample glitch of 8 K
    rows, summ = evaluate_predictions(yhat, profs, TARGET_COLUMNS, decimate_splits={"test": 8})
    assert "test@0.25Hz" in summ
    r = next(r for r in rows if r["split"] == "test@0.25Hz" and r["profile_id"] == 101 and r["target"] == "pm")
    ref = profile_metrics(decimate_mean(y[101][:, 0], 8), decimate_mean(yhat[101][:, 0], 8), ts=4.0)
    assert r["n"] == 4003 // 8
    for k in ("mse", "linf", "linf_robust_after_burn_in", "share_gt_2p5"):
        assert r[k] == pytest.approx(ref[k])
    r2 = next(r for r in rows if r["split"] == "test" and r["profile_id"] == 101 and r["target"] == "pm")
    assert r2["linf"] > 7.5 and r["linf"] < 2.0                  # block means shrink the single-sample glitch by 8x
    np.testing.assert_allclose(decimate_mean(np.arange(16.0), 8), [3.5, 11.5])


def test_four_target_aggregates(rng):
    profs, y = _profiles(rng, n=2, T=1000)
    yhat = {p: y[p] + rng.normal(0, 1.0, size=y[p].shape) for p in y}
    yhat[100][10, 2] += 9.0                                      # stator tooth owns the L-inf
    _, summ = evaluate_predictions(yhat, profs, TARGET_COLUMNS)
    t4 = ens.four_target(summ)
    e = np.concatenate([(yhat[p] - y[p]).ravel() for p in y])
    assert t4["t4_pooled_mse"] == pytest.approx(float(np.mean(e ** 2)))
    per_t = [max(np.abs(yhat[p][:, j] - y[p][:, j]).max() for p in y) for j in range(4)]
    assert t4["t4_linf_max"] == pytest.approx(max(per_t))
    assert t4["t4_linf_mean"] == pytest.approx(float(np.mean(per_t)))
    assert math.isnan(ens.four_target(summ, "nope")["t4_pooled_mse"])


# ----------------------------------------------------------------------------------------------
# compare_sota
# ----------------------------------------------------------------------------------------------
def _ours(fold: str, **kw) -> cs.Ours:
    base = dict(method="SFAN", fold=fold, target="pm", mse=(1.0, 0.1), linf=(5.0, 0.5), init="oracle-lsq")
    base.update(kw)
    return cs.Ours(**base)


def test_compare_sota_same_protocol_only():
    md = cs.render_comparison([_ours("B_prime", target="agg4", rate_hz=0.25, linf_mean_targets=(4.0, 0.2))], "B_prime")
    assert "pfNDM" in md and "complexNDM" in md
    assert "GRU (dissertation" not in md and "TNN, HPO" not in md  # other protocols' rows never appear
    assert "Protocol D" in md and "0.25 Hz" in md and "[4.00 ± 0.20]" in md
    with pytest.raises(ValueError):
        cs.render_comparison([_ours("C")], "B_prime")              # an entry of another fold is refused
    md_c = cs.render_comparison([_ours("C"), _ours("C", kind="ensemble", n_seeds=3, params="4,065")], "C")
    assert "GRU (dissertation 2024)" in md_c and "| pfNDM |" not in md_c and "4,065" in md_c


def test_compare_sota_footnotes_are_complete():
    for p in cs.PUBLISHED:
        assert p.protocol in cs.PROTOCOLS
        assert set(p.caveats) <= set(cs.FOOTNOTES), p.method
    md = cs.render_comparison([_ours("A_prime", kind="anchor", n_seeds=1), _ours("A_prime", init="cold")], "A_prime")
    table, notes = md.split("\n\n", 2)[1], md.split("\n\n", 2)[2]
    marks = set()
    for line in table.splitlines()[2:]:
        marks |= {int(x) for x in line.rsplit("|", 2)[-2].replace(" ", "").split(",") if x}
    listed = {int(m.group(1)) for m in re.finditer(r"^(\d+)\. ", notes, re.M)}
    assert marks == listed == set(range(1, len(listed) + 1))
    for key in ("init_oracle", "mse_pooled", "leakage_cross", "anchor", "a_prime_val", "spikes"):
        assert cs.FOOTNOTES[key][:40] in md
    assert cs.FOOTNOTES["leakage"][:60] not in md                # the fold-C leakage note belongs to fold C rows
    with pytest.raises(KeyError):
        cs.render_comparison([_ours("A_prime", caveats=("no_such_caveat",))], "A_prime")


def test_compare_sota_render_all_lists_unreproduced_protocols():
    md = cs.render_all({"C": [_ours("C")]})
    assert "Not reproduced" in md and "protocol A" in md and "protocol E/F" in md
    assert cs.FOLD_PROTOCOL == {"A_prime": "B", "C": "C", "B_prime": "D"}
    pubs = cs.published_for("D")
    assert {p.method for p in pubs} == {"pfNDM", "complexNDM"} and all(p.rate_hz == 0.25 for p in pubs)
    gru = next(p for p in cs.PUBLISHED if p.method.startswith("GRU"))
    assert (gru.mse, gru.linf, gru.protocol) == (2.2, 4.1, "C")


# ----------------------------------------------------------------------------------------------
# runner: registry, global DRO, job list, tiny A'/B' runs
# ----------------------------------------------------------------------------------------------
def test_step9_registry_and_global_dro_loss():
    from thermal.losses.dro import GroupDRO
    from thermal.train.sfan_runner import FOLD_DECIMATE, RunSpec, build_loss, GlobalGroupDRO

    for v in ("v3d-v1", "v3d-gdro", "v3d-strong", "v3d-v1-trainval"):
        s = RunSpec.from_variant(v, fold="A_prime")
        assert s.model_yaml == "configs/model/sfan_v3d.yaml" and s.epochs == 800
        assert (REPO_ROOT / s.loss).exists()
        assert s.primary_name == f"sfan__{v}__A_prime__oracle__dg-slew1__s0"
    g = RunSpec.from_variant("v3d-gdro")
    assert g.dro_norm == "global" and g.loss.endswith("v1-dro.yaml")
    tv = RunSpec.from_variant("v3d-v1-trainval")
    assert tv.train_on_val and tv.patience is None and not tv.restore_best
    assert RunSpec.from_variant("v3d-v1").dro_norm == "batch" and RunSpec().restore_best
    assert type(build_loss(g)[0].dro) is GlobalGroupDRO
    assert type(build_loss(RunSpec.from_variant("v3d-dro"))[0].dro) is GroupDRO
    assert build_loss(RunSpec.from_variant("v3d-v1"))[0].dro is None
    with pytest.raises(ValueError):
        build_loss(RunSpec.from_variant("v3d-gdro", dro_norm="nope"))
    assert FOLD_DECIMATE == {"B_prime": {"test": 8}}


def test_global_dro_normalises_over_all_profiles():
    from thermal.losses.dro import GroupDRO
    from thermal.train.sfan_runner import GlobalGroupDRO

    eta = 0.25
    stats = torch.tensor([1.0, 1.5, 2.0, 2.5, 6.0, 7.0, 8.0, 9.0])
    ids = torch.arange(2, 10)
    for cls in (GroupDRO, GlobalGroupDRO):
        d = cls(eta=eta, ema=0.9)
        d.train()
        d(ids, stats)                                            # every profile seen once
        easy = d(ids[:4], stats[:4])                             # a batch of the four easy profiles
        if cls is GroupDRO:
            assert float(easy.mean()) == pytest.approx(1.0)      # batch-normalised: the easy batch averages 1
        else:
            w = torch.exp(eta * stats)
            ref = w / w.mean()
            np.testing.assert_allclose(easy.numpy(), ref[:4].numpy(), rtol=1e-5)
            assert float(easy.mean()) < 0.5                       # globally: the easy profiles weigh less than 1
            full = d.weights(ids, stats)
            assert float(full.mean()) == pytest.approx(1.0, rel=1e-5)
    d = GlobalGroupDRO(eta=eta)
    v = d.weights(torch.tensor([3, 4]), torch.tensor([1.0, 2.0]), torch.tensor([True, False]))
    assert float(v[1]) == 0.0 and float(v[0]) == pytest.approx(1.0)  # unseen, single valid profile -> 1
    off = GlobalGroupDRO(eta=0.0)
    assert torch.equal(off.weights(torch.tensor([3, 4]), torch.tensor([1.0, 2.0])), torch.ones(2))


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash on the PATH (Windows): the shell syntax check needs it")
def test_run_matrix_shell_syntax():
    subprocess.run(["bash", "-n", str(RUNNER)], check=True)


def test_run_matrix_job_list():
    from thermal.train.sfan_runner import VARIANTS

    text = RUNNER.read_text(encoding="utf-8")
    jobs = text.split("default_jobs() {", 1)[1].split("JOBS\n}", 1)[0].split("<<'JOBS'\n", 1)[1].strip().splitlines()
    train = [j for j in jobs if not j.startswith("margin ")]
    margin = [j for j in jobs if j.startswith("margin ")]
    assert len(train) == 16 and len(margin) == 6
    for j in train:
        v = re.search(r"--variant (\S+)", j).group(1)
        assert v in VARIANTS and re.search(r"--fold (A_prime|B_prime)", j)
    v1 = [j for j in train if "--variant v3d-v1 " in j]
    assert len(v1) == 6 and train[:6] == v1                      # priority 1 first
    for j in margin:
        assert re.search(r"--base-run sfan__v3d-v1__(A_prime|B_prime)__oracle__dg-slew1__s[012] --name q95", j)


@pytest.mark.usefixtures("real_profiles")
@pytest.mark.parametrize("variant,fold,n_val,n_batches", [("v3d-v1", "A_prime", 3, 1), ("v3d-v1-trainval", "B_prime", 1, 2)])
def test_tiny_cross_fold_run_artefacts(tmp_path, variant, fold, n_val, n_batches):
    from thermal.train.sfan_runner import RunSpec, is_done, run_sfan

    spec = RunSpec.from_variant(variant, fold=fold, seed=0, epochs=4, min_epochs=1, eval_every=2, truncate=2600,
                                train_ids=(2, 3, 4, 5, 6, 7, 8, 9), figures=False, threads=1)
    res = run_sfan(spec, runs_root=tmp_path, log=lambda m: None)
    assert is_done(spec, tmp_path)
    for tag in ("oracle", "cold", "oracle-pm"):
        assert (tmp_path / spec.run_name(tag) / "metrics.json").exists()
        splits = res[tag]["splits"]
        assert ("test@0.25Hz" in splits) == (fold == "B_prime")
        assert splits["val"]["pm"]["n_profiles"] == n_val
    with open(tmp_path / spec.primary_name / "log.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert {int(r["n_batches"]) for r in rows} == {n_batches}     # B' train + val: 8 + 1 profiles -> 2 lanes
    assert any(r["val_score"] for r in rows)
    if variant == "v3d-v1":                                       # composite = mean + 0.5 max over the 3 val profiles
        best = float(res["oracle"]["best_val_score"])
        assert math.isfinite(best) and best > 0
    else:
        assert res["oracle"]["weights"] == "final epoch (EMA)" and res["oracle"]["stopped_early"] is False


def test_step9a_scripts_import():
    for name in ("09_ensemble.py", "09_collect_results.py", "09_compare_sota.py"):
        spec = importlib.util.spec_from_file_location(name.replace(".py", ""), REPO_ROOT / "scripts" / name)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert callable(mod.main)


# ----------------------------------------------------------------------------------------------
# running-start init, seed CIs / session bootstrap, stride subsampling, corrected provenance
# ----------------------------------------------------------------------------------------------
def _tiny_sfan(seed: int = 0):
    from thermal.models.sfan import SFAN, SFANConfig
    from thermal.train.sfan_runner import RunSpec, model_config_dict

    torch.manual_seed(seed)
    m = SFAN(SFANConfig.from_dict(model_config_dict(RunSpec.from_variant("v3d-v1"))))
    with torch.no_grad():                                    # non-trivial head (zero-init readout gives r = 0)
        for p in m.net.head.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return m.double().eval()


def test_running_start_state_is_steady_and_fits_t0():
    from thermal.train.sfan_runner import running_start_state

    m = _tiny_sfan()
    for prm in m.parameters():
        prm.requires_grad_(False)
    B, T = 2, 400
    g = torch.Generator().manual_seed(1)
    phi0 = 0.5 * torch.rand(B, 14, generator=g, dtype=torch.float64)
    tc0, ta0 = torch.tensor([40.0, 60.0], dtype=torch.float64), torch.tensor([25.0, 30.0], dtype=torch.float64)
    y0 = torch.tensor([[70.0, 80.0, 75.0, 65.0], [62.0, 90.0, 85.0, 70.0]], dtype=torch.float64)
    phi = phi0[:, None, :].expand(B, T, 14).contiguous()
    tc, ta = tc0[:, None].expand(B, T), ta0[:, None].expand(B, T)
    P0 = m.channels(phi0)
    for steady in (False, True):
        st = running_start_state(m, phi0, tc0, ta0, y0, steady_corrections=steady)
        assert torch.allclose(st.s, P0[:, None, :].expand_as(st.s))                  # s_k,j = P_j(0) for every pole
        out = m.forward_profiles(phi, tc, ta, None, init=st, return_aux=True)
        assert torch.allclose(out.aux["P_states"][:, -1], st.s, atol=1e-12)          # loss states stay put
    st0 = running_start_state(m, phi0, tc0, ta0, y0, steady_corrections=False)
    assert st0.c is not None and float(st0.c.abs().max()) == 0.0                   # declared rule: cbar = 0
    # damped fixed point: the converged all-steady state does not depend on the iteration budget
    a = running_start_state(m, phi0, tc0, ta0, y0, steady_corrections=True, tol_k=1e-9, iters=400)
    b2 = running_start_state(m, phi0, tc0, ta0, y0, steady_corrections=True, tol_k=1e-9, iters=800)
    assert torch.allclose(a.b, b2.b, atol=1e-6) and torch.allclose(a.c, b2.c, atol=1e-6)
    # a session that really starts in the model's own steady state (b = T_b, cbar = c(phi0, tokens)): the all-steady
    # rule recovers that state from the four measured temperatures and the output stays constant from t = 0
    tb = m.dyn.boundary(tc0, ta0)[:, None].expand(B, m.cfg.K)
    s_ss = P0[:, None, :].expand(B, m.cfg.K, m.cfg.J)
    rho, mu = m.net.head_outputs(phi0, m.dyn.tokens(s_ss, tb, tc0))
    c_ss = m.dyn.correction_inputs(rho, mu)
    y_ss = m.dyn.spine(s_ss, tb) + c_ss[:, m.dyn.point_rows]
    st = running_start_state(m, phi0, tc0, ta0, y_ss.detach(), steady_corrections=True, tol_k=1e-10, iters=500)
    assert torch.allclose(st.b, tb, atol=1e-6) and torch.allclose(st.c, c_ss, atol=1e-6)
    out = m.forward_profiles(phi, tc, ta, None, init=st)
    assert float((out.y - y_ss[:, None]).abs().max()) < 1e-6


def test_seed_ci_bootstrap_and_stride():
    m, lo, hi = ens.seed_ci([1.0, 2.0, 3.0])
    assert m == 2.0 and hi - m == pytest.approx(4.302653 * 1.0 / math.sqrt(3), rel=1e-5) and lo < m < hi
    assert math.isnan(ens.seed_ci([1.0])[1])
    per = [{"sse": 10.0, "n": 10.0, "linf": 3.0}, {"sse": 40.0, "n": 10.0, "linf": 5.0}]
    bs = ens.session_bootstrap(per, n_boot=4000)
    assert bs["pooled_mse"][0] == pytest.approx(1.0) and bs["pooled_mse"][1] == pytest.approx(4.0)
    assert bs["linf"] == [3.0, 5.0] and bs["loo_pooled_mse"] == [1.0, 4.0] and bs["loo_linf"] == [3.0, 5.0]
    pl = ens.pooled(per)
    assert pl == {"pooled_mse": 2.5, "profile_mean_mse": 2.5, "linf": 5.0}
    np.testing.assert_array_equal(ens.stride(np.arange(20), 8), [0, 8])
    y = np.zeros((16, 4))
    yh = np.zeros((16, 4))
    yh[3, 2] = 2.0
    st = ens.error_stats(y, yh)
    assert st["pm"]["sse"] == 0.0 and st["t4"] == {"sse": 4.0, "n": 64.0, "linf": 2.0}
    avg = ens.seed_averaged([{1: {"sse": 1.0, "n": 5.0, "linf": 1.0}}, {1: {"sse": 3.0, "n": 5.0, "linf": 2.0}}])
    assert avg == [{"sse": 2.0, "n": 5.0, "linf": 1.5}]


def test_compare_sota_corrected_provenance():
    oltem = next(p for p in cs.PUBLISHED if p.method == "OLTEM")
    assert "Sheng" in oltem.source and oltem.year == 2025 and "3.63 / 5.83" in oltem.alt
    pf = next(p for p in cs.PUBLISHED if p.method == "pfNDM")
    # primary source read: verified numbers and protocol, no longer second-hand
    assert "Long" in pf.source and "10.1109/TVT.2025.3551375" in pf.source and "ms140429/pfNDM" in pf.source
    assert (pf.mse, pf.linf, pf.params) == (0.903, 6.59, "15.2 k") and "5 seeds" in pf.alt and "0.016" in pf.alt
    assert "secondhand" not in pf.caveats and "secondhand" not in cs.FOOTNOTES
    assert {"pfndm_windowed", "pfndm_torque", "agg_pfndm", "inputs_025", "rate_025"} <= set(pf.caveats)
    assert "agg_unverified" not in pf.caveats and "init_firstn" not in pf.caveats
    cx = next(p for p in cs.PUBLISHED if p.method == "complexNDM")
    assert {"init_firstn", "agg_unverified"} <= set(cx.caveats)
    md_b = cs.render_comparison([_ours("B_prime", target="agg4", rate_hz=0.25)], "B_prime")
    assert "| 0.903 (mean of 5 seeds" in md_b and "0.756" in cs.FOOTNOTES["pfndm_windowed"]
    repo = next(p for p in cs.PUBLISHED if "emotor" in p.method)
    assert not repo.peer_reviewed
    md = cs.render_comparison([_ours("A_prime")], "A_prime")
    assert "reported, not peer reviewed" in md and "MAXIMUM over targets" in md
    gru4 = [p for p in cs.PUBLISHED if p.method.startswith("GRU") and p.target == "avg4"]
    assert len(gru4) == 1 and (gru4[0].mse, gru4[0].linf) == (1.15, 5.46)
    md_run = cs.render_comparison([_ours("C", init="oracle-run-steady", mse_ci=(0.4, 0.8), linf_boot=(2.7, 3.8))], "C")
    assert cs.FOOTNOTES["init_running"][:40] in md_run and "[0.40, 0.80]" in md_run and "{2.70, 3.80}" in md_run
    for k in ("leakage", "leakage_cross", "init_firstn", "inputs_025", "agg_unverified", "oltem", "pfndm_windowed",
              "pfndm_torque", "agg_pfndm"):
        assert any(w in cs.FOOTNOTES[k] for w in ("favours", "direction unknown", "neutral", "small impact")), k
