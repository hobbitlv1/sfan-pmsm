"""Numerical-failure semantics of evaluation, calibration and checkpoint selection.

Three cases everywhere a per-profile statistic is computed or aggregated: (a) no eligible sample (legitimate: NaN,
status no_valid_samples, skipped and counted), (b) a non-finite target on a valid sample (invalid_target), (c) a
non-finite model output on a valid sample (invalid_prediction). (b) and (c) are failures: never covered, never
correct, never skipped, never an improvement of a selection score.
"""

from __future__ import annotations

import json
import math
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from thermal.eval import conformal as C
from thermal.eval import ensemble as E
from thermal.eval import forecast as F
from thermal.eval import metrics as M
from thermal.eval.evaluate import EvalProfile, evaluate_predictions
from thermal.eval.report import Run, headline
from thermal.train import transfer
from thermal.train.adapters import ProfileArrays
from thermal.train.early_stop import EarlyStopper, composite_score, composite_score_status
from thermal.train.logging import RunDir, read_log, run_complete
from thermal.train.loop import MAX_CONSECUTIVE_NONFINITE, NonFiniteLossError, TrainConfig, evaluate_profiles, fit

NAN, INF = float("nan"), float("inf")


def _trace(T: int = 3000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = 50.0 + np.cumsum(rng.normal(0.0, 0.02, T))
    return y, y + rng.normal(0.0, 2.0, T)


# ----------------------------------------------------------------------------------------------
# metrics.profile_metrics / aggregate
# ----------------------------------------------------------------------------------------------
def test_profile_metrics_statuses() -> None:
    y, yh = _trace()
    ok = M.profile_metrics(y, yh)
    assert ok["status"] == "ok" and ok["n_invalid_target"] == 0 and ok["n_invalid_pred"] == 0
    assert list(ok)[-3:] == list(M.STATUS_KEYS)
    assert 0.0 < ok["share_gt_2p5"] < 1.0

    bad = yh.copy()
    bad[[10, 20, 30]] = NAN
    bad[40] = INF
    m = M.profile_metrics(y, bad)
    assert m["status"] == "invalid_prediction" and m["n_invalid_pred"] == 4 and m["n_invalid_target"] == 0
    for k in M.METRIC_KEYS:                       # before: share_gt_* = 0.0 (NaN > 2.5 is False) -> looked perfect
        assert math.isnan(m[k]), k
    assert m["n"] == 3000 and m["n_spike_masked"] == ok["n_spike_masked"]

    v = np.ones(3000, dtype=bool)
    v[[10, 20, 30, 40]] = False                   # the non-finite predictions are on masked samples only: not scored
    assert M.profile_metrics(y, bad, valid=v)["status"] == "ok"

    yt = y.copy()
    yt[5] = NAN
    mt = M.profile_metrics(yt, yh)
    assert mt["status"] == "invalid_target" and mt["n_invalid_target"] == 1 and math.isnan(mt["share_gt_5"])
    both = M.profile_metrics(yt, bad)              # invalid_target takes precedence, both counts reported
    assert both["status"] == "invalid_target" and (both["n_invalid_target"], both["n_invalid_pred"]) == (1, 4)

    pk = np.zeros(3000, dtype=bool)
    pk[100:200] = True
    empty = M.profile_metrics(y, yh, valid=np.zeros(3000, dtype=bool), peaks_mask=pk)
    assert empty["status"] == "no_valid_samples" and empty["n_valid"] == 0 and math.isnan(empty["linf"])
    assert math.isnan(empty["linf_peaks"])


def test_aggregate_reports_failures_and_never_maxes_them_away() -> None:
    y, yh = _trace()
    v = np.ones(3000, dtype=bool)
    rows = [{"profile_id": 1, "start_class": "warm", **M.profile_metrics(y, yh, valid=v)},
            {"profile_id": 2, "start_class": "warm", **M.profile_metrics(y, yh + 9.0, valid=v)},
            {"profile_id": 3, "start_class": "near_coolant",
             **M.profile_metrics(y, yh, valid=np.zeros(3000, dtype=bool))}]
    a = M.aggregate(rows)
    assert a["metrics"]["linf"]["max"] == pytest.approx(rows[1]["linf"])           # legit empty profile skipped
    assert a["n_failed_profiles"] == 0 and a["n_no_valid_profiles"] == 1 and math.isfinite(a["pooled"]["mse"])

    bad = yh + 9.0                               # the worst profile fails numerically
    bad[7] = NAN
    rows[1] = {"profile_id": 2, "start_class": "warm", **M.profile_metrics(y, bad, valid=v)}
    a = M.aggregate(rows)
    assert math.isnan(a["metrics"]["linf"]["max"])        # before: max over profile 1 alone (the failure dropped)
    assert math.isnan(a["metrics"]["share_gt_2p5"]["mean"]) and math.isnan(a["pooled"]["mse"])
    assert a["n_failed_profiles"] == 1 and a["failed_profile_ids"] == [2] and a["n_failed_samples"] == 3000
    assert a["n_no_valid_profiles"] == 1 and a["metrics"]["n_valid"]["max"] == 3000.0   # counts stay data counts
    assert math.isnan(a["by_start_class"]["warm"]["metrics"]["linf"]["max"])
    assert a["by_start_class"]["near_coolant"]["metrics"]["linf"]["n"] == 0
    assert list(a)[-4:] == ["n_failed_profiles", "failed_profile_ids", "n_failed_samples", "n_no_valid_profiles"]


def test_mean_over_targets_and_evaluate_predictions() -> None:
    y, yh = _trace(1000)
    Y = np.stack([y, y - 2, y - 4, y - 6], 1)
    YH = np.stack([yh, yh - 2, yh - 4, yh - 6], 1)
    YH[3, 2] = NAN                               # stator_tooth fails on one sample
    per = M.multi_target_metrics(Y, YH)
    assert per["stator_tooth"]["status"] == "invalid_prediction" and per["pm"]["status"] == "ok"
    m4 = M.mean_over_targets(per)
    assert m4["status"] == "invalid_prediction" and math.isnan(m4["mse"]) and m4["n_invalid_pred"] == 1
    assert m4["n"] == 1000.0 and math.isfinite(m4["n_spike_masked"])
    profs = [EvalProfile(1, "test", Y, "warm", None), EvalProfile(2, "test", Y, "warm", None)]
    rows, summ = evaluate_predictions({1: YH, 2: np.stack([yh, yh - 2, yh - 4, yh - 6], 1)}, profs)
    st = summ["test"]["stator_tooth"]
    assert st["n_failed_profiles"] == 1 and st["failed_profile_ids"] == [1] and math.isnan(st["metrics"]["linf"]["max"])
    assert summ["test"]["pm"]["n_failed_profiles"] == 0 and summ["test"]["mean4"]["failed_profile_ids"] == [1]
    assert {r["status"] for r in rows if r["target"] == "stator_tooth"} == {"ok", "invalid_prediction"}


def test_csv_status_columns_last(tmp_path) -> None:
    rows = [{"split": "test", "profile_id": 1, "mse": 1.0, "status": "ok", "n_invalid_target": 0.0,
             "n_invalid_pred": 0.0},
            {"split": "test", "profile_id": 2, "mse": 2.0, "linf_peaks": 3.0, "status": "ok",
             "n_invalid_target": 0.0, "n_invalid_pred": 0.0}]
    RunDir("r", tmp_path).write_per_profile(rows)
    head = (tmp_path / "r" / "per_profile.csv").read_text().splitlines()[0].split(",")
    assert head == ["split", "profile_id", "mse", "linf_peaks", "status", "n_invalid_target", "n_invalid_pred"]


# ----------------------------------------------------------------------------------------------
# selection score and trainer
# ----------------------------------------------------------------------------------------------
def test_composite_score_failures() -> None:
    assert composite_score([1.0, INF]) == math.inf                  # before: 1.5 (the failed profile dropped)
    assert composite_score([1.0, -INF]) == math.inf
    assert composite_score([1.0, NAN]) == pytest.approx(1.5)        # legacy: a NaN without status is skipped
    assert composite_score([1.0, NAN], statuses=["ok", "no_valid_samples"]) == pytest.approx(1.5)
    assert composite_score([1.0, NAN], statuses=["ok", "ok"]) == pytest.approx(1.5)     # shorter than the burn-in
    assert composite_score([1.0, NAN], statuses=["ok", "invalid_prediction"]) == math.inf
    assert composite_score([1.0, 2.0], statuses=["invalid_target", "ok"]) == math.inf
    r = composite_score_status([1.0, NAN, 3.0], ["ok", "no_valid_samples", "ok"])
    assert r.score == pytest.approx(2.0 + 1.5) and r.n_used == 2 and r.skipped == (1,) and r.failed == ()
    r = composite_score_status([1.0, NAN], ["ok", "invalid_prediction"])
    assert r.score == math.inf and r.failed == (1,)
    st = EarlyStopper()
    assert not st.update(math.inf, 0) and st.best_epoch == -1


class _Lin(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = torch.nn.Linear(1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x)


def _val(T: int = 50) -> list[ProfileArrays]:
    x = np.linspace(0.0, 1.0, T, dtype=np.float32)[:, None]
    return [ProfileArrays(0, x, (20.0 + 3.0 * x).astype(np.float64))]


def test_evaluate_profiles_nan_prediction_and_skip_warning() -> None:
    cfg = TrainConfig(score_metric="linf_robust_after_burn_in", num_threads=1, metric_ts_s=0.5)
    long = [ProfileArrays(0, np.zeros((3000, 1), np.float32), np.full((3000, 1), 20.0)),
            ProfileArrays(1, np.zeros((3000, 1), np.float32), np.full((3000, 1), 20.0))]
    model = _Lin()

    def pred_nan(m, prof):
        out = np.full(prof.y.shape, 21.0)
        if prof.pid == 1:
            out[2900] = NAN                       # profile 1: one non-finite prediction after the burn-in
        return out

    score, info = evaluate_profiles(model, pred_nan, long, cfg)
    assert score == math.inf and math.isnan(info["val_mse"]) and info["val_n_failed_profiles"] == 1
    score, info = evaluate_profiles(model, lambda m, p: np.full(p.y.shape, 21.0), long, cfg)
    assert score == pytest.approx(1.5) and "val_n_failed_profiles" not in info
    short = long + [ProfileArrays(2, np.zeros((600, 1), np.float32), np.full((600, 1), 20.0))]
    state: dict = {}
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        s1, _ = evaluate_profiles(model, lambda m, p: np.full(p.y.shape, 21.0), short, cfg, state)
        s2, _ = evaluate_profiles(model, lambda m, p: np.full(p.y.shape, 21.0), short, cfg, state)
    assert s1 == s2 == pytest.approx(1.5)                            # the short profile is skipped
    assert sum("skipped in the selection score" in str(w.message) for w in rec) == 1   # once per run


def _fake_fit(tmp_path, loss_pattern, epochs: int, ema: float | None = 0.5, run: bool = True):
    """fit with one batch per epoch whose loss is replaced by NaN / inf where ``loss_pattern[call]`` says so;
    returns (result or exception, calls, eval snapshots)."""
    torch.manual_seed(0)
    model = _Lin()
    calls: list[dict] = []
    evals: list[np.ndarray] = []
    x = torch.linspace(0, 1, 16)[:, None]
    yt = 20.0 + 3.0 * x

    def batches(ep):
        yield (x, yt)

    def step(m, b, carry):
        calls.append({"w": m.lin.weight.detach().clone()})
        loss = ((m(b[0]) - b[1]) ** 2).mean()
        tag = loss_pattern[len(calls) - 1] if len(calls) - 1 < len(loss_pattern) else "ok"
        if tag == "nan":
            loss = loss * NAN
        elif tag == "inf":
            loss = loss + INF
        return loss, carry

    def predict(m, prof):
        evals.append(m.lin.weight.detach().numpy().copy())
        return m(torch.from_numpy(prof.x)).detach().numpy().astype(np.float64)

    cfg = TrainConfig(epochs=epochs, lr=0.1, schedule="constant", ema_decay=ema, patience=None, score_metric="linf",
                      num_threads=1, grad_clip=None)
    rd = RunDir("fit", tmp_path) if run else None
    try:
        res = fit(model, batches, step, predict, _val(), cfg, run=rd)
    except NonFiniteLossError as exc:
        res = exc
    return res, calls, evals


def test_fit_skips_nonfinite_loss_without_any_update(tmp_path) -> None:
    res, calls, evals = _fake_fit(tmp_path, ["ok", "nan", "inf", "ok", "ok"], epochs=5)
    assert not isinstance(res, Exception) and res.n_nonfinite_loss == 2
    assert torch.equal(calls[2]["w"], calls[1]["w"]) and torch.equal(calls[3]["w"], calls[2]["w"])  # no optimiser step
    assert not torch.equal(calls[1]["w"], calls[0]["w"])                                        # finite steps train
    assert np.array_equal(evals[1], evals[0]) and np.array_equal(evals[2], evals[1])           # EMA shadow untouched
    assert [h.get("n_nonfinite_loss", 0) for h in res.history] == [0, 1, 1, 0, 0]
    assert res.history[1]["n_batches"] == 0 and math.isnan(res.history[1]["train_loss"])
    log = read_log(tmp_path / "fit" / "log.csv")
    assert list(log[0])[-1] == "n_nonfinite_loss" and [r["n_nonfinite_loss"] for r in log] == ["0", "1", "1", "0", "0"]
    assert math.isfinite(res.best_score) and (tmp_path / "fit" / "best.pt").exists()


def test_fit_aborts_after_consecutive_nonfinite_losses(tmp_path) -> None:
    assert MAX_CONSECUTIVE_NONFINITE == 3
    res, calls, _ = _fake_fit(tmp_path, ["nan", "nan", "ok", "nan", "nan", "ok"], epochs=6)   # counter resets
    assert not isinstance(res, Exception) and res.n_nonfinite_loss == 4
    res, calls, evals = _fake_fit(tmp_path, ["ok", "nan", "nan", "nan"], epochs=6)            # across epochs
    assert isinstance(res, NonFiniteLossError) and isinstance(res, FloatingPointError)
    assert (res.epoch, res.consecutive, res.total) == (3, 3, 3) and len(calls) == 4
    assert torch.equal(calls[3]["w"], calls[1]["w"])


def test_fit_never_selects_a_checkpoint_with_failed_validation(tmp_path) -> None:
    torch.manual_seed(0)
    model = _Lin()
    x = torch.linspace(0, 1, 16)[:, None]

    def predict(m, prof):
        out = m(torch.from_numpy(prof.x)).detach().numpy().astype(np.float64)
        out[3] = NAN                              # a NaN prediction on the validation profile
        return out

    cfg = TrainConfig(epochs=3, lr=0.1, schedule="constant", patience=None, score_metric="linf", num_threads=1)
    res = fit(model, lambda ep: iter([(x, 20.0 + 3.0 * x)]), lambda m, b, c: (((m(b[0]) - b[1]) ** 2).mean(), c),
              predict, _val(), cfg, run=RunDir("fv", tmp_path))
    assert res.best_epoch == -1 and res.best_score == math.inf and not (tmp_path / "fv" / "best.pt").exists()
    assert all(h["val_n_failed_profiles"] == 1 and math.isnan(h["val_linf"]) for h in res.history)


def test_runner_failed_done_json(tmp_path) -> None:
    from thermal.train import sfan_runner

    spec = SimpleNamespace(primary_name="sfan__x__C__oracle__dg-slew1__s0")
    primary = RunDir(spec.primary_name, tmp_path)
    msgs: list[str] = []

    def failing_fit(*a, **k):
        raise NonFiniteLossError("3 consecutive non-finite training losses", 4, 2, 3, 5)

    orig = sfan_runner.fit
    sfan_runner.fit = failing_fit
    try:
        with pytest.raises(NonFiniteLossError):
            sfan_runner.fit_or_fail(primary, spec, 0.0, "train", msgs.append)
    finally:
        sfan_runner.fit = orig
    done = json.loads(primary.file("done.json").read_text())
    assert done["status"] == "failed" and done["phase"] == "train" and done["n_nonfinite_loss"] == 5
    assert done["epoch"] == 4 and "FAILED" in msgs[0]
    assert not run_complete(tmp_path / spec.primary_name) and not sfan_runner.is_done(spec, tmp_path)
    primary.file("done.json").write_text(json.dumps({"primary": spec.primary_name}))
    assert run_complete(tmp_path / spec.primary_name) and sfan_runner.is_done(spec, tmp_path)


# ----------------------------------------------------------------------------------------------
# conformal: upper metrics, aggregation, scores, offsets, CV+
# ----------------------------------------------------------------------------------------------
def test_upper_metrics_statuses() -> None:
    y = np.array([0.0, 0.0, 2.0, 2.0, 0.0, 3.0, 0.0, 0.0])
    yp = np.ones(8)
    m = C.upper_metrics(y, np.full(8, NAN))
    assert m["status"] == "invalid_prediction" and m["n_invalid_pred"] == 8           # before: coverage 1.0
    assert math.isnan(m["coverage"]) and math.isnan(m["violated"]) and math.isnan(m["max_violation_k"])
    yn = y.copy()
    yn[1] = NAN
    m = C.upper_metrics(yn, yp)
    assert m["status"] == "invalid_target" and m["n_invalid_target"] == 1 and math.isnan(m["coverage"])
    mask = np.ones(8, dtype=bool)
    mask[1] = False
    assert C.upper_metrics(yn, yp, mask=mask)["status"] == "ok"                       # masked: not scored
    m = C.upper_metrics(y, yp, np.full(8, NAN))                                        # mean head NaN
    assert m["status"] == "invalid_prediction" and math.isnan(m["mean_margin_k"])
    m = C.upper_metrics(y, np.full(8, -INF))
    assert m["status"] == "invalid_prediction"
    m = C.upper_metrics(y, np.full(8, INF))                    # the trivial bound of an infinite offset covers
    assert m["status"] == "ok" and m["coverage"] == 1.0
    m = C.upper_metrics(y, yp, mask=np.zeros(8, dtype=bool))
    assert m["status"] == "no_valid_samples" and m["n"] == 0 and math.isnan(m["coverage"])


def test_aggregate_upper_conservative_pooled_coverage() -> None:
    y = np.array([0.0, 0.0, 2.0, 2.0, 0.0, 3.0, 0.0, 0.0])
    a = {"profile_id": 1, "start_class": "warm", **C.upper_metrics(y, np.ones(8), np.zeros(8))}      # 5/8 covered
    b = {"profile_id": 2, "start_class": "warm", **C.upper_metrics(np.zeros(4), np.full(4, NAN), np.zeros(4))}
    c = {"profile_id": 3, "start_class": "near_coolant",
         **C.upper_metrics(np.zeros(3), np.ones(3), np.zeros(3), np.zeros(3, dtype=bool))}
    agg = C.aggregate_upper([a, b, c])
    p = agg["pooled"]
    assert p["coverage"] == pytest.approx(5 / 12)                  # failed steps count as not covered (5 / (8 + 4))
    assert p["share_profiles_violated"] == 1.0 and p["n_profiles_violated"] == 2      # failed counts as violated
    assert math.isnan(p["max_violation_k"]) and math.isnan(p["violation_duration_s"])
    assert math.isnan(agg["metrics"]["coverage"]["min"])          # not the min over the surviving profile
    assert agg["n_failed_profiles"] == 1 and agg["failed_profile_ids"] == [2] and agg["n_failed_samples"] == 4
    assert agg["n_no_valid_profiles"] == 1
    tab = C.upper_table({"raw": {"test": agg}})
    assert "| raw | 3 |" in tab and "2/3" in tab
    ok = C.aggregate_upper([a, c])                                # no failure: unchanged pooled values
    assert ok["pooled"]["coverage"] == pytest.approx(5 / 8) and ok["n_failed_profiles"] == 0


def test_evaluate_upper_raw_bound_failures_and_inf_offset() -> None:
    rng = np.random.default_rng(3)
    y = 50.0 + rng.normal(0, 1, (3, 200))
    yp = y.max(axis=1, keepdims=True) + np.zeros((3, 200))
    yp_bad = yp.copy()
    yp_bad[1, 7] = INF                            # the model's raw bound overflows: invalid, even before the offset
    profs = [C.UpperProfile(i, y[i], y[i], yp_bad[i]) for i in range(3)]
    rows, summ = C.evaluate_upper(profs, 0.5)
    st = {(r["variant"], r["profile_id"]): r["status"] for r in rows}
    assert st[("raw", 1)] == st[("calibrated", 1)] == "invalid_prediction" and st[("raw", 0)] == "ok"
    assert summ["calibrated"]["test"]["n_failed_profiles"] == 1
    assert summ["calibrated"]["test"]["pooled"]["coverage"] == pytest.approx(2 / 3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rows, summ = C.evaluate_upper([C.UpperProfile(i, y[i], y[i], yp[i] - 5.0) for i in range(3)], math.inf)
    cal = summ["calibrated"]["test"]
    assert cal["pooled"]["coverage"] == 1.0 and cal["n_failed_profiles"] == 0     # documented +inf: trivial bound


def test_profile_scores_and_offsets() -> None:
    rng = np.random.default_rng(0)
    groups = [list(range(g * 4, g * 4 + 4)) for g in range(5)]
    ys = {p: 50.0 + rng.normal(0, 1, 100) for g in groups for p in g}
    yps = {p: ys[p] + 0.5 + rng.normal(0, 0.3, 100) for p in ys}
    masks = {p: np.ones(100, dtype=bool) for p in ys}
    masks[3] = np.zeros(100, dtype=bool)                          # no valid step -> NaN, dropped and counted
    sc = C.profile_scores(ys, yps, masks)
    assert math.isnan(sc[3])
    off = C.cross_conformal_offset(sc, groups, 0.1)
    assert math.isfinite(off.c_conf) and off.n == 19 and off.n_no_valid == 1 and off.n_failed == 0
    assert off.to_dict()["n_no_valid"] == 1

    yps_bad = dict(yps)
    yps_bad[5] = yps[5].copy()
    yps_bad[5][10] = NAN                                          # invalid prediction -> +inf, never dropped
    info = C.profile_score_info(ys[5], yps_bad[5])
    assert info["score"] == math.inf and info["status"] == "invalid_prediction" and info["n_invalid_pred"] == 1
    sc_bad = C.profile_scores(ys, yps_bad, masks)
    assert sc_bad[5] == math.inf
    with pytest.raises(ValueError, match="failed profile"):
        C.cross_conformal_offset(sc_bad, groups, 0.1)              # default: raise
    with pytest.raises(ValueError, match="failed profile"):
        C.conformal_quantile(sc_bad.values(), 0.1)
    with pytest.warns(RuntimeWarning, match="failed"):
        lax = C.cross_conformal_offset(sc_bad, groups, 0.1, strict_failed=False)
    assert lax.c_conf == math.inf and lax.n_failed == 1 and lax.failed_ids == [5] and lax.n_no_valid == 1
    assert lax.to_dict()["failed_ids"] == [5]
    with pytest.warns(RuntimeWarning):
        assert C.conformal_quantile(sc_bad.values(), 0.1, strict_failed=False)[0] == math.inf
    # a NaN score with an invalid status (a caller that kept NaN) is a failure too, not an empty profile
    nan_sc = {**sc, 5: NAN}
    with pytest.raises(ValueError, match="failed profile"):
        C.cross_conformal_offset(nan_sc, groups, 0.1, statuses={5: "invalid_prediction"})
    # the documented +inf for too few calibration profiles is unchanged
    with pytest.warns(RuntimeWarning, match="calibration profiles"):
        c, k, n = C.conformal_quantile([1.0, 2.0, NAN], 0.1)
    assert c == math.inf and (k, n) == (3, 2)
    with pytest.raises(ValueError):
        C.conformal_quantile([1.0, 2.0], 0.1, strict=True)
    assert C.min_calibration_profiles(0.1) == 9


def test_cv_plus_failures() -> None:
    groups = [list(range(g * 4, g * 4 + 4)) for g in range(5)]
    scores = {p: float(p % 7) / 7.0 for g in groups for p in g}
    base = np.linspace(60.0, 61.0, 50)
    yp = {g: base + 0.1 * g for g in range(5)}
    ref = C.cv_plus_upper(yp, scores, groups, 0.1)
    assert np.isfinite(ref).all()
    yp_nan = {**yp, 2: yp[2].copy()}
    yp_nan[2][17] = NAN                           # before: np.partition sorted the NaN last and hid it
    got = C.cv_plus_upper(yp_nan, scores, groups, 0.1)
    assert math.isnan(got[17]) and np.array_equal(np.delete(got, 17), np.delete(ref, 17))
    assert C.upper_metrics(base, got)["status"] == "invalid_prediction"
    bad = {**scores, 6: INF}
    with pytest.raises(ValueError, match="failed profile"):
        C.cv_plus_upper(yp, bad, groups, 0.1)
    with pytest.warns(RuntimeWarning):
        assert np.isinf(C.cv_plus_upper(yp, bad, groups, 0.1, strict_failed=False)).all()
    with pytest.warns(RuntimeWarning):                           # too few profiles: +inf as before
        assert np.isinf(C.cv_plus_upper({0: base}, {0: 1.0, 1: 2.0}, groups, 0.1)).all()


# ----------------------------------------------------------------------------------------------
# ensemble, report, transfer, forecast
# ----------------------------------------------------------------------------------------------
def test_ensemble_helpers() -> None:
    y, yh = _trace(3000)
    Y = np.stack([y] * 4, 1)
    profs = [EvalProfile(1, "test", Y, "warm", None), EvalProfile(2, "test", Y, "warm", None)]
    preds = {1: np.stack([yh] * 4, 1), 2: np.stack([yh] * 4, 1) + 1.0}
    ok = E.shares_after_burn_in(preds, profs)
    assert math.isfinite(ok["gt2p5_bi"])
    bad = {1: preds[1], 2: preds[2].copy()}
    bad[2][2900, 0] = NAN
    sh = E.shares_after_burn_in(bad, profs)
    assert math.isnan(sh["gt2p5_bi"]) and math.isnan(sh["gt5_bi"])  # before: the NaN sample counted as "within"
    w = E.worst_sample(bad, profs)
    assert w["pid"] == 2 and w["index"] == 2900 and w["status"] == "invalid_prediction"
    assert "status" not in E.worst_sample(preds, profs)
    st = [E.error_stats(p.y, bad[p.pid]) for p in profs]
    assert math.isnan(E.pooled([s["pm"] for s in st])["linf"])
    assert math.isnan(E.pooled([s["pm"] for s in reversed(st)])["linf"])   # order-independent
    ms = E.mean_std([{"a": 1.0, "b": NAN}, {"a": 3.0, "b": NAN}])
    assert ms["a"] == (2.0, 1.0) and math.isnan(ms["b"][0])
    assert all(math.isnan(x) for x in E.mean_std([{"a": 1.0}, {"a": NAN}])["a"])   # failed in one row only
    assert all(math.isnan(x) for x in E.seed_ci([1.0, 2.0, NAN]))


def test_report_t4_linf_not_maxed_over_failures() -> None:
    def summ(vals):
        return {"test": {t: {"metrics": {"linf": {"max": v}}} for t, v in zip(M.TARGETS, vals)}}

    def run(vals):
        return Run("r", None, {}, {"splits": summ(vals), "targets": list(M.TARGETS)}, None)

    assert headline(run([1.0, 2.0, 3.0, 4.0]))["t4_linf"] == 4.0
    assert math.isnan(headline(run([NAN, 2.0, 3.0, 4.0]))["t4_linf"])
    assert math.isnan(headline(run([NAN] * 4))["t4_linf"])


def test_concat_metrics_failures() -> None:
    y, yh = _trace(2000)
    Y, YH = np.stack([y] * 2, 1), np.stack([yh] * 2, 1)
    ok = transfer.concat_metrics([(Y, YH), (Y, YH + 1.0)], 0, 0.5)
    assert ok["status"] == "ok" and ok["n_failed_profiles"] == 0 and math.isfinite(ok["linf_robust"])
    bad = YH + 1.0
    bad[50, 0] = NAN
    m = transfer.concat_metrics([(Y, YH), (Y, bad)], 0, 0.5)
    assert m["status"] == "invalid_prediction" and m["n_failed_profiles"] == 1 and m["n_invalid_pred"] == 1
    assert math.isnan(m["linf_robust"]) and math.isnan(m["mae"])   # before: nanmax over the surviving profile
    v = np.ones(2000, dtype=bool)
    v[50] = False
    assert transfer.concat_metrics([(Y, YH), (Y, bad)], 0, 0.5, valids=[None, v])["status"] == "ok"
    e = transfer.concat_metrics([(Y, YH)], 0, 0.5, valids=[np.zeros(2000, dtype=bool)])
    assert e["status"] == "no_valid_samples" and e["n"] == 0


def test_forecast_blocks_and_headroom() -> None:
    rng = np.random.default_rng(1)
    n = 40
    hr = F.HorizonResult(60, np.arange(n) * 60, rng.normal(60, 5, n), rng.normal(60, 5, n), rng.normal(60, 5, n),
                         rng.normal(60, 5, n), rng.normal(60, 5, n), np.ones(n, bool), np.ones(n, bool),
                         np.ones(n, bool))
    hr.y_hold[4] = INF                            # an overflowing hold forecast
    cfg = F.ForecastConfig(horizons=(60,), burn_in_s=0.0, t_lims=())
    pf = F.ProfileForecast(7, "test", 3000, hr.origins, np.zeros((3000, 1)), {60: hr})
    blk = F.forecast_summary([pf], cfg)["horizons"]["60"]["subsets"]["all"]
    hold = blk["methods"]["hold"]
    assert hold["status"] == "invalid_prediction" and hold["n_invalid_pred"] == 1
    assert math.isnan(hold["max_under"]) and math.isnan(hold["mae"])  # before: max_under ignored the -inf error
    assert blk["methods"]["hold_gap"]["status"] == "invalid_prediction"
    assert blk["methods"]["persistence"]["status"] == "ok" and math.isnan(blk["skill_mae_vs_persistence"])
    rows = F.forecast_rows([pf], cfg)
    assert list(rows[0])[-4:] == ["skill_mae_vs_persistence", "status", "n_invalid_target", "n_invalid_pred"]
    empty = F.HorizonResult(60, np.zeros(0, int), *[np.zeros(0)] * 5, *[np.zeros(0, bool)] * 3)
    eb = F.forecast_summary([F.ProfileForecast(8, "test", 10, np.zeros(0, int), np.zeros((10, 1)), {60: empty})],
                            cfg)["horizons"]["60"]["subsets"]["all"]
    assert eb["methods"]["hold"]["status"] == "no_valid_samples" and eb["methods"]["hold"]["n"] == 0
    m = 30
    p1 = np.full(m, 0.5)
    he = F.HeadroomEntry(60, 100.0, np.arange(m), np.full(m, 0.8), np.full(m, 0.9), np.full(m, 0.4),
                         np.ones(m, bool), p1, np.full(m, 100.0), np.full(m, 90.0), np.full(m, 1e-10),
                         np.linspace(90, 110, m), np.linspace(90, 110, m))
    good = F._headroom_block([he], 1e-6)
    assert good["status"] == "ok" and good["n_invalid_pred"] == 0 and math.isfinite(good["exceedance"]["precision"])
    he.y_hold[3] = NAN
    bad = F._headroom_block([he], 1e-6)
    assert bad["status"] == "invalid_prediction" and bad["n_invalid_pred"] == 1
    assert math.isnan(bad["exceedance"]["precision"]) and math.isnan(bad["share_derate"])
    assert math.isnan(bad["identity_max_abs_err_k"])


# ----------------------------------------------------------------------------------------------
# failed runs in the scripts; failure-aware summaries over seeds
# ----------------------------------------------------------------------------------------------
def _script(name: str):
    import importlib.util
    import sys
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_nf_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_run_status_and_scripts_skip_failed_runs(tmp_path, capsys) -> None:
    from thermal.train.logging import run_failed, run_status

    ok = tmp_path / "sfan__v3d-a__C__oracle__dg-slew1__s0"
    bad = tmp_path / "sfan__v3d-b__C__oracle__dg-slew1__s0"
    for d, doc in ((ok, {"primary": ok.name}), (bad, {"primary": bad.name, "status": "failed", "phase": "train",
                                                       "error": "3 consecutive non-finite training losses"})):
        d.mkdir()
        (d / "done.json").write_text(json.dumps(doc))
        (d / "metrics.json").write_text(json.dumps({"splits": {}}))
    assert run_status(ok) == "done" and run_status(bad) == "failed" and run_status(tmp_path / "x") == "missing"
    assert run_complete(ok) and not run_complete(bad) and run_failed(bad) and not run_failed(ok)
    capsys.readouterr()
    assert not run_complete(bad, warn=True) and not run_complete(bad, warn=True)
    err = capsys.readouterr().err
    assert err.count(f"skipping failed run {bad.name}") == 1 and "non-finite" in err      # once per run folder
    # scripts: the failed run is skipped (with the warning), the finished one kept
    assert _script("04_train_fit").default_runs(tmp_path) == [ok]
    found = _script("04_collect_results").discover(tmp_path)
    assert set(found) == {"v3d-a"} and set(found["v3d-a"]["oracle"]) == {0}


def _run(name: str, rbi: float, n_failed: int = 0, train_time: float | None = 10.0) -> Run:
    agg = {"metrics": {"linf": {"max": rbi}, "linf_robust_after_burn_in": {"max": rbi, "mean": rbi}},
           "pooled": {"mse": rbi}, "n_failed_profiles": n_failed}
    met = {"splits": {"test": {"pm": agg, "mean4": {"pooled": {"mse": rbi}, "n_failed_profiles": n_failed}}},
           "targets": ["pm"], "train_time_s": train_time}
    return Run(name, None, {}, met, None)


def test_seed_summary_failure_aware() -> None:
    from thermal.eval.report import seed_summary

    fine = seed_summary([_run("g__s0", 2.0), _run("g__s1", 4.0, train_time=None)])[0]
    assert fine["rbi_max"] == (3.0, 1.0) and fine["n_failed_seeds"] == 0
    assert fine["train_time_s"][0] == 10.0 and math.isnan(fine["train_time_s"][1])      # metadata: nan-aware
    rep = seed_summary([_run("g__s0", 2.0), _run("g__s1", 4.0, n_failed=1)])[0]        # reported by metrics.json
    assert rep["n_failed_seeds"] == 1 and all(math.isnan(x) for x in rep["rbi_max"])
    mixed = seed_summary([_run("g__s0", 2.0), _run("g__s1", NAN), _run("g__s2", 4.0)])[0]  # non-finite in one seed
    assert mixed["n_failed_seeds"] == 1 and all(math.isnan(x) for x in mixed["pooled_mse"])
    assert mixed["train_time_s"] == (10.0, 0.0)                                          # metadata untouched
    empty = seed_summary([_run("g__s0", NAN), _run("g__s1", NAN)])[0]                   # empty in every seed: legit
    assert empty["n_failed_seeds"] == 0 and math.isnan(empty["rbi_max"][0])


def test_transfer_report_seed_stats_failure_aware() -> None:
    from thermal.train import transfer_report as tr

    assert tr._mean_std([1.0, 3.0]) == {"mean": 2.0, "std": 1.0, "n": 2, "values": [1.0, 3.0], "n_failed": 0}
    assert tr._ms([1.0, 3.0]) == "2.00 ± 1.00"
    f = tr._mean_std([1.0, NAN, 3.0])                         # before: mean 2.0 over the surviving seeds
    assert math.isnan(f["mean"]) and math.isnan(f["std"]) and f["n_failed"] == 1 and f["n"] == 2
    assert tr._mean_std([1.0, None])["n_failed"] == 1
    assert tr._ms([1.0, NAN, 3.0]) == "failed (1/3 seeds)"
    e = tr._mean_std([NAN, NAN])                              # empty in every seed: legit, not failed
    assert e["n_failed"] == 0 and math.isnan(e["mean"]) and tr._ms([NAN, NAN]) == "–"
