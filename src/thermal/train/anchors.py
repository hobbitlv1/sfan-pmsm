"""Run functions of the step-1 anchors (used by ``scripts/01_run_anchors.py``).

Every function trains/fits one anchor on one fold, predicts every held-out profile (test, val, hpo) in
full, and writes the run folder ``reports/runs/<run_name>/`` (convention: ``thermal.train.logging``).
Run names: ``<model>__<variant>__<fold>__<init>__<deglitch tag>__s<seed>``; the ``group`` stored in
metrics.json is the name without the seed.

Trained anchors (``run_trained``) also write ``done.json`` last (``thermal.train.logging``: ``primary``, ``folders``,
wall / train time, epochs, the parameter count and the test headline of ``eval.ensemble.headline_row`` with the
per-session L-inf of the evaluation rows), or ``{"status": "failed", ...}`` when training aborts on non-finite losses.
Step 17: the stateless EWMA-TCN may carry the init label ``cold`` (``EWMA_TCN_INITS``): the same
computation as step 1's ``na`` (the EWMA features start from the first sample), named in the cold class so that a
collector of cold-class rows finds it (``ewma_tcn__tpel__<fold>__cold__dg-slew1__s<seed>``).

Step 17 (pre-registered): the EWMA-TCN on the HUST transfer set ``hust4``
(``run_trained(..., transfer="hust4")``; RWTH logs no voltages, so the class is not applicable there). The step-1 YAML
unchanged (108 EWMA features of the 12 TPEL inputs, window 32 samples, spans 840 ... 6360 samples: at Ts = 1 s twice the
time spans of the 2-Hz set; the recipe, early stopping on the fold's validation session 13); the data are the step-12
contracts of ``thermal.data.external`` (``dg-slew2``, the input saturation before the features); the 12 TPEL channels
come from the HUST columns u_d, u_q, i_d, i_q, motor_speed, coolant, ambient by name
(``static_baselines.transfer_ewma_features``); the two heads map onto ``hust4`` exactly (rotor head -> rotor; stator head
-> active_wind, slotside, outer_yoke); targets standardised over every training row (as step 1); the validation burn-in
in samples of Ts = 1 s (``metric_ts_s`` 1.0, a data contract, not a recipe key). Run folder
``ewma_tcn__tpel__hust4__cold__dg-slew2__s<seed>``; done.json carries no test number (the transfer collector reads the
predictions through the step-12 metric code).
"""

from __future__ import annotations

import sys
import time
from typing import Any, Mapping

import numpy as np

from thermal.data.load import TARGET_COLUMNS
from thermal.eval.evaluate import write_run
from thermal.models.baselines import EWMA_SPANS, make_ewma_ols, make_ridge_foster
from thermal.train.fold_data import DeglitchSpec, FoldData, load_fold_data
from thermal.train.logging import RUNS_DIR, RunDir, run_name

FOLD_DECIMATE: dict[str, dict[str, int]] = {"B_prime": {"test": 8}}   # pfNDM evaluates at 0.25 Hz
#: init labels of the stateless EWMA-TCN: ``na`` (step 1, the default) and ``cold`` (step 17: a stateless
#: model belongs to the cold class); both run the same computation, the label only names the run and its metadata.
EWMA_TCN_INITS: tuple[str, ...] = ("na", "cold")


def _alphas(cfg: Mapping[str, Any]) -> list[float]:
    lo, hi, n = cfg.get("alphas_logspace", [-9, 1, 21])
    return [float(a) for a in np.logspace(lo, hi, int(n))]


def run_closed_form(
    model_cfg: Mapping[str, Any],
    fold_name: str = "C",
    deglitch: DeglitchSpec | None = None,
    data: FoldData | None = None,
    runs_root=RUNS_DIR,
    tag: str = "",
) -> dict[str, Any]:
    """Fit + evaluate a ridge anchor (``ridge_foster`` or ``ewma_ols``); returns metrics.json content."""
    dg = deglitch or DeglitchSpec()
    data = data or load_fold_data(fold_name, dg)
    model = str(model_cfg["model"])
    variant = str(model_cfg["variant"])
    if model == "ridge_foster":
        taus = [float(t) for t in model_cfg.get("taus_s", [15, 40, 120, 300, 720, 1500, 3000, 6000])]
        anchor = make_ridge_foster(variant, taus, _alphas(model_cfg))
    elif model == "ewma_ols":
        if [int(s) for s in model_cfg.get("spans", EWMA_SPANS)] != list(EWMA_SPANS):
            raise ValueError("ewma_ols: only the TPEL spans are implemented")
        anchor = make_ewma_ols({"f63": 63, "f108": 108}[variant], _alphas(model_cfg))
    else:
        raise ValueError(f"not a closed-form model: {model}")
    anchor.select_metric = str(model_cfg.get("selection_metric", "linf_robust_after_burn_in"))
    sel_ids = [int(p) for p in model_cfg.get("selection_profiles", [58])]
    t0 = time.perf_counter()
    anchor.fit(data.arrays(data.fold.train), data.arrays(sel_ids))
    fit_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    preds = {p.pid: anchor.predict(data.raw[p.pid]) for p in data.evals}
    pred_s = time.perf_counter() - t1
    name = run_name([model, variant, fold_name, "na", dg.tag + tag, "s0"])
    meta = {
        "run_name": name, "group": name.rsplit("__s", 1)[0], "model": model, "variant": variant,
        "fold": fold_name, "seed": 0, "init": "n/a (features: one-pole init 'first')", "deglitch": dg.as_dict(),
        "n_params": anchor.n_params, "train_time_s": fit_s, "predict_time_s": pred_s,
        "alpha_per_target": anchor.alpha_per_target, "selection_profiles": sel_ids,
        "selection_metric": anchor.select_metric,
        "selection_curve": {t: v for t, v in anchor.selection_curve.items()},
    }
    config = {"model": dict(model_cfg), "fold": fold_name, "deglitch": dg.as_dict(),
              "command": " ".join(sys.argv)}
    log = [{"epoch": 0, "fit_time_s": fit_s, **{f"alpha_{t}": a for t, a in anchor.alpha_per_target.items()}}]
    return write_run(RunDir(name, runs_root), meta, config, preds, data.evals, TARGET_COLUMNS,
                     FOLD_DECIMATE.get(fold_name), log)


# ----------------------------------------------------------------------------------------------
# trained anchors: EWMA-TCN (window mode) and TNN (profile-sequence mode, TBPTT)
# ----------------------------------------------------------------------------------------------
def _ewma_tcn_setup(model_cfg: Mapping[str, Any], data: FoldData, seed: int, tset: Any = None):
    """Features, store, loader, model and callbacks of the EWMA-TCN (window mode); ``tset``: a step-12
    transfer set (``gru_runner.TRANSFER_SETS['hust4']``), None = measures_v2 (unchanged)."""
    import torch

    from thermal.data.windows import ProfileStore, WindowLoader, WindowSpec, profile_windows
    from thermal.models.baselines import EWMA_INPUTS12, ewma_features
    from thermal.models.ewma_tcn import EwmaTCN
    from thermal.train.adapters import ProfileArrays

    mc = model_cfg.get("model_kwargs", {})
    win = WindowSpec(int(model_cfg.get("window", 32)))
    ids_needed = sorted(set(data.fold.train) | {p.pid for p in data.evals})
    if tset is None:
        feats = {p: ewma_features(data.raw[p], EWMA_INPUTS12) for p in ids_needed}
        from thermal.data.load import COLUMNS

        tcols = [COLUMNS.index(t) for t in TARGET_COLUMNS]
    else:                                                # the HUST columns by name, saturated first
        from thermal.train.static_baselines import transfer_ewma_features

        if tset.dataset != "hust" or len(tset.outputs) != 4:
            raise ValueError(f"the EWMA-TCN runs on HUST hust4 only (plan §37.5), not {tset.tag}")
        feats = {p: transfer_ewma_features(data.raw[p], tset)[0] for p in ids_needed}
        tcols = [tset.spec.col(t) for t in tset.outputs]
    Xtr = np.concatenate([feats[p] for p in data.fold.train])
    mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    del Xtr
    Ytr = np.concatenate([data.raw[p][:, tcols].astype(np.float64) for p in data.fold.train])
    ymu, ysd = Ytr.mean(axis=0), Ytr.std(axis=0)
    del Ytr
    xz = {p: ((f - mu) / sd).astype(np.float32) for p, f in feats.items()}
    yk = {p: data.raw[p][:, tcols].astype(np.float64) for p in ids_needed}
    store = ProfileStore({p: xz[p] for p in data.fold.train},
                         {p: ((yk[p] - ymu) / ysd).astype(np.float32) for p in data.fold.train}, data.fold.train)
    loader = WindowLoader(store, win, int(model_cfg.get("batch_size", 1024)), int(model_cfg.get("stride", 4)),
                          min_end=0, shuffle=True, random_phase=True, seed=seed)
    torch.manual_seed(seed)
    model = EwmaTCN(n_in=xz[ids_needed[0]].shape[1], channels=int(mc.get("channels", 16)),
                    kernel=int(mc.get("kernel", 2)), shared_dilations=tuple(mc.get("shared_dilations", (1, 2))),
                    head_dilations=tuple(mc.get("head_dilations", (4, 8))))
    chunk = 8192

    def predict_profile(m, prof: ProfileArrays) -> np.ndarray:
        dev = next(m.parameters()).device
        out = []
        T = prof.x.shape[0]
        for s in range(0, T, chunk):
            w = torch.from_numpy(profile_windows(prof.x, win, s, s + chunk)).to(dev)
            out.append(m(w).detach().cpu().numpy().astype(np.float64))
        return np.concatenate(out) * ysd + ymu

    profs = {p: ProfileArrays(p, xz[p], yk[p]) for p in ids_needed}
    extra = {"window": win.length, "stride": loader.stride, "batch_size": loader.batch_size,
             "receptive_field": model.receptive_field, "feature_names": "ewma108 (thermal.models.baselines)",
             "windows_per_epoch": int(sum(-(-int(n) // loader.stride) for n in store.lengths))}
    return model, loader.epoch, predict_profile, profs, extra


def _tnn_setup(model_cfg: Mapping[str, Any], data: FoldData, seed: int):
    """Inputs, batcher, model and callbacks of the TNN port (profile-sequence mode, TBPTT)."""
    import torch

    from thermal.data.load import COLUMNS
    from thermal.models.tnn_ref import INPUT_NAMES, TEMP_SCALE, TNN, initial_state, scripted, tnn_inputs
    from thermal.train.adapters import ProfileArrays, ProfileBatcher

    init = str(model_cfg.get("init", "oracle"))
    scales = {n: float(data.stats.scale[data.stats.names.index(n)]) for n in INPUT_NAMES
              if n not in ("coolant", "ambient")}
    tcols = [COLUMNS.index(t) for t in TARGET_COLUMNS]
    ids_needed = sorted(set(data.fold.train) | {p.pid for p in data.evals})
    xs = {p: tnn_inputs(data.raw[p], scales, COLUMNS) for p in ids_needed}
    h0 = {p: initial_state(data.raw[p], init, COLUMNS, TARGET_COLUMNS) for p in ids_needed}
    tr = list(data.fold.train)
    batcher = ProfileBatcher([xs[p] for p in tr], [data.raw[p][:, tcols] / TEMP_SCALE for p in tr], tr,
                             batch_size=None, shuffle=False, seed=seed, inits=[h0[p] for p in tr],
                             chunk=int(model_cfg.get("tbptt", 512)))
    torch.manual_seed(seed)
    model = TNN(len(INPUT_NAMES), (INPUT_NAMES.index("coolant"), INPUT_NAMES.index("ambient")), len(tcols),
                int(model_cfg.get("hidden", 16)), 0.5)
    n_par = sum(p.numel() for p in model.parameters())
    if model_cfg.get("torchscript", True):
        model = scripted(model)

    def step(m, batch, carry):
        h = batch.init if batch.first else carry.detach()
        out, h_new = m(batch.x, h)
        w = batch.mask.to(out.dtype)
        loss = (((out - batch.y) ** 2) * w.unsqueeze(-1)).sum() / w.sum().clamp_min(1.0)
        return loss, h_new

    def predict_profile(m, prof: ProfileArrays) -> np.ndarray:
        dev = next(m.parameters()).device
        x = torch.from_numpy(prof.x).unsqueeze(0).to(dev)
        h = torch.from_numpy(prof.extra["h0"]).unsqueeze(0).to(dev)
        out, _ = m(x, h)
        return out[0].detach().cpu().numpy().astype(np.float64) * TEMP_SCALE

    profs = {p: ProfileArrays(p, xs[p], data.raw[p][:, tcols].astype(np.float64), {"h0": h0[p]}) for p in ids_needed}
    extra = {"init": init, "tbptt": batcher.chunk, "batch_profiles": len(tr),
             "t_max": int(max(xs[p].shape[0] for p in tr)), "n_params_eager": n_par,
             "torchscript": bool(model_cfg.get("torchscript", True))}
    return model, batcher.epoch, step, predict_profile, profs, extra


def _trained_variant_init(model_cfg: Mapping[str, Any]) -> tuple[str, str]:
    """(variant, init label) of a trained anchor's config."""
    model_name = str(model_cfg["model"])
    if model_name == "ewma_tcn":
        init = str(model_cfg.get("init", "na"))
        if init not in EWMA_TCN_INITS:
            raise ValueError(f"ewma_tcn is stateless: init label {init!r} not in {EWMA_TCN_INITS}")
        return str(model_cfg.get("variant", "tpel")), init
    if model_name == "tnn":
        return str(model_cfg.get("variant", "ref")), str(model_cfg.get("init", "oracle"))
    raise ValueError(f"not a trained anchor: {model_name}")


def trained_run_name(model_cfg: Mapping[str, Any], fold_name: str = "C", seed: int = 0,
                     deglitch: DeglitchSpec | None = None, tag: str = "") -> str:
    """Run-folder name of ``run_trained`` (``<model>__<variant>__<fold>__<init>__<deglitch tag>__s<seed>``)."""
    dg = deglitch or DeglitchSpec()
    variant, init = _trained_variant_init(model_cfg)
    return run_name([str(model_cfg["model"]), variant, fold_name, init, dg.tag + tag, f"s{seed}"])


def _per_session_linf(run: RunDir, split: str = "test") -> dict[str, dict[str, float]]:
    """{"pm": {pid: raw L-inf}, "t4": {pid: max over the four targets}} of one split, from the run's per_profile.csv
    (the evaluation rows of ``eval.evaluate.write_run``; no prediction is read)."""
    import csv

    pm: dict[str, float] = {}
    t4: dict[str, float] = {}
    with open(run.file("per_profile.csv"), newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["split"] != split or r.get("linf", "") == "":
                continue
            pid, v = str(int(float(r["profile_id"]))), float(r["linf"])
            if r["target"] == "pm":
                pm[pid] = v
            if r["target"] in TARGET_COLUMNS:
                t4[pid] = max(t4.get(pid, -np.inf), v)
    return {"pm": pm, "t4": t4}


def run_trained(
    model_cfg: Mapping[str, Any],
    fold_name: str = "C",
    seed: int = 0,
    deglitch: DeglitchSpec | None = None,
    data: FoldData | None = None,
    runs_root=RUNS_DIR,
    tag: str = "",
    refuse_existing: bool = False,
    transfer: str | None = None,
) -> dict[str, Any]:
    """Train + evaluate ``ewma_tcn`` or ``tnn``; returns metrics.json content (done.json written last).

    ``refuse_existing``: raise ``FileExistsError`` before any work when the run folder already exists (a run whose
    test metrics are written at training time is run once). ``transfer``: ``"hust4"`` runs the EWMA-TCN
    on the HUST transfer set (module docstring; ``run_trained_transfer``)."""
    if transfer is not None:
        return run_trained_transfer(model_cfg, transfer, seed, data, runs_root, refuse_existing)
    import json
    from pathlib import Path

    from thermal.train.adapters import window_mse_step
    from thermal.train.logging import _jsonable
    from thermal.train.loop import NonFiniteLossError, TrainConfig, config_dict, fit
    from thermal.train.seed import seed_everything

    t_start = time.perf_counter()
    dg = deglitch or DeglitchSpec()
    model_name = str(model_cfg["model"])
    variant, init = _trained_variant_init(model_cfg)
    name = trained_run_name(model_cfg, fold_name, seed, dg, tag)
    if refuse_existing and (Path(runs_root) / name).exists():
        raise FileExistsError(f"{Path(runs_root) / name} exists: this run is made once (never re-run)")
    data = data or load_fold_data(fold_name, dg)
    tcfg = TrainConfig.from_dict({**model_cfg.get("train", {}), "seed": seed})
    seed_everything(seed)
    if model_name == "ewma_tcn":
        model, batches, predict, profs, extra = _ewma_tcn_setup(model_cfg, data, seed)
        step = window_mse_step
    else:
        model, batches, step, predict, profs, extra = _tnn_setup(model_cfg, data, seed)
    run = RunDir(name, runs_root)
    if run.file("done.json").exists():                   # a stale marker of an earlier attempt into the same folder
        run.file("done.json").unlink()
    val = [profs[p] for p in data.fold.val]
    try:
        res = fit(model, batches, step, predict, val, tcfg, run=run)
    except NonFiniteLossError as exc:
        failed = {"primary": name, "status": "failed", "phase": "train", "error": str(exc), "epoch": exc.epoch,
                  "batch": exc.batch, "n_consecutive_nonfinite": exc.consecutive, "n_nonfinite_loss": exc.total,
                  "wall_s": time.perf_counter() - t_start}
        run.file("done.json").write_text(json.dumps(_jsonable(failed), indent=1) + "\n", encoding="utf-8")
        raise
    import torch

    t1 = time.perf_counter()
    model.eval()
    with torch.no_grad():
        preds = {p.pid: predict(model, profs[p.pid]) for p in data.evals}
    pred_s = time.perf_counter() - t1
    n_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
    meta = {
        "run_name": name, "group": name.rsplit("__s", 1)[0], "model": model_name, "variant": variant,
        "fold": fold_name, "seed": seed, "init": init, "deglitch": dg.as_dict(), "n_params": n_par,
        "train_time_s": res.train_time_s, "predict_time_s": pred_s, "best_epoch": res.best_epoch,
        "best_val_score": res.best_score, "epochs_run": res.epochs_run, "stopped_early": res.stopped_early,
        "weights": "best validation epoch" if tcfg.restore_best else "final epoch",
        "epoch_time_s_median": float(np.median([h["epoch_time_s"] for h in res.history])) if res.history else None,
        **{f"extra_{k}": v for k, v in extra.items()},
        # the fact keys of the step-16 GRU folders (scripts/16_gru_collect.py), so one collector reads both
        "arch": model_name, "n_params_h0_map": 0, "n_params_total": n_par, "device": tcfg.device,
        "val_ids": [int(p) for p in data.fold.val], "train_ids": [int(p) for p in data.fold.train],
        "n_nonfinite_loss": res.n_nonfinite_loss, "primary_run": name,
    }
    config = {"spec": {"arch": model_name, "variant": variant, "fold": fold_name, "seed": seed, "init": init,
                       "cv_group": None, "cv_val": None, "threads": tcfg.num_threads, "device": tcfg.device},
              "model": dict(model_cfg), "train": config_dict(tcfg), "fold": fold_name, "seed": seed,
              "deglitch": dg.as_dict(), "command": " ".join(sys.argv)}
    metrics = write_run(run, meta, config, preds, data.evals, TARGET_COLUMNS, FOLD_DECIMATE.get(fold_name))

    from thermal.eval.ensemble import headline_row

    summary = {s: headline_row(metrics["splits"], s) for s in ("test", "test@0.25Hz", "val") if s in metrics["splits"]}
    done = {"primary": name, "folders": [name], "arch": model_name, "init": init, "fold": fold_name, "seed": seed,
            "deglitch": dg.tag, "n_params": n_par, "n_params_total": n_par, "epochs_run": res.epochs_run,
            "best_epoch": res.best_epoch, "best_val_score": res.best_score, "stopped_early": res.stopped_early,
            "train_time_s": res.train_time_s, "wall_s": time.perf_counter() - t_start, "device": tcfg.device,
            "num_threads": tcfg.num_threads, "summary": summary,
            "per_session_linf": {s: _per_session_linf(run, s) for s in ("test",) if s in metrics["splits"]}}
    run.file("done.json").write_text(json.dumps(_jsonable(done), indent=1) + "\n", encoding="utf-8")
    return metrics


# ----------------------------------------------------------------------------------------------
# the EWMA-TCN on the HUST transfer set (module docstring)
# ----------------------------------------------------------------------------------------------
TRANSFER_EWMA_TCN_TAGS: tuple[str, ...] = ("hust4",)


def transfer_ewma_tcn_name(model_cfg: Mapping[str, Any], tag: str = "hust4", seed: int = 0) -> str:
    """``ewma_tcn__tpel__<tag>__cold__dg-slew2__s<seed>`` (``trained_run_name`` with the set's tag and de-glitch)."""
    from thermal.train.gru_runner import TRANSFER_SETS

    if tag not in TRANSFER_EWMA_TCN_TAGS:
        raise ValueError(f"the EWMA-TCN runs on {TRANSFER_EWMA_TCN_TAGS} (plan §37.5; RWTH has no voltages), not {tag!r}")
    return trained_run_name(model_cfg, tag, seed, TRANSFER_SETS[tag].dg)


def run_trained_transfer(model_cfg: Mapping[str, Any], tag: str = "hust4", seed: int = 0, data: FoldData | None = None,
                         runs_root=RUNS_DIR, refuse_existing: bool = False) -> dict[str, Any]:
    """Train + evaluate the EWMA-TCN on a transfer set; writes the run folder, done.json last (no test
    number in it); returns metrics.json content."""
    import json
    from pathlib import Path

    import torch

    from thermal.train.adapters import window_mse_step
    from thermal.train.gru_runner import TRANSFER_SETS, load_transfer_data
    from thermal.train.logging import _jsonable
    from thermal.train.loop import NonFiniteLossError, TrainConfig, config_dict, fit
    from thermal.train.seed import seed_everything

    t_start = time.perf_counter()
    if str(model_cfg["model"]) != "ewma_tcn":
        raise ValueError(f"plan §37.5 runs the EWMA-TCN on the transfer sets, not {model_cfg['model']!r}")
    variant, init = _trained_variant_init(model_cfg)
    if init != "cold":
        raise ValueError("the transfer EWMA-TCN is a cold-class row (init label 'cold')")
    name = transfer_ewma_tcn_name(model_cfg, tag, seed)
    tset = TRANSFER_SETS[tag]
    if refuse_existing and (Path(runs_root) / name).exists():
        raise FileExistsError(f"{Path(runs_root) / name} exists: this run is made once (never re-run)")
    data = data or load_transfer_data(tset)
    if data.deglitch != tset.dg or str(data.fold.name) != tset.fold or \
            tuple((data.extra or {}).get("outputs") or ()) != tuple(tset.outputs):
        raise ValueError(f"fold data ({data.fold.name}, {data.deglitch}) is not the transfer set {tag}")
    tcfg = TrainConfig.from_dict({**model_cfg.get("train", {}), "seed": seed, "metric_ts_s": tset.ts_s})
    seed_everything(seed)
    model, batches, predict, profs, extra = _ewma_tcn_setup(model_cfg, data, seed, tset)
    run = RunDir(name, runs_root)
    if run.file("done.json").exists():
        run.file("done.json").unlink()
    val = [profs[p] for p in data.fold.val]
    try:
        res = fit(model, batches, window_mse_step, predict, val, tcfg, run=run)
    except NonFiniteLossError as exc:
        failed = {"primary": name, "status": "failed", "phase": "train", "error": str(exc), "epoch": exc.epoch,
                  "batch": exc.batch, "n_consecutive_nonfinite": exc.consecutive, "n_nonfinite_loss": exc.total,
                  "wall_s": time.perf_counter() - t_start}
        run.file("done.json").write_text(json.dumps(_jsonable(failed), indent=1) + "\n", encoding="utf-8")
        raise
    t1 = time.perf_counter()
    model.eval()
    with torch.no_grad():
        preds = {p.pid: predict(model, profs[p.pid]) for p in data.evals}
    pred_s = time.perf_counter() - t1
    n_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
    outs = list(tset.outputs)
    meta = {
        "run_name": name, "group": name.rsplit("__s", 1)[0], "model": "ewma_tcn", "variant": variant,
        "fold": tset.fold, "seed": seed, "init": init, "deglitch": data.deglitch.as_dict(), "n_params": n_par,
        "train_time_s": res.train_time_s, "predict_time_s": pred_s, "best_epoch": res.best_epoch,
        "best_val_score": res.best_score, "epochs_run": res.epochs_run, "stopped_early": res.stopped_early,
        "weights": "best validation epoch" if tcfg.restore_best else "final epoch",
        "epoch_time_s_median": float(np.median([h["epoch_time_s"] for h in res.history])) if res.history else None,
        **{f"extra_{k}": v for k, v in extra.items()},
        "arch": "ewma_tcn", "n_params_h0_map": 0, "n_params_total": n_par, "device": tcfg.device,
        "val_ids": [int(p) for p in data.fold.val], "train_ids": [int(p) for p in data.fold.train],
        "n_nonfinite_loss": res.n_nonfinite_loss, "primary_run": name,
        "dataset": tset.dataset, "version": tset.version, "transfer": tag, "outputs": outs, "ts_s": tset.ts_s,
        "inputs": "108 EWMA features of the 12 TPEL channels from the saturated HUST columns (by name); spans in samples",
        "head_map": {"rotor head": outs[:1], "stator head": outs[1:]},
        "plan": f"§37.5 (the EWMA-TCN of §37.2 C on the step-12 transfer set {tag})",
    }
    config = {"spec": {"arch": "ewma_tcn", "variant": variant, "fold": tset.fold, "seed": seed, "init": init,
                       "dataset": tset.dataset, "version": tset.version, "transfer": tag,
                       "cv_group": None, "cv_val": None, "threads": tcfg.num_threads, "device": tcfg.device},
              "model": dict(model_cfg), "train": config_dict(tcfg), "fold": tset.fold, "seed": seed,
              "deglitch": data.deglitch.as_dict(), "command": " ".join(sys.argv)}
    metrics = write_run(run, meta, config, preds, data.evals, outs, None, ts=tset.ts_s)
    done = {"primary": name, "folders": [name], "arch": "ewma_tcn", "init": init, "fold": tset.fold, "seed": seed,
            "dataset": tset.dataset, "version": tset.version, "transfer": tag, "deglitch": data.deglitch.tag,
            "n_params": n_par, "n_params_total": n_par, "epochs_run": res.epochs_run, "best_epoch": res.best_epoch,
            "best_val_score": res.best_score, "stopped_early": res.stopped_early, "train_time_s": res.train_time_s,
            "wall_s": time.perf_counter() - t_start, "device": tcfg.device, "num_threads": tcfg.num_threads}
    run.file("done.json").write_text(json.dumps(_jsonable(done), indent=1) + "\n", encoding="utf-8")
    return metrics
