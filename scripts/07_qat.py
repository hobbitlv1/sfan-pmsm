"""Step 7c: quantisation-aware fine-tuning of sfan_v3d seed 0 and the step-7b int8 gate after QAT.

    python -I scripts/07_qat.py --stages train export gate package                 # frozen scales, both scopes
    python -I scripts/07_qat.py --tags full_int8_learn --stages train export gate package   # learnable scales

Tags = ``<scope>_<frozen|learn>`` with scope in {full_int8, head_float} (``thermal.export.qat.SCOPE_KEYS``); the
pseudo-tag ``<scope>_ptq`` is the step-7b PTQ file of that scope on the original weights (the "before" row,
recomputed with this script's gate code). Stages (outputs under ``models/export/qat/<tag>/``, git-ignored):

* ``train``   -- QAT model = base run + :class:`thermal.export.qat.QATStepNet` (fake quantisation at the step-7b Q/DQ
  points with the step-7b MinMax (scale, zero-point)); fine-tune with ``train.loop.fit`` on the 62 fold-C training
  profiles (V1 loss fully ramped, the step-2b/3 batches and augmentation, oracle-init training), cosine 3e-4 -> 1e-5
  (nets; dynamics 1e-3 -> 3.3e-5, the base ratio), EMA 0.99, best epoch on profile 71 (cold init, fake quant ON);
  writes ``model.pt`` (run format, plain SFAN keys + ``qat`` block), ``log.csv``, ``train.json``.
* ``export``  -- fp32 ONNX of the fine-tuned weights (``sfan_export.export_sfan_cell``) -> ``quantize_qdq_int8`` with
  the scope's exclusion pattern and ``TensorQuantOverrides`` = the training (scale, zero-point) of every fake-quant
  point; checks: activation parameters in the file == training, Q/DQ axes, float nodes, ORT int8 vs the torch
  fake-quant cell on 1,024 held-out real rows (bit level); direct classic export of :class:`qat.QATExportCell`
  (fake_quantize -> Q/DQ) as a cross-check (Q/DQ table, axes, float nodes, ORT direct vs ORT override route).
* ``gate``    -- stateful replays (ORT cell + numpy fp64 M55 update with the QAT model's constants) of fold-C test G +
  58 + 71 under oracle and cold init: the QAT float cell and the QAT int8 cell; step-7b gate (ΔL∞ <= 0.2 K,
  ‖Δŷ_pm‖∞ <= 0.3 K, |OLS trend| <= 0.1 K) of int8 vs the QAT float replay (primary) and vs the ORIGINAL fp32 replay of
  step 7b (``models/export/sfan_v3d_s0/replay_fp32.npz``); accuracy parity on test G (pooled MSE within 0.05 K²,
  per-profile L∞ within 0.2 K of the original) for the QAT float and int8 replays; attribution (QAT float cell with one
  int8 output swapped in, profiles 20 / 53 oracle); QAT float replay vs ``forward_profiles`` float64.
* ``package`` -- ``reports/export/qat/``: int8 + fp32 ONNX of each QAT tag, Q/DQ tables, ``step7c_results.json``.

16-bit activations: ``--act-bits 16`` (default 8 = everything above, unchanged) runs the same recipe
with the activation points on the int16 grid of the step-7b ``a16_full_minmax`` file (``A16_FILE``; int8 per-channel
weights, int32 biases: the a16w8 build). Scope ``full_int8`` only (a16w8 is the full-scope build); the run folder is
``models/export/qat/a16w8_<kind>/``. ``export`` writes the fp32 cell, its preprocessed graph and the pinned a16w8 file
(``qat.quantize_a16_pinned``: the ``quantize_qdq_a16`` call with every activation pinned) with the same checks plus
the calibration rows, the Q/DQ structure against ``A16_FILE`` and the weight-scale widening; the direct classic
export is not available at 16 bits (the exporter's fake-quant symbolic is 8-bit only). ``gate`` and ``package`` are
refused at 16 bits: the gate of this build is read once by ``scripts/17_quant_ladder.py gate --append-build
qat-a16w8`` and the 7c package (``step7c_results.json``) is not touched.

    python -I scripts/07_qat.py --act-bits 16 --tags full_int8_frozen --stages train export

Threads: torch 2, onnxruntime 1.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import torch

from thermal.data.features import physical_scaling_stats
from thermal.data.load import REPO_ROOT
from thermal.data.packing import ProfileInputs, make_lanes, pack, prepare_profile
from thermal.export import qat
from thermal.export import sfan_export as se
from thermal.export.onnx_utils import load, make_session, run_samples
from thermal.export.quantize import (A16_ZP_DTYPES, check_qdq_axes, format_qdq_table,
                                     preprocess_fp32, qdq_table, quantize_qdq_int8, weight_range_use)
from thermal.train.fold_data import DeglitchSpec, load_fold_data
from thermal.train.logging import RunDir
from thermal.train.loop import TrainConfig, config_dict, fit
from thermal.train.sfan_runner import RunSpec, Trainable, augment_raw, build_loss, predict_inputs, profile_arrays

BASE_RUN = REPO_ROOT / "reports" / "runs" / "sfan__v3-dense__C__oracle__dg-slew1__s0"
STEP7B = REPO_ROOT / "models" / "export" / "sfan_v3d_s0"
PTQ_FILES = {"full_int8": STEP7B / "sfan_v3d_s0_int8_full_int8_minmax.onnx",
             "head_float": STEP7B / "sfan_v3d_s0_int8_head_float_minmax.onnx"}
A16_FILE = STEP7B / "sfan_v3d_s0_a16_full_minmax.onnx"    # step-7b a16w8 (int16 activations, int8 weights)
OUT = REPO_ROOT / "models" / "export" / "qat"
PKG = REPO_ROOT / "reports" / "export" / "qat"
GATE_IDS = (16, 20, 48, 53, 60, 58, 71)
TEST_G = (16, 20, 48, 53, 60)
INITS = ("oracle", "cold")
EPOCH_OFFSET = 800                    # the base run's 800 epochs: V1 fully ramped (warm-up 10 + ramp 50)
TS = 0.5
DEFAULT_TAGS = ("full_int8_frozen", "head_float_frozen")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _jdefault(o: Any) -> Any:
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o.relative_to(REPO_ROOT)) if o.is_absolute() and REPO_ROOT in o.parents else str(o)
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(type(o))


def jdump(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=_jdefault) + "\n", encoding="utf-8")


def jload(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_tag(tag: str) -> tuple[str, str]:
    scope, kind = tag.rsplit("_", 1)
    if scope not in qat.SCOPE_KEYS or kind not in ("frozen", "learn", "ptq"):
        raise ValueError(f"bad tag {tag!r}")
    return scope, kind


def run_name(tag: str, act_bits: int = 8) -> str:
    """Folder / file name of a tag: the tag itself at 8 bits (step 7c); ``a16w8_<kind>`` at 16 bits (full scope)."""
    scope, kind = parse_tag(tag)
    if act_bits == 8:
        return tag
    if act_bits != 16 or scope != "full_int8":
        raise ValueError(f"--act-bits {act_bits}: only the full scope has a 16-bit build (a16w8), not {tag!r}")
    return f"a16w8_{kind}"


def qparam_file(act_bits: int = 8) -> Path:
    """The step-7b file whose activation (scale, zero-point) are the fake-quant points (checked for the bit width)."""
    f = PTQ_FILES["full_int8"] if act_bits == 8 else A16_FILE
    bits = qat.act_zero_point_bits(f)
    if bits != {act_bits}:
        raise ValueError(f"{f}: activation zero points of {sorted(bits)} bits, expected {act_bits}")
    return f


class Data:
    """Fold C with the C-contract de-glitch and physical scaling (as the training runs / step 7b)."""

    def __init__(self) -> None:
        self.fd = load_fold_data("C", DeglitchSpec("slew", 5, 1.0))
        self.stats = physical_scaling_stats()
        self._cache: dict[int, ProfileInputs] = {}

    def inp(self, pid: int) -> ProfileInputs:
        if pid not in self._cache:
            self._cache[pid] = prepare_profile(self.fd.raw[pid], pid, self.stats)
        return self._cache[pid]


# ------------------------------------------------------------------------------------------------
# stage: train
# ------------------------------------------------------------------------------------------------
class QATTrainable(Trainable):
    """Plan-§6 parameter groups + one group per learnable fake-quant scale (no weight decay, lr = ``lr_q_rel`` x the
    initial scale: Adam steps are ~lr in absolute size, and the scales span 0.004 ... 0.04)."""

    def __init__(self, core, lr_net: float, lr_dyn: float, wd_net: float, lr_q_rel: float) -> None:
        super().__init__(core, lr_net, lr_dyn, wd_net)
        self.lr_q_rel = float(lr_q_rel)

    def param_groups(self) -> list[dict[str, Any]]:
        q = [(n, p) for n, p in self.core.named_parameters() if p.requires_grad and qat.is_fq_key(n)]
        ids = {id(p) for _, p in q}
        groups = []
        for g in super().param_groups():
            g = dict(g)
            g["params"] = [p for p in g["params"] if id(p) not in ids]
            if g["params"]:
                groups.append(g)
        for n, p in q:
            groups.append({"params": [p], "lr": self.lr_q_rel * float(p.detach().abs().max()), "weight_decay": 0.0,
                           "name": f"scale {n}"})
        return groups


def stage_train(tag: str, data: Data, args) -> dict:
    scope, kind = parse_tag(tag)
    bits = getattr(args, "act_bits", 8)
    name = run_name(tag, bits)
    d = OUT / name
    torch.set_num_threads(args.threads)
    spec = RunSpec.from_variant("v3-dense", seed=0, threads=args.threads)
    base = se.load_sfan(BASE_RUN)
    qp = qat.scope_qparams(qparam_file(bits), scope)
    model = qat.qat_model(base, qp, scope, learnable=(kind == "learn"), act_bits=bits)
    model.train()
    train_ids = tuple(data.fd.fold.train)
    raw_train = {p: data.fd.raw[p] for p in train_ids}
    val = [profile_arrays(data.inp(71))]
    loss_fn, loss_cfg = build_loss(spec)
    lengths = {p: int(r.shape[0]) for p, r in raw_train.items()}

    def batches(epoch: int):
        e = EPOCH_OFFSET + epoch
        loss_fn.set_epoch(e)
        loss_fn.train()
        rng = np.random.default_rng([spec.seed, e])
        aug = {p: prepare_profile(augment_raw(r, rng, spec.noise_frac, spec.shift_k), p, data.stats)
               for p, r in raw_train.items()}
        for ids in make_lanes(lengths, spec.batch_size, shuffle=True, seed=spec.seed * 100_003 + e):
            yield pack(aug, ids)

    def step(wr, batch, carry):
        m = wr.core
        out = m.forward_profiles(batch.phi, batch.coolant, batch.ambient, batch.mask, init=spec.init_train,
                                 y0=batch.y0)
        upper = out.upper() if out.margin is not None else None
        loss, _ = loss_fn(out.y, batch.y, batch.mask, upper=upper, profile_ids=torch.tensor(batch.ids))
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss, batch {batch.ids}")
        return loss, carry

    def predict_val(wr, prof):
        return predict_inputs(wr.core, prof, init="cold")

    # validation score of the starting point (= the PTQ model, fake quant on) and of the float base
    tcfg = TrainConfig(epochs=args.epochs, lr=args.lr, weight_decay=spec.weight_decay, optimizer="adamw",
                       schedule="cosine", warmup_epochs=0, min_lr=args.min_lr, grad_clip=spec.grad_clip,
                       ema_decay=args.ema, eval_every=args.eval_every, patience=20, min_epochs=args.epochs,
                       score_metric="linf_robust_after_burn_in", score_target=0, score_max_weight=0.5,
                       restore_best=True, device="cpu", num_threads=args.threads, seed=0)
    from thermal.train.loop import evaluate_profiles
    s0_fq, _ = evaluate_profiles(model, predict_val_core, val, tcfg)
    s0_base, _ = evaluate_profiles(base, predict_val_core, val, tcfg)
    lr_dyn = args.lr * spec.lr_dyn / spec.lr_net
    wrapper = QATTrainable(model, args.lr, lr_dyn, spec.weight_decay, args.lr_q)
    run = RunDir(name, OUT)
    tag = name
    log(f"[{tag}] start ({bits}-bit activations): val score (71, cold, 1.5 x robust Linf) PTQ/fake-quant {s0_fq:.3f}, float base {s0_base:.3f}; "
        f"lr nets {args.lr:g} dyn {lr_dyn:g} -> x{args.min_lr / args.lr:g}, EMA {args.ema}, epochs {args.epochs}")
    t0 = time.perf_counter()
    res = fit(wrapper, batches, step, predict_val, val, tcfg, run=run)
    model.eval()
    log(f"[{tag}] best epoch {res.best_epoch} score {res.best_score:.3f} ({res.epochs_run} epochs, "
        f"{time.perf_counter() - t0:.0f} s, median {np.median([h['epoch_time_s'] for h in res.history]):.1f} s/epoch)")
    qat.save_qat_checkpoint(model, d / "model.pt", {"base_run": BASE_RUN, "epochs": args.epochs})
    out = {"tag": tag, "scope": scope, "kind": kind, "base_run": BASE_RUN, "qparams_init": qp,
           **({"act_bits": bits, "qparam_file": qparam_file(bits)} if bits != 8 else {}),
           "qparams_final": qat.current_qparams(model), "train": config_dict(tcfg), "lr_dyn": lr_dyn,
           "lr_q": args.lr_q if kind == "learn" else None, "epoch_offset": EPOCH_OFFSET, "loss": loss_cfg.name,
           "init_train": spec.init_train, "val_score_start_fq": s0_fq, "val_score_base_float": s0_base,
           "best_epoch": res.best_epoch, "best_score": res.best_score, "epochs_run": res.epochs_run,
           "train_time_s": res.train_time_s, "history": res.history}
    jdump(out, d / "train.json")
    return out


def predict_val_core(m, prof):
    return predict_inputs(m, prof, init="cold")


# ------------------------------------------------------------------------------------------------
# stage: export
# ------------------------------------------------------------------------------------------------
def load_tag_model(tag: str, act_bits: int = 8):
    """(QAT model with fake quant, plain float model, qparams) of a tag; 'ptq' = the base weights. ``act_bits``
    must equal the bit width the run was trained with (stored in its ``model.pt``; absent = 8, step 7c)."""
    scope, kind = parse_tag(tag)
    name = run_name(tag, act_bits)
    if kind == "ptq":
        base = se.load_sfan(BASE_RUN)
        qp = qat.scope_qparams(qparam_file(act_bits), scope)
        return qat.qat_model(base, qp, scope, act_bits=act_bits).eval(), base, qp
    ck = torch.load(OUT / name / "model.pt", weights_only=False, map_location="cpu")
    if int(ck["qat"].get("act_bits", 8)) != act_bits:
        raise ValueError(f"{OUT / name}: trained with {ck['qat'].get('act_bits', 8)}-bit activations, not {act_bits}")
    plain = se.load_sfan(OUT / name)
    qp = {k: tuple(v) for k, v in ck["qat"]["qparams"].items()}
    m = qat.qat_model(plain, qp, scope, learnable=False, act_bits=act_bits).eval()
    return m, plain, qp


def stage_export(tag: str, data: Data, act_bits: int = 8) -> dict:
    if act_bits != 8:
        return stage_export_a16(tag, act_bits)
    scope, kind = parse_tag(tag)
    d = OUT / tag
    d.mkdir(parents=True, exist_ok=True)
    m, plain, qp = load_tag_model(tag)
    ev = dict(np.load(STEP7B / "eval_samples.npz"))
    calib = dict(np.load(STEP7B / "calib.npz"))
    calib = {k: calib[k] for k in se.INPUT_NAMES}
    if kind == "ptq":
        fp32, int8 = STEP7B / "sfan_v3d_s0_fp32.onnx", PTQ_FILES[scope]
        ex = None
    else:
        fp32 = d / f"sfan_v3d_s0_qat_{tag}_fp32.onnx"
        ex = se.export_sfan_cell(plain, fp32, check_samples=ev)
        int8 = d / f"sfan_v3d_s0_qat_{tag}_int8.onnx"
        q = quantize_qdq_int8(fp32, calib, int8, calibrate="minmax", exclude_patterns=se.SCOPES[scope],
                              tensor_quant_overrides=qat.qparam_overrides(qp))
        (d / f"{int8.stem}_qdq_table.txt").write_text(format_qdq_table(q.qdq_rows) + "\n", encoding="utf-8")
    # checks of the int8 file
    file_qp = qat.read_act_qparams(int8)
    qp_mismatch = {k: [qp[k], file_qp.get(qat.ACT_TENSORS[k])] for k in qp
                   if file_qp.get(qat.ACT_TENSORS[k]) != (float(np.float32(qp[k][0])), int(qp[k][1]))}
    extra_q = sorted(set(file_qp) - {qat.ACT_TENSORS[k] for k in qp})
    fn = qat.torch_qat_cell_fn(m)
    ort = run_samples(make_session(int8), ev)
    tq = fn(ev)
    bit = {}
    for k in ort:
        s = qp.get(k, (None, 0))[0]
        dd = np.abs(ort[k].astype(np.float64) - tq[k].astype(np.float64))
        bit[k] = {"max_abs": float(dd.max()), "max_lsb": float(dd.max() / s) if s else None,
                  "rows_differing": int((dd.max(axis=1) > (0.5 * s if s else 1e-6)).sum()), "n": int(dd.shape[0])}
    summ = se.qdq_summary(int8)
    axes = check_qdq_axes(int8)
    fl = run_samples(make_session(fp32), ev)
    out = {"tag": tag, "scope": scope, "kind": kind, "fp32": fp32, "int8": int8, "bytes_int8": int8.stat().st_size,
           "ops": summ["ops"], "n_q": summ["n_q"], "n_dq": summ["n_dq"], "float_nodes": summ["float_nodes"],
           "qdq_axis_rows_not_ok": [r for r in axes if r["status"] != "ok"],
           "act_qparams_mismatch": qp_mismatch, "unexpected_act_q": extra_q, "int8_vs_torch_fakequant": bit,
           "fp32_export": None if ex is None else {"ort_vs_torch_max_abs": ex.max_abs, "ops": ex.ops},
           "int8_vs_fp32_cell_max_abs": {k: float(np.abs(ort[k] - fl[k]).max()) for k in ort}}
    log(f"[{tag}] int8 {int8.name}: Q {summ['n_q']} DQ {summ['n_dq']}, float nodes {summ['float_nodes']}, "
        f"qparam mismatches {len(qp_mismatch)}, extra Q {extra_q}; int8 vs torch fake-quant: "
        + ", ".join(f"{k} {v['max_lsb'] if v['max_lsb'] is not None else v['max_abs']:.3g}"
                    f"{' LSB' if v['max_lsb'] is not None else ''} ({v['rows_differing']} rows)" for k, v in bit.items()))
    if kind != "ptq":
        out["direct_export"] = direct_export(tag, m, d, ev, int8, qp)
    jdump(out, d / "export.json")
    return out


def bit_check(ort: dict, tq: dict, qp: dict) -> dict:
    """Quantised file (ORT) vs the torch fake-quant cell per output: max |diff|, in LSB of the output point, rows
    differing by more than half an LSB."""
    bit = {}
    for k in ort:
        s = qp.get(k, (None, 0))[0]
        dd = np.abs(ort[k].astype(np.float64) - tq[k].astype(np.float64))
        bit[k] = {"max_abs": float(dd.max()), "max_lsb": float(dd.max() / s) if s else None,
                  "rows_differing": int((dd.max(axis=1) > (0.5 * s if s else 1e-6)).sum()), "n": int(dd.shape[0])}
    return bit


def stage_export_a16(tag: str, act_bits: int = 16) -> dict:
    """Export of a 16-bit-activation run (module docstring): fp32 cell -> preprocessed graph -> the a16w8 build with
    every activation pinned to the training (scale, zero-point); 'ptq' = the step-7b a16w8 file on the base weights
    (the epoch-0 check of the fake-quant cell)."""
    from thermal.export.onnx_utils import structure_diff

    scope, kind = parse_tag(tag)
    name = run_name(tag, act_bits)
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    m, plain, qp = load_tag_model(tag, act_bits)
    ev = dict(np.load(STEP7B / "eval_samples.npz"))
    calib = dict(np.load(STEP7B / "calib.npz"))
    calib = {k: calib[k] for k in se.INPUT_NAMES}
    pre_note = None
    if kind == "ptq":
        fp32, qfile = STEP7B / "sfan_v3d_s0_fp32.onnx", A16_FILE
        ex = None
    else:
        fp32 = d / f"sfan_v3d_s0_qat_{name}_fp32.onnx"
        ex = se.export_sfan_cell(plain, fp32, check_samples=ev)
        pre = preprocess_fp32(fp32, d / f"sfan_v3d_s0_qat_{name}_fp32_pre.onnx")
        pre_note = pre.note
        qfile = d / f"sfan_v3d_s0_qat_{name}.onnx"
        q = qat.quantize_a16_pinned(pre.path, calib, qfile, qp, "a16w8")
        (d / f"{qfile.stem}_qdq_table.txt").write_text(format_qdq_table(q.qdq_rows) + "\n", encoding="utf-8")
    file_qp = qat.read_act_qparams(qfile)
    qp_mismatch = {k: [qp[k], file_qp.get(qat.ACT_TENSORS[k])] for k in qp
                   if file_qp.get(qat.ACT_TENSORS[k]) != (float(np.float32(qp[k][0])), int(qp[k][1]))}
    extra_q = sorted(set(file_qp) - {qat.ACT_TENSORS[k] for k in qp})
    ref_qp = qat.read_act_qparams(A16_FILE)
    fn = qat.torch_qat_cell_fn(m)
    bit = bit_check(run_samples(make_session(qfile), ev), fn(ev), qp)
    bit_cal = bit_check(run_samples(make_session(qfile), calib), fn(calib), qp)
    summ = se.qdq_summary(qfile)
    axes = check_qdq_axes(qfile, zp_dtypes=A16_ZP_DTYPES)
    sdiff = structure_diff(A16_FILE, qfile)
    fl = run_samples(make_session(fp32), ev)
    ort = run_samples(make_session(qfile), ev)
    out = {"tag": name, "scope": scope, "kind": kind, "act_bits": act_bits, "fp32": fp32, "int8": qfile,
           "quantized": qfile, "bytes_quantized": qfile.stat().st_size, "preprocess": pre_note,
           "ops": summ["ops"], "n_q": summ["n_q"], "n_dq": summ["n_dq"], "float_nodes": summ["float_nodes"],
           "qdq_axis_rows_not_ok": [r for r in axes if r["status"] != "ok"],
           "act_zero_point_bits": sorted(qat.act_zero_point_bits(qfile)),
           "act_qparams_mismatch": qp_mismatch, "unexpected_act_q": extra_q,
           "act_qparams_equal_step7b_a16": {qat.ACT_TENSORS[k]: file_qp.get(qat.ACT_TENSORS[k]) == ref_qp.get(
               qat.ACT_TENSORS[k]) for k in qp},
           "structure_vs_step7b_a16": sdiff, "same_structure_as_step7b_a16": not (sdiff["removed"] or sdiff["added"]),
           "same_ops_as_step7b_a16": summ["ops"] == se.qdq_summary(A16_FILE)["ops"],
           "weights_widened": [w for w in weight_range_use(qfile) if w["widened"]],
           "int8_vs_torch_fakequant": bit, "quant_vs_torch_fakequant_calib": bit_cal,
           "fp32_export": None if ex is None else {"ort_vs_torch_max_abs": ex.max_abs, "ops": ex.ops},
           "int8_vs_fp32_cell_max_abs": {k: float(np.abs(ort[k] - fl[k]).max()) for k in ort},
           "direct_export": {"ok": False, "reason": "not available at 16 bits: the classic exporter's fake_quantize "
                                                    "symbolic accepts 8-bit ranges only (step 7c §4)"}}
    log(f"[{name}] {qfile.name}: Q {summ['n_q']} DQ {summ['n_dq']}, float nodes {summ['float_nodes']}, act zp bits "
        f"{out['act_zero_point_bits']}, qparam mismatches {len(qp_mismatch)}, extra Q {extra_q}, same structure as 7b "
        f"a16w8 {out['same_structure_as_step7b_a16']}, widened {len(out['weights_widened'])}; vs torch fake-quant (eval "
        "/ calib rows): " + ", ".join(
            f"{k} {bit[k]['max_lsb'] if bit[k]['max_lsb'] is not None else bit[k]['max_abs']:.3g} / "
            f"{bit_cal[k]['max_lsb'] if bit_cal[k]['max_lsb'] is not None else bit_cal[k]['max_abs']:.3g}"
            f"{' LSB' if bit[k]['max_lsb'] is not None else ''} ({bit[k]['rows_differing']} / "
            f"{bit_cal[k]['rows_differing']} rows)" for k in bit))
    jdump(out, d / "export.json")
    return out


def direct_export(tag: str, m, d: Path, ev: dict, int8_route: Path, qp: dict) -> dict:
    """Classic exporter on the fake-quant cell (fake_quantize -> Q/DQ pairs) and its checks."""
    from thermal.export.to_onnx import export_step_model

    cell = qat.QATExportCell(m).eval()
    raw_path = d / f"sfan_v3d_s0_qat_{tag}_direct_raw.onnx"
    path = d / f"sfan_v3d_s0_qat_{tag}_direct.onnx"
    exm = {"phi": torch.zeros(1, m.cfg.n_phi), "state_tokens": torch.zeros(1, m.cfg.K * m.cfg.token_dim)}
    info: dict[str, Any] = {"onnx": path, "raw_onnx": raw_path}
    try:
        res = export_step_model(cell, exm, raw_path, output_names=cell.output_names(), check_samples=ev, atol=0.05,
                                allow_removed_ops=("QuantizeLinear", "Cast"))
        info.update({"ok": True, "raw_ops": res.ops, "simplified": res.simplified,
                     "raw_ort_vs_torch_exportcell_max_abs": res.max_abs, "notes": res.notes})
        raw_rows = qdq_table(raw_path)
        info["raw_rows_not_ok"] = [f"{r['node']}: {r['status']}" for r in raw_rows if r["status"] != "ok"]
        onnx.save(qat.fold_qdq_constants(raw_path), str(path))
    except Exception as exc:                                          # report, the gate uses the override route
        info.update({"ok": False, "error": f"{type(exc).__name__}: {exc}"[:2000]})
        log(f"[{tag}] direct export failed: {info['error'][:300]}")
        return info
    rows = qdq_table(path)
    (d / f"{path.stem}_qdq_table.txt").write_text(format_qdq_table(rows) + "\n", encoding="utf-8")
    mod = load(path)
    from onnx import TensorProto
    inits = {t.name: t for t in mod.graph.initializer}
    w_dq = [r for r in rows if r["role"] == "weight"]
    a = run_samples(make_session(path), ev)
    b = run_samples(make_session(int8_route), ev)
    tq = qat.torch_qat_cell_fn(m)(ev)
    tanh_float = [n for n in se.float_compute_nodes(mod) if "Tanh" in n or "Sigmoid" in n]
    info.update({
        "qdq_rows": len(rows), "rows_not_ok": [r for r in rows if r["status"] != "ok"],
        "weight_rows": [{k: r[k] for k in ("tensor", "mode", "axis", "zero_point_dtype", "status")} for r in w_dq],
        "weight_initializers_int8": all(inits[r["tensor"]].data_type == TensorProto.INT8 for r in w_dq
                                        if r["tensor"] in inits),
        "float_nodes": se.float_compute_nodes(mod), "float_tanh_sigmoid": tanh_float,
        "ops": dict(sorted({n.op_type: sum(1 for x in mod.graph.node if x.op_type == n.op_type)
                            for n in mod.graph.node}.items())),
        "direct_vs_torch_fakequant_max_abs": {k: float(np.abs(a[k] - tq[k]).max()) for k in a},
        "direct_vs_override_route": {k: {"max_abs": float(np.abs(a[k] - b[k]).max()),
                                         "max_lsb": float(np.abs(a[k] - b[k]).max() / qp[k][0]) if k in qp else None}
                                     for k in a},
    })
    log(f"[{tag}] direct export: ops {info['ops']}, Q/DQ rows {len(rows)} (not ok {len(info['rows_not_ok'])}), weight "
        f"inits int8 {info['weight_initializers_int8']}, float nodes {info['float_nodes']}, direct vs override "
        + ", ".join(f"{k} {v['max_abs']:.2e}" for k, v in info["direct_vs_override_route"].items()))
    return info


# ------------------------------------------------------------------------------------------------
# stage: gate
# ------------------------------------------------------------------------------------------------
def stage_gate(tag: str, data: Data) -> dict:
    scope, kind = parse_tag(tag)
    d = OUT / tag
    exp = jload(d / "export.json")
    fp32, int8 = REPO_ROOT / exp["fp32"], REPO_ROOT / exp["int8"]
    m, plain, qp = load_tag_model(tag)
    ref = se.M55Reference(se.m55_constants(plain), np.float64)
    orig = dict(np.load(STEP7B / "replay_fp32.npz"))
    rows, preds, equiv = [], {}, []
    for pid in GATE_IDS:
        inp = data.inp(pid)
        for init in INITS:
            y0 = inp.y[0] if init == "oracle" else None
            if kind == "ptq":
                yf = orig[f"{pid}_{init}_fp32"].astype(np.float64)
            else:
                yf = se.replay_profile(fp32, ref, inp.phi, inp.temps, init, y0).records["y"]
                yt, _ = se.torch_profile(plain, inp.phi, inp.temps, init, y0, torch.float64)
                equiv.append({"pid": pid, "init": init, "max_abs": float(np.abs(yf - yt).max())})
            yq = se.replay_profile(int8, ref, inp.phi, inp.temps, init, y0).records["y"]
            yo = orig[f"{pid}_{init}_fp32"].astype(np.float64)
            g_own = se.gate_metrics(inp.y[:, 0], yf, yq)
            g_orig = se.gate_metrics(inp.y[:, 0], yo, yq)
            g_float = se.gate_metrics(inp.y[:, 0], yo, yf)
            e = lambda y: (y[:, 0] - inp.y[:, 0])  # noqa: E731
            rows.append({"pid": pid, "init": init, "T": len(inp.phi), "own": g_own, "vs_orig": g_orig,
                         "float_vs_orig": g_float,
                         "sse_orig": float((e(yo) ** 2).sum()), "sse_float": float((e(yf) ** 2).sum()),
                         "sse_int8": float((e(yq) ** 2).sum())})
            preds[f"{pid}_{init}_float"] = yf.astype(np.float32)
            preds[f"{pid}_{init}_int8"] = yq.astype(np.float32)
        r = [x for x in rows if x["pid"] == pid]
        log(f"[{tag}] {pid}: int8 vs own float |dy| {max(x['own']['max_abs_diff'] for x in r):.3f} K, vs orig "
            f"{max(x['vs_orig']['max_abs_diff'] for x in r):.3f} K; float vs orig {max(x['float_vs_orig']['max_abs_diff'] for x in r):.3f} K")
    out = {"tag": tag, "scope": scope, "kind": kind, "rows": rows, "equiv_float_vs_torch_f64": equiv,
           "summary": summarize(rows), "parity": parity(rows), "attribution": attribution(fp32, int8, ref, data, preds)}
    np.savez_compressed(d / "replay.npz", **preds)
    jdump(out, d / "gate.json")
    s = out["summary"]
    log(f"[{tag}] GATE vs own float: {s['own']}")
    log(f"[{tag}] GATE vs original fp32: {s['vs_orig']}")
    log(f"[{tag}] parity: {out['parity']}")
    log(f"[{tag}] attribution: " + ", ".join(f"{'+'.join(a['int8_outputs'])}@{a['pid']} {a['max_abs_diff']:.3f}"
                                            for a in out["attribution"]))
    return out


def summarize(rows: list[dict]) -> dict:
    res = {}
    for key in ("own", "vs_orig", "float_vs_orig"):
        g = [r[key] for r in rows]
        res[key] = {"pass": all(x["pass"] for x in g), "pass_d_linf": all(x["pass_d_linf"] for x in g),
                    "pass_diff": all(x["pass_diff"] for x in g), "pass_trend": all(x["pass_trend"] for x in g),
                    "pass_growth": all(se.growth_ok(x) for x in g),
                    "worst_d_linf": max(x["d_linf"] for x in g), "worst_max_abs_diff": max(x["max_abs_diff"] for x in g),
                    "worst_trend_k": max(abs(x["trend_k"]) for x in g),
                    "worst_rows_max_abs_diff": np.max([x["max_abs_diff_rows"] for x in g], axis=0).tolist(),
                    "mean_abs_diff": float(np.mean([x["mean_abs_diff"] for x in g])),
                    "worst_profile": max(((x["max_abs_diff"], f"{r['pid']}/{r['init']}") for x, r in zip(g, rows)))[1]}
    return res


def parity(rows: list[dict], mse_tol: float = 0.05, linf_tol: float = 0.2) -> dict:
    """Accuracy parity on test G per init: pooled MSE and per-profile L∞ (pm) of the QAT float / int8 replays vs the
    original fp32 replay (signed: positive = worse than the original)."""
    out = {}
    for init in INITS:
        sub = [r for r in rows if r["init"] == init and r["pid"] in TEST_G]
        n = sum(r["T"] for r in sub)
        mse = {k: sum(r[f"sse_{k}"] for r in sub) / n for k in ("orig", "float", "int8")}
        res = {"pooled_mse_orig": mse["orig"]}
        for k, key in (("float", "float_vs_orig"), ("int8", "vs_orig")):
            dl = {r["pid"]: r[key]["linf_test"] - r[key]["linf_ref"] for r in sub}
            res[k] = {"pooled_mse": mse[k], "d_mse": mse[k] - mse["orig"], "d_linf_per_profile": dl,
                      "worst_d_linf": max(dl.values()), "worst_abs_d_linf": max(abs(v) for v in dl.values()),
                      "pass": bool(mse[k] - mse["orig"] <= mse_tol and max(dl.values()) <= linf_tol)}
        out[init] = res
    return out


def attribution(fp32: Path, int8: Path, ref, data: Data, preds: dict) -> list[dict]:
    rows = []
    for outs in (("P",), ("g",), ("rho",), ("mu",), ("P", "g")):
        for pid in (20, 53):
            inp = data.inp(pid)
            r = se.replay_profile(se.mixed_step_fn(fp32, int8, outs), ref, inp.phi, inp.temps, "oracle", inp.y[0])
            dy = r.records["y"][:, 0] - preds[f"{pid}_oracle_float"][:, 0].astype(np.float64)
            rows.append({"int8_outputs": list(outs), "pid": pid, "max_abs_diff": float(np.abs(dy).max()),
                         "mean_diff": float(dy.mean())})
    return rows


# ------------------------------------------------------------------------------------------------
# stage: package
# ------------------------------------------------------------------------------------------------
def stage_package(tags: list[str]) -> dict:
    PKG.mkdir(parents=True, exist_ok=True)
    res: dict[str, Any] = {"step7b_gate_summary": {}, "tags": {}}
    old = jload(STEP7B / "gate.json")
    for v in ("int8_full_int8_minmax", "int8_head_float_minmax"):
        res["step7b_gate_summary"][v] = old["summary"][v]
    files = []
    for tag in tags:
        d = OUT / tag
        entry = {}
        for s in ("train", "export", "gate"):
            if (d / f"{s}.json").exists():
                j = jload(d / f"{s}.json")
                if s == "train":
                    j = {k: v for k, v in j.items() if k != "history"} | {
                        "history": [{k: h.get(k) for k in ("epoch", "lr", "train_loss", "val_score", "is_best",
                                                            "epoch_time_s")} for h in j["history"]]}
                if s == "gate":
                    j = {k: v for k, v in j.items() if k != "rows"} | {"rows": [
                        {"pid": r["pid"], "init": r["init"], **{k: {kk: r[k][kk] for kk in (
                            "linf_ref", "linf_test", "d_linf", "max_abs_diff", "mean_abs_diff", "trend_k",
                            "mean_first_h", "mean_last_h", "pass")} for k in ("own", "vs_orig", "float_vs_orig")}}
                        for r in j["rows"]]}
                entry[s] = j
        res["tags"][tag] = entry
        if parse_tag(tag)[1] != "ptq":
            for f in sorted(d.glob("sfan_v3d_s0_qat_*.onnx")):
                if f.name.endswith("_fp32_pre.onnx") or f.name.endswith("_opset13.onnx"):
                    continue
                shutil.copyfile(f, PKG / f.name)
                files.append(PKG / f.name)
            for f in sorted(d.glob("*_qdq_table.txt")):
                shutil.copyfile(f, PKG / f.name)
                files.append(PKG / f.name)
    res["files"] = {str(f.relative_to(REPO_ROOT)): f.stat().st_size for f in files}
    jdump(res, PKG / "step7c_results.json")
    total = sum(f.stat().st_size for f in PKG.glob("*"))
    log(f"package: {len(files) + 1} files, {total / 1e6:.2f} MB in {PKG.relative_to(REPO_ROOT)}")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tags", nargs="+", default=list(DEFAULT_TAGS))
    ap.add_argument("--stages", nargs="+", default=["train", "export", "gate", "package"],
                    choices=["train", "export", "gate", "package"])
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--lr-q", type=float, default=1e-3,
                    help="Adam lr of each learnable scale relative to its initial value (tags *_learn)")
    ap.add_argument("--ema", type=float, default=0.99)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--act-bits", type=int, default=8, choices=sorted(qat.ACT_QRANGE),
                    help="activation bit width of the fake quantisation (8 = step 7c; 16 = the a16w8 build, plan "
                         "§37.1 e: train / export only)")
    args = ap.parse_args()
    if args.act_bits != 8:
        for tag in args.tags:
            run_name(tag, args.act_bits)
        if "gate" in args.stages or "package" in args.stages:
            sys.exit("--act-bits 16: stages train / export only; the gate of the a16w8 QAT build is read once by "
                     "scripts/17_quant_ladder.py gate --append-build qat-a16w8, and the 7c package is not touched")
    torch.set_num_threads(args.threads)
    data = Data()
    for tag in args.tags:
        parse_tag(tag)
        if "train" in args.stages and not tag.endswith("_ptq"):
            stage_train(tag, data, args)
        if "export" in args.stages:
            stage_export(tag, data, args.act_bits)
        if "gate" in args.stages:
            stage_gate(tag, data)
    if "package" in args.stages:
        all_tags = [p.name for p in sorted(OUT.glob("*")) if (p / "gate.json").exists() and _is_7c_tag(p.name)]
        stage_package(all_tags)


def _is_7c_tag(name: str) -> bool:
    """True for the step-7c (8-bit) tag folders; the 16-bit ``a16w8_*`` folders never enter the 7c package."""
    try:
        parse_tag(name)
    except ValueError:
        return False
    return True


if __name__ == "__main__":
    main()
