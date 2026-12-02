"""Quantisation-aware fine-tuning of the SFAN per-step cell (the specification "else QAT", §22; step 7c).

The int8 gate of step 7b failed for every post-training scope (``reports/step7b_export.md`` §7-§9). This module
adds ``torch.ao`` fake quantisation to a *trained* SFAN without touching ``thermal.models.sfan``:

* :class:`QATStepNet` replaces ``model.net`` (an ``SFANStepNet`` subclass that shares the trained ``loss`` /
  ``sched`` / ``head`` parameters): ``net.loss`` and ``net.sched`` become :class:`FQLossNet` / :class:`FQSchedule`
  and ``head_outputs`` is overridden, so ``SFAN.forward_profiles`` (the chunked parallel scan used for training
  and evaluation) runs the fake-quantised cell while the recurrent state update, the poles, the Foster spine and
  the anchored copper channel P_1 = phi[i_s2] stay in float -- exactly the deployed split (NPU cell int8, M55 in
  float). No step loop / TBPTT is needed.
* Fake-quant points = the per-tensor Q/DQ pairs of the step-7b int8 files (:data:`ACT_TENSORS`, 16 for
  ``full_int8``, 7 for ``head_float``), per-tensor affine int8 with the step-7b (scale, zero-point) as fixed
  observers (``FixedQParamsFakeQuantize``; or ``_LearnableFakeQuantize`` with a learnable scale and the zero-point
  fixed). Weights: per-channel symmetric int8 (:class:`WeightFakeQuant`) recomputed from the current weights at
  every call with ORT's rule scale_c = max|W_c| / 127 (torch.ao's symmetric observer over (-128, 127) would give
  /127.5, a silent 0.4 % mismatch with the exported file); the fake quantisation itself runs with (-128, 127) so
  the classic ONNX exporter accepts it (-128 is unreachable). Biases get ORT's int32 quantisation (scale
  s_in * s_w,c) as a straight-through fake quantisation (:func:`bias_q`): without it, ~1.5 % of real rows flip
  one intermediate rounding (bias error ~1e-3 LSB) and the outputs differ from the ORT file by 2-3 LSB there.
* Scope ``head_float`` (plan A-int8-hybrid) mirrors the step-7b file: phi is quantised for every consumer (the
  float head reads the dequantised phi too), the state tokens and the whole correction head stay float.

Export (route used by the gate): :func:`plain_state_dict` / :func:`strip_qat` give an ordinary SFAN with the
fine-tuned weights (``model.pt`` format of the runs, so ``sfan_export.load_sfan`` / ``m55_constants`` work), which
is exported in float and quantised with ``quantize_qdq_int8`` + ``TensorQuantOverrides`` that pin every activation
to the training (scale, zero-point) (:func:`qparam_overrides`): the int8 file then computes the fake-quant cell up to
float rounding order. :class:`QATExportCell` is the direct classic-exporter form (fake_quantize -> Q/DQ pairs) used
to cross-check that route.

16-bit activations (step 17): ``act_bits=16`` fake-quantises every activation point on the int16 grid
(-32768 ... 32767, asymmetric, the (scale, zero-point) of the step-7b ``a16_full_minmax`` file) while the weights stay
per-channel symmetric int8 and the biases int32 -- the ``a16w8`` recipe of ``quantize.quantize_qdq_a16``. The
default ``act_bits=8`` is the step-7c path, unchanged.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import onnx
import torch
import torch.nn.functional as Fn
from torch import Tensor, nn
from torch.ao.quantization import (
    FakeQuantize,
    FakeQuantizeBase,
    FixedQParamsFakeQuantize,
    FixedQParamsObserver,
    MovingAverageMinMaxObserver,
    MovingAveragePerChannelMinMaxObserver,
)
from torch.ao.quantization._learnable_fake_quantize import _LearnableFakeQuantize

from thermal.models.sfan import SFAN, DenseReadout, LossNet, MaskedLinear, ScheduleNet, SFANStepNet

QMIN, QMAX = -128, 127                      # int8 activations (asymmetric, per tensor)
WQ = 127                                    # symmetric weights: [-127, 127], scale = max|W| / 127 (ORT)
#: activation bit width -> (qmin, qmax, torch dtype of the observer, numpy zero-point dtype of the ORT override)
ACT_QRANGE: dict[int, tuple[int, int, torch.dtype, type]] = {
    8: (QMIN, QMAX, torch.qint8, np.int8),
    16: (-32768, 32767, torch.int16, np.int16),
}


def act_qrange(bits: int) -> tuple[int, int]:
    """(qmin, qmax) of the per-tensor activation grid of ``bits`` (8: int8, 16: int16)."""
    if bits not in ACT_QRANGE:
        raise ValueError(f"act_bits must be one of {sorted(ACT_QRANGE)}, got {bits!r}")
    return ACT_QRANGE[bits][0], ACT_QRANGE[bits][1]

#: fake-quant point -> tensor name of the step-7b preprocessed graph (the input of its QuantizeLinear; graph outputs
#: P / g / rho / mu are renamed ``<name>_QuantizeLinear_Input`` by ORT).
ACT_TENSORS: dict[str, str] = {
    "phi": "phi",
    "state_tokens": "state_tokens",
    "loss_fc1": "/loss/fc1/Gemm_output_0",
    "loss_tanh": "/loss/Tanh_output_0",
    "loss_fc2": "/loss/fc2/Gemm_output_0",
    "P": "P",
    "sched_lin": "/sched/lin/Gemm_output_0",
    "g": "g",
    "head_fc_phi": "/head/fc_phi/Gemm_output_0",
    "head_fc_tok": "/head/fc_tok/Gemm_output_0",
    "head_add": "/head/Add_output_0",
    "head_tanh": "/head/Tanh_output_0",
    "head_out_rho": "/head/out_rho/Gemm_output_0",
    "rho": "rho",
    "head_out_mu": "/head/out_mu/Gemm_output_0",
    "mu": "mu",
}
STATIC_KEYS: tuple[str, ...] = ("phi", "loss_fc1", "loss_tanh", "loss_fc2", "P", "sched_lin", "g")
HEAD_KEYS: tuple[str, ...] = ("state_tokens", "head_fc_phi", "head_fc_tok", "head_add", "head_tanh", "head_out_rho",
                              "rho", "head_out_mu", "mu")
#: Fake-quant points per scope (same names as ``sfan_export.SCOPES``; ``hybrid`` = readout-only float is not used).
SCOPE_KEYS: dict[str, tuple[str, ...]] = {"full_int8": STATIC_KEYS + HEAD_KEYS, "head_float": STATIC_KEYS}
FQ_PREFIX = "fq_"                           # every fake-quant submodule name starts with this (state-dict filter)


# ------------------------------------------------------------------------------------------------
# quantisation parameters of the step-7b files
# ------------------------------------------------------------------------------------------------
def read_act_qparams(int8_onnx: str | Path | onnx.ModelProto) -> dict[str, tuple[float, int]]:
    """Per-tensor activation (scale, zero-point) of a QDQ file keyed by the *original* tensor name (ORT's
    ``<name>_QuantizeLinear_Input`` renaming of graph outputs undone); per-channel (weight) Q nodes are skipped."""
    from onnx import numpy_helper

    m = onnx.load(str(int8_onnx)) if not isinstance(int8_onnx, onnx.ModelProto) else int8_onnx
    inits = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
    out: dict[str, tuple[float, int]] = {}
    for n in m.graph.node:
        if n.op_type != "QuantizeLinear":
            continue
        s = inits.get(n.input[1])
        z = inits.get(n.input[2]) if len(n.input) > 2 and n.input[2] else None
        if s is None or s.size != 1 or n.input[0] in inits:
            continue
        name = n.input[0]
        if name.endswith("_QuantizeLinear_Input"):
            name = name[: -len("_QuantizeLinear_Input")]
        out[name] = (float(np.float32(s.reshape(()))), int(z.reshape(())) if z is not None else 0)
    return out


def scope_qparams(int8_onnx: str | Path, scope: str) -> dict[str, tuple[float, int]]:
    """(scale, zero-point) per fake-quant point of ``scope`` from a step-7b int8 file of that scope (or of
    ``full_int8``, which carries every point; the shared tensors have identical parameters in both files)."""
    q = read_act_qparams(int8_onnx)
    missing = [k for k in SCOPE_KEYS[scope] if ACT_TENSORS[k] not in q]
    if missing:
        raise KeyError(f"{int8_onnx}: no per-tensor Q/DQ for {missing}")
    return {k: q[ACT_TENSORS[k]] for k in SCOPE_KEYS[scope]}


# ------------------------------------------------------------------------------------------------
# fake-quant modules
# ------------------------------------------------------------------------------------------------
class WeightFakeQuant(FakeQuantize):
    """Per-channel (axis 0 = Gemm output channel) symmetric int8 weight fake quantisation, scale recomputed from
    the current weight at every call: scale_c = max(max|W_c| / 127, eps), zero-point 0 (ORT ``WeightSymmetric``).
    The fake quantisation is applied with the range (-128, 127) (ONNX-exportable; -128 never occurs)."""

    def __init__(self, ch_axis: int = 0) -> None:
        super().__init__(observer=MovingAveragePerChannelMinMaxObserver, quant_min=-WQ, quant_max=WQ,
                         dtype=torch.qint8, qscheme=torch.per_channel_symmetric, ch_axis=ch_axis,
                         averaging_constant=1.0)

    def forward(self, X: Tensor) -> Tensor:
        if self.observer_enabled[0] == 1:
            self.activation_post_process(X.detach())
            scale, zp = self.calculate_qparams()
            scale, zp = scale.to(self.scale.device), zp.to(self.zero_point.device)
            if self.scale.shape != scale.shape:
                self.scale.resize_(scale.shape)
                self.zero_point.resize_(zp.shape)
            self.scale.copy_(scale)
            self.zero_point.copy_(zp)
        if self.fake_quant_enabled[0] == 1:
            X = torch.fake_quantize_per_channel_affine(X, self.scale, self.zero_point.to(torch.int32), self.ch_axis,
                                                       QMIN, QMAX)
        return X


class _DivFakeQuantFn(torch.autograd.Function):
    """q = clamp(round(x / s) + z, qmin, qmax), y = (q - z) * s, with the straight-through gradient masked outside
    [qmin, qmax] (the gradient of ``torch.fake_quantize_per_tensor_affine``). The quotient is a float32 division,
    as onnxruntime's QuantizeLinear (MLAS divides; torch's fake-quant op multiplies by 1 / s, which rounds
    differently on ~0.01-0.05 % of int16 elements)."""

    @staticmethod
    def forward(ctx, x: Tensor, scale: Tensor, zero_point: Tensor, qmin: int, qmax: int) -> Tensor:
        q = torch.round(x / scale) + zero_point
        mask = (q >= qmin) & (q <= qmax)
        ctx.save_for_backward(mask)
        return (q.clamp(qmin, qmax) - zero_point) * scale

    @staticmethod
    def backward(ctx, grad: Tensor):
        (mask,) = ctx.saved_tensors
        return grad * mask, None, None, None, None


class DivFixedQParamsFakeQuantize(FixedQParamsFakeQuantize):
    """``FixedQParamsFakeQuantize`` whose quantiser divides by the scale (:class:`_DivFakeQuantFn`), i.e. onnxruntime's
    QuantizeLinear rounding; used for the 16-bit activation points, where the int16 grid is fine enough for the
    reciprocal multiplication of torch's op to flip a rounding now and then. Same buffers, same switches."""

    def forward(self, X: Tensor) -> Tensor:
        if self.fake_quant_enabled[0] == 1:
            X = _DivFakeQuantFn.apply(X, self.scale.to(X.dtype), self.zero_point.to(X.dtype), self.quant_min,
                                      self.quant_max)
        return X


def act_fake_quant(scale: float, zero_point: int, learnable: bool = False, bits: int = 8) -> FakeQuantizeBase:
    """Per-tensor affine activation fake quantisation (int8 by default; ``bits=16``: the int16 grid) with the given
    (scale, zero-point): fixed (``FixedQParamsFakeQuantize``; at 16 bits :class:`DivFixedQParamsFakeQuantize`, the
    same module with onnxruntime's division) or with a learnable scale (``_LearnableFakeQuantize``, LSQ gradient
    scaling, zero-point fixed, observer off; torch's reciprocal multiplication at either width)."""
    qmin, qmax = act_qrange(bits)
    dtype = ACT_QRANGE[bits][2]
    if not qmin <= int(zero_point) <= qmax:
        raise ValueError(f"zero point {zero_point} outside the {bits}-bit grid [{qmin}, {qmax}]")
    if not learnable:
        cls = FixedQParamsFakeQuantize if bits == 8 else DivFixedQParamsFakeQuantize
        return cls(observer=FixedQParamsObserver.with_args(
            scale=float(scale), zero_point=int(zero_point), dtype=dtype, quant_min=qmin, quant_max=qmax))
    fq = _LearnableFakeQuantize(observer=MovingAverageMinMaxObserver, quant_min=qmin, quant_max=qmax,
                                scale=float(scale), zero_point=float(zero_point), use_grad_scaling=True,
                                dtype=dtype, qscheme=torch.per_tensor_affine)
    fq.toggle_observer_update(False)
    fq.toggle_qparam_learning(True)
    fq.zero_point.requires_grad_(False)
    return fq


def fq_qparams(fq: FakeQuantizeBase) -> tuple[float, int]:
    """(scale, zero-point) a per-tensor activation fake-quant module currently applies (float32 scale)."""
    s = float(np.float32(fq.scale.detach().reshape(-1)[0].item()))
    z = fq.zero_point.detach().reshape(-1)[0].item()
    return s, int(round(float(z)))


def _identity() -> nn.Module:
    return nn.Identity()


def _enabled(fq: nn.Module) -> bool:
    return isinstance(fq, FakeQuantizeBase) and bool(fq.fake_quant_enabled[0] == 1)


def bias_q(bias: Tensor, act_fq: nn.Module, w_fq: nn.Module) -> Tensor:
    """ORT's int32 bias quantisation (scale s_in * s_w,c, zero-point 0, round half to even) as a straight-through
    fake quantisation; the bias stays float when its input or weight is not fake-quantised.

    With 16-bit activations (``act_fq.quant_max > 127``) the int32 bias values reach ~1e7, beyond float32's integer
    resolution, so the division and rounding are done in float64 and clipped to int32 exactly as onnxruntime's
    ``quantize_bias_static_impl`` (float32 scale product, float64 quotient); the 8-bit path is the step-7c one,
    unchanged."""
    if bias is None or not (_enabled(act_fq) and _enabled(w_fq)):
        return bias
    s = (act_fq.scale.detach().reshape(-1)[:1] * w_fq.scale.detach()).to(bias.dtype)
    if int(getattr(act_fq, "quant_max", QMAX)) > QMAX:
        q = torch.round(bias.detach().double() / s.double()).clamp(-2.0 ** 31, 2.0 ** 31 - 1)
        return bias + (q.to(bias.dtype) * s - bias).detach()
    return bias + (torch.round(bias / s) * s - bias).detach()


class _ActSet(nn.Module):
    """Activation fake-quant modules of one scope (Identity for the float points)."""

    def __init__(self, qparams: Mapping[str, tuple[float, int]], keys: Iterable[str], learnable: bool,
                 bits: int = 8) -> None:
        super().__init__()
        keys = set(keys)
        for k in ACT_TENSORS:
            setattr(self, FQ_PREFIX + k, act_fake_quant(*qparams[k], learnable, bits) if k in keys else _identity())

    def __getitem__(self, k: str) -> nn.Module:
        return getattr(self, FQ_PREFIX + k)


class FQLossNet(nn.Module):
    """Fake-quantised ``LossNet`` (shares ``fc1`` / ``fc2``; state-dict keys of the base plus ``fq_*`` buffers)."""

    def __init__(self, loss: LossNet, acts: _ActSet) -> None:
        super().__init__()
        self.n_out = loss.n_out
        self.fc1, self.fc2 = loss.fc1, loss.fc2
        self.fq_acts = acts                                   # shared with FQSchedule / QATStepNet
        self.fq_w1, self.fq_w2 = WeightFakeQuant(), WeightFakeQuant()

    def forward(self, x: Tensor) -> Tensor:
        a = self.fq_acts
        x = a["phi"](x)
        w1 = self.fq_w1(self.fc1.weight)
        h = a["loss_tanh"](torch.tanh(a["loss_fc1"](Fn.linear(x, w1, bias_q(self.fc1.bias, a["phi"], self.fq_w1)))))
        w2 = self.fq_w2(self.fc2.weight)
        z = a["loss_fc2"](Fn.linear(h, w2, bias_q(self.fc2.bias, a["loss_tanh"], self.fq_w2)))
        return a["P"](torch.sigmoid(z))


class FQSchedule(nn.Module):
    """Fake-quantised ``ScheduleNet``: g = fq(tanh(fq(phi_q (W * M)_q^T + d))) (the ONNX constant is W * M)."""

    def __init__(self, sched: ScheduleNet, acts: _ActSet) -> None:
        super().__init__()
        self.lin: MaskedLinear = sched.lin
        self.fq_acts = acts
        self.fq_w = WeightFakeQuant()

    def forward(self, phi: Tensor) -> Tensor:
        a = self.fq_acts
        w = self.fq_w(self.lin.weight * self.lin.mask)
        z = Fn.linear(a["phi"](phi), w, bias_q(self.lin.bias, a["phi"], self.fq_w))
        return a["g"](torch.tanh(a["sched_lin"](z)))


class QATStepNet(SFANStepNet):
    """``SFANStepNet`` with fake quantisation at the Q/DQ points of ``scope`` (module docstring).

    Shares the trained parameters of ``net`` (``loss.fc*``, ``sched.lin``, ``head.*`` keep their state-dict keys);
    every fake-quant submodule is named ``fq_*``. Dense readout (sfan_v3d) only. ``act_bits``: 8 (step 7c) or 16
    (the activation points on the int16 grid); the weights are int8 either way.
    """

    def __init__(self, net: SFANStepNet, qparams: Mapping[str, tuple[float, int]], scope: str = "full_int8",
                 learnable: bool = False, act_bits: int = 8) -> None:
        nn.Module.__init__(self)
        cfg = net.cfg
        if scope not in SCOPE_KEYS:
            raise ValueError(f"unknown scope {scope!r} (one of {sorted(SCOPE_KEYS)})")
        if not (cfg.hammerstein and cfg.schedule and net.head is not None and isinstance(net.head, DenseReadout)
                and cfg.n_learned > 0):
            raise ValueError("QATStepNet covers the sfan_v3d family (Hammerstein, schedule, dense readout)")
        self.cfg = cfg
        self.scope = scope
        self.learnable = bool(learnable)
        act_qrange(act_bits)
        self.act_bits = int(act_bits)
        acts = _ActSet(qparams, SCOPE_KEYS[scope], learnable, self.act_bits)
        self.loss = FQLossNet(net.loss, acts)
        self.sched = FQSchedule(net.sched, acts)
        self.head: DenseReadout = net.head
        self.fq_acts = acts
        int8_head = scope == "full_int8"
        self.fq_w_fc_phi = WeightFakeQuant() if int8_head else _identity()
        self.fq_w_fc_tok = WeightFakeQuant() if int8_head else _identity()
        self.fq_w_out = WeightFakeQuant() if int8_head else _identity()

    def head_outputs(self, phi: Tensor, tokens: Tensor, return_attn: bool = False):
        """(rho, mu[, None]) of the fake-quantised dense head for any leading shape (``SFANStepNet`` contract)."""
        a, h_ = self.fq_acts, self.head
        lead = phi.shape[:-1]
        p = a["phi"](phi.reshape(-1, phi.shape[-1]))
        t = a["state_tokens"](tokens.reshape(-1, tokens.shape[-1]))
        wp = self.fq_w_fc_phi(h_.fc_phi.weight)
        u = a["head_fc_phi"](Fn.linear(p, wp, bias_q(h_.fc_phi.bias, a["phi"], self.fq_w_fc_phi)))
        v = a["head_fc_tok"](Fn.linear(t, self.fq_w_fc_tok(h_.fc_tok.weight)))     # zero bias in the export
        h = a["head_tanh"](torch.tanh(a["head_add"](u + v)))
        n_q = len(self.cfg.query_names)
        W = self.fq_w_out(h_.out.weight)
        b = bias_q(h_.out.bias, a["head_tanh"], self.fq_w_out)
        rho = a["rho"](torch.tanh(a["head_out_rho"](Fn.linear(h, W[:n_q], b[:n_q]))))
        rho = rho.reshape(lead + (n_q,))
        mu = None
        if self.cfg.margin_head:
            mu = a["mu"](torch.sigmoid(a["head_out_mu"](Fn.linear(h, W[n_q:n_q + 1], b[n_q:n_q + 1]))))
            mu = mu.reshape(lead + (1,))
        return (rho, mu, None) if return_attn else (rho, mu)


# ------------------------------------------------------------------------------------------------
# model-level helpers
# ------------------------------------------------------------------------------------------------
def qat_model(model: SFAN, qparams: Mapping[str, tuple[float, int]], scope: str = "full_int8",
              learnable: bool = False, act_bits: int = 8) -> SFAN:
    """Deep copy of a trained ``SFAN`` whose ``net`` is a :class:`QATStepNet` (fake quantisation enabled;
    ``act_bits`` 8 or 16 for the activation points)."""
    m = copy.deepcopy(model)
    m.net = QATStepNet(m.net, qparams, scope, learnable, act_bits)
    init_weight_observers(m)
    return m


@torch.no_grad()
def init_weight_observers(model: SFAN) -> None:
    """One dummy call of the cell so every weight fake-quant module has its per-channel buffers sized (the EMA
    shadow copies buffers in place and needs equal shapes)."""
    cfg = model.cfg
    p = next(model.parameters())
    model.net(torch.zeros(1, cfg.n_phi, dtype=p.dtype), torch.zeros(1, cfg.K * cfg.token_dim, dtype=p.dtype))


def fake_quant_modules(model: nn.Module) -> list[FakeQuantizeBase]:
    """Every fake-quant module (activations and weights), deduplicated."""
    seen, out = set(), []
    for mod in model.modules():
        if isinstance(mod, FakeQuantizeBase) and id(mod) not in seen:
            seen.add(id(mod))
            out.append(mod)
    return out


def set_fake_quant(model: nn.Module, enabled: bool) -> nn.Module:
    """Switch fake quantisation on / off (off = the float function of the same weights)."""
    for fq in fake_quant_modules(model):
        if enabled:
            fq.enable_fake_quant()
        else:
            fq.disable_fake_quant()
    return model


def is_fq_key(key: str) -> bool:
    """True for state-dict entries of fake-quant modules."""
    return any(part.startswith(FQ_PREFIX) for part in key.split("."))


def plain_state_dict(model: nn.Module) -> dict[str, Tensor]:
    """State dict of the underlying plain SFAN (fake-quant buffers / parameters dropped)."""
    return {k: v.detach().clone() for k, v in model.state_dict().items() if not is_fq_key(k)}


def strip_qat(model: SFAN) -> SFAN:
    """Plain ``SFAN`` (eval, float32) with the weights of a QAT model (strict state-dict load)."""
    plain = SFAN(model.cfg)
    plain.load_state_dict(plain_state_dict(model), strict=True)
    return plain.eval()


def current_qparams(model: SFAN) -> dict[str, tuple[float, int]]:
    """(scale, zero-point) of every fake-quantised activation of a QAT model (learned or fixed)."""
    net = model.net
    if not isinstance(net, QATStepNet):
        raise TypeError("not a QAT model")
    return {k: fq_qparams(net.fq_acts[k]) for k in SCOPE_KEYS[net.scope]}


def qparam_overrides(qparams: Mapping[str, tuple[float, int]], act_bits: int = 8) -> dict[str, list[dict]]:
    """ORT ``TensorQuantOverrides`` pinning every fake-quant point to its (scale, zero-point); the zero point has
    the activation type's dtype (int8, or int16 for ``act_bits=16``)."""
    act_qrange(act_bits)
    zdt = ACT_QRANGE[act_bits][3]
    return {ACT_TENSORS[k]: [{"scale": np.array(s, dtype=np.float32), "zero_point": np.array(z, dtype=zdt)}]
            for k, (s, z) in qparams.items()}


def act_zero_point_bits(qdq_onnx: str | Path | onnx.ModelProto) -> set[int]:
    """Bit widths (8 / 16) of the per-tensor activation QuantizeLinear zero points of a QDQ file (a file whose
    activation points are all int16 gives {16})."""
    from onnx import numpy_helper

    m = onnx.load(str(qdq_onnx)) if not isinstance(qdq_onnx, onnx.ModelProto) else qdq_onnx
    inits = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
    out = set()
    for n in m.graph.node:
        if n.op_type != "QuantizeLinear" or n.input[0] in inits or len(n.input) < 3 or n.input[2] not in inits:
            continue
        z = inits[n.input[2]]
        if z.size == 1:
            out.add(8 * z.dtype.itemsize)
    return out


def quantize_a16_pinned(fp32_pre: str | Path, calib_samples: Mapping[str, np.ndarray], out_path: str | Path,
                        qparams: Mapping[str, tuple[float, int]], weights: str = "a16w8", *, check: bool = True):
    """The ``quantize.quantize_qdq_a16`` build (same ``quantize_static`` call: QDQ, QInt16 activations, the
    ``A16_BUILDS[weights]`` weight type and per-channel flag, MinMax, ``BASE_EXTRA_OPTIONS``, ORT op list + Tanh, no
    preprocessing of ``fp32_pre``) with every activation point pinned to ``qparams`` by ``TensorQuantOverrides``
    {scale float32, zero_point int16} (:func:`qparam_overrides`, ``act_bits=16``).

    ``quantize_qdq_a16`` itself casts every override value to ``np.float32`` (fine for its ``rmin`` / ``rmax`` input
    overrides), which onnxruntime rejects for a ``zero_point``; this is the same call with the overrides passed as
    typed arrays, followed by the same read-only checks. Pinned to the step-7b ``a16_full_minmax`` parameters on the
    base weights it reproduces that file byte for byte (``tests/test_step17_qat_a16.py``)."""
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static

    from thermal.export.onnx_utils import TARGET_OPSET, assert_standard_onnx, check_model, io_spec, load, op_histogram
    from thermal.export.quantize import (A16_BUILDS, A16_ZP_DTYPES, BASE_EXTRA_OPTIONS, QuantizeResult,
                                         SampleReader, _check_samples, default_op_types_to_quantize,
                                         degenerate_scales, qdq_table)

    if weights not in A16_BUILDS:
        raise ValueError(f"weights must be one of {sorted(A16_BUILDS)}, got {weights!r}")
    wtype, per_channel = A16_BUILDS[weights]
    fp32_pre, out_path = Path(fp32_pre), Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    src = load(fp32_pre)
    _check_samples(src, calib_samples)
    ov = qparam_overrides(qparams, act_bits=16)
    tensors = {t for n in src.graph.node for t in list(n.input) + list(n.output)} | {i.name for i in src.graph.input}
    unknown = [t for t in ov if t not in tensors]
    if unknown:
        raise ValueError(f"TensorQuantOverrides for unknown tensors: {unknown}")
    op_types = default_op_types_to_quantize(("Tanh",))
    names = [i["name"] for i in io_spec(src)[0]]
    quantize_static(str(fp32_pre), str(out_path), SampleReader({k: calib_samples[k] for k in names}),
                    quant_format=QuantFormat.QDQ, activation_type=QuantType.QInt16, weight_type=wtype,
                    op_types_to_quantize=op_types, per_channel=per_channel, reduce_range=False,
                    calibrate_method=CalibrationMethod.MinMax, nodes_to_exclude=[],
                    extra_options={**BASE_EXTRA_OPTIONS, "TensorQuantOverrides": ov})
    m = load(out_path)
    check_model(m)
    assert_standard_onnx(m, src.opset_import[0].version if src.opset_import else TARGET_OPSET, m.ir_version)
    rows = qdq_table(m, zp_dtypes=A16_ZP_DTYPES)
    want = {"weight": "int8" if wtype == QuantType.QInt8 else "int16", "activation": "int16", "bias": "int32"}
    problems = [f"{r['node']}: {r['status']}" for r in rows if r["status"] != "ok"]
    problems += [f"{r['node']}: {r['role']} zero-point dtype {r['zero_point_dtype']} != {want[r['role']]}"
                 for r in rows if r["role"] in want and r["zero_point_dtype"] not in (None, want[r["role"]])]
    settings = {"format": "QDQ", "build": weights, "activation_type": "QInt16",
                "weight_type": "QInt8" if wtype == QuantType.QInt8 else "QInt16", "per_channel": per_channel,
                "reduce_range": False, "calibrate": "minmax", "extra_options": dict(BASE_EXTRA_OPTIONS),
                "tensor_quant_overrides": sorted(ov), "pinned": "scale + zero_point (int16) on every activation",
                "op_types_to_quantize": op_types, "extra_op_types": ["Tanh"],
                "n_calib": int(len(calib_samples[names[0]]))}
    res = QuantizeResult(out_path, fp32_pre, None, settings, [], op_histogram(m), rows, problems, degenerate_scales(m))
    if check and problems:
        raise AssertionError("Q/DQ check of the pinned 16-bit build failed:\n" + "\n".join(problems))
    return res


def save_qat_checkpoint(model: SFAN, path: str | Path, extra: Mapping[str, Any] | None = None) -> Path:
    """``model.pt`` in the run format ({state_dict (plain keys), arch, config}) + the QAT settings."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    net = model.net
    ck = {"state_dict": plain_state_dict(model), "arch": "sfan", "config": model.cfg.to_dict(),
          "qat": {"scope": net.scope, "learnable": net.learnable, "qparams": current_qparams(model),
                  "act_bits": getattr(net, "act_bits", 8), **(dict(extra) if extra else {})}}
    torch.save(ck, path)
    return path


# ------------------------------------------------------------------------------------------------
# direct classic-exporter form (fake_quantize -> QuantizeLinear / DequantizeLinear)
# ------------------------------------------------------------------------------------------------
class _ExportAct(nn.Module):
    """Per-tensor fake quantisation with python-scalar (scale, zero-point): exports as Q/DQ with 0-d parameters
    (the classic exporter's symbolic accepts 8-bit ranges only, so a 16-bit cell runs in torch but does not
    export by this route)."""

    def __init__(self, scale: float, zero_point: int, bits: int = 8) -> None:
        super().__init__()
        self.scale, self.zero_point = float(scale), int(zero_point)
        self.qmin, self.qmax = act_qrange(bits)

    def forward(self, x: Tensor) -> Tensor:
        return torch.fake_quantize_per_tensor_affine(x, self.scale, self.zero_point, self.qmin, self.qmax)


class _ExportWeight(nn.Module):
    """Per-channel symmetric fake quantisation of a constant weight (scale max|W_c| / 127, zero-point 0)."""

    def __init__(self, weight: Tensor) -> None:
        super().__init__()
        w = weight.detach().float()
        scale = torch.clamp(w.abs().amax(dim=1) / WQ, min=torch.finfo(torch.float32).eps)
        self.register_buffer("weight", w)
        self.register_buffer("scale", scale)
        self.register_buffer("zero_point", torch.zeros(w.shape[0], dtype=torch.int32))

    def forward(self) -> Tensor:
        return torch.fake_quantize_per_channel_affine(self.weight, self.scale, self.zero_point, 0, QMIN, QMAX)


class QATExportCell(nn.Module):
    """Batch-1 export cell of a QAT model with the fake quantisation in the graph (classic exporter -> Q/DQ pairs):
    same node scopes as ``SFANExportCell`` (``/loss/``, ``/sched/``, ``/head/``); outputs P, g, rho, mu."""

    def __init__(self, model: SFAN) -> None:
        super().__init__()
        net = model.net
        if not isinstance(net, QATStepNet):
            raise TypeError("QATExportCell needs a QAT model")
        qp = current_qparams(model)
        self.keys = set(qp)
        self.q = nn.ModuleDict({k: _ExportAct(*v, getattr(net, "act_bits", 8)) for k, v in qp.items()})
        int8_head = net.scope == "full_int8"
        self.int8_head = int8_head
        self.n_q = len(model.cfg.query_names)
        self.margin = model.cfg.margin_head
        L, S, H = net.loss, net.sched, net.head
        self.w1, self.w2 = _ExportWeight(L.fc1.weight), _ExportWeight(L.fc2.weight)
        self.b1, self.b2 = (nn.Parameter(L.fc1.bias.detach().clone(), requires_grad=False),
                            nn.Parameter(L.fc2.bias.detach().clone(), requires_grad=False))
        self.ws = _ExportWeight(S.lin.weight * S.lin.mask)
        self.bs = nn.Parameter(S.lin.bias.detach().clone(), requires_grad=False)
        wo = H.out.weight.detach()
        self.h_w = nn.ParameterDict({
            "fc_phi": nn.Parameter(H.fc_phi.weight.detach().clone(), requires_grad=False),
            "fc_tok": nn.Parameter(H.fc_tok.weight.detach().clone(), requires_grad=False),
            "out_rho": nn.Parameter(wo[:self.n_q].clone(), requires_grad=False),
            "out_mu": nn.Parameter(wo[self.n_q:self.n_q + 1].clone(), requires_grad=False)})
        bo = H.out.bias.detach()
        self.h_b = nn.ParameterDict({
            "fc_phi": nn.Parameter(H.fc_phi.bias.detach().clone(), requires_grad=False),
            "fc_tok": nn.Parameter(torch.zeros(H.fc_tok.weight.shape[0]), requires_grad=False),
            "out_rho": nn.Parameter(bo[:self.n_q].clone(), requires_grad=False),
            "out_mu": nn.Parameter(bo[self.n_q:self.n_q + 1].clone(), requires_grad=False)})
        if int8_head:
            self.hq = nn.ModuleDict({k: _ExportWeight(self.h_w[k]) for k in ("fc_phi", "fc_tok", "out_rho", "out_mu")})

    def _a(self, k: str, x: Tensor) -> Tensor:
        return self.q[k](x) if k in self.keys else x

    def _hw(self, k: str) -> Tensor:
        return self.hq[k]() if self.int8_head else self.h_w[k]

    def output_names(self) -> list[str]:
        return ["P", "g", "rho"] + (["mu"] if self.margin else [])

    def forward(self, phi: Tensor, state_tokens: Tensor):
        x = self._a("phi", phi)
        P = self._a("P", torch.sigmoid(self._a("loss_fc2", Fn.linear(
            self._a("loss_tanh", torch.tanh(self._a("loss_fc1", Fn.linear(x, self.w1(), self.b1)))), self.w2(), self.b2))))
        g = self._a("g", torch.tanh(self._a("sched_lin", Fn.linear(x, self.ws(), self.bs))))
        t = self._a("state_tokens", state_tokens)
        u = self._a("head_fc_phi", Fn.linear(x, self._hw("fc_phi"), self.h_b["fc_phi"]))
        v = self._a("head_fc_tok", Fn.linear(t, self._hw("fc_tok"), self.h_b["fc_tok"]))
        h = self._a("head_tanh", torch.tanh(self._a("head_add", u + v)))
        rho = self._a("rho", torch.tanh(self._a("head_out_rho", Fn.linear(h, self._hw("out_rho"), self.h_b["out_rho"]))))
        mu = None
        if self.margin:
            mu = self._a("mu", torch.sigmoid(self._a("head_out_mu", Fn.linear(h, self._hw("out_mu"),
                                                                                self.h_b["out_mu"]))))
        return P, g, rho, mu


#: export Gemm node -> the activation point that feeds it (for its int32 bias scale)
GEMM_INPUT_POINT: dict[str, str] = {"/loss/fc1/Gemm": "phi", "/loss/fc2/Gemm": "loss_tanh", "/sched/lin/Gemm": "phi",
                                    "/head/fc_phi/Gemm": "phi", "/head/fc_tok/Gemm": "state_tokens",
                                    "/head/out_rho/Gemm": "head_tanh", "/head/out_mu/Gemm": "head_tanh"}


@torch.no_grad()
def fake_quant_parameters(model: SFAN) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Export Gemm node name -> (weight [out, in], bias [out]) exactly as the fake-quant cell of a full-scope QAT
    model applies them (int8 weight grid, int32 bias rule of :func:`bias_q`), float32; compare with the
    dequantised constants of a quantised file (:func:`dequantized_gemm_parameters`)."""
    net = model.net
    if not isinstance(net, QATStepNet) or net.scope != "full_int8":
        raise TypeError("needs a full-scope QAT model")
    a, L, S, H = net.fq_acts, net.loss, net.sched, net.head
    n_q = len(model.cfg.query_names)
    out: dict[str, tuple[Tensor, Tensor]] = {
        "/loss/fc1/Gemm": (L.fq_w1(L.fc1.weight), bias_q(L.fc1.bias, a["phi"], L.fq_w1)),
        "/loss/fc2/Gemm": (L.fq_w2(L.fc2.weight), bias_q(L.fc2.bias, a["loss_tanh"], L.fq_w2)),
        "/sched/lin/Gemm": (S.fq_w(S.lin.weight * S.lin.mask), bias_q(S.lin.bias, a["phi"], S.fq_w)),
        "/head/fc_phi/Gemm": (net.fq_w_fc_phi(H.fc_phi.weight), bias_q(H.fc_phi.bias, a["phi"], net.fq_w_fc_phi)),
        "/head/fc_tok/Gemm": (net.fq_w_fc_tok(H.fc_tok.weight), torch.zeros(H.fc_tok.weight.shape[0])),
    }
    W = net.fq_w_out(H.out.weight)
    b = bias_q(H.out.bias, a["head_tanh"], net.fq_w_out)
    out["/head/out_rho/Gemm"] = (W[:n_q], b[:n_q])
    if model.cfg.margin_head:
        out["/head/out_mu/Gemm"] = (W[n_q:n_q + 1], b[n_q:n_q + 1])
    return {k: (w.float().numpy(), v.float().numpy()) for k, (w, v) in out.items()}


def dequantized_gemm_parameters(qdq_onnx: str | Path | onnx.ModelProto) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Gemm node name -> (weight [out, in], bias [out]) of a QDQ file, dequantised in float32 as onnxruntime's
    DequantizeLinear does ((q - z) * s, per channel on axis 0); a float constant is returned as is."""
    from onnx import numpy_helper

    m = onnx.load(str(qdq_onnx)) if not isinstance(qdq_onnx, onnx.ModelProto) else qdq_onnx
    inits = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
    prod = {o: n for n in m.graph.node for o in n.output}

    def const(name: str) -> np.ndarray:
        if name in inits:
            return inits[name].astype(np.float32)
        dq = prod[name]
        q, s = inits[dq.input[0]], inits[dq.input[1]].astype(np.float32)
        z = inits[dq.input[2]] if len(dq.input) > 2 and dq.input[2] in inits else np.zeros_like(q)
        if s.size > 1:
            axis = next((int(x.i) for x in dq.attribute if x.name == "axis"), 1) % q.ndim
            shape = [1] * q.ndim
            shape[axis] = s.size
            s, z = s.reshape(shape), z.reshape(shape)
        return ((q.astype(np.int64) - z.astype(np.int64)).astype(np.float32) * s).astype(np.float32)

    out = {}
    for n in m.graph.node:
        if n.op_type != "Gemm":
            continue
        w = const(n.input[1])
        if next((int(x.i) for x in n.attribute if x.name == "transB"), 0) == 0:
            w = w.T
        out[n.name] = (w, const(n.input[2]) if len(n.input) > 2 and n.input[2] else np.zeros(w.shape[0], np.float32))
    return out


def qdq_node_check(qdq_onnx: str | Path, samples: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """Where a QDQ file and the torch fake-quant cell can differ, measured on onnxruntime's own tensors (every
    intermediate exposed as an output, ``ORT_DISABLE_ALL``, batch 1 per sample):

    * ``quantizers``: per activation QuantizeLinear, the elements where ORT's output differs from
      clamp(round(x / s) + z) of ORT's own input x (0 = the fake-quant rounding of :class:`DivFixedQParamsFakeQuantize`
      is ORT's), and the same count for torch's reciprocal multiplication round(x * (1 / s));
    * ``float_ops``: per Gemm / Tanh / Sigmoid / Add, the max |torch op(ORT's inputs) - ORT's output| (float32: the
      accumulation order of the Gemm, the tanh / sigmoid approximations) and how many roundings of the following
      QuantizeLinear that difference flips.
    """
    from onnx import numpy_helper

    from thermal.export.onnx_utils import make_session, run_samples

    m = onnx.load(str(qdq_onnx))
    inits = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
    consts = {o for n in m.graph.node if n.op_type == "DequantizeLinear" and n.input[0] in inits for o in n.output}
    have = {o.name for o in m.graph.output}
    for n in m.graph.node:
        for o in n.output:
            if o not in have and o not in consts:
                m.graph.output.append(onnx.helper.make_empty_tensor_value_info(o))
                have.add(o)
    res = run_samples(make_session(m), samples)
    res.update({k: np.asarray(v) for k, v in samples.items()})
    first = run_samples(make_session(_with_outputs(qdq_onnx, sorted(consts))), {k: np.asarray(v)[:1]
                                                                             for k, v in samples.items()}) \
        if consts else {}
    res.update(first)
    qnodes = {n.input[0]: n for n in m.graph.node if n.op_type == "QuantizeLinear" and n.input[0] not in inits}

    def qparams(n):
        return np.float32(inits[n.input[1]].reshape(())), int(inits[n.input[2]].reshape(())), inits[n.input[2]].dtype

    quant = {}
    for x_name, n in qnodes.items():
        s, z, dt = qparams(n)
        lo, hi = np.iinfo(dt).min, np.iinfo(dt).max
        x = res[x_name].astype(np.float32)
        qo = res[n.output[0]].astype(np.int64)
        qd = np.clip(np.rint(x / s) + z, lo, hi).astype(np.int64)
        qm = np.clip(np.rint(x * (np.float32(1.0) / s)) + z, lo, hi).astype(np.int64)
        quant[n.name] = {"n": int(qo.size), "division_mismatches": int((qd != qo).sum()),
                         "reciprocal_multiply_mismatches": int((qm != qo).sum())}
    ops = {}
    for n in m.graph.node:
        if n.op_type not in ("Gemm", "Tanh", "Sigmoid", "Add"):
            continue
        xs = [torch.as_tensor(res[i].astype(np.float32)) for i in n.input if i]
        if n.op_type == "Gemm":
            w = xs[1] if next((int(x.i) for x in n.attribute if x.name == "transB"), 0) else xs[1].T
            yt = Fn.linear(xs[0], w, xs[2] if len(xs) > 2 else None)
        elif n.op_type == "Tanh":
            yt = torch.tanh(xs[0])
        elif n.op_type == "Sigmoid":
            yt = torch.sigmoid(xs[0])
        else:
            yt = xs[0] + xs[1]
        yt, yo = yt.numpy(), res[n.output[0]].astype(np.float32)
        q = qnodes.get(n.output[0])
        flips = None
        if q is not None:
            s, z, dt = qparams(q)
            lo, hi = np.iinfo(dt).min, np.iinfo(dt).max
            flips = int((np.clip(np.rint(yt / s) + z, lo, hi) != res[q.output[0]].astype(np.int64)).sum())
        ops[n.name] = {"max_abs_diff": float(np.abs(yt - yo).max()), "n_elements_differing": int((yt != yo).sum()),
                       "n": int(yo.size), "q_flips": flips}
    return {"n_rows": int(len(next(iter(samples.values())))), "quantizers": quant, "float_ops": ops}


def _with_outputs(path: str | Path, names: Iterable[str]) -> onnx.ModelProto:
    m = onnx.load(str(path))
    have = {o.name for o in m.graph.output}
    for nm in names:
        if nm not in have:
            m.graph.output.append(onnx.helper.make_empty_tensor_value_info(nm))
    return m


def torch_qat_cell_fn(model: SFAN):
    """Step function (float32, batch 1 numpy feeds -> outputs) of the fake-quantised cell of a QAT model, for
    ``sfan_export.replay_profile`` and the int8-vs-fake-quant check."""
    net = model.net
    net.eval()

    @torch.no_grad()
    def step(feeds: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        phi = torch.as_tensor(np.asarray(feeds["phi"], dtype=np.float32))
        tok = torch.as_tensor(np.asarray(feeds["state_tokens"], dtype=np.float32))
        P, g, rho, mu = net(phi, tok)
        out = {"P": P, "g": g, "rho": rho}
        if mu is not None:
            out["mu"] = mu
        return {k: v.numpy() for k, v in out.items()}

    return step


def fold_qdq_constants(model: onnx.ModelProto | str | Path) -> onnx.ModelProto:
    """Canonical QDQ form of a classic-exporter fake-quant graph (what ORT ``quantize_static`` writes):

    * ``Constant`` / ``Identity``-of-constant nodes become initializers (scales and zero-points as initializers);
    * every ``QuantizeLinear`` of a float weight initializer is evaluated offline (round half to even, int8) and its
      ``DequantizeLinear`` reads the int8 initializer (the exporter keeps float weight + Q, which the Q/DQ audit and
      the ST tool chain do not expect);
    * a float Gemm bias between a per-tensor activation DQ and a weight DQ gets ORT's int32 quantisation
      (scale s_in * s_w, zero-point 0) and its own ``DequantizeLinear`` (the fake-quant symbolic cannot export an
      int32 range).
    """
    from onnx import helper, numpy_helper

    m = onnx.load(str(model)) if not isinstance(model, onnx.ModelProto) else onnx.ModelProto.FromString(
        model.SerializeToString())
    g = m.graph
    inits = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    keep: list[onnx.NodeProto] = []
    for n in g.node:
        if n.op_type == "Constant" and n.attribute and n.attribute[0].name == "value":
            inits[n.output[0]] = numpy_helper.to_array(n.attribute[0].t)
        elif n.op_type == "Identity" and n.input[0] in inits:
            inits[n.output[0]] = inits[n.input[0]].copy()
        else:
            keep.append(n)
    prod = {o: n for n in keep for o in n.output}
    out_nodes: list[onnx.NodeProto] = []
    for n in keep:
        if n.op_type == "QuantizeLinear" and n.input[0] in inits and inits[n.input[0]].dtype == np.float32:
            w, s = inits[n.input[0]], inits[n.input[1]]
            z = inits[n.input[2]] if len(n.input) > 2 and n.input[2] else np.zeros((), np.int8)
            axis = next((a.i for a in n.attribute if a.name == "axis"), 1)
            shape = [1] * w.ndim
            if s.ndim == 1 and s.size > 1:
                shape[axis] = s.size
            q = np.clip(np.rint(w / s.reshape(shape)) + z.astype(np.int32).reshape(shape), -128, 127)
            inits[n.output[0]] = q.astype(np.int8)
            continue
        if n.op_type == "Gemm" and len(n.input) > 2 and n.input[2] in inits and inits[n.input[2]].dtype == np.float32:
            pa, pb = prod.get(n.input[0]), prod.get(n.input[1])
            if pa is not None and pb is not None and pa.op_type == pb.op_type == "DequantizeLinear":
                sa, sw = inits.get(pa.input[1]), inits.get(pb.input[1])
                if sa is not None and sw is not None and sa.size == 1:
                    b = inits[n.input[2]]
                    sb = (np.float32(sa.reshape(())) * sw.astype(np.float32).reshape(-1)).astype(np.float32)
                    sb = np.broadcast_to(sb, b.shape).astype(np.float32) if sb.size == 1 else sb
                    base = n.input[2]
                    inits[base + "_quantized"] = np.rint(b / sb).astype(np.int32)
                    inits[base + "_quantized_scale"] = sb
                    inits[base + "_quantized_zero_point"] = np.zeros(b.shape, np.int32)
                    out_nodes.append(helper.make_node(
                        "DequantizeLinear", [base + "_quantized", base + "_quantized_scale",
                                             base + "_quantized_zero_point"], [base + "_dq"],
                        name=base + "_DequantizeLinear", axis=0))
                    n.input[2] = base + "_dq"
        out_nodes.append(n)
    used = {i for n in out_nodes for i in n.input} | {o.name for o in g.output}
    del g.node[:]
    g.node.extend(out_nodes)
    del g.initializer[:]
    g.initializer.extend(numpy_helper.from_array(np.asarray(v), k) for k, v in inits.items() if k in used)
    onnx.checker.check_model(m, full_check=True)
    return m
