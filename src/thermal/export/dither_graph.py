"""Step 19 phase B: the emulation arm E6 of the dev bench realized as two int8 Gemm graphs per step,
the software that drives them (the M55 side) and a torch twin of the two graphs.

**Scope** ``head_float``: the loss net (fc1 -> tanh -> fc2 -> sigmoid = P) and the schedule (sched.lin -> tanh = g) are
matrix products on the accelerator; every nonlinearity, the hidden-layer requantisation with dither (the E6 point)
and the correction head (float, reading the float phi: E8) are software.

**Graph A** (input ``xa`` [1, 14 + 24] = [phi_d | d_A]): one QuantizeLinear with the PTQ phi (scale, zero point),
then per block (``/loss/fc1`` -> ``z_fc1`` [1, 16]; ``/sched/lin`` -> ``z_g`` [1, 8])::

    Gemm_hi(DQ(xa), DQ(W_hi), DQ(b))  ----------------------------------.
    Gemm_lo(DQ(xa), DQ(W_lo)) -> Q(lo range) -> DQ  -------------------- Add -> Q(PTQ pre-activation) -> DQ -> output

**Graph B** (input ``xb`` [1, 16 + 5] = [h_q | d_B]): QuantizeLinear with the PTQ ``/loss/Tanh_output_0`` (scale, zero
point), one block ``/loss/fc2`` -> ``z_P`` [1, 5].

*Two-term weights* (L5): ``W_hi`` = the PTQ file's per-channel int8 weights (scale s_hi = max|W_row| / 127, ORT's
rule; asserted equal to the file), ``R = W - s_hi W_hi`` and ``W_lo = round(R / s_lo)`` on the per-channel scale
s_lo = s_hi / 254, so |W_lo| <= 127 and the weight error |W - s_hi W_hi - s_lo W_lo| <= s_lo / 2 = s_hi / 508.
The int32 bias of the PTQ file (scale s_in s_hi) sits in Gemm_hi; Gemm_lo has none. The Gemm_hi output is not
quantised: it is added in float to the dequantised Gemm_lo output, and the one rounding of the pre-activation is the
Add's quantiser (rounding the hi output on the s_z grid first would discard the sub-LSB lo term). The Gemm_lo output
quantiser has its own range: MinMax of that tensor over the 55 non-dev training trajectories, widened by 10 % of the
span on each side (:func:`lo_qparams_from_pool`).

*Dither columns* (L3 realized): column j of the dither block drives row j of its Gemm (fc1 rows 0..15, sched rows
16..23 in graph A; fc2 rows 0..4 in graph B) through W_hi only, with the int8 code k_j (dequantised weight
w_col,j = k_j s_hi,j), k_j = ceil(s_z / s_hi,j), the smallest integer giving a column width a_j = k_j s_hi,j / s_z in
[1, 2) LSB of the output for a column input spanning 1 (the bench's ``realizable_row_amplitudes``, arm E5r);
k_j <= 127, so the row's per-channel scale is unchanged. W_lo's dither columns are zero.

*Column mapping* (:func:`column_inputs`): the software feeds d_j = u_j amp s_z / w_col,j (float64, cast to float32),
u_j the bench's draw for that output element and amp = 1 (E6's 1 LSB), so w_col,j d_j = u_j amp s_z, the bench's
dither, before the input quantiser rounds d_j to the input grid (phi grid 1/127.5 in A; the tanh grid in B, zero
point included). |d_j| <= amp / (2 a_j) <= 0.5. Resolution: one input code moves the output by a_j s_in LSB
(0.008-0.016 LSB on the phi grid), so the realized dither differs from u amp s_z by at most a_j s_in / 2 LSB and takes
about amp / (a_j s_in) = 64-128 levels over its 1-LSB width.

**Software per step** (:class:`RealizationDriver`; float64 unless stated): the bench's 178 draws of the step
(``dither.draw_layout``, xorshift32, seed 19 + 1000 pid + init index); phi_d = phi + u_phi s_phi (float32, as the
bench); xa = [phi_d | d_fc1 | d_sched]; graph A; h = tanh(z_fc1); the E6 point h_q = (clamp(round_half_even((h + u_h
s_h) / s_h) + z_h) - z_h) s_h (the dither enters before the clamp, as the bench); g = tanh(z_g); xb = [h_q | d_fc2];
graph B; P = sigmoid(z_P); the float head (fc_phi, fc_tok, tanh, out) in float64 on the float phi and the float
tokens. P and g are computed from the integer code of the graph output, (q - z) s in float64, as the bench's L4.

**Variant E6R-S** (``variant='e6rs'``, "software add"): no Add in the graphs; Gemm_hi -> Q/DQ with the PTQ
pre-activation (scale, zero point) -- the dithered rounding, the dither columns stay in W_hi -- and Gemm_lo -> Q/DQ with
its own range are both graph outputs (``z_fc1_hi``, ``z_fc1_lo``, ``z_g_hi``, ``z_g_lo``; ``z_P_hi``, ``z_P_lo``), so
every compute node is an int8-in / int8-out Gemm. The software forms z = DQ(hi) + DQ(lo) in float64 and continues as
above. The E6R files are built by the default path, unchanged.

**Torch twin** (:class:`TorchRealization`): built from the ONNX initializers of the two files (not from the spec), the
same float32 operations as onnxruntime's QDQ execution: QuantizeLinear = clamp(round_half_even(x / s) + z) with a
float32 division (MLAS divides), DequantizeLinear = (q - z) s in float32, float32 Gemm and Add. Differences against
ORT can only come from the float32 accumulation order of the Gemms (rare one-code flips, as the bench found).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import onnx
import torch
import torch.nn.functional as Fn
from onnx import TensorProto, helper, numpy_helper

from thermal.export import dither as D
from thermal.export import qat

QMIN, QMAX = -128, 127
WQ = 127
LO_DIV = 254                        # s_lo = s_hi / 254 -> weight error <= s_hi / 508
LO_MARGIN = 0.10                    # Gemm_lo output range: pool min / max widened by 10 % of the span on each side
OPSET = 21                          # as the step-7b files
IR_VERSION = 10
PRODUCER = "thermal.step19b"
AMP_E6 = 1.0                        # the bench's E6 dither width (LSB)
#: the bench's E6 dither points in the head_float scope (P and g quantisers removed by L4)
E6_POINTS: tuple[str, ...] = ("phi", "loss_fc1", "loss_tanh", "loss_fc2", "sched_lin")
#: Gemm point -> (graph, node prefix, graph output, PTQ pre-activation tensor)
GEMM_BLOCKS: dict[str, tuple[str, str, str, str]] = {
    "loss_fc1": ("A", "/loss/fc1", "z_fc1", "/loss/fc1/Gemm_output_0"),
    "sched_lin": ("A", "/sched/lin", "z_g", "/sched/lin/Gemm_output_0"),
    "loss_fc2": ("B", "/loss/fc2", "z_P", "/loss/fc2/Gemm_output_0"),
}
GRAPH_INPUT = {"A": "xa", "B": "xb"}
GRAPH_POINTS = {"A": ("loss_fc1", "sched_lin"), "B": ("loss_fc2",)}
META_KEY = "step19b_realization"
#: E6R: Gemm_hi (float out) + quantised Gemm_lo -> Add -> Q/DQ (one rounding in the graph);
#: E6R-S ("software add"): Gemm_hi -> Q/DQ (PTQ pre-activation qparams, the dithered rounding) and Gemm_lo -> Q/DQ (own
#: range) are both graph outputs, no Add; the software adds DQ(hi) + DQ(lo) in float64.
VARIANTS: tuple[str, ...] = ("e6r", "e6rs")


# ------------------------------------------------------------------------------------------------
# quantiser helpers (onnxruntime's rules)
# ------------------------------------------------------------------------------------------------
def ort_weight_scale(w32: np.ndarray) -> np.ndarray:
    """Per-row symmetric int8 scale max|W_row| / 127 (onnxruntime's ``compute_scale_zp`` symmetric: the range
    2 max|W| divided by 254 in float64, cast to float32); an all-zero row gets scale 1."""
    w32 = np.asarray(w32, dtype=np.float32)
    a = np.abs(w32).max(axis=1).astype(np.float32)
    s = ((np.float32(2.0) * a).astype(np.float64) / float(2 * WQ)).astype(np.float32)
    return np.where(s > 0, s, np.float32(1.0)).astype(np.float32)


def ort_quantize_weight(w32: np.ndarray, s: np.ndarray) -> np.ndarray:
    """int8 codes round_half_even(W / s) (float32 division, as onnxruntime's ``quantize_nparray``)."""
    q = np.rint(np.asarray(w32, np.float32) / np.asarray(s, np.float32)[:, None])
    return np.clip(q, -WQ, WQ).astype(np.int8)


def ort_quantize_bias(b32: np.ndarray, s_in: float, s_w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """int32 bias codes at scale s_in s_w (float32 product) and that scale (onnxruntime's static bias rule)."""
    sb = (np.float32(s_in) * np.asarray(s_w, np.float32)).astype(np.float32)
    q = np.rint(np.asarray(b32, np.float32) / sb).astype(np.int64)
    return np.clip(q, -2 ** 31, 2 ** 31 - 1).astype(np.int32), sb


def minmax_qparams(lo: float, hi: float) -> tuple[float, int]:
    """Asymmetric int8 (scale, zero point) of a range, onnxruntime's MinMax rule (range widened to include 0)."""
    return D.token_qparams(lo, hi)


def quantize_np(x: np.ndarray, s: float, z: int) -> np.ndarray:
    """int8 codes clamp(round_half_even(x / s) + z) of float values (float64 arithmetic; diagnostics)."""
    return np.clip(np.rint(np.asarray(x, np.float64) / float(s)) + int(z), QMIN, QMAX)


def codes_of(v: np.ndarray, s: float, z: int) -> np.ndarray:
    """Integer codes of values on a (s, z) grid (rint(v / s) + z, float64)."""
    return np.rint(np.asarray(v, np.float64) / float(s)) + int(z)


# ------------------------------------------------------------------------------------------------
# two-term Gemm and the realization spec
# ------------------------------------------------------------------------------------------------
@dataclass
class TwoTermGemm:
    """One Gemm of the realization: two-term int8 weights, the PTQ int32 bias, the dither column codes and the two
    output quantisers (Gemm_lo's, the Add's = the PTQ pre-activation's)."""

    point: str
    w: np.ndarray                    # float32 weight values [n_out, n_main] (float64 array)
    b: np.ndarray                    # float32 bias values [n_out]
    s_in: float                      # input grid of the graph
    z_in: int
    w_hi: np.ndarray                 # int8 [n_out, n_main]
    s_hi: np.ndarray                 # float32 [n_out]
    b_q: np.ndarray                  # int32 [n_out]
    s_b: np.ndarray                  # float32 [n_out]
    w_lo: np.ndarray                 # int8 [n_out, n_main]
    s_lo: np.ndarray                 # float32 [n_out]
    k: np.ndarray                    # int [n_out] dither column codes
    s_z: float                       # Add output (PTQ pre-activation) qparams
    z_z: int
    lo_qparams: tuple[float, int] | None = None     # Gemm_lo output (scale, zero point)
    lo_range: dict | None = None
    lo_clamped: int = 0              # W_lo codes clamped to [-127, 127] (0 by construction)

    @property
    def n_out(self) -> int:
        return int(self.w.shape[0])

    @property
    def n_main(self) -> int:
        return int(self.w.shape[1])

    @property
    def w_col(self) -> np.ndarray:
        """Dequantised dither-column weights float32(k s_hi) as float64 [n_out]."""
        return (self.k.astype(np.float32) * self.s_hi).astype(np.float32).astype(np.float64)

    @property
    def width(self) -> np.ndarray:
        """Column width a = w_col / s_z in LSB of the output for a column input spanning 1."""
        return self.w_col / float(self.s_z)

    def weight_error(self) -> dict[str, Any]:
        """max |W - s_hi W_hi - s_lo W_lo| per layer (exact arithmetic on the float32 scales, and with the float32
        dequantised terms the graph adds) against the bound s_hi / 508."""
        w = self.w
        hi = self.w_hi.astype(np.float64) * self.s_hi.astype(np.float64)[:, None]
        lo = self.w_lo.astype(np.float64) * self.s_lo.astype(np.float64)[:, None]
        err = np.abs(w - hi - lo)
        hi32 = (self.w_hi.astype(np.float32) * self.s_hi[:, None]).astype(np.float64)
        lo32 = (self.w_lo.astype(np.float32) * self.s_lo[:, None]).astype(np.float64)
        err32 = np.abs(w - hi32 - lo32)
        bound = self.s_hi.astype(np.float64) / (2 * LO_DIV)
        ratio = err.max(axis=1) / bound
        int8_err = np.abs(w - hi)
        return {"max_abs": float(err.max()), "max_abs_f32_terms": float(err32.max()),
                "max_ratio_to_bound": float(ratio.max()), "bound_s_hi_over_508_max": float(bound.max()),
                "bound_s_hi_over_508_min": float(bound.min()),
                "per_row_max_abs": err.max(axis=1).tolist(), "per_row_bound": bound.tolist(),
                "int8_only_max_abs": float(int8_err.max()),
                "lo_code_max_abs": int(np.abs(self.w_lo.astype(int)).max()), "lo_codes_clamped": int(self.lo_clamped),
                "within_bound": bool(np.all(err.max(axis=1) <= bound * (1 + 1e-6) + 1e-12))}

    def column_report(self, amp: float) -> dict[str, Any]:
        """Per row: k, s_hi, w_col, width a, the realized dither step a s_in in LSB, its maximal rounding error,
        the number of levels over the dither width and the largest column input."""
        a = self.width
        step = a * float(self.s_in)
        return {"k": self.k.astype(int).tolist(), "s_hi": self.s_hi.astype(float).tolist(),
                "w_col": self.w_col.tolist(), "width_lsb": a.tolist(), "width_min": float(a.min()),
                "width_max": float(a.max()), "all_widths_in_1_2": bool(np.all((a >= 1.0) & (a < 2.0))),
                "dither_step_lsb": step.tolist(), "dither_step_lsb_max": float(step.max()),
                "dither_max_rounding_error_lsb": float(step.max() / 2), "levels_over_width_min": float((amp / step).min()),
                "column_input_max_abs": float((0.5 * amp / a).max()), "s_in": float(self.s_in)}


def _weights(model, point: str) -> tuple[np.ndarray, np.ndarray]:
    net = model.net
    if point == "loss_fc1":
        lin, w = net.loss.fc1, net.loss.fc1.weight
    elif point == "loss_fc2":
        lin, w = net.loss.fc2, net.loss.fc2.weight
    elif point == "sched_lin":
        lin, w = net.sched.lin, net.sched.lin.weight * net.sched.lin.mask
    else:
        raise ValueError(point)
    w32 = w.detach().to(torch.float32).numpy().astype(np.float32)
    b32 = lin.bias.detach().to(torch.float32).numpy().astype(np.float32)
    return w32, b32


#: PTQ file initializer names of each Gemm (step-7b head_float files)
PTQ_INIT = {"loss_fc1": "loss.fc1", "loss_fc2": "loss.fc2", "sched_lin": None}


def ptq_gemm_arrays(ptq_file: str | Path) -> dict[str, dict[str, np.ndarray]]:
    """int8 weights / scales and int32 biases / scales of the three Gemms of a step-7b head_float file, found
    through the Gemm nodes (the schedule's weight initializer is named by the exporter)."""
    m = onnx.load(str(ptq_file))
    inits = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
    prod = {o: n for n in m.graph.node for o in n.output}
    out = {}
    for point, (_, prefix, _, _) in GEMM_BLOCKS.items():
        g = next(n for n in m.graph.node if n.op_type == "Gemm" and n.name == f"{prefix}/Gemm")
        wdq, bdq = prod[g.input[1]], prod[g.input[2]]
        out[point] = {"w_q": inits[wdq.input[0]], "w_s": inits[wdq.input[1]], "b_q": inits[bdq.input[0]],
                      "b_s": inits[bdq.input[1]]}
    return out


def build_gemm(model, point: str, qparams: Mapping[str, tuple[float, int]],
               ptq: Mapping[str, np.ndarray] | None = None) -> tuple[TwoTermGemm, dict]:
    """The two-term Gemm of ``point`` (int8 W_hi / s_hi / int32 bias by onnxruntime's rule, asserted equal to the
    PTQ file's arrays when ``ptq`` is given)."""
    in_point = "phi" if GEMM_BLOCKS[point][0] == "A" else "loss_tanh"
    s_in, z_in = qparams[in_point]
    s_z, z_z = qparams[point]
    w32, b32 = _weights(model, point)
    s_hi = ort_weight_scale(w32)
    w_hi = ort_quantize_weight(w32, s_hi)
    b_q, s_b = ort_quantize_bias(b32, s_in, s_hi)
    check: dict[str, Any] = {"ptq_compared": ptq is not None}
    if ptq is not None:
        eq = {"w_q": bool(np.array_equal(ptq["w_q"], w_hi)), "w_s": bool(np.array_equal(ptq["w_s"], s_hi)),
              "b_q": bool(np.array_equal(ptq["b_q"], b_q)), "b_s": bool(np.array_equal(ptq["b_s"], s_b))}
        check.update({f"equal_{k}": v for k, v in eq.items()})
        check["w_q_codes_differing"] = int((ptq["w_q"] != w_hi).sum())
        if not all(eq.values()):
            raise AssertionError(f"{point}: recomputed int8 weights / biases differ from the PTQ file {eq}")
        w_hi, s_hi, b_q, s_b = (np.asarray(ptq["w_q"], np.int8), np.asarray(ptq["w_s"], np.float32),
                                np.asarray(ptq["b_q"], np.int32), np.asarray(ptq["b_s"], np.float32))
    s_lo = (s_hi / np.float32(LO_DIV)).astype(np.float32)
    r = w32.astype(np.float64) - w_hi.astype(np.float64) * s_hi.astype(np.float64)[:, None]
    lo_raw = np.rint(r / s_lo.astype(np.float64)[:, None])
    clamped = int((np.abs(lo_raw) > WQ).sum())
    w_lo = np.clip(lo_raw, -WQ, WQ).astype(np.int8)
    k = np.maximum(np.ceil(float(s_z) / s_hi.astype(np.float64) - 1e-12).astype(np.int64), 1)
    width = lambda kk: (kk.astype(np.float32) * s_hi).astype(np.float32).astype(np.float64) / float(s_z)  # noqa: E731
    k = np.where(width(k) < 1.0, k + 1, k)          # float32 rounding of k s_hi just below s_z (never seen)
    a = width(k)
    if np.any(k > WQ):
        raise ValueError(f"{point}: dither column code > 127 (s_z / s_hi too large)")
    if not np.all((a >= 1.0) & (a < 2.0)):
        raise ValueError(f"{point}: column widths {a} outside [1, 2)")
    if np.any(k > np.abs(w_hi.astype(int)).max(axis=1)):
        raise ValueError(f"{point}: a dither code exceeds the row's largest weight code (scale would change)")
    g = TwoTermGemm(point=point, w=w32.astype(np.float64), b=b32.astype(np.float64), s_in=float(s_in), z_in=int(z_in),
                    w_hi=w_hi, s_hi=s_hi, b_q=b_q, s_b=s_b, w_lo=w_lo, s_lo=s_lo, k=k, s_z=float(s_z), z_z=int(z_z),
                    lo_clamped=clamped)
    return g, check


@dataclass
class RealizationSpec:
    """Everything the two graphs are built from (one seed)."""

    qparams: dict[str, tuple[float, int]]
    gemms: dict[str, TwoTermGemm]
    amp: float = AMP_E6
    n_phi: int = 14
    n_hidden: int = 16
    checks: dict = field(default_factory=dict)

    def graph_gemms(self, graph: str) -> list[TwoTermGemm]:
        return [self.gemms[p] for p in GRAPH_POINTS[graph]]

    def n_main(self, graph: str) -> int:
        return self.n_phi if graph == "A" else self.n_hidden

    def n_cols(self, graph: str) -> int:
        return sum(g.n_out for g in self.graph_gemms(graph))

    def n_in(self, graph: str) -> int:
        return self.n_main(graph) + self.n_cols(graph)

    def col0(self, graph: str, point: str) -> int:
        """First dither column (offset within the dither block) of ``point``."""
        c = 0
        for g in self.graph_gemms(graph):
            if g.point == point:
                return c
            c += g.n_out
        raise KeyError(point)

    def input_qparams(self, graph: str) -> tuple[float, int]:
        return self.qparams["phi"] if graph == "A" else self.qparams["loss_tanh"]


def build_spec(model, qparams: Mapping[str, tuple[float, int]], ptq_file: str | Path | None = None,
               amp: float = AMP_E6) -> RealizationSpec:
    """Two-term Gemms of the loss net and the schedule of a trained sfan_v3d with the head_float PTQ qparams
    (``qat.scope_qparams(file, 'head_float')``); Gemm_lo output quantisers still unset (:func:`lo_qparams_from_pool`)."""
    cfg = model.cfg
    ptq = ptq_gemm_arrays(ptq_file) if ptq_file is not None else None
    gemms, checks = {}, {}
    for p in GEMM_BLOCKS:
        gemms[p], checks[p] = build_gemm(model, p, qparams, None if ptq is None else ptq[p])
    return RealizationSpec(dict(qparams), gemms, float(amp), int(cfg.n_phi), int(cfg.loss_hidden),
                           {"ptq": checks, "ptq_file": str(ptq_file) if ptq_file is not None else None})


def _dq(q: np.ndarray, s: Any, z: Any = 0) -> np.ndarray:
    """float32 dequantisation (q - z) s (onnxruntime's DequantizeLinear), returned float64."""
    return ((np.asarray(q, np.float64) - np.asarray(z, np.float64)).astype(np.float32)
            * np.asarray(s, np.float32)).astype(np.float32).astype(np.float64)


def lo_qparams_from_pool(spec: RealizationSpec, phi_pool: np.ndarray, margin: float = LO_MARGIN,
                         variant: str = "e6r") -> RealizationSpec:
    """Set the Gemm_lo output quantisers from the pool: MinMax of each Gemm_lo output over ``phi_pool`` [N, 14] (the
    full trajectories of the 55 non-dev training profiles), widened by ``margin`` x span on each side, onnxruntime's
    MinMax rule. Graph A's lo tensors read DQ(Q(phi)); graph B's read the realized h_q of the undithered graph A
    (Gemm_hi + quantised Gemm_lo + the Add's quantiser, tanh, the tanh quantiser) -- float64 arithmetic, no dither (the
    dither columns have zero weights in W_lo, and the 10 % widening covers the phi dither's effect). ``variant``
    'e6rs': graph B's h_q from the software sum z = DQ(Q(hi)) + DQ(Q(lo)) (no requantisation of the sum)."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    phi = np.asarray(phi_pool, np.float32)
    s_phi, z_phi = spec.qparams["phi"]
    xq = _dq(quantize_np(phi, s_phi, z_phi), s_phi, z_phi)

    def lo_of(g: TwoTermGemm, x: np.ndarray) -> np.ndarray:
        wl = _dq(g.w_lo, g.s_lo[:, None])
        return x @ wl.T

    def set_q(g: TwoTermGemm, lo: np.ndarray) -> None:
        mn, mx = float(lo.min()), float(lo.max())
        span = mx - mn
        lo_w, hi_w = mn - margin * span, mx + margin * span
        g.lo_qparams = minmax_qparams(lo_w, hi_w)
        sc, zp = g.lo_qparams
        g.lo_range = {"pool_min": mn, "pool_max": mx, "widened": [lo_w, hi_w], "qparams": [sc, zp],
                      "representable": [(QMIN - zp) * sc, (QMAX - zp) * sc], "lsb_over_s_z": sc / g.s_z,
                      "n_rows": int(len(phi))}

    out = {}
    for p in GRAPH_POINTS["A"]:
        g = spec.gemms[p]
        lo = lo_of(g, xq)
        set_q(g, lo)
        hi = xq @ _dq(g.w_hi, g.s_hi[:, None]).T + _dq(g.b_q, g.s_b)
        sc, zp = g.lo_qparams
        if variant == "e6rs":
            hi = _dq(quantize_np(hi, g.s_z, g.z_z), g.s_z, g.z_z)
        out[p] = hi + _dq(quantize_np(lo, sc, zp), sc, zp)
    f1 = spec.gemms["loss_fc1"]
    z1 = out["loss_fc1"] if variant == "e6rs" else _dq(quantize_np(out["loss_fc1"], f1.s_z, f1.z_z), f1.s_z, f1.z_z)
    s_h, z_h = spec.qparams["loss_tanh"]
    hq = _dq(quantize_np(np.tanh(z1), s_h, z_h), s_h, z_h)
    set_q(spec.gemms["loss_fc2"], lo_of(spec.gemms["loss_fc2"], hq))
    return spec


# ------------------------------------------------------------------------------------------------
# ONNX graphs
# ------------------------------------------------------------------------------------------------
def _scalar(name: str, v: Any, dtype) -> onnx.TensorProto:
    return numpy_helper.from_array(np.array(v, dtype=dtype), name)


def full_weights(spec: RealizationSpec, graph: str, g: TwoTermGemm) -> tuple[np.ndarray, np.ndarray]:
    """(W_hi [n_out, n_in] int8 with the dither column codes, W_lo [n_out, n_in] int8 with zero dither columns)."""
    n_main, n_in = spec.n_main(graph), spec.n_in(graph)
    hi = np.zeros((g.n_out, n_in), np.int8)
    lo = np.zeros((g.n_out, n_in), np.int8)
    hi[:, :n_main] = g.w_hi
    lo[:, :n_main] = g.w_lo
    c0 = n_main + spec.col0(graph, g.point)
    hi[np.arange(g.n_out), c0 + np.arange(g.n_out)] = g.k.astype(np.int8)
    return hi, lo


def graph_model(spec: RealizationSpec, graph: str, seed: int | None = None, variant: str = "e6r") -> onnx.ModelProto:
    """The ONNX QDQ model of graph ``graph`` ('A' or 'B') (module docstring); ``variant`` 'e6rs': no Add, the hi and lo
    Gemm outputs each quantised and both graph outputs (``<output>_hi`` with the PTQ pre-activation qparams,
    ``<output>_lo`` with the lo range)."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    if any(g.lo_qparams is None for g in spec.graph_gemms(graph)):
        raise ValueError("Gemm_lo output quantisers not set (lo_qparams_from_pool)")
    x = GRAPH_INPUT[graph]
    s_in, z_in = spec.input_qparams(graph)
    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = [_scalar(f"{x}_scale", s_in, np.float32), _scalar(f"{x}_zero_point", z_in, np.int8)]
    nodes.append(helper.make_node("QuantizeLinear", [x, f"{x}_scale", f"{x}_zero_point"], [f"{x}_QuantizeLinear_Output"],
                                  name=f"{x}_QuantizeLinear"))
    nodes.append(helper.make_node("DequantizeLinear", [f"{x}_QuantizeLinear_Output", f"{x}_scale", f"{x}_zero_point"],
                                  [f"{x}_DequantizeLinear_Output"], name=f"{x}_DequantizeLinear"))
    xdq = f"{x}_DequantizeLinear_Output"
    outputs, meta_gemms = [], []
    for g in spec.graph_gemms(graph):
        _, pre, out_name, ptq_tensor = GEMM_BLOCKS[g.point]
        hi, lo = full_weights(spec, graph, g)
        n = g.n_out
        for part, wq, ws in (("hi", hi, g.s_hi), ("lo", lo, g.s_lo)):
            inits += [numpy_helper.from_array(wq, f"{pre}/{part}.weight_quantized"),
                      numpy_helper.from_array(np.asarray(ws, np.float32), f"{pre}/{part}.weight_scale"),
                      numpy_helper.from_array(np.zeros(n, np.int8), f"{pre}/{part}.weight_zero_point")]
            nodes.append(helper.make_node(
                "DequantizeLinear", [f"{pre}/{part}.weight_quantized", f"{pre}/{part}.weight_scale",
                                     f"{pre}/{part}.weight_zero_point"],
                [f"{pre}/{part}.weight_DequantizeLinear_Output"], name=f"{pre}/{part}.weight_DequantizeLinear", axis=0))
        inits += [numpy_helper.from_array(np.asarray(g.b_q, np.int32), f"{pre}/hi.bias_quantized"),
                  numpy_helper.from_array(np.asarray(g.s_b, np.float32), f"{pre}/hi.bias_quantized_scale"),
                  numpy_helper.from_array(np.zeros(n, np.int32), f"{pre}/hi.bias_quantized_zero_point")]
        nodes.append(helper.make_node(
            "DequantizeLinear", [f"{pre}/hi.bias_quantized", f"{pre}/hi.bias_quantized_scale",
                                 f"{pre}/hi.bias_quantized_zero_point"],
            [f"{pre}/hi.bias"], name=f"{pre}/hi.bias_DequantizeLinear", axis=0))
        hi_out, lo_out, add_out = f"{pre}/hi/Gemm_output_0", f"{pre}/lo/Gemm_output_0", f"{pre}/Add_output_0"
        nodes.append(helper.make_node("Gemm", [xdq, f"{pre}/hi.weight_DequantizeLinear_Output", f"{pre}/hi.bias"],
                                      [hi_out], name=f"{pre}/hi/Gemm", alpha=1.0, beta=1.0, transB=1))
        nodes.append(helper.make_node("Gemm", [xdq, f"{pre}/lo.weight_DequantizeLinear_Output"], [lo_out],
                                      name=f"{pre}/lo/Gemm", alpha=1.0, beta=1.0, transB=1))
        sl, zl = g.lo_qparams
        inits += [_scalar(f"{lo_out}_scale", sl, np.float32), _scalar(f"{lo_out}_zero_point", zl, np.int8)]
        nodes.append(helper.make_node("QuantizeLinear", [lo_out, f"{lo_out}_scale", f"{lo_out}_zero_point"],
                                      [f"{lo_out}_QuantizeLinear_Output"], name=f"{lo_out}_QuantizeLinear"))
        nodes.append(helper.make_node("DequantizeLinear", [f"{lo_out}_QuantizeLinear_Output", f"{lo_out}_scale",
                                                           f"{lo_out}_zero_point"],
                                      [f"{lo_out}_DequantizeLinear_Output"], name=f"{lo_out}_DequantizeLinear"))
        if variant == "e6rs":
            o_hi, o_lo = f"{out_name}_hi", f"{out_name}_lo"
            # rename the lo DQ output to the graph output; the hi output gets its own Q/DQ (PTQ pre-activation)
            nodes[-1] = helper.make_node("DequantizeLinear", [f"{lo_out}_QuantizeLinear_Output", f"{lo_out}_scale",
                                                              f"{lo_out}_zero_point"], [o_lo],
                                         name=f"{lo_out}_DequantizeLinear")
            inits += [_scalar(f"{hi_out}_scale", g.s_z, np.float32), _scalar(f"{hi_out}_zero_point", g.z_z, np.int8)]
            nodes.append(helper.make_node("QuantizeLinear", [hi_out, f"{hi_out}_scale", f"{hi_out}_zero_point"],
                                          [f"{hi_out}_QuantizeLinear_Output"], name=f"{hi_out}_QuantizeLinear"))
            nodes.append(helper.make_node("DequantizeLinear", [f"{hi_out}_QuantizeLinear_Output", f"{hi_out}_scale",
                                                               f"{hi_out}_zero_point"], [o_hi],
                                          name=f"{hi_out}_DequantizeLinear"))
            outputs += [helper.make_tensor_value_info(o_hi, TensorProto.FLOAT, [1, n]),
                        helper.make_tensor_value_info(o_lo, TensorProto.FLOAT, [1, n])]
            meta_gemms.append({"point": g.point, "prefix": pre, "output": out_name, "outputs": [o_hi, o_lo],
                               "rows": n, "dither_col0": spec.n_main(graph) + spec.col0(graph, g.point),
                               "ptq_preactivation": ptq_tensor})
            continue
        nodes.append(helper.make_node("Add", [hi_out, f"{lo_out}_DequantizeLinear_Output"], [add_out], name=f"{pre}/Add"))
        inits += [_scalar(f"{add_out}_scale", g.s_z, np.float32), _scalar(f"{add_out}_zero_point", g.z_z, np.int8)]
        nodes.append(helper.make_node("QuantizeLinear", [add_out, f"{add_out}_scale", f"{add_out}_zero_point"],
                                      [f"{add_out}_QuantizeLinear_Output"], name=f"{add_out}_QuantizeLinear"))
        nodes.append(helper.make_node("DequantizeLinear", [f"{add_out}_QuantizeLinear_Output", f"{add_out}_scale",
                                                           f"{add_out}_zero_point"], [out_name],
                                      name=f"{add_out}_DequantizeLinear"))
        outputs.append(helper.make_tensor_value_info(out_name, TensorProto.FLOAT, [1, n]))
        meta_gemms.append({"point": g.point, "prefix": pre, "output": out_name, "rows": n,
                           "dither_col0": spec.n_main(graph) + spec.col0(graph, g.point),
                           "ptq_preactivation": ptq_tensor})
    gr = helper.make_graph(nodes, f"sfan_v3d_{variant}_graph_{graph.lower()}",
                           [helper.make_tensor_value_info(x, TensorProto.FLOAT, [1, spec.n_in(graph)])], outputs, inits)
    m = helper.make_model(gr, opset_imports=[helper.make_opsetid("", OPSET)], producer_name=PRODUCER,
                          producer_version="1")
    m.ir_version = IR_VERSION
    meta = {"graph": graph, "input": x, "n_main": spec.n_main(graph), "gemms": meta_gemms, "amp_lsb": spec.amp,
            "lo_div": LO_DIV, "seed": seed}
    if variant != "e6r":                         # the E6R files carry no variant key (their bytes are unchanged)
        meta["variant"] = variant
    helper.set_model_props(m, {META_KEY: json.dumps(meta)})
    onnx.checker.check_model(m, full_check=True)
    return m


def model_meta(m: onnx.ModelProto) -> dict:
    """The realization metadata a graph file carries."""
    for p in m.metadata_props:
        if p.key == META_KEY:
            return json.loads(p.value)
    raise KeyError(f"no {META_KEY} metadata in the model")


def file_md5(path: str | Path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def mac_counts(spec: RealizationSpec) -> dict[str, Any]:
    """Multiply-accumulates per step: as executed by dense Gemms (padded: every Gemm reads the full input), and the
    structural count (hi: the main columns + one dither column per row; lo: the main columns), and the non-zero
    weights."""
    out: dict[str, Any] = {}
    tot = {"padded": 0, "structural": 0, "nonzero": 0}
    for graph in ("A", "B"):
        for g in spec.graph_gemms(graph):
            hi, lo = full_weights(spec, graph, g)
            r = {"padded_hi": int(hi.size), "padded_lo": int(lo.size),
                 "structural_hi": int(g.n_out * (g.n_main + 1)), "structural_lo": int(g.n_out * g.n_main),
                 "nonzero_hi": int((hi != 0).sum()), "nonzero_lo": int((lo != 0).sum()),
                 "float_model_macs": int(g.n_out * g.n_main), "float_model_nonzero": int((g.w != 0).sum())}
            out[g.point] = r
            tot["padded"] += r["padded_hi"] + r["padded_lo"]
            tot["structural"] += r["structural_hi"] + r["structural_lo"]
            tot["nonzero"] += r["nonzero_hi"] + r["nonzero_lo"]
    out["total"] = tot
    out["float_model_total"] = int(sum(g.n_out * g.n_main for g in spec.gemms.values()))
    return out


# ------------------------------------------------------------------------------------------------
# reading the graphs back (driver and torch twin use the files, not the spec)
# ------------------------------------------------------------------------------------------------
@dataclass
class GraphParams:
    """What the software needs from one graph file, read from its initializers and metadata."""

    graph: str
    input: str
    n_in: int
    n_main: int
    s_in: float
    z_in: int
    blocks: list[dict]               # per Gemm: point, output, outputs (graph output names), rows, col0, s_z, z_z,
                                     # w_col [rows] (float64), and the float32 arrays (w_hi, b, w_lo, s_lo_out,
                                     # z_lo_out) for the torch twin
    variant: str = "e6r"

    @staticmethod
    def from_model(m: onnx.ModelProto | str | Path) -> "GraphParams":
        m = onnx.load(str(m)) if not isinstance(m, onnx.ModelProto) else m
        meta = model_meta(m)
        inits = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
        x = meta["input"]
        variant = meta.get("variant", "e6r")
        n_in = int(m.graph.input[0].type.tensor_type.shape.dim[1].dim_value)
        blocks = []
        for gm in meta["gemms"]:
            pre = gm["prefix"]
            whi_q, whi_s = inits[f"{pre}/hi.weight_quantized"], inits[f"{pre}/hi.weight_scale"]
            wlo_q, wlo_s = inits[f"{pre}/lo.weight_quantized"], inits[f"{pre}/lo.weight_scale"]
            bq, bs = inits[f"{pre}/hi.bias_quantized"], inits[f"{pre}/hi.bias_quantized_scale"]
            lo_out = f"{pre}/lo/Gemm_output_0"
            add_out = f"{pre}/hi/Gemm_output_0" if variant == "e6rs" else f"{pre}/Add_output_0"   # the s_z quantiser
            rows, c0 = int(gm["rows"]), int(gm["dither_col0"])
            kcodes = whi_q[np.arange(rows), c0 + np.arange(rows)].astype(np.float32)
            blocks.append({
                "point": gm["point"], "output": gm["output"], "outputs": gm.get("outputs", [gm["output"]]),
                "rows": rows, "col0": c0,
                "s_z": float(inits[f"{add_out}_scale"]), "z_z": int(inits[f"{add_out}_zero_point"]),
                "s_lo_out": float(inits[f"{lo_out}_scale"]), "z_lo_out": int(inits[f"{lo_out}_zero_point"]),
                "k": kcodes.astype(int).tolist(),
                "w_col": (kcodes * whi_s.astype(np.float32)).astype(np.float32).astype(np.float64),
                "w_hi_dq": (whi_q.astype(np.float32) * whi_s.astype(np.float32)[:, None]).astype(np.float32),
                "b_dq": (bq.astype(np.float32) * bs.astype(np.float32)).astype(np.float32),
                "w_lo_dq": (wlo_q.astype(np.float32) * wlo_s.astype(np.float32)[:, None]).astype(np.float32),
            })
        return GraphParams(meta["graph"], x, n_in, int(meta["n_main"]), float(inits[f"{x}_scale"]),
                           int(inits[f"{x}_zero_point"]), blocks, variant)

    def block(self, point: str) -> dict:
        return next(b for b in self.blocks if b["point"] == point)


# ------------------------------------------------------------------------------------------------
# torch twin
# ------------------------------------------------------------------------------------------------
def _t_q(x: torch.Tensor, s: torch.Tensor, z: float) -> torch.Tensor:
    """onnxruntime QuantizeLinear (float32 division, round half to even, saturate), codes as float32."""
    return torch.clamp(torch.round(x / s) + z, QMIN, QMAX)


def _t_dq(q: torch.Tensor, s: torch.Tensor, z: float) -> torch.Tensor:
    return (q - z) * s


class TorchRealization:
    """Torch float32 twin of the two graph files (module docstring). ``run(graph, x)`` -> {output: codes / values,
    and the pre-quantiser values of every Q}."""

    def __init__(self, a: GraphParams, b: GraphParams) -> None:
        self.p = {"A": a, "B": b}
        self.t: dict[str, dict] = {}
        for k, gp in self.p.items():
            blocks = []
            for bl in gp.blocks:
                blocks.append({"point": bl["point"], "output": bl["output"], "outputs": bl["outputs"],
                               "w_hi": torch.from_numpy(bl["w_hi_dq"]), "b": torch.from_numpy(bl["b_dq"]),
                               "w_lo": torch.from_numpy(bl["w_lo_dq"]),
                               "s_lo": torch.tensor(np.float32(bl["s_lo_out"])), "z_lo": float(bl["z_lo_out"]),
                               "s_z": torch.tensor(np.float32(bl["s_z"])), "z_z": float(bl["z_z"])})
            self.t[k] = {"s_in": torch.tensor(np.float32(gp.s_in)), "z_in": float(gp.z_in), "blocks": blocks,
                         "variant": gp.variant}

    @staticmethod
    def from_files(a: str | Path | onnx.ModelProto, b: str | Path | onnx.ModelProto) -> "TorchRealization":
        return TorchRealization(GraphParams.from_model(a), GraphParams.from_model(b))

    @torch.no_grad()
    def run(self, graph: str, x: np.ndarray) -> dict[str, np.ndarray]:
        """x [N, n_in] float32 -> {output name: dequantised float32 [N, rows], output + '_code', and 'pre:<tensor>'
        float32 values entering each quantiser (input, Gemm_lo output, Add output)}."""
        t = self.t[graph]
        xt = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        out: dict[str, np.ndarray] = {"pre:input": xt.numpy().copy()}
        qx = _t_q(xt, t["s_in"], t["z_in"])
        out["code:input"] = qx.numpy().copy()
        xdq = _t_dq(qx, t["s_in"], t["z_in"])
        for bl in t["blocks"]:
            hi = Fn.linear(xdq, bl["w_hi"], bl["b"])
            lo = Fn.linear(xdq, bl["w_lo"])
            qlo = _t_q(lo, bl["s_lo"], bl["z_lo"])
            if t["variant"] == "e6rs":                   # no Add: hi and lo quantised separately, both outputs
                qhi = _t_q(hi, bl["s_z"], bl["z_z"])
                o_hi, o_lo = bl["outputs"]
                out[o_hi] = _t_dq(qhi, bl["s_z"], bl["z_z"]).numpy()
                out[o_hi + "_code"] = qhi.numpy()
                out[o_lo] = _t_dq(qlo, bl["s_lo"], bl["z_lo"]).numpy()
                out[o_lo + "_code"] = qlo.numpy()
                o = bl["output"]
                out[f"pre:{o}:lo"] = lo.numpy()
                out[f"code:{o}:lo"] = qlo.numpy()
                out[f"pre:{o}:hi"] = hi.numpy()
                out[f"pre:{o}"] = hi.numpy()             # the value entering the s_z quantiser
                continue
            s = hi + _t_dq(qlo, bl["s_lo"], bl["z_lo"])
            qs = _t_q(s, bl["s_z"], bl["z_z"])
            o = bl["output"]
            out[o] = _t_dq(qs, bl["s_z"], bl["z_z"]).numpy()
            out[o + "_code"] = qs.numpy()
            out[f"pre:{o}:lo"] = lo.numpy()
            out[f"code:{o}:lo"] = qlo.numpy()
            out[f"pre:{o}:hi"] = hi.numpy()
            out[f"pre:{o}"] = s.numpy()
        return out


# ------------------------------------------------------------------------------------------------
# float head (software, float64)
# ------------------------------------------------------------------------------------------------
class FloatHead:
    """The correction head of a dense sfan_v3d in float64 (h = tanh(W_p phi + b_p + W_t tok); rho = tanh(.), mu =
    sigmoid(.)), reading the float phi and the float tokens (E8)."""

    def __init__(self, model) -> None:
        h = model.net.head
        f = lambda t: t.detach().double().numpy().copy()  # noqa: E731
        self.Wp, self.bp, self.Wt = f(h.fc_phi.weight), f(h.fc_phi.bias), f(h.fc_tok.weight)
        n_q = len(model.cfg.query_names)
        self.margin = bool(model.cfg.margin_head)
        if getattr(h, "out_mu", None) is not None:
            self.Wr, self.br = f(h.out.weight), f(h.out.bias)
            self.Wm, self.bm = f(h.out_mu.weight), f(h.out_mu.bias)
        else:
            W, b = f(h.out.weight), f(h.out.bias)
            self.Wr, self.br = W[:n_q], b[:n_q]
            self.Wm, self.bm = W[n_q:n_q + 1], b[n_q:n_q + 1]

    def __call__(self, phi: np.ndarray, tok: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        p = np.asarray(phi, np.float64)
        t = np.asarray(tok, np.float64)
        hh = np.tanh(p @ self.Wp.T + self.bp + t @ self.Wt.T)
        rho = np.tanh(hh @ self.Wr.T + self.br)
        mu = 1.0 / (1.0 + np.exp(-(hh @ self.Wm.T + self.bm))) if self.margin else None
        return rho, mu


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


# ------------------------------------------------------------------------------------------------
# software driver
# ------------------------------------------------------------------------------------------------
def column_inputs(u: np.ndarray, w_col: np.ndarray, s_z: float, amp: float = AMP_E6) -> np.ndarray:
    """Dither column inputs d = u amp s_z / w_col (float64, cast to float32) [..., rows]: w_col d = u amp s_z, the
    bench's dither of the Gemm output, before the graph's input quantiser rounds d to its grid."""
    return (np.asarray(u, np.float64) * (float(amp) * float(s_z)) / np.asarray(w_col, np.float64)).astype(np.float32)


class OrtBackend:
    """The two graph files in onnxruntime (``ORT_DISABLE_ALL``, one thread)."""

    def __init__(self, a: str | Path | onnx.ModelProto, b: str | Path | onnx.ModelProto,
                 mode: str = "ORT_DISABLE_ALL") -> None:
        from thermal.export.onnx_utils import make_session

        self.sess = {"A": make_session(a, mode), "B": make_session(b, mode)}
        self.names = {k: [o.name for o in s.get_outputs()] for k, s in self.sess.items()}
        self.inp = {k: s.get_inputs()[0].name for k, s in self.sess.items()}

    def __call__(self, graph: str, x: np.ndarray) -> dict[str, np.ndarray]:
        s = self.sess[graph]
        return dict(zip(self.names[graph], s.run(self.names[graph], {self.inp[graph]: x})))


class TorchBackend:
    """The torch twin as a backend (outputs only)."""

    def __init__(self, twin: TorchRealization) -> None:
        self.twin = twin

    def __call__(self, graph: str, x: np.ndarray) -> dict[str, np.ndarray]:
        r = self.twin.run(graph, x)
        return {o: r[o] for bl in self.twin.t[graph]["blocks"] for o in bl["outputs"]}


CLIP_POINTS: tuple[str, ...] = ("xa:phi", "xa:dither", "z_fc1:lo", "z_fc1", "z_g:lo", "z_g", "h:software",
                                "xb:h", "xb:dither", "z_P:lo", "z_P")


class ClipCounter:
    """Per quantiser of the realization: steps on which the clamp acts (the code of the value entering the quantiser,
    dither included, outside [-128, 127]) and on which the undithered value lies beyond the representable edge by more
    than :attr:`RANGE_TOL_LSB` (lower / upper; the tolerance keeps float32 representations of on-grid edge values,
    e.g. h_q at code -128, from counting), with the largest excess in LSB; observation only."""

    RANGE_TOL_LSB = 1e-4

    def __init__(self) -> None:
        self.c: dict[str, dict] = {}
        self.steps = 0

    def add(self, name: str, v: np.ndarray, s: float, z: int, v_undithered: np.ndarray | None = None) -> None:
        c = self.c.setdefault(name, {"clamp_lower_steps": 0, "clamp_upper_steps": 0, "clamp_lower_elems": 0,
                                     "clamp_upper_elems": 0, "range_lower_steps": 0, "range_upper_steps": 0,
                                     "max_excess_lower_lsb": 0.0, "max_excess_upper_lsb": 0.0, "n_elems": 0,
                                     "calls": 0, "scale": float(s), "zero_point": int(z)})
        code = np.rint(np.asarray(v, np.float64) / s) + z
        nl, nu = int((code < QMIN).sum()), int((code > QMAX).sum())
        c["clamp_lower_elems"] += nl
        c["clamp_upper_elems"] += nu
        c["clamp_lower_steps"] += int(nl > 0)
        c["clamp_upper_steps"] += int(nu > 0)
        vu = np.asarray(v if v_undithered is None else v_undithered, np.float64) / s + z
        el, eu = float((QMIN - vu).max()), float((vu - QMAX).max())
        c["range_lower_steps"] += int(el > self.RANGE_TOL_LSB)
        c["range_upper_steps"] += int(eu > self.RANGE_TOL_LSB)
        c["max_excess_lower_lsb"] = max(c["max_excess_lower_lsb"], el)
        c["max_excess_upper_lsb"] = max(c["max_excess_upper_lsb"], eu)
        c["n_elems"] += int(np.size(v))
        c["calls"] += 1

    def merge(self, other: "ClipCounter") -> None:
        self.steps += other.steps
        for k, v in other.c.items():
            if k not in self.c:
                self.c[k] = dict(v)
                continue
            d = self.c[k]
            for kk in v:
                if kk.startswith("max_excess"):
                    d[kk] = max(d[kk], v[kk])
                elif kk not in ("scale", "zero_point"):
                    d[kk] += v[kk]


class RealizationDriver:
    """The M55 software around the two graphs (module docstring): ``step(phi [1, 14] f32, tok [1, K(J+1)] f32, u
    [178] f32)`` -> {P, g, rho, mu} float64 [1, .] for ``M55Reference.update``.

    ``backend(graph, x)`` runs a graph ({output: dequantised float32}); ``mirror`` (a :class:`TorchRealization`,
    optional) is evaluated on the same inputs every step: per-output code differences against the backend
    (``flips``) and the clip counters (``clip``) come from it."""

    def __init__(self, a: GraphParams, b: GraphParams, head: FloatHead, layout: Mapping[str, tuple[int, int]],
                 backend: Callable[[str, np.ndarray], dict[str, np.ndarray]], h_qparams: tuple[float, int],
                 amp: float = AMP_E6, mirror: TorchRealization | None = None) -> None:
        self.a, self.b, self.head, self.backend, self.mirror = a, b, head, backend, mirror
        self.amp = float(amp)
        self.sl = {k: slice(*layout[k]) for k in E6_POINTS}
        self.s_phi32 = np.float32(a.s_in)
        self.s_h, self.z_h = float(h_qparams[0]), int(h_qparams[1])
        if not (np.float32(self.s_h) == np.float32(b.s_in) and self.z_h == b.z_in):
            raise ValueError("graph B input quantiser differs from the tanh (scale, zero point)")
        self.bl = {"loss_fc1": a.block("loss_fc1"), "sched_lin": a.block("sched_lin"), "loss_fc2": b.block("loss_fc2")}
        if a.variant != b.variant:
            raise ValueError(f"graph variants differ: A {a.variant}, B {b.variant}")
        self.variant = a.variant
        self.output_names = [o for gp in (a, b) for bl in gp.blocks for o in bl["outputs"]]
        self.clip = ClipCounter()
        self.reset_counters()
        self.n_steps = 0
        self.trace: list | None = None

    def reset_counters(self) -> None:
        """Fresh clip counters, code-flip counters (per graph output) and lo-rounding error maxima."""
        self.clip = ClipCounter()
        self.flips: dict[str, dict] = {o: {"steps": 0, "max_lsb": 0.0} for o in self.output_names}
        self.lo_err: dict[str, dict] = {bl["output"]: {"max_abs": 0.0, "max_lsb_of_s_z": 0.0}
                                        for bl in self.bl.values()}
        self.lo_err_P = np.zeros(self.bl["loss_fc2"]["rows"])   # e6rs: max |sigma(hi + DQ(Q(lo))) - sigma(hi + lo)|

    def _z(self, bl: Mapping, outs: Mapping[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """(pre-activation z in float64 [1, rows], the s_z-quantiser code) of one block from the graph outputs: E6R
        (q - z) s_z of the one output; E6R-S DQ(hi) + DQ(lo) = (q_hi - z_z) s_z + (q_lo - z_lo) s_lo."""
        if self.variant == "e6rs":
            o_hi, o_lo = bl["outputs"]
            n_hi = np.rint(np.asarray(outs[o_hi], np.float64) / bl["s_z"])
            n_lo = np.rint(np.asarray(outs[o_lo], np.float64) / bl["s_lo_out"])
            return n_hi * bl["s_z"] + n_lo * bl["s_lo_out"], n_hi + bl["z_z"]
        n = np.rint(np.asarray(outs[bl["output"]], np.float64) / bl["s_z"])
        return n * bl["s_z"], n + bl["z_z"]

    def enable_trace(self) -> None:
        """Keep every step's intermediate codes (row checks)."""
        self.trace = []

    def _d(self, point: str, u: np.ndarray) -> np.ndarray:
        bl = self.bl[point]
        return column_inputs(u[self.sl[point]], bl["w_col"], bl["s_z"], self.amp)

    def _mirror(self, graph: str, x: np.ndarray, got: Mapping[str, np.ndarray], gp: GraphParams,
                undithered_main: np.ndarray) -> None:
        r = self.mirror.run(graph, x)
        for bl in gp.blocks:
            o = bl["output"]
            grids = ([(bl["s_z"], bl["z_z"]), (bl["s_lo_out"], bl["z_lo_out"])] if self.variant == "e6rs"
                     else [(bl["s_z"], bl["z_z"])])
            for name, (sg, zg) in zip(bl["outputs"], grids):
                dl = np.abs(codes_of(got[name], sg, zg) - r[name + "_code"]).max()
                if dl > 0:
                    self.flips[name]["steps"] += 1
                    self.flips[name]["max_lsb"] = max(self.flips[name]["max_lsb"], float(dl))
            lo = r[f"pre:{o}:lo"].astype(np.float64)
            lo_q = ((r[f"code:{o}:lo"].astype(np.float64) - bl["z_lo_out"]).astype(np.float32)
                    * np.float32(bl["s_lo_out"])).astype(np.float64)
            e = float(np.abs(lo_q - lo).max())
            le = self.lo_err[o]
            le["max_abs"] = max(le["max_abs"], e)
            le["max_lsb_of_s_z"] = max(le["max_lsb_of_s_z"], e / bl["s_z"])
            if self.variant == "e6rs" and bl["point"] == "loss_fc2":
                zh = (np.rint(np.asarray(got[bl["outputs"][0]], np.float64) / bl["s_z"]) * bl["s_z"])[0]
                dP = np.abs(_sigmoid(zh + lo_q[0]) - _sigmoid(zh + lo[0]))
                np.maximum(self.lo_err_P, dP, out=self.lo_err_P)
            self.clip.add(f"{o}:lo", r[f"pre:{o}:lo"], bl["s_lo_out"], bl["z_lo_out"])
            # undithered pre-activation: minus the dither column's contribution w_col DQ(Q(d))
            xq = np.clip(np.rint(x[0, bl["col0"]:bl["col0"] + bl["rows"]].astype(np.float64) / gp.s_in) + gp.z_in,
                         QMIN, QMAX)
            dcontrib = bl["w_col"] * (xq - gp.z_in) * gp.s_in
            self.clip.add(o, r[f"pre:{o}"], bl["s_z"], bl["z_z"], r[f"pre:{o}"][0] - dcontrib)
        nm = gp.n_main
        name = "xa" if graph == "A" else "xb"
        self.clip.add(f"{name}:{'phi' if graph == 'A' else 'h'}", x[0, :nm], gp.s_in, gp.z_in, undithered_main)
        self.clip.add(f"{name}:dither", x[0, nm:], gp.s_in, gp.z_in)

    def step(self, phi: np.ndarray, tok: np.ndarray, u: np.ndarray) -> dict[str, np.ndarray]:
        phi = np.asarray(phi, np.float32).reshape(1, -1)
        u = np.asarray(u, np.float32).reshape(-1)
        # graph A input: dithered phi (float32, as the bench) and the dither columns
        phi_d = (phi + u[self.sl["phi"]] * np.float32(self.amp * self.s_phi32)).astype(np.float32)
        xa = np.concatenate([phi_d[0], self._d("loss_fc1", u), self._d("sched_lin", u)])[None].astype(np.float32)
        oa = self.backend("A", xa)
        f1, gs = self.bl["loss_fc1"], self.bl["sched_lin"]
        z1, c1 = self._z(f1, oa)
        zg, cg = self._z(gs, oa)
        h = np.tanh(z1)
        v = h + u[self.sl["loss_tanh"]].astype(np.float64) * (self.amp * self.s_h)
        code_h = np.clip(np.rint(v / self.s_h) + self.z_h, QMIN, QMAX)
        hq = ((code_h - self.z_h) * self.s_h).astype(np.float32)
        xb = np.concatenate([hq[0], self._d("loss_fc2", u)])[None].astype(np.float32)
        ob = self.backend("B", xb)
        f2 = self.bl["loss_fc2"]
        zP, cP = self._z(f2, ob)
        P = _sigmoid(zP)
        g = np.tanh(zg)
        rho, mu = self.head(phi, tok)
        if self.mirror is not None:
            self._mirror("A", xa, oa, self.a, phi[0])
            self.clip.add("h:software", v, self.s_h, self.z_h, h)
            self._mirror("B", xb, ob, self.b, hq[0])
            self.clip.steps += 1
        if self.trace is not None:
            self.trace.append({"xa": xa[0], "xb": xb[0], "z_fc1_code": c1[0], "z_g_code": cg[0],
                               "h_code": code_h[0], "z_P_code": cP[0], "z_fc1": z1[0], "z_g": zg[0], "z_P": zP[0],
                               "P": P[0], "g": g[0], "rho": rho[0], "mu": None if mu is None else mu[0]})
        self.n_steps += 1
        out = {"P": P, "g": g, "rho": rho}
        if mu is not None:
            out["mu"] = mu
        return out

    def step_fn(self, block: np.ndarray) -> tuple[Callable, list]:
        """``sfan_export.replay_profile`` step function over one replay's draws [T, 178] (and a call counter)."""
        counter = [0]

        def fn(feeds: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
            i = counter[0]
            counter[0] += 1
            return self.step(feeds["phi"], feeds["state_tokens"], block[i])

        return fn, counter


def make_driver(graph_a: str | Path | onnx.ModelProto, graph_b: str | Path | onnx.ModelProto, model,
                h_qparams: tuple[float, int], backend: str = "ort", with_mirror: bool = False,
                amp: float = AMP_E6) -> RealizationDriver:
    """Driver over two graph files: ``backend`` 'ort' (the files in onnxruntime) or 'torch' (the twin)."""
    a, b = GraphParams.from_model(graph_a), GraphParams.from_model(graph_b)
    twin = TorchRealization(a, b) if (with_mirror or backend == "torch") else None
    be = OrtBackend(graph_a, graph_b) if backend == "ort" else TorchBackend(twin)
    return RealizationDriver(a, b, FloatHead(model), D.draw_layout(model.cfg), be, h_qparams, amp,
                             twin if with_mirror else None)


# ------------------------------------------------------------------------------------------------
# the bench's E6 cell, intermediate codes (comparison on the same rows)
# ------------------------------------------------------------------------------------------------
@torch.no_grad()
def dithercell_intermediates(cell: D.DitherCell, phi: np.ndarray, u: np.ndarray) -> dict[str, np.ndarray]:
    """Codes and pre-rounding values of the bench cell's loss net and schedule for one row (E6-type configs): the
    dithered fc1 / sched / fc2 pre-activations (dither included) and their codes, the tanh output code."""
    p = torch.from_numpy(np.ascontiguousarray(phi, np.float32))
    uu = torch.from_numpy(np.ascontiguousarray(u, np.float32))

    def pre(k: str, z: torch.Tensor) -> torch.Tensor:
        uk = cell._u(k, uu)
        return z if uk is None else z + uk * cell.amp_s[k]

    def code(k: str, v: torch.Tensor) -> np.ndarray:
        s, zp = cell.scale64[k], cell.zp[k]
        return np.rint(v.double().numpy() / s) + zp

    x = cell._fq("phi", p, uu)
    phi_code = code("phi", x)
    z1p = pre("loss_fc1", Fn.linear(x, cell.W1, cell.b1))
    z1 = cell._fq("loss_fc1", Fn.linear(x, cell.W1, cell.b1), uu)
    hp = pre("loss_tanh", torch.tanh(z1))
    h = cell._fq("loss_tanh", torch.tanh(z1), uu)
    zPp = pre("loss_fc2", Fn.linear(h, cell.W2, cell.b2))
    zP = cell._fq("loss_fc2", Fn.linear(h, cell.W2, cell.b2), uu)
    zgp = pre("sched_lin", Fn.linear(x, cell.Ws, cell.bs))
    zg = cell._fq("sched_lin", Fn.linear(x, cell.Ws, cell.bs), uu)
    return {"phi_code": phi_code, "z_fc1_pre": z1p.double().numpy(), "z_fc1_code": code("loss_fc1", z1),
            "h_pre": hp.double().numpy(), "h_code": code("loss_tanh", h),
            "z_P_pre": zPp.double().numpy(), "z_P_code": code("loss_fc2", zP),
            "z_g_pre": zgp.double().numpy(), "z_g_code": code("sched_lin", zg)}


__all__: Sequence[str] = (
    "TwoTermGemm", "RealizationSpec", "build_spec", "lo_qparams_from_pool", "graph_model", "GraphParams",
    "TorchRealization", "FloatHead", "column_inputs", "OrtBackend", "TorchBackend", "RealizationDriver",
    "make_driver", "ClipCounter", "mac_counts", "dithercell_intermediates", "ptq_gemm_arrays", "file_md5",
)
