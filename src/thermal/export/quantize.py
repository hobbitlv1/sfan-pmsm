"""Static int8 QDQ quantisation with onnxruntime (the specification recipe, verified in step 6a / §13).

Pipeline of :func:`quantize_qdq_int8`::

    fp32 ONNX (opset 21, from to_onnx.export_step_model)
      --quant_pre_process (ORT optimizer + shape inference); if the graph structure changed (e.g. Transposes
        pushed through a Softmax), redo with skip_optimization=True     -> <out stem>_fp32_pre.onnx
        (the graph that is actually quantised; node-name patterns are resolved on it)
      --quantize_static(QDQ, activations QInt8, weights QInt8, per_channel, MinMax | Percentile,
        extra_options {WeightSymmetric: True, ActivationSymmetric: False, QuantizeBias: True,
                       CalibMovingAverage: False, CalibTensorRangeSymmetric: False, CalibPercentile: p},
        op_types_to_quantize = ORT default list + Tanh)                  -> <out>.onnx
      --unused opset domains stripped, assert [("", 21)] + standard ops, onnx.checker
      --Q/DQ table + axis check (every per-channel Q/DQ on the channel axis of its consumer)

Notes (all verified with ORT 1.24):

* ORT's default ``op_types_to_quantize`` (QLinear + QDQ registries) lacks **Tanh**: a Tanh feeding a graph output
  would stay float (a float SW epoch on the N6). ``extra_op_types=('Tanh',)`` wraps it like Sigmoid.
* The Percentile calibrator defaults to a *symmetric* histogram (``CalibTensorRangeSymmetric`` = True: one
  |x| percentile for both tails), regardless of ``ActivationSymmetric``. ORT 1.24 then clips the thresholds to
  the observed [min, max], so one-signed tensors (Sigmoid, states in [0, 1]) still get an asymmetric range;
  for two-signed tensors only the larger tail is clipped. ``CalibTensorRangeSymmetric`` is set to False here so
  both tails are clipped at (100 - p) / 2 % each, matching the asymmetric-activation recipe.
* ORT removes Relu/Clip after a Q (folded into the zero-point) -- expected.
* Node / tensor names in ``nodes_to_exclude`` and ``tensor_quant_overrides`` refer to the preprocessed graph.
  Unknown names raise. When preprocessing may rename nodes, call :func:`preprocess_fp32` first, resolve names on
  its output, then quantise that file with ``preprocess=False``.
"""

from __future__ import annotations

import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import onnx
from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.quant_utils import compute_scale_zp, get_qmin_qmax_for_qType
from onnxruntime.quantization.registry import QDQRegistry, QLinearOpsRegistry
from onnxruntime.quantization.shape_inference import quant_pre_process

from thermal.export.onnx_utils import (
    QDQ_OPS,
    TARGET_OPSET,
    assert_standard_onnx,
    check_model,
    compare_arrays,
    consumers,
    initializers,
    io_spec,
    load,
    make_session,
    n_samples,
    op_histogram,
    run_samples,
    sample_feeds,
    structure_diff,
    structure_signature,
    tidy_opsets,
)

#: extra_options recipe (CalibPercentile is added for calibrate='percentile').
BASE_EXTRA_OPTIONS: dict[str, Any] = {
    "WeightSymmetric": True,
    "ActivationSymmetric": False,
    "QuantizeBias": True,
    "CalibMovingAverage": False,
    "CalibTensorRangeSymmetric": False,
}
CALIBRATION_METHODS: dict[str, CalibrationMethod] = {
    "minmax": CalibrationMethod.MinMax,
    "percentile": CalibrationMethod.Percentile,
}
WEIGHT_CONSUMERS: tuple[str, ...] = ("Conv", "ConvTranspose", "Gemm", "MatMul")
#: zero-point dtypes of the int8 recipe (int8 weights / activations, int32 biases).
INT8_ZP_DTYPES: tuple[Any, ...] = (np.int8, np.int32)
#: zero-point dtypes accepted for the 16-bit builds: int16 activations, int8 or int16 weights, int32
#: biases; uint16 / uint8 for activations written by other quantizers (e.g. the independent-engine cross-check).
A16_ZP_DTYPES: tuple[Any, ...] = (np.int8, np.uint8, np.int16, np.uint16, np.int32)
#: 16-bit-activation QDQ builds: weight type and per-channel flag. ``a16w8`` is the step-7b recipe
#: (``scripts/07_export_sfan.py: quantize_a16``, int8 weights per channel); ``a16w16`` has int16 weights per tensor.
A16_BUILDS: dict[str, tuple[QuantType, bool]] = {
    "a16w8": (QuantType.QInt8, True),
    "a16w16": (QuantType.QInt16, False),
}


def default_op_types_to_quantize(extra: Iterable[str] = ("Tanh",)) -> list[str]:
    """ORT's default op list (QLinear + QDQ registries) plus ``extra`` (sorted, unique)."""
    return sorted(set(QLinearOpsRegistry) | set(QDQRegistry) | set(extra))


class SampleReader(CalibrationDataReader):
    """Calibration reader over a sample set ``{input name: [N, ...]}`` (batch-1 feeds, rewindable)."""

    def __init__(self, samples: Mapping[str, np.ndarray]) -> None:
        self._feeds = sample_feeds(samples)
        self._it = iter(self._feeds)

    def get_next(self) -> dict[str, np.ndarray] | None:
        return next(self._it, None)

    def rewind(self) -> None:
        self._it = iter(self._feeds)

    def __len__(self) -> int:
        return len(self._feeds)


def _check_samples(model: onnx.ModelProto, samples: Mapping[str, np.ndarray]) -> None:
    inputs, _ = io_spec(model)
    for i in inputs:
        if i["name"] not in samples:
            raise KeyError(f"no samples for model input {i['name']!r}")
        got = tuple(np.shape(samples[i["name"]])[1:])
        if got != tuple(i["shape"][1:]):
            raise ValueError(f"samples for {i['name']!r} have per-sample shape {got}, model expects {i['shape'][1:]}")
    n_samples({i["name"]: samples[i["name"]] for i in inputs})


# ------------------------------------------------------------------------------------------------
# preprocessing with structure guard
# ------------------------------------------------------------------------------------------------
@dataclass
class PreprocessResult:
    """Outcome of :func:`preprocess_fp32`."""

    path: Path
    optimized: bool
    note: str
    ops: dict[str, int]
    max_abs_vs_input: float | None = None


def _run_pre_process(model: onnx.ModelProto, out_path: Path, skip_optimization: bool) -> onnx.ModelProto:
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "in.onnx"
        onnx.save(model, str(src))
        quant_pre_process(str(src), str(out_path), skip_optimization=skip_optimization,
                          skip_onnx_shape=False, skip_symbolic_shape=False)
    m = tidy_opsets(onnx.load(str(out_path)))
    check_model(m)
    onnx.save(m, str(out_path))
    return m


def preprocess_fp32(fp32_onnx: str | Path, out_path: str | Path,
                    check_samples: Mapping[str, np.ndarray] | None = None) -> PreprocessResult:
    """``quant_pre_process`` with a structure guard (retry with ``skip_optimization=True`` if it rewrote the graph).

    ``check_samples`` (optional): also report max |ORT(preprocessed) - ORT(input)| on them (ORT_DISABLE_ALL).
    """
    out_path = Path(out_path)
    src = load(fp32_onnx)
    sig = structure_signature(src)
    m = _run_pre_process(src, out_path, skip_optimization=False)
    optimized, note = True, "quant_pre_process: optimization + shape inference (structure unchanged)"
    if structure_signature(m) != sig:
        note = (f"quant_pre_process optimization changed the structure ({structure_diff(src, m)}); "
                "redone with skip_optimization=True")
        m = _run_pre_process(src, out_path, skip_optimization=True)
        optimized = False
        if structure_signature(m) != sig:
            raise AssertionError(f"quant_pre_process changed the structure even with skip_optimization: "
                                 f"{op_histogram(src)} -> {op_histogram(m)}")
    assert_standard_onnx(m, src.opset_import[0].version, m.ir_version)
    res = PreprocessResult(out_path, optimized, note, op_histogram(m))
    if check_samples is not None:
        a = run_samples(make_session(src, "ORT_DISABLE_ALL"), check_samples)
        b = run_samples(make_session(m, "ORT_DISABLE_ALL"), check_samples)
        res.max_abs_vs_input = max(compare_arrays(a[k], b[k])["max_abs"] for k in a)
    return res


def resolve_node_patterns(model: onnx.ModelProto | str | Path, patterns: Sequence[str],
                          require_each: bool = True) -> list[str]:
    """Names of the nodes matching any regex in ``patterns`` (``re.search``), in graph order.

    ``require_each``: raise if a pattern matches no node (a renamed graph must not silently quantise the
    attention block).
    """
    names = [n.name for n in load(model).graph.node]
    out: list[str] = []
    for p in patterns:
        rx = re.compile(p)
        hit = [n for n in names if rx.search(n)]
        if require_each and not hit:
            raise ValueError(f"exclusion pattern {p!r} matches no node")
        out += [n for n in hit if n not in out]
    return [n for n in names if n in out]


# ------------------------------------------------------------------------------------------------
# quantisation
# ------------------------------------------------------------------------------------------------
@dataclass
class QuantizeResult:
    """Outcome of :func:`quantize_qdq_int8`."""

    int8_path: Path
    fp32_pre_path: Path
    preprocess: PreprocessResult | None
    settings: dict[str, Any]
    nodes_to_exclude: list[str]
    ops: dict[str, int]
    qdq_rows: list[dict] = field(default_factory=list)
    qdq_problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def axis_check_passed(self) -> bool:
        return not self.qdq_problems


def quantize_qdq_int8(
    fp32_onnx: str | Path,
    calib_samples: Mapping[str, np.ndarray],
    out_path: str | Path,
    per_channel: bool = True,
    calibrate: str = "minmax",
    percentile: float = 99.999,
    nodes_to_exclude: Sequence[str] | None = None,
    tensor_quant_overrides: Mapping[str, list[dict]] | None = None,
    extra_op_types: Iterable[str] = ("Tanh",),
    *,
    exclude_patterns: Sequence[str] = (),
    preprocess: bool = True,
    check_axes: bool = True,
) -> QuantizeResult:
    """Quantise ``fp32_onnx`` to int8 QDQ at ``out_path`` (the specification recipe; see module docstring).

    Parameters
    ----------
    calib_samples : ``{input name: [N, ...]}`` calibration set (e.g. from :func:`make_calibration_set`).
    calibrate : ``'minmax'`` or ``'percentile'`` (with ``percentile``; ranges asymmetric in both cases).
    nodes_to_exclude : node names kept in float (resolved on the preprocessed graph).
    tensor_quant_overrides : ORT ``TensorQuantOverrides`` (e.g. from :func:`shared_scale_override`).
    extra_op_types : op types added to ORT's default ``op_types_to_quantize``.
    exclude_patterns : regexes resolved with :func:`resolve_node_patterns` on the preprocessed graph and added
        to ``nodes_to_exclude`` (each must match at least one node).
    preprocess : run :func:`preprocess_fp32` first (output ``<out stem>_fp32_pre.onnx``); False quantises
        ``fp32_onnx`` as is.
    check_axes : raise ``AssertionError`` if :func:`check_qdq_axes` finds a problem.
    """
    if calibrate not in CALIBRATION_METHODS:
        raise ValueError(f"calibrate must be one of {sorted(CALIBRATION_METHODS)}, got {calibrate!r}")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _check_samples(load(fp32_onnx), calib_samples)
    pre: PreprocessResult | None = None
    if preprocess:
        pre = preprocess_fp32(fp32_onnx, out_path.with_name(out_path.stem + "_fp32_pre.onnx"))
        src_path = pre.path
    else:
        src_path = Path(fp32_onnx)
    src = load(src_path)

    node_names = {n.name for n in src.graph.node}
    exclude = list(nodes_to_exclude or [])
    if exclude_patterns:
        exclude += [n for n in resolve_node_patterns(src, exclude_patterns) if n not in exclude]
    missing = [n for n in exclude if n not in node_names]
    if missing:
        raise ValueError(f"nodes to exclude not in the (preprocessed) graph: {missing}")
    tensors = {t for n in src.graph.node for t in list(n.input) + list(n.output)} | {i.name for i in src.graph.input}
    if tensor_quant_overrides:
        unknown = [t for t in tensor_quant_overrides if t not in tensors]
        if unknown:
            raise ValueError(f"TensorQuantOverrides for unknown tensors: {unknown}")

    extra = dict(BASE_EXTRA_OPTIONS)
    if calibrate == "percentile":
        extra["CalibPercentile"] = float(percentile)
    if tensor_quant_overrides:
        extra["TensorQuantOverrides"] = {k: [dict(d) for d in v] for k, v in tensor_quant_overrides.items()}
    op_types = default_op_types_to_quantize(extra_op_types)
    quantize_static(
        str(src_path), str(out_path), SampleReader({k: calib_samples[k] for k in [i["name"] for i in io_spec(src)[0]]}),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=op_types,
        per_channel=per_channel,
        reduce_range=False,
        calibrate_method=CALIBRATION_METHODS[calibrate],
        nodes_to_exclude=exclude,
        extra_options=extra,
    )
    m = tidy_opsets(onnx.load(str(out_path)))
    check_model(m)
    onnx.save(m, str(out_path))
    assert_standard_onnx(m, src.opset_import[0].version if src.opset_import else TARGET_OPSET, m.ir_version)

    rows = qdq_table(m)
    problems = [f"{r['node']}: {r['status']}" for r in rows if r["status"] != "ok"]
    settings = {
        "format": "QDQ", "activation_type": "QInt8", "weight_type": "QInt8", "per_channel": per_channel,
        "reduce_range": False, "calibrate": calibrate, "percentile": percentile if calibrate == "percentile" else None,
        "extra_options": {k: v for k, v in extra.items() if k != "TensorQuantOverrides"},
        "tensor_quant_overrides": sorted(tensor_quant_overrides) if tensor_quant_overrides else [],
        "op_types_to_quantize": op_types, "extra_op_types": sorted(set(extra_op_types)),
        "n_calib": n_samples(calib_samples),
    }
    res = QuantizeResult(out_path, src_path, pre, settings, exclude, op_histogram(m), rows, problems,
                         degenerate_scales(m))
    if check_axes and problems:
        raise AssertionError("Q/DQ axis check failed:\n" + "\n".join(problems))
    return res


# ------------------------------------------------------------------------------------------------
# 16-bit activations: a16w8 (step 7b) and a16w16
# ------------------------------------------------------------------------------------------------
def quantize_qdq_a16(
    fp32_pre: str | Path,
    calib_samples: Mapping[str, np.ndarray],
    out_path: str | Path,
    weights: str = "a16w8",
    *,
    tensor_quant_overrides: Mapping[str, list[dict]] | None = None,
    exclude_patterns: Sequence[str] = (),
    extra_op_types: Iterable[str] = ("Tanh",),
    check: bool = True,
) -> QuantizeResult:
    """QDQ build with 16-bit activations (QInt16, asymmetric, MinMax) from the *preprocessed* fp32 graph.

    ``weights``: ``'a16w8'`` = int8 weights per channel -- exactly the step-7b ``quantize_a16`` recipe of
    ``scripts/07_export_sfan.py`` (same reader, op list incl. Tanh, :data:`BASE_EXTRA_OPTIONS`, input overrides as
    float32; byte-identical output); ``'a16w16'`` = int16 weights per tensor (symmetric, zero point 0), everything
    else unchanged. Biases are int32 (``QuantizeBias``); onnxruntime may widen a weight scale when the
    int32 bias would overflow, which :func:`weight_range_use` reports. ``fp32_pre`` is quantised as is (no
    preprocessing: pass the ``<stem>_fp32_pre.onnx`` of :func:`preprocess_fp32`); the output is not rewritten after
    ``quantize_static`` (read-only checks only). ``check``: raise ``AssertionError`` if a Q/DQ row is not ``ok`` or a
    weight / activation zero point has the wrong dtype.
    """
    if weights not in A16_BUILDS:
        raise ValueError(f"weights must be one of {sorted(A16_BUILDS)}, got {weights!r}")
    wtype, per_channel = A16_BUILDS[weights]
    fp32_pre, out_path = Path(fp32_pre), Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    src = load(fp32_pre)
    _check_samples(src, calib_samples)
    exclude = resolve_node_patterns(src, exclude_patterns) if exclude_patterns else []
    tensors = {t for n in src.graph.node for t in list(n.input) + list(n.output)} | {i.name for i in src.graph.input}
    unknown = [t for t in (tensor_quant_overrides or {}) if t not in tensors]
    if unknown:
        raise ValueError(f"TensorQuantOverrides for unknown tensors: {unknown}")
    ov = {k: [{kk: np.float32(vv) for kk, vv in d.items()} for d in v] for k, v in (tensor_quant_overrides or {}).items()}
    op_types = default_op_types_to_quantize(extra_op_types)
    names = [i["name"] for i in io_spec(src)[0]]
    quantize_static(str(fp32_pre), str(out_path), SampleReader({k: calib_samples[k] for k in names}),
                    quant_format=QuantFormat.QDQ, activation_type=QuantType.QInt16, weight_type=wtype,
                    op_types_to_quantize=op_types, per_channel=per_channel, reduce_range=False,
                    calibrate_method=CalibrationMethod.MinMax, nodes_to_exclude=exclude,
                    extra_options={**BASE_EXTRA_OPTIONS, "TensorQuantOverrides": ov})
    m = load(out_path)
    check_model(m)
    assert_standard_onnx(m, src.opset_import[0].version if src.opset_import else TARGET_OPSET, m.ir_version)
    rows = qdq_table(m, zp_dtypes=A16_ZP_DTYPES)
    want = {"weight": "int8" if wtype == QuantType.QInt8 else "int16", "activation": "int16", "bias": "int32"}
    problems = [f"{r['node']}: {r['status']}" for r in rows if r["status"] != "ok"]
    problems += [f"{r['node']}: {r['role']} zero-point dtype {r['zero_point_dtype']} != {want[r['role']]}"
                 for r in rows if r["role"] in want and r["zero_point_dtype"] not in (None, want[r["role"]])]
    settings = {
        "format": "QDQ", "build": weights, "activation_type": "QInt16",
        "weight_type": "QInt8" if wtype == QuantType.QInt8 else "QInt16", "per_channel": per_channel,
        "reduce_range": False, "calibrate": "minmax",
        "extra_options": dict(BASE_EXTRA_OPTIONS),
        "tensor_quant_overrides": sorted(ov), "op_types_to_quantize": op_types,
        "extra_op_types": sorted(set(extra_op_types)), "n_calib": n_samples({k: calib_samples[k] for k in names}),
    }
    res = QuantizeResult(out_path, fp32_pre, None, settings, exclude, op_histogram(m), rows, problems,
                         degenerate_scales(m))
    if check and problems:
        raise AssertionError("Q/DQ check of the 16-bit build failed:\n" + "\n".join(problems))
    return res


def weight_range_use(model: onnx.ModelProto | str | Path) -> list[dict]:
    """Per constant weight DequantizeLinear: max |q| over each channel vs the type's qmax (127 / 32767).

    A symmetric MinMax weight scale is max|W| / qmax, so max |q| == qmax on every channel; a smaller value means
    the scale was widened (e.g. onnxruntime's adjustment of the weight scale for an int32 bias that would
    overflow). An all-zero weight tensor (scale 1) shows 0 and ``all_zero`` True. Keys: node, tensor, dtype, mode,
    qmax, min_channel_use (min over channels of max|q| / qmax), widened (any non-zero channel below 1).
    """
    m = load(model)
    inits = initializers(m)
    cons = consumers(m)
    out = []
    for n in m.graph.node:
        if n.op_type != "DequantizeLinear" or n.input[0] not in inits:
            continue
        if not any(c.op_type in WEIGHT_CONSUMERS and i == 1 for c, i in cons.get(n.output[0], [])):
            continue
        q = inits[n.input[0]]
        qmax = float(np.iinfo(q.dtype).max)
        scale = inits[n.input[1]]
        axis = next((int(a.i) for a in n.attribute if a.name == "axis"), 1)
        qa = np.abs(q.astype(np.int64))
        if scale.size > 1:
            ax = axis + q.ndim if axis < 0 else axis
            per = np.moveaxis(qa, ax, 0).reshape(q.shape[ax], -1).max(axis=1) / qmax
        else:
            per = np.array([qa.max() / qmax])
        nz = per[per > 0]
        out.append({"node": n.name, "tensor": n.input[0], "dtype": str(q.dtype),
                    "mode": "per-channel" if scale.size > 1 else "per-tensor", "qmax": int(qmax),
                    "min_channel_use": float(nz.min()) if nz.size else 0.0, "all_zero": bool(nz.size == 0),
                    "widened": bool(nz.size and nz.min() < 1.0 - 0.5 / qmax)})
    return out


# ------------------------------------------------------------------------------------------------
# Q/DQ table and axis check
# ------------------------------------------------------------------------------------------------
def expected_channel_axis(consumer: onnx.NodeProto, idx: int, rank: int) -> int | None:
    """Channel axis a per-channel Q/DQ of a constant feeding input ``idx`` of ``consumer`` must use.

    Conv W [Cout, Cin/g, ...] and bias -> 0; ConvTranspose W [Cin, Cout/g, ...] -> 1; Gemm B -> 0 if transB
    (torch Linear: [N, K]) else 1 ([K, N]), C -> 0; MatMul constant B [..., K, N] -> rank - 1 (2-D: axis 1).
    """
    op = consumer.op_type
    if op == "Conv" and idx in (1, 2):
        return 0
    if op == "ConvTranspose":
        return 1 if idx == 1 else 0 if idx == 2 else None
    if op == "Gemm":
        if idx == 1:
            trans_b = next((a.i for a in consumer.attribute if a.name == "transB"), 0)
            return 0 if trans_b else 1
        if idx == 2:
            return 0
    if op == "MatMul" and idx == 1:
        return rank - 1
    return None


def qdq_table(onnx_path: onnx.ModelProto | str | Path, *,
              zp_dtypes: Sequence[Any] = INT8_ZP_DTYPES) -> list[dict]:
    """One row per QuantizeLinear / DequantizeLinear node.

    ``zp_dtypes``: accepted zero-point dtypes (default: the int8 recipe, int8 + int32 biases; the 16-bit builds pass :data:`A16_ZP_DTYPES`). Q/DQ nodes of any domain are listed (onnxruntime's ``com.microsoft``
    Q/DQ included, as written by other quantizers).

    Keys: node, op (Q/DQ), role (weight / bias / const-operand / activation), tensor, const, data_shape,
    scale_shape, zero_point_dtype, mode (per-tensor / per-channel), axis, expected_axis, consumers
    (``Op[input index]`` of the node output), final_consumers (for a Q: the consumers of its DQ), status
    (``ok`` or a failure message).
    """
    m = load(onnx_path)
    inits = initializers(m)
    cons = consumers(m)
    rows = []
    for n in m.graph.node:
        if n.op_type not in QDQ_OPS:
            continue
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
        scale = inits.get(n.input[1])
        zp = inits.get(n.input[2]) if len(n.input) > 2 and n.input[2] else None
        data = inits.get(n.input[0])
        per_channel = scale is not None and scale.size > 1
        rank = data.ndim if data is not None else None
        axis = int(attrs.get("axis", 1))
        if per_channel and rank is not None and axis < 0:
            axis += rank
        down = cons.get(n.output[0], [])
        final = down
        if n.op_type == "QuantizeLinear":
            final = [cd for c, _ in down if c.op_type == "DequantizeLinear" for cd in cons.get(c.output[0], [])]
        expected = None
        if per_channel and rank is not None and down:
            exps = {expected_channel_axis(c, i, rank) for c, i in down}
            expected = exps.pop() if len(exps) == 1 else None
        status = "ok"
        if per_channel:
            if data is None:
                status = "FAIL: per-channel Q/DQ on a non-constant tensor"
            elif expected is None:
                status = f"FAIL: unknown channel axis for consumer(s) {[c.op_type for c, _ in down]}"
            elif axis != expected:
                status = f"FAIL: axis {axis} != channel axis {expected} of {down[0][0].op_type}"
            elif scale.size != data.shape[axis]:
                status = f"FAIL: len(scale) {scale.size} != shape[axis] {data.shape[axis]}"
        odd = [k for k in ("block_size", "output_dtype", "precision") if attrs.get(k, 0) not in (0, None)]
        if attrs.get("saturate", 1) != 1:
            odd.append("saturate")
        if odd:
            status = f"FAIL: non-default attributes {odd}"
        allowed = tuple(np.dtype(t) for t in zp_dtypes)
        if zp is not None and zp.dtype not in allowed:
            status = (f"FAIL: zero-point dtype {zp.dtype} (expected int8, int32 for biases)"
                      if allowed == tuple(np.dtype(t) for t in INT8_ZP_DTYPES)
                      else f"FAIL: zero-point dtype {zp.dtype} (expected one of {[str(t) for t in allowed]})")
        is_weight = data is not None and any(c.op_type in WEIGHT_CONSUMERS and i == 1 for c, i in down)
        if is_weight and zp is not None and np.any(zp != 0):
            status = "FAIL: weight zero-point != 0 (WeightSymmetric expected)"
        role = ("weight" if is_weight else "bias" if data is not None and data.dtype == np.int32
                else "const-operand" if data is not None else "activation")
        rows.append({
            "node": n.name, "op": "Q" if n.op_type == "QuantizeLinear" else "DQ", "role": role,
            "tensor": n.input[0], "const": data is not None,
            "data_shape": list(data.shape) if data is not None else None,
            "scale_shape": list(scale.shape) if scale is not None else None,
            "zero_point_dtype": str(zp.dtype) if zp is not None else None,
            "mode": "per-channel" if per_channel else "per-tensor",
            "axis": axis if per_channel else None, "expected_axis": expected,
            "consumers": [f"{c.op_type}[{i}]" for c, i in down] or ["<graph output>"],
            "final_consumers": [f"{c.op_type}[{i}]" for c, i in final] or ["<graph output>"],
            "status": status,
        })
    return rows


def check_qdq_axes(onnx_path: onnx.ModelProto | str | Path, *,
                   zp_dtypes: Sequence[Any] = INT8_ZP_DTYPES) -> list[dict]:
    """Assert every Q/DQ row of :func:`qdq_table` is ``ok`` (per-channel on the consumer's channel axis, weight
    zero-points 0, zero-point dtypes in ``zp_dtypes`` (default int8/int32), no non-default attributes); return the
    rows."""
    rows = qdq_table(onnx_path, zp_dtypes=zp_dtypes)
    problems = [f"{r['node']}: {r['status']}" for r in rows if r["status"] != "ok"]
    if problems:
        raise AssertionError("Q/DQ axis check failed:\n" + "\n".join(problems))
    return rows


def format_qdq_table(rows: Sequence[dict]) -> str:
    """Fixed-width text rendering of :func:`qdq_table` rows."""
    hdr = (f"{'node':40s} {'op':2s} {'role':13s} {'tensor':36s} {'zp':5s} {'data_shape':12s} {'scale':6s} "
           f"{'mode':11s} {'axis':4s} {'exp':3s} {'consumers':20s} status")
    lines = [hdr, "-" * len(hdr)]
    for r in rows:
        ax = "-" if r["axis"] is None else str(r["axis"])
        ex = "-" if r["expected_axis"] is None else str(r["expected_axis"])
        lines.append(f"{r['node'][:40]:40s} {r['op']:2s} {r['role']:13s} {r['tensor'][:36]:36s} "
                     f"{str(r['zero_point_dtype'])[:5]:5s} {str(r['data_shape'] or '-')[:12]:12s} "
                     f"{str(r['scale_shape'])[:6]:6s} {r['mode']:11s} {ax:4s} {ex:3s} "
                     f"{','.join(r['final_consumers'])[:20]:20s} {r['status']}")
    return "\n".join(lines)


def degenerate_scales(model: onnx.ModelProto | str | Path) -> list[str]:
    """Warnings for per-tensor Q nodes with scale 1 and zero-point 0: ORT's result for a zero calibration range
    (a constant activation, e.g. an untrained zero-initialised schedule or readout)."""
    m = load(model)
    inits = initializers(m)
    out = []
    for n in m.graph.node:
        if n.op_type != "QuantizeLinear":
            continue
        s = inits.get(n.input[1])
        z = inits.get(n.input[2]) if len(n.input) > 2 and n.input[2] else None
        if s is not None and s.size == 1 and float(s) == 1.0 and (z is None or int(z) == 0):
            out.append(f"{n.input[0]}: scale 1 / zero-point 0 (zero calibration range: constant tensor?)")
    return out


def tensor_qparams(model: onnx.ModelProto | str | Path, tensor: str) -> tuple[float, int] | None:
    """(scale, zero_point) of the per-tensor QuantizeLinear quantising ``tensor``, or None."""
    m = load(model)
    inits = initializers(m)
    for n in m.graph.node:
        if n.op_type == "QuantizeLinear" and n.input[0] == tensor:
            s, z = inits.get(n.input[1]), inits.get(n.input[2]) if len(n.input) > 2 else None
            if s is not None and s.size == 1:
                return float(s), int(z) if z is not None else 0
    return None


# ------------------------------------------------------------------------------------------------
# shared-scale overrides for residual Adds (reported N6 int8 Add bug, probe P4b)
# ------------------------------------------------------------------------------------------------
def tensor_ranges(onnx_path: onnx.ModelProto | str | Path, tensor_names: Sequence[str],
                  samples: Mapping[str, np.ndarray]) -> dict[str, tuple[float, float]]:
    """Min / max of (intermediate) tensors over a sample set (fp32 graph, ORT_DISABLE_ALL); initializers are read
    directly."""
    m = load(onnx_path)
    m = onnx.ModelProto.FromString(m.SerializeToString())
    inits = initializers(m)
    out = {t: (float(inits[t].min()), float(inits[t].max())) for t in tensor_names if t in inits}
    todo = [t for t in tensor_names if t not in inits]
    if todo:
        existing = {o.name for o in m.graph.output}
        vi = {v.name: v for v in m.graph.value_info}
        for t in todo:
            if t not in existing:
                m.graph.output.append(vi[t] if t in vi else onnx.helper.make_empty_tensor_value_info(t))
        res = run_samples(make_session(m, "ORT_DISABLE_ALL"), samples)
        out.update({t: (float(res[t].min()), float(res[t].max())) for t in todo})
    return {t: out[t] for t in tensor_names}


def shared_scale_override(onnx_path: str | Path, add_node_names: Sequence[str],
                          calib_samples: Mapping[str, np.ndarray]) -> tuple[dict[str, list[dict]], list[dict]]:
    """``TensorQuantOverrides`` forcing one (scale, zero-point) on both inputs of each listed Add.

    The shared parameters come from the union (incl. 0) of the operands' calibrated ranges, computed with ORT's
    ``compute_scale_zp`` for asymmetric int8 -- the plan's work-around for the reported N6 int8 residual-Add bug
    (unequal operand scales). ``onnx_path`` must be the graph that will be quantised (the preprocessed one).
    Returns (overrides, info rows).
    """
    m = load(onnx_path)
    nodes = {n.name: n for n in m.graph.node}
    qmin, qmax = get_qmin_qmax_for_qType(onnx.TensorProto.INT8, reduce_range=False, symmetric=False)
    overrides: dict[str, list[dict]] = {}
    info = []
    for name in add_node_names:
        if name not in nodes or nodes[name].op_type != "Add":
            raise ValueError(f"{name!r} is not an Add node of the graph")
        ins = [t for t in nodes[name].input]
        rng = tensor_ranges(m, ins, calib_samples)
        rmin = min(0.0, min(r[0] for r in rng.values()))
        rmax = max(0.0, max(r[1] for r in rng.values()))
        zp, scale = compute_scale_zp(np.array(rmin, dtype=np.float32), np.array(rmax, dtype=np.float32),
                                     qmin, qmax, symmetric=False)
        q = {"scale": np.array(scale, dtype=np.float32), "zero_point": np.array(zp, dtype=np.int8)}
        for t in ins:
            if t in overrides and (overrides[t][0]["scale"] != q["scale"] or overrides[t][0]["zero_point"] != q["zero_point"]):
                raise ValueError(f"tensor {t!r} feeds several Adds with different shared scales")
            overrides[t] = [q]
        info.append({"add": name, "tensors": ins, "ranges": rng, "rmin": rmin, "rmax": rmax,
                     "scale": float(scale), "zero_point": int(zp)})
    return overrides, info


# ------------------------------------------------------------------------------------------------
# stratified calibration set
# ------------------------------------------------------------------------------------------------
@dataclass
class CalibrationSet:
    """Selected calibration samples: ``arrays`` ``{name: [n, ...]}``, the pool ``indices`` (-1 for extra rows)
    and the count per stratum."""

    arrays: dict[str, np.ndarray]
    indices: np.ndarray
    counts: dict[str, int]


def make_calibration_set(
    pool: Mapping[str, np.ndarray],
    n: int,
    key: np.ndarray | None = None,
    top_frac: float = 0.05,
    top_share: float = 0.25,
    extremes: bool = True,
    extra_rows: Mapping[str, np.ndarray] | None = None,
    seed: int = 0,
) -> CalibrationSet:
    """Stratified calibration samples from a pool of per-step cell inputs ``{name: [M, ...]}``.

    Strata, in this order (without repetition):

    1. **extremes** -- for every input element (channel), the pool rows holding its minimum and maximum, so
       MinMax ranges equal the pool's per-channel ranges (always kept, even if they exceed ``n``);
    2. **top** -- ``round(top_share n)`` rows drawn uniformly from the top ``top_frac`` of ``key`` [M] (e.g. the
       rotor temperature or the copper-loss proxy: the hot operating points that set the peak error);
    3. **uniform** -- the remaining rows drawn uniformly from the rest of the pool;
    4. **extra_rows** -- synthetic rows appended as is (e.g. exact physical full-scale +-1 rows so that each
       input scale equals the physical full scale); index -1.

    Deterministic for a given ``seed``; all arrays are returned as float32.
    """
    m = n_samples(pool)
    rng = np.random.default_rng(seed)
    chosen: list[int] = []
    seen = np.zeros(m, dtype=bool)

    def take(idx: Iterable[int]) -> int:
        k = 0
        for i in idx:
            if not seen[i]:
                seen[i] = True
                chosen.append(int(i))
                k += 1
        return k

    counts = {"extremes": 0, "top": 0, "uniform": 0, "extra": 0}
    if extremes:
        ext: list[int] = []
        for v in pool.values():
            flat = np.asarray(v).reshape(m, -1)
            ext += list(np.argmin(flat, axis=0)) + list(np.argmax(flat, axis=0))
        counts["extremes"] = take(sorted(set(int(i) for i in ext)))
    if key is not None and top_share > 0:
        key = np.asarray(key).reshape(-1)
        if key.shape[0] != m:
            raise ValueError(f"key has {key.shape[0]} rows, pool has {m}")
        thr = np.quantile(key, 1.0 - top_frac)
        cand = np.flatnonzero((key >= thr) & ~seen)
        k = min(len(cand), max(0, int(round(top_share * n))), max(0, n - len(chosen)))
        counts["top"] = take(rng.choice(cand, size=k, replace=False)) if k else 0
    rest = np.flatnonzero(~seen)
    k = min(len(rest), max(0, n - len(chosen)))
    counts["uniform"] = take(rng.choice(rest, size=k, replace=False)) if k else 0
    idx = np.array(chosen, dtype=np.int64)
    arrays = {name: np.asarray(v)[idx].astype(np.float32) for name, v in pool.items()}
    if extra_rows is not None:
        n_extra = n_samples(extra_rows)
        if set(extra_rows) != set(pool):
            raise ValueError(f"extra_rows keys {sorted(extra_rows)} != pool keys {sorted(pool)}")
        arrays = {name: np.concatenate([a, np.asarray(extra_rows[name], dtype=np.float32)], axis=0)
                  for name, a in arrays.items()}
        idx = np.concatenate([idx, -np.ones(n_extra, dtype=np.int64)])
        counts["extra"] = n_extra
    return CalibrationSet(arrays, idx, counts)
