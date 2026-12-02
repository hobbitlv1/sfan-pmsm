"""Small ONNX / onnxruntime helpers shared by the export modules (graph inspection, opset hygiene, ORT runs).

Conventions used by every module of ``thermal.export``:

* models are batch 1 with static shapes; a *sample set* is a ``dict[name -> np.ndarray [N, ...]]`` whose arrays
  have the model's input/output shape with the batch axis replaced by the sample count N (a model input
  ``[1, 14]`` -> samples ``[N, 14]``); one sample is fed as ``x[i:i + 1]``.
* ORT sessions are single-threaded (deterministic) on the CPU provider. ``mode`` names the graph optimisation
  level: ``ORT_DISABLE_ALL`` (pure QDQ emulation in float, the host reference of ``stedgeai validate`` and "1 LSB" gate), ``ORT_ENABLE_BASIC``, ``ORT_ENABLE_EXTENDED``, ``ORT_ENABLE_ALL`` (fused
  QLinear int8 kernels, information only) and ``ORT_ENABLE_ALL_NO_QDQ_FUSION``.
"""

from __future__ import annotations

import collections
from pathlib import Path
from typing import Mapping

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper

TARGET_OPSET: int = 21
TARGET_IR: int = 10
QDQ_OPS: tuple[str, ...] = ("QuantizeLinear", "DequantizeLinear")

#: Attributes that define the graph structure beyond the op types (compared before/after every rewriting stage).
STRUCTURE_ATTRS: tuple[str, ...] = (
    "axis", "axes", "perm", "strides", "dilations", "kernel_shape", "transA", "transB", "pads", "group",
)

ORT_MODES: tuple[str, ...] = (
    "ORT_DISABLE_ALL", "ORT_ENABLE_BASIC", "ORT_ENABLE_EXTENDED", "ORT_ENABLE_ALL", "ORT_ENABLE_ALL_NO_QDQ_FUSION",
)


def load(model: onnx.ModelProto | str | Path) -> onnx.ModelProto:
    """Return ``model`` itself or the model loaded from a path."""
    return model if isinstance(model, onnx.ModelProto) else onnx.load(str(model))


# ------------------------------------------------------------------------------------------------
# Graph inspection
# ------------------------------------------------------------------------------------------------
def op_histogram(model: onnx.ModelProto | str | Path) -> dict[str, int]:
    """Node count per op type (``Constant`` nodes excluded), sorted by op type."""
    m = load(model)
    c = collections.Counter(n.op_type for n in m.graph.node if n.op_type != "Constant")
    return dict(sorted(c.items()))


def _schema_default(op_type: str, name: str, opset: int) -> object | None:
    """Default value of attribute ``name`` of a default-domain op (None if required / unknown)."""
    try:
        schema = onnx.defs.get_schema(op_type, opset, "")
    except Exception:  # noqa: BLE001 - unknown op / opset
        return None
    a = schema.attributes.get(name)
    if a is None or a.default_value.type == onnx.AttributeProto.UNDEFINED:
        return None
    v = onnx.helper.get_attribute_value(a.default_value)
    return tuple(v) if isinstance(v, (list, tuple)) else v


def structure_signature(model: onnx.ModelProto | str | Path) -> list[tuple]:
    """Sorted list of (op type, structural attributes) per node: equal signatures = same graph structure.

    Attributes equal to their schema default are dropped, so an explicitly written default (the ORT optimizer
    adds ``transA=0`` to Gemm) does not count as a change.
    """
    m = load(model)
    opset = next((o.version for o in m.opset_import if o.domain in ("", "ai.onnx")), TARGET_OPSET)
    sig = []
    for n in m.graph.node:
        if n.op_type == "Constant":
            continue
        attrs = []
        for a in n.attribute:
            if a.name in STRUCTURE_ATTRS:
                v = onnx.helper.get_attribute_value(a)
                v = tuple(v) if isinstance(v, (list, tuple)) else v
                if v != _schema_default(n.op_type, a.name, opset):
                    attrs.append((a.name, v))
        sig.append((n.op_type, tuple(sorted(attrs))))
    return sorted(sig)


def structure_diff(before: onnx.ModelProto | str | Path, after: onnx.ModelProto | str | Path) -> dict[str, list]:
    """Signature entries ``removed`` from / ``added`` to ``before`` (empty lists = same structure)."""
    a = collections.Counter(structure_signature(before))
    b = collections.Counter(structure_signature(after))
    return {"removed": sorted((a - b).elements()), "added": sorted((b - a).elements())}


def initializers(model: onnx.ModelProto) -> dict[str, np.ndarray]:
    """Initializer name -> numpy array."""
    return {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}


def consumers(model: onnx.ModelProto) -> dict[str, list[tuple[onnx.NodeProto, int]]]:
    """Tensor name -> [(consuming node, input index)]."""
    cons: dict[str, list[tuple[onnx.NodeProto, int]]] = collections.defaultdict(list)
    for n in model.graph.node:
        for i, t in enumerate(n.input):
            if t:
                cons[t].append((n, i))
    return cons


def producers(model: onnx.ModelProto) -> dict[str, onnx.NodeProto]:
    """Tensor name -> producing node."""
    return {o: n for n in model.graph.node for o in n.output}


def io_spec(model: onnx.ModelProto | str | Path) -> tuple[list[dict], list[dict]]:
    """(inputs, outputs) as ``[{"name", "shape", "dtype"}]`` in graph order (initializers excluded)."""
    m = load(model)

    def one(v: onnx.ValueInfoProto) -> dict:
        t = v.type.tensor_type
        return {"name": v.name, "shape": [int(d.dim_value) for d in t.shape.dim],
                "dtype": onnx.helper.tensor_dtype_to_np_dtype(t.elem_type).name}

    inits = {i.name for i in m.graph.initializer}
    return [one(v) for v in m.graph.input if v.name not in inits], [one(v) for v in m.graph.output]


def non_default_domain_ops(model: onnx.ModelProto) -> list[str]:
    """``op@domain`` of every node outside the default ONNX domain."""
    return sorted({f"{n.op_type}@{n.domain}" for n in model.graph.node if n.domain not in ("", "ai.onnx")})


def non_standard_ops(model: onnx.ModelProto) -> list[str]:
    """Op types that have no schema in the default ONNX domain (custom / contrib ops)."""
    return sorted({n.op_type for n in model.graph.node if not onnx.defs.has(n.op_type, "")})


# ------------------------------------------------------------------------------------------------
# Opset hygiene (IR 10 after the version converter; strip unused opset domains)
# ------------------------------------------------------------------------------------------------
def tidy_opsets(model: onnx.ModelProto) -> onnx.ModelProto:
    """Drop opset imports no node uses and raise ``ir_version`` to the minimum the opsets require (in place).

    torch's classic exporter writes IR 7 (right for opset 13); ``onnx.version_converter`` keeps IR 7 after moving
    to opset 21 although opset 21 needs IR >= 10. ``quant_pre_process`` (ORT optimizer) adds imports such as
    ``com.microsoft``, ``ai.onnx.ml`` or ``org.pytorch.aten`` that no node uses and a strict importer may reject.
    """
    used = {n.domain for n in model.graph.node}
    keep = [o for o in model.opset_import if o.domain in ("", "ai.onnx") or o.domain in used]
    del model.opset_import[:]
    model.opset_import.extend(keep)
    model.ir_version = max(model.ir_version, onnx.helper.find_min_ir_version_for(list(model.opset_import), True))
    return model


def assert_standard_onnx(model: onnx.ModelProto | str | Path, opset: int = TARGET_OPSET,
                         ir_version: int = TARGET_IR) -> None:
    """Assert opset imports == [("", opset)], IR == ``ir_version`` and only standard default-domain ops."""
    m = load(model)
    imports = [(o.domain, o.version) for o in m.opset_import]
    if imports != [("", opset)]:
        raise AssertionError(f"opset imports {imports} != [('', {opset})]")
    if m.ir_version != ir_version:
        raise AssertionError(f"ir_version {m.ir_version} != {ir_version}")
    bad = non_default_domain_ops(m) + non_standard_ops(m)
    if bad:
        raise AssertionError(f"non-standard ops: {bad}")


def check_model(model: onnx.ModelProto) -> None:
    """``onnx.checker`` with full (shape-inference) check."""
    onnx.checker.check_model(model, full_check=True)


# ------------------------------------------------------------------------------------------------
# onnxruntime
# ------------------------------------------------------------------------------------------------
def make_session(model: onnx.ModelProto | str | Path, mode: str = "ORT_DISABLE_ALL") -> ort.InferenceSession:
    """Single-threaded CPU session at optimisation level ``mode`` (see module docstring)."""
    if mode not in ORT_MODES:
        raise ValueError(f"unknown ORT mode {mode!r}; expected one of {ORT_MODES}")
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    level = "ORT_ENABLE_ALL" if mode == "ORT_ENABLE_ALL_NO_QDQ_FUSION" else mode
    so.graph_optimization_level = getattr(ort.GraphOptimizationLevel, level)
    if mode == "ORT_ENABLE_ALL_NO_QDQ_FUSION":
        so.add_session_config_entry("session.disable_quant_qdq", "1")
    src = model.SerializeToString() if isinstance(model, onnx.ModelProto) else str(model)
    return ort.InferenceSession(src, so, providers=["CPUExecutionProvider"])


def n_samples(samples: Mapping[str, np.ndarray]) -> int:
    """Common sample count N of a sample set (raises if the arrays disagree)."""
    ns = {k: int(np.shape(v)[0]) for k, v in samples.items()}
    if len(set(ns.values())) != 1:
        raise ValueError(f"sample sets of different length: {ns}")
    return next(iter(ns.values()))


def sample_feeds(samples: Mapping[str, np.ndarray]) -> list[dict[str, np.ndarray]]:
    """Split a sample set into batch-1 float32 feeds."""
    arrs = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in samples.items()}
    return [{k: v[i:i + 1] for k, v in arrs.items()} for i in range(n_samples(arrs))]


def run_samples(sess: ort.InferenceSession, samples: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Run every sample (batch 1) and stack the outputs: ``{output name: [N, ...]}``."""
    names = [o.name for o in sess.get_outputs()]
    acc: dict[str, list[np.ndarray]] = {n: [] for n in names}
    for feed in sample_feeds(samples):
        for n, v in zip(names, sess.run(names, feed)):
            acc[n].append(v)
    return {n: np.concatenate(v, axis=0) for n, v in acc.items()}


def output_lsb(model: onnx.ModelProto | str | Path) -> dict[str, float | None]:
    """Quantisation step of each graph output (scale of the DequantizeLinear producing it; None = float output)."""
    m = load(model)
    inits = initializers(m)
    prod = producers(m)
    res: dict[str, float | None] = {}
    for o in m.graph.output:
        p = prod.get(o.name)
        s = inits.get(p.input[1]) if p is not None and p.op_type == "DequantizeLinear" else None
        res[o.name] = float(s) if s is not None and s.size == 1 else None
    return res


def compare_arrays(ref: np.ndarray, test: np.ndarray, lsb: float | None = None) -> dict[str, float | None]:
    """max-abs, mean-abs, cosine (NaN if a vector is zero), relative max-abs and max-abs in LSB of ``lsb``."""
    a = np.asarray(ref, dtype=np.float64).ravel()
    b = np.asarray(test, dtype=np.float64).ravel()
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {np.shape(ref)} vs {np.shape(test)}")
    d = np.abs(a - b)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    ref_max = float(np.abs(a).max()) if a.size else 0.0
    max_abs = float(d.max()) if d.size else 0.0
    return {
        "max_abs": max_abs,
        "mean_abs": float(d.mean()) if d.size else 0.0,
        "cos": float(a @ b / denom) if denom > 0 else float("nan"),
        "ref_max_abs": ref_max,
        "rel_max_abs": max_abs / ref_max if ref_max > 0 else float("nan"),
        "lsb": lsb,
        "max_abs_lsb": max_abs / lsb if lsb else None,
    }
