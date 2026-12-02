"""Per-step cell ONNX export (the specification recipe, verified in step 6a / §13).

Pipeline of :func:`export_step_model`::

    torch nn.Module (eval, batch 1, static shapes, float32)
      --torch.onnx.export(dynamo=False, opset_version=13, do_constant_folding=True, external_data=False)
                                                                        -> <name>_opset13.onnx (kept as fallback)
      --onnx.version_converter.convert_version(., 21)
      --ir_version raised to 10, unused opset-import domains stripped
      --assert opset imports == [("", 21)] and only standard default-domain ops
      --onnx.checker (full_check)
      --onnxsim, kept only if the graph structure is unchanged (op histogram + structural attributes)
                                                                        -> <name>.onnx
      --ORT (ORT_DISABLE_ALL and ORT_ENABLE_ALL) vs torch on N random inputs (max-abs per output)
                                                                        -> <name>.meta.json

The module is model-agnostic: any ``nn.Module`` whose ``forward(*inputs)`` returns a tensor or a tuple of tensors
works. ``example_inputs`` is an ordered ``dict[name -> tensor [1, ...]]``; its order must be the positional
order of ``forward`` (the values are passed positionally, the keys become the ONNX input names). Optional
``None`` outputs (e.g. absent parts of a model variant) are dropped before export without changing the
module scope names (the classic exporter names nodes after the module path, e.g. ``/head/MatMul_2``, and the
quantisation exclusion patterns rely on those names).
"""

from __future__ import annotations

import copy
import hashlib
import json
import platform
import tempfile
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from thermal.export.onnx_utils import (
    TARGET_OPSET,
    assert_standard_onnx,
    check_model,
    compare_arrays,
    io_spec,
    make_session,
    op_histogram,
    run_samples,
    structure_diff,
    tidy_opsets,
)

EXPORT_OPSET: int = 13
FLOAT_CHECK_MODES: tuple[str, ...] = ("ORT_DISABLE_ALL", "ORT_ENABLE_ALL")


@dataclass
class ExportResult:
    """What :func:`export_step_model` produced and measured."""

    path: Path
    meta_path: Path
    opset13_path: Path | None
    inputs: list[dict]
    outputs: list[dict]
    ops: dict[str, int]
    simplified: bool
    notes: list[str] = field(default_factory=list)
    float_check: dict[str, Any] = field(default_factory=dict)

    @property
    def max_abs(self) -> float:
        """Worst |ORT - torch| over outputs, samples and ORT modes."""
        return float(self.float_check.get("max_abs", float("nan")))


# ------------------------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------------------------
def tool_versions() -> dict[str, str]:
    """Versions of the export toolchain (pin them)."""
    v = {"python": platform.python_version(), "torch": torch.__version__, "onnx": onnx.__version__,
         "onnxruntime": ort.__version__, "numpy": np.__version__}
    try:
        import onnxsim

        v["onnxsim"] = str(onnxsim.__version__)
    except ImportError:  # pragma: no cover - onnxsim is in the project venv
        v["onnxsim"] = "missing"
    return v


def md5(path: str | Path) -> str:
    """MD5 of a file (for meta files and manifests)."""
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def _as_tuple(out: Any) -> tuple:
    return tuple(out) if isinstance(out, (tuple, list)) else (out,)


def drop_none_outputs(module: nn.Module) -> nn.Module:
    """Shallow copy of ``module`` whose forward drops ``None`` entries of the returned tuple.

    The copy shares parameters and submodules with ``module`` and keeps the module hierarchy (no wrapper
    scope), so the exported node names are the same as for ``module`` itself.
    """
    cls = module.__class__

    class _NoNone(cls):  # type: ignore[misc, valid-type]
        def forward(self, *args: Any) -> tuple:
            return tuple(o for o in _as_tuple(cls.forward(self, *args)) if o is not None)

    _NoNone.__name__ = cls.__name__
    _NoNone.__qualname__ = cls.__qualname__
    out = copy.copy(module)
    out.__class__ = _NoNone
    return out


def random_samples(example_inputs: Mapping[str, torch.Tensor], n: int, seed: int = 0,
                   low: float = -1.0, high: float = 1.0) -> dict[str, np.ndarray]:
    """Sample set ``{name: [n, ...]}`` drawn U[low, high]; row 0 is the example input itself."""
    rng = np.random.default_rng(seed)
    out = {}
    for name, t in example_inputs.items():
        shape = tuple(t.shape)
        x = rng.uniform(low, high, size=(n,) + shape[1:]).astype(np.float32)
        x[0] = t.detach().cpu().numpy().reshape(shape[1:])
        out[name] = x
    return out


def torch_outputs(module: nn.Module, samples: Mapping[str, np.ndarray], output_names: Sequence[str]
                  ) -> dict[str, np.ndarray]:
    """Run ``module`` sample by sample (batch 1, no grad) on a sample set; ``{output: [N, ...]}``."""
    names = list(samples)
    n = len(next(iter(samples.values())))
    acc: dict[str, list[np.ndarray]] = {o: [] for o in output_names}
    with torch.no_grad():
        for i in range(n):
            outs = _as_tuple(module(*[torch.from_numpy(np.ascontiguousarray(samples[k][i:i + 1], np.float32))
                                      for k in names]))
            for o, v in zip(output_names, outs):
                acc[o].append(v.detach().cpu().numpy())
    return {o: np.concatenate(v, axis=0) for o, v in acc.items()}


def export_torchscript(module: nn.Module, args: tuple, input_names: Sequence[str], output_names: Sequence[str],
                       path: str | Path, opset: int = EXPORT_OPSET) -> list[str]:
    """Classic TorchScript exporter (not dynamo), constant folding, static shapes; returns the warnings."""
    notes: list[str] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with torch.no_grad():
            torch.onnx.export(
                module, args, str(path),
                dynamo=False,
                opset_version=opset,
                do_constant_folding=True,
                external_data=False,
                export_params=True,
                input_names=list(input_names),
                output_names=list(output_names),
                training=torch.onnx.TrainingMode.EVAL,
                dynamic_axes=None,
            )
    for w in caught:
        msg = f"{w.category.__name__}: {str(w.message).splitlines()[0][:160]}"
        if msg not in notes:
            notes.append(msg)
    return notes


def convert_to_target(model: onnx.ModelProto, opset: int = TARGET_OPSET) -> onnx.ModelProto:
    """Version-convert to ``opset``, raise IR, strip unused domains, assert standard ops, run the checker."""
    m = tidy_opsets(onnx.version_converter.convert_version(model, opset))
    ir = onnx.helper.find_min_ir_version_for([onnx.helper.make_opsetid("", opset)], True)
    assert_standard_onnx(m, opset, ir)
    check_model(m)
    return m


def simplify_guarded(model: onnx.ModelProto, allow_removed_ops: Sequence[str] = ()
                     ) -> tuple[onnx.ModelProto, bool, str]:
    """onnxsim, accepted only if it leaves the graph structure and the I/O unchanged.

    Returns (model to use, simplified?, note). The structure check compares the sorted (op type, structural
    attributes) list -- which contains the node-type histogram -- before and after. ``allow_removed_ops``
    (default none) lists op types onnxsim may *remove* (e.g. ``Reshape`` for no-op reshapes at batch 1).
    """
    try:
        import onnxsim
    except ImportError:  # pragma: no cover
        return model, False, "onnxsim not installed: unsimplified graph kept"
    try:
        simp, ok = onnxsim.simplify(model)
    except Exception as exc:  # noqa: BLE001 - onnxsim raises plain exceptions on unsupported graphs
        return model, False, f"onnxsim failed ({type(exc).__name__}: {exc}); unsimplified graph kept"
    if not ok:
        return model, False, "onnxsim could not validate its result; unsimplified graph kept"
    simp = tidy_opsets(simp)
    if io_spec(simp) != io_spec(model):
        return model, False, "onnxsim changed the graph I/O; unsimplified graph kept"
    diff = structure_diff(model, simp)
    if diff["added"] or diff["removed"]:
        if diff["added"] or any(op not in allow_removed_ops for op, _ in diff["removed"]):
            return model, False, (f"onnxsim changed the graph structure ({op_histogram(model)} -> "
                                  f"{op_histogram(simp)}; diff {diff}); unsimplified graph kept")
        check_model(simp)
        return simp, True, f"onnxsim applied; removed allowed ops {diff['removed']}"
    check_model(simp)
    return simp, True, "onnxsim applied (structure unchanged)"


# ------------------------------------------------------------------------------------------------
# main entry point
# ------------------------------------------------------------------------------------------------
def export_step_model(
    module: nn.Module,
    example_inputs: Mapping[str, torch.Tensor],
    path: str | Path,
    opset_target: int = TARGET_OPSET,
    input_names: Sequence[str] | None = None,
    output_names: Sequence[str] | None = None,
    *,
    simplify: bool = True,
    allow_removed_ops: Sequence[str] = (),
    check_samples: Mapping[str, np.ndarray] | None = None,
    n_check: int = 16,
    check_seed: int = 0,
    check_range: tuple[float, float] = (-1.0, 1.0),
    atol: float | None = 1e-5,
    keep_opset13: bool = True,
) -> ExportResult:
    """Export a per-step ``nn.Module`` to ``path`` (ONNX opset ``opset_target``) with the verified recipe.

    Parameters
    ----------
    module : the per-step cell; put in eval mode here. Parameters are not modified.
    example_inputs : ordered ``{name: tensor [1, ...]}`` in ``forward``'s positional order (float32, batch 1).
    path : output ``.onnx`` file; ``<stem>.meta.json`` (and ``<stem>_opset13.onnx``) are written next to it.
    input_names : ONNX input names (default: the keys of ``example_inputs``).
    output_names : ONNX output names, one per (non-None) returned tensor (default ``output_<i>``).
    simplify : run the guarded onnxsim stage.
    allow_removed_ops : op types the onnxsim stage may remove (default none: any structure change -> fallback).
    check_samples : ``{ONNX input name: [N, ...]}`` inputs for the ORT-vs-torch float check (default:
        ``n_check`` samples drawn U[``check_range``] with ``check_seed``, row 0 = the example input).
    atol : raise ``AssertionError`` if the worst |ORT - torch| exceeds it (None: report only). The meta file is
        written before raising.
    keep_opset13 : keep the raw opset-13 exporter output next to ``path``.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(example_inputs)
    in_names = list(input_names) if input_names is not None else keys
    if len(in_names) != len(keys):
        raise ValueError(f"{len(in_names)} input names for {len(keys)} example inputs")
    for k, t in example_inputs.items():
        if t.dtype != torch.float32 or t.ndim < 1 or t.shape[0] != 1:
            raise ValueError(f"example input {k!r} must be float32 with batch 1, got {t.dtype} {tuple(t.shape)}")
    module = module.eval()
    args = tuple(example_inputs[k] for k in keys)
    with torch.no_grad():
        raw_out = _as_tuple(module(*args))
    notes: list[str] = []
    if any(o is None for o in raw_out):
        module = drop_none_outputs(module)
        notes.append(f"dropped {sum(o is None for o in raw_out)} None output(s) of the module")
        raw_out = tuple(o for o in raw_out if o is not None)
    out_names = list(output_names) if output_names is not None else [f"output_{i}" for i in range(len(raw_out))]
    if len(out_names) != len(raw_out):
        raise ValueError(f"{len(out_names)} output names for {len(raw_out)} module outputs")

    # ---- export (opset 13) -> opset target -------------------------------------------------------
    with tempfile.TemporaryDirectory() as td:
        p13 = path.with_name(path.stem + "_opset13.onnx") if keep_opset13 else Path(td) / "opset13.onnx"
        notes += export_torchscript(module, args, in_names, out_names, p13, EXPORT_OPSET)
        m13 = onnx.load(str(p13))
        check_model(m13)
        model = convert_to_target(m13, opset_target)
        if [i["name"] for i in io_spec(model)[0]] != in_names or [o["name"] for o in io_spec(model)[1]] != out_names:
            raise AssertionError(f"exported I/O names {io_spec(model)} differ from {in_names} / {out_names}")
        simplified = False
        if simplify:
            model, simplified, note = simplify_guarded(model, allow_removed_ops)
            notes.append(note)
        assert_standard_onnx(model, opset_target, model.ir_version)
        onnx.save(model, str(path))

        # ---- float check: ORT vs torch (and the opset-13 graph) ------------------------------------
        if check_samples is None:
            rs = random_samples(example_inputs, n_check, check_seed, *check_range)
            samples = {n: rs[k] for n, k in zip(in_names, keys)}
        else:
            samples = {n: np.asarray(check_samples[n], dtype=np.float32) for n in in_names}
        ref = torch_outputs(module, samples, out_names)          # dict order = forward's positional order
        check: dict[str, Any] = {"n_samples": len(next(iter(samples.values()))), "modes": {}}
        for mode in FLOAT_CHECK_MODES:
            got = run_samples(make_session(path, mode), samples)
            check["modes"][mode] = {o: compare_arrays(ref[o], got[o])["max_abs"] for o in out_names}
        got13 = run_samples(make_session(p13, "ORT_DISABLE_ALL"), samples)
        got = run_samples(make_session(path, "ORT_DISABLE_ALL"), samples)
        check["opset13_vs_final_max_abs"] = max(compare_arrays(got13[o], got[o])["max_abs"] for o in out_names)
        check["max_abs"] = max(v for per in check["modes"].values() for v in per.values())
        check["atol"] = atol
        check["passed"] = atol is None or check["max_abs"] <= atol

    inputs, outputs = io_spec(model)
    meta_path = path.with_name(path.stem + ".meta.json")
    res = ExportResult(path=path, meta_path=meta_path, opset13_path=p13 if keep_opset13 else None,
                       inputs=inputs, outputs=outputs, ops=op_histogram(model), simplified=simplified,
                       notes=notes, float_check=check)
    write_meta(res, model)
    if not check["passed"]:
        raise AssertionError(f"ORT vs torch max-abs {check['max_abs']:.3e} > atol {atol:.1e} ({check['modes']})")
    return res


def write_meta(res: ExportResult, model: onnx.ModelProto) -> Path:
    """Write ``<stem>.meta.json``: I/O names/shapes/dtypes, op histogram, recipe, float check, versions."""
    meta = {
        "file": res.path.name,
        "md5": md5(res.path),
        "inputs": res.inputs,
        "outputs": res.outputs,
        "op_histogram": res.ops,
        "n_nodes": len(model.graph.node),
        "opset_import": [[o.domain, o.version] for o in model.opset_import],
        "ir_version": model.ir_version,
        "recipe": {
            "export": f"torch.onnx.export(dynamo=False, opset_version={EXPORT_OPSET}, do_constant_folding=True, "
                      "external_data=False), eval, batch 1, static shapes",
            "convert": "onnx.version_converter -> target opset, IR raised, unused opset domains stripped, "
                       "onnx.checker(full_check)",
            "onnxsim": "applied" if res.simplified else "not applied",
        },
        "opset13_file": res.opset13_path.name if res.opset13_path is not None else None,
        "notes": res.notes,
        "float_check": res.float_check,
        "versions": tool_versions(),
    }
    res.meta_path.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    return res.meta_path
