#!/usr/bin/env python
"""The two headers of a model folder of the firmware (firmware/sfan/model/<name>/), from that model's export.

    python -I scripts/23_firmware_gen.py --model v3d_s0 [--check]
    python -I scripts/23_firmware_gen.py --model <name> --onnx <float32 ONNX cell> --header <constants header>
                                         [--out-dir <folder>] [--check]

A model folder holds exactly two files, found by the C sources through ``-Imodel/$(MODEL)``:

* ``sfan_constants.h``: a byte copy of the model's exported constants header (``*_constants.h``);
* ``sfan_cell_weights.h``: the weights of the plain-C network cell (firmware/sfan/sfan_cell_ref.c), generated from
  the model's float32 ONNX cell.

``MODELS`` names the known models with their ONNX file, constants header and ten-minute C test vectors (the vectors
are read by tests/test_firmware_host.py and scripts/23_board_replay.py takes the same table). ``--onnx``,
``--header`` and ``--out-dir`` override the table (a model outside the table needs both ``--onnx`` and
``--header``); the default folder is ``firmware/sfan/model/<name>``.

The graph is read with the ``onnx`` package and checked against the one topology the C code implements
(``TOPOLOGY``: 7 Gemm, 4 Tanh, 2 Sigmoid, 1 Add, in this order and with this wiring); any other graph stops the
script with an error, so a re-exported cell with a different structure cannot be compiled silently. The weights
header carries every weight with nine significant digits (each float32 value round-trips exactly), the md5 of the
ONNX file and ``SFAN_CELL_WEIGHTS_CRC32``: the CRC-32 (zlib) of the float32 little-endian bytes of all arrays in
header order. The output is deterministic (no time stamp, no path): ``--check`` regenerates both files in memory and
compares them byte by byte with the stored ones (exit code 1 when one differs or is missing).
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
import zlib
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from thermal.export.c_header import format_float  # noqa: E402

EXPORT = REPO_ROOT / "reports" / "export"
MODEL_ROOT = REPO_ROOT / "firmware" / "sfan" / "model"
#: The known models: name -> float32 ONNX cell, constants header, ten-minute C test vectors of the export.
MODELS: dict[str, dict[str, Path]] = {
    # the signed form, seed 0 (step 7b, scripts/07_export_sfan.py)
    "v3d_s0": {"onnx": EXPORT / "sfan_v3d_s0_fp32.onnx",
               "header": EXPORT / "sfan_v3d_s0_constants.h",
               "vectors": EXPORT / "sfan_v3d_s0_c_test_p60_10min.npz"},
    # the rpos form (non-negative copper residues), seed 0 (scripts/23_export_checkpoint.py --tag v3d_rpos)
    "v3d_rpos_s0": {"onnx": EXPORT / "rpos" / "sfan_v3d_rpos_s0_fp32.onnx",
                    "header": EXPORT / "rpos" / "sfan_v3d_rpos_s0_constants.h",
                    "vectors": EXPORT / "rpos" / "sfan_v3d_rpos_s0_c_test_p60_10min.npz"},
}
DEFAULT_MODEL = "v3d_rpos_s0"
CONSTANTS_FILE = "sfan_constants.h"
WEIGHTS_FILE = "sfan_cell_weights.h"

#: Graph inputs and outputs (name, width), in graph order.
INPUTS: tuple[tuple[str, int], ...] = (("phi", 14), ("state_tokens", 56))
OUTPUTS: tuple[tuple[str, int], ...] = (("P", 5), ("g", 8), ("rho", 4), ("mu", 1))

#: The node list sfan_cell_ref.c implements: (op, inputs, output). Graph inputs and outputs carry their own names;
#: upper-case names are the weight arrays of the header (prefix SFAN_CW_, suffix _W for the matrix, _B for the bias);
#: lower-case names are intermediate tensors (any name in the file, bound once).
TOPOLOGY: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("Gemm", ("phi", "LOSS_FC1"), "loss_pre"),
    ("Tanh", ("loss_pre",), "loss_hidden"),
    ("Gemm", ("loss_hidden", "LOSS_FC2"), "p_pre"),
    ("Sigmoid", ("p_pre",), "P"),
    ("Gemm", ("phi", "SCHED"), "g_pre"),
    ("Tanh", ("g_pre",), "g"),
    ("Gemm", ("phi", "HEAD_PHI"), "head_phi"),
    ("Gemm", ("state_tokens", "HEAD_TOK"), "head_tok"),
    ("Add", ("head_phi", "head_tok"), "head_pre"),
    ("Tanh", ("head_pre",), "head_hidden"),
    ("Gemm", ("head_hidden", "HEAD_RHO"), "rho_pre"),
    ("Tanh", ("rho_pre",), "rho"),
    ("Gemm", ("head_hidden", "HEAD_MU"), "mu_pre"),
    ("Sigmoid", ("mu_pre",), "mu"),
)
#: Gemm attributes the C code implements (Y = X W^T + b): anything else is refused.
GEMM_ATTRS: dict[str, float | int] = {"alpha": 1.0, "beta": 1.0, "transA": 0, "transB": 1}


class TopologyError(RuntimeError):
    """The ONNX graph is not the topology of sfan_cell_ref.c."""


def _dims(value_info) -> list[int]:
    return [d.dim_value if d.HasField("dim_value") else -1 for d in value_info.type.tensor_type.shape.dim]


def read_cell(path: Path) -> tuple[list[tuple[str, np.ndarray, np.ndarray, str]], int]:
    """Check the graph against ``TOPOLOGY`` and return the Gemm layers in node order as
    (header name, W [out, in] float32, b [out] float32, ONNX node name), and the number of weights."""
    model = onnx.load(str(path))
    g = model.graph
    if any(o.domain not in ("", "ai.onnx") for o in model.opset_import):
        raise TopologyError(f"unexpected opset domains {[o.domain for o in model.opset_import]}")
    init = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    graph_inputs = [i for i in g.input if i.name not in init]
    got_in = [(i.name, _dims(i)) for i in graph_inputs]
    got_out = [(o.name, _dims(o)) for o in g.output]
    if got_in != [(n, [1, w]) for n, w in INPUTS]:
        raise TopologyError(f"graph inputs {got_in}, expected {[(n, [1, w]) for n, w in INPUTS]}")
    if got_out != [(n, [1, w]) for n, w in OUTPUTS]:
        raise TopologyError(f"graph outputs {got_out}, expected {[(n, [1, w]) for n, w in OUTPUTS]}")
    if len(g.node) != len(TOPOLOGY):
        raise TopologyError(f"{len(g.node)} nodes, expected {len(TOPOLOGY)}: {[n.op_type for n in g.node]}")
    io_names = {n for n, _ in INPUTS} | {n for n, _ in OUTPUTS}
    width = {n: w for n, w in INPUTS}
    bound: dict[str, str] = {n: n for n in io_names}          # symbol -> tensor name in the file
    used_init: set[str] = set()
    layers: list[tuple[str, np.ndarray, np.ndarray, str]] = []

    def bind(sym: str, actual: str, is_output: bool) -> None:
        if sym in io_names:
            if actual != sym:
                raise TopologyError(f"tensor {actual!r} where the graph tensor {sym!r} is expected")
            return
        if actual in init or actual in io_names:
            raise TopologyError(f"intermediate {sym!r} bound to a graph input / output / initializer {actual!r}")
        if is_output:
            if sym in bound or actual in bound.values():
                raise TopologyError(f"intermediate {sym!r} ({actual!r}) produced twice")
            bound[sym] = actual
        elif bound.get(sym) != actual:
            raise TopologyError(f"node input {actual!r} is not the expected tensor {sym!r} ({bound.get(sym)!r})")

    for node, (op, syms_in, sym_out) in zip(g.node, TOPOLOGY):
        if node.op_type != op or node.domain not in ("", "ai.onnx"):
            raise TopologyError(f"node {node.name!r}: {node.op_type}, expected {op}")
        if len(node.output) != 1:
            raise TopologyError(f"node {node.name!r}: {len(node.output)} outputs")
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        if op == "Gemm":
            if len(node.input) != 3:
                raise TopologyError(f"Gemm {node.name!r}: {len(node.input)} inputs (needs A, B, C)")
            for k, v in attrs.items():
                if k not in GEMM_ATTRS or v != GEMM_ATTRS[k]:
                    raise TopologyError(f"Gemm {node.name!r}: attribute {k}={v!r} not implemented")
            if attrs.get("transB", 0) != 1:
                raise TopologyError(f"Gemm {node.name!r}: transB must be 1")
            x_sym, wname = syms_in
            bind(x_sym, node.input[0], False)
            w_name, b_name = node.input[1], node.input[2]
            for t in (w_name, b_name):
                if t not in init:
                    raise TopologyError(f"Gemm {node.name!r}: {t!r} is not an initializer")
                if t in used_init:
                    raise TopologyError(f"initializer {t!r} used twice")
                used_init.add(t)
            W, b = init[w_name], init[b_name]
            if W.dtype != np.float32 or b.dtype != np.float32:
                raise TopologyError(f"Gemm {node.name!r}: weights {W.dtype}/{b.dtype}, expected float32")
            n_in = width[x_sym]
            if W.ndim != 2 or W.shape[1] != n_in or b.shape != (W.shape[0],):
                raise TopologyError(f"Gemm {node.name!r}: W {W.shape}, b {b.shape} for an input of width {n_in}")
            if not (np.all(np.isfinite(W)) and np.all(np.isfinite(b))):
                raise TopologyError(f"Gemm {node.name!r}: non-finite weights")
            layers.append((wname, W, b, node.name))
            out_w = W.shape[0]
        else:
            if attrs:
                raise TopologyError(f"{op} {node.name!r}: attributes {attrs} not implemented")
            if len(node.input) != len(syms_in):
                raise TopologyError(f"{op} {node.name!r}: {len(node.input)} inputs, expected {len(syms_in)}")
            for s, a in zip(syms_in, node.input):
                bind(s, a, False)
            ws = {width[s] for s in syms_in}
            if len(ws) != 1:
                raise TopologyError(f"{op} {node.name!r}: inputs of different widths {ws}")
            out_w = ws.pop()
        bind(sym_out, node.output[0], True)
        if sym_out in width and width[sym_out] != out_w:
            raise TopologyError(f"{sym_out}: width {out_w}, already {width[sym_out]}")
        width[sym_out] = out_w
    for n, w in OUTPUTS:
        if width.get(n) != w:
            raise TopologyError(f"output {n}: computed width {width.get(n)}, expected {w}")
    unused = set(init) - used_init
    if unused:
        raise TopologyError(f"initializers not used by the implemented topology: {sorted(unused)}")
    n_weights = int(sum(W.size + b.size for _, W, b, _ in layers))
    return layers, n_weights


def _values(a: np.ndarray, per_line: int = 6) -> str:
    vals = [format_float(float(v)) for v in np.asarray(a, dtype=np.float32).reshape(-1)]
    return ",\n".join("    " + ", ".join(vals[i:i + per_line]) for i in range(0, len(vals), per_line))


def header_text(onnx_path: Path) -> str:
    """The full text of sfan_cell_weights.h for ``onnx_path``."""
    layers, n_weights = read_cell(onnx_path)
    md5 = hashlib.md5(onnx_path.read_bytes()).hexdigest()
    crc = 0
    for _, W, b, _ in layers:
        crc = zlib.crc32(np.ascontiguousarray(W, dtype="<f4").tobytes(), crc)
        crc = zlib.crc32(np.ascontiguousarray(b, dtype="<f4").tobytes(), crc)
    out = [
        "/* sfan_cell_weights.h -- generated by scripts/23_firmware_gen.py; do not edit.\n",
        f" * Weights of the float32 network cell {onnx_path.name} for the plain-C cell sfan_cell_ref.c.\n",
        " * Every layer is an ONNX Gemm with transB = 1: y[o] = sum_i W[o][i] x[i] + b[o], W stored row-major\n",
        " * [out][in]. The node list of the file was checked against the topology the C code implements.\n",
        " */\n",
        "#ifndef SFAN_CELL_WEIGHTS_H_\n#define SFAN_CELL_WEIGHTS_H_\n\n",
        f"#define SFAN_CELL_ONNX_FILE \"{onnx_path.name}\"\n",
        f"#define SFAN_CELL_ONNX_MD5 \"{md5}\"\n",
        f"#define SFAN_CELL_N_WEIGHTS {n_weights}\n",
        "/* CRC-32 (zlib polynomial) of the float32 little-endian bytes of the arrays below, in header order */\n",
        f"#define SFAN_CELL_WEIGHTS_CRC32 0x{crc:08X}u\n",
    ]
    for name, W, b, node_name in layers:
        p = f"SFAN_CW_{name}"
        out.append(f"\n/* {node_name}: W [{W.shape[0]}, {W.shape[1]}], b [{W.shape[0]}] */\n")
        out.append(f"#define {p}_OUT {W.shape[0]}\n#define {p}_IN {W.shape[1]}\n")
        out.append(f"static const float {p}_W[{W.size}] = {{\n{_values(W)}\n}};\n")
        out.append(f"static const float {p}_B[{b.size}] = {{\n{_values(b)}\n}};\n")
    out.append("\n#endif /* SFAN_CELL_WEIGHTS_H_ */\n")
    return "".join(out)


def model_paths(name: str, onnx_path: Path | None = None, header: Path | None = None) -> dict[str, Path]:
    """ONNX file and constants header of model ``name`` (the ``MODELS`` entry, overridden by the arguments given)."""
    entry = MODELS.get(name, {})
    paths = {"onnx": onnx_path or entry.get("onnx"), "header": header or entry.get("header")}
    missing = [k for k, v in paths.items() if v is None]
    if missing:
        raise KeyError(f"model {name!r} is not in MODELS ({', '.join(MODELS)}): give --{' and --'.join(missing)}")
    return paths


def model_files(onnx_path: Path, header: Path) -> dict[str, bytes]:
    """The two files of a model folder: {file name: content}."""
    for p in (onnx_path, header):
        if not p.is_file():
            raise FileNotFoundError(f"{p} not found")
    return {CONSTANTS_FILE: header.read_bytes(), WEIGHTS_FILE: header_text(onnx_path).encode("ascii")}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help=f"model name (known: {', '.join(MODELS)})")
    ap.add_argument("--onnx", type=Path, default=None, help="float32 ONNX cell (default: the MODELS entry)")
    ap.add_argument("--header", type=Path, default=None, help="constants header (default: the MODELS entry)")
    ap.add_argument("--out-dir", type=Path, default=None, help="model folder (default: firmware/sfan/model/<name>)")
    ap.add_argument("--check", action="store_true", help="compare with the stored files instead of writing")
    a = ap.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_]+", a.model):
        ap.error("--model takes letters, digits and underscores only")
    out_dir = a.out_dir if a.out_dir is not None else MODEL_ROOT / a.model
    try:
        paths = model_paths(a.model, a.onnx, a.header)
        files = model_files(paths["onnx"], paths["header"])
    except (KeyError, FileNotFoundError) as e:
        print(f"error: {e.args[0]}", file=sys.stderr)
        return 2
    except TopologyError as e:
        print(f"error: {paths['onnx']}: the graph is not the topology of sfan_cell_ref.c: {e}", file=sys.stderr)
        return 2
    source = {CONSTANTS_FILE: f"a byte copy of {paths['header'].name}",
              WEIGHTS_FILE: f"the header generated from {paths['onnx'].name}"}
    if a.check:
        ok = True
        for name, data in files.items():
            p = out_dir / name
            same = p.is_file() and p.read_bytes() == data
            ok = ok and same
            print(f"{p}: {'identical to' if same else 'DIFFERS from' if p.is_file() else 'MISSING, expected'} "
                  f"{source[name]}")
        return 0 if ok else 1
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (out_dir / name).write_bytes(data)
        print(f"wrote {out_dir / name} ({len(data)} bytes): {source[name]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
