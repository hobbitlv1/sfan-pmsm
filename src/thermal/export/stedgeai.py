"""ST Edge AI Core (``stedgeai``) command templates and report parsers for the STM32N6 builds.

Builds (the specification step 8):

* ``m55_fp32``   -- the fp32 cell on the Cortex-M55 only (no ``--st-neural-art``): float reference;
* ``m55_int8``   -- the int8 QDQ cell on the M55 only: bit-exact with onnxruntime per community reports, the
  correctness reference that separates quantisation error from NPU miscompilation;
* ``npu_hybrid`` -- A-int8-hybrid: the int8 part on the Neural-ART NPU, the float attention/head as SW epochs.

Flags marked [verified] were read in the 4.1.0 docs or seen in the captured Developer Cloud (DC) terminals of the
probes (``probes/cloud_reports/``). Compiler (atonn) options cannot be passed through the DC: typed as
``--atonnOptions.<flag>`` they are silently dropped (DC run log) -> the mismatch ladder runs on the CLI
with a custom Neural-ART profile. The parsers read both the condensed DC captures (``|``-joined fields, ``#``
comment headers) and the CLI-style layout (space-aligned tables) seen in the later captures.
"""

from __future__ import annotations

import collections
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

CORE_VERSION: str = "4.1.0"
TARGET: str = "stm32n6"
#: I/O flags for quantised models [verified, command_line_interface.html]: keep float I/O (the M55 owns the float
#: state and features) and NCHW inputs (no transposition of the golden data).
IO_FLAGS_QUANTIZED: str = "--input-data-type float32 --output-data-type float32 --inputs-ch-position chfirst"
#: fp32 models already have float I/O; only the layout flag is passed.
IO_FLAGS_FLOAT: str = "--inputs-ch-position chfirst"
#: Neural-ART compiler (atonn) options of the DC "Default Configuration", captured in the P1h analyze terminal
#: (the DC UI "epoch controller" tick box was off, yet --enable-epoch-controller was still passed -- twice).
DC_DEFAULT_ATONN_OPTIONS: str = ("--native-float --cache-maintenance --Ocache-opt --enable-virtual-mem-pools --Os "
                                 "--Oauto-sched --enable-epoch-controller --optimization 3 --Omax-ca-pipe 4")
DEFAULT_MEMORY_POOL: str = "./mpools/stm32n6.mpool"


#: Passed by the DC to analyze / validate of every Neural-ART run (all probe captures); meaning not documented
#: in what was read -- kept on the NPU build so the CLI reproduces the cloud results.
DC_NPU_EXTRA: str = "--optimize.export_hybrid True"


@dataclass(frozen=True)
class Build:
    """One deployment build: which ONNX artefact it uses and whether the NPU is enabled."""

    name: str
    model_key: str          # "fp32" | "int8" (the deployed QDQ model: hybrid by default, see configs/export/n6.yaml)
    npu: bool
    io_flags: str
    description: str


BUILDS: dict[str, Build] = {
    "m55_fp32": Build("m55_fp32", "fp32", False, IO_FLAGS_FLOAT,
                      "fp32 cell on the Cortex-M55 only (no --st-neural-art): float reference"),
    "m55_int8": Build("m55_int8", "int8", False, IO_FLAGS_QUANTIZED,
                      "the deployed int8 QDQ cell on the M55 only: correctness reference for the NPU build"),
    "npu_hybrid": Build("npu_hybrid", "int8", True, f"{IO_FLAGS_QUANTIZED} {DC_NPU_EXTRA}",
                        "A-int8-hybrid: int8 part on the Neural-ART NPU, float attention/head as M55 SW epochs"),
}

_COMMON = "--model {model} --target {target}{npu} {io} --name {name} --workspace {workspace} --output {output}"
#: Command templates; ``{npu}`` is ``NPU_FLAG`` for NPU builds and empty otherwise.
TEMPLATES: dict[str, str] = {
    "analyze": "stedgeai analyze " + _COMMON,
    "generate": "stedgeai generate " + _COMMON,
    "validate": "stedgeai validate " + _COMMON + " --mode target -d {desc} -vi {valio}",
}
NPU_FLAG: str = " --st-neural-art {profile}@{profile_json}"


def render_command(kind: str, build: str | Build, model: str | Path, *, name: str = "network",
                   workspace: str = "st_ai_ws", output: str = "st_ai_output", profile: str = "default",
                   profile_json: str = "user_neuralart.json", desc: str = "serial:921600",
                   valio: str | Path | None = None, extra: str = "") -> str:
    """One ``stedgeai`` command line for ``kind`` in {analyze, generate, validate} and a build of ``BUILDS``.

    ``validate`` requires ``valio`` (a ``-vi`` npz of REAL windows: random inputs hide errors). Leave the
    C name at ``network`` for validation [verified].
    """
    if kind not in TEMPLATES:
        raise ValueError(f"kind must be one of {sorted(TEMPLATES)}")
    b = BUILDS[build] if isinstance(build, str) else build
    if kind == "validate" and valio is None:
        raise ValueError("validate needs a -vi file of real windows (valio=...)")
    npu = NPU_FLAG.format(profile=profile, profile_json=profile_json) if b.npu else ""
    cmd = TEMPLATES[kind].format(model=model, target=TARGET, npu=npu, io=b.io_flags, name=name,
                                 workspace=workspace, output=output, desc=desc, valio=valio)
    return f"{cmd} {extra}".strip()


# ------------------------------------------------------------------------------------------------
# mismatch ladder
# ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class LadderStep:
    """One rung of the NPU mismatch ladder: compiler options to set (value None = boolean flag) or remove."""

    name: str
    set: tuple[tuple[str, str | None], ...] = ()
    remove: tuple[str, ...] = ()
    note: str = ""


MISMATCH_LADDER: tuple[LadderStep, ...] = (
    LadderStep("base", note="profile options as shipped / used by the DC"),
    LadderStep("disable_hw_softmax", set=(("--disable-hw-softmax", None),),
               note="Softmax HW expansion is 'not bit-true' (4.1 docs) [verified option]"),
    LadderStep("disable_hw_matmul", set=(("--disable-hw-matmul", None),),
               note="activation x activation MatMul on SW [verified option]"),
    LadderStep("disable_dilation_split", set=(("--disable-dilation-split", None),),
               note="new in 4.1; only matters for dilated convs (fallback trunk) [verified option]"),
    LadderStep("no_epoch_controller", remove=("--enable-epoch-controller",),
               note="per-epoch granularity / rules out the epoch controller; needs a custom profile on the CLI"),
    LadderStep("optimization_1", set=(("--optimization", "1"),), note="lower compiler optimisation level"),
    LadderStep("optimization_0", set=(("--optimization", "0"),), note="no compiler optimisation"),
)


def parse_options(options: str) -> dict[str, str | None]:
    """Ordered, de-duplicated ``{--flag: value or None}`` from an option string (a value is a non ``--`` token)."""
    toks = options.split()
    out: dict[str, str | None] = {}
    i = 0
    while i < len(toks):
        t = toks[i]
        if not t.startswith("-"):
            raise ValueError(f"unexpected token {t!r} in options {options!r}")
        if i + 1 < len(toks) and not toks[i + 1].startswith("-"):
            out[t] = toks[i + 1]
            i += 2
        else:
            out[t] = None
            i += 1
    return out


def format_options(opts: Mapping[str, str | None]) -> str:
    """Inverse of :func:`parse_options`."""
    return " ".join(k if v is None else f"{k} {v}" for k, v in opts.items())


def ladder_options(base: str, step: LadderStep) -> str:
    """Compiler options of ``step`` applied to ``base`` (duplicates in ``base`` removed)."""
    opts = parse_options(base)
    for k in step.remove:
        opts.pop(k, None)
    for k, v in step.set:
        opts[k] = v
    return format_options(opts)


def neural_art_profiles(base_options: str = DC_DEFAULT_ATONN_OPTIONS, steps: Sequence[LadderStep] = MISMATCH_LADDER,
                        memory_pool: str = DEFAULT_MEMORY_POOL) -> dict[str, Any]:
    """Custom Neural-ART profile JSON (``--st-neural-art <step>@<file>.json``) with one profile per ladder step.

    Layout [verified, stneuralart_getting_started.html]: ``{"Globals": {}, "Profiles": {name: {"memory_pool",
    "options"}}}``. Copy the default options of the *installed* ``user_neuralart.json`` into ``base_options`` when
    they differ from the DC capture (``--native-float`` is mandatory on the N6).
    """
    return {"Globals": {}, "Profiles": {s.name: {"memory_pool": memory_pool,
                                                 "options": ladder_options(base_options, s)} for s in steps}}


def write_neural_art_profiles(path: str | Path, **kw: Any) -> Path:
    """Write :func:`neural_art_profiles` as JSON."""
    path = Path(path)
    path.write_text(json.dumps(neural_art_profiles(**kw), indent=1) + "\n", encoding="utf-8")
    return path


def ladder_commands(kind: str, model: str | Path, profile_json: str = "ladder_neuralart.json",
                    steps: Sequence[LadderStep] = MISMATCH_LADDER, **kw: Any) -> dict[str, str]:
    """``{step name: command}`` for the NPU build, one profile of ``profile_json`` per step."""
    return {s.name: render_command(kind, "npu_hybrid", model, profile=s.name, profile_json=profile_json, **kw)
            for s in steps}


def dc_extra_cli() -> str:
    """Text for the DC "Extra Command Line Interface Arguments" field: the I/O flags only.

    Verified in the DC batch run (``probes/cloud_reports/run_log.md``): ``--atonnOptions.disable-hw-
    softmax`` / ``disable-hw-matmul`` typed there are silently dropped (absent from the stedgeai and atonn command
    lines, identical epoch tables), and unticking "epoch controller" still passes ``--enable-epoch-controller``.
    The mismatch ladder therefore needs the CLI with a custom profile (:func:`neural_art_profiles`).
    """
    return IO_FLAGS_QUANTIZED


# ------------------------------------------------------------------------------------------------
# report parsers
# ------------------------------------------------------------------------------------------------
def _num(s: str) -> float:
    return float(s.replace(",", ""))


def _int(s: str) -> int:
    return int(s.replace(",", ""))


def _clean(text: str) -> str:
    """Drop ``#`` comment lines (DC capture headers carry decoy numbers such as the UI MACC)."""
    return "\n".join(ln for ln in text.splitlines() if not ln.lstrip().startswith("#"))


def _search(pattern: str, text: str, conv: Any = str, flags: int = 0) -> Any:
    m = re.search(pattern, text, flags)
    return conv(m.group(1)) if m else None


def _io(text: str, kind: str) -> list[dict]:
    rows = {}
    for m in re.finditer(rf"\b{kind}\s+(\d+)/(\d+)\s*:\s*'([^']+)',\s*(\w+)\(([\dx]*)\)", text):
        rows[int(m.group(1))] = {"name": m.group(3), "dtype": m.group(4),
                                 "shape": [int(d) for d in m.group(5).split("x") if d]}
    return [rows[k] for k in sorted(rows)]


_EPOCH_PIPE = re.compile(r"^\s*\|\s*(epoch_(\d+)|epochs\s+(\d+)\s*->\s*(\d+)|<no executed epochs>)\s*\|"
                         r"\s*([A-Za-z/\-]+)\s*\|\s*(.*?)\s*\|\s*$")
_EPOCH_PLAIN = re.compile(r"^\s*epoch\s+(\d+)\s+-?(SW|HW|EC|HYBRID|HYB)-?\s*(?:\(\s*(.*?)\s*\))?\s*$")


def parse_epoch_table(text: str) -> list[dict]:
    """Epoch rows: ``{"epochs", "first", "last", "type", "op", "executed"}`` (``|``-table or plain layout)."""
    rows = []
    for ln in _clean(text).splitlines():
        m = _EPOCH_PIPE.match(ln)
        if m:
            label, single, a, b, typ, op = m.groups()
            first = int(single) if single else int(a) if a else None
            last = int(single) if single else int(b) if b else None
            rows.append({"epochs": label, "first": first, "last": last, "type": typ.upper(),
                         "op": op or None, "executed": label != "<no executed epochs>"})
            continue
        m = _EPOCH_PLAIN.match(ln)
        if m:
            k = int(m.group(1))
            typ = "HYBRID" if m.group(2) in ("HYB", "HYBRID") else m.group(2)
            rows.append({"epochs": f"epoch_{k}", "first": k, "last": k, "type": typ, "op": m.group(3) or None,
                         "executed": True})
    return rows


def parse_analyze_report(text: str) -> dict[str, Any]:
    """Fields of a ``stedgeai analyze`` terminal / report.

    Returns core/compiler versions, model_fmt, params, macc, weights/activations/ram (bytes), inputs/outputs
    (name, dtype, shape), memory usage line, FLASH / RAM totals of the target summary (bytes; RT share), epoch
    counts (total / sw / hybrid / hw / ec_blobs), the epoch table, ``sw_epoch_ops`` (op -> count over SW epochs),
    ``float_sw_ops``, ``qdq_sw_epochs`` (Q/DQ conversions running as SW epochs), WARNING lines and the tensors they
    report as not quantised, the ``atonn`` command and the elapsed time.
    """
    t = _clean(text)
    warnings = [ln.strip() for ln in t.splitlines() if re.match(r"\s*WARNING\b", ln)]
    rows = parse_epoch_table(t)
    sw = [r for r in rows if r["type"] == "SW"]
    flash = _search(r"FLASH \(ro\)\s+TOTAL\s+([\d,]+)", t, _int)
    ram = _search(r"RAM \(rw\)\s+TOTAL\s+([\d,]+)", t, _int)
    if flash is None:          # plain CLI table: "TOTAL   <flash>   <ram>" after the target summary header
        m = re.search(r"Summary\s*-\s*['\"][^'\"]+['\"]\s*target.*?^\s*TOTAL\s+([\d,]+)\s+([\d,]+)", t, re.S | re.M)
        if m:
            flash, ram = _int(m.group(1)), _int(m.group(2))
    rt = (re.search(r"RT\s+([\d,]+)\s*=\s*([\d.]+)\s*%", t)                      # condensed capture
          or re.search(r"^\s*RT total\s+([\d,]+)\s+([\d.]+)%", t, re.M))          # CLI summary table
    atonn = (_search(r"^\s*(atonn\s.*)$", t, str, re.M)
             or _search(r"^\s*Compiler arguments:\s*(.*)$", t, lambda x: "atonn " + x.strip(), re.M))
    return {
        "core_version": _search(r"ST Edge AI Core v(\S+)", t),
        "compiler_version": _search(r"Compiler version:\s*(\S+)", t),
        "model_fmt": _search(r"model_fmt\s*:\s*([^|\n]+?)\s*(?:\||$)", t, str, re.M),
        "params": _search(r"params #\s*:\s*([\d,]+)", t, _int),
        "macc": _search(r"\bmacc\s*:\s*([\d,]+)", t, _int),
        "weights_bytes": _search(r"weights \(ro\)\s*:\s*([\d,]+)\s*B", t, _int),
        "activations_bytes": _search(r"activations \(rw\)\s*:\s*([\d,]+)\s*B", t, _int),
        "ram_total_bytes": _search(r"ram \(total\)\s*:\s*([\d,]+)\s*B", t, _int),
        "inputs": _io(t, "input"),
        "outputs": _io(t, "output"),
        "memory_usage": (_search(r"Memory usage:\s*(.+)$", t, str.strip, re.M)
                         or _search(r"^\s*Total:\s*(.+)$", t, str.strip, re.M)),
        "flash_total_bytes": flash,
        "ram_rw_total_bytes": ram,
        "flash_rt_bytes": _int(rt.group(1)) if rt else None,
        "flash_rt_pct": float(rt.group(2)) if rt else None,
        "epochs": {
            "total": _search(r"Total number of epochs:?\s*(\d+)", t, int),
            "sw": _search(r"pure software \(SW\) epochs:?\s*(\d+)", t, int),
            "hybrid": _search(r"hybrid epochs \(using both software and hardware\):?\s*(\d+)", t, int),
            "hw": _search(r"pure hardware \(HW or EC\) epochs:?\s*(\d+)", t, int),
            "ec_blobs": _search(r"implemented in (\d+) epoch controller blobs", t, int),
        },
        "epoch_table": rows,
        "sw_epoch_ops": dict(collections.Counter(r["op"] for r in sw if r["op"])),
        "float_sw_ops": sorted({r["op"] for r in sw if r["op"] and "(float)" in r["op"]}),
        "qdq_sw_epochs": [r["epochs"] for r in sw if r["op"] in ("QuantizeLinear", "DequantizeLinear")],
        "warnings": warnings,
        "not_quantized": [m.group(1) for w in warnings for m in [re.search(r"WARNING:\s*(\S+) is not quantized", w)]
                          if m],
        "atonn_command": atonn.strip() if atonn else None,
        "elapsed_s": _search(r"elapsed time \(ANALYZE\):\s*([\d.]+)\s*s", t, float),
    }


_NODE_ROW = re.compile(r"^\s*(\d+)\s+(?:(\S+)\s+)?epoch\s+\(([^)]+)\)(?:\s+-\s+(\S+))?\s+([\d.]+)\s+([\d.]+)%"
                       r"\s+([\d.]+)%\s+\[\s*([\d,\s]+?)\s*\]\s+(\S.*?)\s*$")
_TOTAL_ROW = re.compile(r"^\s*total\s+([\d.]+)\s+\[\s*([\d,\s]+?)\s*\](?:\s+([\d.]+)\s+inf/s\s+"
                        r"\[\s*([\d.]+)%\s+([\d.]+)%\s+([\d.]+)%\s*\])?", re.M)


def _cycles(s: str) -> list[int]:
    return [_int(x) for x in s.split()]


def _metric(tok: str) -> float | None:
    if tok in ("n.a.", "-", "nan"):
        return None
    return float(tok.replace(",", ""))


def parse_xcross(text: str) -> list[dict]:
    """Rows of the cross-accuracy table (``X-cross #k`` etc.), columns taken from its ``Output ...`` header."""
    lines = _clean(text).splitlines()
    cols: list[str] | None = None
    rows = []
    for ln in lines:
        if re.match(r"^\s*Output\s+.*\brmse\b", ln):
            cols = ln.split()[1:]
            continue
        m = re.match(r"^\s*([A-Za-z][\w\-]*-cross)\s+#(\d+)\s+(.*)$", ln)
        if m and cols:
            toks = m.group(3).split()
            n_num = len(cols) - 1 if cols[-1] == "tensor" else len(cols)
            row: dict[str, Any] = {"label": m.group(1), "output": int(m.group(2))}
            for c, tok in zip(cols[:n_num], toks[:n_num]):
                row[c] = _metric(tok)
            rest = " ".join(toks[n_num:])
            q = re.search(r"'([^']+)'", rest)
            row["tensor"] = q.group(1) if q else (rest.split()[0] if rest else None)
            rows.append(row)
    return rows


def parse_validate_report(text: str) -> dict[str, Any]:
    """Fields of a ``stedgeai validate`` (target) terminal.

    Returns core version, mode, ``random_inputs`` (True if the tool generated random data, False if the command
    passed ``-vi``, None if the capture does not say -- the plan requires REAL windows via ``-vi``), sample count, duration (mean / min / max / std ms), CPU cycles (the three columns
    of the profiler), init time, inferences/s, the three cycle-split percentages of the total row,
    HW / SW / SW-ctrl shares, per-epoch rows, I/O and the cross-accuracy table.
    """
    t = _clean(text)
    dur = re.search(r"duration\s*:\s*([\d.]+)\s*ms by sample\s*\(([\d.]+)/([\d.]+)/([\d.]+)\)", t)
    cyc = _search(r"CPU cycles\s*:\s*\[([\d,\s]+)\]", t, _cycles)
    tot = _TOTAL_ROW.search(t)
    split = re.search(r"HW:\s*([\d.]+)%,\s*SW:\s*([\d.]+)%,\s*SW ctrl:\s*([\d.]+)%", t)
    nodes = []
    for ln in t.splitlines():
        m = _NODE_ROW.match(ln)
        if m:
            nodes.append({"c_id": int(m.group(1)), "m_id": m.group(2), "type": m.group(3), "op": m.group(4),
                          "dur_ms": float(m.group(5)), "pct": float(m.group(6)), "cumul_pct": float(m.group(7)),
                          "cycles": _cycles(m.group(8)), "name": m.group(9)})
    io_rx = r"\b{k}\[(\d+)\s*/\s*(\d+)\]\s*'([^']+)'\s*(?::\s*)?(\w+)\[([\d,]+)\]"
    ios = {k: [{"name": m.group(3), "dtype": m.group(4), "shape": [int(d) for d in m.group(5).split(",")]}
               for m in re.finditer(io_rx.format(k=k), t)] for k in ("I", "O")}
    return {
        "core_version": _search(r"ST Edge AI Core v(\S+)", t),
        "mode": _search(r"mode=(\w+)", t),
        "random_inputs": (True if re.search(r"generating random data", t)
                          else False if re.search(r"\s(?:-vi|--valinput)\s+\S+", t) else None),
        "n_samples": _search(r"nb sample\(s\):\s*(\d+)", t, int),
        "duration_ms": float(dur.group(1)) if dur else None,
        "duration_min_ms": float(dur.group(2)) if dur else None,
        "duration_max_ms": float(dur.group(3)) if dur else None,
        "duration_std_ms": float(dur.group(4)) if dur else None,
        "cpu_cycles": cyc,
        "init_time_ms": _search(r"network initialize time \(ms\):\s*([\d.]+)", t, float),
        "inf_per_s": float(tot.group(3)) if tot and tot.group(3) else None,
        "cycles_pct": [float(tot.group(i)) for i in (4, 5, 6)] if tot and tot.group(4) else None,
        "n_nodes": _search(r"n_nodes\s*:?\s*(\d+)", t, int),
        "hw_pct": float(split.group(1)) if split else None,
        "sw_pct": float(split.group(2)) if split else None,
        "sw_ctrl_pct": float(split.group(3)) if split else None,
        "nodes": nodes,
        "inputs": ios["I"],
        "outputs": ios["O"],
        "device": _search(r"device:\s*(.+)$", t, str.strip, re.M),
        "xcross": parse_xcross(t),
        "elapsed_s": _search(r"elapsed time \(VALIDATE\):\s*([\d.]+)\s*s", t, float),
    }
