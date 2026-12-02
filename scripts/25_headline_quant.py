#!/usr/bin/env python
"""Step 25 (on 71.6 item 7): the quantization study of the record made again on the headline checkpoints.

The five scripts of the record (``07_export_sfan.py``, ``07_qat.py``, ``17_quant_ladder.py``, ``19_int8_dither.py``,
``19b_int8_dither_build.py``) are run unchanged, each loaded as a private module whose run-name constant is replaced
after an assertion that it holds the submitted value (the table ``SUBSTITUTIONS``; nothing else is replaced), with the
command lines of the record (the table ``STAGES``). The scripts write to fixed paths under the repository root, so the
driver runs only in a second folder Q: an export of the repository (``git archive``, no git state) that carries the
marker file ``HEADLINE_QUANT_FOLDER`` at its root, created by the operator when Q is made.

    python -I -B scripts/25_headline_quant.py stages                    # the stage table and the command lines
    python -I -B scripts/25_headline_quant.py prepare --commit <sha>    # move the signed records, write the manifest
    python -I -B scripts/25_headline_quant.py check                     # every verification, nothing is run
    python -I -B scripts/25_headline_quant.py status                    # which stages are done (by their markers)
    python -I -B scripts/25_headline_quant.py run <stage> [--retry-cause "<cause as written in the plan>"]
    python -I -B scripts/25_headline_quant.py collect                   # reports/step25_headline_quant.{json,md}

One stage per invocation. A stage refuses when a stage it depends on is not done, when it is done, and on its first
attempt when a record file it would overwrite, merge with or refuse on is present. A gate stage writes a marker under
``_headline_quant/gates/`` before the script is called, and a second run of that gate is refused while the marker
exists. A work stage that ended with an error runs again only with ``--retry-cause``. Driver records:
``_headline_quant/`` (manifest, stage records, gate markers, promotion record, logs). Signed records moved by
``prepare``: ``_signed_records/`` (same relative paths, list in ``_signed_records/MOVED.json``).

Not run here (71.6 item 7, 71.35 item 4): the attention stage of step 7b, the independent quantization engine of
step 17 (its build stage is called without ``--quark-python``, which skips it), timing, Flash, RAM, the
microcontroller sweep, the Developer Cloud package of step 19b.

Windows / PowerShell: pathlib only, no shell or subprocess call, text written as UTF-8, console output with
non-ASCII characters escaped instead of failing.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import datetime as _dt
import hashlib
import importlib
import importlib.metadata
import importlib.util
import inspect
import json
import platform
import re
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

Q_ROOT = Path(__file__).resolve().parents[1]

MARKER_NAME = "HEADLINE_QUANT_FOLDER"
STATE_DIR = "_headline_quant"
SIGNED_DIR = "_signed_records"
RPOS_QUANT = "reports/export/rpos_quant"
RESULT_JSON = "reports/step25_headline_quant.json"
RESULT_MD = "reports/step25_headline_quant.md"

SUBMITTED_RUN = "sfan__v3-dense__C__oracle__dg-slew1__s{seed}"
HEADLINE_RUN = "sfan__v3d-rpos__C__oracle__dg-slew1__s{seed}"
SEEDS = (0, 1, 2)
GATE_IDS = (16, 20, 48, 53, 60, 58, 71)
DEV_IDS = (11, 12, 51, 61, 65, 72, 81)
INITS = ("oracle", "cold")
#: the gate (per replay; pass = all three on every replay of every seed)
GATE_LIMITS = {"d_linf": 0.2, "max_abs_diff": 0.3, "trend": 0.1}
#: the promotion rule of the dithered build (on every development replay)
PROMOTION_RULE = {"max_abs_diff": 0.15, "trend": 0.05, "d_linf": 0.10}
DATA_FILES = ("profiles.npz", "columns.json", "splits.json", "stats_C.json", "peaks.json")
VERSION_KEYS = ("python", "torch", "onnx", "onnxruntime", "numpy", "onnxsim")
SIGNED_META = "reports/export/sfan_v3d_s0_fp32.meta.json"

#: the signed form's record files the five scripts would merge with, overwrite or refuse on (prepare moves them)
RECORD_TOP_FILES_OF = "reports/export"                    # every regular file directly inside (07 package)
RECORD_TREES = ("reports/export/qat", "reports/export/step17", "reports/export/step19_dither")
RECORD_FILES = ("reports/step17_quant_ladder.json", "reports/step17_quant_ladder.md",
                "reports/step19_int8_dither_dev.json", "reports/step19_int8_dither_dev.md",
                "reports/step19_int8_dither_build_dev.json", "reports/step19_int8_dither_build_dev.md",
                "reports/step19_int8_dither.json", "reports/step19_int8_dither.md",
                "reports/step19_int8_dither.read.json")


class Refused(RuntimeError):
    """The driver refuses to go on; nothing of the refused step was run."""


class SubstitutionError(Refused):
    """A constant does not hold the submitted value (nothing was replaced)."""


class StageFailed(RuntimeError):
    """A stage ended with an error (recorded in its stage record)."""


# ------------------------------------------------------------------------------------------------
# small helpers
# ------------------------------------------------------------------------------------------------
def now() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def say(msg: str) -> None:
    print(f"[{now()}] {msg}", flush=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def jload(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def jdump(obj: Any, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def rel(q: Path, p: Path) -> str:
    return Path(p).relative_to(q).as_posix()


def clean(text: str, q: Path) -> str:
    """Error text with the folder's absolute path replaced by <Q> (no account name in a record)."""
    s = str(q)
    return str(text).replace(s.replace("\\", "\\\\"), "<Q>").replace(s, "<Q>")


def qpath(q: Path, r: str) -> Path:
    return q.joinpath(*r.split("/"))


# ------------------------------------------------------------------------------------------------
# the substitution table
# ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Substitution:
    script: str                 # the script whose stages load this module
    attr: str                   # attribute path inside the loaded module ("B.RUN" = the bench loaded by 19b)
    kind: str                   # "str" | "path" (a path relative to the repository root)
    submitted: str
    headline: str
    static: tuple[str, str]     # (file, module-level name) where the constant is written

    def value(self, q: Path, which: str) -> Any:
        v = self.submitted if which == "submitted" else self.headline
        return qpath(q, v) if self.kind == "path" else v


S07, S07C, S17 = "scripts/07_export_sfan.py", "scripts/07_qat.py", "scripts/17_quant_ladder.py"
S19, S19B = "scripts/19_int8_dither.py", "scripts/19b_int8_dither_build.py"
SCRIPTS = (S07, S07C, S17, S19, S19B)

SUBSTITUTIONS: tuple[Substitution, ...] = (
    Substitution(S07, "DENSE_RUN", "str", SUBMITTED_RUN, HEADLINE_RUN, (S07, "DENSE_RUN")),
    Substitution(S07C, "BASE_RUN", "path", "reports/runs/" + SUBMITTED_RUN.format(seed=0),
                 "reports/runs/" + HEADLINE_RUN.format(seed=0), (S07C, "BASE_RUN")),
    Substitution(S17, "DENSE_RUN", "str", SUBMITTED_RUN, HEADLINE_RUN, (S17, "DENSE_RUN")),
    Substitution(S19, "RUN", "str", "reports/runs/" + SUBMITTED_RUN, "reports/runs/" + HEADLINE_RUN, (S19, "RUN")),
    Substitution(S19B, "B.RUN", "str", "reports/runs/" + SUBMITTED_RUN, "reports/runs/" + HEADLINE_RUN, (S19, "RUN")),
)


def _resolve_attr(mod: Any, attr: str) -> tuple[Any, str]:
    parts = attr.split(".")
    obj = mod
    for p in parts[:-1]:
        obj = getattr(obj, p)
    return obj, parts[-1]


def _same(cur: Any, exp: Any, kind: str) -> bool:
    if kind == "path":
        return isinstance(cur, Path) and cur.resolve() == Path(exp).resolve()
    return isinstance(cur, str) and cur == exp


def apply_substitutions(mod: Any, script: str, q: Path, subs: Sequence[Substitution] = SUBSTITUTIONS
                        ) -> list[dict]:
    """Assert that every constant of ``script`` holds the submitted value, then replace each by the headline value.
    Nothing is replaced unless every assertion holds; a script without any row of the table is refused."""
    rows = [s for s in subs if s.script == script]
    if not rows:
        raise SubstitutionError(f"{script}: no row in the substitution table")
    targets = []
    for s in rows:
        try:
            obj, name = _resolve_attr(mod, s.attr)
            cur = getattr(obj, name)
        except AttributeError as e:
            raise SubstitutionError(f"{script}: no attribute {s.attr} ({e}); nothing replaced") from None
        if not _same(cur, s.value(q, "submitted"), s.kind):
            raise SubstitutionError(f"{script}: {s.attr} holds {clean(repr(cur), q)}, not the submitted value "
                                    f"{s.submitted!r}; nothing replaced")
        targets.append((s, obj, name))
    out = []
    for s, obj, name in targets:
        setattr(obj, name, s.value(q, "headline"))
        if not _same(getattr(obj, name), s.value(q, "headline"), s.kind):
            raise SubstitutionError(f"{script}: {s.attr} did not take the headline value")
        out.append({"script": script, "attr": s.attr, "submitted": s.submitted, "headline": s.headline})
    return out


def static_constant(path: Path, name: str) -> str | None:
    """The value of a module-level ``name = "<str>"`` or ``name = ROOT / "a" / "b"`` (joined with '/') in a source
    file, read with ``ast`` (nothing imported)."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) \
            else []
        if not any(isinstance(t, ast.Name) and t.id == name for t in targets) or node.value is None:
            continue
        v = node.value
        if isinstance(v, ast.Constant) and isinstance(v.value, str):
            return v.value
        parts: list[str] = []
        while isinstance(v, ast.BinOp) and isinstance(v.op, ast.Div):
            if not (isinstance(v.right, ast.Constant) and isinstance(v.right.value, str)):
                return None
            parts.append(v.right.value)
            v = v.left
        return "/".join(reversed(parts)) if parts else None
    return None


def static_strings(path: Path) -> set[str]:
    return {n.value for n in ast.walk(ast.parse(Path(path).read_text(encoding="utf-8")))
            if isinstance(n, ast.Constant) and isinstance(n.value, str)}


# ------------------------------------------------------------------------------------------------
# the stage table (the command lines of the record; see the hand-back for the derivation)
# ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Stage:
    name: str
    kind: str                                    # prepare | work | gate | promotion | collect
    script: str | None = None
    args: tuple[str, ...] = ()
    deps: tuple[str, ...] = ()
    fresh: tuple[tuple[str, str], ...] = ()      # ("absent" | "empty" | "no_top_files", path) before the 1st attempt
    produces: tuple[str, ...] = ()               # paths that must exist after the stage
    checks: tuple[str, ...] = ()                 # "recipe": the 07_qat recipe equality (v3-dense vs v3d-rpos)
    requires_met: str | None = None              # a promotion stage whose rule must be met
    note: str = ""

    def command(self) -> str:
        if self.script is None:
            return f"(driver: {self.kind})"
        q = [a if re.fullmatch(r"[\w.\-/=+,]+", a) else "'" + a + "'" for a in self.args]
        return " ".join(["python -I -B", self.script, *q])


V12 = "^int8_(full_int8|head_float|hybrid)_minmax$"


def _m(*parts: str) -> str:
    return "/".join(("models", "export") + parts)


def _seeds(fmt: str, seeds: Sequence[int] = SEEDS) -> tuple[str, ...]:
    return tuple(fmt.format(s=s) for s in seeds)


def _tags(fmt: str, tags: Sequence[str]) -> tuple[str, ...]:
    return tuple(fmt.format(t=t) for t in tags)


FROZEN, PTQ, LEARN = ("full_int8_frozen", "head_float_frozen"), ("full_int8_ptq", "head_float_ptq"), \
    ("full_int8_learn", "head_float_learn")

_SCRIPT_STAGES: tuple[Stage, ...] = (
    # step 7b (reports/step7b_export.md 15): seed 0 with every variant, seeds 1-2 with the three MinMax scopes, the
    # package; the attention stage is not run. Each record line is split into its non-gate and its gate stages.
    Stage("s07_seed0_build", "work", S07, ("--seeds", "0", "--stages", "export", "equiv", "quant"), ("prepare",),
          fresh=(("absent", _m("sfan_v3d_s0")),),
          produces=tuple(_m("sfan_v3d_s0", f) for f in ("export.json", "equiv.json", "quant.json", "replay_fp32.npz",
                                                         "calib.npz", "eval_samples.npz"))),
    Stage("s07_seed0_gate", "gate", S07, ("--seeds", "0", "--stages", "gate"), ("s07_seed0_build",),
          fresh=(("absent", _m("sfan_v3d_s0", "gate.json")), ("absent", _m("sfan_v3d_s0", "replay_int8.npz"))),
          produces=(_m("sfan_v3d_s0", "gate.json"),)),
    Stage("s07_seeds12_build", "work", S07, ("--seeds", "1", "2", "--stages", "export", "equiv", "quant",
                                             "--variants", V12, "--no-diag"), ("s07_seed0_gate",),
          fresh=(("absent", _m("sfan_v3d_s1")), ("absent", _m("sfan_v3d_s2"))),
          produces=_seeds(_m("sfan_v3d_s{s}", "quant.json"), (1, 2)) + _seeds(_m("sfan_v3d_s{s}", "replay_fp32.npz"),
                                                                              (1, 2))),
    Stage("s07_seeds12_gate", "gate", S07, ("--seeds", "1", "2", "--stages", "gate", "--variants", V12, "--no-diag"),
          ("s07_seeds12_build",),
          fresh=tuple(("absent", p) for p in _seeds(_m("sfan_v3d_s{s}", "gate.json"), (1, 2))
                      + _seeds(_m("sfan_v3d_s{s}", "replay_int8.npz"), (1, 2))),
          produces=_seeds(_m("sfan_v3d_s{s}", "gate.json"), (1, 2))),
    Stage("s07_package", "work", S07, ("--stages", "package"), ("s07_seed0_gate", "s07_seeds12_gate"),
          fresh=(("no_top_files", "reports/export"),),
          produces=("reports/export/step7b_results.json", "reports/export/sfan_v3d_s0_fp32.onnx",
                    "reports/export/sfan_v3d_s0_int8_hybrid.onnx")),
    # step 7c (reports/step7c_qat.md 10): the tags of the record, then the package
    Stage("s07c_frozen_train", "work", S07C, ("--tags", *FROZEN, "--stages", "train", "export"), ("s07_package",),
          fresh=tuple(("absent", p) for p in _tags(_m("qat", "{t}"), FROZEN)),
          produces=_tags(_m("qat", "{t}", "export.json"), FROZEN), checks=("recipe",)),
    Stage("s07c_frozen_gate", "gate", S07C, ("--tags", *FROZEN, "--stages", "gate"), ("s07c_frozen_train",),
          fresh=tuple(("absent", p) for p in _tags(_m("qat", "{t}", "gate.json"), FROZEN)),
          produces=_tags(_m("qat", "{t}", "gate.json"), FROZEN)),
    Stage("s07c_ptq_export", "work", S07C, ("--tags", *PTQ, "--stages", "export"), ("s07c_frozen_gate",),
          fresh=tuple(("absent", p) for p in _tags(_m("qat", "{t}"), PTQ)),
          produces=_tags(_m("qat", "{t}", "export.json"), PTQ)),
    Stage("s07c_ptq_gate", "gate", S07C, ("--tags", *PTQ, "--stages", "gate"), ("s07c_ptq_export",),
          fresh=tuple(("absent", p) for p in _tags(_m("qat", "{t}", "gate.json"), PTQ)),
          produces=_tags(_m("qat", "{t}", "gate.json"), PTQ)),
    Stage("s07c_learn_train", "work", S07C, ("--tags", *LEARN, "--stages", "train", "export"), ("s07c_ptq_gate",),
          fresh=tuple(("absent", p) for p in _tags(_m("qat", "{t}"), LEARN)),
          produces=_tags(_m("qat", "{t}", "export.json"), LEARN), checks=("recipe",)),
    Stage("s07c_learn_gate", "gate", S07C, ("--tags", *LEARN, "--stages", "gate"), ("s07c_learn_train",),
          fresh=tuple(("absent", p) for p in _tags(_m("qat", "{t}", "gate.json"), LEARN)),
          produces=_tags(_m("qat", "{t}", "gate.json"), LEARN)),
    Stage("s07c_package", "work", S07C, ("--stages", "package"),
          ("s07c_frozen_gate", "s07c_ptq_gate", "s07c_learn_gate"),
          fresh=(("empty", "reports/export/qat"),), produces=("reports/export/qat/step7c_results.json",)),
    # step 17 (reports/step17_quant_ladder.md 6): build without --quark-python (the independent engine is skipped by
    # the script's own option), gate, render
    Stage("s17_build", "work", S17, ("build",), ("s07_package",),
          fresh=(("empty", "reports/export/step17"),), produces=("reports/export/step17/build.json",)),
    Stage("s17_gate", "gate", S17, ("gate",), ("s17_build",),
          fresh=(("absent", "reports/export/step17/gate.json"),), produces=("reports/export/step17/gate.json",)),
    Stage("s17_render", "work", S17, ("render",), ("s17_gate", "s07c_package"),
          fresh=(("absent", "reports/step17_quant_ladder.json"), ("absent", "reports/step17_quant_ladder.md")),
          produces=("reports/step17_quant_ladder.json", "reports/step17_quant_ladder.md")),
    # the specification e: the 16-bit rung with frozen ranges, then the appended build, gate and render
    Stage("s07c_a16_train", "work", S07C, ("--act-bits", "16", "--tags", "full_int8_frozen", "--stages", "train",
                                           "export"), ("s07_package",),
          fresh=(("absent", _m("qat", "a16w8_frozen")),),
          produces=(_m("qat", "a16w8_frozen", "model.pt"), _m("qat", "a16w8_frozen", "export.json")),
          checks=("recipe",)),
    Stage("s17_append_build", "work", S17, ("build", "--append-build", "qat-a16w8"), ("s07c_a16_train", "s17_render"),
          fresh=(("empty", "reports/export/step17/qat_a16w8"),),
          produces=("reports/export/step17/qat_a16w8/build.json",)),
    Stage("s17_append_gate", "gate", S17, ("gate", "--append-build", "qat-a16w8"), ("s17_append_build",),
          fresh=(("absent", "reports/export/step17/qat_a16w8/gate.json"),),
          produces=("reports/export/step17/qat_a16w8/gate.json",)),
    Stage("s17_append_render", "work", S17, ("render", "--append-build", "qat-a16w8"), ("s17_append_gate",),
          produces=("reports/step17_quant_ladder.json",)),
    # step 19 bench: the arm the realized build is made of (E6, head_float, seeds 0-2), the full-scope
    # E6 of seed 0 (the 0.21 K the paper quotes), the bench report
    Stage("s19_bench_head_float_e6", "work", S19, ("--stages", "dev", "--scope", "head_float", "--arms", "E6",
                                                   "--seeds", "0", "1", "2"), ("s07_package",),
          fresh=(("absent", _m("step19")),),
          produces=_seeds(_m("step19", "s{s}", "head_float", "E6.json"))
          + _seeds(_m("step19", "s{s}", "reference_fp64.npz"))),
    Stage("s19_bench_full_int8_e6", "work", S19, ("--stages", "dev", "--scope", "full_int8", "--arms", "E6",
                                                  "--seeds", "0"), ("s19_bench_head_float_e6",),
          fresh=(("absent", _m("step19", "s0", "full_int8")),),
          produces=(_m("step19", "s0", "full_int8", "E6.json"),)),
    Stage("s19_bench_report", "work", S19, ("--stages", "report"), ("s19_bench_full_int8_e6",),
          fresh=(("absent", "reports/step19_int8_dither_dev.json"), ("absent", "reports/step19_int8_dither_dev.md")),
          produces=("reports/step19_int8_dither_dev.json",)),
    # step 19b: e6r build and its development outputs, then e6rs, the report, the promotion rule,
    # the one gate read of e6rs
    Stage("s19b_e6r_build", "work", S19B, ("--stages", "build", "--seeds", "0", "1", "2"),
          ("s19_bench_head_float_e6",),
          fresh=(("empty", "reports/export/step19_dither"),),
          produces=("reports/export/step19_dither/build.json",)
          + _seeds("reports/export/step19_dither/sfan_v3d_s{s}_e6r_graph_a.onnx")),
    Stage("s19b_e6r_rows_dev", "work", S19B, ("--stages", "rows", "dev", "--seeds", "0", "1", "2"),
          ("s19b_e6r_build",),
          fresh=tuple(("absent", p) for p in _seeds(_m("step19", "s{s}", "realized"))
                      + _seeds(_m("step19", "s{s}", "dev_rows.npz"))),
          produces=_seeds(_m("step19", "s{s}", "realized", "E6R.json"))
          + _seeds(_m("step19", "s{s}", "realized", "rows_check.json"))),
    Stage("s19b_e6rs_build", "work", S19B, ("--stages", "build", "--seeds", "0", "1", "2", "--variant", "e6rs"),
          ("s19b_e6r_rows_dev",),
          fresh=(("absent", "reports/export/step19_dither/build_e6rs.json"),),
          produces=("reports/export/step19_dither/build_e6rs.json",)
          + _seeds("reports/export/step19_dither/sfan_v3d_s{s}_e6rs_graph_a.onnx")),
    Stage("s19b_e6rs_rows_dev", "work", S19B, ("--stages", "rows", "dev", "--seeds", "0", "1", "2", "--variant",
                                               "e6rs"), ("s19b_e6rs_build",),
          fresh=tuple(("absent", p) for p in _seeds(_m("step19", "s{s}", "realized", "E6RS.json"))
                      + _seeds(_m("step19", "s{s}", "realized", "rows_check_e6rs.json"))),
          produces=_seeds(_m("step19", "s{s}", "realized", "E6RS.json"))),
    Stage("s19b_report", "work", S19B, ("--stages", "report"), ("s19b_e6rs_rows_dev",),
          fresh=(("absent", "reports/step19_int8_dither_build_dev.json"),
                 ("absent", "reports/step19_int8_dither_build_dev.md")),
          produces=("reports/step19_int8_dither_build_dev.json",)),
    Stage("s19b_promotion", "promotion", None, (), ("s19b_report",),
          note="the promotion rule of 71.6 item 7 on every development replay of e6rs, seeds 0-2"),
    Stage("s19b_e6rs_gate", "gate", S19B, ("--stages", "gate", "--variant", "e6rs", "--gate-read"),
          ("s19b_promotion",), requires_met="s19b_promotion",
          fresh=(("absent", "reports/step19_int8_dither.read.json"), ("absent", "reports/step19_int8_dither.json"),
                 ("absent", "reports/step19_int8_dither.md")),
          produces=("reports/step19_int8_dither.json", "reports/step19_int8_dither.read.json")),
)

STAGES: tuple[Stage, ...] = (
    Stage("prepare", "prepare", note="move the signed records, check the inputs, write the manifest"),
    *_SCRIPT_STAGES,
    Stage("collect", "collect", deps=tuple(s.name for s in _SCRIPT_STAGES if s.requires_met is None),
          note="the comparison with the submitted values and the copy of the result files"),
)


def stage_by_name(stages: Sequence[Stage], name: str) -> Stage:
    for s in stages:
        if s.name == name:
            return s
    raise Refused(f"unknown stage {name!r}; the stages are: {', '.join(s.name for s in stages)}")


# ------------------------------------------------------------------------------------------------
# the folder, the environment, the inputs
# ------------------------------------------------------------------------------------------------
def require_marked_folder(q: Path) -> None:
    if not (q / MARKER_NAME).is_file():
        raise Refused(f"this folder is not marked as Q (no {MARKER_NAME} at its root): the driver runs only in the "
                      "second folder made for it (plan 71.35), never in the clone of record")
    if (q / ".git").exists():
        raise Refused("this folder is a git checkout: Q is an export of the repository (git archive) without git state")


def thermal_from_q(q: Path) -> None:
    """Import ``thermal`` from Q's ``src`` and assert that its repository root is Q (the scripts write under it)."""
    src = q / "src"
    if "thermal.data.load" not in sys.modules and str(src) not in sys.path:
        sys.path.insert(0, str(src))
    load = importlib.import_module("thermal.data.load")
    root = Path(load.REPO_ROOT).resolve()
    if root != q.resolve():
        raise Refused(f"the package 'thermal' resolves to another tree ({clean(str(root), q)}): every script would "
                      "write there; run the driver from Q with 'python -I -B' so that Q/src is imported")


def _norm_version(v: Any) -> str:
    s = str(v).strip()
    s = s[1:] if s[:1] in ("v", "V") else s
    return s.split("+")[0]


def package_versions() -> dict[str, str]:
    """Versions of the toolchain under the names of ``thermal.export.to_onnx.tool_versions`` (the export's meta
    file): the distribution's metadata, else the module's own ``__version__``, else "missing"."""
    v = {"python": platform.python_version()}
    for p in VERSION_KEYS[1:]:
        try:
            v[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            try:
                v[p] = str(importlib.import_module(p).__version__)
            except Exception:                                  # noqa: BLE001 - absent or broken: recorded as missing
                v[p] = "missing"
    return v


def versions_differ(a: Mapping[str, Any], b: Mapping[str, Any]) -> list[str]:
    return [f"{k}: {a.get(k)} against {b.get(k)}" for k in VERSION_KEYS
            if _norm_version(a.get(k)) != _norm_version(b.get(k))]


def recipe_compare(run_spec: Any, build_loss: Callable, threads: int = 2) -> dict:
    """``07_qat.py`` builds its recipe from ``RunSpec.from_variant("v3-dense", ...)`` inside ``stage_train`` (a
    literal, not replaced). Asserts that every field the stage reads, and the loss configuration, are equal for
    v3-dense and v3d-rpos (no data is loaded)."""
    fields = ("seed", "threads", "noise_frac", "shift_k", "batch_size", "init_train", "weight_decay", "grad_clip",
              "lr_dyn", "lr_net", "loss", "dataset", "loss_other_weight", "dro_norm")
    a = run_spec.from_variant("v3-dense", seed=0, threads=threads)
    b = run_spec.from_variant("v3d-rpos", seed=0, threads=threads)
    diff = {f: [getattr(a, f), getattr(b, f)] for f in fields if getattr(a, f) != getattr(b, f)}
    la, lb = build_loss(a)[1], build_loss(b)[1]
    if la != lb:
        diff["loss_config"] = [repr(la), repr(lb)]
    if diff:
        raise Refused(f"07_qat recipe: v3-dense and v3d-rpos differ in {diff}; the literal 'v3-dense' would change "
                      "the recipe")
    return {"fields_equal": list(fields), "loss_config_equal": True}


def recipe_equal_check() -> dict:
    from thermal.train.sfan_runner import RunSpec, build_loss  # noqa: PLC0415
    return recipe_compare(RunSpec, build_loss)


def check_inputs(q: Path) -> dict:
    """The three headline run folders with ``model.pt`` (the constrained-residue checkpoints), the signed runs
    absent, the processed data present. Returns their checksums; raises with every problem found."""
    problems, runs, data = [], {}, {}
    for s in SEEDS:
        p = qpath(q, f"reports/runs/{HEADLINE_RUN.format(seed=s)}/model.pt")
        if not p.is_file():
            problems.append(f"missing {rel(q, p)}")
            continue
        b = p.read_bytes()
        if b"R_raw" not in b or b"copper_residue_nonneg" not in b:
            problems.append(f"{rel(q, p)} is not a checkpoint with constrained residues (no R_raw)")
        runs[str(s)] = {"run": HEADLINE_RUN.format(seed=s), "model_pt_sha256": hashlib.sha256(b).hexdigest(),
                        "bytes": len(b)}
        old = qpath(q, f"reports/runs/{SUBMITTED_RUN.format(seed=s)}")
        if old.exists():
            problems.append(f"{rel(q, old)} exists: the signed runs must not be reachable in Q (a missed substitution "
                            "must fail, not read them)")
    for f in DATA_FILES:
        p = qpath(q, f"data/processed/{f}")
        if not p.is_file():
            problems.append(f"missing {rel(q, p)}")
        else:
            data[f] = {"sha256": sha256(p), "bytes": p.stat().st_size}
    if problems:
        raise Refused("inputs: " + "; ".join(problems))
    return {"runs": runs, "data": data}


def record_paths(q: Path) -> list[Path]:
    """The record files at their places in Q (the signed ones before prepare, the new ones after the stages)."""
    out: list[Path] = []
    top = qpath(q, RECORD_TOP_FILES_OF)
    if top.is_dir():
        out += sorted(p for p in top.iterdir() if p.is_file())
    for t in RECORD_TREES:
        d = qpath(q, t)
        if d.is_dir():
            out += sorted(p for p in d.rglob("*") if p.is_file())
    out += [qpath(q, r) for r in RECORD_FILES if qpath(q, r).is_file()]
    return out


def _remove_empty_dirs(base: Path) -> None:
    if not base.is_dir():
        return
    for d in sorted((p for p in base.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
        if not any(d.iterdir()):
            d.rmdir()
    if not any(base.iterdir()):
        base.rmdir()


def state_dir(q: Path) -> Path:
    return q / STATE_DIR


def manifest_path(q: Path) -> Path:
    return state_dir(q) / "manifest.json"


def load_manifest(q: Path) -> dict:
    p = manifest_path(q)
    if not p.is_file():
        raise Refused("no manifest: run 'prepare --commit <sha>' first")
    return jload(p)


def signed_meta_versions(q: Path) -> dict:
    for p in (q / SIGNED_DIR / Path(SIGNED_META), qpath(q, SIGNED_META)):
        if p.is_file():
            return dict(jload(p).get("versions", {}))
    raise Refused(f"the signed form's {SIGNED_META} is missing: its toolchain versions are the environment of record")


@dataclass
class Env:
    """What the driver takes from the machine (replaced by stubs in the tests)."""
    versions: Callable[[], dict] = package_versions
    thermal_check: Callable[[Path], None] | None = thermal_from_q
    recipe_check: Callable[[], dict] | None = recipe_equal_check
    import_check: Callable[[Path], list[str]] | None = None          # set below to import_scripts_check


# ------------------------------------------------------------------------------------------------
# prepare
# ------------------------------------------------------------------------------------------------
def prepare_preflight(q: Path, commit: str | None, env: Env) -> dict:
    """Every refusal of prepare, before anything is written."""
    if not re.fullmatch(r"[0-9a-f]{7,40}", commit or ""):
        raise Refused("--commit takes the hexadecimal commit id of the exported tree (Q has no git state)")
    if (q / SIGNED_DIR).exists():
        raise Refused(f"{SIGNED_DIR}/ exists: prepare was made already")
    if (q / "models").exists():
        raise Refused("models/ exists: every intermediate file must be made anew in Q")
    inputs = check_inputs(q)
    versions = env.versions()
    record_versions = signed_meta_versions(q)
    diff = versions_differ(versions, record_versions)
    if diff:
        raise Refused("the environment differs from the signed form's export (" + "; ".join(diff) + ")")
    files = record_paths(q)
    if not files:
        raise Refused("no signed record file found: is this an export of the repository?")
    return {"inputs": inputs, "versions": versions, "record_versions": record_versions}


def prepare_body(q: Path, commit: str, pre: Mapping, stages: Sequence[Stage] = STAGES,
                 subs: Sequence[Substitution] = SUBSTITUTIONS) -> dict:
    signed = q / SIGNED_DIR
    inputs, versions, record_versions = pre["inputs"], pre["versions"], pre["record_versions"]
    planned = [{"path": rel(q, p), "bytes": p.stat().st_size, "sha256": sha256(p)} for p in record_paths(q)]
    jdump({"status": "planned", "moved": planned}, signed / "MOVED.json")
    for r in planned:
        src, dst = qpath(q, r["path"]), signed.joinpath(*r["path"].split("/"))
        dst.parent.mkdir(parents=True, exist_ok=True)
        src.rename(dst)
    for t in RECORD_TREES:
        _remove_empty_dirs(qpath(q, t))
    left = record_paths(q)
    if left:
        raise Refused("record files left after the move: " + ", ".join(rel(q, p) for p in left))
    jdump({"status": "moved", "when": now(), "moved": planned}, signed / "MOVED.json")
    manifest = {
        "plan": "71.35 (on 71.6 item 7)", "created": now(), "commit": commit, "folder": q.name, "marker": MARKER_NAME,
        "runs": inputs["runs"], "data": inputs["data"], "versions": versions, "versions_record": record_versions,
        "platform": {"system": platform.system(), "release": platform.release(), "machine": platform.machine()},
        "substitutions": [asdict(s) for s in subs],
        "stages": [{"name": s.name, "kind": s.kind, "script": s.script, "args": list(s.args), "deps": list(s.deps)}
                   for s in stages],
        "moved_files": len(planned), "moved_list": f"{SIGNED_DIR}/MOVED.json",
    }
    jdump(manifest, manifest_path(q))
    for r in planned:
        say(f"moved {r['path']} -> {SIGNED_DIR}/{r['path']}")
    say(f"prepare: {len(planned)} signed record files moved; manifest {STATE_DIR}/manifest.json")
    return {"moved_files": len(planned)}


# ------------------------------------------------------------------------------------------------
# stage records, markers, preflight
# ------------------------------------------------------------------------------------------------
def stage_record_path(q: Path, name: str) -> Path:
    return state_dir(q) / "stages" / f"{name}.json"


def gate_marker_path(q: Path, name: str) -> Path:
    return state_dir(q) / "gates" / f"{name}.json"


def read_stage(q: Path, name: str) -> dict:
    p = stage_record_path(q, name)
    return jload(p) if p.is_file() else {"stage": name, "status": "pending", "attempts": []}


def promotion_met(q: Path, name: str) -> bool | None:
    st = read_stage(q, name)
    if st.get("status") != "done":
        return None
    return bool(st.get("outcome", {}).get("met"))


def check_deps(q: Path, st: Stage, stages: Sequence[Stage]) -> None:
    missing = [d for d in st.deps if read_stage(q, d).get("status") != "done"]
    if missing:
        raise Refused(f"{st.name}: the stage(s) it depends on are not done: {', '.join(missing)}")
    if st.requires_met:
        if not promotion_met(q, st.requires_met):
            raise Refused(f"{st.name}: the promotion rule of {st.requires_met} is not met: the gate is not read "
                          "(plan 71.6 item 7: a dithered build that does not meet its rule is reported so)")
    if st.kind == "collect":
        for g in stages:
            if g.requires_met is None:
                continue
            met, done = promotion_met(q, g.requires_met), read_stage(q, g.name).get("status") == "done"
            if met and not done:
                raise Refused(f"collect: {g.name} is not done (its promotion rule was met)")
            if met is False and gate_marker_path(q, g.name).exists():
                raise Refused(f"collect: {g.name} has a gate marker although its promotion rule was not met")


def check_fresh(q: Path, st: Stage) -> None:
    bad = []
    for kind, r in st.fresh:
        p = qpath(q, r)
        if kind == "absent" and p.exists():
            bad.append(r)
        elif kind == "empty" and p.exists() and (not p.is_dir() or any(p.iterdir())):
            bad.append(r + "/ (not empty)")
        elif kind == "no_top_files" and p.is_dir() and any(x.is_file() for x in p.iterdir()):
            bad.append(r + "/ (files at its top: " + ", ".join(x.name for x in sorted(p.iterdir()) if x.is_file()) + ")")
    if bad:
        raise Refused(f"{st.name}: record file(s) that the stage would overwrite, merge with or refuse on are present: "
                      + "; ".join(bad))


def verify_environment(q: Path, manifest: Mapping, env: Env) -> None:
    """The one environment of the study and the inputs of the manifest, unchanged since prepare."""
    problems = versions_differ(env.versions(), manifest["versions"])
    for s, r in manifest["runs"].items():
        p = qpath(q, f"reports/runs/{r['run']}/model.pt")
        if not p.is_file() or sha256(p) != r["model_pt_sha256"]:
            problems.append(f"{rel(q, p)} differs from the manifest")
        old = qpath(q, f"reports/runs/{SUBMITTED_RUN.format(seed=int(s))}")
        if old.exists():
            problems.append(f"{rel(q, old)} exists")
    for f in manifest["data"]:
        if not qpath(q, f"data/processed/{f}").is_file():
            problems.append(f"missing data/processed/{f}")
    if problems:
        raise Refused("environment or inputs changed since prepare: " + "; ".join(problems))


class _Tee:
    def __init__(self, stream: Any, fh: Any) -> None:
        self.stream, self.fh = stream, fh

    def write(self, s: str) -> int:
        try:
            self.stream.write(s)
        except UnicodeEncodeError:
            self.stream.write(s.encode("ascii", "backslashreplace").decode("ascii"))
        self.fh.write(s)
        return len(s)

    def flush(self) -> None:
        self.stream.flush()
        self.fh.flush()

    def isatty(self) -> bool:
        return False

    def __getattr__(self, name: str) -> Any:
        return getattr(self.stream, name)


@contextlib.contextmanager
def tee_output(log_path: Path) -> Iterator[None]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = _Tee(old_out, fh), _Tee(old_err, fh)
        try:
            yield
        finally:
            sys.stdout, sys.stderr = old_out, old_err


def load_private_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise Refused(f"cannot load {path.name}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def private_name(script: str) -> str:
    return "_step25_" + re.sub(r"\W", "_", Path(script).stem)


def check_repo_root(mod: Any, q: Path, subs: Sequence[Substitution], script: str) -> None:
    objs = [mod] + [_resolve_attr(mod, s.attr)[0] for s in subs if s.script == script and "." in s.attr]
    for o in objs:
        root = getattr(o, "REPO_ROOT", None)
        if root is None or Path(root).resolve() != q.resolve():
            raise Refused(f"{script}: its REPO_ROOT is not Q ({clean(str(root), q)})")


def call_script(q: Path, st: Stage, subs: Sequence[Substitution], env: Env) -> dict:
    """Load the script as a private module, assert and replace its constants, call its own ``main`` with
    ``sys.argv`` = the record's command line."""
    mod = load_private_module(qpath(q, st.script), private_name(st.script))
    check_repo_root(mod, q, subs, st.script)
    applied = apply_substitutions(mod, st.script, q, subs)
    recipe = None
    if "recipe" in st.checks and env.recipe_check is not None:
        recipe = env.recipe_check()
    old = sys.argv[:]
    sys.argv = [st.script, *st.args]
    try:
        mod.main()
    except SystemExit as e:
        if e.code not in (None, 0):
            raise StageFailed(f"{st.script} stopped: {e.code}") from None
    finally:
        sys.argv = old
    return {"substitutions": applied, "recipe_check": recipe}


def run_stage(q: Path, name: str, *, stages: Sequence[Stage] = STAGES, subs: Sequence[Substitution] = SUBSTITUTIONS,
              env: Env | None = None, retry_cause: str | None = None, commit: str | None = None) -> dict:
    env = env or REAL_ENV
    require_marked_folder(q)
    if env.thermal_check is not None:
        env.thermal_check(q)
    st = stage_by_name(stages, name)
    rec = read_stage(q, name)
    if rec["status"] == "done":
        raise Refused(f"{name} is done; a stage is run once")
    gm = gate_marker_path(q, name)
    if st.kind == "gate" and gm.exists():
        raise Refused(f"{name}: the gate marker {STATE_DIR}/gates/{name}.json exists (status "
                      f"{jload(gm).get('status')}): a second run of this gate is refused (plan 71.35 item 6). Only if "
                      "no gate number was produced, the cause written in the plan and the decision taken, the operator "
                      "may remove the marker deliberately")
    if rec["status"] in ("started", "failed") and not retry_cause:
        raise Refused(f"{name}: an earlier attempt {rec['status']}; run again only with --retry-cause \"<the cause as "
                      "written in the plan>\"")
    check_deps(q, st, stages)
    manifest, pre = None, None
    if st.kind == "prepare":
        pre = prepare_preflight(q, commit, env)
    else:
        manifest = load_manifest(q)
        verify_environment(q, manifest, env)
    if st.kind == "collect" and qpath(q, RPOS_QUANT).exists():
        raise Refused(f"{RPOS_QUANT}/ exists: collect was made")
    if not rec["attempts"]:
        check_fresh(q, st)
    attempt = {"started": now(), "retry_cause": retry_cause}
    rec = {"stage": name, "kind": st.kind, "script": st.script, "args": list(st.args), "command": st.command(),
           "status": "started", "attempts": rec["attempts"] + [attempt]}
    jdump(rec, stage_record_path(q, name))
    if st.kind == "gate":
        jdump({"stage": name, "status": "started", "started": attempt["started"], "command": st.command(),
               "commit": manifest["commit"] if manifest else None}, gm)
    log = state_dir(q) / "logs" / f"{name}.{len(rec['attempts'])}.log"
    t0 = time.perf_counter()
    try:
        with tee_output(log):
            say(f"START {name}: {st.command()}")
            try:
                if st.kind == "prepare":
                    result = prepare_body(q, commit or "", pre, stages, subs)
                elif st.kind in ("work", "gate"):
                    result = call_script(q, st, subs, env)
                elif st.kind == "promotion":
                    result = promotion_stage(q)
                elif st.kind == "collect":
                    result = collect_stage(q, stages)
                else:
                    raise Refused(f"unknown stage kind {st.kind!r}")
                missing = [p for p in st.produces if not qpath(q, p).exists()]
                if missing:
                    raise StageFailed(f"{name}: expected outputs missing: {', '.join(missing)}")
            except BaseException:
                traceback.print_exc()
                raise
    except BaseException as e:
        attempt.update({"ended": now(), "status": "failed", "seconds": round(time.perf_counter() - t0, 1),
                        "error": clean(f"{type(e).__name__}: {e}", q)[:4000]})
        rec["status"] = "failed"
        jdump(rec, stage_record_path(q, name))
        if st.kind == "gate":
            g = jload(gm)
            g.update({"status": "failed", "ended": attempt["ended"], "error": attempt["error"]})
            jdump(g, gm)
        say(f"FAILED {name} after {attempt['seconds']:.0f} s: {attempt['error'][:300]}")
        if isinstance(e, KeyboardInterrupt):
            raise
        raise StageFailed(f"{name} failed: {attempt['error'][:300]}") from e
    attempt.update({"ended": now(), "status": "done", "seconds": round(time.perf_counter() - t0, 1)})
    rec["status"] = "done"
    rec["result"] = result
    if st.kind == "promotion":
        rec["outcome"] = {"met": bool(result["met"])}
    jdump(rec, stage_record_path(q, name))
    if st.kind == "gate":
        g = jload(gm)
        g.update({"status": "finished", "ended": attempt["ended"]})
        jdump(g, gm)
    say(f"END   {name}: done in {attempt['seconds']:.0f} s")
    return rec


# ------------------------------------------------------------------------------------------------
# the promotion rule of the dithered build
# ------------------------------------------------------------------------------------------------
def promotion_rule(rows_by_seed: Mapping[str, Sequence[Mapping]], rule: Mapping[str, float] = PROMOTION_RULE,
                   dev_ids: Sequence[int] = DEV_IDS, inits: Sequence[str] = INITS) -> dict:
    """On every development replay of every seed: largest output difference <= 0.15 K, |trend x duration| <=
    0.05 K, worst-case change <= 0.10 K. A seed without exactly the 14 development replays is an error."""
    expected = sorted((int(p), i) for p in dev_ids for i in inits)
    seeds, failing = {}, []
    for seed, rows in rows_by_seed.items():
        keys = sorted((int(r["pid"]), r["init"]) for r in rows)
        if keys != expected:
            raise ValueError(f"seed {seed}: the development replays are {keys}, not {expected}")
        per = []
        for r in rows:
            ok = {"max_abs_diff": r["max_abs_diff"] <= rule["max_abs_diff"],
                  "trend": abs(r["trend_k"]) <= rule["trend"], "d_linf": r["d_linf"] <= rule["d_linf"]}
            ok = {k: bool(v) for k, v in ok.items()}
            row = {"pid": int(r["pid"]), "init": r["init"], "max_abs_diff": r["max_abs_diff"], "trend_k": r["trend_k"],
                   "d_linf": r["d_linf"], "pass": ok, "met": all(ok.values())}
            if "promo_pass" in r:
                row["promo_pass_in_file"] = bool(r["promo_pass"])
            per.append(row)
            if not row["met"]:
                failing.append(f"s{seed} {row['pid']}/{row['init']} (" + ", ".join(k for k, v in ok.items() if not v)
                               + ")")
        seeds[str(seed)] = {"n": len(per), "n_met": sum(r["met"] for r in per),
                            "worst_max_abs_diff": max(r["max_abs_diff"] for r in per),
                            "worst_abs_trend_k": max(abs(r["trend_k"]) for r in per),
                            "worst_d_linf": max(r["d_linf"] for r in per), "rows": per}
    return {"rule": dict(rule), "met": not failing, "failing": failing, "seeds": seeds}


def promotion_stage(q: Path) -> dict:
    rows, sources = {}, []
    for s in SEEDS:
        p = qpath(q, _m("step19", f"s{s}", "realized", "E6RS.json"))
        d = jload(p)
        if int(d["seed"]) != s or d.get("build") != "e6rs":
            raise StageFailed(f"{rel(q, p)} is not the e6rs development record of seed {s}")
        rows[str(s)] = d["rows"]
        sources.append({"file": rel(q, p), "sha256": sha256(p)})
    res = promotion_rule(rows)
    dis = [f"s{s} {r['pid']}/{r['init']}" for s, v in res["seeds"].items() for r in v["rows"]
           if "promo_pass_in_file" in r and r["promo_pass_in_file"] != r["met"]]
    if dis:
        raise StageFailed("the promotion computed here and the file's promo_pass disagree on " + ", ".join(dis))
    res.update({"build": "e6rs", "computed": now(), "sources": sources,
                "gate_read": "allowed" if res["met"] else "refused: the promotion rule is not met, the gate is not "
                                                           "read and the build is reported so (plan 71.6 item 7)"})
    jdump(res, state_dir(q) / "promotion_e6rs.json")
    say(f"promotion rule of e6rs: {'MET' if res['met'] else 'NOT MET'}"
        + ("" if res["met"] else " on " + ", ".join(res["failing"])))
    return {"met": res["met"], "failing": res["failing"], "record": f"{STATE_DIR}/promotion_e6rs.json"}


# ------------------------------------------------------------------------------------------------
# collect: the numbers the paper quotes, submitted beside new, and the verdicts per build and seed
# ------------------------------------------------------------------------------------------------
F7B = "reports/export/step7b_results.json"
F7C = "reports/export/qat/step7c_results.json"
F17B = "reports/export/step17/build.json"
F17G = "reports/export/step17/gate.json"
F17Q = "reports/export/step17/qat_a16w8/gate.json"
F19G = "reports/step19_int8_dither.json"
F19DEV = "reports/step19_int8_dither_dev.json"
F19BDEV = "reports/step19_int8_dither_build_dev.json"


class MissingResult(KeyError):
    pass


class Results:
    """The result files of one tree (the signed form under ``_signed_records`` or the new one in Q)."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self._cache: dict[str, Any] = {}

    def get(self, r: str) -> Any:
        if r not in self._cache:
            p = qpath(self.root, r)
            self._cache[r] = jload(p) if p.is_file() else None
        return self._cache[r]

    def need(self, r: str) -> Any:
        d = self.get(r)
        if d is None:
            raise MissingResult(r)
        return d


def _s7b(R: Results) -> list[tuple[int, dict]]:
    d = R.need(F7B)
    return [(s, d[f"s{s}"]) for s in SEEDS]


def _ptq(variant: str, key: str) -> Callable[[Results], dict]:
    def f(R: Results) -> dict:
        per = {str(s): e["gate"]["summary"][variant][key] for s, e in _s7b(R)}
        return {"min": min(per.values()), "max": max(per.values()), "per_seed": per}
    return f


def _ptq_pass(variant: str) -> Callable[[Results], dict]:
    return lambda R: {str(s): bool(e["gate"]["summary"][variant]["pass"]) for s, e in _s7b(R)}


def _worst_seed_head_float(R: Results) -> dict:
    per = {s: e["gate"]["summary"]["int8_head_float_minmax"] for s, e in _s7b(R)}
    s = max(per, key=lambda k: per[k]["worst_max_abs_diff"])
    return {"seed": s, "worst_d_linf": per[s]["worst_d_linf"], "worst_max_abs_diff": per[s]["worst_max_abs_diff"],
            "worst_trend_k": per[s]["worst_trend_k"]}


def _triple(sm: Mapping, trend_key: str = "worst_trend_k") -> dict:
    return {"worst_d_linf": sm["worst_d_linf"], "worst_max_abs_diff": sm["worst_max_abs_diff"],
            "worst_trend": abs(sm[trend_key])}


def _qat_learn(R: Results) -> dict:
    return _triple(R.need(F7C)["tags"]["head_float_learn"]["gate"]["summary"]["vs_orig"])


def _qat_trend_sessions(R: Results) -> dict:
    rows = R.need(F7C)["tags"]["head_float_learn"]["gate"]["rows"]
    bad = [f"{r['pid']}/{r['init']}" for r in rows if abs(r["vs_orig"]["trend_k"]) > GATE_LIMITS["trend"]]
    return {"sessions": sorted({int(x.split("/")[0]) for x in bad}), "replays": bad}


def _qat_tags(R: Results) -> dict:
    return {t: v["gate"]["summary"]["vs_orig"]["worst_max_abs_diff"] for t, v in R.need(F7C)["tags"].items()
            if v.get("gate")}


def _dc_gains(R: Results) -> dict:
    g = [abs(x) for x in R.need(F19BDEV)["e6rs"]["seeds"]["0"]["dev"]["lo_rounding_error"]["dc_gain_pm_k_per_unit_P"]]
    return {"min": min(g), "max": max(g), "per_channel": g}


def _dc_step(R: Results) -> dict:
    g = _dc_gains(R)
    return {"min": g["min"] / 255.0, "max": g["max"] / 255.0}


def _g19(R: Results) -> dict:
    return R.need(F19G)["summary"]


def _a16w8(R: Results) -> dict:
    per = {"0": R.need(F7B)["s0"]["gate"]["summary"]["a16_full_minmax"], **R.need(F17G)["summary"]["a16w8"]}
    return per


def _a16w16(R: Results) -> dict:
    return R.need(F17G)["summary"]["a16w16"]


@dataclass(frozen=True)
class Quoted:
    id: str
    what: str
    paper: str
    source: str
    fn: Callable[[Results], Any]


QUOTED: tuple[Quoted, ...] = (
    Quoted("equiv_cell_fp64", "Table equiv: exported cell against the training cell, float64, 512 real rows "
           "(max over seeds)", "<= 7.5e-16", f"{F7B} s{{0,1,2}}.export.cell_vs_stepnet_fp64",
           lambda R: max(e["export"]["cell_vs_stepnet_fp64"] for _, e in _s7b(R))),
    Quoted("equiv_ort_vs_torch", "Table equiv: ONNX Runtime float32 cell against the PyTorch cell (max over seeds)",
           "<= 6.3e-7", f"{F7B} s{{0,1,2}}.export.ort_vs_torch_max_abs",
           lambda R: max(e["export"]["ort_vs_torch_max_abs"] for _, e in _s7b(R))),
    Quoted("equiv_replay", "Table equiv, Table deploy, text: float32 cell with the double-precision state update "
           "against the trained model, 7 sessions x 2 starts x 3 seeds [K]", "<= 6.1e-6",
           f"{F7B} s{{0,1,2}}.equiv.rows[].ort_m55f64_vs_torch_f64",
           lambda R: max(r["ort_m55f64_vs_torch_f64"] for _, e in _s7b(R) for r in e["equiv"]["rows"])),
    Quoted("equiv_front_end", "Table equiv: front end against the training pipeline (phi, float64)", "3e-8",
           f"{F7B} s{{0,1,2}}.equiv.front_end[dtype float64].phi_max_abs",
           lambda R: max(r["phi_max_abs"] for _, e in _s7b(R) for r in e["equiv"]["front_end"]
                         if r["dtype"] == "float64")),
    Quoted("deadband_state", "Text: float32 state update deadband per state over 24 h [K]", "0.044",
           f"{F7B} s{{0,1,2}}.equiv.deadband_demo[].end_abs_db",
           lambda R: max(max(d["end_abs_db"]) for _, e in _s7b(R) for d in e["equiv"]["deadband_demo"])),
    Quoted("deadband_rotor", "Text: the same deadband on the rotor over 24 h [K]", "0.02",
           f"{F7B} s{{0,1,2}}.equiv.deadband_demo[].end_abs_dy_pm",
           lambda R: max(d["end_abs_dy_pm"] for _, e in _s7b(R) for d in e["equiv"]["deadband_demo"])),
    Quoted("ptq_full_diff", "Text: post-training int8 on every tensor, largest deviation, seeds 0-2 [K]",
           "0.88-1.12", f"{F7B} s{{0,1,2}}.gate.summary.int8_full_int8_minmax.worst_max_abs_diff",
           _ptq("int8_full_int8_minmax", "worst_max_abs_diff")),
    Quoted("ptq_head_float_diff", "Text: int8 with the correction head in float32, largest deviation, seeds 0-2 [K]",
           "0.299-0.526 (and 0.30-0.53)", f"{F7B} s{{0,1,2}}.gate.summary.int8_head_float_minmax.worst_max_abs_diff",
           _ptq("int8_head_float_minmax", "worst_max_abs_diff")),
    Quoted("ptq_head_float_trend", "Text: the same build, drift (trend), seeds 0-2 [K]", "0.15-0.40",
           f"{F7B} s{{0,1,2}}.gate.summary.int8_head_float_minmax.worst_trend_k",
           _ptq("int8_head_float_minmax", "worst_trend_k")),
    Quoted("ptq_head_float_pass", "Text, Table deploy: the same build, gate pass per seed", "failed on every seed",
           f"{F7B} s{{0,1,2}}.gate.summary.int8_head_float_minmax.pass", _ptq_pass("int8_head_float_minmax")),
    Quoted("ptq_head_float_worst_seed", "Table deploy: the same build, worst seed: worst-case change / largest "
           "deviation / trend [K]", "seed 2: 0.195 / 0.526 / 0.397",
           f"{F7B} s<seed of the largest deviation>.gate.summary.int8_head_float_minmax", _worst_seed_head_float),
    Quoted("qat_best", "Text: quantization-aware training, best candidate (head_float, learnable scales) against the "
           "original float model: worst-case change / largest deviation / trend [K]", "0.056 / 0.288 / 0.235",
           f"{F7C} tags.head_float_learn.gate.summary.vs_orig", _qat_learn),
    Quoted("qat_best_trend_sessions", "Text: the same build, sessions failing the trend criterion",
           "one session", f"{F7C} tags.head_float_learn.gate.rows[].vs_orig.trend_k", _qat_trend_sessions),
    Quoted("qat_tags_diff", "(which candidate is best) largest deviation against the original, every QAT tag [K]",
           "head_float_learn the lowest", f"{F7C} tags.<tag>.gate.summary.vs_orig.worst_max_abs_diff", _qat_tags),
    Quoted("dc_gain", "Text: steady-state gain of the Foster readout per unit of a loss channel, seed 0 [K]",
           "17-31", f"{F19BDEV} e6rs.seeds.0.dev.lo_rounding_error.dc_gain_pm_k_per_unit_P (absolute values)",
           _dc_gains),
    Quoted("dc_step", "Text: one int8 step (1/255) of a loss channel on the steady-state rotor temperature [K]",
           "0.07-0.12", "the same gains / 255", _dc_step),
    Quoted("sqnr_rho", "Text: signal-to-quantization noise of the correction head (rho, int8 on every tensor, seed 0) "
           "[dB]", "25", f"{F7B} s0.quant.variants.int8_full_int8_minmax.sqnr_db.rho",
           lambda R: R.need(F7B)["s0"]["quant"]["variants"]["int8_full_int8_minmax"]["sqnr_db"]["rho"]),
    Quoted("dither_diff", "Text, Table deploy: dithered int8 build, largest deviation (max over seeds) [K]", "0.039",
           f"{F19G} summary.{{0,1,2}}.worst_max_abs_diff",
           lambda R: max(v["worst_max_abs_diff"] for v in _g19(R).values())),
    Quoted("dither_trend", "Text, Table deploy: dithered int8 build, drift (max over seeds) [K]", "<= 0.022",
           f"{F19G} summary.{{0,1,2}}.worst_abs_trend_k",
           lambda R: max(v["worst_abs_trend_k"] for v in _g19(R).values())),
    Quoted("dither_dlinf", "Text, Table deploy: dithered int8 build, change of the worst case (max over seeds) [K]",
           "<= 0.022", f"{F19G} summary.{{0,1,2}}.worst_d_linf",
           lambda R: max(v["worst_d_linf"] for v in _g19(R).values())),
    Quoted("dither_replays", "Text: dithered int8 build, replays passing", "every replay (42 of 42)",
           f"{F19G} summary.{{0,1,2}}.n_pass / n",
           lambda R: {"n_pass": sum(v["n_pass"] for v in _g19(R).values()), "n": sum(v["n"] for v in _g19(R).values())}),
    Quoted("dev_full_int8", "Text: the variant with the correction head quantized as well, development sessions, "
           "ideal dither, seed 0, largest deviation [K]", "0.21",
           f"{F19DEV} seeds.0.arms.full_int8.E6.summary.worst_max_abs_diff",
           lambda R: R.need(F19DEV)["seeds"]["0"]["arms"]["full_int8"]["E6"]["summary"]["worst_max_abs_diff"]),
    Quoted("a16w8_diff", "Text: 16-bit activations and 8-bit weights, worst deviation over seeds 0-2 [K]", "0.281",
           f"{F7B} s0.gate.summary.a16_full_minmax and {F17G} summary.a16w8.{{1,2}}: worst_max_abs_diff",
           lambda R: max(v["worst_max_abs_diff"] for v in _a16w8(R).values())),
    Quoted("a16w8_trend", "Text: the same build, worst trend over seeds 0-2 [K]", "0.118",
           "the same files: worst_trend_k", lambda R: max(v["worst_trend_k"] for v in _a16w8(R).values())),
    Quoted("a16w8_trend_fail_seeds", "Text: the same build, seeds failing the trend criterion", "two of three",
           "the same files: pass_trend", lambda R: sorted(int(s) for s, v in _a16w8(R).items() if not v["pass_trend"])),
    Quoted("qat16_vs_orig", "Text: quantization-aware fine-tune at the 16-bit activation points, largest deviation "
           "against the original float model [K]", "0.350", f"{F17Q} summary.vs_orig.worst_max_abs_diff",
           lambda R: R.need(F17Q)["summary"]["vs_orig"]["worst_max_abs_diff"]),
    Quoted("qat16_own", "Text: the same build against its own float model [K]", "0.215",
           f"{F17Q} summary.own.worst_max_abs_diff", lambda R: R.need(F17Q)["summary"]["own"]["worst_max_abs_diff"]),
    Quoted("qat16_fail_sessions", "Text: the same build, replays failing the deviation criterion (against the "
           "original)", "one session", f"{F17Q} rows[].max_abs_diff",
           lambda R: [f"{r['pid']}/{r['init']}" for r in R.need(F17Q)["rows"]
                      if r["max_abs_diff"] > GATE_LIMITS["max_abs_diff"]]),
    Quoted("a16w16_dlinf", "Text, Table deploy: 16-bit weights and activations, change of the worst case (max over "
           "seeds) [K]", "<= 0.001", f"{F17G} summary.a16w16.{{0,1,2}}.worst_d_linf",
           lambda R: max(v["worst_d_linf"] for v in _a16w16(R).values())),
    Quoted("a16w16_diff", "Text, Table deploy: the same build, largest deviation (max over seeds) [K]", "0.245",
           f"{F17G} summary.a16w16.{{0,1,2}}.worst_max_abs_diff",
           lambda R: max(v["worst_max_abs_diff"] for v in _a16w16(R).values())),
    Quoted("a16w16_trend", "Text, Table deploy: the same build, trend (max over seeds) [K]", "<= 0.003",
           f"{F17G} summary.a16w16.{{0,1,2}}.worst_trend_k",
           lambda R: max(v["worst_trend_k"] for v in _a16w16(R).values())),
    Quoted("a16w16_pass", "Text, Table deploy: the same build, gate pass per seed", "passed on every session of "
           "every seed", f"{F17G} summary.a16w16.{{0,1,2}}.pass",
           lambda R: {s: bool(v["pass"]) for s, v in _a16w16(R).items()}),
    Quoted("a16w16_kb", "Text: the same build, file size of seed 0 [kB]", "17.0", f"{F17B} builds.a16w16.0.bytes / 1000",
           lambda R: R.need(F17B)["builds"]["a16w16"]["0"]["bytes"] / 1000.0),
    Quoted("a16w16_seeds12", "Text: the 16-bit weight-and-activation build in seeds 1 and 2, largest deviation [K]",
           "<= 0.007", f"{F17G} summary.a16w16.{{1,2}}.worst_max_abs_diff (the record's Quark rows are not redone)",
           lambda R: max(_a16w16(R)[s]["worst_max_abs_diff"] for s in ("1", "2"))),
    Quoted("a16w16_worst_replay_s0", "Text: seed 0, the replay of that largest deviation", "the +32-K warm start "
           "(53, lsq start)", f"{F17G} summary.a16w16.0.worst_profile",
           lambda R: _a16w16(R)["0"].get("worst_profile")),
)

#: quantization statements of the paper with no result file behind them or not redone (71.6 item 7)
NOT_IN_A_RESULT_FILE = (
    "79 s: the state tokens of seed 0 outside the calibrated range after the +32-K warm start (text of "
    "reports/step7b_export.md section 5; no script writes it; not recomputed).",
    "The Quark sentence (the independent engine reproduced both verdicts): the engine is not run (71.6 item 7); the "
    "sentence stays with the signed form.",
    "On-target check of the deployment build (Table equiv, last row), board times, Flash, RAM, the accelerator "
    "mapping and Table boards: not redone (71.6 item 7).",
)


def _value(fn: Callable[[Results], Any], R: Results) -> tuple[Any, str | None]:
    try:
        return fn(R), None
    except MissingResult as e:
        return None, f"missing {e.args[0]}"
    except (KeyError, IndexError, TypeError, ValueError) as e:
        return None, f"not found: {type(e).__name__} {e}"


def _verdict_row(sm: Mapping, trend_key: str) -> dict:
    t = _triple(sm, trend_key)
    lim = (t["worst_d_linf"] <= GATE_LIMITS["d_linf"] and t["worst_max_abs_diff"] <= GATE_LIMITS["max_abs_diff"]
           and t["worst_trend"] <= GATE_LIMITS["trend"])
    return {**t, "pass": bool(sm["pass"]), "pass_by_limits": bool(lim), "agree": bool(lim) == bool(sm["pass"])}


def verdict_rows(R: Results) -> dict[tuple[str, str], dict]:
    """Pass or fail per build and seed against the gate limits (the stored verdict beside the one recomputed from the
    worst values)."""
    out: dict[tuple[str, str], dict] = {}
    d = R.get(F7B)
    if d:
        for s in SEEDS:
            for v, sm in (d.get(f"s{s}", {}).get("gate", {}).get("summary", {}) or {}).items():
                out[(f"7b PTQ {v}", str(s))] = _verdict_row(sm, "worst_trend_k")
    c = R.get(F7C)
    if c:
        for tag, t in c.get("tags", {}).items():
            for comp in ("vs_orig", "own", "float_vs_orig"):
                sm = (t.get("gate") or {}).get("summary", {}).get(comp)
                if sm:
                    out[(f"7c QAT {tag} ({comp})", "0")] = _verdict_row(sm, "worst_trend_k")
    g = R.get(F17G)
    if g:
        for b, per in g.get("summary", {}).items():
            for s, sm in per.items():
                out[(f"17 {b}", str(s))] = _verdict_row(sm, "worst_trend_k")
    qa = R.get(F17Q)
    if qa:
        for comp in ("vs_orig", "own", "float_vs_orig"):
            if comp in qa.get("summary", {}):
                out[(f"17 qat-a16w8 ({comp})", "0")] = _verdict_row(qa["summary"][comp], "worst_trend_k")
    g19 = R.get(F19G)
    if g19:
        for s, sm in g19.get("summary", {}).items():
            out[(f"19b dithered {g19.get('build')}", str(s))] = _verdict_row(sm, "worst_abs_trend_k")
    return out


def promotion_from_build_dev(R: Results) -> dict | None:
    d = R.get(F19BDEV)
    if not d or "e6rs" not in d:
        return None
    rows = {s: v["dev"]["rows"] for s, v in d["e6rs"]["seeds"].items() if "dev" in v}
    return promotion_rule(rows)


def compare(signed_root: Path, new_root: Path, new_promotion: Mapping | None = None) -> dict:
    S, N = Results(signed_root), Results(new_root)
    quoted = []
    for it in QUOTED:
        sv, se = _value(it.fn, S)
        nv, ne = _value(it.fn, N)
        quoted.append({"id": it.id, "what": it.what, "paper": it.paper, "source": it.source, "submitted": sv,
                       "new": nv, **({"submitted_missing": se} if se else {}), **({"new_missing": ne} if ne else {})})
    vs, vn = verdict_rows(S), verdict_rows(N)
    verdicts = [{"build": k[0], "seed": k[1], "submitted": vs.get(k), "new": vn.get(k)}
                for k in list(vs) + [k for k in vn if k not in vs]]
    prom_s = promotion_from_build_dev(S)
    prom_n = new_promotion if new_promotion is not None else promotion_from_build_dev(N)
    strip = lambda p: None if p is None else {k: v for k, v in p.items() if k != "seeds"} | {  # noqa: E731
        "seeds": {s: {k: x for k, x in v.items() if k != "rows"} for s, v in p.get("seeds", {}).items()}}
    return {"plan": "71.35 item 7", "limits": GATE_LIMITS, "promotion_rule": PROMOTION_RULE, "quoted": quoted,
            "verdicts": verdicts, "promotion_e6rs": {"submitted": strip(prom_s), "new": strip(prom_n)},
            "not_in_a_result_file": list(NOT_IN_A_RESULT_FILE)}


def fmt(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if v != v:
            return "nan"
        if v == 0:
            return "0"
        return f"{v:.2e}" if abs(v) < 1e-3 or abs(v) >= 1e5 else f"{v:.4g}"
    if isinstance(v, Mapping):
        if set(v) >= {"min", "max"}:
            return f"{fmt(v['min'])} to {fmt(v['max'])}"
        return ", ".join(f"{k}: {fmt(x)}" for k, x in v.items() if k not in ("per_channel", "rows"))
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(fmt(x) for x in v) + "]" if v else "none"
    return str(v)


def render_md(res: Mapping) -> str:
    L = ["# Step 25: the quantization study on the headline checkpoints (plan 71.35)", "",
         f"Generated {res.get('created', '-')} by `scripts/25_headline_quant.py collect` in the second folder Q "
         f"(commit {res.get('manifest', {}).get('commit', '-')}). Submitted = the signed form's record files (moved to "
         f"`{SIGNED_DIR}/` by prepare); new = the same scripts with the run "
         f"`{SUBMITTED_RUN}` replaced by `{HEADLINE_RUN}`, nothing else changed. Gate limits per replay: worst-case "
         f"change <= {GATE_LIMITS['d_linf']} K, largest deviation <= {GATE_LIMITS['max_abs_diff']} K, trend <= "
         f"{GATE_LIMITS['trend']} K.", "",
         "## The numbers the paper quotes", "",
         "| number | paper | submitted (record) | new (headline) | source |", "|---|---|---|---|---|"]
    for it in res["quoted"]:
        nv = fmt(it["new"]) if it.get("new") is not None else "- (" + it.get("new_missing", "") + ")"
        sv = fmt(it["submitted"]) if it.get("submitted") is not None else "- (" + it.get("submitted_missing", "") + ")"
        L.append(f"| {it['what']} | {it['paper']} | {sv} | {nv} | `{it['source']}` |")
    L += ["", "Not in a result file or not redone:", ""] + [f"* {x}" for x in res["not_in_a_result_file"]]
    L += ["", "## Gate verdict per build and seed", "",
          "Worst over the replays of the seed: worst-case change / largest deviation / trend [K]; pass = the stored "
          "verdict (in brackets when the verdict recomputed from the worst values against the limits differs).", "",
          "| build | seed | submitted | pass | new | pass |", "|---|---|---|---|---|---|"]

    def cell(v: Mapping | None) -> tuple[str, str]:
        if v is None:
            return "-", "-"
        p = ("PASS" if v["pass"] else "fail") + ("" if v["agree"] else f" ({'PASS' if v['pass_by_limits'] else 'fail'})")
        return f"{fmt(v['worst_d_linf'])} / {fmt(v['worst_max_abs_diff'])} / {fmt(v['worst_trend'])}", p

    for v in res["verdicts"]:
        a, b = cell(v["submitted"])
        c, d = cell(v["new"])
        L.append(f"| {v['build']} | {v['seed']} | {a} | {b} | {c} | {d} |")
    L += ["", "## Promotion rule of the dithered build (development replays, seeds 0-2)", "",
          f"Rule on every replay: largest deviation <= {PROMOTION_RULE['max_abs_diff']} K, trend <= "
          f"{PROMOTION_RULE['trend']} K, worst-case change <= {PROMOTION_RULE['d_linf']} K.", "",
          "| side | met | failing replays | per seed: replays meeting the rule, worst deviation / trend / change [K] |",
          "|---|---|---|---|"]
    for side in ("submitted", "new"):
        p = res["promotion_e6rs"].get(side)
        if p is None:
            L.append(f"| {side} | - | - | - |")
            continue
        per = "; ".join(f"s{s} {v['n_met']}/{v['n']}, {fmt(v['worst_max_abs_diff'])} / {fmt(v['worst_abs_trend_k'])}"
                        f" / {fmt(v['worst_d_linf'])}" for s, v in p["seeds"].items())
        L.append(f"| {side} | {fmt(p['met'])} | {', '.join(p['failing']) or 'none'} | {per} |")
    gate = res.get("e6rs_gate")
    if gate:
        L += ["", f"Gate read of e6rs: {gate}."]
    m = res.get("manifest", {})
    L += ["", "## Manifest", "",
          f"* Commit {m.get('commit', '-')}; versions " + ", ".join(f"{k} {v}" for k, v in m.get("versions", {}).items()),
          "* Checkpoints (sha256 of model.pt): " + "; ".join(f"s{s} {r['run']} {r['model_pt_sha256'][:16]}"
                                                         for s, r in m.get("runs", {}).items()),
          f"* Data unchanged since prepare: {fmt(res.get('data_unchanged'))}",
          f"* Result files copied to `{RPOS_QUANT}/` with `SHA256SUMS.txt`: {res.get('copied', '-')}", ""]
    return "\n".join(L)


def result_sources(q: Path) -> list[Path]:
    """The result files of Q: the record paths (now holding the new results), the list of the moved signed records,
    the driver's records without the logs. Never models/, never the signed records themselves."""
    srcs = record_paths(q) + [q / SIGNED_DIR / "MOVED.json"]
    st = state_dir(q)
    if st.is_dir():
        srcs += sorted(p for p in st.rglob("*") if p.is_file() and "logs" not in p.relative_to(st).parts
                       and not p.name.endswith(".tmp"))
    return [p for p in srcs if p.is_file()]


def copy_one(q: Path, target: Path, p: Path) -> dict:
    r = rel(q, p)
    if r.startswith("models/") or r.startswith(RPOS_QUANT + "/") or (r.startswith(SIGNED_DIR + "/")
                                                                    and r != f"{SIGNED_DIR}/MOVED.json"):
        raise StageFailed(f"not a result file: {r}")
    data = p.read_bytes()
    dst = target.joinpath(*r.split("/"))
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(data)
    h = hashlib.sha256(data).hexdigest()
    if sha256(dst) != h:
        raise StageFailed(f"copy of {r} differs")
    return {"path": r, "bytes": len(data), "sha256": h}


def write_sums(target: Path, rows: Sequence[Mapping]) -> None:
    (target / "SHA256SUMS.txt").write_text("".join(f"{x['sha256']}  {x['path']}\n" for x in rows), encoding="utf-8")


def collect_stage(q: Path, stages: Sequence[Stage] = STAGES) -> dict:
    target = qpath(q, RPOS_QUANT)
    manifest = load_manifest(q)
    pr = state_dir(q) / "promotion_e6rs.json"
    promo = jload(pr) if pr.is_file() else None
    res = {"created": now(), **compare(q / SIGNED_DIR, q, promo)}
    res["manifest"] = {k: manifest[k] for k in ("commit", "created", "runs", "versions", "data")}
    res["data_unchanged"] = all(sha256(qpath(q, f"data/processed/{f}")) == v["sha256"]
                                for f, v in manifest["data"].items())
    g = [s for s in stages if s.requires_met]
    res["e6rs_gate"] = "; ".join(f"{s.name} {read_stage(q, s.name)['status']}"
                                 + ("" if promo is None or promo["met"] else " (not read: the promotion rule was not "
                                                                            "met)") for s in g)
    res["stages"] = {s.name: read_stage(q, s.name)["status"] for s in stages}
    srcs = result_sources(q)
    res["copied"] = f"{len(srcs) + 2} files (with this report and its JSON)"
    jdump(res, qpath(q, RESULT_JSON))
    qpath(q, RESULT_MD).write_text(render_md(res), encoding="utf-8")
    rows = [copy_one(q, target, p) for p in srcs + [qpath(q, RESULT_JSON), qpath(q, RESULT_MD)]]
    write_sums(target, rows)
    say(f"collect: {RESULT_JSON}, {RESULT_MD}; {len(rows)} result files copied to {RPOS_QUANT}/ with SHA256SUMS.txt")
    return {"files": len(rows), "data_unchanged": res["data_unchanged"]}


# ------------------------------------------------------------------------------------------------
# check and status
# ------------------------------------------------------------------------------------------------
def import_scripts_check(q: Path, subs: Sequence[Substitution] = SUBSTITUTIONS) -> list[str]:
    """Import the five scripts (nothing run), assert every constant and replace it, then the cross-checks."""
    mods, lines = {}, []
    for script in SCRIPTS:
        m = load_private_module(qpath(q, script), private_name(script) + "_check")
        check_repo_root(m, q, subs, script)
        for a in apply_substitutions(m, script, q, subs):
            lines.append(f"{script}: {a['attr']} held the submitted value; replaced by {a['headline']}")
        if not callable(getattr(m, "main", None)):
            raise Refused(f"{script}: no main")
        mods[script] = m
    m07, m07c, m17, m19, m19b = (mods[s] for s in SCRIPTS)
    problems = []
    if not (m07.DENSE_RUN == m17.DENSE_RUN == HEADLINE_RUN):
        problems.append("07 and 17 DENSE_RUN differ after the substitution")
    for name, m in (("19", m19), ("19b bench", m19b.B)):
        if m.PROMO != PROMOTION_RULE or m.GATE != {"max_abs_diff": 0.3, "trend": 0.1, "d_linf": 0.2}:
            problems.append(f"{name}: PROMO / GATE differ from the plan")
        if tuple(m.DEV_IDS) != DEV_IDS or set(m.GATE_IDS) != set(GATE_IDS):
            problems.append(f"{name}: DEV_IDS / GATE_IDS differ from the plan")
    if m19b.B is m19:
        problems.append("19b's bench is not its own module")
    if m17.LIMITS != {"d_linf": 0.2, "max_abs_diff": 0.3, "trend_k": 0.1}:
        problems.append("17: LIMITS differ from the plan")
    for name, m in (("07", m07), ("07_qat", m07c), ("17", m17)):
        if tuple(m.GATE_IDS) != GATE_IDS:
            problems.append(f"{name}: GATE_IDS differ")
    sig = inspect.signature(m07.se.gate_metrics).parameters
    if (sig["d_linf_max"].default, sig["diff_max"].default, sig["trend_max"].default) != (0.2, 0.3, 0.1):
        problems.append("sfan_export.gate_metrics: default limits differ from the plan")
    if problems:
        raise Refused("import check: " + "; ".join(problems))
    lines.append("07 / 17 run names equal; 19 and 19b bench PROMO, GATE, DEV_IDS, GATE_IDS as the plan; 17 LIMITS and "
                 "gate_metrics defaults as the plan")
    lines.append("07_qat recipe (literal 'v3-dense'): " + json.dumps(recipe_equal_check()))
    return lines


REAL_ENV = Env(import_check=import_scripts_check)


def check(q: Path, env: Env | None = None, stages: Sequence[Stage] = STAGES,
          subs: Sequence[Substitution] = SUBSTITUTIONS) -> list[str]:
    """Everything prepare verifies, the manifest and the moved records after prepare, the static and imported
    constants. Runs nothing. Returns the lines of the report; raises Refused with every problem."""
    env = env or REAL_ENV
    require_marked_folder(q)
    lines, problems = [], []
    if env.thermal_check is not None:
        env.thermal_check(q)
        lines.append("thermal is imported from Q/src; REPO_ROOT is Q")
    try:
        inp = check_inputs(q)
        lines.append("inputs: three headline model.pt (constrained residues), signed runs absent, processed data "
                     "present: " + ", ".join(f"s{s} {r['model_pt_sha256'][:12]}" for s, r in inp["runs"].items()))
    except Refused as e:
        problems.append(str(e))
    try:
        diff = versions_differ(env.versions(), signed_meta_versions(q))
        if diff:
            problems.append("environment differs from the signed form's export: " + "; ".join(diff))
        else:
            lines.append("environment equals the signed form's export: " + json.dumps(env.versions()))
    except Refused as e:
        problems.append(str(e))
    prepared = read_stage(q, "prepare")["status"] == "done"
    if not prepared:
        if (q / "models").exists():
            problems.append("models/ exists before prepare")
        lines.append(f"prepare not done: it would move {len(record_paths(q))} signed record files")
    else:
        m = load_manifest(q)
        moved = jload(q / SIGNED_DIR / "MOVED.json")["moved"]
        bad = [r["path"] for r in moved
               if not (q / SIGNED_DIR / Path(r["path"])).is_file()
               or sha256(q / SIGNED_DIR / Path(r["path"])) != r["sha256"]]
        if bad:
            problems.append("moved signed records missing or changed: " + ", ".join(bad))
        else:
            lines.append(f"{len(moved)} signed records intact in {SIGNED_DIR}/; manifest commit {m['commit']}")
        try:
            verify_environment(q, m, env)
            lines.append("environment and checkpoints equal the manifest")
        except Refused as e:
            problems.append(str(e))
    for s in subs:
        src = qpath(q, s.static[0])
        v = static_constant(src, s.static[1]) if src.is_file() else None
        if v != s.submitted:
            problems.append(f"{s.static[0]}: {s.static[1]} is written as {v!r}, not {s.submitted!r}")
    lines.append("substitution table: every constant is written with the submitted value (static read)")
    for st in stages:
        if st.script is None:
            continue
        if not qpath(q, st.script).is_file():
            problems.append(f"{st.name}: {st.script} missing")
            continue
        strings = static_strings(qpath(q, st.script))
        flags = [a for a in st.args if a.startswith("--") and a not in strings]
        if flags:
            problems.append(f"{st.name}: options {flags} not in {st.script}")
    lines.append("every stage's options exist in its script")
    if env.import_check is not None and not problems:
        try:
            lines += env.import_check(q)
        except Refused as e:
            problems.append(str(e))
    if problems:
        raise Refused("check failed:\n  " + "\n  ".join(problems))
    return lines


def status_lines(q: Path, stages: Sequence[Stage] = STAGES) -> list[str]:
    out, nxt = [], []
    for st in stages:
        rec = read_stage(q, st.name)
        gm = gate_marker_path(q, st.name)
        g = f", gate marker {jload(gm).get('status')}" if gm.is_file() else ""
        extra = ""
        if st.kind == "promotion" and rec["status"] == "done":
            extra = ", rule " + ("met" if rec.get("outcome", {}).get("met") else "NOT met")
        out.append(f"{st.name:26s} {st.kind:9s} {rec['status']:8s} attempts {len(rec['attempts'])}{g}{extra}")
        if rec["status"] != "done":
            try:
                check_deps(q, st, stages)
                nxt.append(st.name)
            except Refused:
                pass
    out.append("runnable now: " + (", ".join(nxt) if nxt else "none"))
    return out


# ------------------------------------------------------------------------------------------------
# command line
# ------------------------------------------------------------------------------------------------
def cli(argv: Sequence[str] | None = None, q: Path = Q_ROOT, env: Env | None = None) -> int:
    for s in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError):
            s.reconfigure(errors="backslashreplace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("stages", help="the stage table with the command lines")
    p = sub.add_parser("prepare", help="move the signed records, write the manifest")
    p.add_argument("--commit", required=True, help="commit id of the exported tree")
    p.add_argument("--retry-cause", default=None, help="the cause of a failed attempt, as written in the plan")
    sub.add_parser("check", help="every verification; nothing is run")
    sub.add_parser("status", help="which stages are done")
    r = sub.add_parser("run", help="run one stage")
    r.add_argument("stage")
    r.add_argument("--retry-cause", default=None, help="the cause of the failed attempt, as written in the plan")
    sub.add_parser("collect", help="the comparison and the copy of the result files")
    a = ap.parse_args(argv)
    if a.cmd == "stages":
        for st in STAGES:
            print(f"{st.name:26s} {st.kind:9s} after {','.join(st.deps) or '-'}\n    {st.command()}")
        for s in SUBSTITUTIONS:
            print(f"substitution: {s.script} {s.attr}: {s.submitted} -> {s.headline}")
        return 0
    try:
        if not (sys.flags.isolated and sys.dont_write_bytecode):
            raise Refused("run the driver as 'python -I -B scripts/25_headline_quant.py ...'")
        if a.cmd == "prepare":
            run_stage(q, "prepare", env=env, commit=a.commit, retry_cause=a.retry_cause)
        elif a.cmd == "check":
            for line in check(q, env):
                say(line)
            say("check passed")
            for line in status_lines(q):
                print("  " + line)
        elif a.cmd == "status":
            require_marked_folder(q)
            for line in status_lines(q):
                print(line)
        elif a.cmd == "run":
            if a.stage in ("prepare", "collect"):
                raise Refused(f"use the '{a.stage}' command")
            run_stage(q, a.stage, env=env, retry_cause=a.retry_cause)
        elif a.cmd == "collect":
            run_stage(q, "collect", env=env)
    except Refused as e:
        say(f"REFUSED: {e}")
        return 2
    except StageFailed as e:
        say(f"STAGE FAILED: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(cli())
