#!/usr/bin/env python
"""Summary of one board session of step 23: the replay record of ``scripts/23_board_replay.py`` and the linker map of
the image that ran, as one JSON file and one Markdown file.

    python -I -B scripts/23_board_report.py --replay <folder with board_replay.json> --map <sfan_n6570dk.map> \\
        [--build <build folder with the .su files>] --out <folder>

From the replay record: the device's first and last INFO reply, the number of steps, the largest difference from the
reference, the counts of the cycle counter per stage over all steps (minimum, median, mean, 99th percentile,
maximum, and the same as times at the reported clock), the BENCH runs with the rate by the PC's clock.

From the map: the bytes of every loaded output section by group of input files. The groups are the estimator
(``sfan_estimator.o``), the cell (``sfan_cell_ref.o``), the replay server (``sfan_replay.o``), the board code
(``main.o``, ``board.o``), the math library (members of ``libm.a``), the C library and compiler runtime, and the
vendor code (everything else). "The estimator on the target" is estimator + cell + math library: every member of the
math library in this image is pulled in by the estimator's objects (the map's archive table names the caller, and
the report lists any member that another file pulled in). The sum of the groups and the fill bytes of each output
section is checked against the section's size in the map and the difference is reported. Two differences are
expected: the linker merges equal strings, so the parts of ``.rodata`` can sum to a little more than the section, and
the secure-gateway veneers of ``.gnu.sgstubs`` are written by the linker and belong to no file.

From the build folder (optional): the stack frames of the estimator's functions from the compiler's stack-usage
files. No absolute path of the map is written to the output.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

#: output sections that are loaded, and where their bytes live
ROM_SECTIONS = (".isr_vector", ".text", ".rodata", ".ARM.extab", ".ARM", ".init_array", ".fini_array",
                ".gnu.sgstubs", ".data")          # .data: its initial values are part of the image
RAM_SECTIONS = (".data", ".bss")
GROUPS = ("estimator", "cell", "math library", "replay server", "board code", "C library and runtime", "vendor code")
STAGES = ("front_end", "tokens", "cell", "poles", "update", "readout", "step")

_HEX = r"0x([0-9a-fA-F]+)"
_OUT = re.compile(rf"^(\.[\w.]+|/DISCARD/)(?:\s+{_HEX}\s+{_HEX})?")
_IN = re.compile(rf"^ (\S+)\s+{_HEX}\s+{_HEX}\s+(\S.*)$")
_FILL = re.compile(rf"^ \*fill\*\s+{_HEX}\s+{_HEX}")
_CONT = re.compile(rf"^\s+{_HEX}\s+{_HEX}(?:\s+\S.*)?$")


def group_of(file_text: str) -> str:
    """Group of one input file as the map names it (``path/file.o`` or ``path/lib.a(member.o)``)."""
    base = file_text.replace("\\", "/").rsplit("/", 1)[-1]
    if base == "sfan_estimator.o":
        return "estimator"
    if base == "sfan_cell_ref.o":
        return "cell"
    if base == "sfan_replay.o":
        return "replay server"
    if base in ("main.o", "board.o"):
        return "board code"
    if base.startswith("libm.a("):
        return "math library"
    if re.match(r"lib(c|c_nano|g|g_nano|gcc|nosys)\.a\(", base) or re.match(r"crt\w*\.o$", base):
        return "C library and runtime"
    return "vendor code"


def short_name(file_text: str) -> str:
    """The file without its folders: ``libm.a(libm_a-exp.o)`` or ``sfan_estimator.o``."""
    return file_text.replace("\\", "/").rsplit("/", 1)[-1]


def parse_map(text: str) -> dict[str, Any]:
    """Bytes per loaded output section and group, the members of the math library with their callers, and the
    difference between each section's size and the sum of its parts (0 when the parse is complete)."""
    head, sep, body = text.partition("Linker script and memory map")
    if not sep:
        raise ValueError("not a GNU ld map: the line 'Linker script and memory map' is missing")
    # archive members and the file that pulled each in (the table at the top of the map)
    callers: dict[str, str] = {}
    lines = head.splitlines()
    for i, line in enumerate(lines):
        if line and not line[0].isspace() and ".a(" in line and i + 1 < len(lines):
            m = re.match(r"^\s+(\S.*?)\s+\((\S+)\)\s*$", lines[i + 1])
            if m:
                callers[short_name(line.strip())] = f"{short_name(m.group(1))} ({m.group(2)})"
    # join an input-section or output-section name that stands alone with the line that carries its numbers
    raw = body.splitlines()
    joined: list[str] = []
    i = 0
    while i < len(raw):
        line = raw[i]
        if re.match(r"^ ?\S+$", line) and i + 1 < len(raw) and _CONT.match(raw[i + 1]):
            line = line + " " + raw[i + 1].strip()
            i += 1
        joined.append(line)
        i += 1
    loaded = set(ROM_SECTIONS) | set(RAM_SECTIONS)
    sizes: dict[str, dict[str, int]] = {}
    declared: dict[str, int] = {}
    members: dict[str, dict[str, int]] = {}
    files: dict[str, dict[str, int]] = {}
    cur = None
    for line in joined:
        m = _OUT.match(line)
        if m:
            cur = m.group(1)
            if cur in loaded and m.group(3) is not None:
                declared[cur] = int(m.group(3), 16)
                sizes.setdefault(cur, {})
            continue
        if cur not in loaded:
            continue
        m = _FILL.match(line)
        if m:
            sizes[cur]["fill"] = sizes[cur].get("fill", 0) + int(m.group(2), 16)
            continue
        m = _IN.match(line)
        if m:
            n = int(m.group(3), 16)
            if n == 0:
                continue
            g = group_of(m.group(4))
            sizes[cur][g] = sizes[cur].get(g, 0) + n
            name = short_name(m.group(4))
            d = files.setdefault(name, {})
            d[cur] = d.get(cur, 0) + n
            if g == "math library":
                d = members.setdefault(name, {})
                d[cur] = d.get(cur, 0) + n
    unexplained = {s: declared[s] - sum(sizes[s].values()) for s in declared}
    return {"sections": sizes, "declared": declared, "unexplained_bytes": unexplained,
            "math_library_members": {k: {"bytes": v, "pulled_in_by": callers.get(k)} for k, v in sorted(members.items())},
            "files": files}


def group_totals(parsed: dict[str, Any]) -> dict[str, dict[str, int]]:
    """Per group: bytes in the image (code, constants and initial values) and bytes of RAM (data and bss)."""
    out = {}
    for g in (*GROUPS, "fill"):
        rom = sum(parsed["sections"].get(s, {}).get(g, 0) for s in ROM_SECTIONS)
        ram = sum(parsed["sections"].get(s, {}).get(g, 0) for s in RAM_SECTIONS)
        code = sum(parsed["sections"].get(s, {}).get(g, 0) for s in (".text", ".gnu.sgstubs"))
        const = sum(parsed["sections"].get(s, {}).get(g, 0) for s in (".rodata",))
        out[g] = {"image_bytes": rom, "code_bytes": code, "constant_bytes": const, "ram_bytes": ram}
    return out


def stack_frames(build: Path) -> dict[str, int]:
    """Function name -> frame bytes, from the .su files of the three estimator objects in ``build``/sfan."""
    frames = {}
    for name in ("sfan_estimator.su", "sfan_cell_ref.su", "sfan_replay.su"):
        p = build / "sfan" / name
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) >= 2 and parts[1].isdigit():
                frames[parts[0].rsplit(":", 1)[-1]] = int(parts[1])
    return frames


def replay_part(js: dict[str, Any]) -> dict[str, Any]:
    summ = js.get("summary") or {}
    return {"complete": js.get("complete"), "error": js.get("error"), "model": (js.get("inputs") or {}).get("model"),
            "sessions": (js.get("inputs") or {}).get("sessions"), "starts": (js.get("inputs") or {}).get("starts"),
            "device_info": js.get("device_info"), "device_info_end": js.get("device_info_end"),
            "cycle_unit": js.get("cycle_unit"), "replays": summ.get("replays"), "steps": summ.get("steps"),
            "tol_k": summ.get("tol_k"), "all_within_tol": summ.get("all_within_tol"),
            "max_abs_diff_k": summ.get("max_abs_diff_k"), "max_abs_diff_margin_k": summ.get("max_abs_diff_margin_k"),
            "final_state_max_abs_diff": summ.get("final_state_max_abs_diff"),
            "largest_pm_mse_difference_k2": summ.get("largest_pm_mse_difference_k2"),
            "largest_pm_worst_difference_k": summ.get("largest_pm_worst_difference_k"),
            "frames_resent": summ.get("frames_resent"), "cycles_all_steps": summ.get("cycles_all_steps"),
            "bench": js.get("bench")}


def markdown(rep: dict[str, Any]) -> str:
    r, out = rep["replay"], []
    out.append("# Board session: summary\n")
    if r:
        info, end = r["device_info"] or {}, r["device_info_end"] or {}
        out.append(f"Model `{r['model']}`, sessions {r['sessions']}, starts {r['starts']}. Complete: {r['complete']}."
                   f" Error: {r['error']}.\n")
        out.append(f"Device at the start: `{info.get('build_id')}`, compiler `{info.get('compiler')}`, cell "
                   f"`{info.get('cell_name')}`, clock {info.get('cpu_hz')} Hz, fingerprint {info.get('fingerprint')}."
                   f" At the end: `{end.get('build_id')}`.\n")
        d = r["max_abs_diff_k"] or {}
        out.append(f"{r['replays']} replays, {r['steps']} steps. Largest difference from the reference: "
                   + ", ".join(f"{k} {v:.2e} K" for k, v in d.items())
                   + f". Final state {r['final_state_max_abs_diff']:.1e}. All within {r['tol_k']:g} K: "
                   f"{r['all_within_tol']}. Frames sent again: {r['frames_resent']}.\n")
        cyc = r["cycles_all_steps"] or {}
        if cyc:
            unit = r["cycle_unit"]
            us = "median_us" in next(iter(cyc.values()))
            out.append(f"Counts per step over all steps ({unit}):\n")
            out.append("| stage | min | median | mean | p99 | max |" + (" median [us] | p99 [us] | max [us] |" if us else ""))
            out.append("|---|---|---|---|---|---|" + ("---|---|---|" if us else ""))
            for s in STAGES:
                if s in cyc:
                    c = cyc[s]
                    row = f"| {s} | {c['min']:.0f} | {c['median']:.0f} | {c['mean']:.1f} | {c['p99']:.0f} | {c['max']:.0f} |"
                    if us:
                        row += f" {c['median_us']:.2f} | {c['p99_us']:.2f} | {c['max_us']:.2f} |"
                    out.append(row)
            out.append("")
        for b in r["bench"] or []:
            rate = f", {b['counts_per_wall_s']:.4g} counts per second of the PC's clock" if "counts_per_wall_s" in b else ""
            out.append(f"- BENCH on session {b['session']}: {b['steps']} steps, mean {b['mean']:.0f}, min {b['min']}, "
                       f"max {b['max']} counts{rate}")
        out.append("")
    m = rep["map"]
    if m:
        out.append("Bytes by group (image = code, constants and initial values, RAM = data and bss):\n")
        out.append("| group | code | constants | image | RAM |")
        out.append("|---|---|---|---|---|")
        for g in (*GROUPS, "fill"):
            t = m["groups"][g]
            out.append(f"| {g} | {t['code_bytes']} | {t['constant_bytes']} | {t['image_bytes']} | {t['ram_bytes']} |")
        e = m["estimator_on_target"]
        out.append(f"\nThe estimator on the target (estimator + cell + math library): {e['image_bytes']} B of image "
                   f"({e['code_bytes']} B code, {e['constant_bytes']} B constants), {e['ram_bytes']} B of data and bss.")
        out.append(f"Whole image: {m['image_bytes']} B, data and bss {m['ram_bytes']} B. Bytes of the map not "
                   f"assigned to a file: {m['unexplained_bytes']}.")
        other = {k: v["pulled_in_by"] for k, v in m["math_library_members"].items()
                 if v["pulled_in_by"] and not re.match(r"(sfan_estimator|sfan_cell_ref)\.o |libm\.a\(", v["pulled_in_by"])}
        out.append(f"Members of the math library pulled in by another file than the estimator's: {other or 'none'}.\n")
    if rep.get("stack_frames"):
        f = rep["stack_frames"]
        names = ("sfan_step", "sfan_cell_run", "sfan_front_end", "sfan_update", "sfan_poles", "sfan_readout",
                 "sfan_tokens", "sfan_replay_serve")
        out.append("Stack frames by the compiler's stack-usage files [B]: "
                   + ", ".join(f"{n} {f[n]}" for n in names if n in f) + ".\n")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replay", type=Path, default=None, help="folder with board_replay.json")
    ap.add_argument("--map", type=Path, default=None, help="linker map of the image that ran")
    ap.add_argument("--build", type=Path, default=None, help="build folder of that image (stack-usage files)")
    ap.add_argument("--out", type=Path, required=True, help="output folder")
    a = ap.parse_args(argv)
    if a.replay is None and a.map is None:
        ap.error("give --replay, --map or both")
    rep: dict[str, Any] = {"tool": "scripts/23_board_report.py", "replay": None, "map": None, "stack_frames": None}
    if a.replay is not None:
        rep["replay"] = replay_part(json.loads((a.replay / "board_replay.json").read_text(encoding="utf-8")))
        rep["replay_folder"] = a.replay.name
    if a.map is not None:
        parsed = parse_map(a.map.read_text(encoding="utf-8", errors="replace"))
        groups = group_totals(parsed)
        est = {k: sum(groups[g][k] for g in ("estimator", "cell", "math library"))
               for k in ("image_bytes", "code_bytes", "constant_bytes", "ram_bytes")}
        rep["map"] = {"file": a.map.name, "sections": parsed["sections"], "declared": parsed["declared"],
                      "unexplained_bytes": parsed["unexplained_bytes"], "groups": groups,
                      "estimator_on_target": est,
                      "image_bytes": sum(parsed["declared"].get(s, 0) for s in ROM_SECTIONS),
                      "ram_bytes": sum(parsed["declared"].get(s, 0) for s in RAM_SECTIONS),
                      "math_library_members": parsed["math_library_members"]}
    if a.build is not None:
        rep["stack_frames"] = stack_frames(a.build)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "board_report.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    md = markdown(rep)
    (a.out / "board_report.md").write_text(md + "\n", encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
