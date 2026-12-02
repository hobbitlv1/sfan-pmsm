#!/usr/bin/env python3
"""Collect the on-target validation runs of the NPU test images into one record.

Reads, for every run folder `<work>/val/<build>_<tag>/`: ST's validation log (`validate.log`), the
element-wise comparison of the outputs (`output_comparison.json`, written by `compare_outputs.py`)
and the run's times. Writes `npu_results.json` and `npu_results.md` into --out and copies ST's text
report of each run there, with machine paths removed.

The time of a run is what ST's tool prints: the three processor-cycle counters of the whole
inference (it prints them as one triple, and its duration in milliseconds is their sum over the
processor clock) and the same triple per execution block.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

BUILDS = {
    "graph_a": {"label": "dithered int8, graph A", "farm_cycles": 69683, "rule": "one_step"},
    "graph_b": {"label": "dithered int8, graph B", "farm_cycles": 51970, "rule": "one_step"},
    "int8_hybrid": {"label": "int8, correction head in float32", "farm_cycles": 195901, "rule": "float"},
    "fp32": {"label": "float32", "farm_cycles": 219631, "rule": "float"},
}
FLOAT_RULE = 1e-4   # relative L2 error of every output


#: an absolute path below a temporary folder (/tmp, /private/tmp, /var/folders/<..>/<..>/T): its folders go, the last
#: name stays. A relative path with a folder named tmp inside it (build/tmp/x.o) is left alone.
TEMP_PATH = re.compile(r"(?<![\w.\-/])(?:/private)?/(?:tmp|var/folders/[^/\s]+/[^/\s]+/T)/(?:[^/\s]+/)*")


def scrub(text: str) -> str:
    text = TEMP_PATH.sub("TMP/", text)
    text = re.sub(r"/Users/[A-Za-z0-9_.-]+", "HOME", text)
    return text


def number(text: str) -> int:
    return int(text.replace(",", ""))


def parse_log(path: Path) -> dict:
    log = re.sub(r"PASS:[^\]]*\]\s*", "", path.read_text(errors="replace").replace("\r", "\n"))
    out: dict = {}
    m = re.search(r"device\.desc\s*:\s*(.+)", log)
    out["device"] = m.group(1).strip() if m else None
    m = re.search(r"device\.attrs\s*:\s*(.+)", log)
    out["device_attrs"] = m.group(1).strip() if m else None
    for key in ("mcu_freq", "npu_freq", "noc_freq", "nic_freq"):
        mm = re.search(key + r"=(\d+)MHz", out["device_attrs"] or "")
        out[key + "_mhz"] = int(mm.group(1)) if mm else None
    m = re.search(r"runtime lib\s*:\s*(.+)", log)
    out["runtime"] = m.group(1).strip() if m else None
    m = re.search(r"nb sample\(s\)\s*:\s*(\d+)", log)
    out["samples"] = int(m.group(1)) if m else None
    m = re.search(r"duration\s*:\s*([\d.]+) ms by sample \(([\d.]+)/([\d.]+)/([\d.]+)\)", log)
    if m:
        out["duration_ms"] = {"mean": float(m.group(1)), "min": float(m.group(2)), "max": float(m.group(3)), "std": float(m.group(4))}
    m = re.search(r"CPU cycles\s*:\s*\[\s*([\d,]+)\s+([\d,]+)\s+([\d,]+)\s*\]", log)
    if m:
        triple = [number(m.group(i)) for i in (1, 2, 3)]
        out["cpu_cycles"] = {"counters": triple, "sum": sum(triple)}
        if out.get("mcu_freq_mhz"):
            out["ms_from_cycles"] = round(sum(triple) / (out["mcu_freq_mhz"] * 1e6) * 1e3, 5)
    blocks = []
    for m in re.finditer(r"^\s*(\d+)\s+\S+\s+epoch \((SW|EC|HW)\)\s+([\d.]+)\s+([\d.]+)%\s+[\d.]+%\s+\[\s*([\d,]+)\s+([\d,]+)\s+([\d,]+)\s*\]\s+(\S.*?)\s*$", log, re.M):
        triple = [number(m.group(i)) for i in (5, 6, 7)]
        blocks.append({"id": int(m.group(1)), "type": m.group(2), "ms": float(m.group(3)), "percent": float(m.group(4)), "counters": triple, "cycles": sum(triple), "name": m.group(8)})
    out["blocks"] = blocks
    m = re.search(r"HW:\s*([\d.]+)%,\s*SW:\s*([\d.]+)%,\s*SW ctrl:\s*([\d.]+)%", log)
    if m:
        out["share_percent"] = {"hardware": float(m.group(1)), "software": float(m.group(2)), "software_control": float(m.group(3))}
    out["x_cross"] = [{"l2r": float(m.group(1)), "cos": float(m.group(2)), "tensor": m.group(3)} for m in re.finditer(
        r"X-cross #\d+\s+\S+\s+[\d.]+\s+[\d.]+\s+([\d.]+)\s+-?[\d.]+\s+[\d.]+\s+\S+\s+[\d.]+\s+([\d.]+)\s+'([^']+)'", log)]
    return out


def judge(rule: str, outputs: list) -> dict:
    worst_steps = max((o.get("max_abs_difference_in_steps", 0.0) for o in outputs if "step" in o), default=0.0)
    worst_l2 = max((o["relative_l2"] for o in outputs), default=0.0)
    different = sum(o["different"] for o in outputs)
    total = sum(o["samples"] * o["items"] for o in outputs)
    if rule == "one_step":
        ok = all(o.get("within_one_step", False) for o in outputs)
        text = "every output element within one quantization step of the reference"
    else:
        ok = worst_l2 <= FLOAT_RULE
        text = f"relative L2 error of every output at most {FLOAT_RULE:g}"
    return {"rule": text, "inside_the_rule": bool(ok), "elements_different": different, "elements": total,
            "largest_difference_in_steps": round(worst_steps, 3), "largest_relative_l2": worst_l2}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    val = args.work / "val"
    args.out.mkdir(parents=True, exist_ok=True)
    results: dict = {"builds": {}}
    for build, meta in BUILDS.items():
        entry = {"label": meta["label"], "farm_cycles_dk_800_1000": meta["farm_cycles"], "runs": {}}
        for folder in sorted(val.glob(f"{build}_*")):
            tag = folder.name[len(build) + 1:]
            if not (folder / "validate.log").exists():
                continue
            run = parse_log(folder / "validate.log")
            run["times"] = (folder / "run_times.txt").read_text().split("\n")[:3] if (folder / "run_times.txt").exists() else None
            cmp_path = folder / "output_comparison.json"
            if cmp_path.exists():
                outputs = json.loads(cmp_path.read_text())["outputs"]
                run["outputs"] = outputs
                run["agreement"] = judge(meta["rule"], outputs)
            entry["runs"][tag] = run
            report = folder / "out/network_validate_report.txt"
            if report.exists():
                (args.out / f"validate_report_{build}_{tag}.txt").write_text(scrub(report.read_text(errors="replace")))
        results["builds"][build] = entry
    (args.out / "npu_results.json").write_text(json.dumps(results, indent=1) + "\n")

    lines = ["# The cell's builds on the Neural-ART accelerator of the NUCLEO-N657X0-Q: runs as measured", "",
             "Processor cycles of one inference as ST's validation tool reports them from the board (sum of its three counters). "
             "Farm: the same build on ST's board farm (STM32N6570-DK, processor 800 MHz, accelerator 1 GHz, weights in the external Flash).", "",
             "| build | run | clocks (processor / accelerator) [MHz] | inputs | cycles | time [ms] | blocks (software / accelerator) | farm cycles | agreement with the reference |",
             "|---|---|---|---:|---:|---:|---|---:|---|"]
    for build, entry in results["builds"].items():
        for tag, run in entry["runs"].items():
            if "cpu_cycles" not in run:
                continue
            sw = sum(1 for b in run["blocks"] if b["type"] == "SW")
            hw = sum(1 for b in run["blocks"] if b["type"] != "SW")
            a = run.get("agreement")
            agree = "not compared" if not a else (
                f"{'inside' if a['inside_the_rule'] else 'OUTSIDE'} the rule: {a['elements_different']} of {a['elements']} values differ, "
                f"largest {a['largest_difference_in_steps']:g} steps, relative L2 at most {a['largest_relative_l2']:.2g}")
            lines.append(f"| {entry['label']} | {tag} | {run['mcu_freq_mhz']} / {run['npu_freq_mhz']} | {run['samples']} | {run['cpu_cycles']['sum']:,} | "
                         f"{run['ms_from_cycles']:.4f} | {sw} / {hw} | {entry['farm_cycles_dk_800_1000']:,} | {agree} |")
    (args.out / "npu_results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[4:]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
