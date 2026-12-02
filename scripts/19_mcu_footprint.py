"""the specification: the quantization × microcontroller footprint table from the Developer Cloud campaign.

    python -I scripts/19_mcu_footprint.py            # reads reports/export/devcloud/mcu/*.json, writes mcu_footprint.{json,md}

Reads the 80 benchmark result files of ST's board farm (five seed-0 builds × 15 MCU boards on the plain CPU path, Core
4.1.0-20732, ``optimization balanced`` except the STM32N6570-DK; plus the STM32MP257F-EV1 through the MPU route, service
2.2.0, ONNX Runtime 1.19.2) and the accuracy record of every build (step 7b/7c/17 JSONs, not recomputed). Writes
``reports/export/devcloud/mcu_footprint.json`` and ``mcu_footprint.md`` (tables only). No measurement is made here.
"""
from __future__ import annotations

import glob
import json
import os
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MCU_DIR = REPO / "reports" / "export" / "devcloud" / "mcu"
OUT_JSON = REPO / "reports" / "export" / "devcloud" / "mcu_footprint.json"
OUT_MD = REPO / "reports" / "export" / "devcloud" / "mcu_footprint.md"
BUILDS = ("fp32", "int8_full", "int8_hybrid", "a16w8", "a16w16")
BUILD_LABEL = {"fp32": "float32 (deployed cell)", "int8_full": "int8, every tensor", "int8_hybrid": "int8, head in float",
               "a16w8": "16-bit activations, int8 weights", "a16w16": "16-bit weights and activations"}
# core per board, from the farm's listing (the H7B3I reports its device as UNKNOWN; its core is the Cortex-M7 of the STM32H7B3)
CORE = {"NUCLEO-F401RE": "Cortex-M4", "NUCLEO-G474RE": "Cortex-M4", "STM32L4R9I-DISCO": "Cortex-M4",
        "B-U585I-IOT02A": "Cortex-M33", "NUCLEO-C5A3ZG": "Cortex-M33", "NUCLEO-U3C5ZI-Q": "Cortex-M33", "STM32H573I-DK": "Cortex-M33",
        "NUCLEO-H743ZI2": "Cortex-M7", "STM32F769I-DISCO": "Cortex-M7", "STM32H735G-DK": "Cortex-M7", "STM32H7B3I-DK": "Cortex-M7",
        "STM32H7P5I-DK": "Cortex-M7", "STM32H7S78-DK": "Cortex-M7", "STM32N6570-DK": "Cortex-M55",
        "SR5E1-EVBE3000D": "Stellar E (Cortex-M7)", "STM32MP257F-EV1": "MPU (Cortex-A35, ONNX Runtime)"}
ORDER = ["NUCLEO-F401RE", "NUCLEO-U3C5ZI-Q", "STM32L4R9I-DISCO", "NUCLEO-C5A3ZG", "B-U585I-IOT02A", "NUCLEO-G474RE",
         "STM32F769I-DISCO", "STM32H573I-DK", "STM32H7B3I-DK", "SR5E1-EVBE3000D", "NUCLEO-H743ZI2", "STM32H7P5I-DK",
         "STM32H735G-DK", "STM32H7S78-DK", "STM32N6570-DK", "STM32MP257F-EV1"]
NAME_RE = re.compile(r"(fp32|int8_full|int8_hybrid|a16w8|a16w16)__(.+?)_(stm32\w+|stellar-e|mpu)_(\d\.\d\.\d)\.json$")


def read_rows() -> list[dict]:
    rows = []
    for f in sorted(glob.glob(str(MCU_DIR / "*.json"))):
        m = NAME_RE.match(os.path.basename(f))
        if not m:
            continue
        build, board, target, ver = m.groups()
        d = json.load(open(f, encoding="utf-8"))
        info = d.get("info") or {}
        mf = info.get("memory_footprint") or {}
        cyc = d.get("cycles"); ms = d.get("duration_ms")
        val = info.get("validation") or {}
        l2r = None
        if val.get("val_metrics"):
            l2r = max(float(x.get("l2r") or 0.0) for x in val["val_metrics"])
        rows.append({"board": board, "core": CORE.get(board, "?"), "build": build, "target": target, "service_version": ver,
                     "core_version": d.get("cli_version_str"), "cycles": cyc, "duration_ms": ms,
                     "clock_mhz": (round(cyc / ms / 1000.0) if cyc and ms else None),
                     "rom_b": d.get("rom_size"), "ram_b": d.get("ram_size"), "weights_b": d.get("weights"),
                     "kernel_flash_b": mf.get("kernel_flash"), "toolchain_flash_b": mf.get("toolchain_flash"),
                     "activations_b": d.get("activations_size"), "kernel_ram_b": mf.get("kernel_ram"),
                     "xcross_l2r_max": l2r, "file": os.path.relpath(f, REPO)})
    return rows


def accuracy_record() -> dict:
    """The gate figures of every build (worst over the 14 replays and the seeds read; step 7b/7c/17), plus the label parity."""
    L = json.load(open(REPO / "reports" / "step17_quant_ladder.json", encoding="utf-8"))
    C = json.load(open(REPO / "reports" / "export" / "qat" / "step7c_results.json", encoding="utf-8"))
    by = {}
    for r in L["rows"]:
        by.setdefault(r["build"], {})[r["seed"]] = r
    def gate(build):
        rs = by[build]
        return {"seeds": sorted(rs), "worst_d_linf_k": round(max(r["worst_d_linf"] for r in rs.values()), 3),
                "worst_deviation_k": round(max(r["worst_max_abs_diff"] for r in rs.values()), 3),
                "worst_trend_k": round(max(r["worst_trend_k"] for r in rs.values()), 3),
                "pass_seeds": [s for s, r in rs.items() if r["pass"]], "verdict_per_seed": {s: r["verdict"] for s, r in rs.items()}}
    def parity(tag):
        p = C["tags"][tag]["gate"]["parity"]
        return {init: {"pooled_mse_fp32_k2": round(p[init]["pooled_mse_orig"], 3), "pooled_mse_q_k2": round(p[init]["int8"]["pooled_mse"], 3),
                       "delta_mse_k2": round(p[init]["int8"]["d_mse"], 3), "worst_d_linf_k": round(p[init]["int8"]["worst_d_linf"], 3),
                       "pass": bool(p[init]["int8"]["pass"])} for init in ("oracle", "cold")}
    return {
        "fp32": {"config": "float32 weights and activations; the reference", "gate": "reference (reproduces the trained model to 6.1e-6 K)"},
        "int8_full": {"config": "int8 per-channel symmetric weights (max abs(W) / 127), int8 asymmetric activations, MinMax on 4,096 real rows, onnxruntime QDQ",
                      "gate": gate("int8 full"), "label_parity_seed0": parity("full_int8_ptq")},
        "int8_hybrid": {"config": "as int8_full, the correction head (fc_tok, fc_phi, Add, Tanh, out_rho, out_mu) in float32",
                        "gate": gate("int8 head-float"), "label_parity_seed0": parity("head_float_ptq"),
                        "qat_best_seed0": {"gate": gate("int8 head-float QAT"), "label_parity": parity("head_float_learn")}},
        "a16w8": {"config": "int16 asymmetric activations, int8 per-channel weights, int32 biases, MinMax, onnxruntime QDQ", "gate": gate("a16w8")},
        "a16w16": {"config": "int16 per-tensor weights and int16 activations, MinMax, onnxruntime QDQ; AMD Quark INT16 gives the same verdict",
                   "gate": gate("a16w16"), "quark": gate("quark-a16w16")},
        "gate_definition": "per profile, 14 stateful replays (fold-C test G + 58 + 71, lsq and cold): ΔL∞ ≤ 0.2 K, ‖ŷ_q − ŷ_fp32‖∞ ≤ 0.3 K, |OLS trend × duration| ≤ 0.1 K",
    }


def fmt_int(x):
    return f"{x:,}" if isinstance(x, int) else ("–" if x is None else str(x))


def render(rows: list[dict], acc: dict) -> str:
    boards = [b for b in ORDER if any(r["board"] == b for r in rows)]
    def cell(board, build):
        r = next((r for r in rows if r["board"] == board and r["build"] == build), None)
        if r is None:
            return "–"
        if r["cycles"] is None:
            return f"{r['duration_ms']:.3f} ms"
        return f"{r['cycles']:,} / {r['duration_ms']:.4f}"
    out = ["## Time per inference: cycles / ms (plain CPU path, one inference of the per-step network cell)", "",
           "| board | core | clock [MHz] | " + " | ".join(BUILD_LABEL[b] for b in BUILDS) + " |", "|---|---|---:|" + "---|" * len(BUILDS)]
    for b in boards:
        r0 = next((r for r in rows if r["board"] == b and r["clock_mhz"]), None)
        out.append(f"| {b} | {CORE.get(b, '?')} | {r0['clock_mhz'] if r0 else '–'} | " + " | ".join(cell(b, x) for x in BUILDS) + " |")
    out += ["", "## Footprint per build (bytes; min–max over the 15 MCU boards)", "",
            "| build | ROM total | weights | kernels | toolchain | RAM total | activations | kernel RAM | X-cross relative L2 error, max |",
            "|---|---|---|---|---|---|---|---|---|"]
    for build in BUILDS:
        rs = [r for r in rows if r["build"] == build and r["cycles"] is not None]
        def mm(key):
            v = [r[key] for r in rs if r[key] is not None]
            return (f"{min(v):,}" if min(v) == max(v) else f"{min(v):,}–{max(v):,}") if v else "–"
        l2 = max((r["xcross_l2r_max"] or 0.0) for r in rs)
        out.append(f"| {BUILD_LABEL[build]} | {mm('rom_b')} | {mm('weights_b')} | {mm('kernel_flash_b')} | {mm('toolchain_flash_b')} | {mm('ram_b')} | {mm('activations_b')} | {mm('kernel_ram_b')} | {l2:.2e} |")
    out += ["", "## Accuracy record per build (not measured here; step 7b/7c/17 reads, the gate unchanged)", "",
            "| build | configuration | gate: worst ΔL∞ / deviation / trend [K] over the seeds read | seeds passing | label parity on test G, seed 0 (Δ pooled MSE oracle / cold, K²) |", "|---|---|---|---|---|"]
    for build in BUILDS:
        a = acc[build]; g = a["gate"]
        if isinstance(g, dict):
            gs = f"{g['worst_d_linf_k']} / {g['worst_deviation_k']} / {g['worst_trend_k']}"; ps = f"{len(g['pass_seeds'])} of {len(g['seeds'])}"
        else:
            gs = g; ps = "reference"
        par = a.get("label_parity_seed0")
        pl = f"{par['oracle']['delta_mse_k2']:+.3f} / {par['cold']['delta_mse_k2']:+.3f}" if par else ("reference: 0.833 / 7.691" if build == "fp32" else "not computed for the 16-bit PTQ builds")
        out.append(f"| {BUILD_LABEL[build]} | {a['config']} | {gs} | {ps} | {pl} |")
    out.append(""); out.append(f"Gate: {acc['gate_definition']}.")
    return "\n".join(out) + "\n"


def main() -> int:
    rows = read_rows(); acc = accuracy_record()
    OUT_JSON.write_text(json.dumps({"plan": "§42", "source": "reports/export/devcloud/mcu/*.json (ST Edge AI Developer Cloud board farm)",
                                    "rows": rows, "accuracy_record": acc}, indent=1), encoding="utf-8")
    OUT_MD.write_text("# Quantization × microcontroller: footprint, time and the accuracy record (plan §42)\n\n" + render(rows, acc), encoding="utf-8")
    print(f"{len(rows)} rows -> {OUT_JSON.relative_to(REPO)}, {OUT_MD.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
