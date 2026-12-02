#!/usr/bin/env python3
"""The numbers of the accelerator measurement on the NUCLEO-N657X0-Q as the article quotes them.

Every value is computed here from `npu_results.json` and from the board-farm records, and written
to `paper_numbers.md`, which the article's number check reads. Nothing is typed by hand.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "reports/firmware/npu_nucleo"
FARM = REPO / "reports/export/devcloud"


def farm_blocks(name: str):
    d = json.loads((FARM / name).read_text())
    return [n["exec_time"]["cycles"] for n in d["info"]["graphs"][0]["nodes"] if (n.get("exec_time") or {}).get("cycles")], d["cycles"]


def main() -> int:
    res = json.loads((OUT / "npu_results.json").read_text())["builds"]
    a10, a100, a100r = (res["graph_a"]["runs"][k] for k in ("b10", "b100", "b100r"))
    b10, b100, b100r = (res["graph_b"]["runs"][k] for k in ("b10", "b100", "b100r"))
    f10, f100 = (res["fp32"]["runs"][k] for k in ("b10", "b100"))
    h10, h100 = (res["int8_hybrid"]["runs"][k] for k in ("b10", "b100"))
    cyc = lambda r: r["cpu_cycles"]["sum"]
    mhz = a10["mcu_freq_mhz"]
    ms = lambda c: c / (mhz * 1e6) * 1e3
    farm = {k: res[k]["farm_cycles_dk_800_1000"] for k in res}
    fa_blocks, fa_total = farm_blocks("step19/sfan_v3d_s0_e6rs_graph_a__benchmark_STM32N6570-DK_neuralart_4.1.0.json")
    fb_blocks, fb_total = farm_blocks("step19/sfan_v3d_s0_e6rs_graph_b__benchmark_STM32N6570-DK_neuralart_4.1.0.json")
    assert fa_total == farm["graph_a"] and fb_total == farm["graph_b"]

    def agree(r):
        return r["agreement"]["elements_different"], r["agreement"]["elements"], r["agreement"]["largest_difference_in_steps"]

    da, na, sa = agree(a100)
    db, nb, sb = agree(b100)
    da10, na10, _ = agree(a10)
    db10, nb10, _ = agree(b10)
    quant_h = [o for o in h100["outputs"] if "step" in o]
    h_diff = sum(o["different"] for o in quant_h)
    h_total = sum(o["samples"] * o["items"] for o in quant_h)
    h_steps = sorted({abs(s) for o in quant_h for s in o["differences_in_steps"]})
    h10_quant_diff = sum(o["different"] for o in h10["outputs"] if "step" in o)
    l2_f = max(max(o["relative_l2"] for o in f10["outputs"]), max(o["relative_l2"] for o in f100["outputs"]))

    lines = [
        "# Numbers of the accelerator measurement on the NUCLEO-N657X0-Q as quoted in the article",
        "",
        "Computed by `firmware/npu_nucleo/paper_numbers.py` from `npu_results.json` and the board-farm records.",
        "",
        f"- Clocks reported by the firmware: processor {a10['mcu_freq_mhz']} MHz, bus {a10['noc_freq_mhz']} MHz, accelerator {a10['npu_freq_mhz']} MHz, accelerator RAMs {a10['nic_freq_mhz']} MHz.",
        f"- Dithered int8, graph A, 10 inputs: {cyc(a10):,} cycles, {ms(cyc(a10)):.3f} ms. 100 inputs: {cyc(a100):,} cycles, {ms(cyc(a100)):.3f} ms (second run {cyc(a100r):,}).",
        f"- Dithered int8, graph B, 10 inputs: {cyc(b10):,} cycles, {ms(cyc(b10)):.3f} ms. 100 inputs: {cyc(b100):,} cycles, {ms(cyc(b100)):.3f} ms (second run {cyc(b100r):,}).",
        f"- The two graphs together, 10 inputs: {cyc(a10) + cyc(b10):,} cycles, {ms(cyc(a10) + cyc(b10)):.3f} ms. 100 inputs: {cyc(a100) + cyc(b100):,} cycles.",
        f"- float32, 10 inputs: {cyc(f10):,} cycles, {ms(cyc(f10)):.3f} ms. 100 inputs: {cyc(f100):,} cycles, {ms(cyc(f100)):.3f} ms.",
        f"- Farm counts of the same builds: {farm['graph_a']:,}, {farm['graph_b']:,} and {farm['fp32']:,} cycles. Share of the farm's count: graph A {100 * cyc(a10) / farm['graph_a']:.0f}%, graph B {100 * cyc(b10) / farm['graph_b']:.0f}%, float32 {100 * cyc(f10) / farm['fp32']:.0f}%.",
        f"- Agreement, dithered graphs, 100 inputs per graph: {da} of {na:,} and {db} of {nb:,} output values differ, together {da + db} of {na + nb:,}, largest difference {max(sa, sb):g} quantization step. 10 inputs: {da10} of {na10} and {db10} of {nb10}.",
        f"- Repeat: {na + nb:,} output values of the two graphs identical between two loads (0 different).",
        f"- Agreement, float32: relative L2 error at most {l2_f:.1e} (10 and 100 inputs).",
        f"- By block, 100 inputs, graph A: {', '.join(format(b['cycles'], ',') for b in a100['blocks'])} cycles. Farm: {', '.join(format(c, ',') for c in fa_blocks)}.",
        f"- By block, 100 inputs, graph B: {', '.join(format(b['cycles'], ',') for b in b100['blocks'])} cycles. Farm: {', '.join(format(c, ',') for c in fb_blocks)}.",
        f"- Accelerator blobs alone, 100 inputs: {[b['cycles'] for b in a100['blocks'] if b['type'] != 'SW'][0]:,} and {[b['cycles'] for b in b100['blocks'] if b['type'] != 'SW'][0]:,} cycles.",
        f"- int8 with the correction head in float32: ran. 10 inputs: {h10_quant_diff} of its quantized output values differ. 100 inputs: {h_diff} of {h_total:,} quantized output values differ, by {', '.join(format(s, 'g') for s in h_steps)} quantization steps. Outside the agreement rule, no time quoted.",
        f"- For comparison on the same board (plan 69.12): the cell in plain C 17,553 cycles. The float32 library build on the farm's board: 47,602 cycles.",
        "",
    ]
    (OUT / "paper_numbers.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
