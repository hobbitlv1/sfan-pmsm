#!/usr/bin/env python3
"""Check a linked NPU test image before it may be loaded onto the board.

What this check is: a tripwire beside the removal at source level (`make_private_copy.py`), not a
proof. It reads the ELF, binds the binary and the map to that ELF, and fails on any sign of the
fuse controller, an I2C bus or an XSPI interface, and on any use of the power controller or of the
two supply pins' ports beyond the few uses of ST's standard code that are named below.

The image passes only if ALL of these hold:
  1. BINDING. The binary equals, byte for byte, what `objcopy -O binary -S` makes of the ELF, and
     the map gives the ELF's addresses and sizes for the main sections. So the symbols, the
     disassembly, the object list and the SHA-256 of the record describe one and the same image.
  2. PLACEMENT. The lowest load address is 0x34000000 and it is the vector table's, every loaded
     section is loaded where it runs, everything lies in the first megabyte of RAM, the binary's
     length is that of the loaded sections, and the vector table gives a stack pointer and a Thumb
     start address inside the image.
  3. SYMBOLS (letter case ignored): no name of the fuse controller, OTP, fuses, the supply control,
     I2C, XSPI, the Flash and RAM components, the power driver or voltage scaling. Two kinds of
     names are allowed, each tested exactly and listed in the record: weak interrupt names of the
     vector table whose address is that of Default_Handler, and two clock-query helpers of ST's
     clock driver that only read the clock controller.
  4. OBJECTS. None of the removed drivers among the object files named in the map.
  5. CONSTANTS AND ADDRESSES IN CODE. The disassembly is followed function by function. A register
     that is loaded with a constant (from a literal pool, by movw/movt, by mov), or derived from
     one by adding or subtracting a constant, is tracked, and every memory access through a
     tracked register is resolved. Every literal-pool word (as the disassembler marks it), every
     tracked constant and every resolved address is tested against the register blocks:
       * HARD blocks (BSEC, I2C1 to I2C4, XSPI1 to XSPI3, the XSPI manager): any constant or
         address inside one fails the image.
       * GUARDED blocks (the power controller PWR, and the ports GPIOB and GPIOF that hold the
         supply pins PB12 of later Nucleo boards and PF4 of the DK): allowed only as the uses
         of ST's standard code that were read in the disassembly and in the source:
           - `SystemInit` (ST's start-up template): the power controller's three supply-monitoring
             registers at offsets 0x34, 0x38 and 0x3C, where it sets the supply-valid bits.
           - `HAL_RCCEx_PeriphCLKConfig` (ST's clock driver): the power controller's register at
             offset 0x2C, the write-protection bit of the backup domain.
           - `HAL_GPIO_Init` (ST's GPIO driver): the addresses of GPIOB and GPIOF as values that
             the port argument is compared with. No memory access through them.
         A constant of a guarded block in any other function, or any other access, fails the image.
     This is a linear reading without branches: it finds the usual forms of register access
     (base plus offset), not every possible computation.
  6. DATA. In every loaded section that is not code, no 32-bit value at any byte offset lies in a
     hard or guarded block, so that a pointer in a table, packed or not, is found as well.

Register blocks from ST's device header stm32n657xx.h, secure (0x5...) and non-secure (0x4...) alias.

Exit code 0 only on a pass. A JSON record is written beside the binary.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

FORBIDDEN_SYMBOLS = re.compile(
    r"bsec|otp|fuse|smps|i2c|xspi|mx25|mx66|aps256|upscale|pwr|voltagescal|configsupply|vddcore|vddio", re.IGNORECASE
)
# read-only clock queries inside HAL_RCCEx_GetPeriphCLKFreq (stm32n6xx_hal_rcc_ex.c): they read RCC registers only
ALLOWED_EXACT = {"RCCEx_GetI2CCLKFreq", "RCCEx_GetXSPICLKFreq"}
FORBIDDEN_OBJECTS = re.compile(r"hal_bsec|hal_i2c|hal_xspi|nucleo_xspi|nucleo_bus|stm32n6xx_nucleo\.o|mx25um|mx66uw|aps256|discovery", re.IGNORECASE)

HARD = {"BSEC", "I2C1", "I2C2", "I2C3", "I2C4", "XSPI1", "XSPI2", "XSPIM", "XSPI3"}
GUARDED = {"PWR", "GPIOB", "GPIOF"}
# function -> family -> "compare" (the constant is never used for an access) or the set of allowed register offsets
ALLOWED_USES = {
    "SystemInit": {"PWR": {0x34, 0x38, 0x3C}},
    "HAL_RCCEx_PeriphCLKConfig": {"PWR": {0x2C}},
    "HAL_GPIO_Init": {"GPIOB": "compare", "GPIOF": "compare"},
}

BLOCKS = []  # (family, alias, base, size)
for sec, periph in (("S", 0x50000000), ("NS", 0x40000000)):
    apb1, apb4, ahb4, ahb5 = periph, periph + 0x06000000, periph + 0x06020000, periph + 0x08020000
    BLOCKS += [
        ("I2C1", sec, apb1 + 0x5400, 0x400),
        ("I2C2", sec, apb1 + 0x5800, 0x400),
        ("I2C3", sec, apb1 + 0x5C00, 0x400),
        ("I2C4", sec, apb4 + 0x1C00, 0x400),
        ("BSEC", sec, apb4 + 0x9000, 0x1000),
        ("GPIOB", sec, ahb4 + 0x0400, 0x400),
        ("GPIOF", sec, ahb4 + 0x1400, 0x400),
        ("PWR", sec, ahb4 + 0x4800, 0x400),
        ("XSPI1", sec, ahb5 + 0x5000, 0x1000),
        ("XSPI2", sec, ahb5 + 0xA000, 0x1000),
        ("XSPIM", sec, ahb5 + 0xB400, 0x400),
        ("XSPI3", sec, ahb5 + 0xD000, 0x1000),
    ]
assert {b[0] for b in BLOCKS} == HARD | GUARDED

RAM_START, RAM_END = 0x34000000, 0x34100000
BOUND_SECTIONS = (".isr_vector", ".text", ".rodata", ".data", ".bss")

REG_ALIAS = {"sl": "r10", "fp": "r11", "ip": "r12"}
REG = r"(r\d{1,2}|sl|fp|ip|sp|lr|pc)"
IMM = r"#(-?(?:0x[0-9a-fA-F]+|\d+))"
NO_WRITE = ("str", "cmp", "cmn", "tst", "teq", "cb", "it", "push", "nop", "svc", "bkpt", "msr", "wf", "dsb", "isb", "cps", "vstr", "vpush", "tb")
BRANCH = re.compile(r"b(x|xns)?(eq|ne|cs|hs|cc|lo|mi|pl|vs|vc|hi|ls|ge|lt|gt|le|al)?")


def run(cmd) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def block_of(value: int):
    """(family, alias, offset inside the block) or None."""
    value &= 0xFFFFFFFF
    for family, alias, base, size in BLOCKS:
        if base <= value < base + size:
            return family, alias, value - base
    return None


def reg_name(text: str) -> str:
    return REG_ALIAS.get(text, text)


def imm_value(text: str) -> int:
    return int(text, 0)


def sections_of(objdump: str, elf: Path):
    out = run([objdump, "-h", str(elf)]).splitlines()
    sections = []
    for i, line in enumerate(out):
        m = re.match(r"^\s*\d+\s+(\S+)\s+([0-9a-f]{8})\s+([0-9a-f]{8})\s+([0-9a-f]{8})\s+([0-9a-f]{8})", line)
        if m:
            flags = out[i + 1] if i + 1 < len(out) else ""
            sections.append({"name": m.group(1), "size": int(m.group(2), 16), "vma": int(m.group(3), 16), "lma": int(m.group(4), 16),
                             "load": "LOAD" in flags, "alloc": "ALLOC" in flags, "code": "CODE" in flags})
    return sections


def follow_code(disasm: str, word_at):
    """Linear constant tracking per function.

    Returns events {func, at, value, family, alias, offset, kind} with kind one of
    "literal" (a literal-pool word), "constant" (a tracked register value) and "access"
    (a memory access through a tracked register), for values inside a register block.
    """
    events = []
    regs: dict[str, int] = {}
    func = "?"
    for line in disasm.splitlines():
        m = re.match(r"^[0-9a-f]{8} <([^>]+)>:$", line)
        if m:
            regs, func = {}, m.group(1)
            continue
        m = re.match(r"^\s*([0-9a-f]{8}):\s+((?:[0-9a-f]{4}\s)+|[0-9a-f]{8}\s)\s*(\S+)\s*(.*)$", line)
        if not m:
            continue
        addr, mnem, ops = int(m.group(1), 16), m.group(3), m.group(4)
        lit = re.search(r"@ \(([0-9a-f]{8})", ops)
        ops_clean = re.split(r"\s*[@;]", ops)[0].strip()

        def note(value: int, kind: str):
            hit = block_of(value)
            if hit:
                events.append({"func": func, "at": f"0x{addr:08x}", "value": f"0x{value & 0xFFFFFFFF:08x}", "family": hit[0], "alias": hit[1],
                               "offset": hit[2], "kind": kind, "line": f"{mnem} {ops_clean}"[:60]})

        if mnem == ".word":
            mw = re.match(r"0x([0-9a-f]{8})", ops_clean)
            if mw:
                note(int(mw.group(1), 16), "literal")
            continue
        base_mnem = mnem.split(".")[0]

        # every memory access through a tracked register
        for mm in re.finditer(r"\[" + REG + r"(?:,\s*" + IMM + r")?\]", ops_clean):
            base = reg_name(mm.group(1))
            if base in regs:
                note(regs[base] + (imm_value(mm.group(2)) if mm.group(2) else 0), "access")

        dst_m = re.match(REG + r"\b", ops_clean)
        dst = reg_name(dst_m.group(1)) if dst_m else None
        handled = False
        if base_mnem == "ldr" and dst and "[pc" in ops_clean and lit:
            value = word_at(int(lit.group(1), 16))
            if value is not None:
                regs[dst] = value
                note(value, "constant")
                handled = True
        elif base_mnem == "movw" and dst:
            mm = re.search(IMM, ops_clean)
            if mm:
                regs[dst] = imm_value(mm.group(1)) & 0xFFFF
                handled = True
        elif base_mnem == "movt" and dst:
            mm = re.search(IMM, ops_clean)
            if mm and dst in regs:
                regs[dst] = ((imm_value(mm.group(1)) & 0xFFFF) << 16) | (regs[dst] & 0xFFFF)
                note(regs[dst], "constant")
                handled = True
        elif base_mnem in ("mov", "movs") and dst:
            mm = re.fullmatch(REG + r",\s*" + IMM, ops_clean)
            mr = re.fullmatch(REG + r",\s*" + REG, ops_clean)
            if mm:
                regs[dst] = imm_value(mm.group(2)) & 0xFFFFFFFF
                note(regs[dst], "constant")
                handled = True
            elif mr and reg_name(mr.group(2)) in regs:
                regs[dst] = regs[reg_name(mr.group(2))]
                handled = True
        elif base_mnem in ("add", "adds", "addw", "sub", "subs", "subw") and dst:
            sign = -1 if base_mnem.startswith("sub") else 1
            m3 = re.fullmatch(REG + r",\s*" + REG + r",\s*" + IMM, ops_clean)
            m2 = re.fullmatch(REG + r",\s*" + IMM, ops_clean)
            if m3 and reg_name(m3.group(2)) in regs:
                regs[dst] = (regs[reg_name(m3.group(2))] + sign * imm_value(m3.group(3))) & 0xFFFFFFFF
                note(regs[dst], "constant")
                handled = True
            elif m2 and dst in regs:
                regs[dst] = (regs[dst] + sign * imm_value(m2.group(2))) & 0xFFFFFFFF
                note(regs[dst], "constant")
                handled = True
        if handled:
            continue
        if base_mnem in ("bl", "blx"):
            for r in ("r0", "r1", "r2", "r3", "r12", "lr"):
                regs.pop(r, None)
        elif base_mnem.startswith(("pop", "ldm")):
            regs = {}
        elif dst and (base_mnem.startswith("strex") or not (base_mnem.startswith(NO_WRITE) or BRANCH.fullmatch(base_mnem))):
            regs.pop(dst, None)
            if base_mnem.startswith(("ldrd", "umull", "smull", "umlal", "smlal")):  # two destination registers
                second = re.match(REG + r",\s*" + REG, ops_clean)
                if second:
                    regs.pop(reg_name(second.group(2)), None)
        # writeback forms change the base register
        wb = re.search(r"\[" + REG + r"[^\]]*\]!", ops_clean) or re.search(r"\[" + REG + r"\],\s*#", ops_clean)
        if wb:
            regs.pop(reg_name(wb.group(1)), None)
    return events


def judge(events):
    """Split the events into failures and allowed uses of the guarded blocks."""
    bad, allowed = [], collections.Counter()
    for e in events:
        family, func = e["family"], e["func"]
        rule = ALLOWED_USES.get(func, {}).get(family) if family in GUARDED else None
        if family in HARD or rule is None:
            bad.append(e)
        elif e["kind"] in ("literal", "constant"):
            base_only = e["offset"] == 0
            if rule == "compare" or base_only:
                allowed[f"{func}: address of {family} ({e['alias']}) as a {e['kind']}"] += 1
            else:
                bad.append(e)
        elif rule == "compare" or e["offset"] not in rule:   # an access
            bad.append(e)
        else:
            allowed[f"{func}: access to {family}+0x{e['offset']:02x} ({e['alias']})"] += 1
    return bad, allowed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--elf", required=True, type=Path)
    ap.add_argument("--bin", required=True, type=Path)
    ap.add_argument("--map", required=True, type=Path)
    ap.add_argument("--gcc-bin", required=True, type=Path, help="folder with arm-none-eabi-nm, -objdump and -objcopy")
    args = ap.parse_args()

    nm = str(args.gcc_bin / "arm-none-eabi-nm")
    objdump = str(args.gcc_bin / "arm-none-eabi-objdump")
    objcopy = str(args.gcc_bin / "arm-none-eabi-objcopy")
    problems = []
    data = args.bin.read_bytes()

    # 1. binding of the binary and of the map to the ELF
    with tempfile.TemporaryDirectory() as tmp:
        again = Path(tmp) / "from_elf.bin"
        subprocess.run([objcopy, "-O", "binary", "-S", str(args.elf), str(again)], check=True, capture_output=True)
        if again.read_bytes() != data:
            problems.append({"check": "binding", "found": "the binary is not the one that objcopy makes of this ELF"})
    sections = sections_of(objdump, args.elf)
    by_name = {s["name"]: s for s in sections}
    map_text = args.map.read_text(encoding="utf-8", errors="replace")
    for name in BOUND_SECTIONS:
        m = re.search(r"(?m)^" + re.escape(name) + r"\s+0x([0-9a-f]+)\s+0x([0-9a-f]+)\s*$", map_text)
        s = by_name.get(name)
        if not m or not s or (int(m.group(1), 16), int(m.group(2), 16)) != (s["vma"], s["size"]):
            problems.append({"check": "binding", "found": f"the map and the ELF disagree on section {name}"})

    # 2. placement
    loaded = [s for s in sections if s["load"] and s["size"]]
    sp, pc = struct.unpack_from("<II", data, 0)
    placement = {"size": len(data), "stack_pointer": f"0x{sp:08x}", "start_address": f"0x{pc:08x}"}
    if not loaded or min(s["lma"] for s in loaded) != RAM_START or by_name.get(".isr_vector", {}).get("vma") != RAM_START:
        problems.append({"check": "placement", "found": "the lowest load address is not 0x34000000 or it is not the vector table"})
    for s in loaded:
        if s["lma"] != s["vma"]:
            problems.append({"check": "placement", "found": f"section {s['name']} is loaded at {s['lma']:#x} and runs at {s['vma']:#x}"})
    if loaded and max(s["lma"] + s["size"] for s in loaded) - RAM_START != len(data):
        problems.append({"check": "placement", "found": "the binary's length is not that of the loaded sections"})
    for s in sections:
        if s["alloc"] and s["size"] and not (RAM_START <= s["vma"] and s["vma"] + s["size"] <= RAM_END):
            problems.append({"check": "placement", "found": f"section {s['name']} at {s['vma']:#x} size {s['size']:#x} outside the first megabyte"})
    if not (RAM_START < sp <= RAM_END):
        problems.append({"check": "placement", "found": f"stack pointer {sp:#x}"})
    if not (pc & 1) or not (RAM_START <= (pc & ~1) < RAM_START + len(data)):
        problems.append({"check": "placement", "found": f"start address {pc:#x}"})

    # 3. symbols
    table = {}
    for line in run([nm, str(args.elf)]).splitlines():
        parts = line.split()
        if len(parts) == 3:
            table[parts[2]] = (parts[0], parts[1])
        elif len(parts) == 2:
            table[parts[1]] = (None, parts[0])
    default_handler = table.get("Default_Handler", (None, None))[0]
    bad_symbols, allowed_symbols = [], []
    for s in sorted(table):
        if not FORBIDDEN_SYMBOLS.search(s):
            continue
        address, kind = table[s]
        if s in ALLOWED_EXACT:
            allowed_symbols.append(f"{s} (clock query of the RCC driver)")
        elif s.endswith("_IRQHandler") and kind == "W" and default_handler and address == default_handler:
            allowed_symbols.append(f"{s} (weak name of Default_Handler)")
        else:
            bad_symbols.append(s)
    if bad_symbols:
        problems.append({"check": "symbols", "found": bad_symbols[:40], "count": len(bad_symbols)})

    # 4. linked objects
    linked = sorted(set(re.findall(r"([\w.\-]+\.o)\b", map_text)))
    bad_objects = [o for o in linked if FORBIDDEN_OBJECTS.search(o)]
    if bad_objects:
        problems.append({"check": "objects", "found": bad_objects})

    # 5. constants and addresses in code
    def word_at(address: int):
        off = address - RAM_START
        return struct.unpack_from("<I", data, off)[0] if 0 <= off <= len(data) - 4 else None

    events = follow_code(run([objdump, "-d", str(args.elf)]), word_at)
    bad_events, allowed_uses = judge(events)
    if bad_events:
        summary = collections.Counter(f"{e['func']}: {e['kind']} {e['family']}_{e['alias']}+0x{e['offset']:x}" for e in bad_events)
        problems.append({"check": "code", "found": [f"{k} x{v}" for k, v in sorted(summary.items())][:40], "count": len(bad_events)})

    # 6. data sections, every byte offset
    data_hits = []
    for s in loaded:
        if s["code"]:
            continue
        start = s["lma"] - RAM_START
        for off in range(start, min(start + s["size"], len(data)) - 3):
            hit = block_of(struct.unpack_from("<I", data, off)[0])
            if hit:
                data_hits.append(f"{s['name']} at 0x{RAM_START + off:08x}: {hit[0]}_{hit[1]}+0x{hit[2]:x}")
    if data_hits:
        problems.append({"check": "data", "found": data_hits[:40], "count": len(data_hits)})

    record = {
        "elf": args.elf.name,
        "bin_sha256": hashlib.sha256(data).hexdigest(),
        "symbols_total": len(table),
        "symbols_allowed": allowed_symbols,
        "guarded_uses_allowed": [f"{k} x{v}" for k, v in sorted(allowed_uses.items())],
        "objects_linked": len(linked),
        "placement": placement,
        "sections_loaded": [f"{s['name']} 0x{s['lma']:08x}+0x{s['size']:x}{' code' if s['code'] else ''}" for s in loaded],
        "blocks_hard": sorted(HARD),
        "blocks_guarded": sorted(GUARDED),
        "problems": problems,
        "verdict": "PASS" if not problems else "FAIL",
    }
    args.bin.with_suffix(".image_check.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: record[k] for k in ("bin_sha256", "symbols_total", "objects_linked", "placement", "guarded_uses_allowed", "verdict")}, indent=1))
    for p in problems:
        print("PROBLEM", json.dumps(p)[:900])
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
