#!/usr/bin/env python3
"""Private copy of ST's NPU validation project for the NUCLEO-N657X0-Q, without fuse, supply or Flash code.

ST Edge AI Core 4.1.0 ships the project `Projects/STM32N6570-DK/Applications/NPU_Validation`.
As shipped its `main()` programs two OTP fuse bits on every Nucleo and DK build, raises the
core supply over I2C (overdrive is the default) and initialises the external Flash.
None of that may run on the board of this study.

This tool copies the few project files into a build folder OUTSIDE the repository and edits
the copy. ST's files are never changed in place and never committed. Every file that is copied
is pinned by its SHA-256, so a different package version stops the tool instead of being
edited at the wrong lines. Each edit is a deletion or a replacement of whole lines, and each
range is guarded by a short pattern that its first line must match.

What the copy no longer contains:
  * the fuse functions and their call (BSEC module switched off, its driver not compiled),
  * the supply change of the overdrive mode (function and call deleted, I2C driver not compiled),
  * every external-memory call (XSPI module switched off, its drivers not compiled),
  * the board support file that holds BSP_SMPS_Init.
Clocks: one of ST's own two configurations without overdrive, chosen by --clocks (processor 600 MHz and
accelerator 800 MHz, or every clock at 400 MHz). The copy holds exactly one clock call.

Usage:
  make_private_copy.py --st-root /Applications/ST/STEdgeAI/4.1 --network-dir <stedgeai output> --out <build folder>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

PROJECT = "Projects/STM32N6570-DK/Applications/NPU_Validation"

# file -> SHA-256 of the shipped file (ST Edge AI Core 4.1.0-20732)
PINS = {
    "Core/Src/main.c": "2eefb2cc6a61c1f0e0c957ff86c974c9f24abb31a33bfa80e342b3ea5bd28efd",
    "Core/Src/misc_toolbox.c": "ac4b11921f09041448f1313af4f472d677af2dd8a9739b31875cc9c12ba4cf7a",
    "Core/Inc/misc_toolbox.h": "a5ffb71d20951f186d90f160e5e4b5c198cf50927182223cb9bf5a1beff79d61",
    "Core/Inc/main.h": "e6fbb0e76f6cf9faf1d545b2911c256c7e5f6504967e40dfdb26274613f13248",
    "Core/Inc/app_config.h": "23e4aedfe69f4209265e1159147ac40913b63b0fc69db7927b711bbf61d30504",
    "Core/Inc/stm32n6xx_hal_conf.h": "3fc87ba3dbc97dd710095d6f5e96c729cd237ec60b5b5c110c2a480dd6c4889e",
    "armgcc/Makefile": "9b701edaaf794fd63fa4b962f73f9ba62d2881ab185abf35df2535fe12448afe",
    "armgcc/mk/N6-Nucleo.mk": "19e20183251da602f56d9f8473d6f31e958bd3fb33a0810cc6a1132fa8a85d36",
    # copied unchanged, pinned so that the record names what was built
    "Core/Src/system_clock_config.c": "0386f0c53216301830bdec788a019e7b30617f4bdee46a091cf6b9d0d2ad4540",
    "Core/Src/stm32n6xx_it.c": "caeac9f50e85be120cc34fc41e97b8f008150dd4749e289d37f7f10d96a52430",
    "armgcc/STM32N657xx.ld": "0759682827709a8734bc4f50df9e13ae25a8e3dbb77d1693e522d0aaaafdb677",
    "armgcc/startup_stm32n657xx.s": "35e5c23d98f649a7569525ca81dc1e91bc9973500127bcab97a6e7d99c8db4f3",
    "Core/Src/md5.c": "4d2844565819439c921fb2c8b4fe74b50b39424a6fc31ea64971839b43e0b85d",
    "Core/Src/sysmem.c": "67f3125e749700183d510a14cb979e5acee05ebe29d1972eceaa55aa4ac25366",
    "Core/Inc/md5.h": "506fc3c784e4877235d1dd643af800bd115d2026beb64de9da9811647db97007",
    "Core/Inc/stm32n6xx_it.h": "f301e501eb2133ae79c93585daa6b2587c8fcbea1594e8efdb12f1edd8fdd49f",
    "Core/Inc/partition_stm32n657xx.h": "5314634a0a9f5dac2935798dad7fd8f8cff9d78fbd22ae416b77ca4971ee4f9e",
    "X-CUBE-AI/App/bsp_ai.h": "7ede760c909958d6511b123cbf9007744b85fade47cbfea9dff5c04ecc223f2c",
}

# ST's own clock set-ups without overdrive that the copy can call: exactly one of them
CLOCKS = {
    "600_800": "SystemClock_Config_HSI_no_overdrive",   # processor 600 MHz, accelerator and its RAMs 800 MHz
    "400": "SystemClock_Config_HSI_400",                # every clock 400 MHz, the one fallback
}

# (first line, last line, guard for the first line, replacement lines). 1-based, inclusive.
EDITS = {
    "Core/Src/main.c": [
        # the test read of the external memories
        (122, 130, r"USED FOR TESTING ACCESS TO EXTERNAL MEMORIES", []),
        # the initialisation of the external Flash and RAM
        (98, 118, r"USE_EXTERNAL_MEMORY_DEVICES", []),
        # clock choice, supply change of the overdrive mode, and the fuse call
        (75, 89, r"#if USE_OVERDRIVE", ["  @@CLOCK_CALL@@();"]),
    ],
    "Core/Src/misc_toolbox.c": [
        (358, 366, r"#ifdef HAL_BSEC_MODULE_ENABLED", []),          # fuse_vddio
        (152, 176, r"Change the VDDCORE level", []),                # upscale_vddcore_level
        (69, 115, r"#ifdef HAL_BSEC_MODULE_ENABLED", []),           # fuse_hardware_conf
    ],
    "Core/Inc/misc_toolbox.h": [
        (62, 65, r"#ifdef HAL_BSEC_MODULE_ENABLED", []),            # declaration of fuse_vddio
        (41, 42, r"Make VDDCore higher", []),                       # declaration of upscale_vddcore_level
        (22, 30, r"#if NUCLEO_N6_CONFIG == 0", []),                 # board, bus and XSPI headers
    ],
    "Core/Inc/main.h": [
        (25, 33, r"#if NUCLEO_N6_CONFIG == 0", []),                 # board, bus and XSPI headers
    ],
    "Core/Inc/app_config.h": [
        (28, 30, r"#define USE_EXTERNAL_MEMORY_DEVICES", [
            "#define USE_EXTERNAL_MEMORY_DEVICES     0",
            "#define USE_OVERDRIVE                   0",
        ]),
    ],
    "Core/Inc/stm32n6xx_hal_conf.h": [
        (89, 89, r"#define HAL_XSPI_MODULE_ENABLED", []),
        (55, 55, r"#define HAL_I2C_MODULE_ENABLED", []),
        (36, 36, r"#define HAL_BSEC_MODULE_ENABLED", []),
    ],
    "armgcc/Makefile": [
        (98, 98, r"stm32n6xx_hal_xspi\.c", []),
        (90, 91, r"stm32n6xx_hal_i2c\.c", []),
        (86, 86, r"stm32n6xx_hal_bsec\.c", []),
    ],
    "armgcc/mk/N6-Nucleo.mk": [
        # the four board files: common (holds BSP_SMPS_Init), XSPI, bus (I2C), Flash component
        (16, 19, r"stm32n6xx_nucleo\.c", [
            "# weights of the network as a C array (read-only pool, built into the image)",
            "VALIDATION_SOURCES += $(VALIDATION_PATH)/network_atonbuf.CONSTS.c",
            "C_DEFS += -Werror=implicit-function-declaration",
        ]),
    ],
}

NETWORK_FILES = ["network.c", "network.h", "stai_network.c", "stai_network.h", "network_atonbuf.CONSTS.c"]
NETWORK_OPTIONAL = ["network_ecblobs.h"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def apply_edits(text: str, edits, name: str) -> str:
    lines = text.split("\n")
    last_first = None
    for first, last, guard, replacement in edits:
        if last_first is not None and last >= last_first:
            raise SystemExit(f"{name}: edits are not in descending order ({first}-{last})")
        if not re.search(guard, lines[first - 1]):
            raise SystemExit(f"{name}: line {first} does not match the guard {guard!r}")
        lines[first - 1:last] = replacement
        last_first = first
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--st-root", required=True, type=Path)
    ap.add_argument("--network-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--clocks", choices=sorted(CLOCKS), default="600_800")
    args = ap.parse_args()

    src = args.st_root / PROJECT
    out = args.out.resolve()
    repo = Path(__file__).resolve().parents[2]
    if repo == out or repo in out.parents:
        raise SystemExit("the build folder must lie outside the repository (ST's sources are not committed)")
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists and is not empty")

    record = {"st_root": str(args.st_root), "project": PROJECT, "clocks": args.clocks, "clock_call": CLOCKS[args.clocks], "files": {}, "network": {}}
    for rel, pin in PINS.items():
        got = sha256(src / rel)
        if got != pin:
            raise SystemExit(f"{rel}: SHA-256 {got} is not the pinned {pin}: another package version, nothing was written")

    for rel in PINS:
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if rel in EDITS:
            text = (src / rel).read_text(encoding="utf-8", errors="strict")
            edited = apply_edits(text, EDITS[rel], rel)
            if rel == "Core/Src/main.c":
                assert edited.count("@@CLOCK_CALL@@") == 1
                edited = edited.replace("@@CLOCK_CALL@@", CLOCKS[args.clocks])
            dst.write_text(edited, encoding="utf-8")
            record["files"][rel] = {"shipped": PINS[rel], "copy": sha256(dst), "edited_ranges": [[a, b] for a, b, _, _ in EDITS[rel]]}
        else:
            shutil.copyfile(src / rel, dst)
            record["files"][rel] = {"shipped": sha256(src / rel), "copy": sha256(dst), "edited_ranges": []}

    app = out / "X-CUBE-AI/App"
    for name in NETWORK_FILES + NETWORK_OPTIONAL:
        p = args.network_dir / name
        if not p.exists():
            if name in NETWORK_OPTIONAL:
                continue
            raise SystemExit(f"{p} is missing")
        shutil.copyfile(p, app / name)
        record["network"][name] = sha256(p)
    (out / "X-CUBE-AI/atonn").mkdir(parents=True, exist_ok=True)

    # the copy must not call or define any of the removed things any more
    forbidden = re.compile(
        r"\b(fuse_\w+|upscale_vddcore_level|HAL_BSEC_\w+|BSP_SMPS_\w+|BSP_I2C\d*_\w+|BSP_XSPI_\w+|HAL_XSPI_\w+|HAL_I2C_\w+|HAL_PWREx_ControlVoltageScaling|HAL_PWREx_ConfigSupply)\s*\("
    )
    hits = []
    for rel in PINS:
        if not rel.endswith((".c", ".h")):
            continue
        for i, line in enumerate((out / rel).read_text(encoding="utf-8", errors="replace").split("\n"), 1):
            if forbidden.search(line):
                hits.append(f"{rel}:{i}: {line.strip()[:100]}")
    main_c = (out / "Core/Src/main.c").read_text(encoding="utf-8")
    calls = re.findall(r"\b(SystemClock_Config_\w+)\s*\(", main_c)
    if calls != ["SystemClock_Config_ResetClocks", CLOCKS[args.clocks]]:
        hits.append(f"Core/Src/main.c: clock calls are {calls}")
    conf = (out / "Core/Inc/stm32n6xx_hal_conf.h").read_text(encoding="utf-8")
    for module in ("BSEC", "I2C", "XSPI"):
        if re.search(rf"(?m)^\s*#define\s+HAL_{module}_MODULE_ENABLED", conf):
            hits.append(f"Core/Inc/stm32n6xx_hal_conf.h: HAL_{module}_MODULE_ENABLED is still defined")
    for mk, names in (("armgcc/Makefile", ("hal_bsec", "hal_i2c", "hal_xspi")), ("armgcc/mk/N6-Nucleo.mk", ("nucleo.c", "nucleo_xspi", "nucleo_bus", "mx25um51245g.c"))):
        text = (out / mk).read_text(encoding="utf-8")
        for name in names:
            if re.search(rf"(?m)^[A-Z_]+SOURCES\s*\+=.*{re.escape(name)}", text):
                hits.append(f"{mk}: still compiles {name}")
    record["source_scan_hits"] = hits
    (out / "private_copy.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    if hits:
        print("\n".join(hits))
        raise SystemExit("the private copy still names removed code (see the lines above)")
    print(f"private copy written: {len(record['files'])} project files, {len(record['network'])} network files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
