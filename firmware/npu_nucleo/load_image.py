#!/usr/bin/env python3
"""Load one checked NPU test image into the RAM of the NUCLEO-N657X0-Q and start it.

The only things this script can send to the board, through ST's programmer command line in hot-plug
mode on access port 1:
  * a hardware reset (optional, --reset hard),
  * a halt and a read of the core registers,
  * ONE write of the image to 0x34000000 with read-back verification,
  * the stack pointer and the start address taken from the image's own vector table, the interrupt
    mask set, and "run".
It has no option for another address, for an external loader, for option bytes or for OTP.

The image is first copied into a folder of this script's own. The copy is the file that is hashed,
compared with the record of `check_image.py` (which must say PASS and name that SHA-256), read for
its vector table, and given to the programmer, and it is hashed again after the programmer has run.
So the file that was checked and the file that was written cannot be two different files.

The start: the core must be halted in the boot ROM (the state after a reset in development boot,
caches off) and in thread mode (no exception active), otherwise nothing is written. The interrupt mask PRIMASK is set before the run, so that no interrupt of the previous
program can be taken before the image's start-up code has set its own stack limit and vector table
(the image clears the mask itself after it has set the vector table).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

CLI_DEFAULT = "/opt/ST/STM32CubeCLT_1.23.0/STM32CubeProgrammer/bin/STM32_Programmer_CLI"
CONNECT = ["-c", "port=SWD", "mode=HOTPLUG", "ap=1"]
BASE, END = 0x34000000, 0x34100000
BOOT_ROM = (0x18000000, 0x18100000)   # the processor's boot ROM, where it waits in development boot
ANSI = re.compile(r"\x1b\[[0-9;]*m")
SERIAL = re.compile(r"(?i)((?:ST-LINK )?SN\s*:\s*)\S+")
ALLOWED_OPTIONS = {"-hardRst", "-halt", "-coreReg", "-w", "-v", "-run"}


def run(cli: str, args: list[str], timeout: int = 180) -> tuple[str, int]:
    for a in args:
        if a.startswith("-") and a not in ALLOWED_OPTIONS:
            raise SystemExit(f"refused: the option {a} is not one of this script's commands")
    r = subprocess.run([cli] + CONNECT + args, capture_output=True, text=True, timeout=timeout)
    text = SERIAL.sub(r"\1<masked>", ANSI.sub("", r.stdout + r.stderr).replace("\r", "\n"))
    return text, r.returncode


def show(out: str, rc: int) -> None:
    keep = [ln for ln in out.splitlines() if re.search(
        r"(?i)error|warning|fail|verif|download|complete|Board|Device (ID|name)|Revision|\bPC\b|MSP|XPSR|IPSR|PRIMASK|halt|run|reset|Voltage|access port|Time elapsed", ln)]
    print("\n".join("    " + ln.strip()[:150] for ln in keep[:48]))
    print(f"    return code {rc}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, type=Path)
    ap.add_argument("--cli", default=CLI_DEFAULT)
    ap.add_argument("--reset", choices=("none", "hard"), default="none")
    ap.add_argument("--dry-run", action="store_true", help="print the commands, send nothing")
    ap.add_argument("--registers-only", action="store_true", help="halt and read the core registers, write nothing")
    args = ap.parse_args()

    record_path = args.image.with_suffix(".image_check.json")
    if not record_path.exists():
        raise SystemExit(f"refused: no image check record beside {args.image.name}")

    with tempfile.TemporaryDirectory(prefix="npu_load_") as tmp:
        own = Path(tmp) / "image.bin"
        shutil.copyfile(args.image, own)
        own.chmod(0o400)
        data = own.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        record = json.loads(record_path.read_text())
        if record.get("verdict") != "PASS" or record.get("problems"):
            raise SystemExit("refused: the image check did not pass")
        if record.get("bin_sha256") != digest:
            raise SystemExit("refused: the image check record is of another file")
        if len(data) % 4 or BASE + len(data) > END:
            raise SystemExit("refused: size")
        sp, pc = struct.unpack_from("<II", data, 0)
        if not (BASE < sp <= END) or not (pc & 1) or not (BASE <= (pc & ~1) < BASE + len(data)):
            raise SystemExit("refused: vector table")
        print(f"image {args.image.name}: {len(data)} bytes, SHA-256 {digest[:16]}, stack pointer 0x{sp:08X}, start address 0x{pc:08X}")

        if args.reset == "hard":
            print(f"--- hardware reset: {' '.join(CONNECT + ['-hardRst'])}")
            if not args.dry_run:
                out, rc = run(args.cli, ["-hardRst"])
                show(out, rc)
                if rc != 0 or re.search(r"(?i)\berror\b", out):
                    print("STOPPED: the programmer reported an error at the reset, nothing was written")
                    return 2

        print(f"--- halt and read the core registers: {' '.join(CONNECT + ['-halt', '-coreReg'])}")
        if not args.dry_run:
            out, rc = run(args.cli, ["-halt", "-coreReg"])
            show(out, rc)
            if rc != 0 or re.search(r"(?i)\berror\b", out):
                print("STOPPED: the programmer reported an error, nothing was written")
                return 2
            m = re.search(r"(?i)\bXPSR\s*[:=]\s*(0x[0-9a-f]+)", out)
            if not m:
                print("STOPPED: the program status register was not found in the programmer's output, nothing was written")
                print(out[-1500:])
                return 3
            ipsr = int(m.group(1), 16) & 0x1FF
            print(f"    exception number at the halt: {ipsr}")
            if ipsr != 0:
                print("STOPPED: the core was halted inside an exception handler, nothing was written. Reset or power-cycle the board and repeat.")
                return 3
            # the image is written only over a processor that waits in the boot ROM after a reset: an earlier image that
            # still runs has its caches on, and the debugger's write would not reach instructions the cache already holds
            mp = re.search(r"(?i)\bPC\s*[:=]\s*(0x[0-9a-f]+)", out)
            halted_at = int(mp.group(1), 16) if mp else None
            if halted_at is None or not (BOOT_ROM[0] <= halted_at < BOOT_ROM[1]):
                print(f"STOPPED: the core was not halted in the boot ROM (PC {mp.group(1) if mp else 'not found'}), nothing was written. Reset or power-cycle the board and repeat.")
                return 3
        if args.registers_only:
            print("registers only: nothing was written")
            return 0

        write = ["-halt", "-w", str(own), f"0x{BASE:08X}", "-v", "-coreReg", f"MSP=0x{sp:08X}", f"PC=0x{pc:08X}", "PRIMASK=0x1", "-coreReg", "-run"]
        print(f"--- write, verify, set the stack pointer, the start address and the interrupt mask, run: {' '.join(CONNECT + write).replace(str(own), '<own copy of the image>')}")
        if args.dry_run:
            print("dry run: nothing was sent")
            return 0
        out, rc = run(args.cli, write)
        show(out, rc)
        after = hashlib.sha256(own.read_bytes()).hexdigest()
        if after != digest:
            print("STOPPED: the copy of the image changed while the programmer ran")
            return 4
        if rc != 0 or re.search(r"(?i)\berror\b", out):
            print("STOPPED: the programmer reported an error")
            return 2
        if not re.search(r"(?i)verif\w* .*(success|ok)|download verified", out):
            print("STOPPED: no line of the programmer says that the read-back was verified")
            return 5
    print("LOADED AND STARTED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
