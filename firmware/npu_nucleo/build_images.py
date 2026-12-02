#!/usr/bin/env python3
"""Compile the cell's builds for the Neural-ART accelerator and build one RAM-only test image per build.

Host only: nothing here talks to the board. For each build:
  1. `stedgeai generate` with the options of the build's board-farm row and a memory-pool file for
     internal memories whose constants are emitted as a C array (no loader, no external Flash),
  2. `make_private_copy.py` (ST's validation project without fuse, supply and Flash code),
  3. `make` with the project's own Makefile, two jobs,
  4. `check_image.py`. An image that does not pass is renamed so that it cannot be loaded by its name.

Everything is written below --work, which must lie outside the repository. The tool's question about
usage statistics is answered with "n" on its input at every call.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

DEFAULT = "--native-float --cache-maintenance --Ocache-opt --enable-virtual-mem-pools --Os --Oauto-sched --enable-epoch-controller"
OPTIONS = {
    # ST's "default" profile, the one of the farm rows of the float32 build and of the two dithered graphs
    "default": DEFAULT + " --all-buffers-info",
    # the profile of the farm row of the int8 build with the float head
    "base": DEFAULT + " --optimization 3 --Omax-ca-pipe 4 --all-buffers-info",
}
BUILDS = {
    "graph_a": ("reports/export/step19_dither/devcloud/sfan_v3d_s0_e6rs_graph_a.onnx", "default"),
    "graph_b": ("reports/export/step19_dither/devcloud/sfan_v3d_s0_e6rs_graph_b.onnx", "default"),
    "int8_hybrid": ("reports/export/sfan_v3d_s0_int8_hybrid.onnx", "base"),
    "fp32": ("reports/export/sfan_v3d_s0_fp32.onnx", "default"),
}
POOL_SOURCE = "Utilities/macarm/targets/stm32/resources/NPU/STM32N6xx/stm32n6__internal_memories_only.mpool"
POOL_SHA256 = None  # filled into the record, not pinned: the pool file is data of the compiler, read by it again
MIN_FREE_MIB = 10752  # 10.5 GiB: stop before the reserve of the other study on this machine is touched


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def free_mib() -> int:
    usage = shutil.disk_usage("/")
    return usage.free // (1024 * 1024)


def make_pool(st_root: Path, dst: Path) -> None:
    pool = json.loads((st_root / POOL_SOURCE).read_text())
    pools = [p for p in pool["memory"]["mempools"] if p["fname"] not in ("xSPI1", "xSPI2")]
    assert all(p["offset"]["value"].lower().startswith("0x34") for p in pools), "an internal pool outside 0x34xxxxxx"
    pools.append({
        "fname": "CONSTS",
        "name": "constsMEM",
        "fformat": "FORMAT_C",
        "mode": "USEMODE_RELATIVE",
        "prop": {"rights": "ACC_READ", "throughput": "MID", "latency": "MID", "byteWidth": 8, "freqRatio": 2.50,
                 "read_power": 16.616, "write_power": 14.522, "constants_preferred": "true"},
        "offset": {"value": "0", "magnitude": "BYTES"},
        "size": {"value": "64", "magnitude": "KBYTES"},
    })
    pool["memory"]["mempools"] = pools
    dst.write_text(json.dumps(pool, indent=1) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--st-root", required=True, type=Path)
    ap.add_argument("--gcc-bin", required=True, type=Path)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--builds", nargs="+", default=list(BUILDS), choices=list(BUILDS))
    ap.add_argument("--clocks", choices=("600_800", "400"), default="600_800",
                    help="ST's set-up without overdrive (processor 600, accelerator 800 MHz) or its set-up with every clock at 400 MHz")
    args = ap.parse_args()
    tag = "" if args.clocks == "600_800" else "_clk400"

    work = args.work.resolve()
    if REPO == work or REPO in work.parents:
        raise SystemExit("--work must lie outside the repository")
    st = args.st_root
    stedgeai = st / "Utilities/macarm/stedgeai"
    drivers = st / "Projects/STM32N6570-DK/Applications/Drivers"
    (work / "profiles").mkdir(parents=True, exist_ok=True)
    make_pool(st, work / "profiles/int_c.mpool")
    (work / "profiles/profiles.json").write_text(json.dumps(
        {"Profiles": {name: {"memory_pool": "./int_c.mpool", "options": opts} for name, opts in OPTIONS.items()}}, indent=1) + "\n")

    summary = {"stedgeai": subprocess.run([str(stedgeai), "--version"], capture_output=True, text=True).stdout.splitlines()[0],
               "clocks": args.clocks, "runtime_library_sha256": sha256(st / "Middlewares/ST/AI/Lib/GCC/ARMCortexM55/NetworkRuntime1210_CM55_GCC.a"),
               "pool_source_sha256": sha256(st / POOL_SOURCE), "pool_sha256": sha256(work / "profiles/int_c.mpool"), "builds": {}}
    failed = False
    for name in args.builds:
        free = free_mib()
        if free < MIN_FREE_MIB:
            raise SystemExit(f"free space {free} MiB is under {MIN_FREE_MIB} MiB: nothing more is built")
        model_rel, profile = BUILDS[name]
        model = REPO / model_rel
        gen, fw = work / "gen" / f"{name}{tag}", work / "fw" / f"{name}{tag}"
        for folder in (gen, fw):
            if folder.exists():
                shutil.rmtree(folder)
        gen.mkdir(parents=True)
        # an image of an earlier run under this name must not survive a build that fails
        image = work / "images" / f"npu_nucleo_{name}{tag}.bin"
        image.unlink(missing_ok=True)
        image.with_suffix(".image_check.json").unlink(missing_ok=True)
        entry = {"model": model_rel, "model_sha256": sha256(model), "profile": profile, "options": OPTIONS[profile], "free_mib_before": free}

        cmd = [str(stedgeai), "generate", "--target", "stm32n6", "--input-data-type", "float32", "--output-data-type", "float32",
               "--inputs-ch-position", "chfirst", "--st-neural-art", f"{profile}@{work / 'profiles/profiles.json'}",
               "--name", "network", "--c-api", "st-ai", "--model", str(model), "--workspace", "ws", "--output", "out"]
        r = subprocess.run(cmd, cwd=gen, input="n\n", capture_output=True, text=True)
        (gen / "generate.log").write_text(r.stdout + r.stderr)
        out = gen / "out"
        if r.returncode != 0 or not (out / "network_atonbuf.CONSTS.c").exists():
            raws = sorted(p.name for p in out.glob("network_atonbuf.*")) if out.exists() else []
            entry["error"] = f"generate: return code {r.returncode}, initializer files {raws}"
            summary["builds"][name] = entry
            failed = True
            continue
        raws = sorted(p.name for p in out.glob("network_atonbuf.*"))
        if raws != ["network_atonbuf.CONSTS.c"]:
            entry["error"] = f"generate: initializers outside the image: {raws}"
            summary["builds"][name] = entry
            failed = True
            continue
        report = (out / "network_generate_report.txt").read_text(errors="replace")
        def count(pattern: str) -> int:
            m = re.search(pattern, report)
            return int(m.group(1)) if m else -1
        entry["epochs"] = {
            "total": count(r"Total number of epochs\s+(\d+)"),
            "software": count(r"pure software \(SW\) epochs\s+(\d+)"),
            "hybrid": count(r"hybrid epochs[^\d]*(\d+)"),
            "hardware": count(r"pure hardware \(HW or EC\) epochs\s+(\d+)"),
            "epoch_controller_blobs": count(r"implemented in (\d+) epoch controller blobs"),
        }
        entry["pools_used"] = sorted(set(re.findall(r"(constsMEM|flexMEM|cpuRAM\d|npuRAM\d)\s+\[0x[0-9A-Fa-f]+ - 0x[0-9A-Fa-f]+\]:\s+(?!0\s+B)([\d.]+\s+k?B) /", (gen / "generate.log").read_text(errors="replace"))))
        entry["generated_sha256"] = {p.name: sha256(p) for p in sorted(out.iterdir()) if p.suffix in (".c", ".h")}

        r = subprocess.run([sys.executable, "-I", "-B", str(HERE / "make_private_copy.py"), "--st-root", str(st), "--network-dir", str(out), "--out", str(fw),
                            "--clocks", args.clocks], capture_output=True, text=True)
        if r.returncode != 0:
            entry["error"] = "private copy: " + (r.stdout + r.stderr).strip()[-400:]
            summary["builds"][name] = entry
            failed = True
            continue

        make = ["make", "-j2", "BUILD_CONF=N6-Nucleo", f"GCC_PATH={args.gcc_bin}", "PROJECT_PATH=..",
                f"MIDDLEWARES_PATH={st / 'Middlewares/ST'}", f"ATON_RT_PATH={st / 'Middlewares/ST/AI/Npu/ll_aton'}",
                f"BSP_PATH={drivers / 'BSP'}", f"CMSIS_PATH={drivers / 'CMSIS'}", f"N6_DRIVER_PATH={drivers / 'STM32N6xx_HAL_Driver'}",
                f"LIBDIR={st / 'Middlewares/ST/AI/Lib/GCC/ARMCortexM55'}"]
        r = subprocess.run(make, cwd=fw / "armgcc", capture_output=True, text=True)
        (fw / "armgcc/build.log").write_text(r.stdout + r.stderr)
        build = fw / "armgcc/build/N6-Nucleo"
        if r.returncode != 0 or not (build / "Project.bin").exists():
            entry["error"] = f"make: return code {r.returncode}"
            summary["builds"][name] = entry
            failed = True
            continue
        size = subprocess.run([str(args.gcc_bin / "arm-none-eabi-size"), str(build / "Project.elf")], capture_output=True, text=True).stdout.splitlines()[-1].split()
        entry["size"] = {"text": int(size[0]), "data": int(size[1]), "bss": int(size[2])}

        r = subprocess.run([sys.executable, "-I", "-B", str(HERE / "check_image.py"), "--elf", str(build / "Project.elf"), "--bin", str(build / "Project.bin"),
                            "--map", str(build / "Project.map"), "--gcc-bin", str(args.gcc_bin)], capture_output=True, text=True)
        # what was compiled: every source and header named in the dependency files, with its SHA-256
        deps = set()
        for d in build.rglob("*.d"):
            for token in d.read_text(errors="replace").replace("\\\n", " ").split():
                token = token.rstrip(":")
                if token.endswith((".c", ".h", ".s", ".S")):
                    q = (fw / "armgcc" / token).resolve() if not token.startswith("/") else Path(token)
                    if q.is_file():
                        deps.add(q)
        manifest = {str(q): sha256(q) for q in sorted(deps)}
        (fw / "sources_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
        entry["sources"] = {"files": len(manifest), "manifest_sha256": sha256(fw / "sources_manifest.json")}
        # the object files carry full debug information (about 100 MB per build): the ELF and the map are kept, the objects are not
        for sub in ("app", "drivers", "aton", "validation", "asm", "usb"):
            shutil.rmtree(build / sub, ignore_errors=True)
        (build / "Project.hex").unlink(missing_ok=True)
        shutil.rmtree(gen / "ws", ignore_errors=True)
        check = json.loads((build / "Project.image_check.json").read_text())
        entry["image_check"] = check["verdict"]
        entry["bin_sha256"] = check["bin_sha256"]
        entry["placement"] = check["placement"]
        entry["symbols_allowed"] = len(check["symbols_allowed"])
        if r.returncode != 0 or check["verdict"] != "PASS":
            for suffix in (".bin", ".elf", ".hex"):
                p = build / f"Project{suffix}"
                if p.exists():
                    p.rename(build / f"REJECTED_do_not_load{suffix}")
            entry["error"] = "image check failed: " + json.dumps(check["problems"])[:400]
            failed = True
        else:
            image.parent.mkdir(exist_ok=True)
            shutil.copyfile(build / "Project.bin", image)
            shutil.copyfile(build / "Project.image_check.json", image.with_suffix(".image_check.json"))
            entry["image"] = image.name
        summary["builds"][name] = entry

    (work / f"build_summary{tag}.json").write_text(json.dumps(summary, indent=1) + "\n")
    for name, e in summary["builds"].items():
        print(name, "|", e.get("image_check", "-"), "|", e.get("epochs"), "|", e.get("size"), "|", e.get("bin_sha256", "")[:16], "|", e.get("error", "ok"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
