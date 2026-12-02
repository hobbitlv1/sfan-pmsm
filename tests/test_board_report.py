"""The linker-map reader of scripts/23_board_report.py on a small map written here (no build needed)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOL = REPO_ROOT / "scripts" / "23_board_report.py"

MAP = """Archive member included to satisfy reference by file (symbol)

/opt/x/lib/thumb/libm.a(libm_a-exp.o)
                              build/m/sfan/sfan_estimator.o (exp)
/opt/x/lib/thumb/libm.a(libm_a-math_err.o)
                              /opt/x/lib/thumb/libm.a(libm_a-exp.o) (__math_oflow)

Linker script and memory map

LOAD build/m/own/main.o

.isr_vector     0x34180400       0x10
 .isr_vector    0x34180400       0x10 build/m/vendor/startup.o

.text           0x34180410       0x70
 .text.sfan_step
                0x34180410       0x20 build/m/sfan/sfan_estimator.o
                0x34180410                sfan_step
 .text.sfan_cell_run
                0x34180430       0x10 build/m/sfan/sfan_cell_ref.o
 .text.exp      0x34180440       0x1c /opt/x/lib/thumb/libm.a(libm_a-exp.o)
 *fill*         0x3418045c        0x4
 .text.main     0x34180460       0x08 build/m/own/main.o
 .text.serve    0x34180468       0x08 build/m/sfan/sfan_replay.o
 .text.memcpy   0x34180470       0x08 /opt/x/lib/thumb/libc_nano.a(libc_a-memcpy.o)
 .text.HAL_Init
                0x34180478       0x08 build/m/vendor/stm32n6xx_hal.o
 .text.unused   0x34180480        0x0 build/m/own/board.o

.rodata         0x34180480       0x30
 .rodata.sfan_w
                0x34180480       0x20 build/m/sfan/sfan_cell_ref.o
 .rodata.exp_data
                0x341804a0       0x10 /opt/x/lib/thumb/libm.a(libm_a-math_err.o)

.data           0x341c0000        0x8 load address 0x341804b0
 .data.tick     0x341c0000        0x8 build/m/vendor/stm32n6xx_hal.o

.bss            0x341c0008       0x18
 .bss.build_id  0x341c0008       0x14 build/m/own/main.o
 *fill*         0x341c001c        0x4

._user_heap_stack
                0x341c0020      0xa00
                0x341c0020                . = ALIGN (0x8)

.debug_info     0x00000000     0x1234
 .debug_info    0x00000000     0x1234 build/m/own/main.o

OUTPUT(build/m/sfan_n6570dk.elf elf32-littlearm)
"""


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("_board_report", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_groups(tool):
    for name, group in (("a/b/sfan_estimator.o", "estimator"), ("sfan_cell_ref.o", "cell"),
                        ("x/sfan_replay.o", "replay server"), ("own/main.o", "board code"), ("board.o", "board code"),
                        ("/p/libm.a(libm_a-exp.o)", "math library"), ("/p/libc_nano.a(libc_a-memcpy.o)",
                        "C library and runtime"), ("/p/libgcc.a(_aeabi_uldivmod.o)", "C library and runtime"),
                        ("/p/libnosys.a(_exit.o)", "C library and runtime"), ("v/stm32n6xx_hal_uart.o", "vendor code"),
                        ("v/startup_stm32n657xx_fsbl.o", "vendor code")):
        assert tool.group_of(name) == group, name


def test_map_reader(tool):
    p = tool.parse_map(MAP)
    assert p["declared"] == {".isr_vector": 0x10, ".text": 0x70, ".rodata": 0x30, ".data": 0x8, ".bss": 0x18}
    assert set(p["unexplained_bytes"].values()) == {0}                # every byte of a loaded section is assigned
    assert p["sections"][".text"] == {"estimator": 0x20, "cell": 0x10, "math library": 0x1c, "fill": 0x4,
                                      "board code": 0x8, "replay server": 0x8, "C library and runtime": 0x8,
                                      "vendor code": 0x8}
    assert p["sections"][".bss"] == {"board code": 0x14, "fill": 0x4}
    assert ".debug_info" not in p["sections"] and "._user_heap_stack" not in p["sections"]
    assert p["math_library_members"]["libm.a(libm_a-exp.o)"] == {"bytes": {".text": 0x1c},
                                                                 "pulled_in_by": "sfan_estimator.o (exp)"}
    assert p["math_library_members"]["libm.a(libm_a-math_err.o)"]["pulled_in_by"] == \
        "libm.a(libm_a-exp.o) (__math_oflow)"
    g = tool.group_totals(p)
    assert g["estimator"] == {"image_bytes": 0x20, "code_bytes": 0x20, "constant_bytes": 0, "ram_bytes": 0}
    assert g["cell"] == {"image_bytes": 0x30, "code_bytes": 0x10, "constant_bytes": 0x20, "ram_bytes": 0}
    assert g["math library"] == {"image_bytes": 0x2c, "code_bytes": 0x1c, "constant_bytes": 0x10, "ram_bytes": 0}
    assert g["vendor code"] == {"image_bytes": 0x20, "code_bytes": 0x8, "constant_bytes": 0, "ram_bytes": 0x8}
    assert g["board code"]["ram_bytes"] == 0x14
    with pytest.raises(ValueError):
        tool.parse_map("not a map")


def test_report_files_carry_no_folder_of_the_map(tool, tmp_path):
    m = tmp_path / "in" / "sfan_n6570dk.map"
    m.parent.mkdir()
    m.write_text(MAP, encoding="utf-8")
    out = tmp_path / "out"
    assert tool.main(["--map", str(m), "--out", str(out)]) == 0
    js = json.loads((out / "board_report.json").read_text(encoding="utf-8"))
    assert js["map"]["estimator_on_target"] == {"image_bytes": 0x20 + 0x30 + 0x2c, "code_bytes": 0x20 + 0x10 + 0x1c,
                                                 "constant_bytes": 0x30, "ram_bytes": 0}
    assert js["map"]["image_bytes"] == 0x10 + 0x70 + 0x30 + 0x8 and js["map"]["ram_bytes"] == 0x8 + 0x18
    for name in ("board_report.json", "board_report.md"):
        text = (out / name).read_text(encoding="utf-8")
        assert "/opt/x" not in text and "build/m" not in text and str(tmp_path) not in text
