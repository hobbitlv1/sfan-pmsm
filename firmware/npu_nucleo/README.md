# Neural-ART NPU Build & Validation Tools (NUCLEO-N657X0-Q)

This folder provides RAM-only build, static binary verification, loading, and validation scripts for running SFAN v3d ONNX cell variants on the Neural-ART NPU of an **STM32N6 NUCLEO-N657X0-Q** board.

No proprietary STMicroelectronics source files are committed in this repository. All vendor sources are read locally from a user-installed **ST Edge AI Core** package (tested with version `4.1.0-20732`), and a sanitized temporary copy of the required template files is generated outside the repository at build time.

## Safety Model (Why Stock `NPU_Validation` Is Not Used Unmodified)

The stock `Projects/STM32N6570-DK/Applications/NPU_Validation` template and `n6_loader.py` perform three persistent or board-specific actions at startup:

- programming two OTP fuse bits (word 124, bits 15–16) if unset (irreversible),
- modifying the external core-supply regulator for overdrive clocks via I2C, and
- initializing external Flash and writing network weights to external Flash.

To keep development boards strictly unmodified and RAM-only, **never run `n6_loader.py` or build the unmodified validation project**; use the RAM-only pipeline below instead.

## Tools

| Tool | Purpose |
|---|---|
| `make_private_copy.py` | Copies the 18 required vendor template files (verified by SHA-256), removes OTP fuse, external supply, and external Flash code, disables those HAL modules, configures a non-overdrive clock (`--clocks 600_800` or `400`), and verifies no removed symbols remain. |
| `check_image.py` | Static gate run before loading: binds `.bin`/`.map`/`.elf`, checks RAM-only placement, linked objects, symbols, and disassembly, and rejects any reference to the fuse controller, I2C, or XSPI (exit code `0` only on pass). |
| `build_images.py` | Compiles each ONNX graph with `stedgeai` (weights embedded in RAM-loaded image, activations in NPU RAM), invokes `make_private_copy.py`, runs `make -j2`, and runs `check_image.py`. |
| `load_image.py` | Loads a gate-verified RAM image to `0x34000000` with read-back verification, sets MSP/PC from the vector table, and starts execution. |
| `run_validate.sh` | Runs on-target validation over UART using the ST host tool. |
| `compare_outputs.py` | Compares on-target outputs element-by-element against reference outputs. |
| `compare_runs.py` | Verifies bit-identical repeatability across two runs. |
| `collect_results.py` | Aggregates validation runs into `npu_results.json` and `npu_results.md`. |

## Usage

```bash
W=$(pwd)                              # repository root
B=/tmp/sfan_npu_work                  # build directory outside the repository
.sfan-therm/bin/python -I -B firmware/npu_nucleo/build_images.py \
    --st-root /path/to/STEdgeAI/4.1 \
    --gcc-bin "$W/tools/arm-gnu-13.3.rel1/bin" \
    --work "$B"

.sfan-therm/bin/python -I -B firmware/npu_nucleo/load_image.py \
    --image "$B/images/npu_nucleo_graph_a.bin" --dry-run
```

Place the NUCLEO-N657X0-Q in development boot (`BOOT1` = `2-3`) as described in `firmware/n6570dk/BOARD_SESSION.md`. Default clocks: Cortex-M55 at 600 MHz, Neural-ART NPU at 800 MHz, no overdrive, no supply modification.

## Negative Control for `check_image.py`

Building the unmodified vendor project into a separate `never-load` directory must be rejected by `check_image.py` across all four checks (symbols, objects, disassembly, data). Re-run this negative control whenever modifying `check_image.py`, and delete the unmodified build afterward.
