# STM32N6 Hardware Replay Guide (NUCLEO-N657X0-Q & STM32N6570-DK)

This guide explains how to build, load into internal RAM, and run full 7-session bit-accurate UART replay and DWT cycle-count benchmarks for the portable C99 SFAN v3d firmware (`firmware/sfan/`) on **NUCLEO-N657X0-Q** (board `MB1940`, 600 MHz) or **STM32N6570-DK** (board `MB1939`, 800 MHz).

The firmware executes strictly from internal RAM (`0x34180400`) and is lost on reset or power cycle. Nothing in this workflow writes external Flash, OTP fuses, or security settings.

> **Board safety warning:** Never load an `STM32N6570-DK` image onto a `NUCLEO-N657X0-Q` board (the DK image drives `PF4` for overdrive supply scaling at 800 MHz; always pass `BOARD=nucleo` for the Nucleo).

---

## 1. Prerequisites

- **Board:** NUCLEO-N657X0-Q (`MB1940`, recommended) or STM32N6570-DK (`MB1939`), connected with a USB-C data cable to the ST-LINK connector.
- **Arm GNU Toolchain 13.3 (`arm-none-eabi-gcc` / `arm-none-eabi-gdb`):** installed under `tools/arm-gnu-13.3.rel1/bin/` (or overridden via `PREFIX=` / `PATH`).
- **STM32CubeN6 HAL package:** downloaded from ST and pointed to by the `Makefile` (`CUBE_ROOT`). No vendor files are committed to this repository.
- **STM32CubeCLT:** provides `ST-LINK_gdbserver` and `STM32_Programmer_CLI`.
- **Python environment (`.sfan-therm`):** with `numpy`, `onnxruntime`, and `pyserial` installed, plus the prepared Paderborn dataset cache (`data/processed/profiles.npz`).

Verify Python dependencies:
```bash
.sfan-therm/bin/python -I -c "import numpy, onnxruntime, serial; print('ok')"
```

---

## 2. Build the Firmware

### NUCLEO-N657X0-Q (600 MHz, Voltage Scale 1, No Supply Change)
```bash
make -C firmware/n6570dk BOARD=nucleo              # default: MODEL=v3d_rpos_s0 FPU=dp REAL=double BAUD=921600
make -C firmware/n6570dk BOARD=nucleo FPU=sp       # single-precision FPU fallback if fpdp=0
```
Outputs are written under `firmware/n6570dk/build/nucleo/v3d_rpos_s0_dp_double/sfan_n6570dk.{elf,bin,map}`.

### STM32N6570-DK (800 MHz)
```bash
make -C firmware/n6570dk                           # default: MODEL=v3d_rpos_s0 FPU=dp REAL=double BAUD=921600
make -C firmware/n6570dk FPU=sp                    # single-precision FPU fallback
```
Outputs are written under `firmware/n6570dk/build/v3d_rpos_s0_dp_double/sfan_n6570dk.{elf,bin,map}`.

Pass each `Makefile` variable as a separate argument (e.g., `BOARD=nucleo FPU=sp`), not inside a single quoted string.

---

## 3. Connect & Put Board in Development Boot

1. Set **BOOT1** to development boot:
   - **NUCLEO-N657X0-Q:** `BOOT1` jumper at **2-3** (`BOOT0` does not matter).
   - **STM32N6570-DK:** `BOOT1` switch at **1-3** (`BOOT0` does not matter).
2. Connect a USB-C data cable to the ST-LINK port.
3. Identify the virtual COM port (close any serial monitor holding the port):
   - macOS: `ls /dev/cu.usbmodem*`
   - Linux: `ls /dev/ttyACM*`
   - Windows: Device Manager (`COMx`)

---

## 4. Load & Run in Internal RAM (Two Terminals)

**Terminal 1 — ST-LINK GDB Server:**
```bash
CLT=/opt/ST/STM32CubeCLT_1.23.0     # adjust to your STM32CubeCLT installation path
"$CLT/STLink-gdb-server/bin/ST-LINK_gdbserver" \
    -p 61234 -l 1 -d -s -cp "$CLT/STM32CubeProgrammer/bin" -m 1 -g
```

**Terminal 2 — Load ELF into RAM (`0x34180400`) via GDB:**
```bash
# For NUCLEO-N657X0-Q (replace path with build/v3d_rpos_s0_dp_double/ for STM32N6570-DK):
arm-none-eabi-gdb firmware/n6570dk/build/nucleo/v3d_rpos_s0_dp_double/sfan_n6570dk.elf
(gdb) target remote :61234
(gdb) monitor reset
(gdb) load
(gdb) continue
```

Verify that `load` places `.isr_vector`, `.text`, and `.rodata` starting at `0x34180400`, then leave both terminals running while executing the host replay commands.

---

## 5. Quick INFO & Clock Check (Third Terminal)

```bash
PORT=/dev/cu.usbmodem1103                           # replace with your serial port
OUT=reports/firmware/board_session_$(date +%F)
mkdir -p "$OUT"

.sfan-therm/bin/python -I -B scripts/23_board_replay.py \
    --model v3d_rpos_s0 --port "$PORT" --baud 921600 \
    --sessions 16 --starts cold --max-steps 1 --bench 1000 \
    --out "$OUT/check_before" 2>&1 | tee -a "$OUT/console.txt"
```

Expected pass conditions:
- `fpdp=2` (hardware double-precision FPU present; if `fpdp=0`, rebuild with `FPU=sp`),
- `real 8 B` and `__ARM_FP 14` (for `FPU=dp REAL=double`),
- `cpu_hz 600000000` (Nucleo) or `cpu_hz 800000000` (DK),
- `cyc100ms` within 0.1% of `60,000,000` (Nucleo) or `80,000,000` (DK),
- `stack=` well below the 32,768 B stack guard,
- `result: PASS`.

---

## 6. Full 7-Session Replay & Timing Benchmark

```bash
.sfan-therm/bin/python -I -B scripts/23_board_replay.py \
    --model v3d_rpos_s0 --port "$PORT" --baud 921600 --bench 10000 \
    --out "$OUT/replay_dp_f64" 2>&1 | tee -a "$OUT/console.txt"
```

This replays all 7 equivalence-gate sessions (`16, 20, 48, 53, 60, 58, 71`) under both `lsq` and `cold` starts (`14` replays, `363,244` steps) against the float64 Python reference with a `1e-3 K` pass gate (`--tol-k`), plus a 10,000-step DWT cycle benchmark after each session (~8–10 min at 921600 baud).

If interrupted, resume without re-running completed sessions using `--skip-done "$OUT/replay_dp_f64" --out "$OUT/replay_dp_f64_resume"`.

Generate a summary report of per-stage cycle counts, accuracy differences, and ROM/RAM footprint:
```bash
cp firmware/n6570dk/build/nucleo/v3d_rpos_s0_dp_double/sfan_n6570dk.map "$OUT/"
.sfan-therm/bin/python -I -B scripts/23_board_report.py \
    --replay "$OUT/replay_dp_f64" \
    --map "$OUT/sfan_n6570dk.map" \
    --build firmware/n6570dk/build/nucleo/v3d_rpos_s0_dp_double \
    --out "$OUT/report" 2>&1 | tee -a "$OUT/console.txt"
```

---

## 7. Troubleshooting

| Symptom | Resolution |
|---|---|
| No serial device appears | Ensure a data-capable USB-C cable is plugged into the ST-LINK connector. |
| GDB server cannot connect | Verify `BOOT1` jumper/switch position (`2-3` on Nucleo, `1-3` on DK), power-cycle, and restart GDB server. |
| `no answer to INFO` | Confirm no other program holds the serial port and GDB is running (`continue`). Press `Ctrl-C` in GDB and inspect `print board_fail_code` (`firmware/n6570dk/board.h`). |
| UART CRC errors / resends | Rebuild with `BAUD=115200`, reload into RAM, and pass `--baud 115200`. |
| `device does not run the reference build` | Ensure `--model` matches the `MODEL=` used when compiling the ELF. |

---

## 8. Safety Rules (Never Do)

- Never run any script under ST's `ROT_Provisioning/` folder (`provisioning.sh`, `keys_programming.sh`, `enable_secure_boot.sh`) — they permanently program OTP fuses/keys.
- Never flash external Flash (`-el` external loader or addresses `>= 0x70000000`).
- Never load unmodified ST AI validation firmware (`NPU_Validation`) without stripping OTP fuse programming (see `firmware/npu_nucleo/README.md`).
- Never load the `STM32N6570-DK` image onto a `NUCLEO-N657X0-Q` board.
