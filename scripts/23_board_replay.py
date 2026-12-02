#!/usr/bin/env python
"""Whole-session replay through the SFAN replay server (firmware/sfan), on the board or on the host, against the
Python reference.

    python -I scripts/23_board_replay.py --model v3d_s0 --port sim:firmware/sfan/build/v3d_s0/sfan_replay_host \\
        --out <folder>
    python -I scripts/23_board_replay.py --port /dev/tty.usbmodem1103 --out <folder> --bench 10000
    python -I scripts/23_board_replay.py --port COM5 --baud 921600 --sessions 60 --starts cold --out <folder>
    python -I scripts/23_board_replay.py --port COM5 --skip-done <folder of a broken run> --out <new folder>

``--model`` names the model (default ``v3d_rpos_s0``; the table ``MODELS`` of scripts/23_firmware_gen.py): its float32
ONNX cell and its constants header are the reference, and the device must report that header's fingerprint and
the weights checksum of that ONNX file (or cell id 0 for another cell implementation).

``--port sim:<binary>`` starts a host build of the server as a subprocess (pipes); any other value is a serial
device (pyserial, imported only then). For every session and start the tool computes the reference on the PC:
``sfan_export.front_end`` and ``M55Reference`` in float64 with the float32 ONNX cell in onnxruntime
(``ORT_DISABLE_ALL``), as ``replay_profile(..., full_record=True)``, from the constants read back from the model's C
header. The ``lsq`` start is computed on the PC (``M55Reference.init_oracle(..., rule="lsq")`` from the measured
temperatures of the first sample) and sent with START_STATE: the device does not implement the fit (in the
product the start is a stored state). The ``cold`` start is START_COLD. The raw signals are then streamed, the
device's outputs and cycle counts collected, and the final state read with GET_STATE.

Written to ``--out``: ``board_replay.json`` (per replay and in summary: largest differences device - reference,
rotor-temperature errors of both against the measurement, cycle statistics; the INFO reply; the model name, the md5
of the ONNX file, the header fingerprint and the data file size) and ``board_replay_steps.npz`` (per-step outputs
and counts). Both are written after EVERY finished replay (each to a temporary file in ``--out``, then renamed), with
``"complete": false`` until the run has finished; an error during the replays (a lost link, no valid reply) ends the
run with the replays finished so far on disk and the error text in ``"error"``. ``--skip-done <folder>`` takes the
replays of an earlier run's ``board_replay.json`` that are within ``--tol-k`` (with their per-step arrays) into the
new report instead of running them again; that run must have used the same model files, data file and
``--max-steps``, and the same device (INFO reply). ``--out`` must then be another folder.

Exit code 0 when every output, margin and final-state value agrees within ``--tol-k``, 1 when one does not, 2 when
the device cannot be used (no answer, other constants or another cell than the reference) or the run ended with an
error.

The host build reports nanoseconds of its monotonic clock in the cycle fields with cpu_hz = 1e9: the microsecond
columns are then host wall-clock times, not a measurement of the target.
"""

from __future__ import annotations

import argparse
import binascii
import functools
import hashlib
import importlib.util
import json
import os
import re
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

GEN_SCRIPT = REPO_ROOT / "scripts" / "23_firmware_gen.py"
JSON_NAME, STEPS_NAME = "board_replay.json", "board_replay_steps.npz"
DEFAULT_SESSIONS = (16, 20, 48, 53, 60, 58, 71)
STARTS = ("lsq", "cold")
OUTPUT_NAMES = ("pm", "stator_winding", "stator_tooth", "stator_yoke")
STAGES = ("front_end", "tokens", "cell", "poles", "update", "readout", "step")

# ------------------------------------------------------------------------------------------------
# protocol (firmware/sfan/sfan_replay.h)
# ------------------------------------------------------------------------------------------------
PROTOCOL_VERSION = 1
MAGIC = b"\xa5\x5a"
CMD = {"INFO": 0x01, "START_COLD": 0x02, "START_STATE": 0x03, "STEP": 0x04, "GET_STATE": 0x05, "BENCH": 0x06,
       "CELL": 0x10, "UPDATE": 0x11, "FRONT": 0x12}
CMD_NAME = {v: k for k, v in CMD.items()}
REPLY_BIT = 0x80
CMD_ERROR = 0xFF
ERR_CRC, ERR_LENGTH, ERR_COMMAND, ERR_ARGUMENT = 1, 2, 3, 4
ERR_NAME = {ERR_CRC: "bad CRC", ERR_LENGTH: "bad length", ERR_COMMAND: "unknown command", ERR_ARGUMENT: "bad argument"}
N_STATE, N_RAW, N_OUT, N_PHI, N_TOKENS, K = 73, 7, 4, 14, 56, 8
MAX_REQUEST_PAYLOAD = 32 * 4 * N_RAW
MAX_REPLY_PAYLOAD = 2 + 32 * 68
MAX_BENCH_STEPS = 100000
STEP_RECORD = np.dtype([("y", "<f8", (N_OUT,)), ("margin", "<f8"), ("cycles", "<u4", (len(STAGES),))])
INFO_HEAD = struct.Struct("<HIIBHIIH")          # version, fingerprint, cell id, real size, state size, ARM_FP, Hz, max n
STATE_BYTES = N_STATE * 8 + 1 + 16 + 1
#: commands that change the device state: a damaged reply is not answered by sending the request again
STATE_CHANGING = {CMD["STEP"], CMD["BENCH"], CMD["UPDATE"], CMD["FRONT"]}


def crc16(data: bytes) -> int:
    """CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF): binascii.crc_hqx with that initial value."""
    return binascii.crc_hqx(data, 0xFFFF)


def make_frame(cmd: int, payload: bytes = b"") -> bytes:
    body = struct.pack("<BH", cmd, len(payload)) + payload
    return MAGIC + body + struct.pack("<H", crc16(body))


class ReplayError(RuntimeError):
    """The device did not give a usable answer."""


class DeviceError(ReplayError):
    """The device answered with an error reply."""

    def __init__(self, code: int, cmd: int) -> None:
        super().__init__(f"device error reply: {ERR_NAME.get(code, code)} for command "
                         f"{CMD_NAME.get(cmd, hex(cmd))}")
        self.code, self.cmd = code, cmd


class SimTransport:
    """A host build of the server as a subprocess; replies are read by a thread (portable timeouts)."""

    def __init__(self, binary: str | Path) -> None:
        self.name = f"sim:{Path(binary).name}"
        self.proc = subprocess.Popen([str(binary)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
        self._buf = bytearray()
        self._cv = threading.Condition()
        self._eof = False
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self) -> None:
        out = self.proc.stdout
        while True:
            chunk = out.read(65536)
            with self._cv:
                if not chunk:
                    self._eof = True
                    self._cv.notify_all()
                    return
                self._buf += chunk
                self._cv.notify_all()

    def write(self, data: bytes) -> None:
        view = memoryview(data)
        try:
            while view:
                n = self.proc.stdin.write(view)
                view = view[n:]
            self.proc.stdin.flush()
        except (OSError, ValueError) as e:      # broken pipe: the server process ended
            raise ReplayError(f"{self.name}: cannot write to the server (exit code {self.proc.poll()}: {e})") from e

    def read(self, n: int, timeout: float) -> bytes:
        deadline = time.monotonic() + timeout
        with self._cv:
            while len(self._buf) < n:
                if self._eof:
                    raise ReplayError(f"{self.name}: the server process ended (exit code {self.proc.poll()})")
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError(f"{self.name}: no reply within {timeout:.1f} s")
                self._cv.wait(rem)
            out = bytes(self._buf[:n])
            del self._buf[:n]
            return out

    def reset_input(self) -> None:
        with self._cv:
            self._buf.clear()

    def close(self) -> None:
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=5)
        except Exception:                       # noqa: BLE001 -- a hung server is killed
            self.proc.kill()
            self.proc.wait()


class SerialTransport:
    """A serial device (pyserial)."""

    def __init__(self, port: str, baud: int) -> None:
        try:
            import serial  # noqa: PLC0415 -- only needed for a real port
        except ImportError as e:
            raise ReplayError("pyserial is needed for a serial port (pip install pyserial)") from e
        self.name = f"{port}@{baud}"
        try:
            self.s = serial.Serial(port, baud, timeout=0.05, write_timeout=10)
        except (serial.SerialException, ValueError, OSError) as e:
            raise ReplayError(f"cannot open the serial port {port} at {baud} baud: {e}") from e

    def write(self, data: bytes) -> None:
        try:
            self.s.write(data)
            self.s.flush()
        except OSError as e:                    # serial.SerialException (lost link, write timeout)
            raise ReplayError(f"{self.name}: write failed ({e})") from e

    def read(self, n: int, timeout: float) -> bytes:
        deadline = time.monotonic() + timeout
        out = bytearray()
        while len(out) < n:
            try:
                chunk = self.s.read(n - len(out))
            except OSError as e:                # serial.SerialException (lost link)
                raise ReplayError(f"{self.name}: read failed ({e})") from e
            if chunk:
                out += chunk
            elif time.monotonic() > deadline:
                raise TimeoutError(f"{self.name}: {len(out)} of {n} bytes within {timeout:.1f} s")
        return bytes(out)

    def reset_input(self) -> None:
        try:
            self.s.reset_input_buffer()
        except OSError as e:
            raise ReplayError(f"{self.name}: input reset failed ({e})") from e

    def close(self) -> None:
        self.s.close()


def open_transport(port: str, baud: int):
    if port.startswith("sim:"):
        path = Path(port[4:])
        if not path.is_file():
            raise ReplayError(f"host server binary not found: {path} (build it with make -C firmware/sfan host)")
        return SimTransport(path)
    return SerialTransport(port, baud)


class Client:
    """Requests and replies of the replay protocol."""

    def __init__(self, transport, timeout: float = 10.0) -> None:
        self.t = transport
        self.timeout = timeout
        self.resent = 0                  # frames sent a second time after an error reply

    # -- frames ------------------------------------------------------------------------------------
    def send_raw(self, data: bytes) -> None:
        self.t.write(data)

    def read_frame(self, timeout: float | None = None) -> tuple[int, bytes]:
        deadline = time.monotonic() + (self.timeout if timeout is None else timeout)

        def rd(n: int) -> bytes:
            return self.t.read(n, max(deadline - time.monotonic(), 0.001))

        prev = -1
        while True:
            b = rd(1)[0]
            if prev == MAGIC[0] and b == MAGIC[1]:
                break
            prev = b
        head = rd(3)
        cmd, ln = struct.unpack("<BH", head)
        if ln > MAX_REPLY_PAYLOAD:
            raise ReplayError(f"reply length {ln} above the protocol maximum {MAX_REPLY_PAYLOAD}")
        rest = rd(ln + 2)
        payload, (crc,) = rest[:ln], struct.unpack("<H", rest[ln:])
        if crc16(head + payload) != crc:
            raise ReplayError("reply with a CRC mismatch")
        return cmd, payload

    def recover(self) -> None:
        """After a timeout: complete any partial frame the device may be reading (zero bytes never form the magic),
        then drop whatever it answered."""
        self.t.write(bytes(MAX_REQUEST_PAYLOAD + 8))
        time.sleep(0.3)
        self.t.reset_input()

    def request(self, cmd: int, payload: bytes = b"", timeout: float | None = None) -> bytes:
        frame = make_frame(cmd, payload)
        name = CMD_NAME.get(cmd, hex(cmd))
        for attempt in (0, 1):
            self.t.write(frame)
            try:
                rcmd, rp = self.read_frame(timeout)
            except (TimeoutError, ReplayError) as e:
                if cmd in STATE_CHANGING or attempt:
                    raise ReplayError(f"{name}: no valid reply ({e})") from e
                self.recover()
                continue
            if rcmd == CMD_ERROR:
                code, ecmd = (rp[0], rp[1]) if len(rp) >= 2 else (-1, -1)
                if attempt == 0 and code in (ERR_CRC, ERR_LENGTH):
                    self.resent += 1     # the device rejected the frame without acting on it: send it once more
                    continue
                raise DeviceError(code, ecmd)
            if rcmd != (cmd | REPLY_BIT):
                raise ReplayError(f"{name}: reply command {rcmd:#04x}, expected {cmd | REPLY_BIT:#04x}")
            return rp
        raise ReplayError(f"{name}: no valid reply after one resend")

    # -- commands ------------------------------------------------------------------------------------
    def info(self, timeout: float | None = None) -> dict[str, Any]:
        p = self.request(CMD["INFO"], timeout=timeout)
        ver, fp, cell_id, real_size, state_size, arm_fp, hz, max_n = INFO_HEAD.unpack_from(p, 0)
        o = INFO_HEAD.size
        texts = []
        for _ in range(3):
            n = p[o]
            texts.append(p[o + 1:o + 1 + n].decode("ascii", "replace"))
            o += 1 + n
        return {"protocol_version": ver, "fingerprint": f"0x{fp:08X}", "cell_id": f"0x{cell_id:08X}",
                "sizeof_real": real_size, "sizeof_state": state_size, "arm_fp": arm_fp, "cpu_hz": hz,
                "max_steps_per_frame": max_n, "compiler": texts[0], "build_id": texts[1], "cell_name": texts[2]}

    def start_cold(self) -> None:
        self.request(CMD["START_COLD"])

    def start_state(self, x: np.ndarray, pending: bool = False, slew: Sequence[float] = (0.0, 0.0),
                    slew_valid: bool = False) -> None:
        x = np.asarray(x, dtype="<f8").reshape(-1)
        if x.size != N_STATE:
            raise ValueError(f"state of {x.size} values, expected {N_STATE}")
        payload = (x.tobytes() + bytes([int(bool(pending))]) + np.asarray(slew, dtype="<f8").tobytes()
                   + bytes([int(bool(slew_valid))]))
        self.request(CMD["START_STATE"], payload)

    def get_state(self) -> dict[str, Any]:
        p = self.request(CMD["GET_STATE"])
        if len(p) != STATE_BYTES:
            raise ReplayError(f"GET_STATE: {len(p)} bytes, expected {STATE_BYTES}")
        return {"x": np.frombuffer(p, "<f8", N_STATE, 0).copy(), "pending": p[N_STATE * 8],
                "slew": np.frombuffer(p, "<f8", 2, N_STATE * 8 + 1).copy(), "slew_valid": p[STATE_BYTES - 1]}

    def step(self, raw: np.ndarray) -> np.ndarray:
        raw = np.ascontiguousarray(raw, dtype="<f4").reshape(-1, N_RAW)
        p = self.request(CMD["STEP"], raw.tobytes())
        (n,) = struct.unpack_from("<H", p, 0)
        if n != raw.shape[0] or len(p) != 2 + n * STEP_RECORD.itemsize:
            raise ReplayError(f"STEP: reply for {n} steps ({len(p)} bytes) to {raw.shape[0]} samples")
        return np.frombuffer(p, STEP_RECORD, n, 2).copy()

    def bench(self, m: int, raw: np.ndarray) -> dict[str, int]:
        payload = struct.pack("<I", m) + np.asarray(raw, dtype="<f4").reshape(N_RAW).tobytes()
        p = self.request(CMD["BENCH"], payload, timeout=30.0 + 0.002 * m)
        mm, total, lo, hi = struct.unpack("<IQII", p)
        return {"steps": mm, "total": total, "min": lo, "max": hi}

    def cell(self, phi: np.ndarray, tok: np.ndarray) -> dict[str, np.ndarray]:
        payload = (np.asarray(phi, dtype="<f4").reshape(N_PHI).tobytes()
                   + np.asarray(tok, dtype="<f4").reshape(N_TOKENS).tobytes())
        v = np.frombuffer(self.request(CMD["CELL"], payload), "<f4")
        return {"P": v[0:5].copy(), "g": v[5:13].copy(), "rho": v[13:17].copy(), "mu": v[17:18].copy()}

    def update(self, P, g, rho, mu, phi_cu: float, tc: float, ta: float) -> dict[str, np.ndarray]:
        f = np.concatenate([np.asarray(a, dtype="<f4").reshape(-1) for a in (P, g, rho, mu, [phi_cu])])
        v = np.frombuffer(self.request(CMD["UPDATE"], f.tobytes() + struct.pack("<dd", tc, ta)), "<f8")
        return {"y": v[0:4].copy(), "margin": float(v[4]), "k": v[5:13].copy()}

    def front(self, raw: np.ndarray) -> dict[str, Any]:
        p = self.request(CMD["FRONT"], np.asarray(raw, dtype="<f4").reshape(N_RAW).tobytes())
        tc, ta = struct.unpack_from("<dd", p, 4 * N_PHI)
        return {"phi": np.frombuffer(p, "<f4", N_PHI, 0).copy(), "tc": tc, "ta": ta}


def connect(client: Client, tries: int = 3, timeout: float = 2.0) -> dict[str, Any]:
    """INFO with retries; a clear error when nothing answers."""
    last: Exception | None = None
    for _ in range(tries):
        try:
            client.t.reset_input()
            return client.info(timeout=timeout)
        except (ReplayError, TimeoutError) as e:
            last = e
            client.recover()
    raise ReplayError(f"no answer to INFO on {client.t.name} after {tries} tries ({last}). Check the cable, the "
                      "port, the baud rate and that the replay firmware is running.")


# ------------------------------------------------------------------------------------------------
# reference and inputs
# ------------------------------------------------------------------------------------------------
def default_data_path() -> Path:
    """data/processed/profiles.npz of this checkout; in a git worktree without its own data folder, the one of the
    main checkout (found through the worktree's .git file)."""
    p = REPO_ROOT / "data" / "processed" / "profiles.npz"
    if p.is_file():
        return p
    git = REPO_ROOT / ".git"
    if git.is_file():
        txt = git.read_text(encoding="utf-8").strip()
        if txt.startswith("gitdir:"):
            gd = Path(txt.split(":", 1)[1].strip())
            if gd.parent.name == "worktrees":
                q = gd.parent.parent.parent / "data" / "processed" / "profiles.npz"
                if q.is_file():
                    return q
    return p


@functools.lru_cache(maxsize=1)
def load_gen():
    """scripts/23_firmware_gen.py as a module (its MODELS table and the weights header generator)."""
    spec = importlib.util.spec_from_file_location("_sfan_firmware_gen", GEN_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def model_paths(name: str) -> dict[str, Path]:
    """ONNX file and constants header of a model of the MODELS table of scripts/23_firmware_gen.py."""
    models = load_gen().MODELS
    if name not in models:
        raise ReplayError(f"unknown model {name!r} (known: {', '.join(models)})")
    paths = {k: models[name][k] for k in ("onnx", "header")}
    for k, p in paths.items():
        if not p.is_file():
            rel = p.relative_to(REPO_ROOT) if REPO_ROOT in p.parents else p
            raise ReplayError(f"model {name}: {k} file not found: {rel} (export the model with "
                              "scripts/23_export_checkpoint.py, see firmware/README.md)")
    return paths


def header_fingerprint(path: Path) -> str:
    m = re.search(r"#define SFAN_FINGERPRINT 0x([0-9A-Fa-f]{8})u", path.read_text(encoding="utf-8"))
    if not m:
        raise ReplayError(f"{path.name}: no SFAN_FINGERPRINT")
    return f"0x{m.group(1).upper()}"


def weights_crc32(onnx_path: Path) -> str:
    """The checksum the plain-C cell reports (SFAN_CELL_WEIGHTS_CRC32 of the generated header)."""
    m = re.search(r"SFAN_CELL_WEIGHTS_CRC32 (0x[0-9A-F]{8})u", load_gen().header_text(onnx_path))
    return m.group(1)


def header_constants(path: Path) -> dict[str, Any]:
    """The constants of the stored header under the reference's key names (float32 values)."""
    from thermal.export.c_header import read_header_constants  # noqa: PLC0415

    c = {k[len("SFAN_"):].lower(): v for k, v in read_header_constants(path).items()}
    c.update({"K": c["k"], "J": c["j"], "R": c["r"]})
    return c


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def session_arrays(data: np.lib.npyio.NpzFile, pid: int, max_steps: int | None) -> tuple[np.ndarray, np.ndarray]:
    """(raw [T, 7] float32 in the device's input order, measured targets [T, 4] float32)."""
    from thermal.data.load import COLUMNS, TARGET_COLUMNS  # noqa: PLC0415
    from thermal.export import sfan_export as se  # noqa: PLC0415

    prof = np.asarray(data[f"p{pid:03d}"])
    if max_steps is not None:
        prof = prof[:max_steps]
    raw = np.ascontiguousarray(se.raw_sensors(prof, COLUMNS), dtype=np.float32)
    y = prof[:, [list(COLUMNS).index(c) for c in TARGET_COLUMNS]].astype(np.float32)
    return raw, y


def reference(raw: np.ndarray, y_meas: np.ndarray, consts: dict, start: str, onnx_path: Path) -> dict[str, Any]:
    """The Python reference of one replay (float64 state update, float32 ONNX cell in onnxruntime)."""
    from thermal.export import sfan_export as se  # noqa: PLC0415

    fe = se.front_end(raw, consts, np.float64)
    ref = se.M55Reference(consts, np.float64)
    tc0, ta0 = float(fe["temps"][0, 0]), float(fe["temps"][0, 1])
    if start == "lsq":
        st0 = ref.init_oracle(tc0, ta0, np.asarray(y_meas[0], dtype=np.float64), rule="lsq")
        init: Any = st0
    elif start == "cold":
        st0, init = ref.init_cold(tc0, ta0), "cold"
    else:
        raise ValueError(f"unknown start {start!r}")
    r = se.replay_profile(str(onnx_path), ref, fe["phi32"], fe["temps"], init, full_record=True)
    return {"y": r.records["y"], "margin": r.records["margin"], "state": r.records["state"][-1],
            "slew": np.asarray(fe["slew_state"], dtype=np.float64), "x0": st0.x.copy()}


# ------------------------------------------------------------------------------------------------
# replay and statistics
# ------------------------------------------------------------------------------------------------
def cycle_stats(c: np.ndarray, hz: int) -> dict[str, dict[str, float]]:
    out = {}
    for i, name in enumerate(STAGES):
        v = c[:, i].astype(np.float64)
        s = {"min": float(v.min()), "median": float(np.median(v)), "mean": float(v.mean()),
             "p99": float(np.percentile(v, 99)), "max": float(v.max())}
        if hz:
            s.update({f"{k}_us": s[k] / hz * 1e6 for k in ("min", "median", "mean", "p99", "max")})
        out[name] = s
    return out


def pm_errors(y_pm: np.ndarray, pm: np.ndarray) -> dict[str, float]:
    e = np.asarray(y_pm, dtype=np.float64) - np.asarray(pm, dtype=np.float64)
    return {"mse_k2": float(np.mean(e * e)), "worst_k": float(np.max(np.abs(e)))}


def replay_one(client: Client, pid: int, start: str, raw: np.ndarray, y_meas: np.ndarray, consts: dict,
               onnx_path: Path, batch: int, hz: int, progress_every: int = 5000
               ) -> tuple[dict, dict[str, np.ndarray]]:
    t0 = time.perf_counter()
    ref = reference(raw, y_meas, consts, start, onnx_path)
    t_ref = time.perf_counter() - t0
    if start == "lsq":
        client.start_state(ref["x0"], pending=False, slew=(0.0, 0.0), slew_valid=False)
    else:
        client.start_cold()
    T = raw.shape[0]
    recs = []
    t1 = time.perf_counter()
    next_note = progress_every
    for i in range(0, T, batch):
        recs.append(client.step(raw[i:i + batch]))
        done = min(i + batch, T)
        if done >= next_note and done < T:
            print(f"  session {pid} {start}: {done}/{T} steps", file=sys.stderr, flush=True)
            next_note += progress_every
    t_dev = time.perf_counter() - t1
    fin = client.get_state()
    rec = np.concatenate(recs)
    y, margin, cyc = rec["y"], rec["margin"], rec["cycles"]
    dy = np.abs(y - ref["y"])
    dm = np.abs(margin - ref["margin"])
    dx = np.abs(fin["x"] - ref["state"])
    row = {
        "session": pid, "start": start, "steps": int(T),
        "max_abs_diff_k": {n: float(dy[:, i].max()) for i, n in enumerate(OUTPUT_NAMES)},
        "argmax_step": {n: int(dy[:, i].argmax()) for i, n in enumerate(OUTPUT_NAMES)},
        "max_abs_diff_all_outputs_k": float(dy.max()),
        "max_abs_diff_margin_k": float(dm.max()),
        "final_state_max_abs_diff": float(dx.max()),
        "final_state_argmax_index": int(dx.argmax()),
        "final_pending": int(fin["pending"]), "final_slew_valid": int(fin["slew_valid"]),
        "final_slew_max_abs_diff_k": float(np.abs(fin["slew"] - ref["slew"]).max()),
        "pm_device": pm_errors(y[:, 0], y_meas[:, 0]),
        "pm_reference": pm_errors(ref["y"][:, 0], y_meas[:, 0]),
        "cycles": cycle_stats(cyc, hz),
        "reference_time_s": t_ref, "device_time_s": t_dev,
    }
    steps = {f"p{pid:03d}_{start}_y": y.astype(np.float32), f"p{pid:03d}_{start}_margin": margin.astype(np.float32),
             f"p{pid:03d}_{start}_cycles": cyc.astype(np.uint32),
             f"p{pid:03d}_{start}_y_reference": ref["y"].astype(np.float32)}
    return row, steps


STEP_ARRAYS = ("y", "margin", "cycles", "y_reference")


def step_keys(pid: int, start: str) -> list[str]:
    """Keys of one replay's per-step arrays in board_replay_steps.npz."""
    return [f"p{pid:03d}_{start}_{k}" for k in STEP_ARRAYS]


def passes(row: dict, tol: float) -> bool:
    return (row["max_abs_diff_all_outputs_k"] <= tol and row["max_abs_diff_margin_k"] <= tol
            and row["final_state_max_abs_diff"] <= tol and row["final_slew_max_abs_diff_k"] <= tol
            and row["final_pending"] == 1 and row["final_slew_valid"] == 1)


def summary(rows: list[dict], all_cycles: np.ndarray, hz: int, tol: float) -> dict[str, Any]:
    return {
        "replays": len(rows), "steps": int(sum(r["steps"] for r in rows)), "tol_k": tol,
        "max_abs_diff_k": {n: max(r["max_abs_diff_k"][n] for r in rows) for n in OUTPUT_NAMES},
        "max_abs_diff_margin_k": max(r["max_abs_diff_margin_k"] for r in rows),
        "final_state_max_abs_diff": max(r["final_state_max_abs_diff"] for r in rows),
        "largest_pm_mse_difference_k2": max(abs(r["pm_device"]["mse_k2"] - r["pm_reference"]["mse_k2"]) for r in rows),
        "largest_pm_worst_difference_k": max(abs(r["pm_device"]["worst_k"] - r["pm_reference"]["worst_k"])
                                             for r in rows),
        "cycles_all_steps": cycle_stats(all_cycles, hz),
        "all_within_tol": all(passes(r, tol) for r in rows),
    }


def print_table(rows: list[dict], summ: dict, hz: int) -> None:
    print(f"{'session':>7} {'start':>5} {'steps':>6} | {'max |device - reference| [K]':^42} | "
          f"{'state':>8} | {'pm MSE [K^2]':^17} | {'pm worst [K]':^15} | step [us]")
    print(f"{'':>21}| {'pm':>9} {'winding':>10} {'tooth':>10} {'yoke':>10} | {'':>8} | {'device':>8} {'ref':>8} | "
          f"{'device':>7} {'ref':>7} | median  p99")
    for r in rows:
        d = r["max_abs_diff_k"]
        c = r["cycles"]["step"]
        us = (f"{c['median_us']:6.1f} {c['p99_us']:6.1f}" if hz else "   n/a    n/a")
        print(f"{r['session']:>7} {r['start']:>5} {r['steps']:>6} | {d['pm']:9.2e} {d['stator_winding']:10.2e} "
              f"{d['stator_tooth']:10.2e} {d['stator_yoke']:10.2e} | {r['final_state_max_abs_diff']:8.1e} | "
              f"{r['pm_device']['mse_k2']:8.4f} {r['pm_reference']['mse_k2']:8.4f} | "
              f"{r['pm_device']['worst_k']:7.3f} {r['pm_reference']['worst_k']:7.3f} | {us}")
    d = summ["max_abs_diff_k"]
    print(f"{'all':>7} {'':>5} {summ['steps']:>6} | {d['pm']:9.2e} {d['stator_winding']:10.2e} "
          f"{d['stator_tooth']:10.2e} {d['stator_yoke']:10.2e} | {summ['final_state_max_abs_diff']:8.1e} |")


# ------------------------------------------------------------------------------------------------
# results on disk
# ------------------------------------------------------------------------------------------------
def atomic_write(path: Path, write: Callable[[Any], None]) -> None:
    """``write(f)`` into a temporary file in the folder of ``path`` (binary, the permissions of a new file), then
    rename it to ``path``: a reader never sees a partly written file."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def save_results(out: Path, report: dict, steps: dict[str, np.ndarray] | None) -> None:
    """The per-step arrays (when given) first, then the JSON that lists them."""
    out.mkdir(parents=True, exist_ok=True)
    if steps is not None:
        atomic_write(out / STEPS_NAME, lambda f: np.savez_compressed(f, **steps))
    text = json.dumps(report, indent=1) + "\n"
    atomic_write(out / JSON_NAME, lambda f: f.write(text.encode("utf-8")))


#: INFO fields that must agree between a run and the run whose replays it carries over (--skip-done)
DEVICE_FIELDS = ("protocol_version", "fingerprint", "cell_id", "sizeof_real", "sizeof_state", "arm_fp", "cpu_hz",
                 "max_steps_per_frame", "compiler", "build_id", "cell_name")
#: tokens of the board's build text that change while one load of the firmware runs (the stack's high-water mark)
#: or from one load of the same image to the next (the counter check): left out of the --skip-done comparison
VOLATILE_BUILD_TOKENS = re.compile(r"(?:^| )(?:stack|cyc100ms)=\d+(?= |$)")
#: inputs that must agree for --skip-done
INPUT_FIELDS = ("model", "onnx_md5", "header_md5", "header_fingerprint", "weights_crc32", "data_file",
                "data_size_bytes", "max_steps")


def device_static(info: dict[str, Any]) -> dict[str, Any]:
    """The INFO fields that identify the build and the board's setup: DEVICE_FIELDS, the build text without its
    volatile tokens."""
    d = {k: info.get(k) for k in DEVICE_FIELDS}
    if isinstance(d["build_id"], str):
        d["build_id"] = VOLATILE_BUILD_TOKENS.sub("", d["build_id"]).strip()
    return d


def load_done(folder: Path, inputs: dict, plan: list[tuple[int, str]], tol: float
              ) -> tuple[dict[tuple[int, str], dict], dict[str, np.ndarray], dict[str, Any]]:
    """Replays of an earlier run to carry over: (rows by (session, start), their per-step arrays, its INFO reply).
    Only replays of ``plan`` that are within ``tol`` and whose four per-step arrays are in the folder's npz."""
    js = folder / JSON_NAME
    if not js.is_file():
        raise ReplayError(f"--skip-done: {js} not found")
    old = json.loads(js.read_text(encoding="utf-8"))
    oi = old.get("inputs") or {}
    for k in INPUT_FIELDS:
        if oi.get(k) != inputs[k]:
            raise ReplayError(f"--skip-done: {js} was made with {k} = {oi.get(k)!r}, this run has {inputs[k]!r}")
    if not old.get("device_info"):
        raise ReplayError(f"--skip-done: {js} has no INFO reply of its device")
    arrays: dict[str, np.ndarray] = {}
    if (folder / STEPS_NAME).is_file():
        with np.load(folder / STEPS_NAME) as z:
            arrays = {k: z[k] for k in z.files}
    rows, steps = {}, {}
    for r in old.get("replays", []):
        key = (int(r["session"]), str(r["start"]))
        names = step_keys(*key)
        if (key in plan and key not in rows and passes(r, tol) and all(n in arrays for n in names)
                and all(arrays[n].shape[0] == r["steps"] for n in names)):
            rows[key] = {**r, "carried_over_from": r.get("carried_over_from") or folder.name}
            steps.update({n: arrays[n] for n in names})
    return rows, steps, old["device_info"]


# ------------------------------------------------------------------------------------------------
# command line
# ------------------------------------------------------------------------------------------------
def int_list(s: str) -> list[int]:
    return [int(v) for v in s.split(",") if v.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=load_gen().DEFAULT_MODEL,
                    help=f"model of the reference (default {load_gen().DEFAULT_MODEL}; known: "
                         f"{', '.join(load_gen().MODELS)})")
    ap.add_argument("--port", required=True, help="sim:<host server binary> or a serial device (COM5, /dev/tty...)")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--sessions", type=int_list, default=list(DEFAULT_SESSIONS),
                    help="comma-separated session ids (default: the seven of the equivalence gate)")
    ap.add_argument("--starts", default=",".join(STARTS), help="comma-separated: lsq, cold (default both)")
    ap.add_argument("--data", type=Path, default=None, help="profiles.npz (default: the data cache of the checkout)")
    ap.add_argument("--max-steps", type=int, default=None, help="only the first N steps of each session")
    ap.add_argument("--batch", type=int, default=None, help="steps per STEP frame (default: the device's maximum)")
    ap.add_argument("--bench", type=int, default=0, help="after each session: BENCH with N steps on its first sample")
    ap.add_argument("--tol-k", type=float, default=1e-3, help="largest accepted |device - reference| [K]")
    ap.add_argument("--timeout", type=float, default=10.0, help="seconds to wait for one reply")
    ap.add_argument("--skip-done", type=Path, default=None,
                    help="folder of an earlier run: its replays within --tol-k are carried over, not run again")
    ap.add_argument("--out", type=Path, required=True, help="output folder")
    a = ap.parse_args(argv)
    starts = [s.strip() for s in a.starts.split(",") if s.strip()]
    if not starts or any(s not in STARTS for s in starts):
        ap.error(f"--starts takes a comma-separated subset of {', '.join(STARTS)}")
    if not a.sessions:
        ap.error("--sessions is empty")
    if not 0 <= a.bench <= MAX_BENCH_STEPS:
        ap.error(f"--bench takes 0..{MAX_BENCH_STEPS}")
    if a.max_steps is not None and a.max_steps < 1:
        ap.error("--max-steps must be positive")
    if a.skip_done is not None and a.skip_done.resolve() == a.out.resolve():
        ap.error("--out must be another folder than --skip-done (the earlier run's record is kept)")
    data_path = a.data if a.data is not None else default_data_path()
    if not data_path.is_file():
        print(f"error: data file not found: {data_path}", file=sys.stderr)
        return 2
    try:
        paths = model_paths(a.model)
    except ReplayError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    onnx_path, header_path = paths["onnx"], paths["header"]

    consts = header_constants(header_path)
    fingerprint = header_fingerprint(header_path)
    crc = weights_crc32(onnx_path)
    inputs = {"model": a.model, "onnx": onnx_path.name, "onnx_md5": md5(onnx_path), "header": header_path.name,
              "header_md5": md5(header_path), "header_fingerprint": fingerprint, "weights_crc32": crc,
              "data_file": data_path.name, "data_size_bytes": data_path.stat().st_size,
              "sessions": a.sessions, "starts": starts, "max_steps": a.max_steps, "tol_k": a.tol_k}
    plan = [(pid, start) for pid in a.sessions for start in starts]
    done: dict[tuple[int, str], dict] = {}
    steps: dict[str, np.ndarray] = {}
    done_info = None
    if a.skip_done is not None:
        try:
            done, steps, done_info = load_done(a.skip_done, inputs, plan, a.tol_k)
        except ReplayError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        inputs["skip_done"] = {"folder": a.skip_done.name, "carried_over": [list(k) for k in plan if k in done]}
        print(f"--skip-done {a.skip_done}: {len(done)} of {len(plan)} replays carried over", flush=True)

    try:
        transport = open_transport(a.port, a.baud)
    except ReplayError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    client = Client(transport, timeout=a.timeout)
    rows: list[dict] = []
    bench: list[dict] = []
    error: str | None = None
    info_end: dict[str, Any] | None = None    # the INFO reply after the last replay (stack high-water mark)
    steps_written = False                     # board_replay_steps.npz in --out holds every replay of `steps`

    def report(complete: bool) -> dict:
        hz_ = int(info["cpu_hz"])
        rows[:] = [done[k] for k in plan if k in done]
        cyc = [steps[f"p{pid:03d}_{start}_cycles"] for pid, start in plan if (pid, start) in done]
        summ = summary(rows, np.concatenate(cyc), hz_, a.tol_k) if rows else None
        if summ is not None:
            summ["frames_resent"] = client.resent
        return {"tool": "scripts/23_board_replay.py", "port": transport.name, "complete": complete, "error": error,
                "inputs": inputs, "device_info": info, "device_info_end": info_end, "cycle_fields": list(STAGES),
                "cycle_unit": "nanoseconds of the host clock (host build)" if info["build_id"].startswith("host")
                else "CPU cycles", "replays": rows, "bench": bench, "summary": summ}

    try:
        try:
            info = connect(client)
        except ReplayError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        print(f"device: {info['build_id']} | {info['cell_name']} | {info['compiler']} | real {info['sizeof_real']} B"
              f" | cpu_hz {info['cpu_hz']} | __ARM_FP {info['arm_fp']} | fingerprint {info['fingerprint']}")
        problems = []
        if info["protocol_version"] != PROTOCOL_VERSION:
            problems.append(f"protocol version {info['protocol_version']} (tool: {PROTOCOL_VERSION})")
        if info["fingerprint"] != fingerprint:
            problems.append(f"constants fingerprint {info['fingerprint']} (header of {a.model}: {fingerprint})")
        if info["cell_id"] not in ("0x00000000", crc):
            problems.append(f"cell id {info['cell_id']} (plain-C cell of the ONNX file of {a.model}: {crc})")
        if done and done_info is not None:
            was, now = device_static(done_info), device_static(info)
            other = [k for k in DEVICE_FIELDS if was[k] != now[k]]
            if other:
                problems.append(f"the device differs from the one of the carried-over replays in {', '.join(other)}")
        if problems:
            print("error: the device does not run the reference build: " + "; ".join(problems), file=sys.stderr)
            return 2
        batch = a.batch if a.batch is not None else info["max_steps_per_frame"]
        if not 1 <= batch <= info["max_steps_per_frame"]:
            print(f"error: --batch must be 1..{info['max_steps_per_frame']}", file=sys.stderr)
            return 2
        inputs["batch"] = batch
        hz = int(info["cpu_hz"])

        try:
            with np.load(data_path) as data:
                for pid in a.sessions:
                    todo = [s for s in starts if (pid, s) not in done]
                    if not todo and not a.bench:
                        continue
                    raw, y_meas = session_arrays(data, pid, a.max_steps)
                    for start in todo:
                        row, st = replay_one(client, pid, start, raw, y_meas, consts, onnx_path, batch, hz)
                        done[(pid, start)] = row
                        steps.update(st)
                        save_results(a.out, report(complete=False), steps)
                        steps_written = True
                        print(f"session {pid} {start}: {row['steps']} steps, max |dy| "
                              f"{row['max_abs_diff_all_outputs_k']:.2e} K, final state "
                              f"{row['final_state_max_abs_diff']:.1e}, step median "
                              f"{row['cycles']['step']['median']:.0f} counts", flush=True)
                    if a.bench:
                        tb = time.perf_counter()
                        b = client.bench(a.bench, raw[0])
                        wall = time.perf_counter() - tb
                        # wall_s is the PC's clock over request and reply: total / wall_s is a lower estimate of the
                        # counter's rate by an outside clock (the transfer and the untimed loop code are in wall_s)
                        b.update({"session": pid, "mean": b["total"] / b["steps"], "wall_s": wall,
                                  "counts_per_wall_s": b["total"] / wall})
                        if hz:
                            b.update({k + "_us": b[k] / hz * 1e6 for k in ("mean", "min", "max")})
                        bench.append(b)
                        print(f"bench session {pid}: {b['steps']} steps, mean {b['mean']:.0f}, min {b['min']}, "
                              f"max {b['max']} counts per step, {b['counts_per_wall_s']:.4g} counts per second of "
                              f"the PC's clock", flush=True)
            info_end = client.info()
            print(f"device at the end: {info_end['build_id']}", flush=True)
        except (ReplayError, TimeoutError, OSError) as e:
            error = f"{type(e).__name__}: {e}"
            print(f"error: {e}", file=sys.stderr)
    finally:
        transport.close()

    complete = error is None and all(k in done for k in plan)
    final = report(complete)
    save_results(a.out, final, None if steps_written else steps)
    if final["summary"] is not None:
        print()
        print_table(rows, final["summary"], hz)
    if error is not None:
        print(f"\nresult: ERROR after {len(rows)} of {len(plan)} replays ({error}); wrote {a.out / JSON_NAME}")
        return 2
    ok = final["summary"]["all_within_tol"]
    print(f"\nresult: {'PASS' if ok else 'FAIL'} (every output, margin and final state within {a.tol_k:g} K); "
          f"wrote {a.out / JSON_NAME}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
