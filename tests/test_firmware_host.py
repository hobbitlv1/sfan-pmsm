"""Host check of the SFAN firmware C code (firmware/sfan) against the Python reference, through the replay protocol.

Every test runs once per model folder firmware/sfan/model/<name>/ (each must be a model of the MODELS table of
scripts/23_firmware_gen.py). For each model both host servers are built with the Makefile (MODEL=<name>; double and
float state update, plain-C float32 cell). Every comparison goes through the same protocol and the same client
(scripts/23_board_replay.py) that the board check uses: both files of the model folder regenerate byte for byte, the
cell agrees with onnxruntime, the model's stored ten-minute vectors replay within float32 rounding of the cell, the
state update alone and the front end alone agree with the recorded values, one session runs through the PC tool, the
tool saves its results after every replay and carries finished replays over (--skip-done), and the protocol recovers
from damaged frames. A mutant without the delayed injection fails the comparison (one model, v3d_s0). Skipped when
clang or make are absent or a model's export files are missing; the session replays are skipped when the data cache
is absent.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from thermal.data.load import REPO_ROOT

FW = REPO_ROOT / "firmware" / "sfan"
MODEL_ROOT = FW / "model"
GEN = REPO_ROOT / "scripts" / "23_firmware_gen.py"
TOOL = REPO_ROOT / "scripts" / "23_board_replay.py"
CLANG = shutil.which("clang")
MAKE = shutil.which("make")
MODEL_FILES = ["sfan_cell_weights.h", "sfan_constants.h"]
MUTANT_MODEL = "v3d_s0"

pytestmark = [
    pytest.mark.skipif(CLANG is None or MAKE is None, reason="clang or make not found: the host servers cannot be built"),
]

# Bounds, the same for every model. Measured values of model v3d_s0 on the development Mac (Apple clang 21, arm64)
# are in the comments.
#
# Cell, plain C against onnxruntime (ORT_DISABLE_ALL), all outputs: both compute the same float32 function, but
# onnxruntime sums in blocks and uses its own approximations of tanh and the logistic, the C code sums in index
# order and calls tanhf / expf. The outputs are of order 1 (float32 step 6e-8 to 1.2e-7 there); measured largest
# difference 3.6e-7 (rho), i.e. three float32 steps. Bound: 1e-6, eight steps of 1.0.
TOL_CELL = 1e-6
# Ten-minute vectors, double build against the recorded float64 reference (onnxruntime cell). The cell differences
# above enter the loss states through P (gains R of up to 11 K per unit, summed over the 48 loss states the rows of
# R reach 17 to 31 K per unit of a common change) and the corrections through r_max rho (10 K per unit); the lags are
# contractive, so the output differences stay of the order of those inputs: a few 1e-6 K at most. Measured 5.6e-7 K
# on y, 1.2e-6 on the final state (the pending correction 10 rho carries the cell difference of rho unfiltered).
# Bound: 1e-5 K on both.
TOL_VECTORS_F64 = 1e-5
# Float build against the recorded float32 reference (y_m55f32): there the front end ran in float64 and the update in
# numpy float32; here both run in float (the float32 front end differs from the float64 one by one rounding step of
# phi in some samples), and numpy's float32 sums and exp differ from the C ones by rounding. A float32 temperature of
# 60 to 120 degC has a step of 3.8e-6 to 7.6e-6 K. Measured 2.3e-5 K (about six steps). Bound: 1e-4 K.
TOL_VECTORS_F32 = 1e-4
# State update alone (double build, recorded cell outputs as input): the same double operations in the same order;
# only libm (exp, expm1) and the summation order of numpy's matrix-vector products for the readout may differ.
TOL_UPDATE = 1e-9
# Front end: the documented bounds of reports/export/README_deploy.md (phi abs 1e-6, temperatures abs 1e-4 K).
TOL_PHI = 1e-6
TOL_TEMPS = 1e-4


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GEN_MOD = _load(GEN, "_sfan_firmware_gen_tests")
#: the model folders present (each test runs once per folder)
FOLDERS = sorted(p.name for p in MODEL_ROOT.iterdir() if p.is_dir()) if MODEL_ROOT.is_dir() else []


def _model(name: str) -> dict:
    m = {"name": name, **GEN_MOD.MODELS[name]}
    missing = [k for k in ("onnx", "header", "vectors") if not m[k].is_file()]
    if missing:
        pytest.skip(f"model {name}: stored export files missing ({', '.join(missing)})")
    return m


def _vectors(path: Path) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


@pytest.fixture(scope="module")
def tool():
    return _load(TOOL, "_sfan_board_replay")


@pytest.fixture(scope="module", params=[n for n in FOLDERS if n in GEN_MOD.MODELS])
def model(request):
    """One model folder: its name and the paths of its export (MODELS entry)."""
    return _model(request.param)


@pytest.fixture(scope="module")
def vec(model):
    return _vectors(model["vectors"])


def _make(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([MAKE, "-C", str(FW), f"CC={CLANG}", *args], capture_output=True, text=True, timeout=300)


@pytest.fixture(scope="module")
def binaries(model):
    """Both host servers of the model, rebuilt (make -B) so that the warning check sees a full compile."""
    r = _make("-B", f"MODEL={model['name']}", "host", "host-f32")
    out = r.stdout + r.stderr
    assert r.returncode == 0, out
    assert "warning" not in out.lower(), out
    build = FW / "build" / model["name"]
    paths = {"f64": build / "sfan_replay_host", "f32": build / "sfan_replay_host_f32"}
    assert all(p.is_file() for p in paths.values())
    return paths


@pytest.fixture(scope="module")
def servers(binaries, tool):
    """Client of a running host server, by build ('f64' or 'f32'), started once per module."""
    opened: dict = {}

    def get(name: str):
        if name not in opened:
            c = tool.Client(tool.SimTransport(binaries[name]), timeout=30.0)
            tool.connect(c)
            opened[name] = c
        return opened[name]

    yield get
    for c in opened.values():
        c.t.close()


def replay_vectors(client, vec, y_key: str, state_key: str) -> dict[str, float]:
    """The ten-minute vectors from a cold start through STEP frames; largest differences to the record."""
    client.start_cold()
    raw = vec["raw"]
    rec = np.concatenate([client.step(raw[i:i + 32]) for i in range(0, raw.shape[0], 32)])
    fin = client.get_state()
    out = {"y": float(np.abs(rec["y"] - vec[y_key].astype(np.float64)).max()),
           "state": float(np.abs(fin["x"] - vec[state_key][-1].astype(np.float64)).max()),
           "pending": int(fin["pending"])}
    if y_key == "y":
        out["margin"] = float(np.abs(rec["margin"] - vec["margin"]).max())
    print(f"\n10-min vectors vs {y_key}: max |dy| {out['y']:.3e} K, final state {out['state']:.3e}, "
          f"margin {out.get('margin', float('nan')):.3e} K")
    return out


# ------------------------------------------------------------------------------------------------
# (a) model folders, INFO
# ------------------------------------------------------------------------------------------------
def test_model_folders_are_known_models():
    assert FOLDERS, f"no model folder under {MODEL_ROOT}"
    assert set(FOLDERS) <= set(GEN_MOD.MODELS), f"model folders outside MODELS: {set(FOLDERS) - set(GEN_MOD.MODELS)}"
    for name in FOLDERS:
        assert sorted(p.name for p in (MODEL_ROOT / name).iterdir()) == MODEL_FILES, name
    assert not (FW / "sfan_cell_weights.h").exists(), "a weights header outside the model folders would shadow them"


def test_model_folder_regenerates_byte_for_byte(model, tmp_path):
    name = model["name"]
    out = tmp_path / name
    r = subprocess.run([sys.executable, "-I", "-B", str(GEN), "--model", name, "--out-dir", str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    for f in MODEL_FILES:
        assert (out / f).read_bytes() == (MODEL_ROOT / name / f).read_bytes(), f
    assert (MODEL_ROOT / name / "sfan_constants.h").read_bytes() == model["header"].read_bytes()
    r = subprocess.run([sys.executable, "-I", "-B", str(GEN), "--model", name, "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_info_reports_the_reference_build(servers, tool, model):
    for name, size in (("f64", 8), ("f32", 4)):
        info = servers(name).info()
        assert info["protocol_version"] == tool.PROTOCOL_VERSION
        assert info["fingerprint"] == tool.header_fingerprint(model["header"])
        assert info["cell_id"] == tool.weights_crc32(model["onnx"])
        assert info["sizeof_real"] == size
        assert info["max_steps_per_frame"] == 32
        assert info["cpu_hz"] == 1_000_000_000
        assert info["build_id"] == f"host-{name}"
        assert info["compiler"] and info["cell_name"]


# ------------------------------------------------------------------------------------------------
# (b) the cell
# ------------------------------------------------------------------------------------------------
def test_cell_against_onnxruntime(servers, vec, model):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(str(model["onnx"]), so, providers=["CPUExecutionProvider"])
    c = servers("f64")
    names = ("P", "g", "rho", "mu")
    worst = dict.fromkeys(names, 0.0)
    phi, tok = vec["phi"], vec["state_tokens"]
    for t in range(phi.shape[0]):
        ref = sess.run(list(names), {"phi": phi[t:t + 1], "state_tokens": tok[t:t + 1]})
        got = c.cell(phi[t], tok[t])
        for n, r in zip(names, ref):
            worst[n] = max(worst[n], float(np.abs(got[n].astype(np.float64) - r.reshape(-1)).max()))
    print("\ncell vs onnxruntime, largest |difference|: " + ", ".join(f"{n} {v:.2e}" for n, v in worst.items()))
    assert max(worst.values()) <= TOL_CELL, worst


# ------------------------------------------------------------------------------------------------
# (c) ten-minute vectors through STEP
# ------------------------------------------------------------------------------------------------
def test_ten_minute_vectors_double(servers, vec):
    d = replay_vectors(servers("f64"), vec, "y", "state")
    assert d["pending"] == 1
    assert d["y"] <= TOL_VECTORS_F64, d
    assert d["margin"] <= TOL_VECTORS_F64, d
    assert d["state"] <= TOL_VECTORS_F64, d


def test_ten_minute_vectors_float(servers, vec):
    d = replay_vectors(servers("f32"), vec, "y_m55f32", "state_m55f32")
    assert d["y"] <= TOL_VECTORS_F32, d
    assert d["state"] <= TOL_VECTORS_F32, d


# ------------------------------------------------------------------------------------------------
# (d) state update alone, front end alone
# ------------------------------------------------------------------------------------------------
def test_state_update_alone(servers, vec):
    c = servers("f64")
    c.start_state(vec["state_prev"][0], pending=False)
    temps, phi = vec["temps_deglitched"], vec["phi"]
    dy = dx = dm = dk = 0.0
    for t in range(phi.shape[0]):
        r = c.update(vec["P"][t], vec["g"][t], vec["rho"][t], vec["mu"][t], float(phi[t, 5]), float(temps[t, 0]),
                     float(temps[t, 1]))
        s = c.get_state()
        assert s["pending"] == 1
        dy = max(dy, float(np.abs(r["y"] - vec["y"][t]).max()))
        dm = max(dm, abs(r["margin"] - float(vec["margin"][t])))
        dx = max(dx, float(np.abs(s["x"] - vec["state"][t]).max()))
        dk = max(dk, float(np.abs(r["k"] / vec["k_poles"][t] - 1.0).max()))
    print(f"\nupdate alone: max |dy| {dy:.2e} K, |dmargin| {dm:.2e} K, |dstate| {dx:.2e}, poles rel {dk:.2e}")
    assert dy <= TOL_UPDATE and dm <= TOL_UPDATE and dx <= TOL_UPDATE
    assert dk <= 1e-6          # the documented relative bound of the poles (README_deploy.md)


def test_front_end_alone(servers, vec):
    raw = vec["raw"]
    res = {}
    for name, phi_key, temps_key in (("f64", "phi", "temps_deglitched"),
                                     ("f32", "phi_f32frontend", "temps_deglitched_f32")):
        c = servers(name)
        c.start_cold()
        dphi = dtemp = 0.0
        for t in range(raw.shape[0]):
            r = c.front(raw[t])
            dphi = max(dphi, float(np.abs(r["phi"].astype(np.float64) - vec[phi_key][t]).max()))
            dtemp = max(dtemp, float(np.abs(np.array([r["tc"], r["ta"]]) - vec[temps_key][t]).max()))
        res[name] = (dphi, dtemp)
        print(f"\nfront end {name}: max |dphi| {dphi:.2e}, max |dtemps| {dtemp:.2e} K")
    assert res["f64"][0] <= TOL_PHI and res["f64"][1] <= TOL_TEMPS
    assert res["f32"][0] <= TOL_PHI and res["f32"][1] <= TOL_TEMPS


# ------------------------------------------------------------------------------------------------
# (e) one session through the PC tool
# ------------------------------------------------------------------------------------------------
def _data_path(tool) -> Path:
    data = tool.default_data_path()
    if not data.is_file():
        pytest.skip(f"data cache not found ({data.name}): the session replay needs it")
    return data


def test_replay_tool_one_session(binaries, tool, model, tmp_path):
    data = _data_path(tool)
    r = subprocess.run([sys.executable, "-I", "-B", str(TOOL), "--model", model["name"], "--port",
                        f"sim:{binaries['f64']}", "--sessions", "60", "--max-steps", "4000", "--bench", "200",
                        "--data", str(data), "--out", str(tmp_path)], capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout + r.stderr
    js = json.loads((tmp_path / "board_replay.json").read_text(encoding="utf-8"))
    assert js["complete"] is True and js["error"] is None
    assert [(x["session"], x["start"], x["steps"]) for x in js["replays"]] == [(60, "lsq", 4000), (60, "cold", 4000)]
    assert js["inputs"]["model"] == model["name"]
    assert js["inputs"]["onnx_md5"] == tool.md5(model["onnx"])
    assert js["device_info"]["fingerprint"] == js["inputs"]["header_fingerprint"] == \
        tool.header_fingerprint(model["header"])
    assert js["inputs"]["data_size_bytes"] == data.stat().st_size
    for x in js["replays"]:
        assert set(x["max_abs_diff_k"]) == set(tool.OUTPUT_NAMES)
        assert x["max_abs_diff_all_outputs_k"] <= 1e-3 and x["final_state_max_abs_diff"] <= 1e-3
        assert set(x["cycles"]) == set(tool.STAGES)
        assert x["cycles"]["step"]["max"] > 0 and "p99_us" in x["cycles"]["step"]
        # the rotor errors of device and reference against the measurement can differ by no more than the outputs
        # do: |MSE_dev - MSE_ref| <= 2 sqrt(MSE_ref) d + d^2 (Cauchy-Schwarz), |worst_dev - worst_ref| <= d
        d = x["max_abs_diff_k"]["pm"]
        mse_ref = x["pm_reference"]["mse_k2"]
        assert abs(x["pm_device"]["mse_k2"] - mse_ref) <= 2 * np.sqrt(mse_ref) * d + d * d + 1e-12
        assert abs(x["pm_device"]["worst_k"] - x["pm_reference"]["worst_k"]) <= d + 1e-12
    assert js["summary"]["all_within_tol"] is True and js["summary"]["steps"] == 8000
    assert len(js["bench"]) == 1 and js["bench"][0]["steps"] == 200
    assert js["bench"][0]["wall_s"] > 0 and js["bench"][0]["counts_per_wall_s"] > 0
    assert tool.device_static(js["device_info_end"]) == tool.device_static(js["device_info"])
    with np.load(tmp_path / "board_replay_steps.npz") as z:
        assert z["p060_cold_y"].shape == (4000, 4) and z["p060_cold_y"].dtype == np.float32
        assert z["p060_lsq_cycles"].shape == (4000, 7) and z["p060_lsq_cycles"].dtype == np.uint32


class _FrameWatch:
    """Transport wrapper: counts the start frames sent and, with ``kill_at_start`` = n, kills the host server just
    before the first STEP frame after the n-th start (the link is lost at the beginning of the n-th replay)."""

    def __init__(self, tool, inner, kill_at_start: int | None = None):
        self.tool, self.inner, self.name = tool, inner, inner.name
        self.kill_at_start = kill_at_start
        self.starts: list[int] = []

    def write(self, data):
        cmd = data[2] if len(data) > 2 and data[:2] == self.tool.MAGIC else None
        if cmd in (self.tool.CMD["START_STATE"], self.tool.CMD["START_COLD"]):
            self.starts.append(cmd)
        if (cmd == self.tool.CMD["STEP"] and len(self.starts) == self.kill_at_start
                and self.inner.proc.poll() is None):
            self.inner.proc.kill()
            self.inner.proc.wait()
        self.inner.write(data)

    def __getattr__(self, attr):
        return getattr(self.inner, attr)


def _run_tool(tool, monkeypatch, binary: Path, args: list[str], kill_at_start: int | None = None):
    """scripts/23_board_replay.py main() in this process through a _FrameWatch transport: (exit code, watch)."""
    watch: list[_FrameWatch] = []

    def open_transport(port, baud):
        watch.append(_FrameWatch(tool, tool.SimTransport(binary), kill_at_start))
        return watch[0]

    monkeypatch.setattr(tool, "open_transport", open_transport)
    rc = tool.main(["--port", "sim:watched", *args])
    return rc, (watch[0] if watch else None)


def _two_replays(model, data: Path, out: Path) -> list[str]:
    return ["--model", model["name"], "--sessions", "60", "--starts", "lsq,cold", "--max-steps", "300",
            "--data", str(data), "--out", str(out)]


def test_replay_tool_saves_after_every_replay(binaries, tool, model, monkeypatch, tmp_path):
    """The server is killed after the first replay of two: the first replay is on disk, complete false, exit 2."""
    data = _data_path(tool)
    out = tmp_path / "broken"
    rc, watch = _run_tool(tool, monkeypatch, binaries["f64"], _two_replays(model, data, out), kill_at_start=2)
    assert rc == 2
    assert watch.starts == [tool.CMD["START_STATE"], tool.CMD["START_COLD"]]
    js = json.loads((out / "board_replay.json").read_text(encoding="utf-8"))
    assert js["complete"] is False and js["error"]
    assert [(x["session"], x["start"], x["steps"]) for x in js["replays"]] == [(60, "lsq", 300)]
    assert js["summary"]["replays"] == 1 and js["summary"]["all_within_tol"] is True
    with np.load(out / "board_replay_steps.npz") as z:
        assert sorted(z.files) == sorted(tool.step_keys(60, "lsq"))
        assert z["p060_lsq_y"].shape == (300, 4)
    assert not [p.name for p in out.iterdir() if p.name.endswith(".tmp")]


def test_replay_tool_skip_done(binaries, tool, model, monkeypatch, tmp_path):
    """--skip-done: the finished replay of a broken run is carried over, only the missing one runs."""
    data = _data_path(tool)
    broken, done = tmp_path / "broken", tmp_path / "done"
    rc, _ = _run_tool(tool, monkeypatch, binaries["f64"], _two_replays(model, data, broken), kill_at_start=2)
    assert rc == 2
    old = json.loads((broken / "board_replay.json").read_text(encoding="utf-8"))
    # another --max-steps than the broken run: refused before the device is opened, nothing written
    rc, watch = _run_tool(tool, monkeypatch, binaries["f64"],
                          _two_replays(model, data, done) + ["--max-steps", "200", "--skip-done", str(broken)])
    assert rc == 2 and watch is None and not (done / "board_replay.json").exists()
    rc, watch = _run_tool(tool, monkeypatch, binaries["f64"],
                          _two_replays(model, data, done) + ["--skip-done", str(broken)])
    assert rc == 0
    assert watch.starts == [tool.CMD["START_COLD"]]              # the lsq replay was not run again
    js = json.loads((done / "board_replay.json").read_text(encoding="utf-8"))
    assert js["complete"] is True and js["error"] is None
    assert [(x["session"], x["start"], x["steps"]) for x in js["replays"]] == [(60, "lsq", 300), (60, "cold", 300)]
    lsq = js["replays"][0]
    assert lsq["carried_over_from"] == "broken" and "carried_over_from" not in js["replays"][1]
    assert {k: v for k, v in lsq.items() if k != "carried_over_from"} == old["replays"][0]
    assert js["inputs"]["skip_done"] == {"folder": "broken", "carried_over": [[60, "lsq"]]}
    assert js["summary"]["replays"] == 2 and js["summary"]["steps"] == 600 and js["summary"]["all_within_tol"]
    with np.load(broken / "board_replay_steps.npz") as a, np.load(done / "board_replay_steps.npz") as b:
        assert sorted(b.files) == sorted(tool.step_keys(60, "lsq") + tool.step_keys(60, "cold"))
        for k in a.files:
            assert np.array_equal(a[k], b[k]), k


def test_device_static_leaves_out_the_volatile_tokens(tool):
    """The carry-over compares the build text without the stack mark and the counter check, and nothing else."""
    base = {k: 1 for k in tool.DEVICE_FIELDS}
    a = dict(base, build_id="O2 fpdp=2 mvfr0=0x10110221 cyc100ms=80000012 stack=1234 dp-f64")
    b = dict(base, build_id="O2 fpdp=2 mvfr0=0x10110221 cyc100ms=79999998 stack=5720 dp-f64")
    assert tool.device_static(a) == tool.device_static(b)
    assert tool.device_static(a)["build_id"] == "O2 fpdp=2 mvfr0=0x10110221 dp-f64"
    for other in ("O2 fpdp=0 mvfr0=0x10110221 cyc100ms=80000012 stack=1234 dp-f64",
                  "O2 fpdp=2 mvfr0=0x10110221 cyc100ms=80000012 stack=1234 sp-f64",
                  "O2 fpdp=2 mvfr0=0x10110221 cyc100ms=80000012 stack=1234 no-f64"):
        assert tool.device_static(dict(base, build_id=other)) != tool.device_static(a)
    assert tool.device_static(dict(base, build_id="stack=12"))["build_id"] == ""
    assert tool.device_static(dict(base, build_id="host f64 -O2"))["build_id"] == "host f64 -O2"
    assert tool.device_static(dict(a, cpu_hz=2)) != tool.device_static(a)
    # a token that only ends in the same letters is kept
    assert tool.device_static(dict(base, build_id="O2 mystack=12 x"))["build_id"] == "O2 mystack=12 x"


# ------------------------------------------------------------------------------------------------
# (f) protocol robustness
# ------------------------------------------------------------------------------------------------
def test_protocol_recovers_after_bad_frames(servers, tool):
    c = servers("f64")
    info = tool.make_frame(tool.CMD["INFO"])

    def expect_error(code: int, cmd: int) -> None:
        rc, p = c.read_frame(5.0)
        assert rc == tool.CMD_ERROR and p[0] == code and p[1] == cmd, (rc, bytes(p))

    def expect_info() -> None:
        rc, _ = c.read_frame(5.0)
        assert rc == tool.CMD["INFO"] | tool.REPLY_BIT

    bad = bytearray(info)
    bad[-1] ^= 0xFF                                            # corrupted CRC
    c.send_raw(bytes(bad))
    expect_error(tool.ERR_CRC, tool.CMD["INFO"])
    c.send_raw(b"\x00\x13\xa5\x00noise" + info)                # noise before the next frame
    expect_info()
    c.send_raw(tool.MAGIC + struct.pack("<BH", tool.CMD["STEP"], 5000))   # length above the largest request
    expect_error(tool.ERR_LENGTH, tool.CMD["STEP"])
    c.send_raw(info)
    expect_info()
    c.send_raw(tool.make_frame(tool.CMD["GET_STATE"], b"\x00"))         # wrong length for the command
    expect_error(tool.ERR_LENGTH, tool.CMD["GET_STATE"])
    c.send_raw(tool.make_frame(0x42))                                    # unknown command
    expect_error(tool.ERR_COMMAND, 0x42)
    c.send_raw(tool.make_frame(tool.CMD["BENCH"], struct.pack("<I", 0) + bytes(28)))   # zero steps
    expect_error(tool.ERR_ARGUMENT, tool.CMD["BENCH"])
    c.send_raw(info)
    expect_info()


def test_client_resends_a_rejected_frame_once(binaries, tool, model):
    class CorruptFirstWrite:
        """Transport that damages the CRC of the first frame it sends."""

        def __init__(self, inner):
            self.inner, self.name, self.done = inner, inner.name, False

        def write(self, data):
            if not self.done:
                self.done = True
                data = data[:-1] + bytes([data[-1] ^ 0x55])
            self.inner.write(data)

        def __getattr__(self, attr):
            return getattr(self.inner, attr)

    t = CorruptFirstWrite(tool.SimTransport(binaries["f64"]))
    c = tool.Client(t, timeout=10.0)
    try:
        info = c.info()
        assert info["fingerprint"] == tool.header_fingerprint(model["header"])
        assert c.resent == 1
    finally:
        t.inner.close()


def test_bench_runs_the_same_step(servers, vec):
    """BENCH calls sfan_step; STEP chains the timed stages: both give the same state."""
    c = servers("f64")
    raw0 = vec["raw"][0]
    c.start_cold()
    c.step(raw0[None])
    a = c.get_state()
    c.start_cold()
    b_info = c.bench(1, raw0)
    b = c.get_state()
    assert b_info["steps"] == 1 and b_info["min"] == b_info["max"] == b_info["total"]
    assert np.array_equal(a["x"], b["x"]) and np.array_equal(a["slew"], b["slew"])
    assert a["pending"] == b["pending"] == 1 and a["slew_valid"] == b["slew_valid"] == 1


# ------------------------------------------------------------------------------------------------
# (g) mutation check: the delayed injection removed
# ------------------------------------------------------------------------------------------------
def test_mutant_without_delayed_injection_fails(tool, tmp_path):
    if MUTANT_MODEL not in FOLDERS:
        pytest.skip(f"model folder {MUTANT_MODEL} missing")
    vec = _vectors(_model(MUTANT_MODEL)["vectors"])
    build = tmp_path / "mutant"
    r = _make("host", f"MODEL={MUTANT_MODEL}", f"BUILD={build}", "EXTRA_CFLAGS=-DSFAN_TEST_MUTANT=1")
    assert r.returncode == 0, r.stdout + r.stderr
    c = tool.Client(tool.SimTransport(build / "sfan_replay_host"), timeout=30.0)
    try:
        assert tool.connect(c)["build_id"] == "host-f64-mutant"
        d = replay_vectors(c, vec, "y", "state")
    finally:
        c.t.close()
    # the comparison of test_ten_minute_vectors_double must fail, and by far more than its bound
    assert d["y"] > 100 * TOL_VECTORS_F64, d
