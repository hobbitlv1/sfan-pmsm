"""scripts/23_export_checkpoint.py reproduces the stored export of the recorded run (reports/export/sfan_v3d_s0_*).

The tool runs on the run of step 7b (sfan__v3-dense__C__oracle__dg-slew1__s0, tag v3d) without the full-session
replays (--skip-equiv): the constants header must be byte-identical to the stored one, the ONNX cell must have the
stored initializers bit for bit and the same node list (the file itself may differ in exporter metadata: the stored
file went through onnxsim, which adds metadata entries), and the ten-minute C test vectors must be equal array by
array. Skipped when the run folder, the data cache or the stored files are absent.
"""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import onnx
import pytest
from onnx import numpy_helper

from thermal.data.load import REPO_ROOT

TOOL = REPO_ROOT / "scripts" / "23_export_checkpoint.py"
RUN = "sfan__v3-dense__C__oracle__dg-slew1__s0"
EXPORT = REPO_ROOT / "reports" / "export"
STEM = "sfan_v3d_s0"
STORED = [EXPORT / f"{STEM}_{s}" for s in ("constants.h", "fp32.onnx", "c_test_p60_10min.npz")]


def _nodes(m: onnx.ModelProto) -> list:
    return [(n.op_type, n.name, list(n.input), list(n.output), n.domain,
             [onnx.helper.printable_attribute(a) for a in n.attribute]) for n in m.graph.node]


@pytest.mark.skipif(not (REPO_ROOT / "reports" / "runs" / RUN / "model.pt").is_file()
                    or not (REPO_ROOT / "data" / "processed" / "profiles.npz").is_file()
                    or not all(p.is_file() for p in STORED),
                    reason="run folder, data cache or stored export missing")
def test_export_reproduces_the_stored_export(tmp_path):
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, "-I", "-B", str(TOOL), "--run", RUN, "--tag", "v3d", "--out", str(out),
                        "--work", str(tmp_path / "work"), "--threads", "2", "--skip-equiv"],
                       capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0, r.stdout + r.stderr
    assert (out / f"{STEM}_constants.h").read_bytes() == (EXPORT / f"{STEM}_constants.h").read_bytes()

    old, new = onnx.load(str(EXPORT / f"{STEM}_fp32.onnx")), onnx.load(str(out / f"{STEM}_fp32.onnx"))
    a = [(t.name, numpy_helper.to_array(t)) for t in old.graph.initializer]
    b = [(t.name, numpy_helper.to_array(t)) for t in new.graph.initializer]
    assert [n for n, _ in a] == [n for n, _ in b]
    for (n, x), (_, y) in zip(a, b):
        assert x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes(), n
    assert _nodes(old) == _nodes(new)

    with np.load(EXPORT / f"{STEM}_c_test_p60_10min.npz") as zo, np.load(out / f"{STEM}_c_test_p60_10min.npz") as zn:
        assert zo.files == zn.files
        for k in zo.files:
            assert zo[k].dtype == zn[k].dtype and zo[k].shape == zn[k].shape and np.array_equal(zo[k], zn[k]), k

    rec = json.loads((out / f"{STEM}_equiv.json").read_text(encoding="utf-8"))
    results = EXPORT / "step7b_results.json"            # the record of the export step, when this checkout holds it
    if results.is_file():
        stored = json.loads(results.read_text(encoding="utf-8"))["s0"]["export"]
        for k in ("ort_vs_torch_max_abs", "cell_vs_stepnet_fp64", "cell_vs_stepnet_fp32", "ops", "nodes", "params"):
            assert rec["export"][k] == stored[k], k
    assert rec["equiv"] is None and rec["recorded_run"] is True and rec["header_roundtrip_exact"] is True
    meta = json.loads((out / f"{STEM}_fp32.meta.json").read_text(encoding="utf-8"))
    assert meta["file"] == f"{STEM}_fp32.onnx" and meta["md5"] == rec["files"]["onnx"]["md5"]
