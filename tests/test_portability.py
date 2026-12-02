"""Cross-platform behaviour of the suite and the scripts (Windows 11 x86 PC vs macOS arm64): the golden comparison
helper (bit-exact on the recording platform, a documented tolerance elsewhere: tests/_golden.py) and the console guard
of the entry-point scripts (a cp1252 console must not kill a run that prints a non-ASCII character)."""

from __future__ import annotations

import os
import subprocess
import sys
from collections import Counter

import numpy as np
import pytest

import _golden
from thermal.data.load import REPO_ROOT

#: entry points that print non-ASCII characters (literals in print/log calls, the runner's 'L∞' log lines through a
#: print logger, or printed report text such as tables_md / render_md / the early-stop verdicts)
CONSOLE_SCRIPTS = ("00b_audit_new_datasets.py", "02b_train_sfan.py", "03_probe.py", "03_stage2.py", "09_ensemble.py",
                   "09_ensemble5_report.py", "09_pfndm_protocol.py", "10_feedback.py", "12_transfer.py")


# ------------------------------------------------------------------------------------------------
# golden helper
# ------------------------------------------------------------------------------------------------
@pytest.fixture()
def on(monkeypatch):
    """Pretend to run on a given platform; the comparisons of these tests are kept out of the session summary."""
    monkeypatch.setattr(_golden, "USAGE", Counter())

    def set_platform(name: str) -> None:
        monkeypatch.setattr(_golden, "golden_platform", lambda: name)
    return set_platform


def test_golden_platform_string():
    import platform

    assert _golden.golden_platform() == f"{platform.system().lower()}-{platform.machine().lower()}"
    assert _golden.golden_mode(_golden.golden_platform()) == "bit-exact"
    assert _golden.golden_mode("no-such-platform") == "tolerance"


def test_golden_bit_exact_on_the_recording_platform(on):
    on("rec-arm64")
    a = np.linspace(1.0, 2.0, 7)
    _golden.assert_golden(a.copy(), a, "forward", "rec-arm64", "a")
    b = a.copy()
    b[3] = np.nextafter(b[3], 3.0)                                       # one ulp
    with pytest.raises(AssertionError, match="bit-exact comparison"):
        _golden.assert_golden(b, a, "forward", "rec-arm64", "a")
    with pytest.raises(AssertionError):
        _golden.assert_golden(a * (1 + 1e-15), a, "loss_log", "rec-arm64", "a")
    assert _golden.USAGE == Counter({("forward", "bit-exact", "rec-arm64", "rec-arm64"): 2,
                                     ("loss_log", "bit-exact", "rec-arm64", "rec-arm64"): 1})


def test_golden_tolerance_elsewhere(on):
    on("windows-amd64")
    a = np.linspace(10.0, 300.0, 11)
    _golden.assert_golden(a + 5.684e-14, a, "forward", "rec-arm64", "y")        # the PC's observed difference
    with pytest.raises(AssertionError, match="tolerance comparison"):
        _golden.assert_golden(a + 1e-8, a, "forward", "rec-arm64", "y")
    _golden.assert_golden(a * (1 + 1e-3), a, "loss_log", "rec-arm64", "log/loss")
    with pytest.raises(AssertionError):
        _golden.assert_golden(a * (1 + 5e-2), a, "loss_log", "rec-arm64", "log/loss")
    w = np.linspace(-1.0, 1.0, 9, dtype=np.float32)
    w[4] = 0.0                                                                  # a masked weight
    _golden.assert_golden(w * np.float32(1 + 1e-4), w, "weights", "rec-arm64", "w/x")
    with pytest.raises(AssertionError):
        _golden.assert_golden(w * np.float32(1 + 1e-2), w, "weights", "rec-arm64", "w/x")
    w2 = w.copy()
    w2[4] = 1e-30                                                               # zero stays zero (atol 0)
    with pytest.raises(AssertionError):
        _golden.assert_golden(w2, w, "weights", "rec-arm64", "w/x")
    with pytest.raises(AssertionError, match="dtype"):
        _golden.assert_golden(w.astype(np.float64), w, "weights", "rec-arm64", "w/x")
    with pytest.raises(AssertionError, match="shape"):
        _golden.assert_golden(a[:-1], a, "forward", "rec-arm64", "y")
    assert _golden.USAGE[("forward", "tolerance", "windows-amd64", "rec-arm64")] == 3


def test_golden_non_float_arrays_exact_everywhere(on):
    on("windows-amd64")
    names = np.array(["dyn.R", "dyn.eta"])
    _golden.assert_golden(names.copy(), names, "forward", "rec-arm64", "param_names")
    with pytest.raises(AssertionError):
        _golden.assert_golden(np.array(["dyn.R", "dyn.et"]), names, "forward", "rec-arm64", "param_names")
    with pytest.raises(AssertionError):
        _golden.assert_golden(np.array([0, 0, 1, 2]), np.array([0, 0, 1, 1]), "weights", "rec-arm64", "epoch")
    with pytest.raises(ValueError, match="unknown golden kind"):
        _golden.assert_golden(names, names, "nope", "rec-arm64")
    assert not _golden.USAGE                                                    # non-float: no float comparison


# ------------------------------------------------------------------------------------------------
# console guard
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", CONSOLE_SCRIPTS)
def test_console_guard_in_the_scripts_that_print_non_ascii(name):
    text = (REPO_ROOT / "scripts" / name).read_text(encoding="utf-8")
    assert '_stream.reconfigure(errors="replace")' in text and 'hasattr(_stream, "reconfigure")' in text


def test_cp1252_console_does_not_kill_a_run():
    """``02b_train_sfan.py --print-name`` of a variant named 'x∞' with stdout redirected to a cp1252 stream (the
    Windows default for a pipe): exit code 0 and '∞' printed as '?' (without the guard: UnicodeEncodeError, exit 1).
    Run without ``-I`` because ``-I`` implies ``-E``, which ignores PYTHONIOENCODING; ``-s -P`` keep the rest of the
    isolation (no user site-packages, no script folder on sys.path) and the other PYTHON* variables are dropped."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    env["PYTHONIOENCODING"] = "cp1252"
    r = subprocess.run([sys.executable, "-s", "-P", str(REPO_ROOT / "scripts" / "02b_train_sfan.py"), "--variant", "x∞",
                        "--print-name"], cwd=REPO_ROOT, env=env, capture_output=True, timeout=300)
    assert r.returncode == 0, r.stderr.decode("cp1252", "replace")[-1500:]
    assert r.stdout.decode("cp1252").strip() == "sfan__x?__C__oracle__dg-slew1__s0"
