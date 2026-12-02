"""Golden-fixture comparison across platforms (exactness where it is an intended invariant, a tolerance
only where floating-point implementations legitimately differ, with the diagnosis written next to it).

The golden files (``tests/data/step10_golden_default.npz``, ``tests/data/step15_runner_golden.npz``) were recorded on
macOS arm64 (Apple Accelerate); each test module states it next to the golden path (``GOLDEN_PLATFORM``). On the
recording platform every float array is compared bit for bit, as before. On any other platform a float array is
compared with a tolerance per kind; shapes and non-float arrays (parameter names, counts, state widths, epochs) stay
exact everywhere. The mode used is in every failure message and in the terminal summary (``tests/conftest.py``).

Diagnosis (Windows 11 x86 PC, Python 3.11.9, torch 2.10.0+cu128, CPU kernels on MKL; suite at e4239e4): the same
code gives last-ulp differences because the BLAS / vectorised kernels (MKL vs Accelerate) sum in a different order
and fuse multiply-adds differently.

* ``forward`` (float64 SFAN forward, step-10 golden): 40 of 55 arrays differ, max |diff| 5.684e-14, max relative
  1.161e-13. Tolerance atol 1e-11 and rtol 1e-11: about 175x the observed absolute and 85x the observed relative
  difference, still far below anything a logic change produces.
* step-15 runner golden (two-epoch CPU smoke runs 'default' and 'v3d-v1'): 24 of 30 and 20 of 26 arrays differ; the
  ulp differences amplify through two epochs of optimiser updates.
  ``loss_log`` (every loss call's logged components): max |diff| 3.967e-4 and 1.343e-3 on values >= 5.4, i.e.
  relative <= 2.5e-4. Tolerance rtol 2e-2 (atol 0); a logic change moves the loss by order 1.
  ``weights`` (final float32 weights): max relative 1.041e-4 and 6.010e-5. Tolerance rtol 1e-3 (atol 0; the exact
  zeros are masked weights and stay zero).
* ``forward32`` (float32 SFAN forward and the sums / variances derived from it; step-15 f0 golden
  ``tests/data/step15_f0_default_golden.npz``, keys ``smp_s``, ``smp_c``, ``smp_free_sse``, ``norms``). Diagnosis on
  the same Windows PC at 028d8de: ``smp_s`` (float32, 89 x 8 x 6) differs in 2,743 of 4,272 elements, max |diff|
  2.38e-7, max relative 6.9e-7, i.e. one or two float32 ulps of kernel-order difference, which the ``forward``
  tolerance (1e-11, written for float64) cannot absorb. Second reading on the same PC at b211bb9, every key of the
  golden against the recorded values: ``smp_c`` (float32, 445 values, |e| up to 9.8) differs in 305 of them, max |diff|
  3.815e-6, max relative 3.54e-5, the two largest relative differences on near-zero entries (|e| ≈ 0.06), so an atol of
  1e-6 fails them by 5e-7 (the smallest passing atol at rtol 1e-5 is 1.45e-6); ``smp_free_sse`` max relative 8.8e-7,
  ``norms`` 1.2e-6, ``loss_log`` 3.0e-6, ``weights`` 5.1e-5 (all inside their tolerances). Tolerance rtol 1e-5 and atol
  1e-5: about 7x the observed near-zero difference and about 100x a float32 ulp on O(1) values, still far below a logic
  change (a different sample or window moves these values by order 1).
"""

from __future__ import annotations

import platform
from collections import Counter

import numpy as np

#: tolerances of the off-platform comparison, by kind (see the module docstring for the observed differences)
TOLERANCES: dict[str, dict[str, float]] = {
    "forward": {"rtol": 1e-11, "atol": 1e-11},
    "forward32": {"rtol": 1e-5, "atol": 1e-5},
    "loss_log": {"rtol": 2e-2, "atol": 0.0},
    "weights": {"rtol": 1e-3, "atol": 0.0},
}

#: (kind, mode, platform, recorded) -> number of float arrays compared in this session (reported by conftest.py)
USAGE: Counter = Counter()


def golden_platform() -> str:
    """This machine as ``<system>-<machine>``, e.g. 'darwin-arm64', 'windows-amd64', 'linux-x86_64'."""
    return f"{platform.system().lower()}-{platform.machine().lower()}"


def golden_mode(recorded: str) -> str:
    """'bit-exact' on the recording platform ``recorded`` (a ``golden_platform()`` string), else 'tolerance'."""
    return "bit-exact" if golden_platform() == recorded else "tolerance"


def _max_diffs(a: np.ndarray, e: np.ndarray) -> tuple[float, float]:
    """(max |a - e|, max |a - e| / |e| over the nonzero e); NaN when not computable."""
    if a.shape != e.shape or a.size == 0:
        return float("nan"), float("nan")
    d = np.abs(a.astype(np.float64) - e.astype(np.float64))
    nz = e != 0
    rel = float((d[nz] / np.abs(e[nz].astype(np.float64))).max()) if nz.any() else float("nan")
    return float(d.max()), rel


def assert_golden(actual, expected, kind: str, recorded: str, key: str = "") -> None:
    """Compare one array with its golden value: exact for shapes and non-float arrays; for float arrays bit-exact on
    the recording platform and within ``TOLERANCES[kind]`` elsewhere. The failure message names the key, the mode,
    the platform and the max absolute / relative difference."""
    if kind not in TOLERANCES:
        raise ValueError(f"unknown golden kind {kind!r}; one of {sorted(TOLERANCES)}")
    a, e = np.asarray(actual), np.asarray(expected)
    here = golden_platform()
    if e.dtype.kind not in "fc":
        assert a.shape == e.shape and np.array_equal(a, e), (key, "exact (non-float)", a.shape, e.shape)
        return
    mode = golden_mode(recorded)
    USAGE[(kind, mode, here, recorded)] += 1
    dmax, rmax = _max_diffs(a, e)
    msg = (f"{key}: {mode} comparison ({kind}) on {here}, goldens recorded on {recorded}; "
           f"max |diff| {dmax:.3e}, max relative {rmax:.3e}")
    assert a.shape == e.shape, f"{msg}; shape {a.shape} != {e.shape}"
    if mode == "bit-exact":
        assert np.array_equal(a, e), msg
    else:
        assert a.dtype == e.dtype, f"{msg}; dtype {a.dtype} != {e.dtype}"
        np.testing.assert_allclose(a, e, equal_nan=False, err_msg=msg, **TOLERANCES[kind])


def usage_lines() -> list[str]:
    """One line per (kind, mode, platform) used in this session, for the terminal summary."""
    out = []
    for (kind, mode, here, recorded), n in sorted(USAGE.items()):
        tol = "" if mode == "bit-exact" else " (" + ", ".join(f"{k} {v:g}" for k, v in TOLERANCES[kind].items()) + ")"
        out.append(f"golden fixtures: {kind}: {mode}{tol} on {here}, recorded on {recorded}; {n} float arrays")
    return out
