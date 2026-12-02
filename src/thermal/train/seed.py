"""Seeding and device selection for deterministic runs.

``seed_everything(seed)`` seeds Python's ``random``, numpy's legacy global RNG and torch (CPU and MPS) and
returns a fresh ``numpy.random.Generator`` -- pass that generator around instead of relying on global
state. ``select_device`` defaults to the CPU with 4 intra-op threads (tiny models are usually faster
on the M4 CPU than on MPS; see ``scripts/01_bench_device.py``).

Note: ``torch.set_num_threads`` must be called before the first parallel torch op of the process to
take reliable effect; benchmark thread counts in separate processes.
"""

from __future__ import annotations

import os
import random

import numpy as np


def seed_everything(seed: int, deterministic: bool = True) -> np.random.Generator:
    """Seed python/numpy/torch; optionally request deterministic torch kernels (warn-only)."""
    random.seed(seed)
    np.random.seed(seed % (2**32))
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    try:
        import torch

        torch.manual_seed(seed)
        if deterministic:
            torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:  # pragma: no cover - torch is part of the ml extra
        pass
    return np.random.default_rng(seed)


def select_device(name: str = "cpu", num_threads: int | None = 4):
    """Return a ``torch.device``; for ``cpu`` set the intra-op thread count (default 4).

    ``mps`` falls back to ``cpu`` with a warning if unavailable.
    """
    import torch

    if num_threads is not None and num_threads > 0:
        torch.set_num_threads(int(num_threads))
    if name == "mps":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        import warnings

        warnings.warn("MPS not available, using CPU")
        return torch.device("cpu")
    if name == "cuda":                                  # gpu-runs branch: the RTX PC (no CPU fallback: fail loudly)
        if not torch.cuda.is_available():
            raise RuntimeError("device 'cuda' requested but torch.cuda.is_available() is False")
        return torch.device("cuda")
    if name != "cpu":
        raise ValueError(f"unsupported device {name!r} (cpu|mps|cuda)")
    return torch.device("cpu")
