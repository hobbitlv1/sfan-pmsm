"""Golden test vectors for the firmware tests: raw inputs -> expected features -> expected model outputs.

Interface only: the feature contract (derived channels, de-glitch, scaling) lives in :mod:`thermal.data.features`
and is called from here, never re-implemented. The model outputs come from the caller (e.g. a
:func:`thermal.export.verify_stateful_ort.stateful_replay` of the exported cell, or the PyTorch model).

Files written by :func:`write_test_vectors` for a stem ``<dir>/<name>``:

* ``<name>.npz`` -- every vector as float32 ``[T, C]`` (or ``[T]``) plus ``names__<key>`` string arrays with the
  channel names;
* ``<name>.h``   -- the same vectors as C arrays through :mod:`thermal.export.c_header` (``<P>_<KEY>``,
  row-major, ``_DIM0`` = T steps, ``_DIM1`` = channels) with ``<P>_N_STEPS`` and a fingerprint.

Keep T small for the ``.h`` (a few hundred steps: every float costs ~16 bytes of source); the ``.npz`` can hold
whole profiles.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from thermal.data.features import (
    PHI_NAMES,
    RAW_INPUT_NAMES,
    ScalingStats,
    deglitch_profile,
    feature_matrix,
    scale,
)
from thermal.data.load import COLUMNS
from thermal.export.c_header import write_constants_header


@dataclass
class TestVectorFiles:
    """Paths written by :func:`write_test_vectors`."""

    __test__ = False  # not a pytest test class

    npz: Path
    header: Path


def feature_vectors(raw: np.ndarray, stats: ScalingStats, *, names: Sequence[str] = PHI_NAMES,
                    columns: Sequence[str] = COLUMNS, deglitch_mode: str = "none",
                    dtype: type = np.float64) -> dict[str, np.ndarray]:
    """Expected feature-pipeline stages of one profile array ``raw`` [T, C] (columns ``columns``).

    Returns ``raw`` (the ``RAW_INPUT_NAMES`` columns as the M55 receives them), ``raw_deglitched`` (same columns
    after ``features.deglitch_profile``; equal to ``raw`` for mode ``none``), ``features`` (unscaled
    ``features.feature_matrix`` of ``names``) and ``phi`` (``features.scale`` with ``stats``) -- all [T, .].
    """
    col = [list(columns).index(c) for c in RAW_INPUT_NAMES]
    dg = deglitch_profile(np.asarray(raw), deglitch_mode, columns=columns)
    feats = feature_matrix(dg, names, columns, stats.omega0_rpm, dtype)
    return {
        "raw": np.asarray(raw)[:, col],
        "raw_deglitched": dg[:, col],
        "features": feats,
        "phi": scale(feats, stats, names),
    }


def golden_chain(raw: np.ndarray, stats: ScalingStats, model_outputs: Mapping[str, np.ndarray] | None = None, *,
                 names: Sequence[str] = PHI_NAMES, columns: Sequence[str] = COLUMNS,
                 deglitch_mode: str = "none") -> dict[str, np.ndarray]:
    """:func:`feature_vectors` plus the caller's model outputs ``{name: [T, ...]}`` (keys prefixed ``out_``);
    checks that every output has T rows."""
    vec = feature_vectors(raw, stats, names=names, columns=columns, deglitch_mode=deglitch_mode)
    T = vec["phi"].shape[0]
    for k, v in (model_outputs or {}).items():
        if np.shape(v)[0] != T:
            raise ValueError(f"model output {k!r} has {np.shape(v)[0]} steps, features have {T}")
        vec[f"out_{k}"] = np.asarray(v)
    return vec


def write_test_vectors(stem: str | Path, vectors: Mapping[str, np.ndarray], prefix: str, *,
                       channel_names: Mapping[str, Sequence[str]] | None = None, description: str = "",
                       write_header: bool = True) -> TestVectorFiles:
    """Write ``<stem>.npz`` (+ ``<stem>.h``) from ``{key: [T, ...]}`` vectors (all with the same T).

    ``channel_names``: optional ``{key: names}`` stored as ``names__<key>`` in the npz and in the header comments.
    """
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    arrs = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in vectors.items()}
    steps = {k: v.shape[0] for k, v in arrs.items()}
    if len(set(steps.values())) != 1:
        raise ValueError(f"vectors with different step counts: {steps}")
    T = next(iter(steps.values()))
    names = {k: list(v) for k, v in (channel_names or {}).items()}
    npz = stem.with_suffix(".npz")
    np.savez(npz, **arrs, **{f"names__{k}": np.array(v) for k, v in names.items()})
    header = stem.with_suffix(".h")
    if write_header:
        consts: dict[str, object] = {"n_steps": int(T)}
        consts.update(arrs)
        comments = {k: "channels: " + ", ".join(v) for k, v in names.items()}
        write_constants_header(consts, header, prefix, description=description or f"test vectors, {T} steps",
                               comments=comments)
    return TestVectorFiles(npz, header)
