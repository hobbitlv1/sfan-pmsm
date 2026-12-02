"""Load ``measures_v2.csv`` once into per-profile contiguous float32 arrays and cache them.

The CSV is untrusted data: it is only parsed by ``pandas.read_csv`` with explicit numeric dtypes, never
evaluated. Each ``profile_id`` must occupy exactly one contiguous block of rows (file order is NOT
sorted by id: 17, 5, 12, ...); rows inside a block are in time order at Ts = 0.5 s.

Cache layout (``data/processed/``)::

    profiles.npz   uncompressed; one array per profile, key ``p{id:03d}``, shape [T, C], float32,
                   columns in the fixed order ``COLUMNS``
    columns.json   {"cache_version", "columns", "profile_ids", "n_rows", "source": {path, size,
                   mtime_ns, sha256}}

The cache is considered stale when the CSV size or mtime differ from ``columns.json`` (cheap check, so
that loading from cache stays well below 2 s); the sha256 is recorded once at build time for provenance.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import yaml

REPO_ROOT: Path = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG: Path = REPO_ROOT / "configs" / "data.yaml"

#: Fixed column order of every cached per-profile array (contract with features / C code).
COLUMNS: tuple[str, ...] = (
    "u_d", "u_q", "i_d", "i_q", "motor_speed", "coolant", "ambient", "torque",
    "pm", "stator_winding", "stator_tooth", "stator_yoke",
)
INPUT_COLUMNS: tuple[str, ...] = ("u_d", "u_q", "i_d", "i_q", "motor_speed", "coolant", "ambient")
TARGET_COLUMNS: tuple[str, ...] = ("pm", "stator_winding", "stator_tooth", "stator_yoke")
PROFILE_KEY: str = "profile_id"
CACHE_VERSION: int = 1
CACHE_NPZ: str = "profiles.npz"
CACHE_META: str = "columns.json"

Profiles = dict[int, np.ndarray]


class StaleCacheError(RuntimeError):
    """Raised when the cache does not match the source CSV or the expected column order."""


def load_config(path: Path | str = DEFAULT_CONFIG) -> dict[str, Any]:
    """Read a YAML config (``configs/data.yaml`` by default) with ``yaml.safe_load``."""
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def resolve(path: Path | str, root: Path = REPO_ROOT) -> Path:
    """Return ``path`` as an absolute path, interpreting relative paths against the repo root."""
    p = Path(path)
    return p if p.is_absolute() else root / p


def profile_key(pid: int) -> str:
    """npz key of profile ``pid`` (``p017``)."""
    return f"p{int(pid):03d}"


def column_index(name: str, columns: tuple[str, ...] = COLUMNS) -> int:
    """Index of column ``name`` in the cached arrays."""
    return columns.index(name)


def read_csv_profiles(csv_path: Path | str, columns: tuple[str, ...] = COLUMNS) -> Profiles:
    """Parse the CSV into ``{profile_id: float32 array [T, len(columns)]}``, ids sorted ascending.

    Raises ``ValueError`` if a column is missing, a value is non-finite, or a profile id appears in
    more than one contiguous block of rows.
    """
    usecols = list(columns) + [PROFILE_KEY]
    dtypes = {c: "float64" for c in columns} | {PROFILE_KEY: "int64"}
    df = pd.read_csv(csv_path, usecols=usecols, dtype=dtypes)
    pid = df[PROFILE_KEY].to_numpy()
    values = df[list(columns)].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("non-finite values in the CSV")
    starts = np.r_[0, np.flatnonzero(np.diff(pid) != 0) + 1]
    ends = np.r_[starts[1:], len(pid)]
    ids = pid[starts]
    if len(np.unique(ids)) != len(ids):
        raise ValueError("a profile_id occurs in more than one contiguous block of rows")
    order = np.argsort(ids, kind="stable")
    return {
        int(ids[i]): np.ascontiguousarray(values[starts[i]:ends[i]].astype(np.float32))
        for i in order
    }


def source_fingerprint(csv_path: Path | str, with_hash: bool = False) -> dict[str, Any]:
    """Size and mtime of the CSV (+ sha256 if ``with_hash``) used to detect a stale cache."""
    p = Path(csv_path)
    st = p.stat()
    fp: dict[str, Any] = {"path": p.name, "size": st.st_size, "mtime_ns": st.st_mtime_ns}
    if with_hash:
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 22), b""):
                h.update(block)
        fp["sha256"] = h.hexdigest()
    return fp


def save_cache(
    profiles: Mapping[int, np.ndarray],
    processed_dir: Path | str,
    source: Mapping[str, Any],
    columns: tuple[str, ...] = COLUMNS,
) -> None:
    """Write ``profiles.npz`` (uncompressed) and ``columns.json`` into ``processed_dir``."""
    out = Path(processed_dir)
    out.mkdir(parents=True, exist_ok=True)
    ids = sorted(int(k) for k in profiles)
    for pid in ids:
        arr = profiles[pid]
        if arr.dtype != np.float32 or arr.ndim != 2 or arr.shape[1] != len(columns):
            raise ValueError(f"profile {pid}: expected float32 [T, {len(columns)}], got {arr.dtype} {arr.shape}")
    np.savez(out / CACHE_NPZ, **{profile_key(pid): profiles[pid] for pid in ids})
    meta = {
        "cache_version": CACHE_VERSION,
        "columns": list(columns),
        "profile_ids": ids,
        "n_rows": {str(pid): int(profiles[pid].shape[0]) for pid in ids},
        "dtype": "float32",
        "source": dict(source),
    }
    (out / CACHE_META).write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")


def read_cache_meta(processed_dir: Path | str) -> dict[str, Any]:
    """Return the parsed ``columns.json``."""
    return json.loads((Path(processed_dir) / CACHE_META).read_text(encoding="utf-8"))


def load_cache(
    processed_dir: Path | str,
    csv_path: Path | str | None = None,
    columns: tuple[str, ...] = COLUMNS,
) -> Profiles:
    """Load the cache. If ``csv_path`` is given, raise ``StaleCacheError`` when size/mtime differ."""
    d = Path(processed_dir)
    meta = read_cache_meta(d)
    if meta.get("cache_version") != CACHE_VERSION or tuple(meta["columns"]) != tuple(columns):
        raise StaleCacheError("cache version or column order differs from the code")
    if csv_path is not None:
        cur = source_fingerprint(csv_path)
        src = meta["source"]
        if (cur["size"], cur["mtime_ns"]) != (src["size"], src["mtime_ns"]):
            raise StaleCacheError("source CSV changed since the cache was built")
    with np.load(d / CACHE_NPZ, allow_pickle=False) as z:
        profiles = {int(pid): z[profile_key(pid)] for pid in meta["profile_ids"]}
    for pid, arr in profiles.items():
        if arr.shape != (meta["n_rows"][str(pid)], len(columns)):
            raise StaleCacheError(f"profile {pid}: shape {arr.shape} does not match columns.json")
    return profiles


def build_cache(csv_path: Path | str, processed_dir: Path | str) -> Profiles:
    """Parse the CSV and write the cache; returns the profiles."""
    profiles = read_csv_profiles(csv_path)
    save_cache(profiles, processed_dir, source_fingerprint(csv_path, with_hash=True))
    return profiles


def load_profiles(
    csv_path: Path | str | None = None,
    processed_dir: Path | str | None = None,
    rebuild: bool = False,
) -> Profiles:
    """Return ``{profile_id: float32 [T, C]}``, from the cache when valid, else (re)building it.

    Defaults come from ``configs/data.yaml``.
    """
    cfg = load_config() if csv_path is None or processed_dir is None else None
    csv = resolve(csv_path if csv_path is not None else cfg["paths"]["raw_csv"])
    out = resolve(processed_dir if processed_dir is not None else cfg["paths"]["processed_dir"])
    if not rebuild and (out / CACHE_NPZ).exists() and (out / CACHE_META).exists():
        try:
            return load_cache(out, csv if csv.exists() else None)
        except StaleCacheError:
            pass
    return build_cache(csv, out)


def profile_hours(profiles: Mapping[int, np.ndarray], ts_s: float = 0.5) -> dict[int, float]:
    """Duration of every profile in hours (rows * Ts / 3600)."""
    return {pid: arr.shape[0] * ts_s / 3600.0 for pid, arr in profiles.items()}
