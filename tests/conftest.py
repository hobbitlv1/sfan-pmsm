"""Shared fixtures. Real-data tests skip cleanly when data/processed/ has not been generated yet."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from thermal.data.load import CACHE_META, CACHE_NPZ, REPO_ROOT, load_cache, load_config, resolve


@pytest.fixture(scope="session")
def cfg() -> dict:
    """Parsed configs/data.yaml."""
    return load_config()


@pytest.fixture(scope="session")
def processed_dir(cfg: dict) -> Path:
    """data/processed (may not exist)."""
    return resolve(cfg["paths"]["processed_dir"], REPO_ROOT)


@pytest.fixture(scope="session")
def real_profiles(processed_dir: Path) -> dict[int, np.ndarray]:
    """The real cached profiles, or skip."""
    if not ((processed_dir / CACHE_NPZ).exists() and (processed_dir / CACHE_META).exists()):
        pytest.skip("data/processed/profiles.npz missing -- run scripts/00_audit_data.py first")
    return load_cache(processed_dir)


@pytest.fixture()
def processed_ready(processed_dir: Path) -> Path:
    """data/processed with the splits, or skip (for tests that only need the split and scaling files)."""
    if not (processed_dir / "splits.json").is_file():
        pytest.skip("data/processed/splits.json missing -- run scripts/00_audit_data.py first")
    return processed_dir


@pytest.fixture()
def rng() -> np.random.Generator:
    """Deterministic generator."""
    return np.random.default_rng(0)


def pytest_terminal_summary(terminalreporter) -> None:
    """The golden comparison mode used (bit-exact on the recording platform, else a tolerance: tests/_golden.py)."""
    import sys

    g = sys.modules.get("_golden")                    # imported by the golden tests only
    for line in (g.usage_lines() if g is not None else []):
        terminalreporter.write_line(line)
