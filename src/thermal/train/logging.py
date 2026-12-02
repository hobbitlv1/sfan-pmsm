"""Run artefact convention (every step-1+ run writes the same files).

Layout of one run folder ``reports/runs/<run_name>/`` (git-ignored)::

    config.yaml      everything needed to reproduce the run (model, data, train settings, command)
    metrics.json     run metadata + aggregate metrics per split and target (see thermal.eval.evaluate)
    per_profile.csv  one row per (split, profile_id, target) with every metric of thermal.eval.metrics
    preds.npz        y and yhat per evaluated profile: keys "<split>/p016/y", "<split>/p016/yhat"
                     ([T, n_targets] float32, K) and "targets" (target names)
    log.csv          training log, one row per epoch / evaluation (closed-form models: one row)
    best.pt          optional: best weights (state_dict) of trained models
    done.json        trainer runs: written last; ``{"status": "failed", ...}`` when the run aborted on a numerical
                     failure (``run_complete`` is the completeness test, not the bare existence of the file)

Note: this module shadows nothing -- ``import logging`` inside the package still resolves to the
standard library because the package uses absolute imports.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import yaml

from thermal.data.load import REPO_ROOT

RUNS_DIR: Path = REPO_ROOT / "reports" / "runs"
FILES: tuple[str, ...] = ("config.yaml", "metrics.json", "per_profile.csv", "preds.npz", "log.csv")
#: Validity columns of the per-profile rows (``thermal.eval.metrics.STATUS_KEYS``): always the last CSV columns, so a
#: later row that introduces an optional metric (e.g. the pm peak keys) never moves them in front of it.
STATUS_COLUMNS: tuple[str, ...] = ("status", "n_invalid_target", "n_invalid_pred")


def csv_fields(rows: Iterable[Mapping[str, Any]]) -> list[str]:
    """Union of the row keys in first-seen order, with the ``STATUS_COLUMNS`` moved to the end."""
    fields: list[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    return [k for k in fields if k not in STATUS_COLUMNS] + [k for k in STATUS_COLUMNS if k in fields]


_WARNED_FAILED: set[str] = set()


def run_status(run_dir: Path | str) -> str:
    """``"done"`` (a done.json without ``status: failed``), ``"failed"`` (done.json records a failed run, or cannot
    be parsed) or ``"missing"`` (no done.json)."""
    p = Path(run_dir) / "done.json"
    if not p.exists():
        return "missing"
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except ValueError:
        return "failed"
    return "failed" if isinstance(doc, Mapping) and doc.get("status") == "failed" else "done"


def warn_failed_run(run_dir: Path | str) -> None:
    """Print (stderr, once per run folder and process) that a failed run is skipped, with its recorded error."""
    key = str(Path(run_dir).resolve())
    if key in _WARNED_FAILED:
        return
    _WARNED_FAILED.add(key)
    err = ""
    try:
        doc = json.loads((Path(run_dir) / "done.json").read_text(encoding="utf-8"))
        err = f" ({doc.get('phase', '?')}: {doc.get('error', '')})" if isinstance(doc, Mapping) else ""
    except (OSError, ValueError):
        pass
    print(f"warning: skipping failed run {Path(run_dir).name}: done.json records status 'failed'{err}",
          file=sys.stderr, flush=True)


def run_complete(run_dir: Path | str, warn: bool = False) -> bool:
    """True when ``run_dir`` holds a ``done.json`` that does not record a failed run (``status: failed``); ``warn``:
    a failed run is reported by ``warn_failed_run`` (scripts skip it, never treat it as finished)."""
    st = run_status(run_dir)
    if st == "failed" and warn:
        warn_failed_run(run_dir)
    return st == "done"


def run_failed(run_dir: Path | str, warn: bool = False) -> bool:
    """True when ``run_dir``'s done.json records a failed run (``warn``: ``warn_failed_run``)."""
    st = run_status(run_dir)
    if st == "failed" and warn:
        warn_failed_run(run_dir)
    return st == "failed"


def _jsonable(x: Any) -> Any:
    """Convert numpy scalars/arrays and NaN to JSON-friendly values (NaN -> null)."""
    if isinstance(x, Mapping):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        v = float(x)
        return None if not math.isfinite(v) else v
    return x


class RunDir:
    """Writer for one run folder (created on construction; files overwritten on rewrite)."""

    def __init__(self, name: str, root: Path | str = RUNS_DIR) -> None:
        self.name = name
        self.path = Path(root) / name
        self.path.mkdir(parents=True, exist_ok=True)
        self._log_fields: list[str] | None = None

    def file(self, fname: str) -> Path:
        """Absolute path of a file inside the run folder."""
        return self.path / fname

    def write_config(self, cfg: Mapping[str, Any]) -> None:
        """Write ``config.yaml`` (plain YAML, sorted keys off to keep the given order)."""
        with open(self.file("config.yaml"), "w", encoding="utf-8") as fh:
            yaml.safe_dump(_jsonable(cfg), fh, sort_keys=False)

    def write_metrics(self, metrics: Mapping[str, Any]) -> None:
        """Write ``metrics.json`` (NaN -> null)."""
        self.file("metrics.json").write_text(json.dumps(_jsonable(metrics), indent=1) + "\n", encoding="utf-8")

    def write_per_profile(self, rows: Sequence[Mapping[str, Any]]) -> None:
        """Write ``per_profile.csv`` (union of keys, first-seen order; the status columns last)."""
        fields = csv_fields(rows)
        with open(self.file("per_profile.csv"), "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in fields})

    def write_preds(self, preds: Mapping[str, np.ndarray], targets: Sequence[str]) -> None:
        """Write ``preds.npz`` with keys ``<split>/pNNN/y`` and ``.../yhat`` (float32)."""
        arrays = {k: np.asarray(v, dtype=np.float32) for k, v in preds.items()}
        arrays["targets"] = np.array(list(targets))
        np.savez_compressed(self.file("preds.npz"), **arrays)

    def log(self, row: Mapping[str, Any]) -> None:
        """Append one row to ``log.csv`` (header from the first row; later rows may not add keys)."""
        path = self.file("log.csv")
        if self._log_fields is None:
            self._log_fields = list(row.keys())
            with open(path, "w", newline="", encoding="utf-8") as fh:
                csv.DictWriter(fh, fieldnames=self._log_fields).writeheader()
        with open(path, "a", newline="", encoding="utf-8") as fh:
            csv.DictWriter(fh, fieldnames=self._log_fields, extrasaction="ignore").writerow(
                {k: _fmt(row.get(k, "")) for k in self._log_fields}
            )


def _fmt(v: Any) -> Any:
    if isinstance(v, (float, np.floating)):
        return f"{float(v):.6g}"
    return v


def read_log(path: Path | str) -> list[dict[str, str]]:
    """Read a ``log.csv`` as a list of string dicts."""
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def load_preds(path: Path | str) -> tuple[dict[str, np.ndarray], list[str]]:
    """Inverse of ``RunDir.write_preds``: ({key: array}, targets)."""
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files if k != "targets"}
        targets = [str(t) for t in z["targets"]]
    return d, targets


def run_name(parts: Iterable[Any]) -> str:
    """Join non-empty name parts with ``__`` (e.g. ``ridge_foster__hammerstein__C__dg-none__s0``)."""
    return "__".join(str(p) for p in parts if p not in (None, ""))
