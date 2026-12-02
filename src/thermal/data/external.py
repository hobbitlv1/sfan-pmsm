"""Step 12: the two public transfer datasets (``docs/NEW_DATASETS_analysis.md``) as cached profiles.

Registry ``DATASETS`` (``DatasetSpec``) -- per dataset: raw / processed directories, the cached column order, the phi
channels and their fixed physical scale constants (the specification analogue), the sample time (1 s), the output sets, the
boundary columns, the de-glitch spec, the augmentation columns, and the citation:

* ``rwth`` -- RWTH Aachen 48 V dual three-phase PMSM drive cycles (Ramones et al., Energy Conversion and Management: X
  27 (2025) 101140; Zenodo 10.5281/zenodo.15599966, CC BY 4.0). 38 cycles, ids = file numbers 1..38.
* ``hust`` -- HUST 48-slot 8-pole IPMSM with 13 temperature nodes (Liu et al., IEEE TPEL 39(9) 2024, doi
  10.1109/TPEL.2024.3409388; github.com/Zirui24/lptn_informed_LSTM, MIT). 16 sessions, ids 0..15.

``prepare(name)`` reads the CSVs (untrusted data: ``pandas.read_csv`` with explicit numeric dtypes only, nothing in
the folders is executed) and writes, in the layout of the measures_v2 cache (``thermal.data.load``)::

    data/processed/<name>/profiles.npz     one float32 array [T, C] per profile, key p{id:03d}, columns = spec.columns
                          columns.json     cache_version, columns, profile_ids, n_rows, source (file sizes + sha256)
                          splits.json      folds in the measures_v2 schema (train / val / hpo / test, cv_groups [])
                          stats_physical.json   ScalingStats of the phi channels from the physical limits
                          meta.json        per-profile facts (native dt, resampled flag, setpoint, start offset, ...)
                          fingerprint.json content hashes of every array + splits.json (rebuilds must match)
                          lptn3_shipped.npz (hust only) the paper's third-order LPTN estimates per session

Contracts (both datasets; module constants below):

* **Sample time** Ts = 1 s. RWTH files 001-009 (median interval 0.98 s, logger jitter 0.55-1.26 s) and 012 (10 s)
  are linearly interpolated onto the grid t0, t0 + 1, ..., t0 + floor(t_end - t0) (every column; ``meta.json``:
  ``resampled`` / ``native_dt``); every other file is logged at 1.0001 s (a 0.01 % clock offset, <= 1.03 s of drift
  over a file) with a shortened last interval (0.55-0.9 s) and is kept row for row (Ts := 1 s; native = median
  interval within 1e-3 s of 1 s and no interval above 1.5 s). HUST is 1 s by construction (no time column; the paper
  integrates its LPTN with Ts = 1 s).
* **RWTH columns** i, motor_speed, torque, coolant, ambient := coolant (no ambient sensor: the boundary temperature
  T_b = T_c + sigma(eta)(T_a - T_c) then equals T_c and eta is inert), rotor, stator. Outputs (``rwth``): rotor,
  stator. phi (7 channels, max-abs scaled by fixed physical limits)::

      i~ = i / 600 A,  n~ = n / 6500 rpm (signed),  i_s2 = i~^2 (the anchored copper channel),  n2 = n~^2,
      n_abs_i = |n~| i~,  i2_n = i~^2 |n~|,  T~_c = T_c / 120 degC

  Torque is cached but never a phi channel (bench signal). Version S1 appends the measured stator
  (end-winding) temperature, slew-limited, / 180 degC (``sensor_channels``). ``DatasetSpec.phi_kind`` selects this
  computation (``scalar``: ``RWTH_PHI`` from (i, n, T_c), scaled by ``scalar_phi_scale``) or ``features.feature_matrix``
  (``dq``, the 14-channel ``PHI_NAMES``); a dataset that logs a current magnitude instead of the d/q pair
  reuses the ``scalar`` computation with its own limits.
* **HUST columns** u_d = Ud, u_q = Uq, i_d = IdFbk, i_q = IqFbk, i_d_ref = IdRef, i_q_ref = IqRef, motor_speed = speed,
  torque = Torque, coolant = water_outlet, ambient, p_el_pi = Pele_PI, p_el_pa = Pele_PA, the 13 temperature nodes
  and three means: active_wind = mean(activewind_1, activewind_2), endwind = mean(endwind_1, endwind_2), stator =
  mean(slotbottom, outer_yoke) (the paper's definitions; ``active_wind`` / ``stator`` equal temperature.csv's columns).
  phi = the 14-channel ``features.PHI_NAMES`` from (u_d, u_q, i_d, i_q, n, T_c, T_a) via ``features.feature_matrix``.
  Physical limits (all above the observed maxima): U = 180 V (|u_d| reaches 161 V, u_s 176 V; one isolated 508-V
  sample of u_d in id_4 row 1013 is saturated, below), I_dq = 360 A (343 A), I_s = 400 A (397 A), N = 4,500 rpm
  (4,037), T_c = 40 degC (26.7), T_a = 40 degC (27.9); derived channels as products (``features.physical_limit_for``).
  Output sets ``hust4`` = (rotor, active_wind, slotside, outer_yoke) -- the analogue of (pm, winding, tooth, yoke) --
  and ``hust10`` = (rotor, bearing, active_wind, endwind, slotside, slotopen, slotbottom, outer_yoke, endcap, stator)
  = the paper's 10 outputs with the rotor moved to row 0 (the margin row / "pm" conventions attach to row 0).
* **Input saturation** (C contract): before the features, every raw phi source is clipped to +-its physical limit
  (u_d, u_q at +-U, i_d / i_q at +-I_dq, i at +-I, n at +-N, T_c / T_a at +-T_max) and the HUST voltage and current
  vectors are scaled down to |u| <= U and |i| <= I_s (so that every derived channel stays inside its product limit).
  It changes exactly one sample of either dataset (HUST id_4 row 1013, (u_d, u_q) = (-508.4, 62.9) V -> (-178.6,
  22.1) V, |u| = 180 V; neighbours u_d = -107 / -133 V); ``meta.json`` counts it.
* **De-glitch** of coolant and ambient: slew limiter 2 K per 1-s step (= the 1 K per 0.5-s contract).
* **Augmentation** (training only, ``augment_raw``): Gaussian noise of ``noise_frac`` x the physical limit on the
  electrical inputs (RWTH: i; HUST: u_d, u_q, i_d, i_q) and one joint shift of every temperature column.

Folds (``splits.json``; the measures_v2 schema, so ``thermal.data.splits.load_splits`` validates them): role ``hpo``
here means **held out of training and of every selection, evaluated as an extra split** (RWTH cv folds: the paper's
test cycles 32, 34; HUST ``released``: session 14; HUST cv folds: 6, 15). The rules are in ``SPLIT_RULES`` and in
``splits.json`` itself.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from thermal.data.features import (
    PHI_NAMES,
    ScalingStats,
    deglitch_profile,
    feature_matrix,
    physical_limit_for,
    slew_limit,
)
from thermal.data.load import REPO_ROOT, load_cache, profile_key, save_cache
from thermal.data.splits import Fold, load_splits, validate_fold

TS_S: float = 1.0
SLEW_K_PER_STEP: float = 2.0            # 1 K per 0.5 s at Ts = 1 s
SENSOR_SCALE_C: float = 180.0
START_THRESHOLD_K: float = 5.0
LABEL_OK: str = "label_ok"               # optional cached label validity (1 valid / 0 masked)
#: Optional cached input validity (1 scored / 0 an electrical input held at a stale value, or the recovery window
#: after it; only beside ``LABEL_OK``): ``scoring_valid``.
INPUT_OK: str = "input_ok"
#: Suffix of the optional cached freshness column of a sensor (``<sensor>_ok``: 1 fresh / 0 invalid):
#: the S1 input holds its last fresh value through invalid frames.
SENSOR_OK_SUFFIX: str = "_ok"
#: Which frames supply the training signal with a ``LABEL_OK`` column (``DatasetSpec.loss_frames``): all = every
#: frame (the registered default; the loss of every run before mask mode) | valid = the label_ok frames.
LOSS_FRAMES: tuple[str, ...] = ("valid", "all")
OMEGA0_RPM: float = 300.0
MEASURES_V2: str = "measures_v2"


# ----------------------------------------------------------------------------------------------
# registry
# ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class DatasetSpec:
    """Everything dataset-specific of a step-12 dataset (module docstring)."""

    name: str
    raw_dir: str
    processed_dir: str
    columns: tuple[str, ...]
    phi_names: tuple[str, ...]
    sched_names: tuple[str, ...]
    output_sets: dict[str, tuple[str, ...]]
    phi_scale: dict[str, float]               # physical scale constant of every phi channel
    clip_limits: dict[str, float]             # input saturation of the raw phi sources (+- limit)
    vector_limits: dict[tuple[str, str], float]  # magnitude saturation of (d, q) vectors (HUST u, i)
    noise_limits: dict[str, float]            # augmentation noise sd = noise_frac x limit
    temperature_columns: tuple[str, ...]      # shifted jointly by the augmentation
    sensor_columns: tuple[str, ...]           # columns allowed as S1 sensor phi channels
    ts_s: float = TS_S
    boundary: tuple[str, str] = ("coolant", "ambient")
    deglitch_mode: str = "slew"
    deglitch_max_step_k: float = SLEW_K_PER_STEP
    phi_kind: str = "dq"                      # dq: features.feature_matrix (PHI_NAMES) | scalar: RWTH_PHI from (i, n, T_c)
                                              # | scalar_torque: RWTH_PHI + TORQUE_PHI (the drive's torque as an input)
    citation: str = ""
    notes: dict[str, str] = field(default_factory=dict)
    loss_frames: str = "all"                  # with a LABEL_OK column: the frames of the training signal (LOSS_FRAMES;
                                              # all = the default; a training switch, never part of the cache)

    def __post_init__(self) -> None:
        if self.phi_kind not in ("dq", "scalar", "scalar_torque"):
            raise ValueError(f"phi_kind must be 'dq', 'scalar' or 'scalar_torque', got {self.phi_kind!r}")
        if self.loss_frames not in LOSS_FRAMES:
            raise ValueError(f"loss_frames must be one of {LOSS_FRAMES}, got {self.loss_frames!r}")

    @property
    def raw_path(self) -> Path:
        return REPO_ROOT / self.raw_dir

    @property
    def processed_path(self) -> Path:
        return REPO_ROOT / self.processed_dir

    def col(self, name: str) -> int:
        """Index of a cached column."""
        return self.columns.index(name)

    def outputs(self, output_set: str | None = None) -> tuple[str, ...]:
        """Output names of a set (default: the first registered set)."""
        if output_set is None:
            return next(iter(self.output_sets.values()))
        return self.output_sets[output_set]


RWTH_COLUMNS: tuple[str, ...] = ("i", "motor_speed", "torque", "coolant", "ambient", "rotor", "stator")
RWTH_PHI: tuple[str, ...] = ("i", "motor_speed", "i_s2", "n2", "n_abs_i", "i2_n", "coolant")
#: Added to RWTH_PHI by ``phi_kind: scalar_torque``: the drive's torque T~ = torque / torque_nm.
TORQUE_PHI: tuple[str, ...] = ("torque", "torque2", "n_abs_torque")
RWTH_LIMITS: dict[str, float] = {"i_a": 600.0, "n_rpm": 6500.0, "coolant_c": 120.0}

HUST_TEMPS_RAW: tuple[str, ...] = ("bearing", "rotor", "endwind_1", "endwind_2", "slotside", "slotopen",
                                    "activewind_1", "slotbottom", "activewind_2", "outer_yoke", "endcap")
HUST_COLUMNS: tuple[str, ...] = (
    "u_d", "u_q", "i_d", "i_q", "i_d_ref", "i_q_ref", "motor_speed", "torque", "coolant", "ambient", "p_el_pi",
    "p_el_pa",
) + HUST_TEMPS_RAW + ("active_wind", "endwind", "stator")
HUST_LIMITS: dict[str, float] = {"u_v": 180.0, "i_dq_a": 360.0, "i_s_a": 400.0, "n_rpm": 4500.0,
                                 "coolant_c": 40.0, "ambient_c": 40.0}
HUST4: tuple[str, ...] = ("rotor", "active_wind", "slotside", "outer_yoke")
HUST10: tuple[str, ...] = ("rotor", "bearing", "active_wind", "endwind", "slotside", "slotopen", "slotbottom",
                           "outer_yoke", "endcap", "stator")
#: The paper's output order (Table V / Fig. 10), for tables.
HUST10_PAPER_ORDER: tuple[str, ...] = ("bearing", "rotor", "active_wind", "endwind", "slotside", "slotopen",
                                       "slotbottom", "outer_yoke", "endcap", "stator")


def scalar_phi_scale(limits: Mapping[str, float]) -> dict[str, float]:
    """Physical scale of every ``RWTH_PHI`` channel from the limits ``i_a``, ``n_rpm``, ``coolant_c`` (products for
    the derived channels): the RWTH constants with ``RWTH_LIMITS``, another scalar-current dataset's with its own."""
    I, N, Tc = float(limits["i_a"]), float(limits["n_rpm"]), float(limits["coolant_c"])
    out = {"i": I, "motor_speed": N, "i_s2": I * I, "n2": N * N, "n_abs_i": N * I, "i2_n": I * I * N, "coolant": Tc}
    if limits.get("torque_nm") is not None:                   # phi_kind scalar_torque
        T = float(limits["torque_nm"])
        out.update({"torque": T, "torque2": T * T, "n_abs_torque": N * T})
    return out


def _rwth_scale() -> dict[str, float]:
    return scalar_phi_scale(RWTH_LIMITS)


def _hust_scale() -> dict[str, float]:
    return {n: physical_limit_for(n, HUST_LIMITS, OMEGA0_RPM) for n in PHI_NAMES}


DATASETS: dict[str, DatasetSpec] = {
    "rwth": DatasetSpec(
        name="rwth",
        raw_dir="data/raw/ramones2025_drivecycles",
        processed_dir="data/processed/rwth",
        columns=RWTH_COLUMNS,
        phi_names=RWTH_PHI,
        sched_names=("motor_speed", "n2", "coolant"),
        output_sets={"rwth": ("rotor", "stator")},
        phi_scale=_rwth_scale(),
        clip_limits={"i": RWTH_LIMITS["i_a"], "motor_speed": RWTH_LIMITS["n_rpm"], "coolant": RWTH_LIMITS["coolant_c"],
                     "ambient": RWTH_LIMITS["coolant_c"]},
        vector_limits={},
        noise_limits={"i": RWTH_LIMITS["i_a"]},
        temperature_columns=("coolant", "ambient", "rotor", "stator"),
        sensor_columns=("stator",),
        phi_kind="scalar",
        citation=("A. I. Ramones, B. Shi, M. Engels, M. Eisenbarth, J. Andert, Energy Conversion and Management: X 27 "
                  "(2025) 101140, doi 10.1016/j.ecmx.2025.101140; data: Zenodo doi 10.5281/zenodo.15599966 (CC BY 4.0)"),
        notes={"ambient": "no ambient sensor: ambient := coolant", "torque": "cached, never a phi channel"},
    ),
    "hust": DatasetSpec(
        name="hust",
        raw_dir="data/raw/liu2024_lptn_lstm",
        processed_dir="data/processed/hust",
        columns=HUST_COLUMNS,
        phi_names=PHI_NAMES,
        sched_names=("motor_speed", "n2", "coolant"),
        output_sets={"hust4": HUST4, "hust10": HUST10},
        phi_scale=_hust_scale(),
        clip_limits={"u_d": HUST_LIMITS["u_v"], "u_q": HUST_LIMITS["u_v"], "i_d": HUST_LIMITS["i_dq_a"],
                     "i_q": HUST_LIMITS["i_dq_a"], "motor_speed": HUST_LIMITS["n_rpm"],
                     "coolant": HUST_LIMITS["coolant_c"], "ambient": HUST_LIMITS["ambient_c"]},
        vector_limits={("u_d", "u_q"): HUST_LIMITS["u_v"], ("i_d", "i_q"): HUST_LIMITS["i_s_a"]},
        noise_limits={"u_d": HUST_LIMITS["u_v"], "u_q": HUST_LIMITS["u_v"], "i_d": HUST_LIMITS["i_dq_a"],
                      "i_q": HUST_LIMITS["i_dq_a"]},
        temperature_columns=("coolant", "ambient") + HUST_TEMPS_RAW + ("active_wind", "endwind", "stator"),
        sensor_columns=("active_wind", "stator", "endwind"),
        citation=("Z. Liu, W. Kong, X. Fan, Z. Li, K. Peng, R. Qu, IEEE Trans. Power Electron. 39(9):10897-10909, 2024, "
                  "doi 10.1109/TPEL.2024.3409388; data and code: github.com/Zirui24/lptn_informed_LSTM (MIT)"),
        notes={"coolant": "water_outlet", "currents": "feedback (IdFbk, IqFbk); references cached as i_d_ref, i_q_ref"},
    ),
}

#: Fold rules (written into splits.json and reports/step12_transfer.md §0).
SPLIT_RULES: dict[str, dict[str, str]] = {
    "rwth": {
        "setpoint": "coolant setpoint of a cycle = 5 degC x round(mean raw coolant / 5)",
        "paper": "test {32, 34} (the audit's best match of the paper's steady-state and dynamic validation cycles, "
                 "inferred, not named in the paper), val {25} (early stopping), train = every other cycle incl. 12, 14, 23",
        "paper-b": "post-pilot addition (reports/step12_transfer.md §0.10): test {32, 34}, val {20}, train = the other 35 "
                   "cycles including 25 (the only other 35-degC cycle; the paper's TNN trained on 36 cycles incl. 25); "
                   "`paper` stays the pre-registered primary fold",
        "cv_pool": "the 36 cycles other than {32, 34}; 32 and 34 are held out of every cv fold (role hpo = extra split)",
        "cv_test": "test-eligible = the pool minus the fragments 14, 23 and the 10-s file 12 (33 cycles); strata = "
                   "setpoints in ascending order, inside a stratum cycles sorted by duration descending (ties: id); "
                   "dealt round-robin to cv0..cv4 with one counter running across the strata",
        "cv_val": "candidates = training cycles of the fold (not test, not 32/34, not 12/14/23) with duration >= 1800 s "
                  "and |rotor(0) - coolant(0)| <= 5 K; choose the candidates whose setpoint has the fewest cycles in "
                  "the fold's test set, then the longest (ties: smallest id)",
    },
    "hust": {
        "released": "test {6, 15}, val {13}, session 14 held out (role hpo = extra split, as excluded by the released "
                    "notebook), train = the other 12 sessions",
        "cv_pool": "the 14 sessions other than {6, 15} (14 included); 6 and 15 are held out of every cv fold (hpo)",
        "cv_test": "sorted pool [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14]; fold k tests positions k and k + 7 "
                   "-> {0, 8}, {1, 9}, {2, 10}, {3, 11}, {4, 12}, {5, 13}, {7, 14}: one 25-degC (ids 0-7) and one "
                   "20-22-degC (ids 8-14) water session per fold",
        "cv_val": "13 (the released val session) unless it is a test session of the fold; then the longest training "
                  "session with mean water < 23 degC, |rotor(0) - water(0)| <= 5 K and max speed >= 3000 rpm",
    },
}


def dataset_spec(name: str) -> DatasetSpec:
    """Registry lookup with a clear error."""
    if name not in DATASETS:
        raise KeyError(f"unknown dataset {name!r}; expected one of {sorted(DATASETS)}")
    return DATASETS[name]


def output_set_of(name: str, outputs: Sequence[str]) -> str:
    """Name of the registered output set equal to ``outputs``."""
    ds = dataset_spec(name)
    for k, v in ds.output_sets.items():
        if tuple(outputs) == tuple(v):
            return k
    raise KeyError(f"{tuple(outputs)} is not a registered output set of {name}")


# ----------------------------------------------------------------------------------------------
# reading the raw CSVs (untrusted data: parsed only)
# ----------------------------------------------------------------------------------------------
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def resample_1s(t: np.ndarray, values: np.ndarray, ts: float = TS_S) -> tuple[np.ndarray, np.ndarray]:
    """Linear interpolation of ``values`` [N, C] sampled at ``t`` [N] onto t0, t0 + ts, ..., t0 + k ts <= t_end."""
    t = np.asarray(t, dtype=np.float64)
    n = int(math.floor((t[-1] - t[0]) / ts + 1e-9)) + 1
    grid = t[0] + ts * np.arange(n, dtype=np.float64)
    out = np.stack([np.interp(grid, t, values[:, c]) for c in range(values.shape[1])], axis=1)
    return grid, out


def read_rwth(raw_dir: Path | str | None = None) -> tuple[dict[int, np.ndarray], dict[str, Any]]:
    """{cycle id: float32 [T, len(RWTH_COLUMNS)]} on the 1-s grid + per-profile meta + source fingerprints."""
    import pandas as pd

    d = Path(raw_dir) if raw_dir is not None else DATASETS["rwth"].raw_path
    files = sorted(d.glob("[0-9][0-9][0-9].csv"))
    if len(files) != 38:
        raise ValueError(f"expected 38 RWTH cycle files in {d}, found {len(files)}")
    src_cols = ["time", "i", "torque", "motor_speed", "coolant", "rotor", "stator", "profile_id"]
    profiles: dict[int, np.ndarray] = {}
    meta: dict[str, Any] = {}
    sources = []
    for f in files:
        df = pd.read_csv(f, usecols=src_cols, dtype={c: "float64" for c in src_cols})
        pid = int(f.stem)
        if not (df["profile_id"].to_numpy() == pid).all():
            raise ValueError(f"{f.name}: profile_id column differs from the file number")
        vals = df[["i", "motor_speed", "torque", "coolant", "rotor", "stator"]].to_numpy(dtype=np.float64)
        if not np.isfinite(vals).all():
            raise ValueError(f"{f.name}: non-finite values")
        t = df["time"].to_numpy(dtype=np.float64)
        dt = np.diff(t)
        if (dt <= 0).any():
            raise ValueError(f"{f.name}: time not strictly increasing")
        native = bool(abs(np.median(dt) - TS_S) < 1e-3 and dt.max() < 1.5 * TS_S)
        if native:
            grid_vals = vals
        else:
            _, grid_vals = resample_1s(t, vals)
        i, n, tq, tc, rot, st = (grid_vals[:, k] for k in range(6))
        arr = np.stack([i, n, tq, tc, tc, rot, st], axis=1)          # ambient := coolant
        profiles[pid] = np.ascontiguousarray(arr.astype(np.float32))
        mean_c = float(df["coolant"].mean())
        meta[str(pid)] = {
            "file": f.name, "n_raw": int(len(df)), "n": int(arr.shape[0]), "t0_s": float(t[0]), "t_end_s": float(t[-1]),
            "native_dt_median_s": float(np.median(dt)), "native_dt_min_s": float(dt.min()), "native_dt_max_s": float(dt.max()),
            "resampled": not native, "setpoint_c": int(5 * round(mean_c / 5.0)), "coolant_mean_c": mean_c,
            "start_offset_k": float(df["rotor"].iloc[0] - df["coolant"].iloc[0]),
            "rotor_max_c": float(df["rotor"].max()), "speed_max_rpm": float(df["motor_speed"].abs().max()),
            "fragment": bool(arr.shape[0] < 600), "ten_second_file": bool(np.median(dt) > 5.0),
        }
        sources.append({"path": f.name, "size": f.stat().st_size, "sha256": _sha256(f)})
    return profiles, {"profiles": meta, "sources": sources}


def read_hust(raw_dir: Path | str | None = None) -> tuple[dict[int, np.ndarray], dict[str, Any], dict[int, np.ndarray]]:
    """{session id: float32 [T, len(HUST_COLUMNS)]}, meta, and {id: float64 [T, 3]} shipped LPTN estimates
    (rotor_est, active_wind_est, stator_est) read from temperature.csv (checked against the id files)."""
    import pandas as pd

    d = Path(raw_dir) if raw_dir is not None else DATASETS["hust"].raw_path
    src_map = {"u_d": "Ud", "u_q": "Uq", "i_d": "IdFbk", "i_q": "IqFbk", "i_d_ref": "IdRef", "i_q_ref": "IqRef",
               "motor_speed": "speed", "torque": "Torque", "coolant": "water_outlet", "ambient": "ambient",
               "p_el_pi": "Pele_PI", "p_el_pa": "Pele_PA", **{c: c for c in HUST_TEMPS_RAW}}
    src_cols = sorted(set(src_map.values()))
    profiles: dict[int, np.ndarray] = {}
    meta: dict[str, Any] = {}
    sources = []
    frames = []
    for pid in range(16):
        f = d / f"id_{pid}.csv"
        df = pd.read_csv(f, usecols=src_cols, dtype={c: "float64" for c in src_cols})
        cols = {k: df[v].to_numpy(dtype=np.float64) for k, v in src_map.items()}
        cols["active_wind"] = 0.5 * (cols["activewind_1"] + cols["activewind_2"])
        cols["endwind"] = 0.5 * (cols["endwind_1"] + cols["endwind_2"])
        cols["stator"] = 0.5 * (cols["slotbottom"] + cols["outer_yoke"])
        arr = np.stack([cols[c] for c in HUST_COLUMNS], axis=1)
        if not np.isfinite(arr).all():
            raise ValueError(f"{f.name}: non-finite values")
        profiles[pid] = np.ascontiguousarray(arr.astype(np.float32))
        frames.append(df)
        meta[str(pid)] = {
            "file": f.name, "n": int(arr.shape[0]), "water_mean_c": float(cols["coolant"].mean()),
            "start_offset_k": float(cols["rotor"][0] - cols["coolant"][0]),
            "rotor_max_c": float(cols["rotor"].max()), "speed_max_rpm": float(np.abs(cols["motor_speed"]).max()),
            "resampled": False, "native_dt_median_s": 1.0,
        }
        sources.append({"path": f.name, "size": f.stat().st_size, "sha256": _sha256(f)})
    tpath = d / "temperature.csv"
    est_cols = ["id", "rotor", "active_wind", "stator", "rotor_est", "active_wind_est", "stator_est", "water_outlet"]
    T = pd.read_csv(tpath, usecols=est_cols, dtype={c: "float64" for c in est_cols})
    lptn: dict[int, np.ndarray] = {}
    for pid in range(16):
        g = T[T["id"] == pid]
        p = profiles[pid]
        if len(g) != p.shape[0]:
            raise ValueError(f"temperature.csv: session {pid} has {len(g)} rows, id file {p.shape[0]}")
        for a in ("rotor", "active_wind", "stator"):
            if not np.allclose(g[a].to_numpy(), p[:, HUST_COLUMNS.index(a)].astype(np.float64), atol=1e-3):
                raise ValueError(f"temperature.csv: column {a} of session {pid} differs from the id file")
        lptn[pid] = np.ascontiguousarray(g[["rotor_est", "active_wind_est", "stator_est"]].to_numpy(dtype=np.float64))
    sources.append({"path": tpath.name, "size": tpath.stat().st_size, "sha256": _sha256(tpath)})
    return profiles, {"profiles": meta, "sources": sources}, lptn


# ----------------------------------------------------------------------------------------------
# features, scaling, inputs
# ----------------------------------------------------------------------------------------------
def scaling_stats(ds: DatasetSpec) -> ScalingStats:
    """Fold-independent ``ScalingStats`` of the phi channels from the physical limits (``ds.phi_scale``)."""
    s = np.array([ds.phi_scale[n] for n in ds.phi_names], dtype=np.float64)
    return ScalingStats("physical", tuple(ds.phi_names), s, s.copy(), 1.0, OMEGA0_RPM, (), {})


def saturate(raw: np.ndarray, ds: DatasetSpec) -> np.ndarray:
    """Copy of ``raw`` (float64) with every phi source column clipped to +- its physical limit and every registered
    (d, q) vector scaled down to its magnitude limit (C-contract saturation)."""
    x = np.array(raw, dtype=np.float64, copy=True)
    for c, lim in ds.clip_limits.items():
        j = ds.col(c)
        np.clip(x[:, j], -lim, lim, out=x[:, j])
    for (a, b), lim in ds.vector_limits.items():
        ja, jb = ds.col(a), ds.col(b)
        mag = np.hypot(x[:, ja], x[:, jb])
        f = np.where(mag > lim, lim / np.maximum(mag, 1e-300), 1.0)
        x[:, ja] *= f
        x[:, jb] *= f
    return x


def clip_counts(profiles: Mapping[int, np.ndarray], ds: DatasetSpec) -> dict[str, list[list[int]]]:
    """{column or 'a|b' vector: [[pid, row], ...]} of every sample the saturation changes."""
    out: dict[str, list[list[int]]] = {}
    for c, lim in ds.clip_limits.items():
        j = ds.col(c)
        hits = [[int(p), int(r)] for p, a in sorted(profiles.items()) for r in np.flatnonzero(np.abs(a[:, j]) > lim)]
        if hits:
            out[c] = hits
    for (ca, cb), lim in ds.vector_limits.items():
        hits = [[int(p), int(r)] for p, a in sorted(profiles.items())
                for r in np.flatnonzero(np.hypot(a[:, ds.col(ca)].astype(np.float64), a[:, ds.col(cb)]) > lim)]
        if hits:
            out[f"{ca}|{cb}"] = hits
    return out


def features(raw: np.ndarray, ds: DatasetSpec) -> np.ndarray:
    """Unscaled phi [T, len(ds.phi_names)] (float64) of one (de-glitched) cached profile, after saturation."""
    x = saturate(raw, ds)
    if ds.phi_kind in ("scalar", "scalar_torque"):   # rwth, and any dataset with scalar-current inputs
        i, n, tc = x[:, ds.col("i")], x[:, ds.col("motor_speed")], x[:, ds.col("coolant")]
        an = np.abs(n)
        chans = {"i": i, "motor_speed": n, "i_s2": i * i, "n2": n * n, "n_abs_i": an * i, "i2_n": i * i * an,
                 "coolant": tc}
        if ds.phi_kind == "scalar_torque":
            tq = x[:, ds.col("torque")]
            chans.update({"torque": tq, "torque2": tq * tq, "n_abs_torque": an * tq})
        return np.stack([chans[c] for c in ds.phi_names], axis=1)
    return feature_matrix(x, ds.phi_names, ds.columns, OMEGA0_RPM, np.float64)


def scaled_phi(raw: np.ndarray, ds: DatasetSpec, stats: ScalingStats | None = None) -> np.ndarray:
    """phi / physical scale [T, F] float64."""
    st = stats or scaling_stats(ds)
    return features(raw, ds) / st.scale_for(ds.phi_names)


def flag_columns(ds: DatasetSpec) -> tuple[str, ...]:
    """The flag-type cached columns of a spec (0/1 values, never signals): ``<sensor>_ok`` of every sensor column that
    has one in ``ds.columns``, then ``INPUT_OK`` and ``LABEL_OK`` when present; () for every step-12 dataset."""
    ok = tuple(f"{s}{SENSOR_OK_SUFFIX}" for s in ds.sensor_columns if f"{s}{SENSOR_OK_SUFFIX}" in ds.columns)
    return ok + tuple(c for c in (INPUT_OK, LABEL_OK) if c in ds.columns)


def scoring_valid(raw: np.ndarray, ds: DatasetSpec) -> np.ndarray | None:
    """The scored frames of a profile, bool [T]: None without a ``LABEL_OK`` column (every frame is scored); else
    label_ok, ANDed with input_ok when the cache has an ``INPUT_OK`` column. It decides what
    the metrics, the selection score, the ridge rows and alpha selection read (and the loss weights under
    ``loss_frames: valid``); the oracle init and the start class read the label alone (``first_valid``)."""
    if LABEL_OK not in ds.columns:
        return None
    ok = np.asarray(raw[:, ds.col(LABEL_OK)]) >= 0.5
    if INPUT_OK in ds.columns:
        ok = ok & (np.asarray(raw[:, ds.col(INPUT_OK)]) >= 0.5)
    return ok


def hold_last_fresh(x: np.ndarray, ok: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    """float64 copy of ``x`` [T] that holds the last fresh value (``ok`` True) through the invalid rows; rows before
    the first fresh row take the first fresh value; fresh rows are unchanged. Without any fresh row: a float64 copy of
    ``fallback`` (``sensor_channels`` passes the profile's coolant column), or of ``x`` when no fallback is given."""
    x = np.asarray(x, dtype=np.float64)
    ok = np.asarray(ok, dtype=bool)
    if ok.all():
        return x.copy()
    if not ok.any():
        return np.array(x if fallback is None else fallback, dtype=np.float64, copy=True)
    idx = np.where(ok, np.arange(x.size), 0)
    np.maximum.accumulate(idx, out=idx)              # the last fresh row at or before each row
    first = int(np.argmax(ok))
    idx[:first] = first                              # before the first fresh row: the first fresh value
    return x[idx]


def sensor_channels(raw: np.ndarray, names: Sequence[str], ds: DatasetSpec, scale: float = SENSOR_SCALE_C,
                    slew_k: float = SLEW_K_PER_STEP) -> np.ndarray:
    """Sensor phi channels (version S1) [T, n]: column -> slew limiter (``slew_k`` K/step) -> / scale, by name.

    With a ``<name>_ok`` column in the cache (receiver validity flags of the sensor) the column first holds its
    last fresh value through the frames its receiver flag marks invalid (``hold_last_fresh``: frames before the first
    fresh one take the first fresh value; a profile without any fresh frame uses its coolant column instead)."""
    bad = [n for n in names if n not in ds.sensor_columns]
    if bad:
        raise KeyError(f"{bad} are not sensor columns of {ds.name} ({ds.sensor_columns})")
    chans = []
    for n in names:
        x = np.asarray(raw[:, ds.col(n)], dtype=np.float64)
        if f"{n}{SENSOR_OK_SUFFIX}" in ds.columns:  # validity flags: hold through the stale frames
            x = hold_last_fresh(x, np.asarray(raw[:, ds.col(f"{n}{SENSOR_OK_SUFFIX}")]) >= 0.5,
                                raw[:, ds.col("coolant")])
        chans.append(slew_limit(x, slew_k) / scale)
    return np.stack(chans, axis=1)


def first_valid(raw: np.ndarray, ds: DatasetSpec) -> int:
    """Row of the first valid label (``LABEL_OK`` column; 0 without it or when no row is valid). The label alone: an
    input hold (``INPUT_OK``) does not move it, since the label at that row is valid."""
    if LABEL_OK not in ds.columns:
        return 0
    ok = np.asarray(raw[:, ds.col(LABEL_OK)]) >= 0.5
    return int(np.argmax(ok)) if ok.any() else 0


def prepare_inputs(raw: np.ndarray, pid: int, ds: DatasetSpec, outputs: Sequence[str],
                   stats: ScalingStats | None = None, extra: Sequence[str] = (), sensor_scale: float = SENSOR_SCALE_C,
                   slew_k: float = SLEW_K_PER_STEP):
    """``ProfileInputs`` (thermal.data.packing) of one profile: scaled phi (+ S1 sensor channels), (T_c, T_a), y.

    With a ``LABEL_OK`` column (a dataset whose faulty rows are masked): ``w`` = the scored frames
    (``scoring_valid``: label_ok, and input_ok with ``held_inputs``) in both ``loss_frames`` modes (the validation
    score and every metric read it); the loss decides whether to use it as per-step weights (``loss_frames: valid``)
    or to train on every frame (``all``). When the LABEL at row 0 is masked, ``y[0] := y[first valid label row]``
    (``first_valid``: the label alone, an input hold does not move it) so that the oracle initial state (``y0`` =
    y[0]) starts from a valid label; under ``valid`` row 0 carries loss weight 0, so nothing else changes (under
    ``all`` it enters the loss with that substituted label). A profile without any valid label row keeps its y (it
    is never evaluated). The S1 sensor channels are NOT gated by the label mask (the mask is derived from the
    targets, and the sensor is an input), but a sensor with its own receiver flag (a ``<sensor>_ok`` column) holds
    its last fresh value through the frames that flag marks invalid (``sensor_channels``)."""
    from thermal.data.packing import ProfileInputs

    phi = scaled_phi(raw, ds, stats)
    if extra:                                        # S1: not gated by label_ok; held through <sensor>_ok = 0
        phi = np.concatenate([phi, sensor_channels(raw, extra, ds, sensor_scale, slew_k)], axis=1)
    temps = raw[:, [ds.col(c) for c in ds.boundary]]
    y = raw[:, [ds.col(c) for c in outputs]]
    w = None
    if LABEL_OK in ds.columns:
        ok = np.asarray(raw[:, ds.col(LABEL_OK)]) >= 0.5             # the label validity: the y[0] substitution
        w = np.ascontiguousarray(scoring_valid(raw, ds), dtype=np.float32)
        if not ok[0] and ok.any():
            y = np.array(y, copy=True)
            y[0] = y[int(np.argmax(ok))]
        return ProfileInputs(int(pid), np.ascontiguousarray(phi, dtype=np.float32),
                             np.ascontiguousarray(temps, dtype=np.float32), np.ascontiguousarray(y, dtype=np.float32),
                             w)
    return ProfileInputs(int(pid), np.ascontiguousarray(phi, dtype=np.float32), np.ascontiguousarray(temps, dtype=np.float32),
                         np.ascontiguousarray(y, dtype=np.float32))


def augment_raw(raw: np.ndarray, rng: np.random.Generator, noise_frac: float, shift_k: float,
                ds: DatasetSpec) -> np.ndarray:
    """Training augmentation (``sfan_runner.augment_raw`` analogue): noise on the electrical inputs, one joint shift of
    every temperature column (keeps T_b, the targets and the S1 sensor consistent)."""
    out = np.array(raw, dtype=np.float64, copy=True)
    T = out.shape[0]
    if noise_frac > 0:
        for c, lim in ds.noise_limits.items():
            out[:, ds.col(c)] += rng.normal(0.0, noise_frac * lim, T)
    if shift_k > 0:
        delta = rng.uniform(-shift_k, shift_k)
        for c in ds.temperature_columns:
            out[:, ds.col(c)] += delta
    return out


# ----------------------------------------------------------------------------------------------
# splits
# ----------------------------------------------------------------------------------------------
def _fold_entry(fold: Fold, hours: Mapping[int, float]) -> dict[str, Any]:
    roles = ("train", "val", "hpo", "test")
    return {**{r: list(getattr(fold, r)) for r in roles},
            "hours": {r: round(sum(hours[p] for p in getattr(fold, r)), 4) for r in roles},
            "cv_groups": [], "cv_hours": []}


def _make_fold(name: str, universe: Sequence[int], test, val, held) -> Fold:
    te, va, hp = (tuple(sorted(int(x) for x in s)) for s in (test, val, held))
    train = tuple(sorted(set(universe) - set(te) - set(va) - set(hp)))
    fold = Fold(name, train, va, hp, te)
    validate_fold(fold, universe)
    return fold


def rwth_folds(meta: Mapping[str, Mapping[str, Any]]) -> tuple[dict[str, Fold], dict[str, Any]]:
    """The ``paper`` fold and cv0..cv4 (rules in ``SPLIT_RULES['rwth']``); returns folds and a rule log."""
    ids = sorted(int(p) for p in meta)
    m = {int(p): v for p, v in meta.items()}
    folds = {"paper": _make_fold("paper", ids, (32, 34), (25,), ()),
             "paper-b": _make_fold("paper-b", ids, (32, 34), (20,), ())}           # post-pilot addition (§0.10)
    held = (32, 34)
    train_only = {p for p in ids if m[p]["fragment"] or m[p]["ten_second_file"]}
    eligible = [p for p in ids if p not in held and p not in train_only]
    strata = sorted({m[p]["setpoint_c"] for p in eligible})
    order = [p for s in strata for p in sorted((q for q in eligible if m[q]["setpoint_c"] == s),
                                                key=lambda q: (-m[q]["n"], q))]
    groups: list[list[int]] = [[] for _ in range(5)]
    for k, p in enumerate(order):
        groups[k % 5].append(p)
    log: dict[str, Any] = {"train_only": sorted(train_only), "eligible": eligible, "deal_order": order}
    for g, test in enumerate(groups):
        tcount = {s: sum(1 for p in test if m[p]["setpoint_c"] == s) for s in strata}
        cands = [p for p in ids if p not in test and p not in held and p not in train_only
                 and m[p]["n"] >= 1800 and abs(m[p]["start_offset_k"]) <= START_THRESHOLD_K]
        low = min(tcount.get(m[p]["setpoint_c"], 0) for p in cands)
        pick = sorted((p for p in cands if tcount.get(m[p]["setpoint_c"], 0) == low), key=lambda p: (-m[p]["n"], p))[0]
        name = f"cv{g}"
        folds[name] = _make_fold(name, ids, test, (pick,), held)
        log[name] = {"test": sorted(test), "test_setpoints": tcount, "val": pick, "val_setpoint": m[pick]["setpoint_c"],
                     "val_candidates_at_min_count": sorted(p for p in cands if tcount.get(m[p]["setpoint_c"], 0) == low)}
    return folds, log


def hust_folds(meta: Mapping[str, Mapping[str, Any]]) -> tuple[dict[str, Fold], dict[str, Any]]:
    """The ``released`` fold and cv0..cv6 (rules in ``SPLIT_RULES['hust']``); returns folds and a rule log."""
    ids = sorted(int(p) for p in meta)
    m = {int(p): v for p, v in meta.items()}
    folds = {"released": _make_fold("released", ids, (6, 15), (13,), (14,))}
    held = (6, 15)
    pool = [p for p in ids if p not in held]
    half = len(pool) // 2
    log: dict[str, Any] = {"pool": pool}
    for k in range(half):
        test = (pool[k], pool[k + half])
        if 13 not in test:
            val = 13
        else:
            cands = [p for p in pool if p not in test and m[p]["water_mean_c"] < 23.0
                     and abs(m[p]["start_offset_k"]) <= START_THRESHOLD_K and m[p]["speed_max_rpm"] >= 3000.0]
            val = sorted(cands, key=lambda p: (-m[p]["n"], p))[0]
        name = f"cv{k}"
        folds[name] = _make_fold(name, ids, test, (val,), held)
        log[name] = {"test": list(test), "val": val}
    return folds, log


def splits_json(name: str, folds: Mapping[str, Fold], meta: Mapping[str, Mapping[str, Any]],
                log: Mapping[str, Any]) -> dict[str, Any]:
    """splits.json content (measures_v2 schema + the rules)."""
    hours = {int(p): v["n"] * TS_S / 3600.0 for p, v in meta.items()}
    return {
        "dataset": name,
        "profile_ids": sorted(int(p) for p in meta),
        "hpo_profile": None,
        "role_note": "hpo = held out of training and of every selection, evaluated as an extra split",
        "rules": SPLIT_RULES[name],
        "rule_log": log,
        "cv": {"note": "cv folds are separate entries cv0.. (cv_groups unused)"},
        "folds": {k: _fold_entry(f, hours) for k, f in folds.items()},
    }


# ----------------------------------------------------------------------------------------------
# build / load the processed artefacts
# ----------------------------------------------------------------------------------------------
def content_fingerprint(profiles: Mapping[int, np.ndarray], extra_files: Sequence[Path] = ()) -> dict[str, Any]:
    """sha256 of every array (key, dtype, shape, bytes) and of the given files' bytes; ``all`` = hash of the lot."""
    per = {}
    for pid in sorted(profiles):
        a = np.ascontiguousarray(profiles[pid])
        h = hashlib.sha256()
        h.update(f"{profile_key(pid)}|{a.dtype.str}|{a.shape}".encode())
        h.update(a.tobytes())
        per[profile_key(pid)] = h.hexdigest()
    files = {Path(f).name: _sha256(Path(f)) for f in extra_files}
    tot = hashlib.sha256(json.dumps({"arrays": per, "files": files}, sort_keys=True).encode()).hexdigest()
    return {"arrays": per, "files": files, "all": tot}


def prepare(name: str, raw_dir: Path | str | None = None, out_dir: Path | str | None = None) -> dict[str, Any]:
    """Build every processed artefact of dataset ``name`` (module docstring); deterministic. Returns a summary."""
    ds = dataset_spec(name)
    out = Path(out_dir) if out_dir is not None else ds.processed_path
    out.mkdir(parents=True, exist_ok=True)
    lptn = None
    if name == "rwth":
        profiles, info = read_rwth(raw_dir)
        folds, log = rwth_folds(info["profiles"])
    else:
        profiles, info, lptn = read_hust(raw_dir)
        folds, log = hust_folds(info["profiles"])
    src = {"files": info["sources"], "dataset": name}
    save_cache(profiles, out, src, ds.columns)
    (out / "splits.json").write_text(json.dumps(splits_json(name, folds, info["profiles"], log), indent=1) + "\n",
                                     encoding="utf-8", newline="\n")
    st = scaling_stats(ds)
    (out / "stats_physical.json").write_text(json.dumps(st.to_json(), indent=1) + "\n", encoding="utf-8", newline="\n")
    extra_files = [out / "splits.json", out / "stats_physical.json"]
    if lptn is not None:
        np.savez(out / "lptn3_shipped.npz", **{profile_key(p): v for p, v in sorted(lptn.items())})
    clips = clip_counts(profiles, ds)
    meta = {"dataset": name, "ts_s": ds.ts_s, "columns": list(ds.columns), "phi_names": list(ds.phi_names),
            "phi_scale": ds.phi_scale, "clip_limits": ds.clip_limits,
            "vector_limits": {f"{a}|{b}": v for (a, b), v in ds.vector_limits.items()}, "saturated_samples": clips,
            "output_sets": {k: list(v) for k, v in ds.output_sets.items()},
            "deglitch": {"mode": ds.deglitch_mode, "max_step_k": ds.deglitch_max_step_k},
            "notes": ds.notes, "citation": ds.citation, "profiles": info["profiles"],
            "n_rows": int(sum(a.shape[0] for a in profiles.values()))}
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8", newline="\n")
    fp = content_fingerprint(profiles, extra_files)
    if lptn is not None:
        fp["lptn3_shipped"] = content_fingerprint({p: v for p, v in lptn.items()})["all"]
    (out / "fingerprint.json").write_text(json.dumps(fp, indent=1) + "\n", encoding="utf-8", newline="\n")
    return {"dataset": name, "out": str(out), "n_profiles": len(profiles), "n_rows": meta["n_rows"],
            "folds": {k: {"test": list(f.test), "val": list(f.val), "hpo": list(f.hpo), "n_train": len(f.train)}
                      for k, f in folds.items()},
            "saturated": clips, "fingerprint": fp["all"]}


def load_profiles(name: str, processed_dir: Path | str | None = None) -> dict[int, np.ndarray]:
    """{id: float32 [T, C]} from the processed cache (raises if it was not built)."""
    ds = dataset_spec(name)
    d = Path(processed_dir) if processed_dir is not None else ds.processed_path
    return load_cache(d, None, ds.columns)


def load_meta(name: str, processed_dir: Path | str | None = None) -> dict[str, Any]:
    ds = dataset_spec(name)
    d = Path(processed_dir) if processed_dir is not None else ds.processed_path
    return json.loads((d / "meta.json").read_text(encoding="utf-8"))


def load_folds(name: str, processed_dir: Path | str | None = None) -> dict[str, Fold]:
    ds = dataset_spec(name)
    d = Path(processed_dir) if processed_dir is not None else ds.processed_path
    return load_splits(d / "splits.json")[0]


def load_lptn(processed_dir: Path | str | None = None) -> dict[int, np.ndarray]:
    """{session: [T, 3]} shipped LPTN estimates (rotor_est, active_wind_est, stator_est) of the HUST dataset."""
    d = Path(processed_dir) if processed_dir is not None else DATASETS["hust"].processed_path
    with np.load(d / "lptn3_shipped.npz", allow_pickle=False) as z:
        return {int(k[1:]): z[k] for k in z.files}


def start_class_of(raw: np.ndarray, ds: DatasetSpec, threshold_k: float = START_THRESHOLD_K) -> str:
    """Start class (``eval.metrics.start_class``) from rotor(0), coolant(0), ambient(0) -- the first valid row with a
    ``LABEL_OK`` column (``first_valid``)."""
    from thermal.eval.metrics import start_class

    i0 = first_valid(raw, ds)
    return start_class(float(raw[i0, ds.col("rotor")]), float(raw[i0, ds.col("coolant")]),
                       float(raw[i0, ds.col("ambient")]), threshold_k)


def eval_profiles(fold: Fold, profiles: Mapping[int, np.ndarray], ds: DatasetSpec, outputs: Sequence[str],
                  splits: Sequence[str] = ("test", "val", "hpo"), skipped: list[int] | None = None):
    """``EvalProfile`` list of the fold's held-out roles (raw targets, start class from raw t = 0, no peaks mask).

    With a ``LABEL_OK`` column: ``valid`` = the scored frames (``scoring_valid``: label_ok, and input_ok with
    ``held_inputs``), the start class from the first valid label row, and a profile without any scored frame is not
    evaluated (its pid is appended to ``skipped``)."""
    from thermal.eval.evaluate import EvalProfile

    cols = [ds.col(c) for c in outputs]
    masked = LABEL_OK in ds.columns
    out = []
    for split in splits:
        for pid in getattr(fold, split):
            raw = profiles[pid]
            if not masked:
                out.append(EvalProfile(int(pid), split, raw[:, cols].astype(np.float64), start_class_of(raw, ds),
                                       None))
                continue
            ok = scoring_valid(raw, ds)
            if not ok.any():
                if skipped is not None:
                    skipped.append(int(pid))
                continue
            out.append(EvalProfile(int(pid), split, raw[:, cols].astype(np.float64), start_class_of(raw, ds), None,
                                   ok))
    return out


def eval_note(data) -> dict[str, Any]:
    """Run-meta entry for the held-out profiles that ``eval_profiles`` skipped (no scored frame); {} when none."""
    skipped = (getattr(data, "extra", None) or {}).get("eval_skipped_no_valid")
    return {"eval_skipped_no_valid": list(skipped)} if skipped else {}


def load_fold_data(name: str, fold_name: str, outputs: Sequence[str] | None = None, deglitch=None,
                   processed_dir: Path | str | None = None):
    """``train.fold_data.FoldData`` of one fold of an external dataset: de-glitched profiles (coolant / ambient, slew
    2 K per step unless ``deglitch`` is given), physical stats, the held-out ``EvalProfile`` list for ``outputs``."""
    from thermal.train.fold_data import DeglitchSpec, FoldData

    ds = dataset_spec(name)
    outs = tuple(outputs) if outputs is not None else ds.outputs()
    dg = deglitch or DeglitchSpec(ds.deglitch_mode, 5, ds.deglitch_max_step_k)
    profiles = load_profiles(name, processed_dir)
    folds = load_folds(name, processed_dir)
    fold = folds[fold_name]
    raw = {pid: deglitch_profile(a, dg.mode, dg.max_step_k, dg.window, columns=ds.columns)
           for pid, a in profiles.items()}
    skipped: list[int] = []
    evals = eval_profiles(fold, profiles, ds, outs, [s for s in ("test", "val", "hpo") if getattr(fold, s)], skipped)
    extra: dict[str, Any] = {"dataset": name, "outputs": list(outs), "ts_s": ds.ts_s}
    if skipped:
        extra["eval_skipped_no_valid"] = skipped
    return FoldData(fold, raw, scaling_stats(ds), {}, evals, dg, extra)
