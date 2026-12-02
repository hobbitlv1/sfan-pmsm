"""Step 19: emulation bench of the int8 levers on the development profiles (never a gate read).

    python -I scripts/19_int8_dither.py --dry-run                                  # plan, inputs, nothing run
    python -I scripts/19_int8_dither.py --stages check                             # seed 0
    python -I scripts/19_int8_dither.py --stages dev --scope head_float            # arms E0..E6, E4a2, E5a2
    python -I scripts/19_int8_dither.py --stages dev --scope full_int8 --arms E0 E1 E2
    python -I scripts/19_int8_dither.py --stages dev --seeds 1 2 --scope head_float --arms E5
    python -I scripts/19_int8_dither.py --stages attrib --scope head_float --arms E5
    python -I scripts/19_int8_dither.py --stages report

**Profiles.** Development set only: {11, 12, 51, 61, 65, 72, 81} (fold-C training profiles), oracle-lsq
and cold init = 14 replays. The seven gate profiles {16, 20, 48, 53, 60, 58, 71} are refused by the loader guard
(:func:`assert_not_gate`, called by every profile access); profiles are read one by one from the processed cache
(the gate profiles' arrays are never read), and the step-7b files built from gate rows (``eval_samples.npz``,
``replay_fp32.npz``, ``replay_int8.npz``) are never opened.

**Stages** (outputs under ``models/export/step19/s<seed>/``, git-ignored):

* ``check`` -- 1,024 real rows of the dev profiles (oracle float trajectory, stratified as 7b's eval rows): ORT int8
  (PTQ file of the scope, ``ORT_DISABLE_ALL``) vs the step-7c fake-quant cell (``qat.QATStepNet``) and vs the
  dithered cell with every lever off (``dither.DitherCell``, arm E0), per output in LSB (7c's row check); the
  reference replays (the torch float64 export cell + the fp64 M55 update) of the 14 dev replays, cached, with their
  equivalence to ``SFAN.forward_profiles`` in float64; the token ranges of the L2 split.
* ``dev``   -- the arms (``--arms``, ``--scope``, ``--seeds``) on the 14 dev replays against the reference: ΔL∞,
  ‖Δŷ_pm‖∞, OLS trend x duration, the no-growth reading; promotion rule (every replay ‖Δŷ‖∞ <= 0.15 K,
  |trend| <= 0.05 K, ΔL∞ <= 0.10 K) and the gate thresholds (0.3 / 0.1 / 0.2) beside; arm E0 also replays the PTQ
  file in ORT (the equivalence anchor).
* ``attrib`` -- the reference cell with one output of the arm's dithered cell swapped in (7c's attribution), on the
  arm's worst dev replay.
* ``report`` -- ``reports/step19_int8_dither_dev.{json,md}`` from every arm result present.

**Arms** (``dither.DitherConfig``; dither = uniform 1 LSB, xorshift32, seed 19 + 1000 pid + init index):
E0 PTQ as is; E1 = L1 (dither at the input quantisers: phi; + state tokens in the full scope); E2 = E1 + L2 (token
split; full scope only, the hybrid's tokens feed the float head); E3 = E2 + L3 (dither at every Gemm output); E4 =
E3 + L4 (output nonlinearities of P, g (+ rho in the full scope) in software, float64); E5 = E4 + L5 (16-bit
weights); E6 = E5 + dither at every remaining fake-quant point (hidden-layer outputs, Add; the ceiling); E4a2 /
E5a2 = E4 / E5 with 2-LSB dither.

Threads: torch 2, onnxruntime 1.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import torch

from thermal.data.features import deglitch_profile, physical_scaling_stats
from thermal.data.load import (CACHE_NPZ, CACHE_VERSION, COLUMNS, REPO_ROOT, load_config, profile_key,
                               read_cache_meta, resolve)
from thermal.data.packing import ProfileInputs, prepare_profile
from thermal.data.splits import load_splits
from thermal.export import dither as D
from thermal.export import qat
from thermal.export import sfan_export as se

GATE_IDS: frozenset[int] = frozenset({16, 20, 48, 53, 60, 58, 71})
DEV_IDS: tuple[int, ...] = (11, 12, 51, 61, 65, 72, 81)
INITS: tuple[str, ...] = ("oracle", "cold")
SCOPES: tuple[str, ...] = ("head_float", "full_int8")
BASE_ARMS: tuple[str, ...] = ("E0", "E1", "E2", "E3", "E4", "E5", "E6", "E4a2", "E5a2")
#: extension arms (added after the first dev read; head_float only, realizable variants of E5)
EXT_ARMS: tuple[str, ...] = ("E7m2", "E7m4", "E8", "E78", "E5r", "E9", "E98", "E10", "E108")
SAFE_RANGE_ARMS: tuple[str, ...] = ("E9", "E98", "E10", "E108")
E10_TANH_QPARAMS: tuple[float, int] = (float(np.float32(1.0 / 127.0)), 0)   # codes +-127 = +-1
ARMS: tuple[str, ...] = BASE_ARMS + EXT_ARMS
#: extension 2: safe ranges (E9) -- tanh codomain, pre-activation ranges of whole training trajectories
E9_PRE_POINTS: tuple[str, ...] = ("loss_fc1", "loss_fc2", "sched_lin")
E9_MARGIN = 0.10
CLIP_POINTS: tuple[str, ...] = ("phi", "loss_fc1", "loss_tanh", "loss_fc2", "P", "sched_lin", "g")
DEGLITCH = ("slew", 1.0, 5)                       # mode, max step K, window (DeglitchSpec("slew", 5, 1.0))
RUN = "reports/runs/sfan__v3-dense__C__oracle__dg-slew1__s{seed}"
EXPORT_7B = "models/export/sfan_v3d_s{seed}"
PTQ_NAME = {"head_float": "sfan_v3d_s{seed}_int8_head_float_minmax.onnx",
            "full_int8": "sfan_v3d_s{seed}_int8_full_int8_minmax.onnx"}
OUT = REPO_ROOT / "models" / "export" / "step19"
REPORT_JSON = REPO_ROOT / "reports" / "step19_int8_dither_dev.json"
REPORT_MD = REPO_ROOT / "reports" / "step19_int8_dither_dev.md"
PROMO = {"max_abs_diff": 0.15, "trend": 0.05, "d_linf": 0.10}
GATE = {"max_abs_diff": 0.3, "trend": 0.1, "d_linf": 0.2}
INPUT_POINTS = {"head_float": ("phi",), "full_int8": ("phi", "state_tokens")}
GEMM_POINTS = {"head_float": ("loss_fc1", "loss_fc2", "sched_lin"),
               "full_int8": ("loss_fc1", "loss_fc2", "sched_lin", "head_fc_phi", "head_fc_tok", "head_out_rho",
                             "head_out_mu")}
LEVERS = {"E0": "PTQ as is", "E1": "L1", "E2": "L1+L2", "E3": "L1+L2+L3", "E4": "L1+L2+L3+L4",
          "E5": "L1+L2+L3+L4+L5", "E6": "ideal+L4+L5 (E5 + dither at every fake-quant point)",
          "E4a2": "E4, 2-LSB dither", "E5a2": "E5, 2-LSB dither",
          "E7m2": "E5 + hidden duplication m=2", "E7m4": "E5 + hidden duplication m=4",
          "E8": "E5, float head reads float phi", "E78": "E5 + hidden duplication m=4 + float head reads float phi",
          "E5r": "E5, realizable per-row Gemm dither widths k LSB_w/s_z in [1, 2)",
          "E9": "E5 + safe ranges (tanh out on [-1, 1]; fc1 / fc2 / sched pre-activations on the 55-profile "
                "trajectory range +10 %)",
          "E98": "E9 + float head reads float phi",
          "E10": "E9 with the tanh output on (1/127, 0) (codes +-127 = +-1)",
          "E108": "E10 + float head reads float phi"}
N_ROWS_CHECK = 1024


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def rel(p: Path) -> str:
    p = Path(p)
    return str(p.relative_to(REPO_ROOT)) if p.is_absolute() and REPO_ROOT in p.parents else str(p)


def _jdefault(o: Any) -> Any:
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return rel(o)
    if isinstance(o, (tuple, set, frozenset)):
        return sorted(o) if isinstance(o, (set, frozenset)) else list(o)
    raise TypeError(type(o))


def jdump(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=_jdefault) + "\n", encoding="utf-8")
    tmp.replace(path)


def jload(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------------
# loader guard and data
# ------------------------------------------------------------------------------------------------
class GateProfileError(RuntimeError):
    """A gate profile was requested by the development bench."""


def assert_not_gate(pid: int) -> int:
    """The loader guard: refuses the seven gate profiles (returns the id otherwise)."""
    if int(pid) in GATE_IDS:
        raise GateProfileError(f"profile {int(pid)} is a gate profile {sorted(GATE_IDS)}: refused by the step-19 "
                               "development bench (plan §41; only the gate stage may read it)")
    return int(pid)


class Data:
    """Dev / training profiles of fold C, read one by one from the processed cache behind the guard, with the
    C-contract de-glitch (slew 1 K/step) and the physical scaling of the training runs / step 7b."""

    def __init__(self) -> None:
        cfg = load_config()
        self.proc = resolve(cfg["paths"]["processed_dir"])
        folds, _ = load_splits(self.proc / "splits.json")
        self.fold = folds["C"]
        meta = read_cache_meta(self.proc)
        if meta.get("cache_version") != CACHE_VERSION or tuple(meta["columns"]) != tuple(COLUMNS):
            raise RuntimeError("processed cache version / columns differ from the code")
        self.n_rows = {int(k): int(v) for k, v in meta["n_rows"].items()}
        self.stats = physical_scaling_stats()
        self._cache: dict[int, ProfileInputs] = {}
        train = set(self.fold.train)
        if GATE_IDS & train:
            raise RuntimeError(f"gate profiles {sorted(GATE_IDS & train)} in the fold-C training list")
        if not set(DEV_IDS) <= train:
            raise RuntimeError("development profiles must be fold-C training profiles")

    @property
    def pool_ids(self) -> tuple[int, ...]:
        """The 55 fold-C training profiles outside the development set."""
        return tuple(p for p in self.fold.train if p not in DEV_IDS)

    def raw(self, pid: int) -> np.ndarray:
        pid = assert_not_gate(pid)
        if pid not in set(self.fold.train):
            raise GateProfileError(f"profile {pid} is not a fold-C training profile")
        with np.load(self.proc / CACHE_NPZ, allow_pickle=False) as z:
            a = z[profile_key(pid)]
        if a.shape != (self.n_rows[pid], len(COLUMNS)):
            raise RuntimeError(f"profile {pid}: shape {a.shape} differs from the cache metadata")
        mode, step_k, window = DEGLITCH
        return deglitch_profile(a, mode, step_k, window)

    def inp(self, pid: int) -> ProfileInputs:
        pid = assert_not_gate(pid)
        if pid not in self._cache:
            self._cache[pid] = prepare_profile(self.raw(pid), pid, self.stats)
        return self._cache[pid]


# ------------------------------------------------------------------------------------------------
# models, files, arms
# ------------------------------------------------------------------------------------------------
def run_dir(seed: int) -> Path:
    return REPO_ROOT / RUN.format(seed=seed)


def ptq_file(seed: int, scope: str) -> Path:
    return REPO_ROOT / EXPORT_7B.format(seed=seed) / PTQ_NAME[scope].format(seed=seed)


def calib_file(seed: int) -> Path:
    return REPO_ROOT / EXPORT_7B.format(seed=seed) / "calib.npz"


def seed_dir(seed: int) -> Path:
    return OUT / f"s{seed}"


def load_base(seed: int):
    return se.load_sfan(run_dir(seed))


def qat_cell_model(base, seed: int, scope: str):
    qp = qat.scope_qparams(ptq_file(seed, scope), scope)
    return qat.qat_model(base, qp, scope).eval(), qp


def l2_split(seed: int, cfg) -> dict:
    """(scale, zero-point) of the L2 token split: loss tokens on [0, 1]; boundary tokens on the range of the step-7b
    calibration pool (``calib.npz``: its extremes stratum carries the pool's per-channel min / max; pool = oracle
    stride 1 + cold stride 4 float trajectories of the 62 fold-C training profiles, dev included), onnxruntime's
    MinMax rule (as ``sfan_export.input_range_overrides``: no margin)."""
    c = np.load(calib_file(seed))
    tok = c["state_tokens"]
    bi = D.boundary_token_columns(cfg.K, cfg.J)
    li = np.setdiff1d(np.arange(tok.shape[1]), bi)
    b_lo, b_hi = float(tok[:, bi].min()), float(tok[:, bi].max())
    l_lo, l_hi = float(tok[:, li].min()), float(tok[:, li].max())
    loss_qp = D.token_qparams(min(0.0, l_lo), max(1.0, l_hi))
    bnd_qp = D.token_qparams(b_lo, b_hi)
    return {"source": calib_file(seed), "boundary_range": [b_lo, b_hi], "loss_range_calib": [l_lo, l_hi],
            "loss_range_used": [min(0.0, l_lo), max(1.0, l_hi)], "loss_qparams": loss_qp,
            "boundary_qparams": bnd_qp,
            "boundary_representable": [(-128 - bnd_qp[1]) * bnd_qp[0], (127 - bnd_qp[1]) * bnd_qp[0]],
            "loss_representable": [(-128 - loss_qp[1]) * loss_qp[0], (127 - loss_qp[1]) * loss_qp[0]]}


def e9_path(seed: int) -> Path:
    return seed_dir(seed) / "e9_ranges.json"


def e9_ranges(seed: int, base, data: Data | None) -> dict:
    """E9 (scale, zero-point): /loss/Tanh out on the tanh codomain [-1, 1] (scale 2/255, zero point 0); each
    pre-activation (fc1, fc2, sched.lin out) on the min / max of that tensor over the full trajectories of the 55
    non-dev fold-C training profiles, float model (float64), widened by 10 % of the span on each side, onnxruntime's
    MinMax rule. The loss and schedule nets read phi only (``SFANStepNet.forward``), so the oracle-lsq and cold
    trajectories give the same tensors. Cached in ``e9_ranges.json``."""
    import copy

    p = e9_path(seed)
    if p.exists():
        return jload(p)
    if data is None:
        raise RuntimeError("E9 ranges not cached and no data loaded")
    qp = qat.scope_qparams(ptq_file(seed, "head_float"), "head_float")
    prof = [data.inp(q) for q in data.pool_ids]
    phi = torch.as_tensor(np.concatenate([x.phi for x in prof]).astype(np.float64))
    net = copy.deepcopy(base.net).double()
    with torch.no_grad():
        z1 = net.loss.fc1(phi)
        z2 = net.loss.fc2(torch.tanh(z1))
        zs = net.sched.lin(phi)
    out: dict[str, Any] = {"seed": seed, "pool_profiles": list(data.pool_ids), "pool_steps": int(phi.shape[0]),
                           "margin": E9_MARGIN, "points": {}}

    def rep_range(sc: float, z: int) -> list[float]:
        return [(-128 - z) * sc, (127 - z) * sc]

    for k, t in (("loss_fc1", z1), ("loss_fc2", z2), ("sched_lin", zs)):
        lo, hi = float(t.min()), float(t.max())
        span = hi - lo
        lo_w, hi_w = lo - E9_MARGIN * span, hi + E9_MARGIN * span
        sc, z = D.token_qparams(lo_w, hi_w)
        out["points"][k] = {"pool_range": [lo, hi], "widened": [lo_w, hi_w], "qparams": [sc, z],
                            "representable": rep_range(sc, z), "ptq_qparams": list(qp[k]),
                            "ptq_representable": rep_range(*qp[k])}
    sc = float(np.float32(2.0 / 255.0))
    th = torch.tanh(z1)
    out["points"]["loss_tanh"] = {"pool_range": [float(th.min()), float(th.max())], "widened": [-1.0, 1.0],
                                  "qparams": [sc, 0], "representable": rep_range(sc, 0),
                                  "ptq_qparams": list(qp["loss_tanh"]), "ptq_representable": rep_range(*qp["loss_tanh"])}
    out["points"]["phi"] = {"qparams": list(qp["phi"]), "ptq_qparams": list(qp["phi"]),
                            "representable": rep_range(*qp["phi"]), "ptq_representable": rep_range(*qp["phi"]),
                            "note": "unchanged"}
    jdump(out, p)
    return out


def arm_config(arm: str, scope: str, split: dict | None, qmodel=None, e9: dict | None = None) -> D.DitherConfig:
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    if arm in EXT_ARMS:
        if scope != "head_float":
            raise ValueError(f"extension arm {arm} is defined for head_float only")
        import dataclasses

        e5 = arm_config("E5", scope, split)
        if arm == "E7m2":
            return dataclasses.replace(e5, hidden_copies=2)
        if arm == "E7m4":
            return dataclasses.replace(e5, hidden_copies=4)
        if arm == "E8":
            return dataclasses.replace(e5, head_float_phi=True)
        if arm == "E78":
            return dataclasses.replace(e5, hidden_copies=4, head_float_phi=True)
        if arm in SAFE_RANGE_ARMS:
            if e9 is None:                                   # dry run: placeholder
                return e5
            ov = tuple((k, tuple(e9["points"][k]["qparams"])) for k in ("loss_fc1", "loss_tanh", "loss_fc2",
                                                                         "sched_lin"))
            if arm in ("E10", "E108"):
                ov = tuple((k, E10_TANH_QPARAMS if k == "loss_tanh" else v) for k, v in ov)
            return dataclasses.replace(e5, qparams_override=ov, head_float_phi=arm in ("E98", "E108"))
        if qmodel is None:                                   # E5r: widths need the model (dry run: placeholder)
            return e5
        amps = D.realizable_row_amplitudes(qmodel, GEMM_POINTS[scope])
        return dataclasses.replace(e5, amp_rows=tuple((k, tuple(float(x) for x in v["widths"]))
                                                      for k, v in amps.items()))
    n = int(arm[1])
    amp = 2.0 if arm.endswith("a2") else 1.0
    pts: set[str] = set()
    tsplit = None
    if n >= 1:
        pts |= set(INPUT_POINTS[scope])
    if n >= 2 and scope == "full_int8":
        tsplit = (tuple(split["loss_qparams"]), tuple(split["boundary_qparams"]))
    if n >= 3:
        pts |= set(GEMM_POINTS[scope])
    sw = n >= 4
    wb = 16 if n >= 5 else 8
    if n >= 6:
        pts |= set(qat.SCOPE_KEYS[scope])
    if sw:
        pts -= {"P", "g"} | ({"rho"} if scope == "full_int8" else set())
    return D.DitherConfig(frozenset(pts), amp, sw, tsplit, wb)


def levers_label(arm: str, scope: str) -> str:
    """Lever label of an arm in a scope (the hybrid has no L2)."""
    return LEVERS[arm] if scope == "full_int8" else LEVERS[arm].replace("+L2", "")


def arms_for(scope: str, arms) -> list[str]:
    """E2 is the hybrid's E1 (L2 does not apply: the tokens feed only the float head) and is not run there; the
    extension arms are head_float only."""
    return [a for a in arms if not (scope == "head_float" and a == "E2")
            and not (scope != "head_float" and a in EXT_ARMS)]


EXTENSION_MARK: list[str] = []                   # set once per process (or by --extension-mark)


def extension_mark() -> str:
    if not EXTENSION_MARK:
        EXTENSION_MARK.append(f"extension {time.strftime('%H:%M %Z')}")
    return EXTENSION_MARK[0]


# ------------------------------------------------------------------------------------------------
# replays
# ------------------------------------------------------------------------------------------------
def m55(base) -> se.M55Reference:
    return se.M55Reference(se.m55_constants(base), np.float64)


def ref_path(seed: int) -> Path:
    return seed_dir(seed) / "reference_fp64.npz"


def ensure_reference(seed: int, data: Data, base) -> dict[str, np.ndarray]:
    """Reference replays (torch float64 export cell + fp64 M55 update) of the 14 dev replays (cached)."""
    p = ref_path(seed)
    if p.exists():
        return dict(np.load(p))
    ref = m55(base)
    f64 = se.torch_cell_fn(base, torch.float64)
    out, equiv = {}, []
    for init in INITS:
        for pid in DEV_IDS:
            inp = data.inp(pid)
            y0 = inp.y[0] if init == "oracle" else None
            t0 = time.perf_counter()
            y = se.replay_profile(f64, ref, inp.phi, inp.temps, init, y0).records["y"]
            yt, _ = se.torch_profile(base, inp.phi, inp.temps, init, y0, torch.float64)
            out[f"{pid}_{init}"] = y
            equiv.append({"pid": pid, "init": init, "T": int(len(inp.phi)),
                          "replay_vs_forward_profiles_f64_max_abs": float(np.abs(y - yt).max()),
                          "time_s": time.perf_counter() - t0})
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **out)
    jdump({"seed": seed, "file": p, "equiv": equiv}, seed_dir(seed) / "reference.json")
    log(f"s{seed} reference: 14 replays cached; replay vs forward_profiles f64 max "
        f"{max(e['replay_vs_forward_profiles_f64_max_abs'] for e in equiv):.2e} K")
    return out


class InputStats:
    """Element-wise min / max of the cell inputs over a replay (pre-dither)."""

    def __init__(self, n_phi: int, n_tok: int) -> None:
        self.pmin, self.pmax = np.full(n_phi, np.inf, np.float32), np.full(n_phi, -np.inf, np.float32)
        self.tmin, self.tmax = np.full(n_tok, np.inf, np.float32), np.full(n_tok, -np.inf, np.float32)

    def add(self, phi: np.ndarray, tok: np.ndarray) -> None:
        np.minimum(self.pmin, phi[0], out=self.pmin)
        np.maximum(self.pmax, phi[0], out=self.pmax)
        np.minimum(self.tmin, tok[0], out=self.tmin)
        np.maximum(self.tmax, tok[0], out=self.tmax)


def arm_step_fn(cell: D.DitherCell, block: np.ndarray | None, stats: InputStats,
                extra: np.ndarray | None = None) -> tuple[Callable, list]:
    counter = [0]

    def step(feeds: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        i = counter[0]
        counter[0] += 1
        phi, tok = feeds["phi"], feeds["state_tokens"]
        stats.add(phi, tok)
        return cell.step(phi, tok, None if block is None else block[i], None if extra is None else extra[i])

    return step, counter


def input_range_report(stats: InputStats, cell: D.DitherCell, cfg) -> dict:
    """Pre-dither extremes of the quantised inputs vs their representable range; 'clip' = an element whose int8 code
    leaves [-128, 127] before dither ('clip_pre') or could after a dither of +-amp/2 LSB ('clip_possible_dithered')."""
    amp = cell.config.amp_lsb if cell.config.dither else 0.0

    def one(lo_x: float, hi_x: float, s: float, z: int, dith: bool) -> dict:
        lo_r, hi_r = (-128 - z) * s, (127 - z) * s
        h = 0.5 * amp * s if dith else 0.0
        return {"min": lo_x, "max": hi_x, "representable": [lo_r, hi_r],
                "clip_pre": bool(lo_x < lo_r - 0.5 * s or hi_x > hi_r + 0.5 * s),
                "clip_possible_dithered": bool(lo_x - h < lo_r - 0.5 * s or hi_x + h > hi_r + 0.5 * s)}

    out = {}
    s, z = cell.scale64["phi"], cell.zp["phi"]
    out["phi"] = one(float(stats.pmin.min()), float(stats.pmax.max()), s, z, "phi" in cell.dith)
    bi = D.boundary_token_columns(cfg.K, cfg.J)
    li = np.setdiff1d(np.arange(stats.tmin.size), bi)
    if "state_tokens" in cell.keys:
        td = "state_tokens" in cell.dith
        if cell.config.token_split is None:
            s, z = cell.scale64["state_tokens"], cell.zp["state_tokens"]
            out["tokens_loss"] = one(float(stats.tmin[li].min()), float(stats.tmax[li].max()), s, z, td)
            out["tokens_boundary"] = one(float(stats.tmin[bi].min()), float(stats.tmax[bi].max()), s, z, td)
        else:
            (sl, zl), (sb, zb) = cell.config.token_split
            out["tokens_loss"] = one(float(stats.tmin[li].min()), float(stats.tmax[li].max()), sl, zl, td)
            out["tokens_boundary"] = one(float(stats.tmin[bi].min()), float(stats.tmax[bi].max()), sb, zb, td)
    else:
        out["tokens_boundary_float"] = {"min": float(stats.tmin[bi].min()), "max": float(stats.tmax[bi].max())}
    return out


def metrics(y_meas: np.ndarray, y_ref: np.ndarray, y_test: np.ndarray) -> dict:
    g = se.gate_metrics(y_meas, y_ref, y_test)
    keep = ("linf_ref", "linf_test", "d_linf", "max_abs_diff", "mean_abs_diff", "max_abs_diff_rows",
            "slope_k_per_h", "trend_k", "duration_h", "mean_first_h", "mean_last_h")
    r = {k: g[k] for k in keep}
    r["growth_k"] = abs(g["mean_last_h"]) - abs(g["mean_first_h"])
    r["no_growth_0p1"] = bool(se.growth_ok(g, 0.1))
    r["no_growth_0p05"] = bool(se.growth_ok(g, 0.05))
    r["promo_pass"] = bool(r["max_abs_diff"] <= PROMO["max_abs_diff"] and abs(r["trend_k"]) <= PROMO["trend"]
                           and r["d_linf"] <= PROMO["d_linf"])
    r["gate_thresholds_pass"] = bool(g["pass"])
    return r


def summarize(rows: list[dict]) -> dict:
    w = lambda k: max(rows, key=lambda r: abs(r[k]))  # noqa: E731
    wd = w("max_abs_diff")
    return {"n": len(rows), "worst_d_linf": max(r["d_linf"] for r in rows),
            "worst_max_abs_diff": wd["max_abs_diff"], "worst_max_abs_diff_replay": f"{wd['pid']}/{wd['init']}",
            "worst_abs_trend_k": abs(w("trend_k")["trend_k"]),
            "worst_trend_replay": f"{w('trend_k')['pid']}/{w('trend_k')['init']}",
            "worst_growth_k": max(r["growth_k"] for r in rows),
            "mean_mean_abs_diff": float(np.mean([r["mean_abs_diff"] for r in rows])),
            "n_promo_pass": sum(r["promo_pass"] for r in rows),
            "promotion_pass": all(r["promo_pass"] for r in rows),
            "n_gate_thresholds_pass": sum(r["gate_thresholds_pass"] for r in rows),
            "gate_thresholds_pass_all": all(r["gate_thresholds_pass"] for r in rows),
            "no_growth_0p1_all": all(r["no_growth_0p1"] for r in rows),
            "promo_pass_diff_all": all(r["max_abs_diff"] <= PROMO["max_abs_diff"] for r in rows),
            "promo_pass_trend_all": all(abs(r["trend_k"]) <= PROMO["trend"] for r in rows),
            "promo_pass_d_linf_all": all(r["d_linf"] <= PROMO["d_linf"] for r in rows)}


def arm_paths(seed: int, scope: str, arm: str) -> tuple[Path, Path]:
    d = seed_dir(seed) / scope
    return d / f"{arm}.json", d / f"{arm}_y.npz"


def arm_cell(seed: int, scope: str, arm: str, base, split: dict, data: Data | None):
    qm, qp = qat_cell_model(base, seed, scope)
    e9 = e9_ranges(seed, base, data) if arm in SAFE_RANGE_ARMS else None
    cfgd = arm_config(arm, scope, split, qm, e9)
    return qm, qp, cfgd, D.DitherCell(qm, cfgd), e9


def run_arm(seed: int, scope: str, arm: str, data: Data, base, refy: dict, split: dict, threads: int) -> dict:
    qm, qp, cfgd, cell, e9 = arm_cell(seed, scope, arm, base, split, data)
    ref = m55(base)
    cfg = base.cfg
    rows, preds = [], {}
    mark = extension_mark() if arm in EXT_ARMS else None
    t_arm = time.perf_counter()
    for init in INITS:
        for pid in DEV_IDS:
            inp = data.inp(pid)
            T = len(inp.phi)
            y0 = inp.y[0] if init == "oracle" else None
            dseed = D.dither_seed(pid, init)
            block, extra = cell.dither_blocks(pid, init, T)
            st = InputStats(cfg.n_phi, cfg.K * cfg.token_dim)
            fn, counter = arm_step_fn(cell, block, st, extra)
            t0 = time.perf_counter()
            y = se.replay_profile(fn, ref, inp.phi, inp.temps, init, y0).records["y"]
            dt = time.perf_counter() - t0
            if counter[0] != T:
                raise RuntimeError(f"step function called {counter[0]} times for {T} steps")
            yr = refy[f"{pid}_{init}"]
            r = {"pid": pid, "init": init, "T": T, "hours": T * 0.5 / 3600, "dither_seed": dseed if block is not None
                 else None, "draws": int(block.size) if block is not None else 0, **metrics(inp.y[:, 0], yr, y),
                 **({"copy_seeds": [D.copy_seed(pid, init, c) for c in range(1, cell.m)],
                     "extra_draws": int(extra.size)} if extra is not None else {}),
                 "inputs": input_range_report(st, cell, cfg), "time_s": dt}
            if arm == "E0":
                yo = se.replay_profile(str(ptq_file(seed, scope)), ref, inp.phi, inp.temps, init, y0).records["y"]
                r["ort_ptq_vs_E0_max_abs"] = float(np.abs(yo - y).max())
                r["ort_ptq_vs_reference"] = {k: v for k, v in metrics(inp.y[:, 0], yr, yo).items()
                                             if k in ("d_linf", "max_abs_diff", "trend_k", "growth_k", "promo_pass",
                                                      "gate_thresholds_pass")}
                preds[f"{pid}_{init}_ort"] = yo.astype(np.float32)
            rows.append(r)
            preds[f"{pid}_{init}"] = y.astype(np.float32)
            log(f"s{seed} {scope} {arm} {pid}/{init}: |dy|inf {r['max_abs_diff']:.3f} K, trend {r['trend_k']:+.3f} K, "
                f"dLinf {r['d_linf']:.3f} K ({dt:.0f} s)")
    summ = summarize(rows)
    res = {"seed": seed, "scope": scope, "arm": arm, "levers": levers_label(arm, scope), "config": cfgd.to_dict(),
           "ptq_file": ptq_file(seed, scope), "qparams": qp, "base_run": run_dir(seed), "rows": rows,
           "summary": summ, "time_s": time.perf_counter() - t_arm, "threads": threads,
           "finished": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
    if mark is not None:
        res["extension"] = mark
    if e9 is not None:
        res["e9_ranges"] = e9
    if arm == "E5r":
        amps = D.realizable_row_amplitudes(qm, GEMM_POINTS[scope])
        res["realizable_amplitudes"] = {k: {**v, "min_width": min(v["widths"]), "max_width": max(v["widths"])}
                                        for k, v in amps.items()}
    if arm == "E0":
        res["ort_ptq_vs_E0_max_abs"] = max(r["ort_ptq_vs_E0_max_abs"] for r in rows)
        res["ort_ptq_summary"] = {"worst_max_abs_diff": max(r["ort_ptq_vs_reference"]["max_abs_diff"] for r in rows),
                                  "worst_abs_trend_k": max(abs(r["ort_ptq_vs_reference"]["trend_k"]) for r in rows),
                                  "worst_d_linf": max(r["ort_ptq_vs_reference"]["d_linf"] for r in rows)}
    jpath, npath = arm_paths(seed, scope, arm)
    npath.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npath, **preds)
    jdump(res, jpath)
    log(f"s{seed} {scope} {arm} done: worst |dy|inf {summ['worst_max_abs_diff']:.3f} K "
        f"({summ['worst_max_abs_diff_replay']}), worst |trend| {summ['worst_abs_trend_k']:.3f} K, worst dLinf "
        f"{summ['worst_d_linf']:.3f} K; promotion {'PASS' if summ['promotion_pass'] else 'fail'} "
        f"({summ['n_promo_pass']}/14); {res['time_s']:.0f} s")
    return res


# ------------------------------------------------------------------------------------------------
# stages
# ------------------------------------------------------------------------------------------------
def bit_check(ort: Mapping[str, np.ndarray], tq: Mapping[str, np.ndarray], qp: Mapping) -> dict:
    """7c's row check: per output max |diff|, in LSB of the output point, rows differing by more than half an LSB."""
    out = {}
    for k in ort:
        s = qp.get(k, (None, 0))[0]
        dd = np.abs(np.asarray(ort[k], np.float64) - np.asarray(tq[k], np.float64))
        out[k] = {"max_abs": float(dd.max()), "max_lsb": float(dd.max() / s) if s else None,
                  "rows_differing": int((dd.max(axis=1) > (0.5 * s if s else 1e-6)).sum()), "n": int(dd.shape[0])}
    return out


def dev_rows(seed: int, data: Data, base) -> dict[str, np.ndarray]:
    """1,024 real cell-input rows of the dev profiles (oracle float trajectory, 7b's stratification)."""
    from thermal.export.quantize import make_calibration_set

    p = seed_dir(seed) / "dev_rows.npz"
    if p.exists():
        return dict(np.load(p))
    pool = se.cell_input_pool(base, [data.inp(q) for q in DEV_IDS], "oracle", stride=1)
    cs = make_calibration_set({k: pool[k] for k in se.INPUT_NAMES}, N_ROWS_CHECK, key=pool["pm"], top_frac=0.02,
                              top_share=0.25, extremes=True, seed=1)
    rows = {k: v for k, v in cs.arrays.items()}
    if len(rows["phi"]) > N_ROWS_CHECK:                      # the extremes stratum is always kept
        rows = {k: v[:N_ROWS_CHECK] for k, v in rows.items()}
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, **rows, pid=pool["pid"][cs.indices[:len(rows["phi"])]])
    return dict(np.load(p))


def pool_token_ranges(base, data: Data) -> dict:
    """Token ranges of the 55 non-dev training profiles (oracle stride 1 + cold stride 4, as 7b's pool), for the
    record beside the calib.npz range used by L2."""
    prof = [data.inp(p) for p in data.pool_ids]
    po = se.cell_input_pool(base, prof, "oracle", 1)
    pc = se.cell_input_pool(base, prof, "cold", 4)
    tok = np.concatenate([po["state_tokens"], pc["state_tokens"]])
    bi = D.boundary_token_columns(base.cfg.K, base.cfg.J)
    li = np.setdiff1d(np.arange(tok.shape[1]), bi)
    return {"n_profiles": len(prof), "n_rows": int(len(tok)), "boundary_range": [float(tok[:, bi].min()),
                                                                                  float(tok[:, bi].max())],
            "loss_range": [float(tok[:, li].min()), float(tok[:, li].max())]}


def node_flip_check(qdq_onnx: Path, samples: Mapping[str, np.ndarray]) -> dict:
    """Where ORT and the torch fake-quant cell part on given rows (``qat.qdq_node_check``'s idea, with float
    initializers allowed): every intermediate tensor of the QDQ file exposed (``ORT_DISABLE_ALL``, batch 1); per
    activation QuantizeLinear, the elements where ORT's int8 output differs from torch's rounding round(x * (1 / s)) + z
    of ORT's own input x ('reciprocal_multiply_mismatches', the rule of torch.fake_quantize_per_tensor_affine) and from
    the division round(x / s) + z; per Tanh / Sigmoid / Gemm / Add feeding a QuantizeLinear, the roundings that the
    float difference between torch's op on ORT's inputs and ORT's output flips ('q_flips')."""
    import onnx
    import torch.nn.functional as Fn
    from onnx import numpy_helper

    from thermal.export.onnx_utils import make_session

    m = onnx.load(str(qdq_onnx))
    inits = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
    have = {o.name for o in m.graph.output}
    for n in m.graph.node:
        for o in n.output:
            if o not in have:
                m.graph.output.append(onnx.helper.make_empty_tensor_value_info(o))
                have.add(o)
    sess = make_session(m)
    names = [o.name for o in sess.get_outputs()]
    qnodes = {n.input[0]: n for n in m.graph.node if n.op_type == "QuantizeLinear" and n.input[0] not in inits}
    quant: dict[str, dict] = {}
    ops: dict[str, dict] = {}
    for i in range(len(samples["phi"])):
        feeds = {k: np.asarray(samples[k][i:i + 1], np.float32) for k in se.INPUT_NAMES}
        res = dict(zip(names, sess.run(names, feeds)))
        res.update(feeds)
        val = lambda t: res[t] if t in res else inits[t]  # noqa: E731
        for x_name, n in qnodes.items():
            sc, z = np.float32(inits[n.input[1]].reshape(())), int(inits[n.input[2]].reshape(()))
            x, qo = val(x_name).astype(np.float32), res[n.output[0]].astype(np.int64)
            qd = np.clip(np.rint(x / sc) + z, -128, 127).astype(np.int64)
            qm = np.clip(np.rint(x * (np.float32(1.0) / sc)) + z, -128, 127).astype(np.int64)
            e = quant.setdefault(n.name, {"division_mismatches": 0, "reciprocal_multiply_mismatches": 0})
            e["division_mismatches"] += int((qd != qo).sum())
            e["reciprocal_multiply_mismatches"] += int((qm != qo).sum())
        for n in m.graph.node:
            q = qnodes.get(n.output[0])
            if n.op_type not in ("Gemm", "Tanh", "Sigmoid", "Add") or q is None:
                continue
            xs = [torch.as_tensor(np.asarray(val(t), np.float32)) for t in n.input if t]
            if n.op_type == "Gemm":
                w = xs[1] if next((int(a.i) for a in n.attribute if a.name == "transB"), 0) else xs[1].T
                yt = Fn.linear(xs[0], w, xs[2] if len(xs) > 2 else None)
            elif n.op_type == "Tanh":
                yt = torch.tanh(xs[0])
            elif n.op_type == "Sigmoid":
                yt = torch.sigmoid(xs[0])
            else:
                yt = xs[0] + xs[1]
            sc, z = np.float32(inits[q.input[1]].reshape(())), int(inits[q.input[2]].reshape(()))
            yt = yt.numpy()
            flips = int((np.clip(np.rint(yt * (np.float32(1.0) / sc)) + z, -128, 127)
                         != res[q.output[0]].astype(np.int64)).sum())
            e = ops.setdefault(n.name, {"q_flips": 0, "max_abs_diff": 0.0})
            e["q_flips"] += flips
            e["max_abs_diff"] = max(e["max_abs_diff"], float(np.abs(yt - res[n.output[0]]).max()))
    return {"n_rows": int(len(samples["phi"])),
            "quantizers_with_mismatch": {k: v for k, v in quant.items()
                                         if v["division_mismatches"] or v["reciprocal_multiply_mismatches"]},
            "ops_with_q_flips": {k: v for k, v in ops.items() if v["q_flips"]}}


def replay_equivalence(seed: int, scope: str, data: Data, base, max_rows: int = 256) -> dict:
    """ORT-driven replay of the PTQ file on the 14 dev replays with the E0 torch cell evaluated on the same feeds at
    every step: steps where an int8 output differs by >= 1/2 LSB (and the float rho of the hybrid, max |diff|); the
    feeds of those steps (up to ``max_rows``) go through ``qat.qdq_node_check`` (which quantiser / float op flips)."""
    from thermal.export.verify_stateful_ort import ort_step_fn

    qm, qp = qat_cell_model(base, seed, scope)
    cell = D.DitherCell(qm)
    ort = ort_step_fn(str(ptq_file(seed, scope)))
    ref = m55(base)
    rows, bad_feeds = [], {"phi": [], "state_tokens": []}
    for init in INITS:
        for pid in DEV_IDS:
            inp = data.inp(pid)
            y0 = inp.y[0] if init == "oracle" else None
            cnt: dict[str, int] = {}
            mx: dict[str, float] = {}
            steps = [0, 0]

            def step(feeds, cnt=cnt, mx=mx, steps=steps):
                a = ort(feeds)
                b = cell.step(feeds["phi"], feeds["state_tokens"])
                hit = False
                for k in a:
                    d = float(np.abs(a[k].astype(np.float64) - b[k]).max())
                    s_k = qp.get(k, (None,))[0]
                    v = d / s_k if s_k else d
                    mx[k] = max(mx.get(k, 0.0), v)
                    if s_k and v >= 0.5:
                        cnt[k] = cnt.get(k, 0) + 1
                        hit = True
                if hit:
                    steps[1] += 1
                    if len(bad_feeds["phi"]) < max_rows:
                        bad_feeds["phi"].append(np.asarray(feeds["phi"], np.float32)[0])
                        bad_feeds["state_tokens"].append(np.asarray(feeds["state_tokens"], np.float32)[0])
                steps[0] += 1
                return a

            se.replay_profile(step, ref, inp.phi, inp.temps, init, y0)
            rows.append({"pid": pid, "init": init, "T": steps[0], "steps_with_int8_output_diff": steps[1],
                         "steps_per_output": cnt, "max_per_output": {k: v for k, v in mx.items()},
                         "max_unit": {k: ("LSB" if qp.get(k) else "abs") for k in mx}})
    res = {"scope": scope, "ptq_file": ptq_file(seed, scope), "rows": rows,
           "total_steps": sum(r["T"] for r in rows),
           "total_steps_with_int8_output_diff": sum(r["steps_with_int8_output_diff"] for r in rows)}
    if bad_feeds["phi"]:
        smp = {k: np.stack(v) for k, v in bad_feeds.items()}
        res["node_check_on_differing_steps"] = node_flip_check(ptq_file(seed, scope), smp)
    log(f"s{seed} replay equivalence {scope}: {res['total_steps_with_int8_output_diff']} of {res['total_steps']} steps "
        "with an int8 output differing (ORT vs torch E0 on the same feeds)")
    return res


def stage_check(seed: int, data: Data, with_pool: bool = True) -> dict:
    from thermal.export.onnx_utils import make_session, run_samples

    base = load_base(seed)
    rows = dev_rows(seed, data, base)
    samples = {k: rows[k] for k in se.INPUT_NAMES}
    res: dict[str, Any] = {"seed": seed, "rows": {"n": int(len(samples["phi"])), "file": seed_dir(seed) / "dev_rows.npz",
                                                  "profiles": sorted(set(int(x) for x in rows["pid"]))},
                           "scopes": {}}
    for scope in SCOPES:
        qm, qp = qat_cell_model(base, seed, scope)
        ort = run_samples(make_session(ptq_file(seed, scope)), samples)
        tq = D.stepnet_batch(qm, samples)
        e0 = D.DitherCell(qm).batch(samples)
        res["scopes"][scope] = {
            "ptq_file": ptq_file(seed, scope), "qparams": qp,
            "ort_vs_qatstepnet": bit_check(ort, tq, qp), "ort_vs_dithercell_E0": bit_check(ort, e0, qp),
            "dithercell_E0_vs_qatstepnet_max_abs": {k: float(np.abs(tq[k].astype(np.float64) - e0[k]).max())
                                                    for k in tq}}
        b = res["scopes"][scope]["ort_vs_qatstepnet"]
        log(f"s{seed} check {scope}: ORT vs QATStepNet " + ", ".join(
            f"{k} {v['max_lsb'] if v['max_lsb'] is not None else v['max_abs']:.3g}"
            f"{' LSB' if v['max_lsb'] is not None else ''} ({v['rows_differing']} rows)" for k, v in b.items())
            + f"; DitherCell E0 vs QATStepNet max {max(res['scopes'][scope]['dithercell_E0_vs_qatstepnet_max_abs'].values()):.1e}")
    res["replay_equivalence"] = {scope: replay_equivalence(seed, scope, data, base) for scope in SCOPES}
    res["l2_split"] = l2_split(seed, base.cfg)
    if with_pool:
        res["l2_split"]["pool_55_nondev"] = pool_token_ranges(base, data)
    ensure_reference(seed, data, base)
    res["reference"] = jload(seed_dir(seed) / "reference.json")
    jdump(res, seed_dir(seed) / "check.json")
    return res


def stage_clip(seed: int, scope: str, arm: str, data: Data) -> dict:
    """The arm's 14 dev replays again with the clipping counters of every fake-quant point on (observation only:
    the predictions are compared with the saved ones of the arm)."""
    base = load_base(seed)
    split = l2_split(seed, base.cfg)
    qm, qp, cfgd, cell, _ = arm_cell(seed, scope, arm, base, split, data)
    ref = m55(base)
    saved_p = arm_paths(seed, scope, arm)[1]
    saved = dict(np.load(saved_p)) if saved_p.exists() else {}
    rows = []
    for init in INITS:
        for pid in DEV_IDS:
            inp = data.inp(pid)
            T = len(inp.phi)
            y0 = inp.y[0] if init == "oracle" else None
            block, extra = cell.dither_blocks(pid, init, T)
            cell.enable_clip_stats()
            st = InputStats(base.cfg.n_phi, base.cfg.K * base.cfg.token_dim)
            fn, _ = arm_step_fn(cell, block, st, extra)
            y = se.replay_profile(fn, ref, inp.phi, inp.temps, init, y0).records["y"]
            same = (bool(np.array_equal(y.astype(np.float32), saved[f"{pid}_{init}"]))
                    if f"{pid}_{init}" in saved else None)
            pts = {}
            for k, c in cell.clip.items():
                pts[k] = {**c, "steps": T, "clamp_lower_frac": c["clamp_lower_steps"] / T,
                          "clamp_upper_frac": c["clamp_upper_steps"] / T,
                          "range_lower_frac": c["range_lower_steps"] / T, "range_upper_frac": c["range_upper_steps"] / T,
                          "scale": cell.scale64[k], "zero_point": cell.zp[k],
                          "representable": [(-128 - cell.zp[k]) * cell.scale64[k], (127 - cell.zp[k]) * cell.scale64[k]]}
            rows.append({"pid": pid, "init": init, "T": T, "same_as_saved_replay": same, "points": pts})
            cell.clip = None
            log(f"s{seed} {scope} {arm} clipping {pid}/{init}: " + ", ".join(
                f"{k} lo {v['clamp_lower_steps']} up {v['clamp_upper_steps']}" for k, v in pts.items()
                if v["clamp_lower_steps"] or v["clamp_upper_steps"]) + f" (same as saved: {same})")
    res = {"seed": seed, "scope": scope, "arm": arm, "config": cfgd.to_dict(), "rows": rows,
           "definitions": {"clamp": "steps with >= 1 element whose code round(v * (1/s)) + z of the value v entering "
                                    "the quantiser (dither included) is outside [-128, 127] (the clamp acts)",
                           "range": "steps with >= 1 element whose undithered value is outside the representable "
                                    "range [(-128 - z) s, (127 - z) s]",
                           "max_excess_*_lsb": "largest distance beyond the representable edge, undithered value, "
                                               "in LSB (negative: never beyond)"},
           "extension": extension_mark()}
    jdump(res, seed_dir(seed) / scope / f"{arm}_clip.json")
    return res


def stage_hidden(seed: int, scope: str, arm: str, data: Data, replay: str) -> dict:
    """Hidden-layer diagnostics of one replay (extension 3): per hidden unit, the fraction of steps with |tanh| > 0.99
    and > 0.999 in the float model (float64 tanh of fc1(phi)), and for the arm's cell (batch 1, the replay's own
    dither draws; the loss net reads phi only, so no state is needed) the mean over the replay of the quantised tanh
    output minus (a) the exact tanh of the cell's own (quantised) fc1 output = the DC rounding offset of the tanh
    output quantiser, (b) the float model's tanh; and the fraction of steps on the codes -128 / +127."""
    import copy

    if scope != "head_float":
        raise ValueError("hidden diagnostics: head_float only")
    pid_s, init = replay.split("/")
    pid = assert_not_gate(int(pid_s))
    base = load_base(seed)
    split = l2_split(seed, base.cfg)
    qm, qp, cfgd, cell, _ = arm_cell(seed, scope, arm, base, split, data)
    if cell.m != 1:
        raise ValueError("hidden diagnostics need one hidden copy")
    inp = data.inp(pid)
    T = len(inp.phi)
    block, _ = cell.dither_blocks(pid, init, T)
    net = copy.deepcopy(base.net).double()
    with torch.no_grad():
        tf = torch.tanh(net.loss.fc1(torch.as_tensor(inp.phi.astype(np.float64)))).numpy()     # [T, H]
    H = tf.shape[1]
    s_t, z_t = cell.scale64["loss_tanh"], cell.zp["loss_tanh"]
    sum_own, sum_q, sum_t = np.zeros(H), np.zeros(H), np.zeros(H)
    at_hi, at_lo = np.zeros(H), np.zeros(H)
    for i in range(T):
        u = None if block is None else torch.from_numpy(block[i])
        t, hq = cell.loss_hidden(torch.from_numpy(inp.phi[i:i + 1]), u)
        t64, q64 = t.double().numpy()[0], hq.double().numpy()[0]
        sum_own += q64 - t64
        sum_q += q64
        sum_t += t64
        code = np.rint(q64 / s_t) + z_t
        at_hi += code >= 127
        at_lo += code <= -128
    units = []
    for j in range(H):
        units.append({"unit": j, "frac_abs_tanh_gt_0p99": float((np.abs(tf[:, j]) > 0.99).mean()),
                      "frac_abs_tanh_gt_0p999": float((np.abs(tf[:, j]) > 0.999).mean()),
                      "frac_tanh_gt_0p99": float((tf[:, j] > 0.99).mean()),
                      "frac_tanh_lt_m0p99": float((tf[:, j] < -0.99).mean()),
                      "mean_q_minus_own_tanh": float(sum_own[j] / T),
                      "mean_q_minus_own_tanh_lsb": float(sum_own[j] / T / s_t),
                      "mean_q_minus_float_tanh": float(sum_q[j] / T - tf[:, j].mean()),
                      "mean_own_tanh_minus_float_tanh": float(sum_t[j] / T - tf[:, j].mean()),
                      "frac_code_max": float(at_hi[j] / T), "frac_code_min": float(at_lo[j] / T)})
    res = {"seed": seed, "scope": scope, "arm": arm, "replay": f"{pid}/{init}", "T": T,
           "tanh_qparams": [s_t, z_t], "config": cfgd.to_dict(), "units": units,
           "sum_over_units": {"mean_q_minus_own_tanh": float(sum_own.sum() / T),
                              "mean_q_minus_float_tanh": float(sum_q.sum() / T - tf.mean(0).sum())},
           "extension": extension_mark()}
    jdump(res, seed_dir(seed) / scope / f"hidden_{arm}_{pid}-{init}.json")
    log(f"s{seed} hidden {arm} {pid}/{init}: units with |tanh|>0.99 on >10 % of steps "
        f"{[u['unit'] for u in units if u['frac_abs_tanh_gt_0p99'] > 0.1]}; sum over units of the mean (q - own tanh) "
        f"{res['sum_over_units']['mean_q_minus_own_tanh']:+.5f}")
    return res


def stage_dev(seed: int, scope: str, arms: list[str], data: Data, threads: int) -> list[dict]:
    base = load_base(seed)
    refy = ensure_reference(seed, data, base)
    split = l2_split(seed, base.cfg)
    out = []
    for arm in arms_for(scope, arms):
        out.append(run_arm(seed, scope, arm, data, base, refy, split, threads))
    return out


def stage_attrib(seed: int, scope: str, arm: str, data: Data, replay: str | None = None) -> dict:
    """Reference float64 cell with the arm's outputs in ``swap`` (same dither stream), on the arm's worst replay
    (or on ``replay`` = 'pid/init')."""
    base = load_base(seed)
    refy = ensure_reference(seed, data, base)
    res_arm = jload(arm_paths(seed, scope, arm)[0])
    pid_s, init = (replay or res_arm["summary"]["worst_max_abs_diff_replay"]).split("/")
    pid = assert_not_gate(int(pid_s))
    split = l2_split(seed, base.cfg)
    qm, _, _, cell, _ = arm_cell(seed, scope, arm, base, split, data)
    f64 = se.torch_cell_fn(base, torch.float64)
    ref = m55(base)
    inp = data.inp(pid)
    T = len(inp.phi)
    y0 = inp.y[0] if init == "oracle" else None
    block, extra = cell.dither_blocks(pid, init, T)
    yr = refy[f"{pid}_{init}"]
    out = []
    for swap in (("P",), ("g",), ("rho",), ("P", "g"), ("P", "g", "rho")):
        counter = [0]

        def step(feeds, swap=swap, counter=counter):
            i = counter[0]
            counter[0] += 1
            a = f64(feeds)
            b = cell.step(feeds["phi"], feeds["state_tokens"], None if block is None else block[i],
                          None if extra is None else extra[i])
            a.update({k: b[k] for k in swap})
            return a

        y = se.replay_profile(step, ref, inp.phi, inp.temps, init, y0).records["y"]
        m = metrics(inp.y[:, 0], yr, y)
        out.append({"swapped": list(swap), "max_abs_diff": m["max_abs_diff"], "mean_diff": float((y - yr)[:, 0].mean()),
                    "trend_k": m["trend_k"], "d_linf": m["d_linf"]})
        log(f"s{seed} {scope} {arm} attribution {pid}/{init} swap {'+'.join(swap)}: |dy|inf {m['max_abs_diff']:.3f} K, "
            f"trend {m['trend_k']:+.3f} K")
    res = {"seed": seed, "scope": scope, "arm": arm, "replay": f"{pid}/{init}", "rows": out,
           "replay_choice": "given" if replay else "the arm's worst dev replay",
           **({"extension": extension_mark()} if arm in EXT_ARMS else {}),
           "arm_on_that_replay": next(r for r in res_arm["rows"] if r["pid"] == pid and r["init"] == init)["max_abs_diff"]}
    jdump(res, seed_dir(seed) / scope / f"{arm}_attribution.json")
    return res


# ------------------------------------------------------------------------------------------------
# report
# ------------------------------------------------------------------------------------------------
def collect() -> dict:
    res: dict[str, Any] = {"seeds": {}}
    for sd in sorted(OUT.glob("s*")):
        if not sd.is_dir():
            continue
        seed = int(sd.name[1:])
        e: dict[str, Any] = {"check": jload(sd / "check.json") if (sd / "check.json").exists() else None,
                             "arms": {}, "attribution": {}}
        for scope in SCOPES:
            for arm in ARMS:
                jp = arm_paths(seed, scope, arm)[0]
                if jp.exists():
                    e["arms"].setdefault(scope, {})[arm] = jload(jp)
                ap = sd / scope / f"{arm}_attribution.json"
                if ap.exists():
                    e["attribution"].setdefault(scope, {})[arm] = jload(ap)
                hp = sorted((sd / scope).glob(f"hidden_{arm}_*.json"))
                for h in hp:
                    e.setdefault("hidden", {}).setdefault(scope, {}).setdefault(arm, {})[
                        h.stem.split("_", 2)[2]] = jload(h)
                cp = sd / scope / f"{arm}_clip.json"
                if cp.exists():
                    e.setdefault("clipping", {}).setdefault(scope, {})[arm] = jload(cp)
        res["seeds"][seed] = e
    return res


def fnum(x: float, nd: int = 3) -> str:
    return f"{x:.{nd}f}"


def failing(rows: list[dict]) -> list[str]:
    """Replays failing the promotion rule, with the failed criteria."""
    out = []
    for r in rows:
        why = [n for n, bad in (("diff", r["max_abs_diff"] > PROMO["max_abs_diff"]),
                                ("trend", abs(r["trend_k"]) > PROMO["trend"]), ("dLinf", r["d_linf"] > PROMO["d_linf"]))
               if bad]
        if why:
            out.append(f"{r['pid']}/{r['init']} ({'+'.join(why)})")
    return out


def extensions_of(c: dict) -> list[dict]:
    marks: dict[str, dict] = {}
    for seed, e in c["seeds"].items():
        for scope, arms in e.get("arms", {}).items():
            for arm, x in arms.items():
                if "extension" in x:
                    m = marks.setdefault(x["extension"], {"mark": x["extension"], "arms": set(),
                                                                         "seeds": set(), "scope": scope})
                    m["arms"].add(arm)
                    m["seeds"].add(int(seed))
    return [{"mark": v["mark"], "scope": v["scope"], "arms": [a for a in ARMS if a in v["arms"]],
             "seeds": sorted(v["seeds"])} for v in marks.values()]


def stage_report(not_run: list[str], not_run_append: list[str] | None = None) -> dict:
    if not not_run and REPORT_JSON.exists():                 # keep the recorded list unless a new one is given
        not_run = list(jload(REPORT_JSON).get("not_run", []))
    not_run = list(not_run) + [x for x in (not_run_append or []) if x not in not_run]
    c = collect()
    meta = {
        "step": 19, "plan": "§41", "what": "development read of the int8 emulation arms (never a gate read)",
        "generated": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "script": "scripts/19_int8_dither.py",
        "dev_ids": list(DEV_IDS), "inits": list(INITS), "gate_ids_refused_by_guard": sorted(GATE_IDS),
        "reference": "torch float64 export cell (sfan_export.torch_cell_fn) + fp64 M55 update (M55Reference), "
                     "computed by this bench on the dev replays",
        "promotion_rule": PROMO, "gate_thresholds": GATE,
        "dither": {"generator": "xorshift32 (13, 17, 5), state0 = fmix32(seed) (murmur3 finaliser)",
                   "seed_rule": "19 + 1000 * profile_id + init_index (oracle 0, cold 1)",
                   "uniform": "u = (x >> 8) * 2^-24 - 0.5 in [-0.5, 0.5 - 2^-24], float32 exact",
                   "applied": "fq(x + u * amp * scale) before the rounding of the dithered quantiser (non-subtractive)",
                   "per_step_layout": "one draw per element of every fake-quant point, qat.ACT_TENSORS order, every "
                                      "step (178 per step), whether or not the arm dithers that point"},
        "levers": LEVERS, "not_run": not_run,
        "extensions": extensions_of(c),
        "extension_definitions": {
            "E7m2/E7m4": "E5 with the loss net's hidden layer duplicated m = 2 / 4 times: same fc1 weights, independent "
                         "dither at each copy's fc1 output (copy 0: the canonical per-step draws; copy c >= 1: an "
                         "extra xorshift32 stream, seed = replay seed + 100 c, 16 draws per step), each copy's tanh "
                         "output fake-quantised as before (undithered), fc2 reads the mean of the m quantised hidden "
                         "vectors (= fc2 over the concatenation with weights / m; int32 biases of the int8 cell kept)",
            "E8": "E5 with the float head reading the float phi (not the dequantised dithered phi)",
            "E78": "E7 (m = 4) + E8",
            "E5r": "E5 with the dither width of every Gemm-output element set per row to k LSB_w / s_z in LSB of the "
                   "output tensor, LSB_w = max|W_row| / 127 (the row's int8 weight step), s_z = the output tensor's "
                   "scale, k = the smallest integer giving a width in [1, 2); phi dither unchanged (1 LSB)",
            "E9": "E5 with safe quantiser ranges: /loss/Tanh out on the tanh codomain [-1, 1] (symmetric, scale 2/255, "
                  "zero point 0); /loss/fc1, /loss/fc2 and /sched/lin outputs on the min / max of the tensor over the "
                  "full trajectories of the 55 non-dev training profiles (float model) widened by 10 % of the span on "
                  "each side; phi unchanged; fc2's int32 bias re-quantised with the new input scale",
            "E98": "E9 + E8 (the float head reads the float phi)",
            "E10": "E9 with the hidden tanh output quantiser on (scale 1/127, zero point 0), so that the codes +-127 "
                   "are exactly +-1 (representable [-1.0079, 1]); fc2's int32 bias re-quantised with that scale; "
                   "everything else as E9 (safe pre-activation ranges, phi unchanged, L1 + L3 + L4 + L5, 1-LSB "
                   "dither)",
            "E108": "E10 + E8 (the float head reads the float phi)"},
    }
    out = {**meta, **c}
    jdump(out, REPORT_JSON)
    REPORT_MD.write_text(render_md(out), encoding="utf-8")
    log(f"report: {rel(REPORT_JSON)}, {rel(REPORT_MD)}")
    return out


def _clip_agg(rows: list[dict]) -> dict[str, dict]:
    agg: dict[str, dict] = {}
    for rr in rows:
        for k, v in rr["points"].items():
            g = agg.setdefault(k, {"T": 0, "cl": 0, "cu": 0, "rl": 0, "ru": 0, "nl": 0, "nu": 0,
                                   "exl": -np.inf, "exu": -np.inf})
            g["T"] += v["steps"]
            g["cl"] += v["clamp_lower_steps"]
            g["cu"] += v["clamp_upper_steps"]
            g["rl"] += v["range_lower_steps"]
            g["ru"] += v["range_upper_steps"]
            g["nl"] += int(v["clamp_lower_steps"] > 0)
            g["nu"] += int(v["clamp_upper_steps"] > 0)
            g["exl"] = max(g["exl"], v["max_excess_lower_lsb"])
            g["exu"] = max(g["exu"], v["max_excess_upper_lsb"])
    return agg


def render_extension3(r: dict, ext: dict, a) -> None:
    """Extension 3: hidden-unit saturation and DC rounding offsets (E9 vs E10), E6 restated from the saved files."""
    scope = ext["scope"]
    a("**Hidden-layer diagnostics** (`hidden` stage; the loss net reads phi only, so these are computed step by step "
      "on the replay's phi with the replay's own dither draws, without the M55 state). Per hidden unit: fraction of "
      "steps with |tanh| > 0.99 and > 0.999 in the float model (float64 tanh of fc1(phi)); for E9 and E10 the mean "
      "over the replay of the quantised tanh output minus the exact tanh of the cell's own fc1 output (the DC rounding "
      "offset of the tanh output quantiser, also in LSB of that quantiser) and minus the float model's tanh; fraction "
      "of steps on the edge codes +127 / -128.")
    a("")
    for seed, e in sorted(r["seeds"].items(), key=lambda kv: int(kv[0])):
        hid = e.get("hidden", {}).get(scope, {})
        reps = sorted({rp for arm in hid for rp in hid[arm]})
        for rp in reps:
            arms = [arm for arm in ("E9", "E10") if rp in hid.get(arm, {})]
            if not arms:
                continue
            first = hid[arms[0]][rp]
            a(f"Seed {seed}, replay {first['replay']} ({first['T']} steps); tanh quantiser " + ", ".join(
                f"{arm} ({hid[arm][rp]['tanh_qparams'][0]:.6g}, {hid[arm][rp]['tanh_qparams'][1]})" for arm in arms) + ":")
            a("")
            head = "| unit | float \\|tanh\\| > 0.99 | float \\|tanh\\| > 0.999 | " + " | ".join(
                f"{arm} mean(q − own tanh) (LSB) | {arm} mean(q − float tanh) | {arm} on +127 / −128" for arm in arms) + " |"
            a(head)
            a("|---|---|---|" + "---|---|---|" * len(arms))
            for j, u0 in enumerate(first["units"]):
                cells = []
                for arm in arms:
                    u = hid[arm][rp]["units"][j]
                    cells.append(f"{u['mean_q_minus_own_tanh']:+.5f} ({u['mean_q_minus_own_tanh_lsb']:+.3f}) | "
                                 f"{u['mean_q_minus_float_tanh']:+.5f} | {u['frac_code_max']:.3f} / {u['frac_code_min']:.3f}")
                a(f"| {j} | {u0['frac_abs_tanh_gt_0p99']:.3f} | {u0['frac_abs_tanh_gt_0p999']:.3f} | " + " | ".join(cells) + " |")
            a("| sum over units | | | " + " | ".join(
                f"{hid[arm][rp]['sum_over_units']['mean_q_minus_own_tanh']:+.5f} | "
                f"{hid[arm][rp]['sum_over_units']['mean_q_minus_float_tanh']:+.5f} | " for arm in arms) + " |")
            a("")
    a("**E6 restated from the saved files** (`models/export/step19/s<seed>/head_float/E6.json`, unchanged since "
      "the first dev run):")
    a("")
    a("| seed | worst ΔL∞ K | worst ‖Δŷ_pm‖∞ K (replay) | worst \\|trend\\| K (replay) | worst growth K | promotion | "
      "replays passing | failing replays |")
    a("|---|---|---|---|---|---|---|---|")
    for seed, e in sorted(r["seeds"].items(), key=lambda kv: int(kv[0])):
        x = e.get("arms", {}).get(scope, {}).get("E6")
        if not x:
            continue
        sm = x["summary"]
        a(f"| {seed} | {fnum(sm['worst_d_linf'])} | {fnum(sm['worst_max_abs_diff'])} ({sm['worst_max_abs_diff_replay']}) | "
          f"{fnum(sm['worst_abs_trend_k'])} ({sm['worst_trend_replay']}) | {fnum(sm['worst_growth_k'])} | "
          f"{'pass' if sm['promotion_pass'] else 'fail'} | {sm['n_promo_pass']}/14 | {', '.join(failing(x['rows'])) or '—'} |")
    a("")
    a("E6 emulation vs a software tanh with a dithered software quantiser: the emulation takes the int8 fc1 output "
      "(dithered, L3), dequantises it, computes tanh in float32 (torch), adds u · s, rounds as torch's fake-quant "
      "(x · (1/s), half to even) and then clamps to [-128, 127] (the dither enters before the clamp), with the PTQ "
      "file's /loss/Tanh (scale, zero point) — the same operations in the same order as that realisation; a difference "
      "can only come from the M55's tanhf vs torch's float32 tanh (ulp level) and from a division instead of the "
      "reciprocal multiplication in the M55 rounding.")
    a("")


def render_extension2(r: dict, ext: dict, a) -> None:
    """Extension 2: the clipping diagnosis, the E9 ranges, E9 / E98 clipping."""
    scope = ext["scope"]
    order = [k for k in CLIP_POINTS]
    a("**Where E6's dither enters.** In `DitherCell._fq_vec` the dither is added to the tensor before "
      "`torch.fake_quantize_per_tensor_affine`, whose clamp to [-128, 127] applies to the dithered value: the E6 dither "
      "at /loss/Tanh out does not bypass the clamp (counts below, E6 seed 2).")
    a("")
    a("**Clipping counters** (`clip` stage: the arm's 14 dev replays again with counters on; every counted replay "
      "reproduced the saved predictions of the arm bit for bit). 'clamp' = steps with at least one element whose int8 "
      "code round(v · (1/s)) + z of the value v entering the quantiser (dither included) lies outside [-128, 127], i.e. "
      "the clamp acts; 'range' = steps with at least one element whose undithered value lies beyond the representable "
      "edge (−128 − z)·s or (127 − z)·s (a value less than ½ LSB beyond the edge still rounds to the edge code); "
      "'max excess' = the largest distance of an undithered value beyond the edge, in LSB. P and g have no "
      "quantiser under L4.")
    a("")
    for seed, e in sorted(r["seeds"].items(), key=lambda kv: int(kv[0])):
        cl = e.get("clipping", {}).get(scope, {})
        for arm in ("E5", "E6", "E9"):
            x = cl.get(arm)
            if not x:
                continue
            agg = _clip_agg(x["rows"])
            a(f"Seed {seed}, {arm}, all 14 dev replays ({agg[order[0]]['T']} steps):")
            a("")
            a("| point | (scale, zp) | representable | clamp lower steps (fraction) | clamp upper steps (fraction) | "
              "replays with clamp lower / upper | range lower steps | range upper steps (fraction) | max excess lower / "
              "upper LSB |")
            a("|---|---|---|---|---|---|---|---|---|")
            rr0 = x["rows"][0]["points"]
            for k in order:
                if k not in agg:
                    continue
                g = agg[k]
                v0 = rr0[k]
                a(f"| {k} | ({v0['scale']:.6g}, {v0['zero_point']}) | [{v0['representable'][0]:.4f}, "
                  f"{v0['representable'][1]:.4f}] | {g['cl']} ({g['cl'] / g['T']:.2e}) | {g['cu']} ({g['cu'] / g['T']:.2e}) "
                  f"| {g['nl']} / {g['nu']} | {g['rl']} | {g['ru']} ({g['ru'] / g['T']:.2e}) | "
                  f"{max(g['exl'], 0):.2f} / {max(g['exu'], 0):.2f} |")
            a("")
            if arm == "E5":
                a(f"Seed {seed}, E5, per replay: clamp steps / range steps, lower | upper edge:")
                a("")
                a("| replay | T | " + " | ".join(f"{k} lower | {k} upper" for k in order if k in agg) + " |")
                a("|---|---|" + "---|---|" * sum(1 for k in order if k in agg))
                for rr in x["rows"]:
                    pts = rr["points"]
                    a(f"| {rr['pid']}/{rr['init']} | {rr['T']} | " + " | ".join(
                        f"{pts[k]['clamp_lower_steps']}/{pts[k]['range_lower_steps']} | "
                        f"{pts[k]['clamp_upper_steps']}/{pts[k]['range_upper_steps']}" for k in order if k in pts) + " |")
                a("")
            if int(seed) == 2:
                for rr in x["rows"]:
                    if rr["pid"] == 12:
                        pts = rr["points"]
                        a(f"Seed 2, {arm}, {rr['pid']}/{rr['init']} ({rr['T']} steps): " + "; ".join(
                            f"{k} clamp {pts[k]['clamp_lower_steps']} lower / {pts[k]['clamp_upper_steps']} upper, range "
                            f"{pts[k]['range_lower_steps']} / {pts[k]['range_upper_steps']}" for k in order if k in pts) + ".")
                a("")
    a("**E9 ranges** (scale, zero point) against the PTQ file: /loss/Tanh out on [-1, 1] (scale 2/255, zero point 0); "
      "fc1 / fc2 / sched.lin outputs on the min / max over the full trajectories of the 55 non-dev training profiles "
      "(float model, float64; the loss and schedule nets read phi only, so oracle-lsq and cold trajectories give the "
      "same tensors) widened by 10 % of the span on each side, onnxruntime's MinMax rule; phi unchanged. The fc2 int32 "
      "bias is re-quantised with the new /loss/Tanh scale.")
    a("")
    a("| seed | point | PTQ (scale, zp) | PTQ representable | 55-profile trajectory range | widened | E9 (scale, zp) | "
      "E9 representable |")
    a("|---|---|---|---|---|---|---|---|")
    for seed, e in sorted(r["seeds"].items(), key=lambda kv: int(kv[0])):
        x = e.get("arms", {}).get(scope, {}).get("E9")
        if not x or "e9_ranges" not in x:
            continue
        for k in ("loss_fc1", "loss_tanh", "loss_fc2", "sched_lin"):
            v = x["e9_ranges"]["points"][k]
            pr = v.get("pool_range")
            a(f"| {seed} | {k} | ({v['ptq_qparams'][0]:.6g}, {v['ptq_qparams'][1]}) | "
              f"[{v['ptq_representable'][0]:.4f}, {v['ptq_representable'][1]:.4f}] | "
              f"{'[%.4f, %.4f]' % tuple(pr) if pr else '—'} | [{v['widened'][0]:.4f}, {v['widened'][1]:.4f}] | "
              f"({v['qparams'][0]:.6g}, {v['qparams'][1]}) | [{v['representable'][0]:.4f}, {v['representable'][1]:.4f}] |")
    a("")
    a("E98 reads the same loss and schedule quantisers as E9 (the float head does not feed them), so its clipping "
      "counts there equal E9's; E98 was not run through the `clip` stage.")
    a("")


def render_md(r: dict) -> str:
    L: list[str] = []
    a = L.append
    a("# Step 19 — int8 emulation arms on the development profiles (plan §41; dev read, not a gate read)")
    a("")
    a(f"Generated {r['generated']} by `scripts/19_int8_dither.py`; machine-readable record "
      "`reports/step19_int8_dither_dev.json`; per-step predictions in `models/export/step19/` (git-ignored).")
    a("")
    a("## What was run")
    a("")
    a(f"* Development profiles {list(r['dev_ids'])} (fold-C training profiles), oracle-lsq and cold init = 14 replays "
      f"per arm. The loader guard refuses the gate profiles {r['gate_ids_refused_by_guard']}.")
    a("* Reference: " + r["reference"] + ".")
    a("* Test cell: the step-7c fake-quant cell (`qat.QATStepNet`, Q/DQ points and (scale, zero-point) of the step-7b "
      "PTQ file of the scope; per-channel int8 weights, int32 biases) evaluated by `thermal.export.dither.DitherCell` "
      "with the arm's levers; the same fp64 M55 update. In head_float the single phi quantiser feeds the loss net, "
      "the schedule and the float head (as in the PTQ file), so the phi dither of L1 also reaches the float head; "
      "the tokens are float there.")
    d = r["dither"]
    a(f"* Dither: {d['generator']}; seed {d['seed_rule']}; {d['uniform']}; {d['applied']}; {d['per_step_layout']}.")
    a("* Levers: L1 dither at the input quantisers (phi; + state tokens in the full scope). L2 token split (full scope): "
      "loss tokens and boundary tokens with their own per-tensor (scale, zero-point). L3 dither at every Gemm output. "
      "L4 output nonlinearities of P, g (+ rho in the full scope) in float64 on the dequantised int8 pre-activation, "
      "the output quantisers removed. L5 weights per-channel symmetric 16-bit (emulation of W_hi + W_lo/128), int32 "
      "biases of the int8 cell kept. E6 = E5 + dither at every remaining fake-quant point (hidden-layer outputs, Add, mu).")
    a(f"* Promotion rule (every dev replay): ‖Δŷ_pm‖∞ ≤ {PROMO['max_abs_diff']} K, |OLS trend × duration| ≤ "
      f"{PROMO['trend']} K, ΔL∞ ≤ {PROMO['d_linf']} K. Gate thresholds beside: {GATE['max_abs_diff']} / "
      f"{GATE['trend']} / {GATE['d_linf']} K. Growth = |mean of the last hour| − |mean of the first hour| of Δŷ_pm.")
    a("")
    for seed, e in sorted(r["seeds"].items(), key=lambda kv: int(kv[0])):
        ch = e.get("check")
        a(f"## Seed {seed}")
        a("")
        if ch:
            a(f"### Row check (epoch 0, {ch['rows']['n']} dev rows from profiles {ch['rows']['profiles']})")
            a("")
            a("| scope | output | ORT vs QATStepNet max (LSB or abs) | rows > ½ LSB | ORT vs DitherCell E0 max | DitherCell E0 vs QATStepNet max abs |")
            a("|---|---|---|---|---|---|")
            for scope, s in ch["scopes"].items():
                for k, v in s["ort_vs_qatstepnet"].items():
                    w = s["ort_vs_dithercell_E0"][k]
                    fmt = lambda x: (f"{x['max_lsb']:.3g} LSB" if x["max_lsb"] is not None else f"{x['max_abs']:.2e}")  # noqa: E731
                    a(f"| {scope} | {k} | {fmt(v)} | {v['rows_differing']} / {v['n']} | {fmt(w)} | "
                      f"{s['dithercell_E0_vs_qatstepnet_max_abs'][k]:.1e} |")
            a("")
            for scope, eq in ch.get("replay_equivalence", {}).items():
                per = {}
                for rr in eq["rows"]:
                    for k, v in rr["steps_per_output"].items():
                        per[k] = per.get(k, 0) + v
                mxl = {}
                for rr in eq["rows"]:
                    for k, v in rr["max_per_output"].items():
                        if rr["max_unit"][k] == "LSB":
                            mxl[k] = max(mxl.get(k, 0.0), v)
                nc = eq.get("node_check_on_differing_steps") or {}
                a(f"Replay-level equivalence, {scope}: ORT-driven replays of the PTQ file on the 14 dev replays with the "
                  f"E0 torch cell evaluated on the same feeds at every step: {eq['total_steps_with_int8_output_diff']} of "
                  f"{eq['total_steps']} steps with an int8 output differing by ≥ ½ LSB (steps per output {per}; max "
                  f"per output in LSB {{{', '.join(f'{k}: {v:.0f}' for k, v in mxl.items())}}}). On those steps' feeds "
                  f"({nc.get('n_rows', 0)} rows): Gemm / Tanh / Sigmoid / Add outputs whose int8 rounding flips between "
                  f"torch's op and ORT's {nc.get('ops_with_q_flips', {})}; quantisers where torch's reciprocal-multiply "
                  f"rounding of ORT's own input differs from ORT {nc.get('quantizers_with_mismatch', {})}.")
                a("")
            ref = ch["reference"]["equiv"]
            a(f"Reference replays vs `SFAN.forward_profiles` float64: max |Δ| "
              f"{max(x['replay_vs_forward_profiles_f64_max_abs'] for x in ref):.2e} K over the 14 dev replays.")
            a("")
            sp = ch["l2_split"]
            a(f"L2 token split: boundary-token range {np.round(sp['boundary_range'], 4).tolist()} (from `{sp['source']}`, "
              f"the 62-profile step-7b pool, dev included) -> (scale, zp) {sp['boundary_qparams']}, representable "
              f"{np.round(sp['boundary_representable'], 4).tolist()}; loss tokens on {sp['loss_range_used']} -> "
              f"{sp['loss_qparams']}. The per-tensor state_tokens (scale, zp) of the PTQ file are "
              f"{ch['scopes']['full_int8']['qparams']['state_tokens']}.")
            if "pool_55_nondev" in sp:
                p55 = sp["pool_55_nondev"]
                a(f"For the record, the 55 non-dev training profiles ({p55['n_rows']} pool rows): boundary-token range "
                  f"{np.round(p55['boundary_range'], 4).tolist()}, loss tokens {np.round(p55['loss_range'], 4).tolist()}.")
            a("")
        for scope, arms in e.get("arms", {}).items():
            a(f"### {scope} (seed {seed})")
            a("")
            a("| arm | levers | dithered points | amp (LSB) | worst ΔL∞ K | worst ‖Δŷ_pm‖∞ K (replay) | worst \\|trend\\| K "
              "(replay) | worst growth K | promotion (0.15/0.05/0.10) | replays passing | gate thresholds (0.3/0.1/0.2) |")
            a("|---|---|---|---|---|---|---|---|---|---|---|")
            for arm in ARMS:
                if arm == "E2" and scope == "head_float" and "E1" in arms:
                    a("| E2 | = E1 (L2 does not apply: the tokens feed only the float head) | | | | | | | | | |")
                    continue
                if arm not in arms:
                    continue
                x = arms[arm]
                s, cf = x["summary"], x["config"]
                lev = x["levers"] + (f" ({x['extension']})" if "extension" in x else "")
                amp_txt = ("per row, see E5r widths" if cf.get("amp_rows") else cf["amp_lsb"]) if cf["dither_points"] else "—"
                a(f"| {arm} | {lev} | {', '.join(cf['dither_points']) or '—'} | {amp_txt} | "
                  f"{fnum(s['worst_d_linf'])} | {fnum(s['worst_max_abs_diff'])} ({s['worst_max_abs_diff_replay']}) | "
                  f"{fnum(s['worst_abs_trend_k'])} ({s['worst_trend_replay']}) | {fnum(s['worst_growth_k'])} | "
                  f"{'pass' if s['promotion_pass'] else 'fail'} | {s['n_promo_pass']}/14 | "
                  f"{'pass' if s['gate_thresholds_pass_all'] else 'fail'} ({s['n_gate_thresholds_pass']}/14) |")
            a("")
            if "E0" in arms:
                e0 = arms["E0"]
                a(f"E0 anchor: ORT replay of `{e0['ptq_file']}` vs the E0 torch replay, max |Δŷ| over the 14 replays "
                  f"{e0['ort_ptq_vs_E0_max_abs']:.2e} K; ORT PTQ vs reference worst ‖Δŷ_pm‖∞ "
                  f"{e0['ort_ptq_summary']['worst_max_abs_diff']:.3f} K, worst |trend| "
                  f"{e0['ort_ptq_summary']['worst_abs_trend_k']:.3f} K, worst ΔL∞ {e0['ort_ptq_summary']['worst_d_linf']:.3f} K.")
                a("")
            ids = [f"{p}/{i[0]}" for i in INITS for p in DEV_IDS]
            for key, title in (("max_abs_diff", "‖Δŷ_pm‖∞ K"), ("trend_k", "OLS trend × duration K"),
                               ("d_linf", "ΔL∞ K"), ("growth_k", "no-growth reading |last h| − |first h| K")):
                a(f"Per replay, {title} (o = oracle-lsq, c = cold):")
                a("")
                a("| arm | " + " | ".join(ids) + " |")
                a("|---|" + "---|" * len(ids))
                for arm in ARMS:
                    if arm not in arms:
                        continue
                    byk = {f"{rr['pid']}/{rr['init'][0]}": rr[key] for rr in arms[arm]["rows"]}
                    a(f"| {arm} | " + " | ".join(f"{byk[i]:+.3f}" if key in ("trend_k", "growth_k") else f"{byk[i]:.3f}"
                                                for i in ids) + " |")
                a("")
            clip = []
            for arm, x in arms.items():
                grp: dict[str, list] = {}
                for rr in x["rows"]:
                    for nm, v in rr["inputs"].items():
                        if v.get("clip_pre") or v.get("clip_possible_dithered"):
                            grp.setdefault(nm, []).append((rr, v))
                for nm, lst in grp.items():
                    pre = sum(1 for _, v in lst if v["clip_pre"])
                    lo = min(v["min"] for _, v in lst)
                    hi = max(v["max"] for _, v in lst)
                    rep = np.round(lst[0][1]["representable"], 4).tolist()
                    clip.append(f"{arm} {nm}: {len(lst)}/{len(x['rows'])} replays ({pre} before dither, the others only "
                                f"reachable with the ±{x['config']['amp_lsb'] / 2:g}-LSB dither); extremes [{lo:.4f}, "
                                f"{hi:.4f}] vs representable {rep}")
            a("Input clipping on the dev replays (an int8 input code outside [-128, 127] before dither, or reachable "
              "with the dither): " + ("none." if not clip else "; ".join(clip) + "."))
            a("")
            if scope == "full_int8":
                mx = {}
                for arm, x in arms.items():
                    for rr in x["rows"]:
                        for nm in ("tokens_boundary", "tokens_loss"):
                            if nm in rr["inputs"]:
                                v = rr["inputs"][nm]
                                lo, hi = mx.get(nm, (np.inf, -np.inf))
                                mx[nm] = (min(lo, v["min"]), max(hi, v["max"]))
                a("Token extremes over all dev replays of all arms: " + ", ".join(
                    f"{k} [{v[0]:.4f}, {v[1]:.4f}]" for k, v in mx.items()) + ".")
                a("")
        for scope, att in e.get("attribution", {}).items():
            for arm, x in att.items():
                a(f"### Attribution, {scope} {arm} (seed {seed}), replay {x['replay']} (the arm's worst; arm alone "
                  f"{x['arm_on_that_replay']:.3f} K)" + (f" — {x['extension']}" if "extension" in x else ""))
                a("")
                a("| outputs of the arm's cell swapped into the reference cell | ‖Δŷ_pm‖∞ K | mean Δŷ_pm K | trend K |")
                a("|---|---|---|---|")
                for rr in x["rows"]:
                    a(f"| {'+'.join(rr['swapped'])} | {rr['max_abs_diff']:.3f} | {rr['mean_diff']:+.3f} | {rr['trend_k']:+.3f} |")
                a("")
    for ext in r.get("extensions", []):
        a(f"## {ext['mark'][0].upper() + ext['mark'][1:]}: realizable extensions of E5 ({ext['scope']}, seeds "
          f"{ext['seeds']}; added to this record, every earlier row kept)")
        a("")
        for k, v in r.get("extension_definitions", {}).items():
            if set(k.split("/")) & set(ext["arms"]):
                a(f"* {k}: {v}.")
        a("")
        a("| seed | arm | worst ΔL∞ K | worst ‖Δŷ_pm‖∞ K (replay) | worst \\|trend\\| K (replay) | worst growth K | "
          "promotion | replays passing | failing replays (criterion) |")
        a("|---|---|---|---|---|---|---|---|---|")
        for seed, e in sorted(r["seeds"].items(), key=lambda kv: int(kv[0])):
            arms = e.get("arms", {}).get(ext["scope"], {})
            for arm in ["E5"] + ext["arms"]:
                if arm not in arms:
                    continue
                x = arms[arm]
                sm = x["summary"]
                f = failing(x["rows"])
                a(f"| {seed} | {arm}{'' if 'extension' in x else ' (comparator)'} | {fnum(sm['worst_d_linf'])} | "
                  f"{fnum(sm['worst_max_abs_diff'])} ({sm['worst_max_abs_diff_replay']}) | "
                  f"{fnum(sm['worst_abs_trend_k'])} ({sm['worst_trend_replay']}) | {fnum(sm['worst_growth_k'])} | "
                  f"{'pass' if sm['promotion_pass'] else 'fail'} | {sm['n_promo_pass']}/14 | {', '.join(f) or '—'} |")
        a("")
        if "E5r" in ext["arms"]:
            a("E5r per-row dither widths (LSB of the Gemm output tensor), per Gemm:")
            a("")
            a("| seed | Gemm output | rows | min width | max width | k (min–max) | LSB_w / s_z (min–max) | all in [1, 2) |")
            a("|---|---|---|---|---|---|---|---|")
            for seed, e in sorted(r["seeds"].items(), key=lambda kv: int(kv[0])):
                x = e.get("arms", {}).get(ext["scope"], {}).get("E5r")
                if not x:
                    continue
                for k, v in x["realizable_amplitudes"].items():
                    a(f"| {seed} | {k} | {len(v['widths'])} | {v['min_width']:.4f} | {v['max_width']:.4f} | "
                      f"{min(v['k'])}–{max(v['k'])} | {min(v['ratio']):.4f}–{max(v['ratio']):.4f} | {v['in_range']} |")
            a("")
        if "E10" in ext["arms"]:
            render_extension3(r, ext, a)
        if "E9" in ext["arms"]:
            render_extension2(r, ext, a)
    a("## Not run")
    a("")
    a(("* " + "\n* ".join(r["not_run"])) if r["not_run"] else "* nothing")
    a("")
    return "\n".join(L)


# ------------------------------------------------------------------------------------------------
def dry_run(args) -> None:
    print("step 19 dev bench -- dry run (no profile is read, no replay is run)")
    print(f"dev profiles {DEV_IDS} x inits {INITS}; gate profiles refused: {sorted(GATE_IDS)}")
    for g in sorted(GATE_IDS):
        try:
            assert_not_gate(g)
            print(f"  guard FAILED to refuse {g}")
        except GateProfileError:
            pass
    print("  guard refuses every gate id: yes")
    for seed in args.seeds:
        for p in (run_dir(seed) / "model.pt", ptq_file(seed, "head_float"), ptq_file(seed, "full_int8"),
                  calib_file(seed)):
            print(f"  s{seed} {'ok     ' if p.exists() else 'MISSING'} {rel(p)}")
    for scope in args.scope:
        for arm in arms_for(scope, args.arms):
            split = {"loss_qparams": (1 / 255, -128), "boundary_qparams": (0.0347, 23)}
            cfg = arm_config(arm, scope, split)          # E5r: widths computed from the model at run time
            print(f"  {scope:10s} {arm:5s} {levers_label(arm, scope):28s} {cfg.to_dict()}")
    print(f"stages {args.stages}; outputs under {rel(OUT)}; report {rel(REPORT_JSON)}, {rel(REPORT_MD)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", nargs="+", default=["check", "dev", "report"],
                    choices=["check", "dev", "attrib", "clip", "hidden", "report"])
    ap.add_argument("--scope", nargs="+", default=list(SCOPES), choices=list(SCOPES))
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--no-pool", action="store_true", help="check: skip the 55-profile token-range pool")
    ap.add_argument("--not-run", nargs="*", default=[], help="report: lines for the 'Not run' section (default: keep "
                                                             "the recorded list)")
    ap.add_argument("--not-run-append", nargs="*", default=[], help="report: lines appended to the recorded list")
    ap.add_argument("--replay", default=None, help="attrib: replay 'pid/init' (default: the arm's worst)")
    ap.add_argument("--extension-mark", default=None, help="label of the extension arms, e.g. 'extension' "
                                                           "(default: the process start time)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.extension_mark:
        EXTENSION_MARK[:] = [args.extension_mark]
    if args.dry_run:
        dry_run(args)
        return
    torch.set_num_threads(args.threads)
    data = Data() if set(args.stages) - {"report"} else None
    for seed in args.seeds:
        if "check" in args.stages:
            stage_check(seed, data, with_pool=not args.no_pool)
        if "dev" in args.stages:
            for scope in args.scope:
                stage_dev(seed, scope, args.arms, data, args.threads)
        if "attrib" in args.stages:
            for scope in args.scope:
                for arm in arms_for(scope, args.arms):
                    stage_attrib(seed, scope, arm, data, args.replay)
        if "hidden" in args.stages:
            if not args.replay:
                sys.exit("--stages hidden needs --replay pid/init")
            for scope in args.scope:
                for arm in arms_for(scope, args.arms):
                    stage_hidden(seed, scope, arm, data, args.replay)
        if "clip" in args.stages:
            for scope in args.scope:
                for arm in arms_for(scope, args.arms):
                    stage_clip(seed, scope, arm, data)
    if "report" in args.stages:
        stage_report(args.not_run, args.not_run_append)


if __name__ == "__main__":
    sys.exit(main())
