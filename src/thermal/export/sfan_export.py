"""SFAN deployment export (step 7b).

The deployed model is split in two (the specification "Size/mapping"):

* **NPU cell** (ONNX, ``thermal.models.sfan.SFANExportCell``): ``(phi [1,14], state_tokens [1, K(J+1)]) -> (P, g,
  rho, mu)``; exported with :func:`thermal.export.to_onnx.export_step_model`, quantised with
  :func:`thermal.export.quantize.quantize_qdq_int8` (scopes :data:`SCOPES`).
* **M55 part** (this module, numpy reference = C contract): feature front-end, pole computation, the delayed-injection
  state update in float64 (or float32 to measure the deadband), Foster spine, correction low-pass, outputs.

Per step t on the M55 (one NPU call per step; ``M55Reference``)::

    front-end   raw (u_d, u_q, i_d, i_q, n, T_c, T_a) -> slew limiter 1 K/step on T_c, T_a (y_-1 = x_0)
                -> derived channels (features.derived_channels) -> phi = x / physical scale  (float32 to the NPU)
    tokens      tok_k = [ s_k,1..J ; (b_k - T_c,t) / 20 K ]   from the PREVIOUS state, present T_c (float32)
    NPU         (P_2..J, g, rho, mu) = cell(phi_t, tok)
    poles       log a_k = -Ts exp(-(log tau0_k + beta g_k)),  k_k = -expm1(log a_k)   (never quantised)
    inputs      u_t = [ phi_t[i_s2], P_2..J ; T_b,t ],  T_b = T_c + sigma(eta) (T_a - T_c),   c_t = [r_max rho ; M_max mu]
    injection   u_in = u_prev, c_in = c_prev (delayed injection; first step: u_in = u_t, c_in = c_t)
    states      s_k,j += k_k (u_in,j - s_k,j);   b_k += k_k (u_in,J+1 - b_k);   cbar += k_r (c_in - cbar)
    outputs     y_o = sum_k pi_o,k b_k + sum_k,j R_o,k,j s_k,j + cbar_o   (o = pm, sw, st, sy);  margin = cbar_M
    pending     u_prev = u_t, c_prev = c_t

State layout (flat, :class:`StateLayout`, ``SFAN.state_from_flat`` order): ``[ s (K*J, k-major) | b (K, degC) | cbar
(Ncorr, K) | u_prev (J + 1) | c_prev (Ncorr) ]`` = 48 + 8 + 5 + 7 + 5 = 73 values for sfan_v3d, plus one flag
"pending valid" (False before the first step). Only ``s`` and ``b`` reach the NPU (as tokens); ``cbar`` and the
pending inputs of the delayed-injection form stay on the M55.

Constants (:func:`m55_constants`) are rounded to float32 once -- exactly what ``c_header`` writes -- and the numpy
reference computes with those rounded values, so the C code (which reads the header and computes in double)
reproduces the test vectors up to libm rounding.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import onnx
import torch

from thermal.data.features import (
    DEFAULT_OMEGA0_RPM,
    PHI_NAMES,
    PHYSICAL_LIMITS,
    RAW_INPUT_NAMES,
    feature_matrix,
    physical_limit_for,
)
from thermal.export.onnx_utils import QDQ_OPS, load, make_session, op_histogram
from thermal.export.verify_stateful_ort import (
    REFERENCE_MODE,
    ReplayResult,
    ort_step_fn,
    replay,
    stateful_replay,
    torch_step_fn,
)
from thermal.models.sfan import SFAN, OUTPUT_NAMES, SFANConfig, SFANExportCell, export_cell

#: Quantisation scopes of the sfan_v3d export cell (node-name regexes resolved on the preprocessed graph; keep in sync
#: with ``configs/export/n6.yaml`` -> ``sfan_export.scopes``). ``fp32`` = no quantisation (M55 reference build).
SCOPES: dict[str, tuple[str, ...]] = {
    "full_int8": (),                                  # every Gemm / Tanh / Sigmoid / Add int8
    "hybrid": (r"^/head/out_(rho|mu)/",),             # readout Gemms + rho/mu activations float (probe P1h analogue)
    "head_float": (r"^/head/",),                      # whole correction head float (fallback scope)
}
#: Attention version (P1b layout): attention + readout float, query projection int8 (probe P1h).
SCOPES_ATTENTION: dict[str, tuple[str, ...]] = {
    "full_int8": (),
    "hybrid": (r"^/head/(?!q_proj/)",),
}
INPUT_NAMES: tuple[str, str] = ("phi", "state_tokens")
RAW_SENSOR_NAMES: tuple[str, ...] = RAW_INPUT_NAMES       # u_d, u_q, i_d, i_q, motor_speed, coolant, ambient
DEGLITCH_SLEW_K: float = 1.0


# ------------------------------------------------------------------------------------------------
# model loading / export
# ------------------------------------------------------------------------------------------------
def load_sfan(run_dir: str | Path) -> SFAN:
    """Trained SFAN of a run folder (``model.pt`` = {state_dict, arch, config}) in eval mode, float32."""
    ck = torch.load(Path(run_dir) / "model.pt", weights_only=False, map_location="cpu")
    if ck.get("arch") != "sfan":
        raise ValueError(f"{run_dir}: not an SFAN run ({ck.get('arch')!r})")
    model = SFAN(SFANConfig.from_dict(ck["config"]))
    model.load_state_dict(ck["state_dict"])
    return model.eval()


def export_sfan_cell(model: SFAN, path: str | Path, check_samples: Mapping[str, np.ndarray] | None = None,
                     atol: float = 1e-5, affine: "InputAffine | None" = None):
    """Export the per-step cell of ``model`` with the specification recipe (``to_onnx.export_step_model``).

    ``check_samples`` = real ``{phi, state_tokens}`` rows (in the cell's input domain) for the ORT-vs-torch check
    (default: random U[-1, 1]). ``affine``: export the input-equalised cell (:func:`equalized_net`).
    Returns the ``ExportResult``.
    """
    from thermal.export.to_onnx import export_step_model

    cell = export_cell(model.net if affine is None else equalized_net(model.net, affine))
    ex = {"phi": torch.zeros(1, model.cfg.n_phi), "state_tokens": torch.zeros(1, cell.n_tokens)}
    return export_step_model(cell, ex, path, output_names=cell.output_names(), check_samples=check_samples,
                             atol=atol)


def compare_cell_to_stepnet(model: SFAN, samples: Mapping[str, np.ndarray], dtype: torch.dtype = torch.float64
                            ) -> float:
    """max |SFANExportCell - SFANStepNet| over ``samples`` (row by row, batch 1) in ``dtype``: proves the export
    reparametrisation (split readout, P1b permutation, zero-bias Gemm) is the trained function."""
    m = copy.deepcopy(model).to(dtype)
    cell = export_cell(m.net)
    phi = torch.as_tensor(np.asarray(samples["phi"]), dtype=dtype)
    tok = torch.as_tensor(np.asarray(samples["state_tokens"]), dtype=dtype)
    worst = 0.0
    with torch.no_grad():
        ref = [r for r in m.net(phi, tok) if r is not None]
        for i in range(phi.shape[0]):
            got = [o for o in cell(phi[i:i + 1], tok[i:i + 1]) if o is not None]
            for a, b in zip(ref, got):
                worst = max(worst, float((a[i:i + 1] - b).abs().max()))
    return worst


# ------------------------------------------------------------------------------------------------
# input equalisation (exact reparametrisation of the NPU inputs, a PTQ lever)
# ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class InputAffine:
    """Per-channel affine map of the two NPU inputs onto ~[-1, 1] (computed on the M55 before the NPU call)::

        x_npu = (x - offset) / scale        <=>        x = offset + scale * x_npu

    Folded exactly into the first layers of the cell (:func:`equalized_net`), so the float function is unchanged
    while every input channel uses the full int8 range of its (per-tensor) quantiser. Values are float32-rounded
    (the C header carries them)."""

    phi_offset: np.ndarray
    phi_scale: np.ndarray
    tok_offset: np.ndarray
    tok_scale: np.ndarray

    def phi(self, x: np.ndarray) -> np.ndarray:
        """Equalised phi (float64; cast to float32 for the NPU)."""
        return (np.asarray(x, dtype=np.float64) - self.phi_offset) / self.phi_scale

    def tokens(self, x: np.ndarray) -> np.ndarray:
        """Equalised state tokens (float64)."""
        return (np.asarray(x, dtype=np.float64) - self.tok_offset) / self.tok_scale

    def apply(self, samples: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """``{phi, state_tokens}`` sample set mapped into the NPU domain (float32)."""
        return {"phi": self.phi(samples["phi"]).astype(np.float32),
                "state_tokens": self.tokens(samples["state_tokens"]).astype(np.float32)}

    def constants(self) -> dict[str, np.ndarray]:
        """Header entries."""
        return {"npu_phi_offset": self.phi_offset, "npu_phi_scale": self.phi_scale,
                "npu_tok_offset": self.tok_offset, "npu_tok_scale": self.tok_scale}

    @staticmethod
    def from_constants(c: Mapping[str, Any]) -> "InputAffine | None":
        """The affine stored in a constants dict (None if absent)."""
        if "npu_phi_offset" not in c:
            return None
        g = lambda k: np.asarray(c[k], dtype=np.float64)  # noqa: E731
        return InputAffine(g("npu_phi_offset"), g("npu_phi_scale"), g("npu_tok_offset"), g("npu_tok_scale"))


def input_affine_from_pool(pool: Mapping[str, np.ndarray], K: int, J: int, margin: float = 0.1,
                           nonneg_phi: Sequence[str] = ("i_s2", "u_s2", "n2", "abs_n_u_s")) -> InputAffine:
    """Equalisation from a calibration pool: per phi channel the pool range widened by ``margin`` x span on both
    sides, clamped to the physical full scale [-1, 1] (and at 0 for the non-negative channels); loss tokens use
    their physical range [0, 1]; boundary tokens the widened pool range per pole."""
    phi = np.asarray(pool["phi"], dtype=np.float64)
    lo, hi = phi.min(0), phi.max(0)
    span = np.maximum(hi - lo, 1e-6)
    lo, hi = np.maximum(lo - margin * span, -1.0), np.minimum(hi + margin * span, 1.0)
    for n in nonneg_phi:
        i = PHI_NAMES.index(n)
        lo[i] = max(lo[i], 0.0)
    tok = np.asarray(pool["state_tokens"], dtype=np.float64)
    tlo, thi = np.zeros(tok.shape[1]), np.ones(tok.shape[1])
    bi = np.arange(K) * (J + 1) + J
    blo, bhi = tok[:, bi].min(0), tok[:, bi].max(0)
    bspan = np.maximum(bhi - blo, 1e-6)
    tlo[bi], thi[bi] = blo - margin * bspan, bhi + margin * bspan
    f = lambda a: np.asarray(a, dtype=np.float32).astype(np.float64)  # noqa: E731
    return InputAffine(f((lo + hi) / 2), f((hi - lo) / 2), f((tlo + thi) / 2), f((thi - tlo) / 2))


@torch.no_grad()
def equalized_net(net, affine: InputAffine):
    """Deep copy of a (dense-head) ``SFANStepNet`` whose first layers take the equalised inputs: for a layer
    W x + b reading x = o + h * x_npu, W <- W diag(h) and b <- b + W o (the bias-free token projection's W_tok o_tok
    goes into fc_phi's bias, both feed the same Add). Exact in exact arithmetic."""
    from thermal.models.sfan import DenseReadout, MaskedLinear

    n = copy.deepcopy(net)
    dt = next(n.parameters()).dtype
    o, h = (torch.as_tensor(a, dtype=torch.float64) for a in (affine.phi_offset, affine.phi_scale))
    ot, ht = (torch.as_tensor(a, dtype=torch.float64) for a in (affine.tok_offset, affine.tok_scale))

    def fold(lin, off, sc, bias_target=None):
        W = lin.weight.double() * (lin.mask.double() if isinstance(lin, MaskedLinear) else 1.0)
        shift = W @ off
        lin.weight.copy_((lin.weight.double() * sc[None, :]).to(dt))
        tgt = bias_target if bias_target is not None else lin
        tgt.bias.copy_((tgt.bias.double() + shift).to(dt))

    fold(n.loss.fc1, o, h)
    if n.sched is not None:
        fold(n.sched.lin, o, h)
    if n.head is not None:
        if not isinstance(n.head, DenseReadout):
            raise NotImplementedError("input equalisation is implemented for the dense readout (sfan_v3d)")
        fold(n.head.fc_phi, o, h)
        fold(n.head.fc_tok, ot, ht, bias_target=n.head.fc_phi)
    return n


# ------------------------------------------------------------------------------------------------
# constants (C header) and state layout
# ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class StateLayout:
    """Flat M55 state ``[s (K*J) | b (K) | cbar (n_corr) | u_prev (J + 1) | c_prev (n_corr)]``."""

    K: int
    J: int
    n_corr: int

    @property
    def parts(self) -> list[tuple[str, int, int, str]]:
        """(name, start, stop, meaning) per block."""
        K, J, C = self.K, self.J, self.n_corr
        sizes = [("s", K * J, "loss states s_k,j in [0, 1], k-major (index k*J + j)"),
                 ("b", K, "boundary states b_k in degC"),
                 ("cbar", C, "low-passed corrections in K (rows pm, sw, st, sy, margin)"),
                 ("u_prev", J + 1, "pending one-pole input of the previous step [P_1..J ; T_b] (delayed injection)"),
                 ("c_prev", C, "pending correction input of the previous step [r_max rho ; M_max mu]")]
        out, i = [], 0
        for name, n, what in sizes:
            out.append((name, i, i + n, what))
            i += n
        return out

    def slice(self, name: str) -> slice:
        """Slice of block ``name``."""
        for n, a, b, _ in self.parts:
            if n == name:
                return slice(a, b)
        raise KeyError(name)

    @property
    def n_state(self) -> int:
        """Total length (73 for sfan_v3d)."""
        return self.parts[-1][2]

    @property
    def n_tokens(self) -> int:
        """Width of the NPU token input K (J + 1)."""
        return self.K * (self.J + 1)


def f32(x: Any) -> np.ndarray:
    """Round to float32 and return as float64 (the value the C header carries)."""
    return np.asarray(x, dtype=np.float32).astype(np.float64)


def m55_constants(model: SFAN, deglitch_slew_k: float = DEGLITCH_SLEW_K,
                  limits: Mapping[str, float] = PHYSICAL_LIMITS, omega0_rpm: float = DEFAULT_OMEGA0_RPM,
                  round_float32: bool = True, affine: InputAffine | None = None) -> dict[str, Any]:
    """Ordered constants of the M55 part (header order); floats rounded to float32 (as written by ``c_header``;
    ``round_float32=False`` keeps the exact float64 values -- used to prove the reference equals ``SFAN.step``).

    The correction head is NOT here: in all three builds it is part of the generated network (int8 on the NPU or
    float SW epochs on the M55 inside the stedgeai runtime), never hand-written M55 code.
    """
    f32 = globals()["f32"] if round_float32 else (lambda v: np.asarray(v, dtype=np.float64))  # noqa: E731
    cfg = model.cfg
    if not (cfg.hammerstein and cfg.anchored_copper and cfg.corrections and cfg.delayed_injection
            and cfg.schedule and not cfg.drift and not cfg.observer and not cfg.extra_phi_names):
        raise ValueError("m55_constants covers the sfan_v3 / v3d family (Hammerstein, anchored copper, corrections, "
                         "delayed injection, schedule; no drift / observer / S1)")
    lay = StateLayout(cfg.K, cfg.J, cfg.n_corr)
    dyn = copy.deepcopy(model.dyn).double()          # derived constants (log tau0, pi, sigma(eta)) in float64
    with torch.no_grad():
        log_tau0 = dyn.log_tau0().double().numpy()
        pi = dyn.pi().double().numpy()
        R = dyn.R.double().numpy()
        sig_eta = float(torch.sigmoid(dyn.eta.double()))
    # step 15: with beta_slow the schedule range is per pole ([K] vector); the default keeps the scalar beta
    beta = float(cfg.beta) if cfg.beta_slow is None else np.asarray(cfg.beta_per_pole, dtype=np.float64)
    tau0 = np.exp(log_tau0)
    k_r = -math.expm1(-cfg.ts_s / cfg.tau_r_s)
    scale = np.array([physical_limit_for(n, limits, omega0_rpm) for n in PHI_NAMES])
    q = cfg.query_names
    c: dict[str, Any] = {
        "ts_s": f32(cfg.ts_s),
        "n_phi": int(cfg.n_phi), "K": int(cfg.K), "J": int(cfg.J), "n_learned": int(cfg.n_learned),
        "n_out": len(OUTPUT_NAMES), "n_corr": int(cfg.n_corr), "n_tokens": lay.n_tokens, "n_state": lay.n_state,
    }
    for name, a, _, _ in lay.parts:
        c[f"off_{name}"] = int(a)
    c.update({
        "copper_phi_index": int(PHI_NAMES.index(cfg.copper_phi_name)),
        "point_rows": np.array([q.index(n) for n in ("pm", "sw", "st", "sy")], dtype=np.int32),
        "margin_row": int(len(q)) if cfg.margin_head else -1,
        "log_tau0": f32(log_tau0),
        "tau0_s": f32(tau0),
        "beta": f32(beta),
        "tau_lo_s": f32(tau0 * (math.exp(-beta) if cfg.beta_slow is None else np.exp(-beta))),
        "tau_hi_s": f32(tau0 * (math.exp(beta) if cfg.beta_slow is None else np.exp(beta))),
        "sigma_eta": f32(sig_eta),
        "pi": f32(pi),
        "R": f32(R),
        "r_max_k": f32(cfg.r_max_k),
        "margin_max_k": f32(cfg.margin_max_k),
        "tau_r_s": f32(cfg.tau_r_s),
        "k_r": f32(k_r),
        "token_temp_scale_k": f32(cfg.token_temp_scale_k),
        "phi_scale": f32(scale),
        "u_max_v": f32(limits["u_v"]), "i_dq_max_a": f32(limits["i_dq_a"]), "i_s_max_a": f32(limits["i_s_a"]),
        "n_max_rpm": f32(limits["n_rpm"]), "coolant_max_c": f32(limits["coolant_c"]),
        "ambient_max_c": f32(limits["ambient_c"]),
        "omega0_rpm": f32(omega0_rpm),
        "deglitch_slew_k": f32(deglitch_slew_k),
        "oracle_ridge": f32(cfg.oracle_ridge),
    })
    if affine is not None:
        c.update({k: f32(v) for k, v in affine.constants().items()})
    return c


CONSTANT_COMMENTS: dict[str, str] = {
    "ts_s": "sample time Ts [s]",
    "n_state": "flat M55 state length (+ one 'pending valid' flag kept separately)",
    "off_s": "state offsets: s (K*J, k-major), b (K, degC), cbar (n_corr, K), u_prev (J+1), c_prev (n_corr)",
    "copper_phi_index": "phi channel of the anchored copper loss P_1 = phi[i_s2] (taken from the float32 NPU input)",
    "point_rows": "rows of cbar added to the outputs (pm, sw, st, sy)",
    "margin_row": "row of cbar holding the upper-bound margin M_max*mu (-1: none)",
    "log_tau0": "log nominal time constants; at run time (double): log a = -Ts*exp(-(log_tau0 + beta*g)), "
                "k = -expm1(log a) -- never quantise a",
    "tau_lo_s": "schedule limits tau0*exp(-beta) .. tau0*exp(+beta) [s]",
    "sigma_eta": "T_b = T_c + sigma_eta*(T_a - T_c)",
    "pi": "boundary weights [4, K] (rows sum to 1)",
    "R": "residues [4, K, J] in K per unit loss",
    "k_r": "-expm1(-Ts/tau_r) of the correction low-pass (precomputed in double)",
    "token_temp_scale_k": "boundary token (b_k - T_c)/scale",
    "phi_scale": "phi = feature / phi_scale (PHI_NAMES order, physical limits)",
    "omega0_rpm": "flux proxy psi = u*w/(w^2 + w0^2), w = 2*pi*n/60",
    "deglitch_slew_k": "slew limiter on coolant and ambient: y += clip(x - y, -m, m), y_-1 = x_0",
    "oracle_ridge": "evaluation only (oracle-lsq init); the product initialises from NVM / cold",
    "npu_phi_offset": "NPU input equalisation: phi_npu = (phi - npu_phi_offset) / npu_phi_scale (P_1 uses phi itself)",
    "npu_tok_offset": "NPU input equalisation: tok_npu = (tok - npu_tok_offset) / npu_tok_scale",
}


# ------------------------------------------------------------------------------------------------
# M55 feature front-end (C contract; thermal.data.features is the definition)
# ------------------------------------------------------------------------------------------------
def slew_limit_dtype(x: np.ndarray, max_step_k: float, dtype: Any = np.float64,
                     y0: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """``features.slew_limit`` computed in ``dtype`` with an optional carried state ``y0`` (default x_0).

    C contract: ``d = x - y; if (d > m) d = m; else if (d < -m) d = -m; y += d``. Returns (y [T, C], last y [C]).
    """
    xa = np.asarray(x, dtype=dtype)
    x2 = xa.reshape(xa.shape[0], -1)
    m = dtype(max_step_k) if isinstance(dtype, type) else np.dtype(dtype).type(max_step_k)
    y = (x2[0].copy() if y0 is None else np.asarray(y0, dtype=dtype).reshape(-1).copy())
    out = np.empty_like(x2)
    for t in range(x2.shape[0]):
        d = np.clip(x2[t] - y, -m, m)
        y = y + d
        out[t] = y
    return out.reshape(xa.shape), y


def front_end(raw: np.ndarray, consts: Mapping[str, Any], dtype: Any = np.float64,
              slew_state: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Raw sensors [T, 7] (``RAW_SENSOR_NAMES`` order) -> de-glitched sensors, features and phi.

    Returns ``raw_deglitched`` [T, 7], ``temps`` [T, 2] (T_c, T_a after the slew limiter, ``dtype``), ``features``
    [T, 14] (unscaled, ``dtype``), ``phi`` [T, 14] (``dtype``), ``phi32`` [T, 14] (float32 NPU input) and
    ``slew_state`` (last limiter state [2]).
    """
    raw = np.asarray(raw)
    col = {c: i for i, c in enumerate(RAW_SENSOR_NAMES)}
    x = np.array(raw, dtype=dtype, copy=True)
    idx = [col["coolant"], col["ambient"]]
    x[:, idx], last = slew_limit_dtype(x[:, idx], float(consts["deglitch_slew_k"]), dtype, slew_state)
    feats = feature_matrix(x, PHI_NAMES, RAW_SENSOR_NAMES, float(consts["omega0_rpm"]), dtype)
    phi = feats / np.asarray(consts["phi_scale"], dtype=dtype)
    return {"raw_deglitched": x, "temps": x[:, idx].copy(), "features": feats, "phi": phi,
            "phi32": phi.astype(np.float32), "slew_state": last}


def raw_sensors(profile: np.ndarray, columns: Sequence[str]) -> np.ndarray:
    """The ``RAW_SENSOR_NAMES`` columns of a cached profile array [T, C] (float32 as cached)."""
    return np.asarray(profile)[:, [list(columns).index(c) for c in RAW_SENSOR_NAMES]]


# ------------------------------------------------------------------------------------------------
# M55 state update (numpy reference)
# ------------------------------------------------------------------------------------------------
@dataclass
class M55State:
    """Flat M55 state ``x`` [n_state] (``StateLayout``) and the 'pending valid' flag (False before step 0)."""

    x: np.ndarray
    pending: bool = False

    def copy(self) -> "M55State":
        return M55State(self.x.copy(), self.pending)


class M55Reference:
    """Numpy reference of everything outside the NPU cell (module docstring), in float64 or float32.

    ``feed`` / ``update`` plug into :func:`thermal.export.verify_stateful_ort.stateful_replay` as ``state_feed_fn`` /
    ``state_update_fn`` with ``aux_seq`` = ``{"coolant", "ambient", "phi_cu"}`` per step (degC, degC, the float32
    phi[i_s2] fed to the NPU).
    """

    def __init__(self, consts: Mapping[str, Any], dtype: Any = np.float64, token_dtype: Any = np.float32) -> None:
        self.c = dict(consts)
        self.dtype = np.dtype(dtype)
        self.token_dtype = np.dtype(token_dtype)          # float32 = the NPU input (float64 only for exactness tests)
        dt = self.dtype.type
        self.K, self.J, self.n_corr = int(consts["K"]), int(consts["J"]), int(consts["n_corr"])
        self.layout = StateLayout(self.K, self.J, self.n_corr)
        a = lambda k: np.asarray(consts[k], dtype=self.dtype)  # noqa: E731
        self.ts, self.beta = a("ts_s"), a("beta")
        self.log_tau0 = a("log_tau0")
        self.sig_eta = a("sigma_eta")
        self.pi = a("pi")
        self.R2 = a("R").reshape(a("R").shape[0], -1)            # [4, K*J] (k-major, as s)
        self.r_max, self.m_max, self.k_r = a("r_max_k"), a("margin_max_k"), a("k_r")
        self.tok_scale = a("token_temp_scale_k")
        self.point_rows = np.asarray(consts["point_rows"], dtype=np.int64)
        self.margin_row = int(consts["margin_row"])
        L = self.layout
        self.sl = {n: L.slice(n) for n, *_ in L.parts}
        self.one = dt(1.0)
        self.affine = InputAffine.from_constants(consts)

    def npu_phi(self, phi32: np.ndarray) -> np.ndarray:
        """The phi fed to the NPU (float32): phi itself, or its equalised form."""
        phi32 = np.asarray(phi32, dtype=np.float32)
        return phi32 if self.affine is None else self.affine.phi(phi32).astype(np.float32)

    # -- initial states -----------------------------------------------------------------------
    def boundary(self, tc: float, ta: float) -> Any:
        dt = self.dtype.type
        tc, ta = dt(tc), dt(ta)
        return tc + self.sig_eta * (ta - tc)

    def init_cold(self, tc0: float, ta0: float) -> M55State:
        """Cold start: loss states 0, b_k = T_b(0), corrections 0, no pending input."""
        x = np.zeros(self.layout.n_state, dtype=self.dtype)
        x[self.sl["b"]] = self.boundary(tc0, ta0)
        return M55State(x, False)

    def init_oracle(self, tc0: float, ta0: float, y0: np.ndarray, rule: str = "lsq") -> M55State:
        """Oracle init (evaluation protocol, ``SFAN.init_state``): loss states 0, boundary states from the measured
        targets y0 [4] ('lsq': min-norm ridge fit of all four outputs; 'pm': b_k = pm(0))."""
        x = np.zeros(self.layout.n_state, dtype=self.dtype)
        y0 = np.asarray(y0, dtype=np.float64)
        tb0 = float(self.boundary(tc0, ta0))
        if rule == "pm":
            b = np.full(self.K, y0[0])
        elif rule == "lsq":
            Pi = np.asarray(self.c["pi"], dtype=np.float64)
            gram = Pi @ Pi.T + float(self.c["oracle_ridge"]) * np.eye(Pi.shape[0])
            w = np.linalg.solve(gram, y0 - tb0)
            b = tb0 + Pi.T @ w
        else:
            raise ValueError(f"unknown oracle rule {rule!r}")
        x[self.sl["b"]] = b
        return M55State(x, False)

    def init_state(self, init: str | M55State, tc0: float, ta0: float, y0: np.ndarray | None = None) -> M55State:
        """'cold' | 'oracle' (= 'oracle-lsq') | 'oracle-pm' | an ``M55State`` (copied)."""
        if isinstance(init, M55State):
            return M55State(np.asarray(init.x, dtype=self.dtype).copy(), init.pending)
        if init == "cold":
            return self.init_cold(tc0, ta0)
        if init in ("oracle", "oracle-lsq", "oracle-pm"):
            if y0 is None:
                raise ValueError("oracle init needs y0")
            return self.init_oracle(tc0, ta0, y0, "pm" if init == "oracle-pm" else "lsq")
        raise ValueError(f"unknown init {init!r}")

    # -- per step -----------------------------------------------------------------------------
    def tokens(self, st: M55State, tc: float) -> np.ndarray:
        """NPU token input [1, K (J + 1)] (float32) from the PREVIOUS state and the PRESENT coolant."""
        x = st.x
        s = x[self.sl["s"]].reshape(self.K, self.J)
        b = x[self.sl["b"]]
        tok = np.empty((self.K, self.J + 1), dtype=self.dtype)
        tok[:, :self.J] = s
        tok[:, self.J] = (b - self.dtype.type(tc)) / self.tok_scale
        tok = tok.reshape(1, -1)
        if self.affine is not None:
            tok = self.affine.tokens(tok)
        return tok.astype(self.token_dtype)

    def feed(self, st: M55State, aux_t: Mapping[str, Any], t: int) -> dict[str, np.ndarray]:
        """``state_feed_fn`` of ``stateful_replay``."""
        return {"state_tokens": self.tokens(st, aux_t["coolant"])}

    def poles(self, g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(log a [K], k [K]) from the schedule output g (float, never quantised)."""
        e = self.log_tau0 + self.beta * np.asarray(g, dtype=self.dtype)
        log_a = -self.ts * np.exp(-e)
        return log_a, -np.expm1(log_a)

    def outputs(self, x: np.ndarray) -> tuple[np.ndarray, Any]:
        """(y [4] degC, margin K) of a state."""
        y = self.pi @ x[self.sl["b"]] + self.R2 @ x[self.sl["s"]] + x[self.sl["cbar"]][self.point_rows]
        margin = x[self.sl["cbar"]][self.margin_row] if self.margin_row >= 0 else self.dtype.type(0.0)
        return y, margin

    def update(self, st: M55State, out: Mapping[str, np.ndarray], aux_t: Mapping[str, Any], t: int,
               full_record: bool = False) -> tuple[M55State, dict[str, Any]]:
        """``state_update_fn`` of ``stateful_replay``: one M55 step (module docstring)."""
        dt = self.dtype
        x = st.x.copy()
        sl = self.sl
        g = np.asarray(out["g"], dtype=dt).reshape(-1)
        P_l = np.asarray(out["P"], dtype=dt).reshape(-1)
        rho = np.asarray(out["rho"], dtype=dt).reshape(-1)
        mu = np.asarray(out["mu"], dtype=dt).reshape(-1)
        log_a, k = self.poles(g)
        tb = self.boundary(aux_t["coolant"], aux_t["ambient"])
        u_t = np.empty(self.J + 1, dtype=dt)
        u_t[0] = dt.type(aux_t["phi_cu"])
        u_t[1:self.J] = P_l
        u_t[self.J] = tb
        c_t = np.concatenate([self.r_max * rho, self.m_max * mu]).astype(dt, copy=False)
        if st.pending:
            u_in, c_in = x[sl["u_prev"]].copy(), x[sl["c_prev"]].copy()
        else:
            u_in, c_in = u_t, c_t
        s = x[sl["s"]].reshape(self.K, self.J)
        s += k[:, None] * (u_in[None, :self.J] - s)
        b = x[sl["b"]]
        b += k * (u_in[self.J] - b)
        cb = x[sl["cbar"]]
        cb += self.k_r * (c_in - cb)
        x[sl["u_prev"]] = u_t
        x[sl["c_prev"]] = c_t
        y, margin = self.outputs(x)
        rec: dict[str, Any] = {"y": y, "margin": margin, "y_upper": y[0] + margin}
        if full_record:
            rec.update({"k": k, "tb": tb, "state": x.copy()})
        return M55State(x, True), rec


def make_aux(phi32: np.ndarray, temps: np.ndarray, copper_idx: int) -> dict[str, np.ndarray]:
    """``aux_seq`` of a replay: coolant / ambient [T] (degC) and the float32 copper channel phi[i_s2] [T]."""
    temps = np.asarray(temps)
    return {"coolant": temps[:, 0], "ambient": temps[:, 1], "phi_cu": np.asarray(phi32, dtype=np.float32)[:, copper_idx]}


StepFn = Callable[[Mapping[str, np.ndarray]], dict[str, np.ndarray]]


def replay_profile(cell: str | Path | onnx.ModelProto | StepFn, ref: M55Reference, phi32: np.ndarray,
                   temps: np.ndarray, init: str | M55State = "cold", y0: np.ndarray | None = None,
                   mode: str = REFERENCE_MODE, full_record: bool = False) -> ReplayResult:
    """Stateful replay of one profile: NPU cell (ONNX path/model -> ``stateful_replay`` in ORT, or any step
    function -> ``replay``) + the numpy M55 update ``ref``. ``temps`` [T, 2] = de-glitched (T_c, T_a) in degC.
    Records: ``y`` [T, 4], ``margin`` [T], ``y_upper`` [T] (+ ``k``, ``tb``, ``state`` with ``full_record``)."""
    phi32 = np.asarray(phi32, dtype=np.float32)
    temps = np.asarray(temps)
    st0 = ref.init_state(init, float(temps[0, 0]), float(temps[0, 1]), y0)
    aux = make_aux(phi32, temps.astype(ref.dtype), int(ref.c["copper_phi_index"]))

    def upd(st, out, aux_t, t):
        return ref.update(st, out, aux_t, t, full_record)

    phi_npu = ref.npu_phi(phi32)
    if callable(cell) and not isinstance(cell, (str, Path, onnx.ModelProto)):
        return replay(cell, {"phi": phi_npu}, st0, upd, ref.feed, aux)
    return stateful_replay(cell, {"phi": phi_npu}, st0, upd, state_feed_fn=ref.feed, aux_seq=aux, mode=mode)


def torch_cell_fn(model: SFAN, dtype: torch.dtype = torch.float64) -> StepFn:
    """Step function of the export cell in PyTorch (``dtype``; float64 = the exact reference of the ONNX cell)."""
    m = copy.deepcopy(model).to(dtype)
    cell: SFANExportCell = export_cell(m.net)
    fn = torch_step_fn(cell, list(INPUT_NAMES), cell.output_names(), dtype=dtype)

    def step(feeds: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        return fn({k: np.asarray(v, dtype=np.float64) for k, v in feeds.items()})

    return step


def mixed_step_fn(fp32_onnx: str | Path, int8_onnx: str | Path, from_int8: Iterable[str],
                  mode: str = REFERENCE_MODE) -> StepFn:
    """Diagnosis: the fp32 cell with the outputs named in ``from_int8`` (e.g. ('P',)) taken from the int8 cell --
    names the cell output whose quantisation error drives the stateful output error."""
    f, q = ort_step_fn(fp32_onnx, mode), ort_step_fn(int8_onnx, mode)
    names = set(from_int8)

    def step(feeds: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        a = f(feeds)
        if names:
            b = q(feeds)
            a.update({k: b[k] for k in names})
        return a

    return step


@torch.no_grad()
def torch_profile(model: SFAN, phi32: np.ndarray, temps: np.ndarray, init: str = "cold",
                  y0: np.ndarray | None = None, dtype: torch.dtype = torch.float64,
                  return_aux: bool = False):
    """``SFAN.forward_profiles`` of one profile in ``dtype`` -> (y [T, 4] numpy float64, SFANOutput)."""
    m = model if dtype == torch.float32 else copy.deepcopy(model).to(dtype)
    f = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float64), dtype=dtype)[None]  # noqa: E731
    out = m.forward_profiles(f(phi32), f(temps[:, 0]), f(temps[:, 1]), None, init=init,
                             y0=None if y0 is None else f(y0), return_aux=return_aux)
    return out.y[0].double().numpy(), out


@torch.no_grad()
def torch_step_loop(model: SFAN, phi32: np.ndarray, temps: np.ndarray, init: str = "cold",
                    y0: np.ndarray | None = None, dtype: torch.dtype = torch.float64) -> tuple[np.ndarray, list]:
    """Iterated ``SFAN.step`` (deployment path of the model code) -> (y [T, 4], flat states after every step)."""
    m = copy.deepcopy(model).to(dtype)
    f = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float64), dtype=dtype)  # noqa: E731
    phi, tc, ta = f(phi32), f(temps[:, 0]), f(temps[:, 1])
    st = m.init_state(phi[:1], tc[:1], ta[:1], init, None if y0 is None else f(y0)[None])
    ys, states = [], []
    for t in range(phi.shape[0]):
        out, st = m.step(phi[t:t + 1], tc[t:t + 1], ta[t:t + 1], st)
        ys.append(out.y[0].numpy())
        states.append(st.flat()[0].numpy())
    return np.stack(ys), states


# ------------------------------------------------------------------------------------------------
# calibration pool and int8 gate
# ------------------------------------------------------------------------------------------------
@torch.no_grad()
def cell_input_pool(model: SFAN, profiles: Sequence[Any], init: str = "oracle", stride: int = 1
                    ) -> dict[str, np.ndarray]:
    """Per-step NPU cell inputs of a float replay over ``profiles`` (``packing.ProfileInputs``): ``phi``,
    ``state_tokens`` (the tokens the cell sees = previous state, present T_c, from ``forward_profiles`` aux, which
    equals the iterated step), ``pm`` (measured key), ``pid``; rows every ``stride`` steps."""
    acc: dict[str, list[np.ndarray]] = {"phi": [], "state_tokens": [], "pm": [], "pid": []}
    for p in profiles:
        y0 = p.y[0] if init.startswith("oracle") else None
        _, out = torch_profile(model, p.phi, p.temps, init, y0, torch.float32, return_aux=True)
        tok = out.aux["tokens"][0].numpy()
        acc["phi"].append(p.phi[::stride].astype(np.float32))
        acc["state_tokens"].append(tok[::stride].astype(np.float32))
        acc["pm"].append(p.y[::stride, 0].astype(np.float32))
        acc["pid"].append(np.full(len(p.phi[::stride]), p.pid, dtype=np.int32))
    return {k: np.concatenate(v) for k, v in acc.items()}


def input_range_overrides(pool: Mapping[str, np.ndarray], phi_full_scale: float = 1.0,
                          token_min: float = 0.0, token_max: float = 1.0) -> tuple[dict[str, list[dict]], dict]:
    """``TensorQuantOverrides`` for the two cell inputs: the union of the pool range and the physical full scale
    (phi in [-1, 1]; loss tokens in [0, 1]); intermediate activations stay calibrated on real data only (synthetic
    full-scale rows would widen every downstream range)."""
    info = {}
    ov: dict[str, list[dict]] = {}
    for name, lo_fs, hi_fs in (("phi", -phi_full_scale, phi_full_scale), ("state_tokens", token_min, token_max)):
        a = np.asarray(pool[name])
        lo, hi = float(min(a.min(), lo_fs)), float(max(a.max(), hi_fs))
        ov[name] = [{"rmin": np.float32(lo), "rmax": np.float32(hi)}]
        info[name] = {"pool_min": float(a.min()), "pool_max": float(a.max()), "rmin": lo, "rmax": hi}
    return ov, info


def float_compute_nodes(model: onnx.ModelProto | str | Path) -> list[str]:
    """Compute nodes of a QDQ model that run in float: some activation input not produced by a DequantizeLinear, or
    an output consumed by something other than a QuantizeLinear (graph outputs from a DQ are fine)."""
    m = load(model)
    float_types = {onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16, onnx.TensorProto.DOUBLE, onnx.TensorProto.BFLOAT16}
    inits = {t.name for t in m.graph.initializer}
    float_inits = {t.name for t in m.graph.initializer if t.data_type in float_types}
    prod = {o: n for n in m.graph.node for o in n.output}
    cons: dict[str, list[onnx.NodeProto]] = {}
    for n in m.graph.node:
        for i in n.input:
            cons.setdefault(i, []).append(n)
    outs = {o.name for o in m.graph.output}
    float_nodes = []
    for n in m.graph.node:
        if n.op_type in QDQ_OPS:
            continue
        ins = [i for i in n.input if i]
        in_ok = all((i in prod and prod[i].op_type == "DequantizeLinear") for i in ins if i not in inits)
        in_ok = in_ok and not any(i in float_inits for i in ins)    # float initializers feeding a compute node
        out_ok = all(all(c.op_type == "QuantizeLinear" for c in cons.get(o, [])) and o not in outs for o in n.output)
        if not (in_ok and out_ok):
            float_nodes.append(n.name)
    return float_nodes


def trend(d: np.ndarray, ts_s: float = 0.5) -> dict[str, float]:
    """OLS slope of a difference signal d(t) [T]: slope in K/h, trend over the profile (slope x duration) in K,
    mean over the first and last hour."""
    d = np.asarray(d, dtype=np.float64)
    t_h = np.arange(d.shape[0]) * ts_s / 3600.0
    A = np.stack([t_h, np.ones_like(t_h)], axis=1)
    slope, _ = np.linalg.lstsq(A, d, rcond=None)[0]
    n_h = int(round(3600.0 / ts_s))
    return {"slope_k_per_h": float(slope), "trend_k": float(slope * t_h[-1]) if len(t_h) > 1 else 0.0,
            "duration_h": float(t_h[-1]) if len(t_h) else 0.0,
            "mean_first_h": float(d[:n_h].mean()), "mean_last_h": float(d[-n_h:].mean())}


def gate_metrics(y_meas: np.ndarray, y_ref: np.ndarray, y_test: np.ndarray, *, d_linf_max: float = 0.2,
                 diff_max: float = 0.3, trend_max: float = 0.1, ts_s: float = 0.5) -> dict[str, Any]:
    """the specification int8 gate of one profile on the pm output (row 0): ΔL∞ = |L∞(test) - L∞(ref)| vs the measured pm
    (<= ``d_linf_max``), ‖ŷ_test - ŷ_ref‖∞ (<= ``diff_max``), no trend (pre-registered: |OLS slope x duration| <=
    ``trend_max``; ``pass``); ``pass_growth`` = the secondary no-growth reading (:func:`growth_ok`). Also reports the
    max diff of every output row."""
    y_meas = np.asarray(y_meas, dtype=np.float64)
    a, b = np.asarray(y_ref, dtype=np.float64), np.asarray(y_test, dtype=np.float64)
    e_ref, e_test = np.abs(a[:, 0] - y_meas), np.abs(b[:, 0] - y_meas)
    d = b[:, 0] - a[:, 0]
    tr = trend(d, ts_s)
    res = {
        "linf_ref": float(e_ref.max()), "linf_test": float(e_test.max()),
        "d_linf": float(abs(e_test.max() - e_ref.max())),
        "max_abs_diff": float(np.abs(d).max()),
        "mean_abs_diff": float(np.abs(d).mean()),
        "max_abs_diff_rows": [float(v) for v in np.abs(b - a).max(axis=0)],
        **tr,
    }
    res["pass_d_linf"] = res["d_linf"] <= d_linf_max
    res["pass_diff"] = res["max_abs_diff"] <= diff_max
    res["pass_trend"] = abs(res["trend_k"]) <= trend_max
    res["pass_growth"] = growth_ok(res, trend_max)
    res["pass"] = bool(res["pass_d_linf"] and res["pass_diff"] and res["pass_trend"])
    return res


def growth_ok(r: Mapping[str, float], tol: float = 0.1) -> bool:
    """Secondary 'no trend' reading (added after the first gate run, reported next to the pre-registered OLS
    criterion): the difference does not grow, |mean over the last hour| <= |mean over the first hour| + ``tol``."""
    return bool(abs(r["mean_last_h"]) <= abs(r["mean_first_h"]) + tol)


def qdq_summary(int8_onnx: str | Path) -> dict[str, Any]:
    """Op histogram, float compute nodes and Q/DQ counts of a quantised cell."""
    m = load(int8_onnx)
    hist = op_histogram(m)
    return {"ops": hist, "n_q": hist.get("QuantizeLinear", 0), "n_dq": hist.get("DequantizeLinear", 0),
            "float_nodes": float_compute_nodes(m)}


def sqnr_db(ref: np.ndarray, test: np.ndarray) -> float:
    """Signal-to-quantisation-noise ratio 10 log10(sum ref^2 / sum (ref - test)^2) in dB (inf if identical)."""
    ref, test = np.asarray(ref, dtype=np.float64), np.asarray(test, dtype=np.float64)
    noise = float(((ref - test) ** 2).sum())
    sig = float((ref ** 2).sum())
    if noise == 0.0:
        return float("inf")
    return 10.0 * math.log10(sig / noise) if sig > 0 else float("-inf")


def output_sqnr(fp32_onnx: str | Path, int8_onnx: str | Path, samples: Mapping[str, np.ndarray],
                mode: str = REFERENCE_MODE) -> dict[str, float]:
    """Per-output SQNR [dB] of the int8 cell vs the fp32 cell on a sample set."""
    from thermal.export.onnx_utils import run_samples

    a = run_samples(make_session(fp32_onnx, mode), samples)
    b = run_samples(make_session(int8_onnx, mode), samples)
    return {k: sqnr_db(a[k], b[k]) for k in a}


def per_tensor_sqnr(fp32_pre: str | Path, int8_onnx: str | Path, samples: Mapping[str, np.ndarray],
                    work_dir: str | Path) -> dict[str, dict[str, float]]:
    """Per-activation SQNR [dB] of a QDQ model (onnxruntime ``qdq_loss_debug``): ``qdq_err`` = the tensor's own
    quantisation (Q/DQ vs its float input, same upstream), ``xmodel_err`` = accumulated vs the float model.
    ``fp32_pre`` = the preprocessed float graph that was quantised (``<int8 stem>_fp32_pre.onnx``)."""
    from onnxruntime.quantization import qdq_loss_debug as dbg

    from thermal.export.quantize import SampleReader

    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    fa, qa = work / "float_aug.onnx", work / "qdq_aug.onnx"
    dbg.modify_model_output_intermediate_tensors(str(fp32_pre), str(fa))
    dbg.modify_model_output_intermediate_tensors(str(int8_onnx), str(qa))
    f_act = dbg.collect_activations(str(fa), SampleReader(samples))
    q_act = dbg.collect_activations(str(qa), SampleReader(samples))
    err = dbg.compute_activation_error(dbg.create_activation_matching(q_act, f_act))
    return {k: {kk: float(vv) for kk, vv in v.items()} for k, v in err.items()}
