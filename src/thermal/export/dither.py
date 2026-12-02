"""Step 19: a deterministic dither stream and the dithered fake-quant cell of sfan_v3d.

**Stream.** xorshift32 (Marsaglia 2003: ``x ^= x << 13; x ^= x >> 17; x ^= x << 5`` on 32 bits). The state is
seeded with the murmur3 finaliser of the seed (:func:`fmix32`; a zero result is replaced by ``ZERO_STATE_FALLBACK``,
never the case for the step-19 seeds), and the n-th output is the state after n steps (n >= 1). One output maps to
one uniform value ``u = (x >> 8) * 2^-24 - 0.5`` in [-0.5, 0.5 - 2^-24], exact in float32 (24-bit mantissa), so the
M55 (C, ``(float)(x >> 8) * 0x1p-24f - 0.5f``), numpy and torch give the same bits. Seed of a replay:
``19 + 1000 * profile_id + init_index`` (oracle 0, cold 1; :func:`dither_seed`).

:class:`DitherStream` (numpy) and :class:`TorchDitherStream` (torch int64 arithmetic masked to 32 bits) give the
identical sequence; long blocks are generated with an exact GF(2) jump-ahead (the xorshift step is a linear map of
the 32 state bits): the sequence is split into lanes whose start states are T^(j k) x_0, and the lanes are advanced
together -- the outputs are bit-identical to the plain sequential loop (:func:`xorshift32_sequential`).

**Per-step layout.** Every step draws one value for every element of every fake-quant point of the cell in the
fixed order of ``qat.ACT_TENSORS`` (:func:`draw_layout`; 178 values per step for sfan_v3d), whether or not an arm
dithers that point: a given point sees the same u in every arm (common random numbers across arms).

**Dithered cell** (:class:`DitherCell`): the step-7c fake-quant cell (``qat.QATStepNet``, bit-exact with the step-7b
int8 files) evaluated with precomputed int8 weights / int32 biases taken from the QAT modules themselves, plus the
switchable interventions of :class:`DitherConfig`:

* dither at a fake-quant point: ``fq(x + u * a * s)`` (non-subtractive; ``a`` = amplitude in LSB, ``s`` = the scale of
  that quantiser), points named by their ``qat.ACT_TENSORS`` key;
* L2 token split (full scope): loss tokens and boundary tokens quantised with their own per-tensor (scale,
  zero-point) (``token_split``), division rounding as onnxruntime's QuantizeLinear; the Gemm over both is unchanged;
* L4 output nonlinearities in software: the output fake-quant of P and g (and rho in the full scope) is removed and
  the output is sigmoid / tanh of the dequantised (int8) pre-activation in float64, as the M55 would compute it;
* L5 two-term weights, emulated as per-channel symmetric 16-bit weights (``w_bits=16``; scale max|W_c| / 32767);
  the int32 biases stay those of the int8 cell (scale s_in * s_w8,c).

With an empty :class:`DitherConfig` (or any configuration at amplitude 0 and no other lever) the cell is the step-7c
fake-quant cell bit for bit (``tests/test_step19_dither.py``).

Extension (added after the first dev read, head_float):

* ``hidden_copies = m`` (E7): the loss net's hidden layer runs m copies with the same fc1 weights; each copy's fc1
  output gets its own dither (copy 0 the canonical per-step draws, copy c >= 1 an extra stream, :func:`copy_seed`),
  its own fake-quant at /loss/fc1 out and /loss/Tanh out as before; fc2 reads the mean of the m quantised hidden
  vectors (= fc2 over the concatenation with the weights divided by m). m = 1 is the plain cell.
* ``head_float_phi`` (E8): the float head (head_float scope) reads the float phi instead of the dequantised
  (dithered) phi.
* ``amp_rows``: per-element dither widths (in LSB of the point) for named points, e.g. the realizable per-row
  amplitudes k LSB_w / s_z of a Gemm output (:func:`realizable_row_amplitudes`).

Extension 2: ``qparams_override`` replaces the (scale, zero-point) of named activation points (E9: safe ranges); the
int32 bias of a Gemm whose input point is overridden is re-quantised with the new input scale (s_in * s_w8,c, the
int8 cell's rule). :meth:`DitherCell.enable_clip_stats` counts, per fake-quant point, the steps on which the clamp
of the quantiser acts (code round(v / s) + z of the value v entering the quantiser, dither included, outside
[-128, 127]) and on which the undithered value lies outside the representable range [(qmin - z) s, (qmax - z) s]
(lower / upper edge separately), with the largest excess in LSB; observation only (outputs unchanged).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as Fn
from torch import Tensor

from thermal.export import qat

MASK32 = 0xFFFFFFFF
ZERO_STATE_FALLBACK = 0x6D2B79F5
DITHER_SEED_BASE = 19
INIT_INDEX: dict[str, int] = {"oracle": 0, "cold": 1}
_U_SCALE = np.float32(2.0 ** -24)
_HALF = np.float32(0.5)
W16 = 32767                                   # 16-bit symmetric weights: [-32767, 32767], scale max|W| / 32767


# ------------------------------------------------------------------------------------------------
# xorshift32
# ------------------------------------------------------------------------------------------------
def dither_seed(pid: int, init: str | int) -> int:
    """Seed of one replay: 19 + 1000 * profile id + init index (oracle 0, cold 1)."""
    idx = INIT_INDEX[init] if isinstance(init, str) else int(init)
    return DITHER_SEED_BASE + 1000 * int(pid) + idx


COPY_SEED_STRIDE = 100


def copy_seed(pid: int, init: str | int, copy: int) -> int:
    """Seed of the extra stream of hidden copy ``copy`` >= 1 (E7): dither_seed + 100 copy (copies 1..9; never equal
    to a replay seed, which is 19 or 20 modulo 1000)."""
    if not 1 <= int(copy) <= 9:
        raise ValueError("hidden copies 1..9 have extra streams")
    return dither_seed(pid, init) + COPY_SEED_STRIDE * int(copy)


def fmix32(h: int) -> int:
    """murmur3 32-bit finaliser (seed scrambling)."""
    h &= MASK32
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & MASK32
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & MASK32
    h ^= h >> 16
    return h


def initial_state(seed: int) -> int:
    """xorshift32 state of a seed: fmix32(seed), or ``ZERO_STATE_FALLBACK`` if that is 0."""
    s = fmix32(int(seed))
    return s if s != 0 else ZERO_STATE_FALLBACK


def xorshift32_step(x: int) -> int:
    """One xorshift32 step on a Python int."""
    x ^= (x << 13) & MASK32
    x ^= x >> 17
    x ^= (x << 5) & MASK32
    return x & MASK32


def xorshift32_sequential(state: int, n: int) -> tuple[np.ndarray, int]:
    """Reference: the next ``n`` outputs of the plain loop from ``state`` (uint32) and the final state."""
    out = np.empty(n, dtype=np.uint32)
    x = int(state)
    for i in range(n):
        x = xorshift32_step(x)
        out[i] = x
    return out, x


def _np_step(x: np.ndarray) -> np.ndarray:
    x = x ^ (x << np.uint32(13))
    x = x ^ (x >> np.uint32(17))
    return x ^ (x << np.uint32(5))


def _np_apply(cols: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Linear map over GF(2)^32 given by its column images ``cols`` [32] applied to the uint32 array ``v``."""
    v = np.asarray(v, dtype=np.uint32)
    out = np.zeros_like(v)
    for i in range(32):
        out ^= np.where(((v >> np.uint32(i)) & np.uint32(1)).astype(bool), cols[i], np.uint32(0)).astype(np.uint32)
    return out


def _np_step_map() -> np.ndarray:
    return np.array([xorshift32_step(1 << i) for i in range(32)], dtype=np.uint32)


def _np_map_power(k: int) -> np.ndarray:
    """Column images of T^k (T = one xorshift32 step), by squaring."""
    result = (np.uint32(1) << np.arange(32, dtype=np.uint32)).astype(np.uint32)     # identity
    base = _np_step_map()
    while k:
        if k & 1:
            result = _np_apply(base, result)             # base o result (powers of T commute)
        base = _np_apply(base, base)
        k >>= 1
    return result


def _lane_plan(n: int, max_lanes: int = 4096) -> tuple[int, int]:
    """(lanes, chunk) with lanes * chunk >= n; ~sqrt(n) lanes."""
    lanes = int(min(max_lanes, max(1, int(np.sqrt(n)))))
    chunk = -(-n // lanes)
    return lanes, chunk


def xorshift32_block(state: int, n: int) -> tuple[np.ndarray, int]:
    """The next ``n`` outputs from ``state`` (uint32 numpy, identical to :func:`xorshift32_sequential`) and the
    final state, by jump-ahead lanes."""
    if n <= 0:
        return np.empty(0, dtype=np.uint32), int(state)
    if n < 4096:
        return xorshift32_sequential(state, n)
    lanes, chunk = _lane_plan(n)
    jump = _np_map_power(chunk)
    starts = np.array([state], dtype=np.uint32)
    while starts.size < lanes:
        starts = np.concatenate([starts, _np_apply(jump, starts)])
        jump = _np_apply(jump, jump)
    starts = starts[:lanes]
    out = np.empty((lanes, chunk), dtype=np.uint32)
    x = starts.copy()
    for i in range(chunk):
        x = _np_step(x)
        out[:, i] = x
    flat = out.reshape(-1)[:n]
    return flat, int(flat[-1])


def u32_to_uniform(x: np.ndarray) -> np.ndarray:
    """uint32 -> float32 u = (x >> 8) * 2^-24 - 0.5 in [-0.5, 0.5) (exact)."""
    return (np.asarray(x, dtype=np.uint32) >> np.uint32(8)).astype(np.float32) * _U_SCALE - _HALF


class DitherStream:
    """xorshift32 dither stream (numpy). ``u32(n)`` / ``uniform(n)`` continue the sequence."""

    def __init__(self, seed: int) -> None:
        self.seed = int(seed)
        self.state = initial_state(seed)
        self.n_drawn = 0

    def u32(self, n: int) -> np.ndarray:
        out, self.state = xorshift32_block(self.state, int(n))
        self.n_drawn += int(n)
        return out

    def uniform(self, n: int) -> np.ndarray:
        return u32_to_uniform(self.u32(n))

    def block(self, steps: int, per_step: int) -> np.ndarray:
        """[steps, per_step] float32 uniform values (row t = the draws of step t)."""
        return self.uniform(int(steps) * int(per_step)).reshape(int(steps), int(per_step))


# torch twin (int64 arithmetic masked to 32 bits)
def _t_step(x: Tensor) -> Tensor:
    x = x ^ ((x << 13) & MASK32)
    x = x ^ (x >> 17)
    return x ^ ((x << 5) & MASK32)


def _t_apply(cols: Tensor, v: Tensor) -> Tensor:
    out = torch.zeros_like(v)
    for i in range(32):
        out = out ^ torch.where(((v >> i) & 1).bool(), cols[i], torch.zeros((), dtype=torch.int64))
    return out


def _t_map_power(k: int) -> Tensor:
    result = torch.tensor([1 << i for i in range(32)], dtype=torch.int64)
    base = torch.tensor([xorshift32_step(1 << i) for i in range(32)], dtype=torch.int64)
    while k:
        if k & 1:
            result = _t_apply(base, result)
        base = _t_apply(base, base)
        k >>= 1
    return result


def torch_xorshift32_block(state: int, n: int) -> tuple[Tensor, int]:
    """Torch version of :func:`xorshift32_block` (int64 tensor of uint32 values, final state)."""
    if n <= 0:
        return torch.empty(0, dtype=torch.int64), int(state)
    if n < 4096:
        out = torch.empty(n, dtype=torch.int64)
        x = torch.tensor(int(state), dtype=torch.int64)
        for i in range(n):
            x = _t_step(x)
            out[i] = x
        return out, int(out[-1])
    lanes, chunk = _lane_plan(n)
    jump = _t_map_power(chunk)
    starts = torch.tensor([int(state)], dtype=torch.int64)
    while starts.numel() < lanes:
        starts = torch.cat([starts, _t_apply(jump, starts)])
        jump = _t_apply(jump, jump)
    starts = starts[:lanes]
    out = torch.empty((lanes, chunk), dtype=torch.int64)
    x = starts.clone()
    for i in range(chunk):
        x = _t_step(x)
        out[:, i] = x
    flat = out.reshape(-1)[:n]
    return flat, int(flat[-1])


def torch_u32_to_uniform(x: Tensor) -> Tensor:
    return (x >> 8).to(torch.float32) * float(_U_SCALE) - 0.5


class TorchDitherStream:
    """Torch twin of :class:`DitherStream` (identical sequence)."""

    def __init__(self, seed: int) -> None:
        self.seed = int(seed)
        self.state = initial_state(seed)
        self.n_drawn = 0

    def u32(self, n: int) -> Tensor:
        out, self.state = torch_xorshift32_block(self.state, int(n))
        self.n_drawn += int(n)
        return out

    def uniform(self, n: int) -> Tensor:
        return torch_u32_to_uniform(self.u32(n))

    def block(self, steps: int, per_step: int) -> Tensor:
        return self.uniform(int(steps) * int(per_step)).reshape(int(steps), int(per_step))


# ------------------------------------------------------------------------------------------------
# per-step draw layout
# ------------------------------------------------------------------------------------------------
def point_sizes(cfg) -> dict[str, int]:
    """Number of elements of every fake-quant point of the sfan_v3d cell (``qat.ACT_TENSORS`` keys)."""
    n_q = len(cfg.query_names)
    hid = int(qat_head_hidden(cfg))
    return {"phi": cfg.n_phi, "state_tokens": cfg.K * cfg.token_dim, "loss_fc1": cfg.loss_hidden,
            "loss_tanh": cfg.loss_hidden, "loss_fc2": cfg.n_learned, "P": cfg.n_learned, "sched_lin": cfg.K,
            "g": cfg.K, "head_fc_phi": hid, "head_fc_tok": hid, "head_add": hid, "head_tanh": hid,
            "head_out_rho": n_q, "rho": n_q, "head_out_mu": 1 if cfg.margin_head else 0,
            "mu": 1 if cfg.margin_head else 0}


def qat_head_hidden(cfg) -> int:
    from thermal.models.sfan import dense_hidden_for

    return dense_hidden_for(cfg)


def draw_layout(cfg) -> dict[str, tuple[int, int]]:
    """Point -> (start, stop) in the per-step draw row, in ``qat.ACT_TENSORS`` order."""
    sizes = point_sizes(cfg)
    out, i = {}, 0
    for k in qat.ACT_TENSORS:
        out[k] = (i, i + sizes[k])
        i += sizes[k]
    return out


def draws_per_step(cfg) -> int:
    return max(b for _, b in draw_layout(cfg).values())


# ------------------------------------------------------------------------------------------------
# dithered cell
# ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class DitherConfig:
    """Interventions of one arm (module docstring)."""

    dither: frozenset = field(default_factory=frozenset)       # fake-quant point keys dithered
    amp_lsb: float = 1.0                                       # dither width in LSB (u * amp * scale)
    sw_outputs: bool = False                                   # L4
    token_split: tuple | None = None                           # L2: ((s_loss, z_loss), (s_bnd, z_bnd))
    w_bits: int = 8                                            # L5: 16
    hidden_copies: int = 1                                     # E7: m copies of the loss net's hidden layer
    head_float_phi: bool = False                               # E8: the float head reads the float phi
    amp_rows: tuple = ()                                       # ((point, (width_1, ..., width_n)), ...) in LSB
    qparams_override: tuple = ()                               # ((point, (scale, zero_point)), ...)

    def to_dict(self) -> dict:
        d = {"dither_points": sorted(self.dither), "amp_lsb": self.amp_lsb, "sw_outputs": self.sw_outputs,
             "token_split": None if self.token_split is None else
             {"loss": list(self.token_split[0]), "boundary": list(self.token_split[1])},
             "w_bits": self.w_bits}
        if self.hidden_copies != 1:
            d["hidden_copies"] = self.hidden_copies
        if self.head_float_phi:
            d["head_float_phi"] = True
        if self.amp_rows:
            d["amp_rows"] = {k: list(v) for k, v in self.amp_rows}
        if self.qparams_override:
            d["qparams_override"] = {k: list(v) for k, v in self.qparams_override}
        return d


def _w16(w: Tensor) -> Tensor:
    """Per-channel (rows) symmetric 16-bit fake quantisation, in float64, returned float32."""
    w64 = w.detach().double()
    s = (w64.abs().amax(dim=1) / W16).clamp_min(float(torch.finfo(torch.float32).eps))
    return (torch.round(w64 / s[:, None]).clamp(-W16, W16) * s[:, None]).to(torch.float32)


class DitherCell:
    """Batch-1 dithered fake-quant cell of a QAT sfan_v3d model (``qat.qat_model``; module docstring).

    ``step(phi [1, n_phi] f32, tokens [1, K(J+1)] f32, u [draws_per_step] f32 or None)`` -> {P, g, rho, mu} numpy
    (float32; P / g (/ rho) float64 with ``sw_outputs``). Not an ``nn.Module``: weights are frozen at construction.
    """

    def __init__(self, qmodel, config: DitherConfig = DitherConfig()) -> None:
        net = qmodel.net
        if not isinstance(net, qat.QATStepNet):
            raise TypeError("DitherCell needs a QAT model (qat.qat_model)")
        if getattr(net, "act_bits", 8) != 8:
            raise ValueError("DitherCell emulates the int8 activation grid only")
        cfg = qmodel.cfg
        self.cfg, self.scope, self.config = cfg, net.scope, config
        self.keys = set(qat.SCOPE_KEYS[net.scope])
        self.full = net.scope == "full_int8"
        if config.token_split is not None and not self.full:
            raise ValueError("token split (L2) needs the full scope: the tokens feed only the float head otherwise")
        if config.w_bits not in (8, 16):
            raise ValueError("w_bits must be 8 or 16")
        self.sw_out = {"P", "g"} | ({"rho"} if self.full else set()) if config.sw_outputs else set()
        unknown = set(config.dither) - self.keys
        if unknown:
            raise ValueError(f"dither points {sorted(unknown)} are not fake-quant points of scope {net.scope}")
        self.layout = draw_layout(cfg)
        self.n_draw = draws_per_step(cfg)
        self.m = int(config.hidden_copies)
        if self.m < 1 or self.m > 10:
            raise ValueError("hidden_copies must be in 1..10")
        if config.head_float_phi and self.full:
            raise ValueError("head_float_phi needs the head_float scope (the full scope's head is int8)")
        self.n_hidden = cfg.loss_hidden
        a = net.fq_acts
        self.fq: dict[str, tuple[Tensor, Tensor, int, int]] = {}
        for k in self.keys:
            m = a[k]
            self.fq[k] = (m.scale, m.zero_point, int(m.activation_post_process.quant_min),
                          int(m.activation_post_process.quant_max))
        for k, (sc, zp) in config.qparams_override:
            if k not in self.keys:
                raise ValueError(f"qparams_override point {k!r} is not a fake-quant point of scope {net.scope}")
            lo_, hi_ = self.fq[k][2], self.fq[k][3]
            if not lo_ <= int(zp) <= hi_:
                raise ValueError(f"qparams_override {k!r}: zero point {zp} outside [{lo_}, {hi_}]")
            self.fq[k] = (torch.tensor([np.float32(sc)], dtype=torch.float32), torch.tensor([int(zp)], dtype=torch.int32),
                          lo_, hi_)
        self.scale64 = {k: float(np.float32(v[0].reshape(-1)[0].item())) for k, v in self.fq.items()}
        self.zp = {k: int(v[1].reshape(-1)[0].item()) for k, v in self.fq.items()}
        amp = np.float32(config.amp_lsb)
        self.amp_s = {k: torch.tensor(np.float32(amp * np.float32(self.scale64[k])), dtype=torch.float32)
                      for k in self.keys}
        for k, widths in config.amp_rows:
            if k not in self.keys:
                raise ValueError(f"amp_rows point {k!r} is not a fake-quant point of scope {net.scope}")
            w = np.asarray(widths, dtype=np.float32)
            lo, hi = self.layout[k]
            if w.shape != (hi - lo,):
                raise ValueError(f"amp_rows {k!r}: {w.shape[0]} widths for {hi - lo} elements")
            self.amp_s[k] = torch.as_tensor((w * np.float32(self.scale64[k])).astype(np.float32))
        self.dith = set(config.dither) - self.sw_out          # output quantisers removed by L4 are not dithered
        L, S, H = net.loss, net.sched, net.head
        with torch.no_grad():
            self.W1, self.b1 = L.fq_w1(L.fc1.weight), qat.bias_q(L.fc1.bias, a["phi"], L.fq_w1)
            self.W2, self.b2 = L.fq_w2(L.fc2.weight), qat.bias_q(L.fc2.bias, a["loss_tanh"], L.fq_w2)
            self.Ws, self.bs = S.fq_w(S.lin.weight * S.lin.mask), qat.bias_q(S.lin.bias, a["phi"], S.fq_w)
            self.Wp = net.fq_w_fc_phi(H.fc_phi.weight)
            self.bp = qat.bias_q(H.fc_phi.bias, a["phi"], net.fq_w_fc_phi)
            self.Wt = net.fq_w_fc_tok(H.fc_tok.weight)
            self.Wo = net.fq_w_out(H.out.weight)
            self.bo = qat.bias_q(H.out.bias, a["head_tanh"], net.fq_w_out)
            if config.w_bits == 16:
                self.W1, self.W2, self.Ws = _w16(L.fc1.weight), _w16(L.fc2.weight), _w16(S.lin.weight * S.lin.mask)
                if self.full:
                    self.Wp, self.Wt, self.Wo = _w16(H.fc_phi.weight), _w16(H.fc_tok.weight), _w16(H.out.weight)
            over = dict(config.qparams_override)
            if "phi" in over:                                # biases re-quantised with an overridden input scale
                self.b1 = _bias_q_scale(L.fc1.bias, self.fq["phi"][0], L.fq_w1.scale)
                self.bs = _bias_q_scale(S.lin.bias, self.fq["phi"][0], S.fq_w.scale)
            if "loss_tanh" in over:
                self.b2 = _bias_q_scale(L.fc2.bias, self.fq["loss_tanh"][0], L.fq_w2.scale)
            self.W1, self.b1, self.W2, self.b2 = (t.detach() for t in (self.W1, self.b1, self.W2, self.b2))
            self.Ws, self.bs, self.Wp, self.bp = (t.detach() for t in (self.Ws, self.bs, self.Wp, self.bp))
            self.Wt, self.Wo, self.bo = (t.detach() for t in (self.Wt, self.Wo, self.bo))
        self.n_q = len(cfg.query_names)
        self.margin = bool(cfg.margin_head)
        self.Wo_rho, self.bo_rho = self.Wo[:self.n_q], self.bo[:self.n_q]
        self.Wo_mu, self.bo_mu = self.Wo[self.n_q:self.n_q + 1], self.bo[self.n_q:self.n_q + 1]
        # L2: per-element token (scale, zero-point) [n_tok]
        self.tok_split = None
        if config.token_split is not None:
            n_tok, J1 = cfg.K * cfg.token_dim, cfg.token_dim
            bnd = np.zeros(n_tok, dtype=bool)
            bnd[J1 - 1::J1] = True
            (sl, zl), (sb, zb) = config.token_split
            s = np.where(bnd, np.float32(sb), np.float32(sl)).astype(np.float32)
            z = np.where(bnd, zb, zl).astype(np.float32)
            self.tok_split = (torch.as_tensor(s), torch.as_tensor(z), torch.as_tensor(np.float32(amp) * s),
                              torch.as_tensor(bnd))

    # -- pieces -------------------------------------------------------------------------------
    def _u(self, k: str, u: Tensor | None) -> Tensor | None:
        if u is None or k not in self.dith:
            return None
        a, b = self.layout[k]
        return u[a:b]

    def _fq(self, k: str, x: Tensor, u: Tensor | None) -> Tensor:
        return self._fq_vec(k, x, self._u(k, u))

    def _fq_vec(self, k: str, x: Tensor, uk: Tensor | None) -> Tensor:
        """Fake quantisation at point k with the already sliced draws ``uk`` (None: no dither)."""
        if k not in self.keys:
            return x
        x_pre = x
        if uk is not None:
            x = x + uk * self.amp_s[k]
        s, z, lo, hi = self.fq[k]
        if self.clip is not None:
            self._count(k, x_pre, x)
        return torch.fake_quantize_per_tensor_affine(x, s, z, lo, hi)

    # -- clipping counters (extension 2) --------------------------------------------------------
    clip: dict | None = None

    def enable_clip_stats(self) -> None:
        """Start (or restart) the clipping counters (class docstring of the module, extension 2)."""
        self.clip = {}
        self.clip_steps = 0

    def _count(self, k: str, x_pre: Tensor, x: Tensor) -> None:
        s, z, lo, hi = self.fq[k]
        sf, zf = float(s.reshape(-1)[0]), float(z.reshape(-1)[0])
        inv = torch.tensor(np.float32(1.0) / np.float32(sf))
        code = torch.round(x * inv) + zf                       # torch's fake-quant rounding of the entering value
        v = x_pre.double() / sf + zf                           # undithered value in code units
        c = self.clip.setdefault(k, {"clamp_lower_steps": 0, "clamp_upper_steps": 0, "clamp_lower_elems": 0,
                                     "clamp_upper_elems": 0, "range_lower_steps": 0, "range_upper_steps": 0,
                                     "max_excess_lower_lsb": 0.0, "max_excess_upper_lsb": 0.0, "n_elems": 0,
                                     "calls": 0})
        nl, nu = int((code < lo).sum()), int((code > hi).sum())
        c["clamp_lower_elems"] += nl
        c["clamp_upper_elems"] += nu
        c["clamp_lower_steps"] += int(nl > 0)
        c["clamp_upper_steps"] += int(nu > 0)
        el, eu = float((lo - v).max()), float((v - hi).max())
        c["range_lower_steps"] += int(el > 0)
        c["range_upper_steps"] += int(eu > 0)
        c["max_excess_lower_lsb"] = max(c["max_excess_lower_lsb"], el)
        c["max_excess_upper_lsb"] = max(c["max_excess_upper_lsb"], eu)
        c["n_elems"] += int(x.numel())
        c["calls"] += 1

    def _tokens(self, t: Tensor, u: Tensor | None) -> Tensor:
        if self.tok_split is None:
            return self._fq("state_tokens", t, u)
        s, z, amp_s, _ = self.tok_split
        uk = self._u("state_tokens", u)
        if uk is not None:
            t = t + uk * amp_s
        q = torch.clamp(torch.round(t / s) + z, qat.QMIN, qat.QMAX)          # division: onnxruntime's rule
        return (q - z) * s

    def _sw(self, k: str, z: Tensor, fn) -> Tensor:
        """Dequantised int8 pre-activation in float64 -> fn (the M55 computation)."""
        s = self.scale64[k]
        return fn(torch.round(z.double() / s) * s)

    # -- step ---------------------------------------------------------------------------------
    @torch.no_grad()
    def forward(self, phi: Tensor, tok: Tensor, u: Tensor | None = None,
                u_extra: Tensor | None = None) -> dict[str, Tensor]:
        """One step; ``u_extra`` [m - 1, hidden]: the draws of hidden copies 1..m-1 (E7)."""
        fq = self._fq
        x = fq("phi", phi, u)
        if self.m == 1:
            h = fq("loss_tanh", torch.tanh(fq("loss_fc1", Fn.linear(x, self.W1, self.b1), u)), u)
        else:
            z1 = Fn.linear(x, self.W1, self.b1)
            dith1 = u is not None and "loss_fc1" in self.dith
            if dith1 and (u_extra is None or u_extra.shape[0] != self.m - 1):
                raise ValueError(f"hidden_copies {self.m}: u_extra [{self.m - 1}, {self.n_hidden}] needed")
            hs = []
            for c in range(self.m):
                uk = self._u("loss_fc1", u) if c == 0 else (u_extra[c - 1] if dith1 else None)
                hs.append(fq("loss_tanh", torch.tanh(self._fq_vec("loss_fc1", z1, uk)), u))
            h = torch.stack(hs).mean(0)
        zP = fq("loss_fc2", Fn.linear(h, self.W2, self.b2), u)
        P = self._sw("loss_fc2", zP, torch.sigmoid) if "P" in self.sw_out else fq("P", torch.sigmoid(zP), u)
        zg = fq("sched_lin", Fn.linear(x, self.Ws, self.bs), u)
        g = self._sw("sched_lin", zg, torch.tanh) if "g" in self.sw_out else fq("g", torch.tanh(zg), u)
        if self.full:
            t = self._tokens(tok, u)
            v1 = fq("head_fc_phi", Fn.linear(x, self.Wp, self.bp), u)
            v2 = fq("head_fc_tok", Fn.linear(t, self.Wt), u)
            hh = fq("head_tanh", torch.tanh(fq("head_add", v1 + v2, u)), u)
            zr = fq("head_out_rho", Fn.linear(hh, self.Wo_rho, self.bo_rho), u)
            rho = self._sw("head_out_rho", zr, torch.tanh) if "rho" in self.sw_out else fq("rho", torch.tanh(zr), u)
            mu = None
            if self.margin:
                mu = fq("mu", torch.sigmoid(fq("head_out_mu", Fn.linear(hh, self.Wo_mu, self.bo_mu), u)), u)
        else:                                                # head_float: the QATStepNet float head, phi dequantised
            v = Fn.linear(phi if self.config.head_float_phi else x, self.Wp, self.bp) + Fn.linear(tok, self.Wt)
            hh = torch.tanh(v)
            rho = torch.tanh(Fn.linear(hh, self.Wo_rho, self.bo_rho))
            mu = torch.sigmoid(Fn.linear(hh, self.Wo_mu, self.bo_mu)) if self.margin else None
        out = {"P": P, "g": g, "rho": rho}
        if mu is not None:
            out["mu"] = mu
        return out

    @torch.no_grad()
    def loss_hidden(self, phi: Tensor, u: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """(exact tanh of the cell's quantised fc1 output, its fake-quantised value) of one step, as ``forward`` with
        one hidden copy computes them (extension 3 diagnostics)."""
        if self.m != 1:
            raise ValueError("loss_hidden: one hidden copy only")
        x = self._fq("phi", phi, u)
        t = torch.tanh(self._fq("loss_fc1", Fn.linear(x, self.W1, self.b1), u))
        return t, self._fq("loss_tanh", t, u)

    def step(self, phi: np.ndarray, tok: np.ndarray, u: np.ndarray | None = None,
             u_extra: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """numpy batch-1 feeds -> numpy outputs (``sfan_export.replay_profile`` step function body)."""
        p = torch.from_numpy(np.ascontiguousarray(phi, dtype=np.float32))
        t = torch.from_numpy(np.ascontiguousarray(tok, dtype=np.float32))
        uu = None if u is None else torch.from_numpy(np.ascontiguousarray(u, dtype=np.float32))
        ue = None if u_extra is None else torch.from_numpy(np.ascontiguousarray(u_extra, dtype=np.float32))
        return {k: v.numpy() for k, v in self.forward(p, t, uu, ue).items()}

    def dither_blocks(self, pid: int, init: str | int, steps: int) -> tuple[np.ndarray | None, np.ndarray | None]:
        """(canonical draws [steps, draws_per_step], extra hidden-copy draws [steps, m - 1, hidden]) of one replay;
        None where the configuration needs none."""
        if not self.config.dither:
            return None, None
        block = DitherStream(dither_seed(pid, init)).block(steps, self.n_draw)
        if self.m == 1 or "loss_fc1" not in self.dith:
            return block, None
        extra = np.stack([DitherStream(copy_seed(pid, init, c)).block(steps, self.n_hidden)
                          for c in range(1, self.m)], axis=1)
        return block, extra

    def batch(self, samples: Mapping[str, np.ndarray], u: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Row-by-row (batch 1) outputs over a sample set {phi [N, .], state_tokens [N, .]} (u [N, draws] or None)."""
        phi, tok = np.asarray(samples["phi"], np.float32), np.asarray(samples["state_tokens"], np.float32)
        outs: dict[str, list[np.ndarray]] = {}
        for i in range(phi.shape[0]):
            o = self.step(phi[i:i + 1], tok[i:i + 1], None if u is None else u[i])
            for k, v in o.items():
                outs.setdefault(k, []).append(v[0])
        return {k: np.stack(v) for k, v in outs.items()}


def stepnet_batch(qmodel, samples: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """``QATStepNet`` outputs row by row (batch 1, float32): the step-7c cell the DitherCell must reproduce."""
    fn = qat.torch_qat_cell_fn(qmodel)
    phi, tok = np.asarray(samples["phi"], np.float32), np.asarray(samples["state_tokens"], np.float32)
    outs: dict[str, list[np.ndarray]] = {}
    for i in range(phi.shape[0]):
        o = fn({"phi": phi[i:i + 1], "state_tokens": tok[i:i + 1]})
        for k, v in o.items():
            outs.setdefault(k, []).append(v[0])
    return {k: np.stack(v) for k, v in outs.items()}


def _bias_q_scale(bias: Tensor, act_scale: Tensor, w_scale: Tensor) -> Tensor:
    """``qat.bias_q`` with an explicit input scale (int32 grid s_in * s_w,c, straight-through form, float32)."""
    s = (act_scale.detach().reshape(-1)[:1] * w_scale.detach()).to(bias.dtype)
    return (bias + (torch.round(bias / s) * s - bias)).detach()


def realizable_row_amplitudes(qmodel, points: Sequence[str]) -> dict[str, dict]:
    """Per output row of the Gemm feeding each point: the realizable dither width a = k LSB_w / s_z in LSB of the
    output tensor, LSB_w = the row's per-channel int8 weight step max|W_row| / 127, s_z = the point's scale, k = the
    smallest integer with a in [1, 2) (k = 1 and ``in_range`` False when LSB_w / s_z >= 2; a = 1 when the row is
    all zero). Returns {point: {"widths", "k", "ratio", "in_range"}}."""
    net = qmodel.net
    L, S = net.loss, net.sched
    weights = {"loss_fc1": L.fc1.weight, "loss_fc2": L.fc2.weight, "sched_lin": S.lin.weight * S.lin.mask,
               "head_fc_phi": net.head.fc_phi.weight, "head_fc_tok": net.head.fc_tok.weight}
    out = {}
    for k in points:
        if k not in weights:
            raise ValueError(f"no Gemm weight known for point {k!r}")
        s_z = float(np.float32(net.fq_acts[k].scale.reshape(-1)[0].item()))
        lsb_w = (weights[k].detach().double().abs().amax(dim=1) / qat.WQ).numpy()
        ratio = lsb_w / s_z
        kk = np.where(ratio > 0, np.maximum(1, np.ceil(1.0 / np.where(ratio > 0, ratio, 1.0) - 1e-12)), 1).astype(int)
        w = np.where(ratio > 0, kk * ratio, 1.0)
        out[k] = {"widths": w.tolist(), "k": kk.tolist(), "ratio": ratio.tolist(),
                  "in_range": bool(np.all((w >= 1.0) & (w < 2.0)))}
    return out


def token_qparams(rmin: float, rmax: float) -> tuple[float, int]:
    """Asymmetric int8 (scale, zero-point) of a range with onnxruntime's MinMax rule (range widened to include 0;
    ``quant_utils.compute_scale_zp``); scale float32."""
    from onnxruntime.quantization.quant_utils import compute_scale_zp

    lo, hi = min(float(rmin), 0.0), max(float(rmax), 0.0)
    z, s = compute_scale_zp(np.float32(lo), np.float32(hi), np.array(-128, dtype=np.int8),
                            np.array(127, dtype=np.int8))
    return float(np.float32(s)), int(z)


def boundary_token_columns(K: int, J: int) -> np.ndarray:
    """Indices of the boundary tokens (b_k - T_c) / scale in the flat token vector [K (J + 1)]."""
    return np.arange(K) * (J + 1) + J


def range_counts(x: np.ndarray, scale: float | np.ndarray, zp: float | np.ndarray,
                 qmin: int = qat.QMIN, qmax: int = qat.QMAX) -> int:
    """Elements of x whose int8 code round(x / s) + z falls outside [qmin, qmax] (clipped)."""
    q = np.rint(np.asarray(x, dtype=np.float32) / np.asarray(scale, dtype=np.float32)) + np.asarray(zp)
    return int(((q < qmin) | (q > qmax)).sum())


def iter_points(scope: str) -> Iterable[str]:
    return qat.SCOPE_KEYS[scope]


__all__: Sequence[str] = (
    "DitherStream", "TorchDitherStream", "DitherConfig", "DitherCell", "dither_seed", "draw_layout",
    "draws_per_step", "xorshift32_sequential", "xorshift32_block", "torch_xorshift32_block", "u32_to_uniform",
    "token_qparams", "boundary_token_columns", "stepnet_batch", "range_counts",
)
