"""onnxruntime verification of the per-step cell: float vs int8, stateful replay, golden ``-vi`` files.

* :func:`compare_float_int8` -- per-output max-abs, cosine and max-abs in LSB of the output scale, reference mode
  ``ORT_DISABLE_ALL`` (pure QDQ emulation, the host reference of ``stedgeai validate`` and of the §13 "1 LSB"
  gate) plus the default fused mode ``ORT_ENABLE_ALL`` for information (fused QLinear kernels differ by up to
  3 LSB on the attention path, step 6a).
* :func:`stateful_replay` -- runs a per-step ONNX cell over a whole sequence; the state lives in numpy (fp32 on the
  M55) and is advanced by caller-supplied functions (the SFAN state update is plugged in by the model code).
  :func:`replay` is the same loop for any step function (e.g. :func:`torch_step_fn` for the PyTorch side of the
  "ONNX fp32 cell + numpy state loop vs PyTorch < 1e-3 K" check).
* :func:`write_valio_npz` -- golden vectors in the ``stedgeai validate -vi`` format of the probes.

Per step t the replay does::

    feeds_t  = {exogenous cell inputs at t (e.g. phi_t[None])} | state_feed_fn(state_{t-1}, aux_t, t)
    out_t    = cell(feeds_t)                                   # dict of [1, ...] arrays
    state_t, record_t = state_update_fn(state_{t-1}, out_t, aux_t, t)

``aux_t`` = ``{name: aux_seq[name][t]}``: per-step signals the state code needs but the cell does not take
(e.g. coolant / ambient in degC for the SFAN boundary states and tokens).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import onnx
import torch
from torch import nn

from thermal.export.onnx_utils import (
    compare_arrays,
    io_spec,
    load,
    make_session,
    output_lsb,
    run_samples,
)

REFERENCE_MODE: str = "ORT_DISABLE_ALL"
INFO_MODE: str = "ORT_ENABLE_ALL"

StepFn = Callable[[Mapping[str, np.ndarray]], dict[str, np.ndarray]]
StateFeedFn = Callable[[Any, Mapping[str, np.ndarray], int], Mapping[str, np.ndarray]]
StateUpdateFn = Callable[[Any, Mapping[str, np.ndarray], Mapping[str, np.ndarray], int],
                         tuple[Any, Mapping[str, np.ndarray] | None]]


# ------------------------------------------------------------------------------------------------
# float vs int8
# ------------------------------------------------------------------------------------------------
def compare_float_int8(fp32_onnx: str | Path | onnx.ModelProto, int8_onnx: str | Path | onnx.ModelProto,
                       inputs: Mapping[str, np.ndarray], mode: str = REFERENCE_MODE,
                       info_mode: str | None = INFO_MODE) -> dict[str, Any]:
    """Compare int8 to fp32 outputs on a sample set ``{input name: [N, ...]}``.

    Both models run in ``mode`` (reference). Returns ``{"mode", "info_mode", "outputs": {name: metrics}}`` where
    metrics = :func:`onnx_utils.compare_arrays` keys (max_abs, mean_abs, cos, rel_max_abs, lsb, max_abs_lsb;
    ``lsb`` = scale of the DequantizeLinear producing the output, None for a float-computed output) plus, if
    ``info_mode``: ``info`` = the same metrics of the int8 model run in ``info_mode`` vs fp32, and
    ``info_vs_ref_max_abs_lsb`` (fused vs unfused int8, in LSB; absolute if the output is float).
    """
    ref = run_samples(make_session(fp32_onnx, mode), inputs)
    got = run_samples(make_session(int8_onnx, mode), inputs)
    lsb = output_lsb(int8_onnx)
    info = run_samples(make_session(int8_onnx, info_mode), inputs) if info_mode else None
    outs: dict[str, dict] = {}
    for name in ref:
        m = compare_arrays(ref[name], got[name], lsb.get(name))
        if info is not None:
            m["info"] = compare_arrays(ref[name], info[name], lsb.get(name))
            d = float(np.abs(info[name].astype(np.float64) - got[name]).max())
            m["info_vs_ref_max_abs_lsb"] = d / lsb[name] if lsb.get(name) else d
        outs[name] = m
    return {"mode": mode, "info_mode": info_mode, "outputs": outs}


# ------------------------------------------------------------------------------------------------
# stateful replay
# ------------------------------------------------------------------------------------------------
@dataclass
class ReplayResult:
    """Trajectories of a replay: cell ``outputs`` ``{name: [T, ...]}`` (batch axis removed), ``records``
    returned by the state update ``{name: [T, ...]}``, optional ``states`` [T, ...] (state after each step)."""

    outputs: dict[str, np.ndarray]
    records: dict[str, np.ndarray] = field(default_factory=dict)
    states: np.ndarray | None = None
    final_state: Any = None


def ort_step_fn(step_onnx: str | Path | onnx.ModelProto, mode: str = REFERENCE_MODE) -> StepFn:
    """Step function running one batch-1 ORT inference (outputs keyed by graph output name)."""
    sess = make_session(step_onnx, mode)
    names = [o.name for o in sess.get_outputs()]

    def step(feeds: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        return dict(zip(names, sess.run(names, {k: np.ascontiguousarray(v, dtype=np.float32)
                                                for k, v in feeds.items()})))

    return step


def torch_step_fn(module: nn.Module, input_names: Sequence[str], output_names: Sequence[str],
                  dtype: torch.dtype = torch.float32) -> StepFn:
    """Step function calling ``module`` (eval, no grad) with the feeds in ``input_names`` order; ``None`` outputs
    are dropped (as in the export) before naming them ``output_names``."""
    module = module.eval()

    def step(feeds: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        with torch.no_grad():
            out = module(*[torch.as_tensor(np.asarray(feeds[k]), dtype=dtype) for k in input_names])
        out = [o for o in (out if isinstance(out, (tuple, list)) else (out,)) if o is not None]
        return {n: o.detach().cpu().numpy() for n, o in zip(output_names, out)}

    return step


def replay(step_fn: StepFn, exo_seq: Mapping[str, np.ndarray], state0: Any, state_update_fn: StateUpdateFn,
           state_feed_fn: StateFeedFn, aux_seq: Mapping[str, np.ndarray] | None = None,
           record_states: bool = False, exo_dtype: Any = np.float32) -> ReplayResult:
    """Generic stateful loop (see module docstring). ``exo_seq`` = ``{cell input name: [T, ...]}``."""
    exo = {k: np.asarray(v, dtype=exo_dtype) for k, v in exo_seq.items()}
    aux = {k: np.asarray(v) for k, v in (aux_seq or {}).items()}
    lengths = {k: v.shape[0] for k, v in {**exo, **aux}.items()}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"sequences of different length: {lengths}")
    T = next(iter(lengths.values()))
    state = state0
    outs: dict[str, list[np.ndarray]] = {}
    recs: dict[str, list[np.ndarray]] = {}
    states: list[np.ndarray] = []
    for t in range(T):
        aux_t = {k: v[t] for k, v in aux.items()}
        feeds = {k: v[t][None] for k, v in exo.items()}
        feeds.update(state_feed_fn(state, aux_t, t))
        out = step_fn(feeds)
        state, rec = state_update_fn(state, out, aux_t, t)
        for k, v in out.items():
            outs.setdefault(k, []).append(np.asarray(v)[0])
        for k, v in (rec or {}).items():
            recs.setdefault(k, []).append(np.asarray(v))
        if record_states:
            states.append(np.array(state, copy=True))
    return ReplayResult(
        outputs={k: np.stack(v) for k, v in outs.items()},
        records={k: np.stack(v) for k, v in recs.items()},
        states=np.stack(states) if record_states else None,
        final_state=state,
    )


def stateful_replay(step_onnx: str | Path | onnx.ModelProto, phi_seq: np.ndarray | Mapping[str, np.ndarray],
                    state0: Any, state_update_fn: StateUpdateFn, *, phi_name: str = "phi",
                    state_name: str = "state", state_feed_fn: StateFeedFn | None = None,
                    aux_seq: Mapping[str, np.ndarray] | None = None, mode: str = REFERENCE_MODE,
                    record_states: bool = False) -> ReplayResult:
    """Run a per-step ONNX cell over a sequence in onnxruntime with the state carried in numpy.

    Parameters
    ----------
    phi_seq : exogenous cell input [T, ...] (fed as ``phi_name``), or ``{cell input name: [T, ...]}``.
    state0 : initial state (any object; a float32 array emulates the M55 state).
    state_update_fn : ``(state, cell outputs {name: [1, ...]}, aux_t, t) -> (new state, record dict or None)``.
    state_feed_fn : ``(state, aux_t, t) -> {cell input name: [1, ...]}`` -- the state-derived cell inputs
        (default: ``{state_name: state.reshape(1, -1)}`` as float32).
    aux_seq : ``{name: [T, ...]}`` per-step signals passed to the two callbacks.
    mode : ORT optimisation level (default ``ORT_DISABLE_ALL``).
    """
    exo = dict(phi_seq) if isinstance(phi_seq, Mapping) else {phi_name: phi_seq}
    if state_feed_fn is None:
        def state_feed_fn(state: Any, aux_t: Mapping[str, np.ndarray], t: int) -> dict[str, np.ndarray]:
            return {state_name: np.asarray(state, dtype=np.float32).reshape(1, -1)}
    return replay(ort_step_fn(step_onnx, mode), exo, state0, state_update_fn, state_feed_fn, aux_seq,
                  record_states)


# ------------------------------------------------------------------------------------------------
# golden vectors for stedgeai validate -vi
# ------------------------------------------------------------------------------------------------
def _ordered(arrays: Mapping[str, np.ndarray] | Sequence[np.ndarray], names: Sequence[str] | None,
             what: str) -> list[np.ndarray]:
    if isinstance(arrays, Mapping):
        if names is None:
            return [np.asarray(v) for v in arrays.values()]
        missing = [n for n in names if n not in arrays]
        if missing:
            raise KeyError(f"{what} missing for {missing}")
        return [np.asarray(arrays[n]) for n in names]
    return [np.asarray(v) for v in arrays]


def write_valio_npz(inputs: Mapping[str, np.ndarray] | Sequence[np.ndarray],
                    outputs: Mapping[str, np.ndarray] | Sequence[np.ndarray], path: str | Path,
                    onnx_path: str | Path | onnx.ModelProto | None = None) -> Path:
    """Write ``m_inputs_<i>`` / ``m_outputs_<j>`` (1-based, ONNX graph order; float32, sample count on axis 0,
    then the model shape without its batch axis), the format ``stedgeai validate -vi`` reads.

    With ``onnx_path`` the arrays are taken in graph order by name and their per-sample shapes are checked
    against the model I/O; otherwise the mapping / sequence order is used as is.
    """
    in_names = out_names = None
    if onnx_path is not None:
        ins, outs = io_spec(load(onnx_path))
        in_names, out_names = [i["name"] for i in ins], [o["name"] for o in outs]
    xs = _ordered(inputs, in_names, "inputs")
    ys = _ordered(outputs, out_names, "outputs")
    n = {a.shape[0] for a in xs + ys}
    if len(n) != 1:
        raise ValueError(f"inputs/outputs have different sample counts {sorted(n)}")
    if onnx_path is not None:
        for spec, a in zip(ins + outs, xs + ys):
            if list(a.shape[1:]) != spec["shape"][1:]:
                raise ValueError(f"{spec['name']}: per-sample shape {list(a.shape[1:])} != model {spec['shape'][1:]}")
    d = {f"m_inputs_{i + 1}": np.ascontiguousarray(a, dtype=np.float32) for i, a in enumerate(xs)}
    d.update({f"m_outputs_{j + 1}": np.ascontiguousarray(a, dtype=np.float32) for j, a in enumerate(ys)})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **d)
    return path


def read_valio_npz(path: str | Path) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """(inputs, outputs) lists from a ``-vi`` file, in key-index order."""
    with np.load(path) as z:
        keys = list(z.keys())

        def take(prefix: str) -> list[np.ndarray]:
            idx = sorted(int(k[len(prefix):]) for k in keys if k.startswith(prefix))
            if idx != list(range(1, len(idx) + 1)):
                raise ValueError(f"{prefix}<i> keys not contiguous from 1: {idx}")
            return [z[f"{prefix}{i}"] for i in idx]

        return take("m_inputs_"), take("m_outputs_")
