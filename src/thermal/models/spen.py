"""SPEN -- literal one-pole-per-output anchor (~600 parameters).

Per output o in (pm, sw, st, sy), Ts = 0.5 s::

    Theta(phi_t)  = Theta_max * sigmoid(W3 tanh(W2 tanh(W1 phi_t + b1) + b2) + b3)   [K], MLP 14-16-16-4
    g_t           = tanh(V phi_t[sched] + d)  in (-1, 1)^4         (sched = motor_speed, n2, coolant)
    tau_o,t       = tau0_o exp(beta g_o,t),   log tau0_o = log tau_min + softplus(delta_o)
    T_b,t         = T_c,t + sigmoid(eta) (T_a,t - T_c,t)
    y_o,t         = y_o,t-1 + k_o,t (T_b,t + Theta_o(phi_t) - y_o,t-1),   k = -expm1(-Ts / tau)

i.e. y_o <- a_o y_o + (1 - a_o)(T_b + Theta_o(phi)): exactly one (scheduled) pole per output; the
steady state is T_b + Theta_o >= T_b (Theta in [0, Theta_max]). The state is the output itself
(4 fp32 values, degC). Training path: the same chunked scan as SFAN (K = 4 lanes, J = 1).
Initial state: cold y_{-1} = T_b(0); oracle y_{-1} = measured y(0).

``delayed_injection`` (step 2b, default True, as SFAN): y_o,t = a_o,t y_o,t-1 + (1 - a_o,t) u_o,t-1
with u = T_b + Theta(phi) and u_-1 = u_0; the state then also carries the pending input u_t-1 (state
[B, 8] = [y | u_prev]; a [B, 4] state means "first step", u_-1 = u_0). False = the step-2a ZOH form.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn.functional as Fn
import yaml
from torch import Tensor, nn

from thermal.data.features import PHI_NAMES
from thermal.models.scan import assert_exponent_bound, chunked_scan, onepole_step
from thermal.models.sfan import LN2, SCHED_PHI_NAMES, ScheduleNet, effective_param_count, inverse_softplus


@dataclass
class SPENConfig:
    """Hyper-parameters of SPEN (configs/model/spen.yaml mirrors it)."""

    n_phi: int = 14
    hidden: int = 16
    n_out: int = 4
    theta_max_k: float = 130.0                                  # max rise above T_b (stator_winding max 141 degC)
    tau0_init_s: tuple[float, ...] = (750.0, 220.0, 260.0, 400.0)  # pm, sw, st, sy (audit: pm 12.4, sw 3.7 min)
    tau_min_s: float = 10.0
    beta: float = LN2
    schedule: bool = True
    ts_s: float = 0.5
    chunk: int = 128
    max_exponent: float = 60.0
    eta_init: float = -2.0
    sched_phi_names: tuple[str, ...] = SCHED_PHI_NAMES
    delayed_injection: bool = True              # step 2b: y_t = a_t y_t-1 + (1 - a_t) u_t-1 (False: ZOH form)

    def __post_init__(self) -> None:
        self.tau0_init_s = tuple(float(t) for t in self.tau0_init_s)
        self.sched_phi_names = tuple(self.sched_phi_names)
        if len(self.tau0_init_s) != self.n_out or min(self.tau0_init_s) <= self.tau_min_s:
            raise ValueError("need n_out initial time constants, all > tau_min_s")

    @property
    def tau_min_eff_s(self) -> float:
        """Smallest reachable time constant."""
        return self.tau_min_s * (math.exp(-self.beta) if self.schedule else 1.0)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "SPENConfig":
        """Build from a dict (ignores 'status'/'name'/'notes')."""
        names = {f.name for f in fields(cls)}
        extra = set(d) - names - {"status", "name", "notes", "model"}
        if extra:
            raise KeyError(f"unknown SPEN config keys: {sorted(extra)}")
        return cls(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items() if k in names})

    @classmethod
    def from_yaml(cls, path: Path | str) -> "SPENConfig":
        """Read a YAML model config."""
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_dict(yaml.safe_load(fh))

    def to_dict(self) -> dict[str, Any]:
        """Plain dict."""
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(self).items()}


@dataclass
class SPENOutput:
    """Outputs of ``SPEN.forward_profiles``."""

    y: Tensor              # [B, T, 4] degC
    final_state: Tensor    # [B, 4] degC (delayed form: [B, 8] = [y | pending input])


class SPEN(nn.Module):
    """Single-pole-per-output network (module docstring)."""

    def __init__(self, cfg: SPENConfig | None = None, **overrides: Any) -> None:
        super().__init__()
        cfg = SPENConfig(**overrides) if cfg is None else (replace(cfg, **overrides) if overrides else cfg)
        self.cfg = cfg
        assert_exponent_bound(cfg.chunk, cfg.ts_s, cfg.tau_min_eff_s, cfg.max_exponent)
        self.fc1 = nn.Linear(cfg.n_phi, cfg.hidden)
        self.fc2 = nn.Linear(cfg.hidden, cfg.hidden)
        self.fc3 = nn.Linear(cfg.hidden, cfg.n_out)
        idx = {n: i for i, n in enumerate(PHI_NAMES)}
        self.sched = ScheduleNet(cfg.n_phi, cfg.n_out, [idx[n] for n in cfg.sched_phi_names]) if cfg.schedule else None
        gaps = torch.log(torch.tensor(cfg.tau0_init_s, dtype=torch.float64) / cfg.tau_min_s)
        self.delta = nn.Parameter(inverse_softplus(gaps).to(torch.get_default_dtype()))
        self.eta = nn.Parameter(torch.tensor(float(cfg.eta_init)))

    def theta(self, phi: Tensor) -> Tensor:
        """Steady-state rise above T_b, [..., 4] in [0, Theta_max] K."""
        h = torch.tanh(self.fc2(torch.tanh(self.fc1(phi))))
        return self.cfg.theta_max_k * torch.sigmoid(self.fc3(h))

    def tau0(self) -> Tensor:
        """Nominal time constants [4] in s."""
        return self.cfg.tau_min_s * torch.exp(Fn.softplus(self.delta))

    def log_a(self, phi: Tensor) -> Tensor:
        """log a = -Ts / (tau0 exp(beta g)), [..., 4] (or [4] without schedule)."""
        e = math.log(self.cfg.tau_min_s) + Fn.softplus(self.delta)
        if self.sched is not None:
            e = e + self.cfg.beta * self.sched(phi)
        return -self.cfg.ts_s * torch.exp(-e)

    def boundary(self, coolant: Tensor, ambient: Tensor) -> Tensor:
        """T_b = T_c + sigmoid(eta) (T_a - T_c)."""
        return coolant + torch.sigmoid(self.eta) * (ambient - coolant)

    def init_state(self, coolant0: Tensor, ambient0: Tensor, init: str | Tensor = "cold",
                   y0: Tensor | None = None) -> Tensor:
        """y_{-1} [B, 4]: cold = T_b(0) for every output; oracle = measured y0; or a given tensor
        ([B, 4], or [B, 8] with the pending input of the delayed form)."""
        if isinstance(init, Tensor):
            return init
        if init == "cold":
            return self.boundary(coolant0, ambient0)[:, None].expand(-1, self.cfg.n_out).clone()
        if init in ("oracle", "oracle-lsq", "oracle-pm"):
            if y0 is None:
                raise ValueError("oracle init needs y0 [B, 4]")
            return y0.clone()
        raise ValueError(f"unknown init {init!r}")

    def forward_profiles(self, phi: Tensor, coolant: Tensor, ambient: Tensor, mask: Tensor | None = None,
                         init: str | Tensor = "cold", y0: Tensor | None = None) -> SPENOutput:
        """phi [B, T, 14], coolant/ambient [B, T] degC, mask [B, T] -> y [B, T, 4]."""
        B, T, _ = phi.shape
        n = self.cfg.n_out
        st = self.init_state(coolant[:, 0], ambient[:, 0], init, y0)
        y_init, pending = st[:, :n], (st[:, n:] if st.shape[-1] > n else None)
        log_a = self.log_a(phi).expand(B, T, n)
        u_t = self.boundary(coolant, ambient)[..., None] + self.theta(phi)
        if not self.cfg.delayed_injection:
            y = chunked_scan(log_a, u_t, y_init, mask, self.cfg.chunk, check=False)
            return SPENOutput(y, y[:, -1])
        head = u_t[:, :1] if pending is None else pending[:, None].to(u_t.dtype)
        u_in = torch.cat([head, u_t[:, :-1]], dim=1)
        y = chunked_scan(log_a, u_in, y_init, mask, self.cfg.chunk, check=False)
        last = (mask.long().sum(1) - 1).clamp_min(0) if mask is not None else \
            torch.full((B,), T - 1, dtype=torch.long, device=phi.device)
        u_last = u_t[torch.arange(B, device=phi.device), last]
        return SPENOutput(y, torch.cat([y[:, -1], u_last], dim=-1))

    def step(self, phi_t: Tensor, coolant_t: Tensor, ambient_t: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        """One sample: phi_t [B, 14], coolant_t/ambient_t [B], state -> (y_t [B, 4], new state).

        ZOH form: state = y_{t-1} [B, 4], new state = y_t. Delayed form: state = [y_{t-1} | u_{t-1}] [B, 8]
        (or [B, 4] at the first step: u_-1 = u_0), new state = [y_t | u_t].
        """
        n = self.cfg.n_out
        u_t = self.boundary(coolant_t, ambient_t)[:, None] + self.theta(phi_t)
        if not self.cfg.delayed_injection:
            y = onepole_step(state, self.log_a(phi_t), u_t)
            return y, y
        u_in = state[:, n:] if state.shape[-1] > n else u_t
        y = onepole_step(state[:, :n], self.log_a(phi_t), u_in)
        return y, torch.cat([y, u_t], dim=-1)

    def param_counts(self) -> dict[str, int]:
        """Effective trainable parameters."""
        return {"total": effective_param_count(self)}
