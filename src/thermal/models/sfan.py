"""SFAN -- Scheduled-Foster Attention Network, model code of step 2a.

Split by deployment target:

* ``SFANStepNet`` -- the future per-step NPU graph (export-friendly ops only: Linear/Gemm, MatMul, Tanh,
  Sigmoid, Softmax, Reshape, Slice, Add, plus the one Transpose of K in Q K^T, as in probe P1).
  Inputs ``phi`` [B, 14] and ``state_tokens`` [B, K (J + 1)]; outputs ``P`` [B, J - 1] (learned loss
  channels), ``g`` [B, K] (pole schedule), ``rho`` [B, Nq] (attention corrections, tanh) and ``mu``
  [B, 1] (upper-bound margin signal, sigmoid).
* ``SFANDynamics`` -- the fp32 MCU part: pole parametrisation, modal and boundary states, Foster spine,
  correction low-pass, tokens.
* ``SFAN`` -- wrapper: ``forward_profiles`` (training path: chunked scan over whole profiles),
  ``step`` (deployment path), ``forecast_hold`` and ``headroom`` (closed forms of §4.1.8).

Equations as implemented (Ts = 0.5 s; t = 0 .. T-1; state "t-1" = before the update with the inputs of t)::

    loss channels   P_t = [ phi_t[i_s2] , sigma(W2 tanh(W1 phi_t + b1) + b2) ]         in [0, 1]^J
    schedule        g_t = tanh(V phi_t[sched] + d)  in (-1, 1)^K    (sched = motor_speed, n2, coolant)
    poles           log tau0_k = log tau_min + sum_{i <= k} softplus(delta_i)           (ordered)
                    tau_k,t = tau0_k exp(beta g_k,t),  log a_k,t = -Ts / tau_k,t,  k_k,t = -expm1(log a)
    boundary temp   T_b,t = T_c,t + sigmoid(eta) (T_a,t - T_c,t)                          [degC]
    loss states     s_k,j,t = s_k,j,t-1 + k_k,t (P_j,t - s_k,j,t-1)                       [0, 1]
    boundary states b_k,t   = b_k,t-1   + k_k,t (T_b,t - b_k,t-1)                         [degC]
    Foster spine    m_o,t = sum_k pi_o,k b_k,t + sum_k,j R_o,k,j s_k,j,t,  pi_o = softmax(varpi_o)
    tokens          f_k,t = [ s_k,1..J,t-1 ; (b_k,t-1 - T_c,t) / 20 K ]   (PREVIOUS state, current T_c)
    attention       H = F W_e + E;  Q = Q0 + reshape(W_q phi_t);  A = softmax(Q (H W_k)^T) over the
                    K tokens (1/sqrt(d) folded into W_k);  C = A (H W_v);  z_o = <C_o, w_o> + c_o
                    rho_o = tanh(z_o) for the query rows (pm, pm+, sw, st, sy);
                    mu = sigmoid(<C_pm+, w_mu> + c_mu)
    corrections     cbar_t = cbar_t-1 + k_r (c_t - cbar_t-1),  k_r = -expm1(-Ts / tau_r),
                    c_t = [ r_max rho_t ; M_max mu_t ]                                     [K]
    outputs         y_o,t = m_o,t + cbar_(row of o),t   for o in (pm, sw, st, sy)          [degC]
                    margin_t = cbar_margin,t   (>= 0),   r_pm+_t = cbar_pm+,t  (5-row layout only)
    upper bound     y+_t = stopgrad(y_pm,t) + margin_t (+ r_pm+_t in the 5-row layout) (+ c_conf later)

Every input-to-output path crosses at least one one-pole (strictly proper in the plan's sense). Two
discretisations of the one-pole (config ``delayed_injection``):

* ZOH form (``delayed_injection=False``, step-2a): x_t = a_t x_t-1 + (1 - a_t) u_t -- a fraction
  k = 1 - a of the present input u_t reaches the present output (3-14 %); the convention of
  ``features.onepole``.
* Delayed-injection form (``delayed_injection=True``, step-2b default): x_t = a_t x_t-1 + (1 - a_t) u_t-1
  with u_-1 = u_0, for the loss/boundary states (u = [P ; T_b]) and for the correction low-pass
  (u = c, c_-1 = c_0). The present loss channels, boundary temperature and corrections reach the
  output one sample later (0.5 s), so y_t depends on phi_t ONLY through the pole a_t of the schedule
  (multiplicatively, |Delta y| <= |Delta a| |x_t-1 - u_t-1|); with constant poles (or with the
  schedule channels held) the model is strictly proper in discrete time. The pending inputs u_t-1
  (S + 1 values) and c_t-1 (Ncorr values) are part of the recurrent state (``SFANState.u_prev`` /
  ``c_prev``); a state without them (fresh ``init_state``) means "first step": u_-1 = u_0, c_-1 = c_0.
  The NPU call order is unchanged (tokens from the previous state, one call per step).

Query layout (config ``pm_plus_row``): ``False`` (step-2b default) -> rows (pm, sw, st, sy),
rho has 4 rows and the margin logit reads the pm context C_pm; ``True`` -> the step-2a / probe-P1 5-row
layout (pm, pm+, sw, st, sy) with mu reading C_pm+.

Detached margin path (``margin_detach``, step 5b; default off = the legacy shared readout): the
margin logit gets its own readout row (``DenseReadout.out_mu`` / ``TimeScaleAttention.readout_mu``) that reads a
stop-gradient copy of the head features (dense: the hidden layer h; attention: the context C), so an upper-head
loss (V3 pinball, V2 asymmetric) can only move the margin row -- never the shared hidden layer / attention, the
tokens, the loss net, the poles or the spine -- and y_pm stays bit-identical when the margin row is trained.
Forward values, parameter counts and the export graph are identical to the shared layout; checkpoints of either
layout load into the other (the margin row is the last row of the legacy readout).

Variants (``SFANConfig``): ``hammerstein=False`` (Wiener: the K poles filter phi itself, states
[K, 14], then the same loss net per pole: P_k = [s_k[i_s2], LossNet(s_k)]); ``attention=False``
(same-size Dense readout of [phi, tokens]); ``corrections=False`` (no head, pure Foster spine);
``schedule=False`` (g = 0, constant poles: the LTI / pfNDM-class variant); ``anchored_copper=False``
(all J channels learned); ``margin_head=False`` (query rows pm, sw, st, sy only, no mu); ``K``, ``J``,
``beta``; ``delayed_injection``; ``pm_plus_row``.

Step-3 options (all off by default; ``configs/model/sfan_v3.yaml`` = the step-3 candidate J 6, r_max 10 K,
poles log-spaced over ``tau0_span_s`` = 30 s ... 40 min, R_init = ``R_init_total_k`` / K):

* **Drift-correction state** (``drift``) on the pm output, fed by a learned pseudo-measurement::

      z_t     = T_c,t + Z_max tanh(w_z . tanh(W_z x_t + b_z) + c_z)    x = phi ('phi') | [phi, (m_pm - T_c)/Z_max]
      kappa_t = kappa_max sigmoid(w_k . phi_t + c_k),                  kappa_max = Ts / drift_tau_obs_min_s
      e_t     = lambda (1 - g_t) e_t-1 + g_t (z_t-1 - m_pm,t-1),        g_t = kappa_t-1      (plan form)
                                                                        g_t = kappa_t-1 q_t-1 ('init' schedule)
      y_pm,t  = m_pm,t + e_t        (m_pm = spine + low-passed correction; stator outputs unchanged)

  lambda = exp(-Ts / drift_lambda_tau_s) (plan form, 60 min). The gain is delayed together with the innovation, so
  e_t depends on nothing of step t (strictly proper). ``'init'`` schedule: init uncertainty q (1 after a cold start,
  0 after the oracle init or for a handed-over running state), q_t = r q_t-1 and lambda = r = exp(-Ts /
  drift_init_tau_s): the state estimates the decaying initial-state error and vanishes with it. Parallel training
  path: a second log-space scan with log a_t = log lambda + log1p(-g_t) and injected input g_t d_t-1.
  ``drift_masked_phi`` hides phi channels from the drift net (flux-proxy observability ablation).
* **S1** (``extra_phi_names``): measured sensor channels appended to phi after ``PHI_NAMES`` (n_phi = 15 for
  ('stator_winding',), scaled by ``sensor_scale_c``; prepared by the runner).
* **S2 observer** (``observer``): after the one-pole update the loss / boundary states are nudged by the previous
  step's innovation of the measured output ``observer_sensor``::

      s_t += g_t-1 l_s innov_t-1,   b_t += g_t-1 l_b innov_t-1,   innov_t = T_meas,t - y_sensor,t
      g = sigmoid(w_g . phi + c_g),  l_b = L tanh(nu_b) [K],  l_s = L / observer_s_scale_k tanh(nu_s) [K, J],
      L = Ts / observer_tau_min_s

  (no nudge at the first step). The output feedback breaks the diagonal scan: ``forward_profiles`` of observer
  models is the iterated ``step`` (``sensor`` [B, T] required).
* **Step 18, RWTH level anchoring.** ``ambient_learn`` (A2): the ambient input of the boundary is replaced by
  one learnable constant ``t_amb`` (T_b = T_c + sigmoid(eta) (t_amb - T_c)). ``innovation_sensor`` (S3): the rotor row
  is corrected by the low-passed innovation of a measured output, r_t = LP_tau(T_meas - y_sensor)_t-1 (one pole, log tau
  learnable in [tau_min, tau_max], delayed one step), y_pm += G(phi) r with G = g_max sigmoid(w . phi + c); the stator
  output stays the free prediction, the scan stays parallel (a second scan over the outputs), ``forward_profiles`` needs
  ``sensor`` [B, T]; ``step`` / the hold forecasts refuse S3 models. Both off by default: every earlier config, state_dict
  and forward is unchanged.
* Forecasts of drift / observer models are open loop: e(t+N) = lambda^N e_t (q likewise), no nudges, pending
  innovations dropped (chained holds compose); ``headroom`` includes lambda^N e_t in y_free.

Step 22 (pre-registered; ``series_channels``, empty = off and every earlier model, state_dict,
layout and forward unchanged): series (second-order) states on the non-negative variant. For every loss channel j in
``series_channels`` and every pair of neighbouring poles p = 1 .. K - 1::

    q_p,j,t = q_p,j,t-1 + k_p+1,t (s_p,j,t-1 - q_p,j,t-1)      (the lag of pole p + 1 fed by the PREVIOUS loss state)
    m_o,t  += sum_p,j W_o,p,j q_p,j,t                          (W = softplus >= 0 for the copper channel j = 1,
                                                                plain signed for a learned channel)

A chain of two exact one-pole steps with one sample between them (not the exact step of the continuous pair). With
W >= 0 the copper path of the linear part has a non-negative impulse response for every pole trajectory. Start values:
the copper channel's initial gain K r_init spread equally over its K residues and K - 1 series weights; learned-channel
series weights 0. Series states start at 0 (cold and oracle). The head does not read them (tokens and the NPU graph are
the base's). ``forward_profiles``: a second scan; ``step``: the MCU form; the closed-form holds, the headroom and the
export refuse a series model.

Step-10 options (version A-fb, "temperature-dependent losses"; all off by default, the default forward is
bit-identical to the step-9 code -- ``tests/test_step10_feedback.py``):

* ``copper_residue_nonneg`` (arm rpos): the residues of the anchored copper channel are R_o,k,1 = softplus(r_o,k)
  >= 0 for every output o and pole k (parameter ``dyn.R_raw``; ``dyn.R`` stays the effective [O, K, J] tensor for
  every reader, the other channels are unconstrained as before).
* ``copper_temp_coeff`` (arm fb-copper): P_1,t = i~_s,t^2 (1 + alpha (T^_sw,t-1 - T_ref)), T_ref = 20 degC,
  alpha = alpha_max sigmoid(a) in (0, 0.006) per K (init 0.0039 = copper), T^_sw,t-1 the model's own stator-winding
  output of the previous step (clamped to [feedback_t_min_c, feedback_t_max_c]).
* ``feedback_inputs`` (arm fb-all): the delayed (T^_sw, T^_pm), clamped and scaled by ``feedback_scale_c``, enter the
  first layer of the learned loss net: P_2..J = sigmoid(W2 tanh(W1 phi + W_fb T~_fb + b1) + b2) with the hard bound
  W_fb = w_max tanh(V) (|W_fb| <= ``feedback_w_max``, V zero-initialised). Not into the pole schedule, not into the
  readout correction (they read phi and the states only).

The thermal network stays passive (same bounded real poles, states, unit DC gain from the boundary); only the
Hammerstein source becomes state-dependent. The feedback uses the previous step's output, so every path still crosses
a pole plus one sample of delay (strictly proper). The pending feedback (T^_sw, T^_pm)_t-1 is part of the state
(``SFANState.fb_prev``; None = first step: the output read from the initial state, ``output_of_state``).
``forward_profiles(..., feedback=fb)`` runs ONE parallel scan with a given delayed feedback sequence fb [B, T, 2]
(teacher forcing: measured temperatures; fixed-point passes: the previous pass's outputs, ``feedback_sequence``);
``feedback=None`` on a feedback model iterates that scan to its fixed point (``feedback_tol_k``,
``feedback_max_passes``), which equals the step loop with true self-feedback (``forward_step_loop``). The closed forms
(``hold_state``, ``forecast_hold``, ``headroom``) are not defined for feedback models (they become an iteration).

Step-12 options (two-motor transfer; both None by default = measures_v2, forward bit-identical --
``tests/test_step10_feedback.py`` golden file): ``phi_names`` = the dataset's base phi channels (e.g. the 7 RWTH
channels; the schedule / copper / temperature indices are looked up by name in it) and ``output_names`` = the
dataset's outputs (2 for RWTH, 4 or 10 for HUST): O = len(output_names) rows of Pi, R, the oracle fit, the correction
point rows (one query row per output) and the dense readout; row 0 is the rotor (the 'pm' rule, the margin row and
the early-stopping score attach to it). With O > K the lsq oracle rule cannot match every measured output (Pi is
[O, K]); it returns the ridge-regularised minimum-norm least-squares fit.

Step-15 option (residual analysis: the slow poles 6-7 sit at their scheduling bound in 12.5-31.8 % of the
samples; default off, forward bit-identical -- ``tests/test_restart_windows.py``): ``beta_slow`` (None = the uniform
``beta``) gives the poles k >= ``beta_slow_from`` (0-based, default 5) their own schedule range, tau_k = tau0_k
exp(beta_slow g_k); the others keep ``beta``. ``SFANDynamics.log_a`` then multiplies g by the per-pole vector
``SFANConfig.beta_per_pole`` (a non-persistent buffer ``dyn.beta_vec``: the state_dict and the parameter count are
unchanged); the M55 constants carry beta as that [K] vector (``export.sfan_export.m55_constants``). The NPU graph
(``SFANStepNet``: g only) does not depend on beta.

Step-16 option (the jointly trained initializer; default None = off, every model, checkpoint and config
dict bit-identical -- ``tests/test_step16_f0_joint.py``): ``f0_joint`` = {kind, hidden, ...} builds ``self.f0`` =
``sfan_init.F0Init`` as a submodule (constructed last, so the rest of the model has the same initial weights as without
it at the same seed; its parameters are in ``named_parameters``, the state_dict and ``param_counts`` ('f0', in the
total)); ``init_state('f0')`` / ``forward_profiles(..., init='f0', y0=y0)`` start from it (trainable, the gradient
reaches f0 and, through the boundary fit, Pi and R; P(0) detached). The start rule is not part of the step network:
``SFANStepNet`` / ``SFANExportCell`` and the export path never see ``self.f0``.

State layout (flat, ``SFANState.flat``): [ s (K*J, k-major) | b (K) | cbar (Ncorr) | e | q | u_prev (S + 1) |
c_prev (Ncorr) | d_prev (2) | o_prev (2) ] (absent parts skipped) -> 32 + 8 + 5 + 5 + 5 = 55 values for the
step-2b default (4 query rows + margin, delayed injection); 32 + 8 + 6 = 46 for the step-2a layout (5 rows, ZOH);
sfan_v3 48 + 8 + 5 + 7 + 5 = 73 (+ e and d_prev = 76 with the drift state, + q = 77 with the 'init' schedule,
+ o_prev = 75 with the observer). d_prev = pending (kappa_t-1, z_t-1 - m_t-1), o_prev = pending (g_t-1, innov_t-1).
Wiener: s is K*14, S = 14.
Token layout (``state_tokens``, token-major): index k*(J+1) + j = s_k,j (j < J), k*(J+1) + J = b~_k.

Shapes: B batch (lanes), T time, K poles, J loss channels, F = 14 features, O = 4 outputs.
Temperatures in degC (differences in K); loss states and tokens dimensionless.

Construction draws the attention / loss-net initial weights from torch's global RNG: call
``torch.manual_seed`` before ``SFAN(...)`` for a reproducible initialisation.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as Fn
import yaml
from torch import Tensor, nn

from thermal.data.features import PHI_NAMES
from thermal.data.load import TARGET_COLUMNS
from thermal.models.scan import assert_exponent_bound, chunked_scan, hold_response, onepole_step

LN2: float = math.log(2.0)
#: Nominal pole grid (15 s, 40 s, 2, 5, 12, 25, 50, 100 min).
PLAN_TAU0_S: tuple[float, ...] = (15.0, 40.0, 120.0, 300.0, 720.0, 1500.0, 3000.0, 6000.0)
#: phi channels of the pole schedule. Plan: [|n|, n^2, T_c]; |n| is not a phi channel and Abs is not an
#: allowed NPU op, so the signed speed is used (speed < -10 rpm in 7e-6 of all samples).
SCHED_PHI_NAMES: tuple[str, ...] = ("motor_speed", "n2", "coolant")
COPPER_PHI_NAME: str = "i_s2"
OUTPUT_NAMES: tuple[str, ...] = TARGET_COLUMNS            # pm, stator_winding, stator_tooth, stator_yoke
QUERY_NAMES: tuple[str, ...] = ("pm", "pm_plus", "sw", "st", "sy")
#: Step 10: outputs fed back (delayed one step) into the loss channels, in this order: (T_sw, T_pm).
FEEDBACK_OUTPUTS: tuple[str, ...] = ("stator_winding", "pm")
FEEDBACK_ROWS: tuple[int, ...] = tuple(OUTPUT_NAMES.index(n) for n in FEEDBACK_OUTPUTS)
#: Step 16: keys of ``SFANConfig.f0_joint`` (the architecture fields of ``sfan_init.F0Config``).
F0_JOINT_KEYS: tuple[str, ...] = ("kind", "hidden", "temps", "temp_scale_k", "use_p0", "max_params")


def log_spaced_grid(lo_s: float, hi_s: float, K: int) -> tuple[float, ...]:
    """K time constants log-spaced from ``lo_s`` to ``hi_s`` (K = 1: their geometric mean)."""
    if not 0.0 < lo_s < hi_s:
        raise ValueError("need 0 < lo < hi")
    if K == 1:
        return (math.sqrt(lo_s * hi_s),)
    a, b = math.log(lo_s), math.log(hi_s)
    return tuple(math.exp(a + (b - a) * i / (K - 1)) for i in range(K))


def default_tau0_grid(K: int) -> tuple[float, ...]:
    """Initial nominal poles: the plan grid for K = 8, documented subsets otherwise."""
    table = {
        1: (720.0,),                               # median apparent rotor tau (audit: 12.4 min)
        2: (240.0, 1500.0),                        # stator-like (~4 min) + rotor-like (25 min)
        4: (40.0, 300.0, 1500.0, 6000.0),          # every other plan pole
        8: PLAN_TAU0_S,
    }
    if K in table:
        return table[K]
    lo, hi = math.log(PLAN_TAU0_S[0]), math.log(PLAN_TAU0_S[-1])
    return tuple(math.exp(lo + (hi - lo) * i / (K - 1)) for i in range(K))


def inverse_softplus(x: Tensor) -> Tensor:
    """softplus^-1(x) = log(expm1(x)) for x > 0."""
    return torch.log(torch.expm1(x))


STEP18_KEYS: tuple[str, ...] = ("ambient_learn", "ambient_learn_init_c", "innovation_sensor", "innovation_gain_max",
                                "innovation_gain_init", "innovation_tau_init_s", "innovation_tau_min_s",
                                "innovation_tau_max_s")


@dataclass
class SFANConfig:
    """Every hyper-parameter of SFAN (defaults = the specification values; configs/model/sfan.yaml mirrors it)."""

    n_phi: int = 14
    K: int = 8
    J: int = 4
    loss_hidden: int = 16
    tau0_init_s: tuple[float, ...] | None = None    # None -> log grid over tau0_span_s, else default_tau0_grid(K)
    tau0_span_s: tuple[float, float] | None = None  # (lo, hi): K poles log-spaced (used when tau0_init_s is None)
    tau_min_s: float = 10.0                         # hard floor of tau0 (strict); must be < tau0_init[0]
    beta: float = LN2                               # tau_k = tau0_k exp(beta g_k), g in (-1, 1)
    ts_s: float = 0.5
    chunk: int = 128                                # scan chunk length L
    max_exponent: float = 60.0                      # asserted bound on L Ts / tau_min_eff
    eta_init: float = -2.0                          # T_b weight sigmoid(eta) of ambient (0.12)
    R_init_k: float = 2.0                           # initial residues R_o,k,j [K]
    R_init_total_k: float | None = None             # set: R_init = R_init_total_k / K (same DC gain for every K)
    hammerstein: bool = True
    attention: bool = True
    corrections: bool = True
    schedule: bool = True
    anchored_copper: bool = True
    margin_head: bool = True
    d_att: int = 8
    r_max_k: float = 6.0
    tau_r_s: float = 10.0
    margin_max_k: float = 10.0                      # M_max of the upper-bound margin
    token_temp_scale_k: float = 20.0
    dense_hidden: int | None = None                 # attention=False: None -> match the attention size
    zero_init_head: bool = True                     # corrections start at 0 (rho = 0, mu = 0.5)
    margin_detach: bool = False                     # step 5b: mu has its own readout row on stopgrad features
    sched_phi_names: tuple[str, ...] = SCHED_PHI_NAMES
    copper_phi_name: str = COPPER_PHI_NAME
    oracle_rule: str = "lsq"                        # 'lsq' (step-2b default) | 'pm' (see SFAN.init_state)
    oracle_ridge: float = 1e-3
    delayed_injection: bool = True                  # x_t = a_t x_t-1 + (1 - a_t) u_t-1 (False: ZOH form)
    pm_plus_row: bool = False                       # True: 5-row step-2a layout with the signed pm+ row
    # --- step 3: stator-sensor version S1: extra phi channels appended after PHI_NAMES ------------
    extra_phi_names: tuple[str, ...] = ()           # e.g. ('stator_winding',): measured T_sw / sensor_scale_c
    sensor_scale_c: float = 180.0                   # physical scale of a temperature-sensor phi channel (class H)
    # --- step 3: drift-correction state (module docstring) --------------------------------
    drift: bool = False                             # e_t on the pm output, fed by a learned pseudo-measurement
    drift_tau_obs_min_s: float = 600.0              # kappa_max = Ts / tau_obs_min (capped gain)
    drift_z_max_k: float = 60.0                     # z = T_c + Z_max tanh(.)
    drift_hidden: int = 8                           # hidden width of the pseudo-measurement net
    drift_lambda_tau_s: float = 3600.0              # leak lambda = exp(-Ts / 60 min)
    drift_kappa_init_frac: float = 0.1              # kappa starts at 0.1 kappa_max
    drift_z_inputs: str = "phi"                     # 'phi' (plan form) | 'phi_m' (z also reads (m_pm - T_c) / Z_max)
    drift_masked_phi: tuple[str, ...] = ()          # phi channels hidden from the drift net (observability ablation)
    drift_gain_schedule: str = "none"               # 'none' (plan form) | 'init': gain x init uncertainty q (below)
    drift_init_tau_s: float = 1800.0                # 'init': q_t = r q_t-1 and leak lambda = r = exp(-Ts / tau)
    # --- step 3: stator-sensor version S2: neural observer on the loss / boundary states ---------
    observer: bool = False                          # nudge s, b by l(phi) * (T_sw,meas - T^_sw) (delayed form)
    observer_tau_min_s: float = 300.0               # boundary-state gain bound per step: Ts / tau
    observer_s_scale_k: float = 20.0                # loss-state gain bound = boundary bound / scale [1/K]
    observer_sensor: str = "stator_winding"         # measured output used by the observer (output row)
    # --- step 10: temperature-dependent losses (version A-fb; module docstring) ------------------
    copper_residue_nonneg: bool = False             # R_o,k,1 = softplus(r_o,k) >= 0 (anchored copper channel)
    copper_temp_coeff: bool = False                 # P_1 = i~_s^2 (1 + alpha (T^_sw,t-1 - T_ref)), fed-back T_sw
    copper_alpha_max_per_k: float = 0.006           # alpha = alpha_max sigmoid(a) in (0, alpha_max) [1/K]
    copper_alpha_init_per_k: float = 0.0039         # copper: 0.39 %/K
    copper_alpha_learn: bool = True                 # False: alpha fixed at copper_alpha_init_per_k (buffer, no gradient)
    copper_t_ref_c: float = 20.0                    # reference temperature of the copper resistance [degC]
    feedback_inputs: bool = False                   # delayed (T^_sw, T^_pm) as 2 extra inputs of the learned loss net
    feedback_w_max: float = 0.25                    # hard bound |W_fb| <= w_max (W_fb = w_max tanh(V))
    feedback_scale_c: float = 180.0                 # T~ = clamp(T) / scale (the S1 sensor scale, class H)
    feedback_t_min_c: float = -40.0                 # clamp of every fed-back temperature [degC]
    feedback_t_max_c: float = 180.0
    feedback_max_passes: int = 60                   # closed-loop fixed point of forward_profiles(feedback=None)
    feedback_tol_k: float = 1e-3                    # stop when max |fb^(n+1) - fb^(n)| < tol over the valid steps
    # --- step 12: dataset-specific phi channels and outputs (two-motor transfer; None = measures_v2) ------------
    phi_names: tuple[str, ...] | None = None        # base phi channels in order (None: features.PHI_NAMES, 14)
    output_names: tuple[str, ...] | None = None     # outputs = query rows, row 0 = rotor (None: TARGET_COLUMNS)
    # --- step 15: per-pole schedule range of the slow poles (None = uniform beta, bit-identical) -------
    beta_slow: float | None = None                  # set: poles k >= beta_slow_from use tau0_k exp(beta_slow g_k)
    beta_slow_from: int = 5                         # first pole (0-based) of beta_slow
    # --- step 16: jointly trained initializer (None = off, every model / checkpoint bit-identical) --------
    # a jointly trained initializer as a submodule: {kind: mix|dense, hidden: int, and optionally temps / temp_scale_k /
    # use_p0 / max_params as sfan_init.F0Config}; None = off
    f0_joint: dict | None = None

    # --- step 18: RWTH level anchoring; both off by default (every earlier config bit-identical) -------
    ambient_learn: bool = False                     # A2: the ambient input replaced by one learnable constant T_a
    ambient_learn_init_c: float = 20.0              # its initial value [degC]
    innovation_sensor: str | None = None            # S3: measured output whose innovation corrects the rotor level
    innovation_gain_max: float = 1.5                # G = g_max sigmoid(w . phi + c), w = 0 at init (0: G = 0, off)
    innovation_gain_init: float = 0.75              # G at init (c = logit(init / max))
    innovation_tau_init_s: float = 600.0            # one-pole low-pass of the innovation: log tau learnable, bounded
    innovation_tau_min_s: float = 60.0
    innovation_tau_max_s: float = 1800.0
    # --- step 22: series (second-order) states in the lag bank; () = off, every model bit-identical -------
    series_channels: tuple[int, ...] = ()           # loss channels j with K - 1 series states q_p,j (module docstring)

    def __post_init__(self) -> None:
        self.extra_phi_names = tuple(self.extra_phi_names)
        self.series_channels = tuple(int(j) for j in self.series_channels)
        self.drift_masked_phi = tuple(self.drift_masked_phi)
        if self.phi_names is not None:
            self.phi_names = tuple(self.phi_names)
        if self.output_names is not None:
            self.output_names = tuple(self.output_names)
            if len(self.output_names) < 1 or len(set(self.output_names)) != len(self.output_names):
                raise ValueError("output_names must be non-empty and unique")
            if self.pm_plus_row:
                raise ValueError("pm_plus_row (5-row step-2a layout) is defined for the measures_v2 outputs only")
        unknown = set(self.drift_masked_phi) - set(self.phi_base) - set(self.extra_phi_names)
        if unknown:
            raise ValueError(f"unknown drift_masked_phi channels {sorted(unknown)}")
        n_expected = len(self.phi_base) + len(self.extra_phi_names)
        if self.n_phi != n_expected:
            if self.n_phi != len(self.phi_base):
                raise ValueError(f"n_phi = {self.n_phi} but phi_names + extra_phi_names have {n_expected} channels")
            self.n_phi = n_expected
        if self.phi_names is not None:
            missing = [n for n in (*self.sched_phi_names, self.copper_phi_name) if n not in self.phi_names]
            if missing:
                raise ValueError(f"schedule / copper channels {missing} are not in phi_names")
        if self.drift_z_inputs not in ("phi", "phi_m"):
            raise ValueError(f"unknown drift_z_inputs {self.drift_z_inputs!r}")
        if self.drift_gain_schedule not in ("none", "init"):
            raise ValueError(f"unknown drift_gain_schedule {self.drift_gain_schedule!r}")
        if self.observer and not self.hammerstein:
            raise ValueError("the observer (S2) is defined for the Hammerstein variant")
        if self.observer_sensor not in self.outputs and (self.observer or self.output_names is None):
            raise ValueError(f"observer_sensor must be one of {self.outputs}")
        if self.tau0_span_s is not None:
            self.tau0_span_s = tuple(float(t) for t in self.tau0_span_s)
            if len(self.tau0_span_s) != 2:
                raise ValueError("tau0_span_s = (lo, hi)")
        if self.tau0_init_s is None:
            self.tau0_init_s = (log_spaced_grid(self.tau0_span_s[0], self.tau0_span_s[1], self.K)
                                if self.tau0_span_s is not None else default_tau0_grid(self.K))
        self.tau0_init_s = tuple(float(t) for t in self.tau0_init_s)
        self.sched_phi_names = tuple(self.sched_phi_names)
        if len(self.tau0_init_s) != self.K:
            raise ValueError(f"tau0_init_s has {len(self.tau0_init_s)} entries, K = {self.K}")
        if not self.tau_min_s < self.tau0_init_s[0] or any(
            b <= a for a, b in zip(self.tau0_init_s, self.tau0_init_s[1:])
        ):
            raise ValueError("need tau_min_s < tau0_init_s[0] < tau0_init_s[1] < ... (ordered poles)")
        if self.J < 1:
            raise ValueError("J must be >= 1")
        if self.oracle_rule not in ("pm", "lsq"):
            raise ValueError(f"unknown oracle_rule {self.oracle_rule!r}")
        if (self.copper_residue_nonneg or self.copper_temp_coeff) and not (self.anchored_copper and self.hammerstein):
            raise ValueError("copper_residue_nonneg / copper_temp_coeff need the Hammerstein anchored copper channel")
        if self.feedback_on and (not self.hammerstein or self.drift or self.observer):
            raise ValueError("feedback (step 10) is defined for the Hammerstein variant without drift state / observer")
        if self.copper_temp_coeff and not 0.0 < self.copper_alpha_init_per_k < self.copper_alpha_max_per_k:
            raise ValueError("need 0 < copper_alpha_init_per_k < copper_alpha_max_per_k")
        if self.feedback_on and not self.feedback_t_min_c < self.feedback_t_max_c:
            raise ValueError("need feedback_t_min_c < feedback_t_max_c")
        if self.feedback_on and self.output_names is not None:
            raise ValueError("feedback (step 10) is defined for the measures_v2 outputs only")
        if self.beta_slow is not None:
            self.beta_slow = float(self.beta_slow)
            self.beta_slow_from = int(self.beta_slow_from)
            if not self.beta_slow > 0.0:
                raise ValueError(f"beta_slow must be > 0, got {self.beta_slow}")
            if not 0 <= self.beta_slow_from < self.K:
                raise ValueError(f"beta_slow_from must be in [0, K) = [0, {self.K}), got {self.beta_slow_from}")
        if self.innovation_sensor is not None:                  # step 18 S3
            if self.innovation_sensor not in self.outputs:
                raise ValueError(f"innovation_sensor must be one of {self.outputs}")
            if self.outputs.index(self.innovation_sensor) == 0:
                raise ValueError("innovation_sensor cannot be the rotor row (row 0 is the corrected output)")
            if self.observer or self.drift or self.feedback_on:
                raise ValueError("the innovation correction (S3) is defined without observer / drift / step-10 feedback")
            if self.innovation_gain_max < 0.0 or (self.innovation_gain_max > 0.0 and not
                                                   0.0 < self.innovation_gain_init < self.innovation_gain_max):
                raise ValueError("need 0 < innovation_gain_init < innovation_gain_max (or innovation_gain_max = 0: off)")
            if not 0.0 < self.innovation_tau_min_s <= self.innovation_tau_init_s <= self.innovation_tau_max_s:
                raise ValueError("need 0 < innovation_tau_min_s <= innovation_tau_init_s <= innovation_tau_max_s")
        if self.series_channels:                                # step 22
            sc = self.series_channels
            if list(sc) != sorted(set(sc)) or sc[0] < 0 or sc[-1] >= self.J:
                raise ValueError(f"series_channels must be ascending, unique and in [0, J) = [0, {self.J}), got {sc}")
            if not (self.hammerstein and self.delayed_injection and self.anchored_copper and self.copper_residue_nonneg):
                raise ValueError("series states (step 22) are defined on the non-negative variant: Hammerstein, delayed "
                                 "injection, anchored copper, copper_residue_nonneg")
            if self.K < 2:
                raise ValueError("series states need K >= 2 (pairs of neighbouring poles)")
            if self.drift or self.observer or self.feedback_on or self.innovation_on or self.f0_joint is not None:
                raise ValueError("series states (step 22) are defined without drift state, observer, step-10 feedback, "
                                 "the innovation correction and the jointly trained initializer")
        if self.f0_joint is not None:
            if not isinstance(self.f0_joint, Mapping):
                raise ValueError(f"f0_joint must be a mapping or None, got {type(self.f0_joint).__name__}")
            self.f0_joint = dict(self.f0_joint)             # own copy (never the registry's dict)
            bad = sorted(set(self.f0_joint) - set(F0_JOINT_KEYS))
            if bad:
                raise ValueError(f"f0_joint keys {bad} not allowed (architecture keys only: {list(F0_JOINT_KEYS)}; the "
                                 "training settings of the frozen f0 do not apply to the jointly trained initializer)")
            if self.f0_joint.get("kind", "dense") not in ("dense", "mix"):
                raise ValueError(f"unknown f0_joint kind {self.f0_joint.get('kind')!r}")

    @property
    def phi_base(self) -> tuple[str, ...]:
        """Base phi channels (``phi_names`` or ``features.PHI_NAMES``), before the S1 sensor channels."""
        return PHI_NAMES if self.phi_names is None else self.phi_names

    @property
    def phi_all(self) -> tuple[str, ...]:
        """Every phi channel in input order: base channels + ``extra_phi_names``."""
        return tuple(self.phi_base) + tuple(self.extra_phi_names)

    @property
    def outputs(self) -> tuple[str, ...]:
        """Output (target) names in row order: ``output_names`` or ``OUTPUT_NAMES`` (pm, sw, st, sy)."""
        return OUTPUT_NAMES if self.output_names is None else self.output_names

    @property
    def innovation_on(self) -> bool:
        """True for a step-18 S3 model (``innovation_sensor`` set)."""
        return self.innovation_sensor is not None

    @property
    def feedback_on(self) -> bool:
        """True when the loss channels read the model's own delayed outputs (step 10: fb-copper / fb-all)."""
        return bool(self.copper_temp_coeff or self.feedback_inputs)

    @property
    def r_init_eff_k(self) -> float:
        """Initial residue per (o, k, j): R_init_total_k / K when set, else R_init_k."""
        return self.R_init_k if self.R_init_total_k is None else self.R_init_total_k / self.K

    @property
    def series_on(self) -> bool:
        """True for a step-22 model with series states (``series_channels`` not empty)."""
        return bool(self.series_channels)

    @property
    def series_copper_init_k(self) -> float:
        """Start value of each of the 2K - 1 copper terms of a series model whose ``series_channels`` hold the copper
        channel: the channel's initial gain K * r_init spread equally over its K residues and K - 1 series weights
        (16 K / 15 at K = 8)."""
        return self.r_init_eff_k * self.K / (2 * self.K - 1)

    @property
    def beta_per_pole(self) -> tuple[float, ...]:
        """Schedule range per pole [K]: beta, and beta_slow for the poles k >= beta_slow_from when set (step 15)."""
        if self.beta_slow is None:
            return (float(self.beta),) * self.K
        return tuple(float(self.beta_slow) if k >= self.beta_slow_from else float(self.beta) for k in range(self.K))

    @property
    def tau_min_eff_s(self) -> float:
        """Smallest reachable time constant tau_min exp(-beta) (schedule on) or tau_min; with ``beta_slow`` a
        conservative bound tau_min exp(-max_k beta_k)."""
        beta = self.beta if self.beta_slow is None else max(self.beta_per_pole)
        return self.tau_min_s * (math.exp(-beta) if self.schedule else 1.0)

    @property
    def n_learned(self) -> int:
        """Number of learned loss channels (J - 1 when the copper channel is anchored)."""
        return self.J - 1 if self.anchored_copper else self.J

    @property
    def query_names(self) -> tuple[str, ...]:
        """Attention query rows (one per corrected output head; step 12: one per output name)."""
        if self.output_names is not None:
            return tuple(self.output_names)
        return QUERY_NAMES if (self.margin_head and self.pm_plus_row) else ("pm", "sw", "st", "sy")

    @property
    def margin_query(self) -> str | None:
        """Query row whose context the margin logit mu reads (None without margin head)."""
        if not self.margin_head:
            return None
        if self.output_names is not None:
            return self.output_names[0]
        return "pm_plus" if self.pm_plus_row else "pm"

    @property
    def n_corr(self) -> int:
        """Low-passed correction channels: one per query row (+1 margin)."""
        return len(self.query_names) + (1 if self.margin_head else 0)

    @property
    def token_dim(self) -> int:
        """Features per time-scale token (J loss states + 1 boundary)."""
        return self.J + 1

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "SFANConfig":
        """Build from a dict (e.g. configs/model/sfan.yaml); ignores 'status'/'name'/'notes'."""
        names = {f.name for f in fields(cls)}
        extra = set(d) - names - {"status", "name", "notes", "model"}
        if extra:
            raise KeyError(f"unknown SFAN config keys: {sorted(extra)}")
        return cls(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items() if k in names})

    @classmethod
    def from_yaml(cls, path: Path | str) -> "SFANConfig":
        """Read a YAML model config."""
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_dict(yaml.safe_load(fh))

    def to_dict(self) -> dict[str, Any]:
        """Plain dict (tuples as lists). The step-15 keys ``beta_slow`` / ``beta_slow_from`` are omitted while both
        are at their defaults (off), and the step-16 key ``f0_joint`` while it is None, so every earlier config dict
        (checkpoints, config.yaml, constants) is unchanged."""
        d = {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(self).items()}
        if self.beta_slow is None and self.beta_slow_from == 5:
            del d["beta_slow"], d["beta_slow_from"]
        if self.f0_joint is None:
            del d["f0_joint"]
        if not self.series_channels:                                      # step 22 key omitted while off
            del d["series_channels"]
        if not self.ambient_learn and self.innovation_sensor is None:     # step 18 keys omitted while both are off
            for k in STEP18_KEYS:
                del d[k]
        return d


# ------------------------------------------------------------------------------------------------
# building blocks
# ------------------------------------------------------------------------------------------------
class MaskedLinear(nn.Module):
    """y = x (W * M)^T + b with a fixed 0/1 mask M [out, in].

    Exports as a single Gemm once the product W * M is constant-folded; masked entries are zero and
    receive zero gradient. Only the unmasked entries count as parameters (``effective_param_count``).
    """

    def __init__(self, mask: Tensor, bias: bool = True, zero_init: bool = False) -> None:
        super().__init__()
        out_f, in_f = mask.shape
        self.register_buffer("mask", mask.to(torch.get_default_dtype()))
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        self.bias = nn.Parameter(torch.zeros(out_f)) if bias else None
        with torch.no_grad():
            if zero_init:
                self.weight.zero_()
            else:
                fan_in = mask.sum(dim=1).clamp_min(1.0)
                bound = (1.0 / fan_in.sqrt())[:, None]
                self.weight.uniform_(-1.0, 1.0).mul_(bound)
            self.weight.mul_(self.mask)

    def forward(self, x: Tensor) -> Tensor:
        """[..., in] -> [..., out]."""
        return Fn.linear(x, self.weight * self.mask, self.bias)

    def n_effective(self) -> int:
        """Unmasked weights + bias."""
        return int(self.mask.sum().item()) + (self.bias.numel() if self.bias is not None else 0)


def effective_param_count(module: nn.Module) -> int:
    """Trainable parameters, counting only the unmasked weights of ``MaskedLinear`` layers."""
    total = 0
    for m in module.modules():
        if isinstance(m, MaskedLinear):
            total += m.n_effective()
        else:
            total += sum(p.numel() for p in m.parameters(recurse=False) if p.requires_grad)
    return total


class LossNet(nn.Module):
    """Learned loss channels P = sigmoid(W2 tanh(W1 x + b1) + b2): [..., F] -> [..., n_out] in (0, 1).

    Step 10 (``n_fb > 0``, arm fb-all): extra inputs fb [..., n_fb] (scaled fed-back temperatures) enter the first
    layer through W_fb = w_max tanh(V) [hidden, n_fb] -- a hard bound |W_fb| <= w_max, V zero-initialised (no RNG
    draw: the other weights equal those of the feedback-free net for the same seed)."""

    def __init__(self, n_in: int, hidden: int, n_out: int, n_fb: int = 0, fb_w_max: float = 0.25) -> None:
        super().__init__()
        self.n_out = n_out
        self.fc1 = nn.Linear(n_in, hidden) if n_out > 0 else None
        self.fc2 = nn.Linear(hidden, n_out) if n_out > 0 else None
        self.n_fb = int(n_fb) if n_out > 0 else 0
        if self.n_fb:
            self.fb_w_max = float(fb_w_max)
            self.fb_v = nn.Parameter(torch.zeros(hidden, self.n_fb))

    def fb_weight(self) -> Tensor:
        """W_fb = w_max tanh(V) [hidden, n_fb] (step 10)."""
        return self.fb_w_max * torch.tanh(self.fb_v)

    def forward(self, x: Tensor, fb: Tensor | None = None) -> Tensor:
        """[..., F] (+ fb [..., n_fb]) -> [..., n_out]."""
        if self.fc1 is None:
            return x.new_zeros(x.shape[:-1] + (0,))
        if fb is None or not self.n_fb:
            return torch.sigmoid(self.fc2(torch.tanh(self.fc1(x))))
        return torch.sigmoid(self.fc2(torch.tanh(self.fc1(x) + Fn.linear(fb, self.fb_weight()))))


class ScheduleNet(nn.Module):
    """Pole schedule g = tanh(V phi[sched] + d) in (-1, 1)^K: a masked Gemm over phi (no Slice/Gather).

    Initialised to zero (g = 0: the model starts at its nominal poles)."""

    def __init__(self, n_phi: int, K: int, sched_idx: Sequence[int]) -> None:
        super().__init__()
        mask = torch.zeros(K, n_phi)
        mask[:, list(sched_idx)] = 1.0
        self.lin = MaskedLinear(mask, bias=True, zero_init=True)

    def forward(self, phi: Tensor) -> Tensor:
        """[..., 14] -> [..., K]."""
        return torch.tanh(self.lin(phi))


def _readout_mask(n_q: int, d: int, margin_row: int | None) -> Tensor:
    """Block-diagonal mask of the 40 -> (Nq [+1]) readout: row o reads C_o; the mu row reads C_pm+."""
    rows = n_q + (1 if margin_row is not None else 0)
    mask = torch.zeros(rows, n_q * d)
    for o in range(n_q):
        mask[o, o * d:(o + 1) * d] = 1.0
    if margin_row is not None:
        mask[n_q, margin_row * d:(margin_row + 1) * d] = 1.0
    return mask


class TimeScaleAttention(nn.Module):
    """Attention of Nq output queries over K time-scale tokens; 3-D, batch first.

    tokens [N, K*D] -> F [N, K, D];  H = F W_e + E [N, K, d];  Q = Q0 + reshape(W_q phi) [N, Nq, d]
    A = softmax(Q (H W_k)^T) [N, Nq, K] (over tokens; 1/sqrt(d) folded into W_k's init);
    C = A (H W_v) [N, Nq, d];  logits = masked Gemm(reshape(C, [N, Nq d])) [N, Nq (+1)].
    """

    def __init__(self, n_phi: int, K: int, tok_dim: int, n_q: int, d: int, margin_row: int | None,
                 zero_init_head: bool = True, margin_detach: bool = False) -> None:
        super().__init__()
        self.K, self.tok_dim, self.n_q, self.d = K, tok_dim, n_q, d
        self.margin_detach = bool(margin_detach and margin_row is not None)
        self.W_e = nn.Parameter(torch.randn(tok_dim, d) / math.sqrt(tok_dim))
        self.E = nn.Parameter(0.5 * torch.randn(K, d))
        self.q_proj = nn.Linear(n_phi, n_q * d, bias=False)
        self.Q0 = nn.Parameter(0.5 * torch.randn(n_q, d))
        self.W_k = nn.Parameter(torch.randn(d, d) / math.sqrt(d) / math.sqrt(d))
        self.W_v = nn.Parameter(torch.randn(d, d) / math.sqrt(d))
        mask = _readout_mask(n_q, d, margin_row)
        if self.margin_detach:     # step 5b: the margin row reads stopgrad(C) through its own parameters
            self.readout = MaskedLinear(mask[:n_q], bias=True, zero_init=zero_init_head)
            self.readout_mu = MaskedLinear(mask[n_q:], bias=True, zero_init=zero_init_head)
        else:
            self.readout = MaskedLinear(mask, bias=True, zero_init=zero_init_head)
            self.readout_mu = None

    def forward(self, phi: Tensor, tokens: Tensor, return_attn: bool = False):
        """phi [N, 14], tokens [N, K*D] -> logits [N, Nq (+1)] (and A [N, Nq, K])."""
        N = phi.shape[0]
        F = tokens.reshape(N, self.K, self.tok_dim)
        H = torch.matmul(F, self.W_e) + self.E
        Q = self.q_proj(phi).reshape(N, self.n_q, self.d) + self.Q0
        Kt = torch.matmul(H, self.W_k)
        V = torch.matmul(H, self.W_v)
        A = torch.softmax(torch.matmul(Q, Kt.transpose(1, 2)), dim=2)
        C = torch.matmul(A, V)
        c = C.reshape(N, self.n_q * self.d)
        if self.readout_mu is None:
            z = self.readout(c)
        else:
            r, m = self.readout, self.readout_mu
            z = _detached_readout(c, r.weight * r.mask, r.bias, m.weight * m.mask, m.bias)
        return (z, A) if return_attn else z

    def margin_inputs(self, phi: Tensor, tokens: Tensor) -> Tensor:
        """Features the margin row reads: the flattened attention context c [N, Nq d] (masked to its block)."""
        N = phi.shape[0]
        F = tokens.reshape(N, self.K, self.tok_dim)
        H = torch.matmul(F, self.W_e) + self.E
        Q = self.q_proj(phi).reshape(N, self.n_q, self.d) + self.Q0
        A = torch.softmax(torch.matmul(Q, torch.matmul(H, self.W_k).transpose(1, 2)), dim=2)
        return torch.matmul(A, torch.matmul(H, self.W_v)).reshape(N, self.n_q * self.d)

    def margin_layer(self) -> nn.Module:
        """The margin row (``readout_mu``; ``margin_detach`` only)."""
        if self.readout_mu is None:
            raise ValueError("the margin row has its own parameters only with margin_detach")
        return self.readout_mu

    def readout_params(self) -> tuple[Tensor, Tensor]:
        """(W * M [rows, Nq d], c [rows]) of the full masked readout (margin row last), detached (export)."""
        w, b = (self.readout.weight * self.readout.mask).detach(), self.readout.bias.detach()
        if self.readout_mu is not None:
            w = torch.cat([w, (self.readout_mu.weight * self.readout_mu.mask).detach()])
            b = torch.cat([b, self.readout_mu.bias.detach()])
        return w, b

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        names = ("weight", "bias", "mask")
        if self.margin_detach:
            _split_last_row(state_dict, prefix + "readout.", prefix + "readout_mu.", names, self.n_q)
        else:
            _merge_last_row(state_dict, prefix + "readout_mu.", prefix + "readout.", names)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


def _detached_readout(x: Tensor, w_main: Tensor, b_main: Tensor, w_mu: Tensor, b_mu: Tensor) -> Tensor:
    """[x W_main^T + b_main ; stopgrad(x) w_mu^T + b_mu] for the detached margin path.

    Both parts are computed as the full-size Gemm of the shared readout (rows [W_main; w_mu]) and then sliced, so
    every output has exactly the numerics of the legacy shared layout (bit-identical forward), while the main rows
    see no margin parameter with gradient and the margin row sees only stopgrad(x) and trains only (w_mu, b_mu)."""
    n = w_main.shape[0]
    z_main = Fn.linear(x, torch.cat([w_main, w_mu.detach()]), torch.cat([b_main, b_mu.detach()]))[..., :n]
    z_mu = Fn.linear(x.detach(), torch.cat([w_main.detach(), w_mu]), torch.cat([b_main.detach(), b_mu]))[..., n:]
    return torch.cat([z_main, z_mu], dim=-1)


def _split_last_row(state_dict: dict, src: str, dst: str, names: Sequence[str], rows_new: int) -> None:
    """Legacy checkpoint -> detached margin layout: move the last row of ``src.<name>`` (the shared readout with the
    margin row) to ``dst.<name>`` when ``src.<name>`` has ``rows_new + 1`` rows and ``dst`` is absent (in place)."""
    if any(dst + n in state_dict for n in names):
        return
    for n in names:
        w = state_dict.get(src + n)
        if w is not None and w.shape[0] == rows_new + 1:
            state_dict[src + n], state_dict[dst + n] = w[:rows_new], w[rows_new:]


def _merge_last_row(state_dict: dict, src: str, dst: str, names: Sequence[str]) -> None:
    """Detached checkpoint -> legacy layout: append ``src.<name>`` (the margin row) to ``dst.<name>`` (in place)."""
    for n in names:
        if src + n in state_dict and dst + n in state_dict:
            state_dict[dst + n] = torch.cat([state_dict[dst + n], state_dict.pop(src + n)], dim=0)


class DenseReadout(nn.Module):
    """Attention-free head of about the same size: z = W_o tanh(W_p phi + W_t tokens + b) + c.

    ``margin_detach`` (step 5b): the margin logit (last output) has its own row ``out_mu`` and reads
    a stop-gradient copy of the hidden features, z_mu = w_mu . stopgrad(h) + c_mu, so a loss on the margin only
    reaches ``out_mu`` (never the shared hidden layer, the tokens, the loss net or the poles). Forward values are
    identical to the shared layout; legacy checkpoints (one ``out`` layer with the margin row last) load into it.
    """

    def __init__(self, n_phi: int, n_tok: int, hidden: int, n_out: int, zero_init_head: bool = True,
                 margin_detach: bool = False) -> None:
        super().__init__()
        self.margin_detach = bool(margin_detach)
        self.fc_phi = nn.Linear(n_phi, hidden)
        self.fc_tok = nn.Linear(n_tok, hidden, bias=False)
        self.out = nn.Linear(hidden, n_out - 1 if self.margin_detach else n_out)
        self.out_mu = nn.Linear(hidden, 1) if self.margin_detach else None
        if zero_init_head:
            for lin in (self.out, self.out_mu):
                if lin is not None:
                    nn.init.zeros_(lin.weight)
                    nn.init.zeros_(lin.bias)

    def forward(self, phi: Tensor, tokens: Tensor, return_attn: bool = False):
        """phi [N, 14], tokens [N, K*D] -> logits [N, n_out]."""
        h = torch.tanh(self.fc_phi(phi) + self.fc_tok(tokens))
        if self.out_mu is None:
            z = self.out(h)
        else:
            z = _detached_readout(h, self.out.weight, self.out.bias, self.out_mu.weight, self.out_mu.bias)
        return (z, None) if return_attn else z

    def margin_inputs(self, phi: Tensor, tokens: Tensor) -> Tensor:
        """Features the margin row reads: the hidden layer h [N, hidden] (stage-2 margin training caches them)."""
        return torch.tanh(self.fc_phi(phi) + self.fc_tok(tokens))

    def margin_layer(self) -> nn.Module:
        """The margin row (``out_mu``; ``margin_detach`` only)."""
        if self.out_mu is None:
            raise ValueError("the margin row has its own parameters only with margin_detach")
        return self.out_mu

    def readout_params(self) -> tuple[Tensor, Tensor]:
        """(W [n_out, hidden], c [n_out]) of the full readout (margin row last), detached (export)."""
        w, b = self.out.weight.detach(), self.out.bias.detach()
        if self.out_mu is not None:
            w, b = torch.cat([w, self.out_mu.weight.detach()]), torch.cat([b, self.out_mu.bias.detach()])
        return w, b

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        if self.margin_detach:
            _split_last_row(state_dict, prefix + "out.", prefix + "out_mu.", ("weight", "bias"), self.out.out_features)
        else:
            _merge_last_row(state_dict, prefix + "out_mu.", prefix + "out.", ("weight", "bias"))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


class DriftNet(nn.Module):
    """Drift-correction pseudo-measurement and capped gain (Gemm/Tanh/Sigmoid only)::

        z     = T_c + Z_max tanh(w_z . tanh(W_z x + b_z) + c_z)     x = phi ('phi') or [phi, (m_pm - T_c) / Z_max]
        kappa = kappa_max sigmoid(w_k . phi + c_k),                 kappa_max = Ts / tau_obs_min

    Init: w_z = c_z = 0 (z = T_c), w_k = 0, c_k = logit(kappa_init_frac) (kappa = 0.1 kappa_max).
    """

    def __init__(self, cfg: SFANConfig) -> None:
        super().__init__()
        self.with_m = cfg.drift_z_inputs == "phi_m"
        self.z_max = float(cfg.drift_z_max_k)
        self.kappa_max = float(cfg.ts_s / cfg.drift_tau_obs_min_s)
        self.fc = nn.Linear(cfg.n_phi + (1 if self.with_m else 0), cfg.drift_hidden)
        self.out = nn.Linear(cfg.drift_hidden, 1)
        self.gain = nn.Linear(cfg.n_phi, 1)
        frac = float(cfg.drift_kappa_init_frac)
        if cfg.drift_masked_phi:                    # observability ablation: hidden phi channels (z and kappa)
            names = list(cfg.phi_all)
            mask = torch.ones(cfg.n_phi)
            mask[[names.index(n) for n in cfg.drift_masked_phi]] = 0.0
            self.register_buffer("in_mask", mask)
        else:
            self.in_mask = None
        with torch.no_grad():
            self.out.weight.zero_()
            self.out.bias.zero_()
            self.gain.weight.zero_()
            self.gain.bias.fill_(math.log(frac / (1.0 - frac)))

    def forward(self, phi: Tensor, coolant: Tensor, m_pm: Tensor) -> tuple[Tensor, Tensor]:
        """phi [..., F], coolant / m_pm [...] (degC) -> (z [...] degC, kappa [...] per step)."""
        if self.in_mask is not None:
            phi = phi * self.in_mask
        x = torch.cat([phi, ((m_pm - coolant) / self.z_max)[..., None]], dim=-1) if self.with_m else phi
        z = coolant + self.z_max * torch.tanh(self.out(torch.tanh(self.fc(x)))[..., 0])
        kappa = self.kappa_max * torch.sigmoid(self.gain(phi)[..., 0])
        return z, kappa


class ObserverGain(nn.Module):
    """S2 observer gain, a restriction of the plan's l(phi) to a scalar schedule times fixed signed
    per-state directions::

        g      = sigmoid(w_g . phi + c_g)  in (0, 1)                 (one Gemm + Sigmoid)
        l_b,k  = L tanh(nu_b,k)            [K]     boundary states, per step and K of innovation
        l_s,kj = L / S_k tanh(nu_s,kj)     [K, J]  loss states, per step and K (S_k = observer_s_scale_k)
        L      = Ts / tau_obs              (|step nudge| <= L |innovation| on every boundary state)

    Init: g = 0.5, nu_b = 0.5 (boundary states pulled towards the sensor), nu_s = 0.
    """

    def __init__(self, cfg: SFANConfig) -> None:
        super().__init__()
        self.l_max = float(cfg.ts_s / cfg.observer_tau_min_s)
        self.s_scale = float(cfg.observer_s_scale_k)
        self.gate = nn.Linear(cfg.n_phi, 1)
        self.nu_s = nn.Parameter(torch.zeros(cfg.K, cfg.J))
        self.nu_b = nn.Parameter(torch.full((cfg.K,), 0.5))
        with torch.no_grad():
            self.gate.weight.zero_()
            self.gate.bias.zero_()

    def gains(self) -> tuple[Tensor, Tensor]:
        """(l_s [K, J] in 1/K, l_b [K] dimensionless) per unit gate."""
        return self.l_max / self.s_scale * torch.tanh(self.nu_s), self.l_max * torch.tanh(self.nu_b)

    def forward(self, phi: Tensor) -> Tensor:
        """phi [..., F] -> g [...] in (0, 1)."""
        return torch.sigmoid(self.gate(phi)[..., 0])


class InnovationGain(nn.Module):
    """Step 18 S3: the rotor-level correction from a measured output's innovation::

        r_t   = LP_tau(innov)_t-1,   innov_t = T_meas,t - y_sensor,t       (one pole, unit DC gain, delayed one step)
        y_pm  += G(phi_t) r_t,       G = g_max sigmoid(w . phi + c)          (w = 0, c = logit(G_init / g_max) at init)
        tau   = tau_min (tau_max / tau_min)^sigmoid(tau_nu)                  (log tau learnable and bounded)

    ``innovation_gain_max`` = 0 switches the correction off (G = 0: the test that S3 reproduces the base model).
    """

    def __init__(self, cfg: SFANConfig) -> None:
        super().__init__()
        self.g_max = float(cfg.innovation_gain_max)
        self.ts = float(cfg.ts_s)
        self.log_tau_min, self.log_tau_max = math.log(cfg.innovation_tau_min_s), math.log(cfg.innovation_tau_max_s)
        span = max(self.log_tau_max - self.log_tau_min, 1e-12)
        frac = min(max((math.log(cfg.innovation_tau_init_s) - self.log_tau_min) / span, 1e-6), 1.0 - 1e-6)
        self.tau_nu = nn.Parameter(torch.tensor(math.log(frac / (1.0 - frac))))
        self.gate = nn.Linear(cfg.n_phi, 1)
        with torch.no_grad():
            self.gate.weight.zero_()
            g0 = cfg.innovation_gain_init / self.g_max if self.g_max > 0.0 else 0.5
            g0 = min(max(g0, 1e-6), 1.0 - 1e-6)
            self.gate.bias.fill_(math.log(g0 / (1.0 - g0)))

    def tau(self) -> Tensor:
        """Low-pass time constant [s] (bounded)."""
        return torch.exp(self.log_tau_min + (self.log_tau_max - self.log_tau_min) * torch.sigmoid(self.tau_nu))

    def log_a(self) -> Tensor:
        """log a of the one-pole low-pass, -Ts / tau."""
        return -self.ts / self.tau()

    def forward(self, phi: Tensor) -> Tensor:
        """phi [..., F] -> G [...] in (0, g_max)."""
        return self.g_max * torch.sigmoid(self.gate(phi)[..., 0])


def attention_param_count(cfg: SFANConfig) -> int:
    """Parameters of the attention head for ``cfg`` (used to size the Dense alternative)."""
    d, K, D, nq = cfg.d_att, cfg.K, cfg.token_dim, len(cfg.query_names)
    n_mu = 1 if cfg.margin_head else 0
    return D * d + K * d + cfg.n_phi * nq * d + nq * d + 2 * d * d + (nq + n_mu) * (d + 1)


def dense_hidden_for(cfg: SFANConfig) -> int:
    """Hidden width h of ``DenseReadout`` whose size (F + K D + 1 + n_out) h + n_out matches the attention."""
    if cfg.dense_hidden is not None:
        return int(cfg.dense_hidden)
    n_out = len(cfg.query_names) + (1 if cfg.margin_head else 0)
    per_h = cfg.n_phi + cfg.K * cfg.token_dim + 1 + n_out
    return max(1, round((attention_param_count(cfg) - n_out) / per_h))


# ------------------------------------------------------------------------------------------------
# NPU part
# ------------------------------------------------------------------------------------------------
class SFANStepNet(nn.Module):
    """Per-step NPU graph: (phi [B,14], state_tokens [B, K(J+1)]) -> (P, g, rho, mu).

    P [B, J_learned] (None for the Wiener variant, whose loss net runs on filtered phi via ``loss``),
    g [B, K] (None without schedule), rho [B, Nq], mu [B, 1] (None without corrections / margin head).
    Works on any leading batch shape for the loss/schedule parts; the head flattens to [N, ...].
    """

    def __init__(self, cfg: SFANConfig) -> None:
        super().__init__()
        self.cfg = cfg
        idx = {n: i for i, n in enumerate(cfg.phi_base)}
        self.loss = LossNet(cfg.n_phi, cfg.loss_hidden, cfg.n_learned, len(FEEDBACK_OUTPUTS) if cfg.feedback_inputs
                            else 0, cfg.feedback_w_max)
        self.sched = ScheduleNet(cfg.n_phi, cfg.K, [idx[n] for n in cfg.sched_phi_names]) if cfg.schedule else None
        n_q = len(cfg.query_names)
        n_out = n_q + (1 if cfg.margin_head else 0)
        if not cfg.corrections:
            self.head = None
        elif cfg.attention:
            margin_row = cfg.query_names.index(cfg.margin_query) if cfg.margin_head else None
            self.head = TimeScaleAttention(cfg.n_phi, cfg.K, cfg.token_dim, n_q, cfg.d_att, margin_row,
                                           cfg.zero_init_head, cfg.margin_detach)
        else:
            self.head = DenseReadout(cfg.n_phi, cfg.K * cfg.token_dim, dense_hidden_for(cfg), n_out,
                                     cfg.zero_init_head, cfg.margin_detach and cfg.margin_head)

    def schedule(self, phi: Tensor) -> Tensor | None:
        """g [..., K] or None (constant poles)."""
        return None if self.sched is None else self.sched(phi)

    def head_outputs(self, phi: Tensor, tokens: Tensor, return_attn: bool = False):
        """(rho [..., Nq], mu [..., 1] or None[, A [..., Nq, K]]) for any leading shape."""
        lead = phi.shape[:-1]
        z, A = self.head(phi.reshape(-1, phi.shape[-1]), tokens.reshape(-1, tokens.shape[-1]), return_attn=True)
        n_q = len(self.cfg.query_names)
        rho = torch.tanh(z[:, :n_q]).reshape(lead + (n_q,))
        mu = torch.sigmoid(z[:, n_q:n_q + 1]).reshape(lead + (1,)) if self.cfg.margin_head else None
        if return_attn:
            return rho, mu, (A.reshape(lead + A.shape[1:]) if A is not None else None)
        return rho, mu

    def forward(self, phi: Tensor, state_tokens: Tensor, fb: Tensor | None = None):
        """One NPU call: (P, g, rho, mu); absent parts are None. ``fb`` [B, 2]: scaled fed-back temperatures of the
        step-10 ``feedback_inputs`` models (loss net only)."""
        if fb is not None:
            P = self.loss(phi, fb) if self.cfg.hammerstein else None
            g = self.schedule(phi)
            rho, mu = self.head_outputs(phi, state_tokens) if self.head is not None else (None, None)
            return P, g, rho, mu
        P = self.loss(phi) if self.cfg.hammerstein else None
        g = self.schedule(phi)
        rho, mu = self.head_outputs(phi, state_tokens) if self.head is not None else (None, None)
        return P, g, rho, mu


# ------------------------------------------------------------------------------------------------
# MCU (fp32) part
# ------------------------------------------------------------------------------------------------
@dataclass
class SFANState:
    """Recurrent state: s [B, K, J] (Wiener: [B, K, 14]), b [B, K] degC, c [B, Ncorr] K (or None).

    Delayed-injection form only: ``u_prev`` [B, S + 1] = pending one-pole input of the previous step
    [drive (P or phi) ; T_b], ``c_prev`` [B, Ncorr] = pending correction input. ``None`` means "first step"
    (u_-1 = u_0, c_-1 = c_0); the ZOH form never sets them.
    """

    s: Tensor
    b: Tensor
    c: Tensor | None = None
    u_prev: Tensor | None = None
    c_prev: Tensor | None = None
    e: Tensor | None = None          # [B] drift-correction state (K), drift models only
    d_prev: Tensor | None = None     # [B, 2] pending drift input (kappa_t-1, z_t-1 - m_pm,t-1); None = first step
    o_prev: Tensor | None = None     # [B, 2] pending observer input (g_t-1, T_sw,meas,t-1 - T^_sw,t-1); None = none
    q: Tensor | None = None          # [B] init uncertainty of the 'init' drift-gain schedule (1 = unknown, 0 = known)
    fb_prev: Tensor | None = None    # [B, 2] step 10: pending fed-back outputs (T^_sw, T^_pm)_t-1 degC; None = first step
    sr: Tensor | None = None         # [B, K - 1, Js] step 22: series states q_p,j (same unit as s), series models only

    def flat(self) -> Tensor:
        """[B, n_state] = [s (k-major) | b | c | e | q | u_prev | c_prev | d_prev | o_prev | fb_prev | sr (p-major)]
        (absent parts skipped; the step-22 series states come last, so every earlier layout is unchanged)."""
        e = self.e[:, None] if self.e is not None else None
        q = self.q[:, None] if self.q is not None else None
        sr = self.sr.flatten(1) if self.sr is not None else None
        parts = [self.s.flatten(1), self.b] + [x for x in (self.c, e, q, self.u_prev, self.c_prev, self.d_prev,
                                                            self.o_prev, self.fb_prev, sr) if x is not None]
        return torch.cat(parts, dim=1)

    @staticmethod
    def from_flat(x: Tensor, K: int, S: int, n_corr: int, n_u: int = 0, n_c: int = 0, n_e: int = 0,
                  n_d: int = 0, n_o: int = 0, n_q: int = 0, n_f: int = 0, n_sr: int = 0) -> "SFANState":
        """Inverse of ``flat`` (S = J, or 14 for Wiener; n_corr = 0 without corrections; n_u = S + 1 and
        n_c = n_corr when the pending inputs of the delayed-injection form are present, else 0; n_e = 1 for
        drift models, n_q = 1 for the 'init' gain schedule, n_d = 2 / n_o = 2 when the pending drift / observer
        inputs are present, n_f = 2 when the pending step-10 feedback is present)."""
        i = K * S
        s = x[:, :i].reshape(-1, K, S)
        b = x[:, i:i + K]
        i += K
        out = []
        for n in (n_corr, n_e, n_q, n_u, n_c, n_d, n_o, n_f):
            out.append(x[:, i:i + n] if n else None)
            i += n
        c, e, q, u_prev, c_prev, d_prev, o_prev, fb_prev = out
        sr = x[:, i:i + (K - 1) * n_sr].reshape(-1, K - 1, n_sr) if n_sr else None   # step 22: n_sr series channels
        return SFANState(s, b, c, u_prev, c_prev, e[:, 0] if e is not None else None, d_prev, o_prev,
                         q[:, 0] if q is not None else None, fb_prev, sr)


class SFANDynamics(nn.Module):
    """fp32 MCU part: poles, boundary temperature, Foster spine, tokens, correction inputs."""

    def __init__(self, cfg: SFANConfig) -> None:
        super().__init__()
        self.cfg = cfg
        K, J, O = cfg.K, cfg.J, len(cfg.outputs)
        tau0 = torch.tensor(cfg.tau0_init_s, dtype=torch.float64)
        gaps = torch.diff(torch.log(tau0), prepend=torch.tensor([math.log(cfg.tau_min_s)], dtype=torch.float64))
        self.delta = nn.Parameter(inverse_softplus(gaps).to(torch.get_default_dtype()))
        self.eta = nn.Parameter(torch.tensor(float(cfg.eta_init)))
        self.varpi = nn.Parameter(torch.zeros(O, K))
        if cfg.copper_residue_nonneg:               # step 10 (rpos): copper column through softplus, same init value
            raw = torch.full((O, K, J), float(cfg.r_init_eff_k), dtype=torch.float64)
            if 0 in cfg.series_channels:            # step 22: the copper gain spread over 2K - 1 terms
                raw[..., 0] = float(cfg.series_copper_init_k)
            raw[..., 0] = inverse_softplus(raw[..., 0])
            self.R_raw = nn.Parameter(raw.to(torch.get_default_dtype()))
        else:
            self.R = nn.Parameter(torch.full((O, K, J), float(cfg.r_init_eff_k)))
        if cfg.series_channels:                     # step 22: series weights, created only when switched on
            if 0 in cfg.series_channels:            # copper: softplus >= 0, start = the copper residues' start
                w0 = inverse_softplus(torch.full((O, K - 1), float(cfg.series_copper_init_k), dtype=torch.float64))
                self.Wc_raw = nn.Parameter(w0.to(torch.get_default_dtype()))
            n_l = sum(1 for j in cfg.series_channels if j != 0)
            if n_l:                                 # learned channels: plain signed weights, start 0
                self.Wl = nn.Parameter(torch.zeros(O, K - 1, n_l))
        if cfg.ambient_learn:                       # step 18 A2: the ambient input replaced by a learnable constant
            self.t_amb = nn.Parameter(torch.tensor(float(cfg.ambient_learn_init_c)))
        if cfg.copper_temp_coeff:                   # step 10 (fb-copper): alpha = alpha_max sigmoid(a)
            p = cfg.copper_alpha_init_per_k / cfg.copper_alpha_max_per_k
            logit = torch.tensor(math.log(p / (1.0 - p)))
            if cfg.copper_alpha_learn:
                self.cu_alpha_logit = nn.Parameter(logit)
            else:                                   # arm fb-copper-fixed: physical coefficient, not trained
                self.register_buffer("cu_alpha_logit", logit)
        q = cfg.query_names
        self.point_rows = ([q.index(n) for n in ("pm", "sw", "st", "sy")] if cfg.output_names is None
                           else list(range(len(cfg.outputs))))
        if cfg.beta_slow is not None:               # step 15: per-pole schedule range (not in the state_dict)
            self.register_buffer("beta_vec", torch.tensor(cfg.beta_per_pole), persistent=False)

    def __getattr__(self, name: str):
        """``R`` of a ``copper_residue_nonneg`` model (step 10) = the effective residues [O, K, J]: column 0 (anchored
        copper) = softplus(R_raw[..., 0]) >= 0, the rest = R_raw. Every reader of ``dyn.R`` (spine, oracle init,
        headroom, learned constants, export) therefore sees the constrained values. Default models keep ``R`` as
        the plain parameter (this branch is never taken)."""
        if name == "R":
            params = self.__dict__.get("_parameters")
            if params is not None and "R_raw" in params:
                raw = params["R_raw"]
                return torch.cat([Fn.softplus(raw[..., :1]), raw[..., 1:]], dim=-1)
        return super().__getattr__(name)

    def alpha_cu(self) -> Tensor:
        """Temperature coefficient of the copper channel alpha = alpha_max sigmoid(a) [1/K] (step 10, fb-copper)."""
        return self.cfg.copper_alpha_max_per_k * torch.sigmoid(self.cu_alpha_logit)

    # -- poles ---------------------------------------------------------------------------------
    def log_tau0(self) -> Tensor:
        """log tau0_k = log tau_min + cumsum(softplus(delta)) [K] (strictly increasing)."""
        return math.log(self.cfg.tau_min_s) + torch.cumsum(Fn.softplus(self.delta), dim=0)

    def tau0(self) -> Tensor:
        """Nominal time constants [K] in s."""
        return torch.exp(self.log_tau0())

    def log_a(self, g: Tensor | None) -> Tensor:
        """log a = -Ts / (tau0 exp(beta g)) [..., K]; g None -> constant poles [K]. With ``beta_slow`` (step 15) beta
        is the per-pole vector ``beta_vec`` [K]."""
        if g is None:
            e = self.log_tau0()
        elif self.cfg.beta_slow is None:
            e = self.log_tau0() + self.cfg.beta * g
        else:
            e = self.log_tau0() + self.beta_vec * g
        return -self.cfg.ts_s * torch.exp(-e)

    def log_a_r(self) -> float:
        """log a of the correction low-pass, -Ts / tau_r."""
        return -self.cfg.ts_s / self.cfg.tau_r_s

    # -- boundary / spine / tokens -------------------------------------------------------------
    def boundary(self, coolant: Tensor, ambient: Tensor) -> Tensor:
        """T_b = T_c + sigmoid(eta) (T_a - T_c), any shape, degC. Step 18 A2 (``ambient_learn``): T_a is the learnable
        constant ``t_amb`` and the ambient input is ignored."""
        if self.cfg.ambient_learn:
            ambient = self.t_amb.to(coolant.dtype).expand_as(coolant)
        return coolant + torch.sigmoid(self.eta) * (ambient - coolant)

    def pi(self) -> Tensor:
        """Boundary weights pi [O, K], rows sum to 1 (unit DC gain from T_b)."""
        return torch.softmax(self.varpi, dim=-1)

    def series_weights(self) -> Tensor:
        """Step 22: effective series weights W [O, K - 1, Js] in the order of ``series_channels``: softplus (>= 0) for
        the anchored copper channel, the plain signed parameter for a learned channel."""
        cols, il = [], 0
        for j in self.cfg.series_channels:
            if j == 0:
                cols.append(Fn.softplus(self.Wc_raw))
            else:
                cols.append(self.Wl[..., il])
                il += 1
        return torch.stack(cols, dim=-1)

    def spine(self, P: Tensor, b: Tensor, q: Tensor | None = None) -> Tensor:
        """m [..., O] = sum_k pi_o,k b_k + sum_k,j R_o,k,j P_k,j for P [..., K, J], b [..., K]; step 22: plus
        sum_p,j W_o,p,j q_p,j for the series states q [..., K - 1, Js]."""
        m = torch.einsum("...k,ok->...o", b, self.pi()) + torch.einsum("...kj,okj->...o", P, self.R)
        if q is not None:
            m = m + torch.einsum("...pj,opj->...o", q, self.series_weights())
        return m

    def tokens(self, P: Tensor, b: Tensor, coolant: Tensor) -> Tensor:
        """Token-major [..., K (J+1)]: per pole [P_k,1..J, (b_k - T_c) / scale]."""
        bt = (b - coolant.unsqueeze(-1)) / self.cfg.token_temp_scale_k
        return torch.cat([P, bt.unsqueeze(-1)], dim=-1).flatten(-2)

    def correction_inputs(self, rho: Tensor, mu: Tensor | None) -> Tensor:
        """c = [r_max rho ; M_max mu] [..., Ncorr] in K."""
        parts = [self.cfg.r_max_k * rho] + ([self.cfg.margin_max_k * mu] if mu is not None else [])
        return torch.cat(parts, dim=-1)


# ------------------------------------------------------------------------------------------------
# wrapper
# ------------------------------------------------------------------------------------------------
@dataclass
class SFANOutput:
    """Outputs of ``SFAN.forward_profiles`` ([B, T, .] tensors, degC / K)."""

    y: Tensor                      # [B, T, 4] predictions pm, sw, st, sy (degC)
    y_lin: Tensor                  # [B, T, 4] Foster spine only
    corrections: Tensor | None     # [B, T, Ncorr] low-passed corrections, rows query_names (+ margin)
    margin: Tensor | None          # [B, T] upper-bound margin (>= 0)
    r_upper: Tensor | None         # [B, T] low-passed pm+ correction (5-row layout only)
    final_state: SFANState
    aux: dict[str, Tensor] = field(default_factory=dict)

    def upper(self) -> Tensor:
        """Upper-bound head without conformal offset: stopgrad(y_pm) + margin (+ r_pm+) [B, T]."""
        if self.margin is None:
            raise ValueError("model has no margin head")
        up = self.y[..., 0].detach() + self.margin
        return up + self.r_upper if self.r_upper is not None else up


@dataclass
class SFANStepOutput:
    """Outputs of one ``SFAN.step`` / ``forecast_hold`` call ([B, .])."""

    y: Tensor                      # [B, 4]
    y_lin: Tensor                  # [B, 4]
    margin: Tensor | None          # [B]
    r_upper: Tensor | None         # [B]


@dataclass
class HeadroomResult:
    """Closed-form copper-loss headroom at horizon N, per lane [B]."""

    rho2: Tensor        # allowed scaling of the present copper loss P_1 (current scale = sqrt(rho2))
    rho: Tensor         # sqrt(max(rho2, 0))
    p1_allowed: Tensor  # absolute allowed P_1 = i~_s^2 (valid also at zero present current)
    y_free: Tensor      # forecast without copper loss, degC
    G: Tensor           # [B, J] step-response gains G_j(N) = sum_k R_o,k,j (1 - a_k^N), K per unit P
    feasible: Tensor    # bool: G_1 > 0 and the target is reachable with P_1 >= 0


class SFAN(nn.Module):
    """Scheduled-Foster Attention Network (module docstring)."""

    def __init__(self, cfg: SFANConfig | None = None, **overrides: Any) -> None:
        super().__init__()
        cfg = SFANConfig(**overrides) if cfg is None else (replace(cfg, **overrides) if overrides else cfg)
        self.cfg = cfg
        assert_exponent_bound(cfg.chunk, cfg.ts_s, cfg.tau_min_eff_s, cfg.max_exponent)
        assert_exponent_bound(cfg.chunk, cfg.ts_s, cfg.tau_r_s, cfg.max_exponent)
        self.net = SFANStepNet(cfg)
        self.dyn = SFANDynamics(cfg)
        idx = {n: i for i, n in enumerate(cfg.phi_base)}
        self.copper_idx = idx[cfg.copper_phi_name]
        self.temp_idx = [idx[c] for c in ("coolant", "ambient") if c in idx]
        self.fb_rows = list(FEEDBACK_ROWS)          # step 10: output rows fed back, (T_sw, T_pm)
        self.series_idx = list(cfg.series_channels)  # step 22: loss channels with series states
        # step 3 options: created only when switched on (state_dict of the base model unchanged)
        if cfg.drift:
            self.drift_net = DriftNet(cfg)
        if cfg.observer:
            self.obs = ObserverGain(cfg)
        self.sensor_row = cfg.outputs.index(cfg.observer_sensor) if cfg.observer_sensor in cfg.outputs else None
        if cfg.innovation_on:                       # step 18 S3: created only when switched on
            assert_exponent_bound(cfg.chunk, cfg.ts_s, cfg.innovation_tau_min_s, cfg.max_exponent)
            self.inn = InnovationGain(cfg)
        self.innovation_row = cfg.outputs.index(cfg.innovation_sensor) if cfg.innovation_on else None
        # step 16: the jointly trained initializer, built LAST (its weights are drawn from the global RNG
        # after every other part, so the rest of the model is bit-identical to the same config without it at the same
        # seed); created only when switched on (state_dict and parameter order of every other model unchanged)
        if cfg.f0_joint is not None:
            from thermal.models.sfan_init import F0Config, F0Init     # lazy: sfan_init imports this module

            self.f0 = F0Init(F0Config.from_dict(cfg.f0_joint), self)

    # -- helpers -------------------------------------------------------------------------------
    @property
    def has_f0(self) -> bool:
        """True when the model carries a jointly trained initializer (``SFANConfig.f0_joint``, init ``'f0'``)."""
        return "f0" in self._modules

    @property
    def state_width(self) -> int:
        """Per-pole width of s: J (Hammerstein) or n_phi (Wiener)."""
        return self.cfg.J if self.cfg.hammerstein else self.cfg.n_phi

    @property
    def n_corr_state(self) -> int:
        """Low-passed correction channels in the state (0 without corrections)."""
        return self.cfg.n_corr if self.cfg.corrections else 0

    @property
    def n_pending(self) -> tuple[int, int]:
        """Widths (n_u, n_c) of the pending inputs of the delayed-injection form ((0, 0) for ZOH)."""
        if not self.cfg.delayed_injection:
            return 0, 0
        return self.state_width + 1, self.n_corr_state

    @property
    def n_pending_extra(self) -> tuple[int, int]:
        """Widths (n_d, n_o) of the pending drift / observer inputs (2 each when the option is on)."""
        return (2 if self.cfg.drift else 0), (2 if self.cfg.observer else 0)

    @property
    def has_q(self) -> bool:
        """True for drift models with the 'init' gain schedule (state q)."""
        return self.cfg.drift and self.cfg.drift_gain_schedule == "init"

    @property
    def n_state_core(self) -> int:
        """State length without the pending inputs: s, b, cbar (+ e, q for drift models)."""
        return (self.cfg.K * self.state_width + self.cfg.K + self.n_corr_state + (1 if self.cfg.drift else 0)
                + (1 if self.has_q else 0) + self.n_series)

    @property
    def n_series(self) -> int:
        """Step 22: number of series states (K - 1 per series channel; 0 for every other model)."""
        return (self.cfg.K - 1) * len(self.cfg.series_channels)

    @property
    def n_pending_fb(self) -> int:
        """Width of the pending step-10 feedback (T^_sw, T^_pm)_t-1: 2 for feedback models, else 0."""
        return len(FEEDBACK_OUTPUTS) if self.cfg.feedback_on else 0

    @property
    def n_state(self) -> int:
        """Length of the full flat state vector (with the pending inputs of the delayed form, drift, observer, and the
        step-10 feedback)."""
        return self.n_state_core + sum(self.n_pending) + sum(self.n_pending_extra) + self.n_pending_fb

    def state_from_flat(self, x: Tensor) -> SFANState:
        """Flat state [B, n_state] (or [B, n_state_core] without pending inputs) -> ``SFANState``."""
        if x.shape[1] == self.n_state:
            n_u, n_c = self.n_pending
            n_d, n_o = self.n_pending_extra
            n_f = self.n_pending_fb
        elif x.shape[1] == self.n_state_core:
            n_u = n_c = n_d = n_o = n_f = 0
        else:
            raise ValueError(f"flat state width {x.shape[1]} (expected {self.n_state} or {self.n_state_core})")
        return SFANState.from_flat(x, self.cfg.K, self.state_width, self.n_corr_state, n_u, n_c,
                                   1 if self.cfg.drift else 0, n_d, n_o, 1 if self.has_q else 0, n_f,
                                   len(self.cfg.series_channels))

    @property
    def log_lambda(self) -> float:
        """log of the drift-state leak: -Ts / drift_lambda_tau_s (plan form) or -Ts / drift_init_tau_s ('init')."""
        tau = self.cfg.drift_init_tau_s if self.has_q else self.cfg.drift_lambda_tau_s
        return -self.cfg.ts_s / tau

    def channels(self, x: Tensor, learned: Tensor | None = None, fb: Tensor | None = None) -> Tensor:
        """Loss channels [..., J] from phi-like x [..., 14]: [x[i_s2] (anchored), learned].

        Step-10 feedback models need ``fb`` [..., 2] = the delayed fed-back outputs (T_sw, T_pm) in degC (clamped
        here): P_1 = i~_s^2 (1 + alpha (T_sw - T_ref)) (``copper_temp_coeff``) and the learned channels read the
        scaled fb (``feedback_inputs``; unless ``learned`` is given, which must then come from the same fb)."""
        if self.cfg.feedback_on:
            return self._channels_fb(x, learned, fb)
        lp = self.net.loss(x) if learned is None else learned
        if self.cfg.anchored_copper:
            return torch.cat([x[..., self.copper_idx:self.copper_idx + 1], lp], dim=-1)
        return lp

    # -- step 10: temperature-dependent losses -------------------------------------------------------
    def _fb_clamped(self, fb: Tensor) -> Tensor:
        """Fed-back temperatures clamped to [feedback_t_min_c, feedback_t_max_c] (degC)."""
        return fb.clamp(self.cfg.feedback_t_min_c, self.cfg.feedback_t_max_c)

    def fb_net_input(self, fb: Tensor | None) -> Tensor | None:
        """Scaled loss-net input clamp(fb) / feedback_scale_c of ``feedback_inputs`` models, else None."""
        if fb is None or not self.cfg.feedback_inputs:
            return None
        return self._fb_clamped(fb) / self.cfg.feedback_scale_c

    def _channels_fb(self, x: Tensor, learned: Tensor | None, fb: Tensor | None) -> Tensor:
        if fb is None:
            raise ValueError("feedback models need the fed-back temperatures fb [..., 2] (degC; T_sw, T_pm)")
        cfg = self.cfg
        if learned is None:
            learned = self.net.loss(x, self.fb_net_input(fb)) if cfg.feedback_inputs else self.net.loss(x)
        cu = x[..., self.copper_idx:self.copper_idx + 1]
        if cfg.copper_temp_coeff:
            t_sw = self._fb_clamped(fb[..., :1])
            cu = cu * (1.0 + self.dyn.alpha_cu() * (t_sw - cfg.copper_t_ref_c))
        return torch.cat([cu, learned], dim=-1)

    def output_of_state(self, state: SFANState) -> Tensor:
        """Outputs [B, 4] read from a state without stepping: spine(s, b) + cbar (point rows) (+ e on pm) -- the
        "previous output" y_-1 of a fresh initial state (step-10 first-step feedback convention)."""
        y = self.dyn.spine(self.loss_states(state.s), state.b, state.sr)
        if self.cfg.corrections and state.c is not None:
            y = y + state.c[:, self.dyn.point_rows]
        if state.e is not None:
            y = torch.cat([y[:, :1] + state.e[:, None], y[:, 1:]], dim=-1)
        return y

    def initial_feedback(self, state: SFANState) -> Tensor:
        """Feedback (T_sw, T_pm) used at the first step after ``state`` [B, 2]: its pending ``fb_prev`` or, for a
        fresh state, the outputs read from it (``output_of_state``)."""
        if state.fb_prev is not None:
            return state.fb_prev
        return self.output_of_state(state)[:, self.fb_rows]

    def feedback_sequence(self, y: Tensor, fb0: Tensor) -> Tensor:
        """Delayed feedback sequence [B, T, 2] of outputs y [B, T, 4]: [fb0, y_0, ..., y_T-2] on the rows (T_sw,
        T_pm) -- the input of the next fixed-point pass (``fb0`` [B, 2] = ``initial_feedback``)."""
        return self._delay(y[..., self.fb_rows], fb0)

    def loss_states(self, s: Tensor) -> Tensor:
        """Per-pole loss channels [..., K, J]: s itself (Hammerstein) or channels(filtered phi) (Wiener)."""
        return s if self.cfg.hammerstein else self.channels(s)

    def set_spine(self, R: Tensor | None = None, varpi: Tensor | None = None, eta: float | None = None,
                  tau0_s: Sequence[float] | None = None) -> None:
        """Warm start (e.g. from the stage-0 ridge Foster spine)."""
        if R is not None and self.cfg.copper_residue_nonneg:
            raise NotImplementedError("set_spine(R=...) is not defined for copper_residue_nonneg models (step 10)")
        with torch.no_grad():
            if R is not None:
                self.dyn.R.copy_(torch.as_tensor(R, dtype=self.dyn.R.dtype))
            if varpi is not None:
                self.dyn.varpi.copy_(torch.as_tensor(varpi, dtype=self.dyn.varpi.dtype))
            if eta is not None:
                self.dyn.eta.fill_(float(eta))
            if tau0_s is not None:
                t = torch.as_tensor(tau0_s, dtype=torch.float64)
                gaps = torch.diff(torch.log(t), prepend=torch.tensor([math.log(self.cfg.tau_min_s)], dtype=torch.float64))
                self.dyn.delta.copy_(inverse_softplus(gaps).to(self.dyn.delta.dtype))

    # -- initial state -------------------------------------------------------------------------
    def init_state(self, phi0: Tensor, coolant0: Tensor, ambient0: Tensor,
                   init: str | SFANState | Tensor = "cold", y0: Tensor | None = None) -> SFANState:
        """State before the first step (s_{-1}, b_{-1}, cbar_{-1}).

        * ``'cold'``: loss states 0 (Wiener: filtered phi = phi0 with every non-temperature channel 0),
          boundary states b_k = T_b(0), corrections 0.
        * ``'oracle'``: loss states and corrections as cold; boundary states from the measured targets
          y0 [B, 4] at t = 0. Rule ``oracle_rule='lsq'`` (step-2b default): b = T_b(0) 1 + Pi^T (Pi Pi^T
          + lambda I)^-1 (y0 - R P_0 - T_b(0)), the minimum-norm deviation from T_b(0) that matches all
          four outputs when Pi has full row rank (ridge lambda = ``oracle_ridge`` keeps it bounded when
          pi rows are similar). Rule ``'pm'``: b_k = y_pm(0) - (R P_0)_pm for every k, so the pm spine
          output equals the measured pm exactly (stator outputs start at pm(0) plus their own loss part).
          ``'oracle-lsq'`` / ``'oracle-pm'`` select the rule explicitly (evaluation of both protocols).
        * ``'f0'`` (step 16; models with ``SFANConfig.f0_joint`` only): the jointly trained initializer
          ``self.f0`` (``sfan_init.F0Init``) on the t = 0 information (y0 [B, 4], phi(0), T_c(0), T_a(0)): its loss
          states and corrections, boundary states by the ridge fit of the measured rows (``sfan_init.boundary_fit``,
          differentiable: the gradient reaches f0 and, through the fit, Pi and R); P(0) enters f0 detached. Then
          completed as a given ``SFANState``.
        * ``SFANState`` or a flat tensor [B, n_state] (or [B, n_state_core] without pending inputs): used
          as given.

        The returned state never carries pending inputs (delayed form: the first step uses u_-1 = u_0; drift:
        e_-1 = 0 and the first step injects the present (kappa_0, z_0 - m_0); observer: no nudge at t = 0).
        """
        cfg = self.cfg
        if isinstance(init, str) and init == "f0":
            if not self.has_f0:
                raise ValueError("this model has no jointly trained initializer")
            if y0 is None:
                raise ValueError("init 'f0' needs y0 [B, 4]")
            init = self.f0(self, phi0, coolant0, ambient0, y0)
        if isinstance(init, SFANState):
            if cfg.corrections and init.c is None:
                init = replace(init, c=init.b.new_zeros(init.b.shape[0], cfg.n_corr))
            if cfg.drift and init.e is None:
                init = replace(init, e=init.b.new_zeros(init.b.shape[0]))
            if self.has_q and init.q is None:                                 # a running state: known (q = 0)
                init = replace(init, q=init.b.new_zeros(init.b.shape[0]))
            if cfg.series_on and init.sr is None:                             # step 22: series states at zero
                init = replace(init, sr=init.b.new_zeros(init.b.shape[0], cfg.K - 1, len(cfg.series_channels)))
            return init
        if isinstance(init, Tensor):
            return self.state_from_flat(init)
        rule = cfg.oracle_rule
        if init in ("oracle-lsq", "oracle-pm"):
            init, rule = "oracle", init.split("-", 1)[1]
        B = coolant0.shape[0]
        dt, dev = coolant0.dtype, coolant0.device
        if cfg.hammerstein:
            s = torch.zeros(B, cfg.K, cfg.J, dtype=dt, device=dev)
        else:
            rest = torch.zeros_like(phi0)
            rest[:, self.temp_idx] = phi0[:, self.temp_idx]
            s = rest[:, None, :].expand(B, cfg.K, cfg.n_phi).clone()
        tb0 = self.dyn.boundary(coolant0, ambient0)
        c = torch.zeros(B, cfg.n_corr, dtype=dt, device=dev) if cfg.corrections else None
        e = torch.zeros(B, dtype=dt, device=dev) if cfg.drift else None
        sr = (torch.zeros(B, cfg.K - 1, len(cfg.series_channels), dtype=dt, device=dev)   # step 22: as the loss states
              if cfg.series_on else None)
        if init == "cold":
            q = torch.ones(B, dtype=dt, device=dev) if self.has_q else None    # unknown initial state
            return SFANState(s, tb0[:, None].expand(B, cfg.K).clone(), c, e=e, q=q, sr=sr)
        if init != "oracle":
            raise ValueError(f"unknown init {init!r}")
        if y0 is None:
            raise ValueError("oracle init needs y0 [B, 4]")
        target = y0 - torch.einsum("bkj,okj->bo", self.loss_states(s), self.dyn.R)
        if rule == "pm":
            b = target[:, :1].expand(B, cfg.K).clone()
        else:
            Pi = self.dyn.pi()
            gram = Pi @ Pi.T + cfg.oracle_ridge * torch.eye(Pi.shape[0], dtype=Pi.dtype, device=Pi.device)
            w = torch.linalg.solve(gram, (target - tb0[:, None]).T)          # [O, B]
            b = tb0[:, None] + (Pi.T @ w).T
        q = torch.zeros(B, dtype=dt, device=dev) if self.has_q else None       # measured (known) initial state
        return SFANState(s, b, c, e=e, q=q, sr=sr)

    # -- training path -------------------------------------------------------------------------
    def forward_profiles(
        self,
        phi: Tensor,
        coolant: Tensor,
        ambient: Tensor,
        mask: Tensor | None = None,
        init: str | SFANState | Tensor = "cold",
        y0: Tensor | None = None,
        return_aux: bool = False,
        sensor: Tensor | None = None,
        feedback: Tensor | None = None,
    ) -> SFANOutput:
        """Whole profiles in parallel: phi [B, T, F], coolant/ambient [B, T] degC, mask [B, T] bool.

        Exactly the iterated ``step`` (the attention reads the previous state, so the state trajectory
        is scanned first and the attention then runs over all t at once; the drift state is a second scan on
        the pm output). Observer models (S2) need ``sensor`` [B, T] (measured T_sw, degC) and run as a step
        loop: the output feedback of the observer breaks the diagonal scan.

        Step-10 feedback models: ``feedback`` [B, T, 2] (degC) = the delayed fed-back (T_sw, T_pm) used at each step
        (teacher forcing or a fixed-point pass) -> one scan, equal to the step loop whenever ``feedback`` equals
        ``feedback_sequence`` of the step loop's own outputs; ``feedback=None`` -> the closed-loop fixed point
        (``forward_closed_loop``). ``aux['fb0']`` = the first-step feedback (``initial_feedback``).
        """
        cfg = self.cfg
        if cfg.observer:
            return self._forward_loop(phi, coolant, ambient, mask, init, y0, sensor, return_aux)
        if cfg.feedback_on and feedback is None:
            return self.forward_closed_loop(phi, coolant, ambient, mask, init, y0, return_aux)
        B, T, _ = phi.shape
        delayed = cfg.delayed_injection
        st0 = self.init_state(phi[:, 0], coolant[:, 0], ambient[:, 0], init, y0)
        g = self.net.schedule(phi)
        log_a = self.dyn.log_a(g).expand(B, T, cfg.K)
        tb = self.dyn.boundary(coolant, ambient)
        if cfg.feedback_on:                                                   # step 10: state-dependent source
            drive = self.channels(phi, fb=feedback.to(phi.dtype))
        else:
            drive = phi if not cfg.hammerstein else self.channels(phi)        # [B, T, S]
        S = drive.shape[-1]
        u_t = torch.cat([drive, tb[..., None]], dim=-1)                       # [B, T, S + 1] present inputs
        u_in = self._delay(u_t, st0.u_prev) if delayed else u_t               # injected inputs
        u = torch.cat([u_in[:, :, None, :S].expand(B, T, cfg.K, S), u_in[:, :, None, S:].expand(B, T, cfg.K, 1)], -1)
        x0 = torch.cat([st0.s, st0.b[..., None]], dim=-1)
        X = chunked_scan(log_a[..., None], u, x0, mask, cfg.chunk, check=False)
        s, b = X[..., :S], X[..., S]
        P = self.loss_states(s)                                               # [B, T, K, J]
        q_ser = None
        if cfg.series_on:                            # step 22: lag p+1 of the previous loss state of pole p (a second scan)
            s_prev = torch.cat([st0.s[:, None], s[:, :-1]], dim=1)            # [B, T, K, J] state before each step
            q_ser = chunked_scan(log_a[:, :, 1:, None], s_prev[:, :, :-1][..., self.series_idx], st0.sr, mask,
                                 cfg.chunk, check=False)                      # [B, T, K - 1, Js]
        y_lin = self.dyn.spine(P, b, q_ser)
        last = self._last_index(mask, B, T, phi.device)
        ar = torch.arange(B, device=phi.device)
        u_last = u_t[ar, last] if delayed else None
        aux: dict[str, Tensor] = {}
        if return_aux:
            aux = {"log_a": log_a, "tau_s": -cfg.ts_s / log_a, "P_states": P, "b": b, "drive": drive}
            if q_ser is not None:
                aux["q_series"] = q_ser
            if g is not None:
                aux["g"] = g
        cbar = margin = r_up = c_last = cbar_last = None
        y = y_lin
        if cfg.corrections:
            P_prev = torch.cat([self.loss_states(st0.s)[:, None], P[:, :-1]], dim=1)
            b_prev = torch.cat([st0.b[:, None], b[:, :-1]], dim=1)
            tok = self.dyn.tokens(P_prev, b_prev, coolant)                    # [B, T, K(J+1)]
            rho, mu, A = self.net.head_outputs(phi, tok, return_attn=True)
            c_t = self.dyn.correction_inputs(rho, mu)                         # [B, T, Ncorr] present
            c_in = self._delay(c_t, st0.c_prev) if delayed else c_t
            la_r = torch.full((B, T, 1), self.dyn.log_a_r(), dtype=phi.dtype, device=phi.device)
            cbar = chunked_scan(la_r, c_in, st0.c, mask, cfg.chunk, check=False)  # [B, T, Ncorr]
            y = y_lin + cbar[..., self.dyn.point_rows]
            margin = cbar[..., -1] if cfg.margin_head else None
            r_up = cbar[..., cfg.query_names.index("pm_plus")] if (cfg.margin_head and cfg.pm_plus_row) else None
            if return_aux:
                aux.update({"rho": rho, "tokens": tok})
                if mu is not None:
                    aux["mu"] = mu
                if A is not None:
                    aux["attn"] = A
            c_last = c_t[ar, last] if delayed else None
            cbar_last = cbar[:, -1]
        fin = SFANState(s[:, -1], b[:, -1], cbar_last, u_last, c_last, sr=q_ser[:, -1] if q_ser is not None else None)
        if cfg.drift:
            m = y[..., 0]
            e, z, kappa, fin.e, fin.d_prev, fin.q = self.drift_correction(phi, coolant, m, mask, st0.e, st0.d_prev,
                                                                          st0.q)
            y = torch.cat([(m + e)[..., None], y[..., 1:]], dim=-1)
            if return_aux:
                aux.update({"m_pm": m, "z": z, "kappa": kappa, "e": e})
        if cfg.innovation_on:                        # step 18 S3: rotor level from the low-passed sensor innovation
            if sensor is None:
                raise ValueError("innovation models (S3) need the measured sensor signal (sensor [B, T])")
            innov = sensor.to(y.dtype) - y[..., self.innovation_row]                       # [B, T] T_meas - y_sensor
            zero = torch.zeros(B, 1, dtype=y.dtype, device=y.device)
            r_in = self._delay(innov[..., None], zero)                                     # delayed one step, r_-1 = 0
            la_i = self.inn.log_a().to(y.dtype).reshape(1, 1, 1).expand(B, T, 1)
            r_inn = chunked_scan(la_i, r_in, zero, mask, cfg.chunk, check=False)[..., 0]  # [B, T] LP of the innovation
            g_inn = self.inn(phi).to(y.dtype)
            y = torch.cat([(y[..., 0] + g_inn * r_inn)[..., None], y[..., 1:]], dim=-1)
            if return_aux:
                aux.update({"innov": innov, "r_inn": r_inn, "g_inn": g_inn, "tau_inn_s": self.inn.tau()})
        if cfg.feedback_on:
            fin.fb_prev = y[ar, last][:, self.fb_rows]
            aux["fb0"] = self.initial_feedback(st0)
        return SFANOutput(y, y_lin, cbar, margin, r_up, fin, aux)

    def forward_closed_loop(self, phi: Tensor, coolant: Tensor, ambient: Tensor, mask: Tensor | None = None,
                            init: str | SFANState | Tensor = "cold", y0: Tensor | None = None,
                            return_aux: bool = False, fb_start: Tensor | None = None,
                            max_passes: int | None = None, tol_k: float | None = None) -> SFANOutput:
        """Closed-loop prediction of a step-10 feedback model by fixed-point (waveform) iteration of the scan.

        Pass n runs ``forward_profiles(feedback=fb_n)``; fb_n+1 = ``feedback_sequence`` of its outputs; stop when
        max |fb_n+1 - fb_n| over the valid steps < ``tol_k`` (default ``cfg.feedback_tol_k``) or after
        ``max_passes`` (``cfg.feedback_max_passes``). Start: ``fb_start`` [B, T, 2] or the first-step feedback held
        constant. The returned output is the last pass (its fed-back sequence differs from its own delayed outputs
        by the final residual); a contraction with loop gain g < 1 converges geometrically (rate ~ g per pass),
        the limit equals the step loop with true self-feedback (``forward_step_loop``).
        ``aux``: 'fb_passes', 'fb_resid_k' (final residual), 'fb_resid_hist' [passes], 'fb0'. Runs with the caller's
        grad mode (use ``torch.no_grad()`` for evaluation)."""
        cfg = self.cfg
        if not cfg.feedback_on:
            return self.forward_profiles(phi, coolant, ambient, mask, init, y0, return_aux)
        n_max = int(cfg.feedback_max_passes if max_passes is None else max_passes)
        tol = float(cfg.feedback_tol_k if tol_k is None else tol_k)
        B, T, _ = phi.shape
        st0 = self.init_state(phi[:, 0], coolant[:, 0], ambient[:, 0], init, y0)
        fb0 = self.initial_feedback(st0)
        fb = fb0[:, None, :].expand(B, T, fb0.shape[-1]).clone() if fb_start is None else fb_start.to(phi.dtype)
        valid = (torch.ones(B, T, dtype=torch.bool, device=phi.device) if mask is None else mask)[..., None]
        hist: list[float] = []
        out = None
        for _ in range(max(1, n_max)):
            out = self.forward_profiles(phi, coolant, ambient, mask, st0, y0, return_aux, feedback=fb)
            fb_new = self.feedback_sequence(out.y, fb0)
            resid = float(torch.where(valid, (fb_new - fb).abs(), torch.zeros((), dtype=fb.dtype)).max())
            if not math.isfinite(resid):
                raise FloatingPointError("closed-loop fixed point: non-finite feedback")
            hist.append(resid)
            fb = fb_new
            if resid < tol:
                break
        out.aux.update({"fb_passes": torch.tensor(len(hist)), "fb_resid_k": torch.tensor(hist[-1]),
                        "fb_resid_hist": torch.tensor(hist, dtype=torch.float64)})
        return out

    @torch.no_grad()
    def forward_step_loop(self, phi: Tensor, coolant: Tensor, ambient: Tensor, mask: Tensor | None = None,
                          init: str | SFANState | Tensor = "cold", y0: Tensor | None = None) -> SFANOutput:
        """Iterated ``step`` over whole profiles (the deployment path; masked steps hold the state). For step-10
        feedback models this is the sequential loop with TRUE self-feedback (each step reads the previous step's own
        output) -- the reference of the scan / fixed-point equivalence check. Not for observer models (they need the
        sensor: ``forward_profiles``)."""
        if self.cfg.observer:
            raise ValueError("observer models: use forward_profiles(..., sensor=...)")
        if self.cfg.innovation_on:
            raise NotImplementedError("innovation models (S3, step 18): use forward_profiles(..., sensor=...)")
        B, T, _ = phi.shape
        st = self.init_state(phi[:, 0], coolant[:, 0], ambient[:, 0], init, y0)
        ys, ylins, cs = [], [], []
        for t in range(T):
            out, new = self.step(phi[:, t], coolant[:, t], ambient[:, t], st)
            if mask is not None:
                new = self._hold_masked(new, st, mask[:, t])
            st = new
            ys.append(out.y)
            ylins.append(out.y_lin)
            if st.c is not None:
                cs.append(st.c)
        y, y_lin = torch.stack(ys, 1), torch.stack(ylins, 1)
        cbar = torch.stack(cs, 1) if cs else None
        cfg = self.cfg
        margin = cbar[..., -1] if (cbar is not None and cfg.margin_head) else None
        r_up = cbar[..., cfg.query_names.index("pm_plus")] if (cbar is not None and cfg.margin_head
                                                                 and cfg.pm_plus_row) else None
        return SFANOutput(y, y_lin, cbar, margin, r_up, st, {})

    def drift_correction(self, phi: Tensor, coolant: Tensor, m_pm: Tensor, mask: Tensor | None = None,
                         e0: Tensor | None = None, d_prev: Tensor | None = None, q0: Tensor | None = None):
        """Drift state over whole profiles for the pm outputs ``m_pm`` [B, T] (before the drift correction).

        e_t = lambda (1 - g_t) e_t-1 + g_t (z_t-1 - m_t-1), g_t = kappa_t-1 (plan form) or kappa_t-1 q_t-1 ('init'
        schedule, q_t = r q_t-1 = q_-1 r^(t+1), lambda = r), with (kappa_-1, d_-1) = ``d_prev`` (None: the present
        values of t = 0), e_-1 = ``e0`` (None: 0), q_-1 = ``q0`` (None: 1); a log-space scan with log a_t = log lambda
        + log1p(-g_t) and injected input g_t d_t-1 (= (1 - a_t) u_t). Masked steps hold e (and q).
        Returns (e [B, T], z [B, T], kappa [B, T], e_last [B], pending (kappa, d) of the last valid step [B, 2],
        q after the last valid step [B] or None).
        """
        B, T = m_pm.shape
        z, kappa = self.drift_net(phi, coolant, m_pm)
        zk = torch.stack([kappa, z - m_pm], dim=-1)                          # [B, T, 2] present
        zk_in = self._delay(zk, d_prev)                                       # (kappa_t-1, d_t-1)
        gain = zk_in[..., 0]
        last = self._last_index(mask, B, T, m_pm.device)
        q_last = None
        if self.has_q:
            q0 = m_pm.new_ones(B) if q0 is None else q0
            tt = torch.arange(T, dtype=m_pm.dtype, device=m_pm.device)
            gain = gain * q0[:, None] * torch.exp(self.log_lambda * tt)[None, :]
            q_last = q0 * torch.exp(self.log_lambda * (last + 1).to(m_pm.dtype))
        log_a = self.log_lambda + torch.log1p(-gain)
        u = gain * zk_in[..., 1] / (-torch.expm1(log_a))
        if e0 is None:
            e0 = m_pm.new_zeros(B)
        e = chunked_scan(log_a[..., None], u[..., None], e0[:, None], mask, self.cfg.chunk, check=False)[..., 0]
        return e, z, kappa, e[:, -1], zk[torch.arange(B, device=m_pm.device), last], q_last

    def _forward_loop(self, phi: Tensor, coolant: Tensor, ambient: Tensor, mask: Tensor | None,
                      init: str | SFANState | Tensor, y0: Tensor | None, sensor: Tensor | None,
                      return_aux: bool) -> SFANOutput:
        """Iterated ``step`` over whole profiles (observer models); masked steps hold the state."""
        if sensor is None:
            raise ValueError("observer models need the measured sensor signal (sensor [B, T])")
        B, T, _ = phi.shape
        st = self.init_state(phi[:, 0], coolant[:, 0], ambient[:, 0], init, y0)
        ys, ylins, cs, innov = [], [], [], []
        for t in range(T):
            out, new = self.step(phi[:, t], coolant[:, t], ambient[:, t], st, sensor_t=sensor[:, t])
            if mask is not None:
                new = self._hold_masked(new, st, mask[:, t])
            st = new
            ys.append(out.y)
            ylins.append(out.y_lin)
            if st.c is not None:
                cs.append(st.c)
            innov.append(st.o_prev)
        y, y_lin = torch.stack(ys, 1), torch.stack(ylins, 1)
        cbar = torch.stack(cs, 1) if cs else None
        cfg = self.cfg
        margin = cbar[..., -1] if (cbar is not None and cfg.margin_head) else None
        r_up = cbar[..., cfg.query_names.index("pm_plus")] if (cbar is not None and cfg.margin_head
                                                                 and cfg.pm_plus_row) else None
        aux = {"obs": torch.stack(innov, 1)} if return_aux else {}
        return SFANOutput(y, y_lin, cbar, margin, r_up, st, aux)

    @staticmethod
    def _hold_masked(new: SFANState, old: SFANState, valid: Tensor) -> SFANState:
        """Per lane: the new state where ``valid`` [B] else the old one (pending parts appear on the first step)."""
        def pick(a: Tensor | None, b: Tensor | None) -> Tensor | None:
            if a is None or b is None:
                return a
            v = valid.reshape((-1,) + (1,) * (a.ndim - 1))
            return torch.where(v, a, b)

        return SFANState(*(pick(getattr(new, f.name), getattr(old, f.name)) for f in fields(SFANState)))

    @staticmethod
    def _delay(x: Tensor, first: Tensor | None) -> Tensor:
        """[B, T, C] -> injected sequence [x_-1, x_0, ..., x_T-2] with x_-1 = ``first`` (or x_0 if None)."""
        head = x[:, :1] if first is None else first[:, None].to(x.dtype)
        return torch.cat([head, x[:, :-1]], dim=1)

    @staticmethod
    def _last_index(mask: Tensor | None, B: int, T: int, device: torch.device) -> Tensor:
        """Index of the last valid step per lane (right-padded lanes; empty lanes -> 0)."""
        if mask is None:
            return torch.full((B,), T - 1, dtype=torch.long, device=device)
        return (mask.long().sum(1) - 1).clamp_min(0)

    # -- deployment path -----------------------------------------------------------------------
    def step(self, phi_t: Tensor, coolant_t: Tensor, ambient_t: Tensor,
             state: SFANState, sensor_t: Tensor | None = None) -> tuple[SFANStepOutput, SFANState]:
        """One sample: phi_t [B, F], coolant_t/ambient_t [B] degC, state -> (outputs_t, new state).

        Order (one NPU call per step): tokens from the previous state -> StepNet -> pole update ->
        state update (MCU form s + k (u - s); delayed form: u = the pending input of the previous step)
        -> observer nudge with the pending innovation (S2) -> spine on the new state + low-passed corrections
        -> drift state with the pending pseudo-measurement (pm) -> new pending inputs (u_t, c_t, (kappa_t,
        z_t - m_t), (g_t, T_sw,meas,t - T^_sw,t)). ``sensor_t`` [B] = measured T_sw (observer models only).
        """
        if self.cfg.innovation_on:
            raise NotImplementedError("innovation models (S3, step 18) run whole profiles: forward_profiles(..., sensor=...)")
        cfg = self.cfg
        delayed = cfg.delayed_injection
        S = self.state_width
        tok = self.dyn.tokens(self.loss_states(state.s), state.b, coolant_t)
        if cfg.feedback_on:                       # step 10: the previous step's own (T_sw, T_pm) feed the losses
            fb_t = self.initial_feedback(state)
            P_l, g, rho, mu = self.net(phi_t, tok, fb=self.fb_net_input(fb_t))
            drive = self.channels(phi_t, P_l, fb=fb_t)
        else:
            P_l, g, rho, mu = self.net(phi_t, tok)
            drive = self.channels(phi_t, P_l) if cfg.hammerstein else phi_t
        log_a = self.dyn.log_a(g)                                             # [B, K] or [K]
        u_t = torch.cat([drive, self.dyn.boundary(coolant_t, ambient_t)[:, None]], dim=-1)   # [B, S + 1]
        u_in = state.u_prev if (delayed and state.u_prev is not None) else u_t
        s = onepole_step(state.s, log_a[..., None], u_in[:, None, :S])
        b = onepole_step(state.b, log_a, u_in[:, S:S + 1])
        if cfg.observer and state.o_prev is not None:
            l_s, l_b = self.obs.gains()
            nudge = state.o_prev[:, 0] * state.o_prev[:, 1]                   # g_t-1 * innovation_t-1 [K]
            s = s + nudge[:, None, None] * l_s
            b = b + nudge[:, None] * l_b
        sr = None
        if cfg.series_on:                            # step 22: lag p+1 fed by the PREVIOUS loss state of pole p
            sr_prev = (state.sr if state.sr is not None
                       else state.s.new_zeros(state.s.shape[0], cfg.K - 1, len(self.series_idx)))
            sr = onepole_step(sr_prev, log_a[..., 1:, None], state.s[:, :-1][..., self.series_idx])
        y_lin = self.dyn.spine(self.loss_states(s), b, sr)
        u_keep = u_t if delayed else None
        c = c_keep = None
        if cfg.corrections:
            la_r = torch.tensor(self.dyn.log_a_r(), dtype=phi_t.dtype, device=phi_t.device)
            c_t = self.dyn.correction_inputs(rho, mu)
            c_in = state.c_prev if (delayed and state.c_prev is not None) else c_t
            c = onepole_step(state.c, la_r, c_in)
            c_keep = c_t if delayed else None
        out = self._outputs(y_lin, c)
        new = SFANState(s, b, c, u_keep, c_keep, sr=sr)
        if cfg.feedback_on:
            new.fb_prev = out.y[:, self.fb_rows]
        if cfg.observer:
            if sensor_t is None:
                raise ValueError("observer models need sensor_t (measured T_sw)")
            innov = sensor_t.to(out.y.dtype) - out.y[:, self.sensor_row]
            new.o_prev = torch.stack([self.obs(phi_t), innov], dim=-1)
        if cfg.drift:
            m = out.y[:, 0]
            z, kappa = self.drift_net(phi_t, coolant_t, m)
            zk = torch.stack([kappa, z - m], dim=-1)
            k_in, d_in = (state.d_prev[:, 0], state.d_prev[:, 1]) if state.d_prev is not None else (kappa, z - m)
            lam = math.exp(self.log_lambda)
            if self.has_q:
                q_in = state.q if state.q is not None else torch.ones_like(m)
                k_in = k_in * q_in
                new.q = lam * q_in
            e = lam * (1.0 - k_in) * state.e + k_in * d_in
            new.e, new.d_prev = e, zk
            out = replace(out, y=torch.cat([(m + e)[:, None], out.y[:, 1:]], dim=-1))
        return out, new

    @torch.no_grad()
    def fill_pending(self, state: SFANState, phi_t: Tensor, coolant_t: Tensor, ambient_t: Tensor) -> SFANState:
        """A state whose missing pending inputs (u_prev, c_prev) are the present ones of (phi_t, T_c,t, T_a,t):
        stepping from it equals stepping from ``state`` with the first-step convention u_-1 = u_0, c_-1 = c_0
        (lets lanes with and without pending inputs share one batch). Drift / observer pending parts stay None
        (their first-step conventions need the step's own output)."""
        cfg = self.cfg
        if cfg.feedback_on:
            raise NotImplementedError("fill_pending is not defined for step-10 feedback models")
        if not cfg.delayed_injection or (state.u_prev is not None and (state.c is None or state.c_prev is not None)):
            return state
        tok = self.dyn.tokens(self.loss_states(state.s), state.b, coolant_t)
        P_l, _, rho, mu = self.net(phi_t, tok)
        drive = self.channels(phi_t, P_l) if cfg.hammerstein else phi_t
        u_t = torch.cat([drive, self.dyn.boundary(coolant_t, ambient_t)[:, None]], dim=-1)
        c_t = self.dyn.correction_inputs(rho, mu) if cfg.corrections else None
        return replace(state, u_prev=state.u_prev if state.u_prev is not None else u_t,
                       c_prev=state.c_prev if state.c_prev is not None else c_t)

    def _outputs(self, y_lin: Tensor, c: Tensor | None, e: Tensor | None = None) -> SFANStepOutput:
        y = y_lin if c is None else y_lin + c[:, self.dyn.point_rows]
        if e is not None:
            y = torch.cat([y[:, :1] + e[:, None], y[:, 1:]], dim=-1)
        if c is None or not self.cfg.margin_head:
            return SFANStepOutput(y, y_lin, None, None)
        r_up = c[:, self.cfg.query_names.index("pm_plus")] if self.cfg.pm_plus_row else None
        return SFANStepOutput(y, y_lin, c[:, -1], r_up)

    # -- closed-form forecasts ----------------------------------------------------
    def _hold_terms(self, state: SFANState, phi: Tensor, coolant: Tensor, ambient: Tensor):
        if self.cfg.series_on:
            raise NotImplementedError("closed-form holds / headroom are not built for step-22 series models (an ablation "
                                      "arm, plan §66: evaluated as a free run only)")
        if self.cfg.feedback_on:
            raise NotImplementedError("closed-form holds / headroom are not defined for step-10 feedback models "
                                      "(the loss channels depend on the evolving output: the hold becomes an iteration)")
        tok = self.dyn.tokens(self.loss_states(state.s), state.b, coolant)
        P_l, g, rho, mu = self.net(phi, tok)
        log_a = self.dyn.log_a(g).expand(phi.shape[0], self.cfg.K)
        return P_l, log_a, self.dyn.boundary(coolant, ambient), rho, mu

    def _hold_corrections(self, state: SFANState, rho: Tensor, mu: Tensor | None, n: int, mode: str) -> Tensor:
        if mode == "none":
            return torch.zeros_like(state.c)
        if mode == "current":
            return state.c
        if mode != "frozen":
            raise ValueError(f"unknown correction mode {mode!r}")
        la_r = torch.tensor(self.dyn.log_a_r(), dtype=state.c.dtype, device=state.c.device)
        c, n_rem = state.c, n
        if self.cfg.delayed_injection and state.c_prev is not None:        # first step injects the pending c
            c, n_rem = onepole_step(state.c, la_r, state.c_prev), n - 1
        return hold_response(c, la_r, self.dyn.correction_inputs(rho, mu), n_rem)

    def _pending_step(self, state: SFANState, log_a: Tensor, n_steps: int) -> tuple[Tensor, Tensor, int]:
        """Delayed form: (s, b) after the first held step (which injects the pending input) and the number
        of remaining held steps; ZOH form or no pending input: the state itself and ``n_steps``."""
        if not (self.cfg.delayed_injection and state.u_prev is not None):
            return state.s, state.b, n_steps
        S = self.state_width
        s1 = onepole_step(state.s, log_a[..., None], state.u_prev[:, None, :S])
        b1 = onepole_step(state.b, log_a, state.u_prev[:, S:S + 1])
        return s1, b1, n_steps - 1

    def hold_state(self, state: SFANState, phi: Tensor, coolant: Tensor, ambient: Tensor, n_steps: int,
                   correction: str = "frozen", p1_scale: Tensor | float | None = None) -> SFANState:
        """State after N steps with the inputs held at (phi, T_c, T_a), in closed form.

        s(t+N) = a^N s + (1 - a^N) P, b(t+N) = a^N b + (1 - a^N) T_b with the poles and P evaluated once at
        the held input (delayed form: the first step injects the pending input u_prev, the other N - 1 the
        held one; the returned pending input is the held one, so chained calls == one call of N1 + N2 steps
        for the spine). Corrections: ``'frozen'`` = rho, mu evaluated once at (phi, current state) and the
        low-pass solved in closed form (pending c = the frozen value); ``'current'`` = cbar held (pending c =
        cbar); ``'none'`` = cbar 0. ``p1_scale`` multiplies the anchored copper channel (headroom what-if).
        """
        if self.cfg.innovation_on:
            raise NotImplementedError("innovation models (S3, step 18) have no closed-form hold (whole profiles only)")
        cfg = self.cfg
        P_l, log_a, tb, rho, mu = self._hold_terms(state, phi, coolant, ambient)
        s0, b0, n_rem = self._pending_step(state, log_a, n_steps)
        if cfg.hammerstein:
            drive = self.channels(phi, P_l)
            if p1_scale is not None:
                if not cfg.anchored_copper:
                    raise ValueError("p1_scale needs the anchored copper channel")
                scale = torch.as_tensor(p1_scale, dtype=drive.dtype, device=drive.device).reshape(-1, 1)
                drive = torch.cat([drive[:, :1] * scale, drive[:, 1:]], dim=-1)
        else:
            if p1_scale is not None:
                raise ValueError("p1_scale is not defined for the Wiener variant")
            drive = phi
        s_n = hold_response(s0, log_a[..., None], drive[:, None, :], n_rem)
        b_n = hold_response(b0, log_a, tb[:, None], n_rem)
        delayed = cfg.delayed_injection
        u_held = torch.cat([drive, tb[:, None]], dim=-1) if delayed else None
        c_n = c_pend = None
        if cfg.corrections:
            c_n = self._hold_corrections(state, rho, mu, n_steps, correction)
            if delayed:
                c_pend = {"frozen": self.dyn.correction_inputs(rho, mu), "current": state.c,
                          "none": torch.zeros_like(state.c)}[correction]
        out = SFANState(s_n, b_n, c_n, u_held, c_pend)
        # open-loop forecast: no measurement updates during the hold -> the drift state only leaks (lambda^N)
        # and the pending drift / observer innovations are dropped (pending = 0, so chained holds compose)
        B = phi.shape[0]
        if cfg.drift:
            e = state.e if state.e is not None else phi.new_zeros(B)
            out.e = math.exp(self.log_lambda * n_steps) * e
            out.d_prev = phi.new_zeros(B, 2)
            if self.has_q:
                q = state.q if state.q is not None else phi.new_zeros(B)
                out.q = math.exp(self.log_lambda * n_steps) * q
        if cfg.observer:
            out.o_prev = phi.new_zeros(B, 2)
        return out

    def forecast_hold(self, state: SFANState, phi: Tensor, coolant: Tensor, ambient: Tensor, n_steps: int,
                      correction: str = "frozen", p1_scale: Tensor | float | None = None) -> SFANStepOutput:
        """Closed-form forecast y(t+N | inputs held at phi, T_c, T_a) from the state after step t.

        Outputs of ``hold_state``: linear part exact; corrections ``'frozen'`` (default; the attention reads
        the evolving state, so it is evaluated once at (phi, current state)), ``'current'`` or ``'none'``.
        ``p1_scale`` multiplies the anchored copper channel (headroom what-if; Hammerstein only).
        Delayed-injection form: the first of the N steps injects the pending input of the state (u_prev,
        c_prev), the remaining N - 1 the held one (exactly the iterated ``step``). Drift / observer models: the
        forecast is open loop (no measurement updates): pm adds lambda^N e_t, the observer does not nudge.
        """
        if self.cfg.innovation_on:
            raise NotImplementedError("innovation models (S3, step 18) have no closed-form hold (whole profiles only)")
        st = self.hold_state(state, phi, coolant, ambient, n_steps, correction, p1_scale)
        y_lin = self.dyn.spine(self.loss_states(st.s), st.b)
        return self._outputs(y_lin, st.c, st.e)

    def headroom(self, state: SFANState, phi: Tensor, coolant: Tensor, ambient: Tensor, n_steps: int,
                 t_lim: Tensor | float, output: str = "pm", correction: str = "frozen") -> HeadroomResult:
        """Allowed copper-loss scaling so that output ``output`` reaches ``t_lim`` after N held steps.

        y(t+N) = y_free + sum_j G_j(N) P_j, G_j(N) = sum_k R_o,k,j (1 - a_k^N), y_free = spine with P = 0
        + corrections; rho^2 = (T_lim - y_free - sum_{j>=2} G_j P_j) / (G_1 P_1). The learned channels
        P_2..J and the poles are held at the present input (counterfactual: a lower current would also
        change them). Current limit i_s,max = sqrt(rho^2) * i_s,now. Delayed-injection form: the first
        step injects the pending input, so G_j(N) = sum_k R (1 - a_k^(N-1)) (no headroom at N = 1).
        """
        if self.cfg.innovation_on:
            raise NotImplementedError("innovation models (S3, step 18) have no closed-form hold (whole profiles only)")
        cfg = self.cfg
        if not (cfg.hammerstein and cfg.anchored_copper):
            raise ValueError("headroom needs the Hammerstein variant with the anchored copper channel")
        outs = cfg.outputs
        o = outs.index(output) if output in outs else ("pm", "sw", "st", "sy").index(output)
        P_l, log_a, tb, rho, mu = self._hold_terms(state, phi, coolant, ambient)
        P = self.channels(phi, P_l)                                          # [B, J]
        s0, b0, n_rem = self._pending_step(state, log_a, n_steps)
        r = log_a * n_rem
        aN, one_m = torch.exp(r), -torch.expm1(r)                             # [B, K]
        R_o = self.dyn.R[o]                                                   # [K, J]
        G = torch.einsum("bk,kj->bj", one_m, R_o)
        b_n = aN * b0 + one_m * tb[:, None]
        y_free = b_n @ self.dyn.pi()[o] + torch.einsum("bk,bkj,kj->b", aN, s0, R_o)
        if cfg.corrections:
            c = self._hold_corrections(state, rho, mu, n_steps, correction)
            y_free = y_free + c[:, self.dyn.point_rows[o]]
        if cfg.drift and o == 0 and state.e is not None:                     # open loop: e leaks with lambda^N
            y_free = y_free + math.exp(self.log_lambda * n_steps) * state.e
        budget = torch.as_tensor(t_lim, dtype=y_free.dtype, device=y_free.device) - y_free - (G[:, 1:] * P[:, 1:]).sum(-1)
        p1_allowed = budget / G[:, 0]
        rho2 = p1_allowed / P[:, 0]
        feasible = (G[:, 0] > 0) & (p1_allowed >= 0)
        return HeadroomResult(rho2, torch.sqrt(rho2.clamp_min(0.0)), p1_allowed, y_free, G, feasible)

    def param_counts(self) -> dict[str, int]:
        """Effective trainable parameters per part."""
        parts = {"loss_net": self.net.loss, "schedule": self.net.sched, "head": self.net.head, "dynamics": self.dyn}
        if self.cfg.drift:
            parts["drift"] = self.drift_net
        if self.cfg.observer:
            parts["observer"] = self.obs
        if self.has_f0:                                   # step 16: the jointly trained initializer (in the total)
            parts["f0"] = self.f0
        out = {k: (effective_param_count(m) if m is not None else 0) for k, m in parts.items()}
        out["total"] = effective_param_count(self)
        return out


# ------------------------------------------------------------------------------------------------
# export-only per-step cell (step 7b; additive -- training / evaluation paths above are unchanged)
# ------------------------------------------------------------------------------------------------
class _ActLinear(nn.Linear):
    """Linear layer followed by its output activation in ONE module scope (exports as ``<scope>/Gemm`` +
    ``<scope>/Tanh`` or ``<scope>/Sigmoid``), so quantisation exclusion patterns can name a readout row group with
    its activation. Built from copied weight rows (export only, never trained)."""

    def __init__(self, weight: Tensor, bias: Tensor | None, act: str) -> None:
        super().__init__(weight.shape[1], weight.shape[0], bias=True, dtype=weight.dtype, device=weight.device)
        if act not in ("tanh", "sigmoid"):
            raise ValueError(f"unknown activation {act!r}")
        self.act = act
        with torch.no_grad():
            self.weight.copy_(weight)
            self.bias.copy_(bias if bias is not None else torch.zeros_like(weight[:, 0]))

    def forward(self, x: Tensor) -> Tensor:
        z = Fn.linear(x, self.weight, self.bias)
        return torch.tanh(z) if self.act == "tanh" else torch.sigmoid(z)


def _plain_linear(weight: Tensor, bias: Tensor | None) -> nn.Linear:
    """nn.Linear with copied weights and an explicit (possibly zero) bias: exports as one Gemm (a bias-free
    ``nn.Linear`` exports as MatMul with the classic exporter)."""
    lin = nn.Linear(weight.shape[1], weight.shape[0], bias=True, dtype=weight.dtype, device=weight.device)
    with torch.no_grad():
        lin.weight.copy_(weight)
        lin.bias.copy_(bias if bias is not None else torch.zeros_like(weight[:, 0]))
    return lin


class DenseHeadExport(nn.Module):
    """Export form of ``DenseReadout`` (+ the rho / mu activations of ``SFANStepNet.head_outputs``)::

        h   = tanh(fc_phi(phi) + fc_tok(tokens))      Gemm, Gemm (zero bias), Add, Tanh
        rho = tanh(out_rho(h))                         Gemm [Nq rows], Tanh      (scope /head/out_rho/)
        mu  = sigmoid(out_mu(h))                       Gemm [1 row], Sigmoid     (scope /head/out_mu/)

    The readout Gemm is split by output rows (no Slice); numerically identical to the training head.
    """

    def __init__(self, head: DenseReadout, n_q: int, margin: bool) -> None:
        super().__init__()
        self.fc_phi = head.fc_phi                                    # shared (Gemm with bias)
        self.fc_tok = _plain_linear(head.fc_tok.weight.detach(), None)
        w, b = head.readout_params()                                 # margin row last (also margin_detach)
        self.out_rho = _ActLinear(w[:n_q], b[:n_q], "tanh")
        self.out_mu = _ActLinear(w[n_q:n_q + 1], b[n_q:n_q + 1], "sigmoid") if margin else None

    def forward(self, phi: Tensor, tokens: Tensor) -> tuple[Tensor, Tensor | None]:
        h = torch.tanh(self.fc_phi(phi) + self.fc_tok(tokens))
        return self.out_rho(h), (self.out_mu(h) if self.out_mu is not None else None)


class AttentionHeadExport(nn.Module):
    """Export form of ``TimeScaleAttention`` in the probe-P1b layout (batch 1): scores laid out
    [1, K tokens, Nq heads] with the softmax on axis 1 (the ONNX channel axis)::

        F = reshape(tokens, [1, K, D]);  H = F W_e + E;  Q = reshape(q_proj(phi), [1, Nq, d]) + Q0
        S^T = (H W_k) Q^T  [1, K, Nq];   A^T = softmax(S^T, axis 1);  C^T = (H W_v)^T A^T  [1, d, Nq]
        c = reshape(C^T, [1, d Nq])  (index dd Nq + o);  rho = tanh(out_rho(c)), mu = sigmoid(out_mu(c))

    The block-diagonal readout columns are permuted from the training order (o d + dd) to (dd Nq + o), so the
    cell computes exactly ``SFANStepNet.head_outputs`` (step-6a probes: P1 / P1b / P1c are identical functions).
    """

    def __init__(self, head: TimeScaleAttention, n_q: int, margin: bool) -> None:
        super().__init__()
        self.K, self.tok_dim, self.n_q, self.d = head.K, head.tok_dim, head.n_q, head.d
        self.W_e, self.E, self.Q0, self.W_k, self.W_v = head.W_e, head.E, head.Q0, head.W_k, head.W_v   # shared
        self.q_proj = head.q_proj                                                                      # shared
        w, b = head.readout_params()                                       # [rows, Nq d] masked, margin row last
        perm = torch.empty(self.n_q * self.d, dtype=torch.long)
        for o in range(self.n_q):
            for dd in range(self.d):
                perm[dd * self.n_q + o] = o * self.d + dd
        w = w[:, perm]
        self.out_rho = _ActLinear(w[:n_q], b[:n_q], "tanh")
        self.out_mu = _ActLinear(w[n_q:n_q + 1], b[n_q:n_q + 1], "sigmoid") if margin else None

    def forward(self, phi: Tensor, tokens: Tensor) -> tuple[Tensor, Tensor | None]:
        F = tokens.reshape(1, self.K, self.tok_dim)
        H = torch.matmul(F, self.W_e) + self.E
        Q = self.q_proj(phi).reshape(1, self.n_q, self.d) + self.Q0
        Kt = torch.matmul(H, self.W_k)
        V = torch.matmul(H, self.W_v)
        A_t = torch.softmax(torch.matmul(Kt, Q.transpose(1, 2)), dim=1)        # [1, K, Nq], softmax over tokens
        c = torch.matmul(V.transpose(1, 2), A_t).reshape(1, self.d * self.n_q)  # C^T flattened dd Nq + o
        return self.out_rho(c), (self.out_mu(c) if self.out_mu is not None else None)


class SFANExportCell(nn.Module):
    """Export-only per-step NPU cell of a (trained) ``SFANStepNet`` -- step 7b open points 2-3.

    Same function as ``SFANStepNet.forward`` for batch 1, written for the ONNX / ST Edge AI export:

    * inputs ``phi`` [1, n_phi] and ``state_tokens`` [1, K (J + 1)] (token-major, previous state, see ``SFAN``);
    * outputs ``P`` [1, J_learned], ``g`` [1, K], ``rho`` [1, Nq], ``mu`` [1, 1] as separate tensors (None parts of a
      variant are returned as None and dropped by the exporter);
    * no batch-dependent reshapes (dense head: none at all; attention: static batch-1 reshapes of the P1b layout);
    * the readout is split into ``/head/out_rho/`` (Gemm + Tanh) and ``/head/out_mu/`` (Gemm + Sigmoid) scopes, so
      the hybrid quantisation scope is the single pattern ``^/head/out_(rho|mu)/``;
    * every bias-carrying layer exports as Gemm (the bias-free token projection of the dense head gets an explicit
      zero bias); the attention keeps the probe-P1b MatMul / Softmax / Transpose / Reshape ops.

    Submodules ``loss`` and ``sched`` are the trained modules themselves (shared parameters); ``head`` holds copies
    of the readout rows. Hammerstein variants only (the Wiener loss net runs on filtered phi on the MCU).
    """

    def __init__(self, net: SFANStepNet) -> None:
        super().__init__()
        cfg = net.cfg
        if not cfg.hammerstein:
            raise ValueError("SFANExportCell is defined for the Hammerstein variant")
        if cfg.feedback_inputs:
            raise NotImplementedError("step-10 feedback inputs: the export cell would gain a fb input (not built yet)")
        self.cfg = cfg
        self.loss = net.loss
        self.sched = net.sched
        n_q = len(cfg.query_names)
        if net.head is None:
            self.head = None
        elif cfg.attention:
            self.head = AttentionHeadExport(net.head, n_q, cfg.margin_head)
        else:
            self.head = DenseHeadExport(net.head, n_q, cfg.margin_head)

    @property
    def n_tokens(self) -> int:
        """Width of the ``state_tokens`` input, K (J + 1)."""
        return self.cfg.K * self.cfg.token_dim

    def output_names(self) -> list[str]:
        """Names of the non-None outputs, in graph order."""
        names = ["P"] if self.cfg.n_learned > 0 else []
        names += ["g"] if self.sched is not None else []
        if self.head is not None:
            names += ["rho"] + (["mu"] if self.cfg.margin_head else [])
        return names

    def forward(self, phi: Tensor, state_tokens: Tensor):
        """(P, g, rho, mu) for batch 1; absent parts are None."""
        P = self.loss(phi) if self.cfg.n_learned > 0 else None
        g = self.sched(phi) if self.sched is not None else None
        rho, mu = self.head(phi, state_tokens) if self.head is not None else (None, None)
        return P, g, rho, mu


def export_cell(net: SFANStepNet) -> SFANExportCell:
    """``SFANExportCell`` of a trained ``SFANStepNet`` (eval mode). Step-22 series models are refused: the network graph
    is the base's, but the state update outside the graph is not built for them."""
    if net.cfg.series_channels:
        raise NotImplementedError("the export path is not built for step-22 series models (plan §66)")
    return SFANExportCell(net).eval()
