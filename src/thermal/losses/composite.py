"""Composite loss builder V1-V4 with warm-up and ramp of the peak terms.

Inputs (``CompositeLoss.forward``; conventions of ``thermal.losses.common``)::

    pred, target [B, T, O] standardised targets (pm = output 0), e = pred - target (0 on padded steps,
                 so non-finite padding cannot reach the loss or its gradient)
    mask [B, T];  weights [B, T] optional;  profile_ids [B] (for DRO);  upper [B, T] = y+ of pm (or
    upper_margin [B, T]: y+ = stopgrad(pred_pm) + margin);  peak_mask [B, T(, O)] optional

Units: s_o = ``target_scale`` (K per standardised unit, per output), c_o = ``target_offset`` (deg C at
standardised 0), i.e. y_degC = y * s + c. Training terms are computed on standardised errors; the
LSE temperature beta (K^-1), the Huber delta (K), the spike threshold (K), the DRO eta (K^-1) and the
hot-region T_hot / width (deg C / K) are converted with s and c, and every logged component is also
reported in K / K^2. With targets already in deg C (``thermal.data.packing``): s = 1, c = 0.

Per profile p and output o (r = ramp factor, w_t = per-step weights, all means over valid steps)::

    base_po  = sum_t w e^2 / sum_t w                      (or Huber_delta, = e^2 inside |e| <= delta)
    MAE_po   = sum_t w |e| / sum_t w
    SM_po    = smooth_max(|e|) over valid, non-spike steps   (top-k mean, or LSE_beta; thermal.losses.peak)
    EF_po    = mean_t(e_bar^2) + SM(|e_bar|)^2,  e_bar = OnePole_5min(e)          (V4 only)
    UH_p     = mean over hot-region peak-mask pm steps of max(0, u_t - delta)^2  [K^2]  (step 15, under_hot only)
               u_t = (y - yhat)_pm in K = -e_t,pm * s_pm; hot: y_degC,pm >= T_hot,p (V2's rule, detached)
    ST_p     = mean over the valid pm steps t < window_s / Ts of |e_t,pm| * s_pm  [K]   (step 15, start_term only, on
               restart-window batches only: the caller passes ``window_ts_s``)
    CR_p     = mean over valid steps of mean_rows (c_t / r_max)^2    (step 15, corr_l2 only; ``corrections`` = c / r_max)
    L_p      = sum_o a_o [ base_po + r (lambda1 MAE_po + lambda2 SM_po^2 + lambda4 EF_po) ] + r lambda_uh UH_p
               + r lambda_s ST_p + r lambda_r CR_p
    L_mean   = (1/|V|) sum_p q_p L_p,     q_p = 1 + r (q_p^DRO - 1)   (q = 1 without DRO)
    L_upper  = lambda_u (1/|V|) sum_p mean_t( asym_rho(y+ - y_pm) )   (V2, only if an upper head is given)
             | lambda_u (1/|V|) sum_p mean_t( pinball_tau(y_pm - y+) ) (V3, upper head required)
    loss     = L_mean + L_upper

a_o = target weights (pm 1.0, stator targets 0.3 each; unnormalised so pm keeps weight 1).
V2 hot-region weights: w_t = 1 + r (w_hot,t - 1), w_hot = 1 + 2 sigmoid((y_degC - 0.85 max y_degC) / 2 K)
per profile and output, times the optional external ``weights``; they enter the mean terms (base, MAE)
and the upper-head term, not the smooth max (a weighted max is not a max any more). Weighted means are
normalised (sum w e^2 / sum w), so switching the weights on keeps the loss on the MSE scale.

Under-prediction hinge in the hot region (``under_hot``; step-15 arm v1-under-hot;
lambda_uh = ``under_hot.lambda_u``, not the upper head's lambda_u = ``upper.lambda_upper``): rotor
output (index 0) only, delta = ``delta_k`` (1 K: silent below 1 K of under-prediction; an asymmetric MSE on
the mean head would bias every small error upward, ``thermal.losses.asym``); T_hot,p = ``frac_hot`` * max
y_degC of the profile's pm steps in the peak-term mask, or the fixed ``t_hot_c`` (``asym.hot_region_mask``).
The hinge reads the peak term's step set (valid, label spikes excluded under ``peak.exclude_label_spikes``,
and the caller's ``peak_mask``) for T_hot and for the mean, so a label glitch can neither count as an
under-prediction nor move T_hot. UH_p is an unweighted mean over the hot set (V2's soft weights do not
enter it; the external ``weights`` do, as in base / MAE), 0 for a profile without such a hot step; it
enters L_p with weight 1 (no a_o: rotor only), ramped with r (0 during warm-up), so it also sees the DRO
q_p. UH_p is in K^2 as pre-registered: with the runner's degC targets (s = 1, c = 0) this is the unit of
every other term; with s != 1 the other terms are in standardised units^2 and lambda_uh weighs a K^2
quantity. Logged raw (no lambda, no r) as ``term/under_hot_k2``, only when enabled. ``to_dict`` omits the
block while it equals its defaults (off).

Start term (``start_term``; step-15 arm v1-start): on the restart windows of arm R-A only -- the runner
passes ``window_ts_s`` (the sample time, s) for a window batch and nothing for a full-session batch, so a session batch
never gets the term. ST_p = mean of |e_pm| in K over the valid steps of the first ``window_s`` (1200 s = 20 min) of the
lane (the external ``weights`` weight it, as base / MAE; 0 for a lane without such a step), weight ``lambda_s`` (1.0)
in L_p (no a_o: rotor only), ramped with r, so it also sees the DRO q_p. Logged raw (no lambda, no r) as
``term/start_k``, only when computed. A K quantity next to the K^2 terms, as pre-registered (MAE is also in K).

Correction regularisation (``corr_l2``; step-15 arm B1 corr-l2): the caller passes ``corrections`` [B, T,
P] = the model's low-passed corrections of the P point outputs divided by r_max (``SFANOutput.corrections`` rows
``dyn.point_rows``, not the margin row; dimensionless, |c / r_max| <= 1). CR_p = masked mean over the lane's valid
steps (lane mask only: the corrections do not depend on the labels, so label weights do not enter) of the row mean of
(c / r_max)^2, weight ``lambda_r`` in L_p, ramped with r. Logged raw as ``term/corr_l2``. Enabled without
``corrections`` raises ``ValueError``.

Both blocks are off by default, omitted from ``to_dict`` while they equal their defaults, and the two keywords
default to None: every existing call and config is unchanged (bit-identical).

Schedule (``set_epoch``; the trainer must call it once per epoch -- ``step_fn`` has no epoch):
epochs < N = ``schedule.warmup_epochs``: r = 0 (MSE/Huber only, hot weights and DRO off); then
r = min(1, (epoch - N + 1) / M), M = ``schedule.ramp_epochs``; by default the LSE beta anneals
0.5 -> 4 K^-1 with progress p = r (start epoch N - 1, M epochs): beta = 0.5 until the ramp starts and
reaches 4 K^-1 exactly when r reaches 1 (epoch N + M - 1). ``epoch=None`` (never set) means fully ramped (r = 1, beta = end) -- the
evaluation setting. The upper-head term is never ramped (it is trained on a frozen base).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import yaml
from torch import Tensor, nn

from thermal.losses.asym import asymmetric_loss, hot_region_mask, hot_region_weights
from thermal.losses.common import bool_mask, expand_mask, masked_mean, mean_over_profiles, per_output, valid_profiles
from thermal.losses.dro import GroupDRO
from thermal.losses.ewma_error import ewma_error_terms
from thermal.losses.peak import SM_MODES, BetaSchedule, label_spike_mask, max_abs, smooth_max
from thermal.losses.pinball import coverage, pinball_loss

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = REPO_ROOT / "configs" / "loss"
VERSIONS: tuple[str, ...] = ("v1", "v2", "v3", "v4")


# ----------------------------------------------------------------------------------------------
# configuration (one dataclass per YAML section; keys mirror configs/loss/v*.yaml one to one)
# ----------------------------------------------------------------------------------------------
@dataclass
class TargetsConfig:
    names: list[str] = field(default_factory=lambda: ["pm", "stator_winding", "stator_tooth", "stator_yoke"])
    weights: list[float] = field(default_factory=lambda: [1.0, 0.3, 0.3, 0.3])


@dataclass
class MeanConfig:
    base: str = "mse"                 # mse | huber
    huber_delta_k: float = 2.0        # Huber delta in K (base = huber only)
    lambda1: float = 1.0              # MAE weight


@dataclass
class PeakConfig:
    lambda2: float = 0.1              # weight of SM(|e|)^2
    lambda2_sweep: list[float] = field(default_factory=lambda: [0.05, 0.1, 0.2])  # step-4 sweep (not used here)
    mode: str = "topk"                # topk | lse
    topk_frac: float = 0.02           # 0.02 - 0.05
    beta_start_per_k: float = 0.5     # LSE beta schedule, K^-1
    beta_end_per_k: float = 4.0
    beta_anneal: str = "exp"          # exp | linear
    beta_epochs: int | None = None    # None -> schedule.ramp_epochs
    beta_start_epoch: int | None = None  # None -> schedule.warmup_epochs - 1 (beta progress == ramp r)
    exclude_label_spikes: bool = True
    spike_threshold_k: float = 2.0
    spike_half_width: int = 10


@dataclass
class DROConfig:
    enabled: bool = False
    eta_per_k: float = 0.25
    ema: float = 0.9
    n_groups: int = 128
    statistic: str = "smooth_max"     # smooth_max | linf (both spike-masked, in K)
    target_index: int = 0


@dataclass
class HotRegionConfig:
    enabled: bool = False
    frac_hot: float = 0.85
    t_hot_c: float | None = None      # fixed T_hot in deg C; None -> frac_hot * profile max
    width_k: float = 2.0
    amplitude: float = 2.0


@dataclass
class UpperConfig:
    loss: str = "none"                # none | asym | pinball
    required: bool = False            # raise if the upper head is missing
    lambda_upper: float = 1.0
    target_index: int = 0
    rho: float = 4.0                  # asym: under-prediction multiplier
    asym_kind: str = "sq"             # sq | abs
    tau: float = 0.95                 # pinball quantile


@dataclass
class ErrorFilterConfig:
    enabled: bool = False
    lambda4: float = 0.5
    tau_s: float = 300.0
    ts_s: float = 0.5
    chunk: int = 512


@dataclass
class UnderHotConfig:
    enabled: bool = False
    lambda_u: float = 0.5             # weight of the hinge term (K^2); the specification: {0.5, 1}
    delta_k: float = 1.0              # hinge threshold in K: silent below 1 K of under-prediction
    frac_hot: float = 0.85            # T_hot = frac_hot * max y_degC of the profile (V2's rule)
    t_hot_c: float | None = None      # fixed T_hot in deg C instead (None -> per-profile rule)


@dataclass
class StartTermConfig:
    enabled: bool = False
    lambda_s: float = 1.0             # weight of the [0, window_s] mean |e_pm| of a restart window (K); the specification
    window_s: float = 1200.0          # startup window from the window's first step [s] (20 min)


@dataclass
class CorrL2Config:
    enabled: bool = False
    lambda_r: float = 0.01            # weight of mean (c / r_max)^2 over valid steps and point rows; the specification {0.01, 0.1}


@dataclass
class ScheduleConfig:
    warmup_epochs: int = 10
    ramp_epochs: int = 50


@dataclass
class LossConfig:
    version: str = "v1"
    name: str = "peak + mean"
    status: str = "implemented (step 4a; untrained)"
    targets: TargetsConfig = field(default_factory=TargetsConfig)
    mean: MeanConfig = field(default_factory=MeanConfig)
    peak: PeakConfig = field(default_factory=PeakConfig)
    dro: DROConfig = field(default_factory=DROConfig)
    hot_region: HotRegionConfig = field(default_factory=HotRegionConfig)
    upper: UpperConfig = field(default_factory=UpperConfig)
    error_filter: ErrorFilterConfig = field(default_factory=ErrorFilterConfig)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    under_hot: UnderHotConfig = field(default_factory=UnderHotConfig)   # step 15; last on purpose
    start_term: StartTermConfig = field(default_factory=StartTermConfig)   # step 15 (v1-start)
    corr_l2: CorrL2Config = field(default_factory=CorrL2Config)            # step 15 (B1 corr-l2)

    def to_dict(self) -> dict[str, Any]:
        """Plain nested dict (YAML-serialisable).

        The step-15 blocks ``under_hot``, ``start_term`` and ``corr_l2`` are omitted while they equal their
        defaults (off), so every config of the earlier steps -- ``configs/loss/v*.yaml``, the presets, the run
        folders' ``config.yaml`` -- keeps its exact dict; ``from_dict`` fills an absent block with the defaults
        (round trip both ways).
        """
        d = dataclasses.asdict(self)
        if self.under_hot == UnderHotConfig():
            del d["under_hot"]
        if self.start_term == StartTermConfig():
            del d["start_term"]
        if self.corr_l2 == CorrL2Config():
            del d["corr_l2"]
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "LossConfig":
        """Strict parse: unknown keys raise ``ValueError``; missing keys take the code defaults."""
        return _from_dict(cls, d, "loss")

    def validate(self) -> "LossConfig":
        """Raise ``ValueError`` on inconsistent settings; return self."""
        checks = [
            (self.mean.base in ("mse", "huber"), f"mean.base {self.mean.base!r}"),
            (self.peak.mode in SM_MODES, f"peak.mode {self.peak.mode!r}"),
            (0.0 < self.peak.topk_frac <= 1.0, f"peak.topk_frac {self.peak.topk_frac}"),
            (self.dro.statistic in ("smooth_max", "linf"), f"dro.statistic {self.dro.statistic!r}"),
            (self.upper.loss in ("none", "asym", "pinball"), f"upper.loss {self.upper.loss!r}"),
            (self.upper.asym_kind in ("sq", "abs"), f"upper.asym_kind {self.upper.asym_kind!r}"),
            (0.0 < self.upper.tau < 1.0, f"upper.tau {self.upper.tau}"),
            (len(self.targets.names) == len(self.targets.weights), "targets.names / weights length"),
            (self.schedule.warmup_epochs >= 0 and self.schedule.ramp_epochs >= 0, "schedule epochs"),
            (min(self.mean.lambda1, self.peak.lambda2, self.error_filter.lambda4, self.upper.lambda_upper) >= 0,
             "lambdas must be >= 0"),
            (self.under_hot.lambda_u >= 0 and self.under_hot.delta_k >= 0, "under_hot.lambda_u / delta_k must be >= 0"),
            (0.0 < self.under_hot.frac_hot <= 1.0, f"under_hot.frac_hot {self.under_hot.frac_hot}"),
            (self.start_term.lambda_s >= 0 and self.start_term.window_s > 0,
             "start_term.lambda_s must be >= 0 and window_s > 0"),
            (self.corr_l2.lambda_r >= 0, "corr_l2.lambda_r must be >= 0"),
        ]
        bad = [msg for ok, msg in checks if not ok]
        if bad:
            raise ValueError("invalid loss config: " + "; ".join(bad))
        return self


def _from_dict(cls: type, d: Mapping[str, Any], where: str) -> Any:
    if not isinstance(d, Mapping):
        raise ValueError(f"{where}: expected a mapping, got {type(d).__name__}")
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(d) - set(fields)
    if unknown:
        raise ValueError(f"{where}: unknown key(s) {sorted(unknown)}")
    kw: dict[str, Any] = {}
    for name, value in d.items():
        sub = fields[name].default_factory if fields[name].default_factory is not dataclasses.MISSING else None
        if sub is not None and dataclasses.is_dataclass(sub) and isinstance(sub, type):
            kw[name] = _from_dict(sub, value, f"{where}.{name}")
        else:
            kw[name] = list(value) if isinstance(value, (list, tuple)) else value
    return cls(**kw)


def preset(version: str) -> LossConfig:
    """Code defaults of V1-V4; ``configs/loss/<version>.yaml`` must equal these."""
    if version == "v1":
        return LossConfig(version="v1", name="peak + mean")
    if version == "v2":
        return LossConfig(version="v2", name="hot region", hot_region=HotRegionConfig(enabled=True),
                          upper=UpperConfig(loss="asym", required=False))
    if version == "v3":
        return LossConfig(version="v3", name="upper bound", upper=UpperConfig(loss="pinball", required=True))
    if version == "v4":
        return LossConfig(version="v4", name="one-pole error", error_filter=ErrorFilterConfig(enabled=True))
    raise ValueError(f"unknown loss version {version!r} (use one of {VERSIONS})")


def load_loss_config(src: str | Path | Mapping[str, Any] | LossConfig) -> LossConfig:
    """LossConfig from a dataclass, a parsed mapping, a YAML path, or a version name ('v1' ... 'v4')."""
    if isinstance(src, LossConfig):
        return src.validate()
    if isinstance(src, Mapping):
        return LossConfig.from_dict(src).validate()
    path = Path(src)
    if str(src) in VERSIONS:
        path = CONFIG_DIR / f"{src}.yaml"
    d = yaml.safe_load(path.read_text(encoding="utf-8"))
    return LossConfig.from_dict(d).validate()


# ----------------------------------------------------------------------------------------------
# the loss module
# ----------------------------------------------------------------------------------------------
def _huber_sq(e: Tensor, delta: Tensor) -> Tensor:
    """Huber scaled to match e^2 inside the band: e^2 if |e| <= delta else 2 delta |e| - delta^2."""
    a = e.abs()
    return torch.where(a <= delta, e * e, 2.0 * delta * a - delta * delta)


def _scalar(x: Tensor) -> float:
    return float(x.detach().float().mean()) if x.numel() else float("nan")


class CompositeLoss(nn.Module):
    """V1-V4 composite loss (module docstring). ``forward`` returns ``(loss, logs)``; logs are floats."""

    target_scale: Tensor
    target_offset: Tensor

    def __init__(
        self,
        cfg: LossConfig | None = None,
        target_scale: float | Sequence[float] | Tensor | None = None,
        target_offset: float | Sequence[float] | Tensor | None = None,
    ) -> None:
        super().__init__()
        self.cfg = (cfg or LossConfig()).validate()
        self.register_buffer("target_scale", torch.ones(1), persistent=False)
        self.register_buffer("target_offset", torch.zeros(1), persistent=False)
        self.set_target_scaling(target_scale, target_offset)
        c = self.cfg
        self.dro = GroupDRO(c.dro.n_groups, c.dro.eta_per_k, c.dro.ema) if c.dro.enabled else None
        p = c.peak
        self.beta_schedule = BetaSchedule(
            start=p.beta_start_per_k, end=p.beta_end_per_k,
            epochs=c.schedule.ramp_epochs if p.beta_epochs is None else p.beta_epochs,
            start_epoch=c.schedule.warmup_epochs - 1 if p.beta_start_epoch is None else p.beta_start_epoch,
            mode=p.beta_anneal)
        self.epoch: int | None = None

    # -- construction / config ---------------------------------------------------------------
    @classmethod
    def from_config(
        cls,
        cfg: str | Path | Mapping[str, Any] | LossConfig,
        target_scale: float | Sequence[float] | Tensor | None = None,
        target_offset: float | Sequence[float] | Tensor | None = None,
    ) -> "CompositeLoss":
        """Build from a ``LossConfig``, a parsed YAML mapping, a YAML path or a version name ('v1'...)."""
        return cls(load_loss_config(cfg), target_scale, target_offset)

    def to_config(self) -> dict[str, Any]:
        """The configuration as a plain dict (round trip: ``from_config(to_config())``)."""
        return self.cfg.to_dict()

    def set_target_scaling(
        self,
        target_scale: float | Sequence[float] | Tensor | None = None,
        target_offset: float | Sequence[float] | Tensor | None = None,
    ) -> None:
        """Set K per standardised unit (scalar or [O], > 0) and deg C at standardised 0 (scalar or [O])."""
        s = torch.as_tensor(1.0 if target_scale is None else target_scale, dtype=torch.float32).reshape(-1)
        c = torch.as_tensor(0.0 if target_offset is None else target_offset, dtype=torch.float32).reshape(-1)
        if bool((s <= 0).any()):
            raise ValueError("target_scale must be > 0")
        self.target_scale = s.to(self.target_scale.device)
        self.target_offset = c.to(self.target_offset.device)

    # -- schedule ----------------------------------------------------------------------------
    def set_epoch(self, epoch: int | None) -> None:
        """Current epoch (0-based) for warm-up, ramp and beta annealing; None = fully ramped."""
        self.epoch = None if epoch is None else int(epoch)

    @property
    def ramp(self) -> float:
        """r in [0, 1]: 0 during warm-up, then linear over ``schedule.ramp_epochs``."""
        if self.epoch is None:
            return 1.0
        n, m = self.cfg.schedule.warmup_epochs, self.cfg.schedule.ramp_epochs
        if self.epoch < n:
            return 0.0
        if m <= 0:
            return 1.0
        return min(1.0, (self.epoch - n + 1) / m)

    @property
    def beta_k(self) -> float:
        """Current LSE temperature in K^-1."""
        return float(self.beta_schedule(self.epoch))

    # -- forward -----------------------------------------------------------------------------
    def forward(
        self,
        pred: Tensor,
        target: Tensor,
        mask: Tensor,
        weights: Tensor | None = None,
        upper: Tensor | None = None,
        upper_margin: Tensor | None = None,
        profile_ids: Tensor | Sequence[int] | None = None,
        peak_mask: Tensor | None = None,
        window_ts_s: float | None = None,
        corrections: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, float]]:
        """Scalar loss and a dict of logged components (floats; K / K^2 where the key says so).

        Step 15: ``window_ts_s`` = sample time (s) of a restart-window batch (``start_term``; None = a full-session
        batch, no start term); ``corrections`` [B, T, P] = point corrections / r_max (``corr_l2``)."""
        c = self.cfg
        if pred.ndim == 2:
            pred, target = pred.unsqueeze(-1), target.unsqueeze(-1)
        if pred.shape != target.shape or pred.ndim != 3:
            raise ValueError(f"pred {tuple(pred.shape)} and target {tuple(target.shape)} must be [B, T, O]")
        B, T, O = pred.shape
        if O > len(c.targets.weights):
            raise ValueError(f"{O} outputs but only {len(c.targets.weights)} target weights configured")
        mb = bool_mask(mask)
        r = self.ramp
        scale = per_output(self.target_scale, pred)                     # [O] or 0-dim, K per unit
        offset = per_output(self.target_offset, pred, 0.0)
        a_o = torch.as_tensor(c.targets.weights[:O], dtype=pred.dtype, device=pred.device)
        zero = torch.zeros((), dtype=pred.dtype, device=pred.device)
        valid_t = expand_mask(mb, pred)
        e = torch.where(valid_t, pred - target, zero)     # padded steps: e = 0 even if pred/target are NaN

        # per-step weights: hot region (ramped) x external
        w: Tensor | None = None
        if c.hot_region.enabled:
            hr = c.hot_region
            w_hot = hot_region_weights(target.detach() * scale + offset, mb, hr.t_hot_c, hr.frac_hot, hr.width_k,
                                       hr.amplitude)
            w = 1.0 + r * (w_hot - 1.0)
        if weights is not None:
            wx = expand_mask(weights.to(pred.dtype), e)
            w = wx if w is None else w * wx

        # peak-term mask: valid, not a label spike, and the caller's peak_mask
        pk = expand_mask(mb, e)
        if c.peak.exclude_label_spikes:
            pk = pk & ~label_spike_mask(target.detach(), mb, c.peak.spike_threshold_k, c.peak.spike_half_width,
                                        scale)
        if peak_mask is not None:
            pk = pk & expand_mask(bool_mask(peak_mask), e)

        # per-profile terms [B, O]
        if c.mean.base == "mse":
            base = masked_mean(e * e, mb, w)
        else:
            base = masked_mean(_huber_sq(e, c.mean.huber_delta_k / scale), mb, w)
        mae = masked_mean(e.abs(), mb, w)
        beta_std = self.beta_k * scale                                  # K^-1 -> 1 / standardised unit
        sm = smooth_max(e, pk, mode=c.peak.mode, reduction="none", frac=c.peak.topk_frac, beta=beta_std)
        extra = c.mean.lambda1 * mae + c.peak.lambda2 * sm * sm
        ef_ms = ef_sm = None
        if c.error_filter.enabled:
            f = c.error_filter
            _, ef_ms, ef_sm = ewma_error_terms(e, mb, f.tau_s, f.ts_s, c.peak.mode, c.peak.topk_frac, beta_std, f.chunk)
            extra = extra + f.lambda4 * (ef_ms + ef_sm * ef_sm)
        per_po = base + r * extra if r > 0 else base
        per_p = (per_po * a_o).sum(dim=-1)                              # [B]

        # under-prediction hinge in the hot region (rotor only, K^2; step 15), weight 1 in L_p, ramped
        uh: Tensor | None = None
        if c.under_hot.enabled:
            uh = self._under_hot(e, target, pk[..., 0], weights, scale, offset)
            if r > 0:
                per_p = per_p + r * c.under_hot.lambda_u * uh

        # step 15: startup term of a restart window (rotor, K) and correction regularisation, both ramped with r
        st: Tensor | None = None
        if c.start_term.enabled and window_ts_s is not None:
            st = self._start_term(e, mb, weights, scale, float(window_ts_s))
            if r > 0:
                per_p = per_p + r * c.start_term.lambda_s * st
        cr: Tensor | None = None
        if c.corr_l2.enabled:
            if corrections is None:
                raise ValueError("loss with corr_l2 needs corrections (point corrections / r_max, [B, T, P])")
            cr = masked_mean((corrections.to(pred.dtype) ** 2).mean(dim=-1), mb)
            if r > 0:
                per_p = per_p + r * c.corr_l2.lambda_r * cr

        # profile weights (DRO, ramped)
        valid = valid_profiles(mb)
        q: Tensor | None = None
        if self.dro is not None and profile_ids is not None:
            ti = c.dro.target_index
            if c.dro.statistic == "smooth_max":
                stat = sm[:, ti].detach() * (scale[ti] if scale.ndim else scale)
            else:
                stat = max_abs(e[..., ti].detach(), pk[..., ti]) * (scale[ti] if scale.ndim else scale)
            q_dro = self.dro(profile_ids, stat, valid)
            q = 1.0 + r * (q_dro - 1.0)
        loss_mean = mean_over_profiles(per_p, mb, q)

        # upper head
        loss = loss_mean
        y_up: Tensor | None = None
        if upper is not None and upper_margin is not None:
            raise ValueError("pass either upper or upper_margin, not both")
        ui = c.upper.target_index
        if upper_margin is not None:
            y_up = pred[..., ui].detach() + (upper_margin.squeeze(-1) if upper_margin.ndim == 3 else upper_margin)
        elif upper is not None:
            y_up = upper.squeeze(-1) if upper.ndim == 3 else upper
        if c.upper.loss != "none" and y_up is None and c.upper.required:
            raise ValueError(f"loss {c.version} ({c.upper.loss}) needs an upper head (upper or upper_margin)")
        loss_upper: Tensor | None = None
        if c.upper.loss != "none" and y_up is not None:
            y_t = torch.where(mb, target[..., ui], zero)
            y_up = torch.where(mb, y_up, zero)
            w_u = None if w is None else w[..., ui]
            if c.upper.loss == "asym":
                per_u = masked_mean(asymmetric_loss(y_up - y_t, c.upper.rho, c.upper.asym_kind), mb, w_u)
            else:
                per_u = pinball_loss(y_t, y_up, mb, c.upper.tau, w_u, reduction="none")
            loss_upper = c.upper.lambda_upper * mean_over_profiles(per_u, mb)
            loss = loss + loss_upper

        logs = self._logs(loss, loss_mean, loss_upper, e, target, mb, pk, base, mae, sm, ef_ms, ef_sm, a_o, scale,
                          q, w, y_up, r)
        if uh is not None:
            logs["term/under_hot_k2"] = _scalar(mean_over_profiles(uh.detach(), mb))
        if st is not None:
            logs["term/start_k"] = _scalar(mean_over_profiles(st.detach(), mb))
        if cr is not None:
            logs["term/corr_l2"] = _scalar(mean_over_profiles(cr.detach(), mb))
        return loss, logs

    def _start_term(self, e: Tensor, mb: Tensor, weights: Tensor | None, scale: Tensor, ts_s: float) -> Tensor:
        """ST_p [B] in K (module docstring): mean |e_pm| over the valid steps t < window_s / Ts of each lane."""
        n = int(round(self.cfg.start_term.window_s / ts_s))
        s0 = scale[0] if scale.ndim else scale
        early = mb & (torch.arange(mb.shape[1], device=mb.device)[None, :] < n)
        w0 = None if weights is None else weights.to(e.dtype)
        return masked_mean(e[..., 0].abs() * s0, early, w0)

    def _under_hot(self, e: Tensor, target: Tensor, m_pk: Tensor, weights: Tensor | None, scale: Tensor,
                   offset: Tensor) -> Tensor:
        """UH_p [B] in K^2 (module docstring): mean over hot-region pm steps of max(0, u - delta)^2.

        ``m_pk`` [B, T] = the peak-term mask of pm (valid, not a label spike, the caller's peak_mask).
        u = (y - yhat)_pm in K = -e_pm * s_pm (e is 0 on padded steps); hot = m_pk and y_degC >= T_hot,p
        (``asym.hot_region_mask`` on the detached degC pm target, T_hot over m_pk); the external
        ``weights`` (output 0) weight the mean as in base / MAE; no hot step -> 0 (not NaN).
        """
        uc = self.cfg.under_hot
        s0 = scale[0] if scale.ndim else scale
        c0 = offset[0] if offset.ndim else offset
        y_c = target[..., 0].detach() * s0 + c0                          # [B, T] deg C
        hot = hot_region_mask(y_c, m_pk, uc.t_hot_c, uc.frac_hot)
        under_k = -e[..., 0] * s0                                         # > 0: yhat below y
        h = torch.clamp_min(under_k - uc.delta_k, 0.0) ** 2
        w0 = None if weights is None else expand_mask(weights.to(e.dtype), e)[..., 0]
        return masked_mean(h, hot, w0)

    # -- logging -----------------------------------------------------------------------------
    @torch.no_grad()
    def _logs(self, loss: Tensor, loss_mean: Tensor, loss_upper: Tensor | None, e: Tensor, target: Tensor,
              mb: Tensor, pk: Tensor, base: Tensor, mae: Tensor, sm: Tensor, ef_ms: Tensor | None,
              ef_sm: Tensor | None, a_o: Tensor, scale: Tensor, q: Tensor | None, w: Tensor | None,
              y_up: Tensor | None, r: float) -> dict[str, float]:
        c = self.cfg
        O = e.shape[2]
        s = scale.expand(O) if scale.ndim else scale.repeat(O)
        prof = lambda x: mean_over_profiles(x, mb)  # noqa: E731
        logs: dict[str, float] = {
            "loss": _scalar(loss), "loss_mean_head": _scalar(loss_mean), "ramp": r,
            "epoch": -1.0 if self.epoch is None else float(self.epoch),
            "term/base": _scalar((prof(base) * a_o).sum()), "term/mae": _scalar((prof(mae) * a_o).sum()),
            "term/peak": _scalar((prof(sm * sm) * a_o).sum()),
        }
        if c.peak.mode == "lse":
            logs["beta_per_k"] = self.beta_k
        mse_k2 = prof(masked_mean(e * e, mb)) * s * s                    # unweighted, K^2
        mae_k = prof(masked_mean(e.abs(), mb)) * s
        sm_k = prof(sm) * s
        linf_k = max_abs(e, mb)                                           # [B, O]
        linf_mean_k = prof(linf_k) * s
        linf_max_k = torch.where(valid_profiles(mb).unsqueeze(-1), linf_k, torch.zeros_like(linf_k)).amax(0) * s
        names = c.targets.names
        for o in range(O):
            n = names[o] if o < len(names) else f"out{o}"
            logs[f"{n}/mse_k2"] = _scalar(mse_k2[o])
            logs[f"{n}/mae_k"] = _scalar(mae_k[o])
            logs[f"{n}/sm_k"] = _scalar(sm_k[o])
            logs[f"{n}/linf_k"] = _scalar(linf_mean_k[o])
            logs[f"{n}/linf_max_k"] = _scalar(linf_max_k[o])
        if ef_ms is not None and ef_sm is not None:
            logs["term/ewma"] = _scalar((prof(ef_ms + ef_sm * ef_sm) * a_o).sum())
            ebar_ms = prof(ef_ms) * s * s
            ebar_sm = prof(ef_sm) * s
            for o in range(O):
                n = names[o] if o < len(names) else f"out{o}"
                logs[f"{n}/ebar_ms_k2"] = _scalar(ebar_ms[o])
                logs[f"{n}/ebar_sm_k"] = _scalar(ebar_sm[o])
        if c.peak.exclude_label_spikes:
            logs["peak/spike_share"] = _scalar(1.0 - pk.sum() / expand_mask(mb, e).sum().clamp_min(1))
        if w is not None:
            logs["weights/mean"] = _scalar(masked_mean(w, mb).mean())
        if q is not None:
            v = valid_profiles(mb)
            logs["dro/q_max"] = _scalar(q[v].max()) if bool(v.any()) else float("nan")
            logs["dro/q_min"] = _scalar(q[v].min()) if bool(v.any()) else float("nan")
        if y_up is not None:
            ui = c.upper.target_index
            su = s[ui]
            logs["upper/coverage"] = _scalar(torch.nanmean(coverage(target[..., ui], y_up, mb)))
            margin = y_up - (e[..., ui] + target[..., ui])                # y+ - yhat_pm
            logs["upper/margin_mean_k"] = _scalar(prof(masked_mean(margin, mb)) * su)
            logs["upper/max_violation_k"] = _scalar(
                torch.where(mb, target[..., ui] - y_up, torch.full_like(y_up, float("-inf"))).amax() * su)
            if loss_upper is not None:
                logs["loss_upper"] = _scalar(loss_upper)
        return logs
