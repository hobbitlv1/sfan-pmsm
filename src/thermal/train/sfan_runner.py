"""Step 2b: train and evaluate the SFAN family (SFAN variants, SPEN) on one fold (§9 step 2, §14, §17).

One call of ``run_sfan(spec)`` = one training run:

1. **Data** -- ``train.fold_data.load_fold_data`` with the C-contract de-glitch (``slew``, 1 K/step)
   on coolant/ambient of every profile; phi = ``features.PHI_NAMES`` scaled by the fixed **physical limits**
   (``features.physical_scaling_stats`` -- the scaling of the step-1 ridge Foster channels and of
   the int8 export, so the trained weights need no rescaling at export), T_c/T_a and targets in degC
   (``data.packing.prepare_profile``).
2. **Batches** -- ``data.packing`` lanes: one full profile per lane, 8 lanes per optimiser step (no TBPTT),
   lanes sorted by length (``make_lanes``), batch order shuffled per epoch. Augmentation per epoch and
   profile (on the raw columns, then ``prepare_profile`` again, so derived channels stay consistent with the
   C feature contract): additive Gaussian noise of ``noise_frac`` (1 %) of the physical full scale on
   u_d, u_q, i_d, i_q (i.i.d. per sample), and one shift delta ~ U(-5, 5) K added jointly to coolant,
   ambient and the four targets (every temperature of the profile: keeps T_b = T_c + sigma(eta)(T_a - T_c)
   and the targets consistent).
3. **Loss** -- ``losses.CompositeLoss`` (V1 by default; ``mse`` = V1 with lambda1 = lambda2 = 0) with
   target_scale 1 / offset 0 (degC); ``set_epoch`` is called inside the batch generator, ``profile_ids`` and
   the upper head are passed, the loss is switched to ``train()`` for every training epoch. Cold-init
   training can mask the first 20 min of every profile out of the loss (``burn_in_mask``); the model's scan
   mask stays the validity mask.
4. **Trainer** -- ``train.loop.fit``: AdamW, parameter groups {log tau0 (delta), R}: lr 1e-2, no weight
   decay; {eta, varpi}: lr 3e-3, no weight decay; nets (loss net, schedule, head): lr 3e-3, wd 1e-4; cosine
   to 1e-4 (factor min_lr / lr on every group) with 2 warm-up epochs, gradient clipping 1.0, weight EMA
   0.998, validation on V = {71} every 5 epochs with the **cold** init, score = mean_p + 0.5 max_p of pm
   ``linf_robust_after_burn_in``, ``min_epochs`` 100, patience 20 evaluations (100 epochs), best EMA weights
   restored. Single-threaded (``torch.set_num_threads(1)``).
5. **Evaluation** -- every held-out profile of the fold (test, val, hpo) in full under three init protocols,
   each written as a separate run folder of the step-1 convention (``train.logging``; ``eval.evaluate``)::

       reports/runs/<arch>__<variant>__<fold>__<evalinit>__dg-slew1__s<seed>/
           evalinit = oracle     oracle init, rule 'lsq' (SFAN) / measured y(0) (SPEN)  -> primary folder
                      cold       cold init (states at the boundary temperature; product-realistic)
                      oracle-pm  oracle init, rule 'pm' (SFAN only; extra)

   Each folder: config.yaml, metrics.json, per_profile.csv, preds.npz, log.csv (the training log),
   learned_constants.json, model.pt (weights + config); the primary folder also holds best.pt (trainer
   checkpoint), train_terms.csv (loss components per epoch), curves.png, stdout.txt (job runner) and
   done.json (written last: the run is complete).

Non-finite training losses (``train.loop``): a step with a non-finite loss is skipped (no backward, no optimiser step,
no EMA update, its loss terms are not logged) and counted (``n_nonfinite_loss`` in log.csv). After
``loop.MAX_CONSECUTIVE_NONFINITE`` (3) in a row the trainer raises ``loop.NonFiniteLossError``; ``run_sfan`` and
``run_stage2`` then write ``done.json`` = ``{"status": "failed", "phase", "error", "epoch", "n_nonfinite_loss", ...}``
in the primary folder (no evaluation folder is written) and re-raise. ``is_done`` / ``logging.run_complete`` treat
that done.json as not done. Before this rule the first non-finite loss raised ``FloatingPointError`` at once (before
``backward``, so the optimiser and the EMA never saw it) and left no done.json. A validation profile with a non-finite
prediction makes the selection score +inf (``train.early_stop``), so it never produces best.pt.

The variant registry ``VARIANTS`` maps the ablation names of the step-2b matrix to config overrides.

Step 10 (version A-fb, temperature-dependent losses; ``reports/step10_feedback_pilot.md``): arms
``v3d-rpos`` (non-negative copper residues), ``v3d-fb-copper`` (+ copper temperature coefficient on the fed-back
T^_sw) and ``v3d-fb-all`` (+ delayed T^_sw, T^_pm as loss-net inputs). Feedback models train in two phases:
(1) teacher forcing -- the fed-back temperatures are the MEASURED (slew-limited, augmentation-shifted) T_sw, T_pm
delayed one step (``teacher_signal``), so the scan stays parallel; validation (cold, profile 71) and every evaluation
run the closed loop (``SFAN.forward_closed_loop``: fixed point of the scan == the step loop with self-feedback);
(2) a closed-loop fine-tune (``RunSpec.fb_finetune_*``): per batch ``fb_finetune_passes`` fixed-point passes from the
teacher signal, the last one with gradient (feedback detached). Diagnostics: ``predict_step_loop``,
``predict_training_pass``, ``loop_gain``, ``two_init_convergence``.

Step 15 (every option default off, the default path bit-identical -- ``tests/test_restart_windows.py``, golden
``tests/data/step15_runner_golden.npz``; variants ``STEP15_VARIANTS``, prefix ``s15-``):

* **R-A restart windows** (``RunSpec.restart_windows``; ``thermal.train.restart_windows``): one batch of 8 restart
  windows (60 min, cold or perturbed-own initial state) after every session batch, drawn from their own stream
  ``default_rng([seed, epoch, 1315])`` on the epoch's augmented profiles; loss = the configured loss on the window lanes
  (``window_ts_s`` passed, so a ``start_term`` loss adds its startup term on window batches only). Window loss terms are
  logged with the prefix ``win/`` in train_terms.csv; log.csv's ``train_loss`` / ``n_batches`` count both batch kinds.
* **Selection score A** (``RunSpec.select_score = "restart"``): 1/2 base composite + 1/2 mean pm robust L-inf over cold
  restarts on a fixed grid inside the validation profiles (``restart_windows.cold_restart_rows``), status-aware (+inf on
  a failure). ``train.loop.fit`` is unchanged: for the duration of the call its module-level ``evaluate_profiles`` is
  replaced by ``restart_select_evaluator`` (``selection_evaluator``, restored on exit). The log.csv of such a run gets
  the trailing columns ``restart_windows.breakdown_columns()`` (base score, restart part, the [0, 1], [1, 5], [5, 20] min
  MAE / max |e| / max under-prediction means) on the evaluation rows.
* **corr_l2** loss (``configs/loss/v1-corr-l2-*.yaml``): the runner passes the point corrections / r_max
  (``corrections=``) only when the block is enabled.
* **Diagnostics of every SFAN run** (trailing keys of every metrics.json): ``state_layout`` (``state_layout_tag``; also
  in learned_constants.json and model.pt, checked by ``_load_base``), ``correction_share`` (``correction_share``) and
  ``backbone_only`` (``backbone_only_metrics``: validation pm metrics of ``SFANOutput.y_lin``, cold and lsq, next to the
  full model's).

Step 16 (the jointly trained initializer; variants ``STEP16_VARIANTS``, prefix ``s16-``; every model
without ``SFANConfig.f0_joint`` unchanged): the model carries f0 (``sfan_init.F0Init``) as a submodule (its ``weight`` /
``bias`` leaves sit in the ``nets`` parameter group and under the EMA); ``init_train: f0`` starts every training
session from it (``SFAN.init_state('f0')``, y0 = the batch's measured temperatures at t = 0); selection unchanged
(validation profiles, cold init). ``RunSpec.eval_inits`` appends the fourth protocol ('f0', 'f0') after the three SFAN
ones (folder ``<arch>__<variant>__<fold>__f0__dg-slew1__s<seed>``, ``oracle_rule`` None; the primary folder stays
``oracle``); ``run_diagnostics`` adds ``correction_share_f0`` and ``backbone_only['f0']``. A spec with ``init_train:
f0`` whose model has no ``f0_joint`` is refused at construction (``RunSpec.__post_init__``).
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor, nn

from thermal.data.features import PHI_NAMES, ScalingStats, physical_limit_for, physical_scaling_stats, slew_limit
from thermal.data.load import COLUMNS, REPO_ROOT, TARGET_COLUMNS
from thermal.data.packing import ProfileBatch, ProfileInputs, make_lanes, pack, prepare_profile
from thermal.eval.evaluate import EvalProfile, write_run
from thermal.losses.composite import CompositeLoss, LossConfig, load_loss_config
from thermal.losses.dro import GroupDRO
from thermal.models.sfan import FEEDBACK_ROWS, SFAN, SFANConfig, SFANState
from thermal.models.spen import SPEN, SPENConfig
from thermal.train.adapters import ProfileArrays
from thermal.train.fold_data import DeglitchSpec, FoldData, load_fold_data
from thermal.train.logging import RUNS_DIR, RunDir, _jsonable, run_complete, run_name
from thermal.train import restart_windows as rw
from thermal.train.loop import FitResult, NonFiniteLossError, TrainConfig, config_dict, fit
from thermal.train.loop import evaluate_profiles as _base_evaluate_profiles
from thermal.train.seed import seed_everything

TS_S: float = 0.5
BURN_IN_S: float = 1200.0
LN3: float = math.log(3.0)
NOISE_COLUMNS: tuple[str, ...] = ("u_d", "u_q", "i_d", "i_q")
SHIFT_COLUMNS: tuple[str, ...] = ("coolant", "ambient") + tuple(TARGET_COLUMNS)
_COL = {c: i for i, c in enumerate(COLUMNS)}

#: Ablation registry of the step-2b matrix: name -> overrides of the run spec (``model`` = config keys).
VARIANTS: dict[str, dict[str, Any]] = {
    "default": {},
    "mse": {"loss": "mse"},
    "zoh": {"model": {"delayed_injection": False}},
    "nocorr": {"model": {"corrections": False}},
    "dense": {"model": {"attention": False}},
    "lti": {"model": {"schedule": False}},
    "wiener": {"model": {"hammerstein": False}},
    # K ablations keep the initial DC gain of every channel (sum_k R = 8 x 2 K = 16 K): R_init = 16 K / K.
    # (A first K = 1 run with R_init = 2 K stalled at a DC gain of ~3 K; reports/runs/_failed/.)
    "k1": {"model": {"K": 1, "R_init_k": 16.0}},
    "k2": {"model": {"K": 2, "R_init_k": 8.0}},
    "k4": {"model": {"K": 4, "R_init_k": 4.0}},
    "j2": {"model": {"J": 2}},
    "j6": {"model": {"J": 6}},
    "unanchored": {"model": {"anchored_copper": False}},
    "beta-ln3": {"model": {"beta": LN3}},
    "ridge-ws": {"warm_start": "ridge"},
    "coldtrain-bi": {"init_train": "cold", "burn_in_mask": True},
    "coldtrain": {"init_train": "cold"},
    "spen": {"arch": "spen"},
    # step 3 (9): candidate default sfan_v3 (J 6, r_max 10 K, tau0 30 s ... 40 min, R_init 16 K / K)
    "v3": {"model_yaml": "configs/model/sfan_v3.yaml", "epochs": 800},
    "v3-dense": {"model_yaml": "configs/model/sfan_v3.yaml", "epochs": 800, "model": {"attention": False}},
    "v3-wiener": {"model_yaml": "configs/model/sfan_v3.yaml", "epochs": 800, "model": {"hammerstein": False}},
    # S1: measured stator winding (slew-limited 1 K/step, / 180 degC) as a 15th phi channel
    "v3-s1": {"model_yaml": "configs/model/sfan_v3.yaml", "epochs": 800, "model": {"extra_phi_names": ["stator_winding"]}},
    # drift state trained end to end with cold-init training + 20-min burn-in mask (step 3 item 5)
    "v3-coldtrain-bi-drift10": {"model_yaml": "configs/model/sfan_v3.yaml", "epochs": 800, "init_train": "cold",
                                "burn_in_mask": True, "model": {"drift": True, "drift_tau_obs_min_s": 600.0}},
    "v3-coldtrain-bi-drift5u": {"model_yaml": "configs/model/sfan_v3.yaml", "epochs": 800, "init_train": "cold",
                                "burn_in_mask": True, "model": {"drift": True, "drift_tau_obs_min_s": 300.0,
                                                                "drift_gain_schedule": "init"}},
}

#: Step 4b (the specification step 4): loss versions on the default model ``configs/model/sfan_v3d.yaml`` (800 epochs; the model
#: config equals the step-3 ``v3-dense`` spec, so arm V1 = the step-3 ``v3-dense`` runs): variant -> loss (YAML | mse).
STEP4B_LOSSES: dict[str, str] = {
    "v3d-v1": "configs/loss/v1.yaml",           # V1 preset (only if the step-3 v3-dense runs cannot be reused)
    "v3d-mse": "mse",                           # plain MSE (V1 with lambda1 = lambda2 = 0)
    "v3d-v4": "configs/loss/v4.yaml",           # V1 + V4 one-pole-filtered error (lambda4 0.5)
    "v3d-v2hot": "configs/loss/v2-hot.yaml",    # V2 hot-region weights (mean head; no upper-head term)
    "v3d-dro": "configs/loss/v1-dro.yaml",      # V1 + group-DRO (eta 0.25 / K)
    "v3d-l005": "configs/loss/v1-l005.yaml",    # sensitivity: lambda2 0.05
    "v3d-l02": "configs/loss/v1-l02.yaml",      # sensitivity: lambda2 0.2
    "v3d-top5": "configs/loss/v1-top5.yaml",    # sensitivity: top-5 %
    "v3d-lse": "configs/loss/v1-lse.yaml",      # sensitivity: LSE smooth max, beta 0.5 -> 4 / K
    "v3d-strong": "configs/loss/v1-strong.yaml",  # sensitivity: lambda2 0.5, top-1 %
    "v3d-v4dro": "configs/loss/v4-dro.yaml",    # combination probe: V1 + V4 + group-DRO
}
VARIANTS.update({name: {"model_yaml": "configs/model/sfan_v3d.yaml", "epochs": 800, "loss": loss}
                 for name, loss in STEP4B_LOSSES.items()})

#: Step 9a (the specification step 9, §23 items 1/3): cross-fold runs of the default sfan_v3d on folds A'/B' (``--fold``):
#: ``v3d-v1`` (above) = the headline arm (V1, early stopping on the fold's val set: A' {58, 65, 72}, B' {58}, score =
#: mean_p + 0.5 max_p of the cold-init robust L-inf after burn-in, ``train.early_stop.composite_score_status`` via
#: ``train.loop.evaluate_profiles``: +inf when a val profile has a non-finite prediction, short profiles skipped);
#: ``v3d-strong`` (above) and ``v3d-gdro`` = the re-validation candidates; ``v3d-v1-trainval`` = published practice
#: (train + val profiles, fixed 800 epochs, no early stopping, final EMA weights).
STEP9_VARIANTS: dict[str, dict[str, Any]] = {
    "v3d-gdro": {"model_yaml": "configs/model/sfan_v3d.yaml", "epochs": 800, "loss": "configs/loss/v1-dro.yaml",
                 "dro_norm": "global"},
    "v3d-v1-trainval": {"model_yaml": "configs/model/sfan_v3d.yaml", "epochs": 800, "loss": "configs/loss/v1.yaml",
                        "train_on_val": True, "patience": None, "restore_best": False},
}
VARIANTS.update(STEP9_VARIANTS)

#: Step 10 (version A-fb): temperature-dependent losses on sfan_v3d, V1, 800 epochs, fold C (paired with the
#: base = the step-3 ``v3-dense`` runs: same seed -> same initial weights, augmentation draws and lane order).
STEP10_VARIANTS: dict[str, dict[str, Any]] = {
    "v3d-rpos": {"model_yaml": "configs/model/sfan_v3d_rpos.yaml", "epochs": 800, "loss": "configs/loss/v1.yaml"},
    "v3d-fb-copper": {"model_yaml": "configs/model/sfan_v3d_fb_copper.yaml", "epochs": 800,
                      "loss": "configs/loss/v1.yaml", "fb_finetune_epochs": 100},
    "v3d-fb-copper-fixed": {"model_yaml": "configs/model/sfan_v3d_fb_copper_fixed.yaml", "epochs": 800,
                            "loss": "configs/loss/v1.yaml", "fb_finetune_epochs": 100},
    "v3d-fb-all": {"model_yaml": "configs/model/sfan_v3d_fb_all.yaml", "epochs": 800,
                   "loss": "configs/loss/v1.yaml", "fb_finetune_epochs": 100},
}
VARIANTS.update(STEP10_VARIANTS)

#: Step 12 (two-motor transfer, ``reports/step12_transfer.md``): sfan_v3d retrained per public dataset with V1,
#: 800 epochs, min_epochs = epochs, selection on the fold's val cycle (cold-init robust L-inf after the
#: 20-min burn-in), Ts = 1 s (de-glitch and S1 sensor slew 2 K per 1-s step = the 1 K / 0.5 s contract). ``fold``:
#: rwth paper | cv0..cv4, hust released | cv0..cv6 (``data/processed/<dataset>/splits.json``).
_STEP12_RECIPE: dict[str, Any] = {"epochs": 800, "min_epochs": 800, "loss": "configs/loss/v1.yaml",
                                  "deglitch_max_step_k": 2.0, "sensor_slew_k": 2.0}
STEP12_VARIANTS: dict[str, dict[str, Any]] = {
    "v3d-rwth-A": {"dataset": "rwth", "fold": "paper", "model_yaml": "configs/model/sfan_v3d_rwth.yaml",
                   **_STEP12_RECIPE},
    "v3d-rwth-S1": {"dataset": "rwth", "fold": "paper", "model_yaml": "configs/model/sfan_v3d_rwth_s1.yaml",
                    **_STEP12_RECIPE},
    "v3d-hust4": {"dataset": "hust", "fold": "released", "model_yaml": "configs/model/sfan_v3d_hust4.yaml",
                  **_STEP12_RECIPE},
    "v3d-hust10": {"dataset": "hust", "fold": "released", "model_yaml": "configs/model/sfan_v3d_hust10.yaml",
                   **_STEP12_RECIPE},
    # post-pilot addition (reports/step12_transfer.md §0.10): same model, loss weight 0.1 (not 0.3) on the nine non-rotor
    # outputs, so the rotor carries 1.0 against 0.9 in total (hust10: 1.0 against 2.7)
    "v3d-hust10b": {"dataset": "hust", "fold": "released", "model_yaml": "configs/model/sfan_v3d_hust10.yaml",
                    "loss_other_weight": 0.1, **_STEP12_RECIPE},
}
VARIANTS.update(STEP12_VARIANTS)

#: Step 15 (pre-registered): arms on the frozen baseline sfan_v3d + V1 (800 epochs, min_epochs
#: 800 = the specification; training init lsq; selection on the fold's validation profiles), fold C seed-0 pilot first.
_STEP15_BASE: dict[str, Any] = {"model_yaml": "configs/model/sfan_v3d.yaml", "epochs": 800, "min_epochs": 800,
                                "loss": "configs/loss/v1.yaml"}
STEP15_VARIANTS: dict[str, dict[str, Any]] = {
    # R-A restart-aware training + its pre-registered selection score A (§36.2)
    "s15-restart": {**_STEP15_BASE, "restart_windows": True, "select_score": "restart"},
    # v1-start: R-A with the startup term on the restart windows (§36.4)
    "s15-restart-start": {**_STEP15_BASE, "loss": "configs/loss/v1-start.yaml", "restart_windows": True,
                          "select_score": "restart"},
    # B1 correction regularisation (§36.3): lambda_r 0.01 / 0.1, and r_max 5 K
    "s15-corr-l2-001": {**_STEP15_BASE, "loss": "configs/loss/v1-corr-l2-001.yaml"},
    "s15-corr-l2-01": {**_STEP15_BASE, "loss": "configs/loss/v1-corr-l2-01.yaml"},
    "s15-corr-r5": {**_STEP15_BASE, "model_yaml": "configs/model/sfan_v3d_r5.yaml"},
    # v1-under-hot hinge (§36.4): lambda_u 0.5 / 1
    "s15-underhot05": {**_STEP15_BASE, "loss": "configs/loss/v1-underhot05.yaml"},
    "s15-underhot1": {**_STEP15_BASE, "loss": "configs/loss/v1-underhot1.yaml"},
    # schedule range (residual analysis: slow poles 6-7 at their bound in 12.5-31.8 % of the samples): every pole ln 3,
    # or only the poles k >= 5 (SFANConfig.beta_slow)
    "s15-beta-ln3": {**_STEP15_BASE, "model": {"beta": LN3}},
    "s15-beta-slow-ln3": {**_STEP15_BASE, "model": {"beta_slow": LN3, "beta_slow_from": 5}},
}
VARIANTS.update(STEP15_VARIANTS)

#: Step 16 (pre-registered): the jointly trained initializer on the step-16 default model
#: (sfan_v3d_rpos) with the step-15 recipe (V1, 800 epochs, min_epochs 800): f0 of the ``mix`` form (hidden 10, 459
#: parameters) as a submodule, the trainable start of every training session (init_train 'f0'); ablation ``dense``
#: (hidden 5, 443 parameters). Evaluation adds the protocol 'f0' (``RunSpec.eval_inits``).
STEP16_VARIANTS: dict[str, dict[str, Any]] = {
    "s16-f0joint-mix10": {**_STEP15_BASE, "model_yaml": "configs/model/sfan_v3d_rpos.yaml", "init_train": "f0",
                          "model": {"f0_joint": {"kind": "mix", "hidden": 10}}},
    "s16-f0joint-dense5": {**_STEP15_BASE, "model_yaml": "configs/model/sfan_v3d_rpos.yaml", "init_train": "f0",
                           "model": {"f0_joint": {"kind": "dense", "hidden": 5}}},
}
VARIANTS.update(STEP16_VARIANTS)

#: Step 22 (pre-registered): series (second-order) states in the lag bank on the step-16
#: default model (sfan_v3d_rpos) with the step-15 recipe (V1, 800 epochs, min_epochs 800). ``s22-series-cu`` = the
#: primary arm (K - 1 series states on the anchored copper channel, non-negative weights); ``s22-series-all`` = the
#: context arm (all six loss channels; learned-channel series weights signed).
STEP22_VARIANTS: dict[str, dict[str, Any]] = {
    "s22-series-cu": {**_STEP15_BASE, "model_yaml": "configs/model/sfan_v3d_rpos.yaml",
                      "model": {"series_channels": [0]}},
    "s22-series-all": {**_STEP15_BASE, "model_yaml": "configs/model/sfan_v3d_rpos.yaml",
                       "model": {"series_channels": [0, 1, 2, 3, 4, 5]}},
}
VARIANTS.update(STEP22_VARIANTS)

#: Step 18 (pre-registered): SFAN on the RWTH cycles, level anchoring -- A2 (one learnable
#: ambient constant in the boundary), S3 (the rotor level corrected by the low-passed innovation of the measured stator, the
#: sensor entering only there) and S1S3 (S1's phi channel kept as well); the step-12 recipe and contracts unchanged.
STEP18_VARIANTS: dict[str, dict[str, Any]] = {
    "v3d-rwth-A2": {"dataset": "rwth", "fold": "paper", "model_yaml": "configs/model/sfan_v3d_rwth_a2.yaml",
                    **_STEP12_RECIPE},
    "v3d-rwth-S3": {"dataset": "rwth", "fold": "paper", "model_yaml": "configs/model/sfan_v3d_rwth_s3.yaml",
                    **_STEP12_RECIPE},
    "v3d-rwth-S1S3": {"dataset": "rwth", "fold": "paper", "model_yaml": "configs/model/sfan_v3d_rwth_s1_s3.yaml",
                      **_STEP12_RECIPE},
}
VARIANTS.update(STEP18_VARIANTS)

#: Step 25 (the specification (a) and 71.13; the run list is fixed by addendum 71.14): the SFAN variants of the transfer study
#: (steps 12 and 18) in the headline form of the revision, non-negative copper residues (model key
#: ``copper_residue_nonneg``, as ``v3d-rpos`` is to ``v3d-v1`` on the Paderborn folds). Each twin is its signed-residue
#: variant with that one model key set and nothing else: the same model YAML, dataset, default fold, loss and recipe.
#: Name rule: ``rpos-`` inserted after ``v3d-``. The step-12 and step-18 tables above are unchanged (members and
#: entries); the twins are a table of their own, registered in ``VARIANTS``.
RPOS_TWIN_BASES: tuple[str, ...] = ("v3d-rwth-A", "v3d-rwth-S1", "v3d-hust4", "v3d-hust10", "v3d-rwth-A2",
                                    "v3d-rwth-S3", "v3d-rwth-S1S3")


def rpos_twin_name(variant: str) -> str:
    """Name of the headline-form twin of a transfer variant: ``v3d-rwth-A`` -> ``v3d-rpos-rwth-A``."""
    if not variant.startswith("v3d-"):
        raise ValueError(f"not a v3d variant: {variant!r}")
    return "v3d-rpos-" + variant[len("v3d-"):]


_TRANSFER_SIGNED: dict[str, dict[str, Any]] = {**STEP12_VARIANTS, **STEP18_VARIANTS}
RPOS_TWIN_OF: dict[str, str] = {rpos_twin_name(v): v for v in RPOS_TWIN_BASES}      # twin -> signed-residue variant
TRANSFER_RPOS_VARIANTS: dict[str, dict[str, Any]] = {
    twin: {**_TRANSFER_SIGNED[base],
           "model": {**_TRANSFER_SIGNED[base].get("model", {}), "copper_residue_nonneg": True}}
    for twin, base in RPOS_TWIN_OF.items()}
if set(TRANSFER_RPOS_VARIANTS) & set(VARIANTS):
    raise RuntimeError(f"twin names already registered: {sorted(set(TRANSFER_RPOS_VARIANTS) & set(VARIANTS))}")
VARIANTS.update(TRANSFER_RPOS_VARIANTS)

#: Step 17 (pre-registered): the size ladder of the step-16 default model (sfan_v3d_rpos, 1,355
#: effective parameters, 73 states) with the step-15 recipe (V1, 800 epochs, min_epochs 800): the four size keys K, J,
#: loss_hidden, dense_hidden varied together and nothing else; tau0_init_s None, so the pole grid is re-derived
#: log-spaced over the YAML's tau0_span_s (30-2,400 s) for every K (R_init = R_init_total_k / K, 16 K as in the YAML).
#: Effective parameters (``SFAN.param_counts()['total']``) / states (K J + K + 5 + (J + 1) + 5): xs 408 / 30, s 775 / 45,
#: m 1,097 / 55, l 2,341 / 91, xl 4,281 / 127, xxl 8,223 / 197.
_STEP17_SIZES: dict[str, tuple[int, int, int, int]] = {      # rung: (K, J, loss_hidden, dense_hidden)
    "xs": (4, 3, 8, 5), "s": (6, 4, 12, 8), "m": (8, 4, 16, 10), "l": (8, 8, 24, 16), "xl": (12, 8, 32, 24),
    "xxl": (16, 10, 48, 32)}
STEP17_VARIANTS: dict[str, dict[str, Any]] = {
    f"s17-size-{rung}": {**_STEP15_BASE, "model_yaml": "configs/model/sfan_v3d_rpos.yaml",
                         "model": {"K": K, "J": J, "loss_hidden": lh, "dense_hidden": dh, "tau0_init_s": None}}
    for rung, (K, J, lh, dh) in _STEP17_SIZES.items()}
VARIANTS.update(STEP17_VARIANTS)

#: Extra block-mean evaluation splits per fold (as ``train.anchors.FOLD_DECIMATE``): fold B' test also at 0.25 Hz
#: (8-sample means of y and yhat -> split ``test@0.25Hz``), the pfNDM / complexNDM evaluation rate.
FOLD_DECIMATE: dict[str, dict[str, int]] = {"B_prime": {"test": 8}}

DEFAULT_MODEL_YAML = {"sfan": REPO_ROOT / "configs" / "model" / "sfan.yaml",
                      "spen": REPO_ROOT / "configs" / "model" / "spen.yaml"}


# ----------------------------------------------------------------------------------------------
# run specification
# ----------------------------------------------------------------------------------------------
@dataclass
class RunSpec:
    """Everything that defines one step-2b training run (YAML-serialisable via ``as_dict``)."""

    variant: str = "default"
    arch: str = "sfan"                                  # sfan | spen
    model: dict[str, Any] = field(default_factory=dict)  # config overrides on top of the model YAML
    model_yaml: str | None = None                       # None -> configs/model/<arch>.yaml
    loss: str = "configs/loss/v1.yaml"                  # YAML path | v1..v4 | mse (V1, lambda1 = lambda2 = 0)
    dataset: str = "measures_v2"                        # step 12: 'rwth' | 'hust' (thermal.data.external)
    loss_other_weight: float | None = None              # step 12: loss weight of every non-rotor output (None: V1's 0.3)
    fold: str = "C"
    seed: int = 0
    init_train: str = "oracle"                          # oracle | cold | f0 (step 16: models with f0_joint only)
    burn_in_mask: bool = False                          # cold training: no loss on the first 20 min
    warm_start: str = "none"                            # none | ridge
    epochs: int = 400
    min_epochs: int = 100
    patience: int = 20                                  # evaluations (eval_every epochs each)
    eval_every: int = 5
    batch_size: int = 8
    lr_net: float = 3e-3
    lr_dyn: float = 1e-2
    weight_decay: float = 1e-4
    min_lr: float = 1e-4
    warmup_epochs: int = 2
    grad_clip: float = 1.0
    ema_decay: float = 0.998
    noise_frac: float = 0.01
    shift_k: float = 5.0
    deglitch: str = "slew"
    deglitch_max_step_k: float = 1.0
    sensor_slew_k: float = 1.0                          # slew limiter of sensor phi channels (S1), K per step
    # step 5b (version Q): cross-validation fold model -- train on the fold's CV pool minus group ``cv_group`` minus
    # the validation profile ``cv_val`` (None: the fold's val profile); the group is evaluated as split 'cal'
    cv_group: int | None = None
    cv_val: int | None = None
    # step 9a: group-DRO weight normalisation ('batch' = losses.dro.GroupDRO, |V| softmax within the batch;
    # 'global' = GlobalGroupDRO, normalised over every profile seen so far), published-practice training on
    # train + val (no early stopping, final EMA weights: ``restore_best`` False)
    dro_norm: str = "batch"
    train_on_val: bool = False
    restore_best: bool = True
    # step 10 (feedback models only): closed-loop fine-tune after the teacher-forced training -- epochs (0 = none),
    # fixed-point passes per batch (the first teacher-forced, the last with gradient), lr factor on both groups (cosine
    # to a further 0.1x), EMA decay; abort when the pass-to-pass change of the feedback exceeds fb_divergence_k
    fb_finetune_epochs: int = 0
    fb_finetune_passes: int = 3
    fb_finetune_lr_factor: float = 0.1
    fb_finetune_ema: float = 0.99
    fb_divergence_k: float = 5.0
    threads: int = 1
    device: str = "cpu"
    # testing / smoke runs only
    train_ids: tuple[int, ...] | None = None
    eval_ids: tuple[int, ...] | None = None
    truncate: int | None = None
    figures: bool = True
    # step 15 R-A (thermal.train.restart_windows): restart windows interleaved 1:1 with the session batches
    restart_windows: bool = False
    restart_window_s: float = rw.WINDOW_S               # window length (truncated at the session end)
    restart_t0_min_s: float = rw.T0_MIN_S               # t0 ~ U[t0_min, T - tail]; sessions shorter than t0_min + tail
    restart_tail_s: float = rw.TAIL_S                   #   are skipped
    restart_batch: int = rw.WINDOWS_PER_BATCH           # windows per window batch
    restart_cold_frac: float = rw.COLD_FRAC             # share of cold windows (the rest: perturbed own state)
    restart_s_range: tuple[float, float] = rw.S_RANGE   # s <- s * U(lo, hi)
    restart_b_sd_k: float = rw.B_SD_K                   # b <- b + N(0, sd^2)
    select_score: str = "base"                          # base | restart (score A)

    def __post_init__(self) -> None:
        if self.init_train == "f0" and not self.has_f0_joint:    # step 16: fail before any data or training
            raise ValueError(f"init_train 'f0' needs an SFAN model with a jointly trained initializer (model config key "
                             f"f0_joint); variant {self.variant!r} (arch {self.arch}, model_yaml {self.model_yaml}) has "
                             "none")

    @property
    def has_f0_joint(self) -> bool:
        """True when the spec's SFAN model carries a jointly trained initializer (``SFANConfig.f0_joint``; step 16):
        the ``model`` overrides decide when they name the key, else the model YAML."""
        if self.arch != "sfan":
            return False
        if "f0_joint" in self.model:
            return self.model["f0_joint"] is not None
        return model_config_dict(self).get("f0_joint") is not None

    @classmethod
    def from_variant(cls, variant: str, **overrides: Any) -> "RunSpec":
        """Spec of a registry variant (unknown names = default settings), then explicit overrides."""
        base = dict(VARIANTS.get(variant, {}))
        model = {**base.pop("model", {}), **overrides.pop("model", {})}
        return cls(variant=variant, model=model, **{**base, **overrides})

    def as_dict(self) -> dict[str, Any]:
        """Plain dict for config.yaml."""
        d = {k: getattr(self, k) for k in self.__dataclass_fields__}
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in d.items()}

    @property
    def dg(self) -> DeglitchSpec:
        """De-glitch settings of the boundary temperatures."""
        return DeglitchSpec(self.deglitch, 5, self.deglitch_max_step_k)

    def run_name(self, eval_init: str) -> str:
        """Run folder name ``<arch>__<variant>__<fold>__<evalinit>__<dg>__s<seed>`` (variant 'spen' -> 'default')."""
        variant = "default" if (self.arch == "spen" and self.variant == "spen") else self.variant
        return run_name([self.arch, variant, self.fold, eval_init, self.dg.tag, f"s{self.seed}"])

    @property
    def eval_inits(self) -> list[tuple[str, str]]:
        """(folder tag, init argument) per evaluation protocol; the first one is the primary folder. Step 16: a model
        with a jointly trained initializer (``has_f0_joint``) adds ('f0', 'f0') after the three SFAN protocols."""
        if self.arch == "spen":
            return [("oracle", "oracle"), ("cold", "cold")]
        out = [("oracle", "oracle-lsq"), ("cold", "cold"), ("oracle-pm", "oracle-pm")]
        if self.has_f0_joint:
            out.append(("f0", "f0"))
        return out

    @property
    def primary_name(self) -> str:
        """Name of the primary run folder (training artefacts, stdout, done marker)."""
        return self.run_name(self.eval_inits[0][0])


def model_config_dict(spec: RunSpec) -> dict[str, Any]:
    """Model config of the spec: the YAML (configs/model/<arch>.yaml or ``model_yaml``) updated by ``spec.model``."""
    import yaml

    path = Path(spec.model_yaml) if spec.model_yaml else DEFAULT_MODEL_YAML[spec.arch]
    if not path.is_absolute():
        path = REPO_ROOT / path
    d = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if spec.arch == "sfan" and "K" in spec.model and "tau0_init_s" not in spec.model:
        d["tau0_init_s"] = None                         # K override: grid over tau0_span_s or the default grid for K
    d.update(spec.model)
    return d


def build_model(spec: RunSpec) -> nn.Module:
    """Model from the YAML config + overrides (seed torch before calling: weights come from the global RNG)."""
    d = model_config_dict(spec)
    if spec.arch == "sfan":
        return SFAN(SFANConfig.from_dict(d))
    if spec.arch == "spen":
        return SPEN(SPENConfig.from_dict(d))
    raise ValueError(f"unknown arch {spec.arch!r}")


def extra_phi_of(spec: RunSpec) -> tuple[tuple[str, ...], float]:
    """(extra phi channel names, sensor scale) of the spec's model config (S1); () for every other model."""
    if spec.arch != "sfan":
        return (), 1.0
    cfg = SFANConfig.from_dict(model_config_dict(spec))
    return tuple(cfg.extra_phi_names), float(cfg.sensor_scale_c)


def sensor_channels(raw: np.ndarray, names: Sequence[str], scale: float, slew_k: float = 1.0) -> np.ndarray:
    """Sensor phi channels [T, n] (S1): raw column -> slew limiter (``slew_k`` K/step, C contract) -> / scale."""
    return np.stack([slew_limit(np.asarray(raw[:, _COL[n]], dtype=np.float64), slew_k) / scale for n in names], axis=1)


def prepare_with_sensors(raw: np.ndarray, pid: int, stats: ScalingStats, extra: Sequence[str] = (),
                         scale: float = 180.0, slew_k: float = 1.0, dataset: str = "measures_v2",
                         targets: Sequence[str] | None = None) -> ProfileInputs:
    """``prepare_profile`` plus the extra (sensor) phi channels appended after ``PHI_NAMES`` (S1).

    Step 12: ``dataset`` = 'rwth' | 'hust' -> ``thermal.data.external.prepare_inputs`` (the dataset's phi channels,
    columns and output names ``targets``; sensor columns read by name)."""
    if dataset != "measures_v2":
        from thermal.data import external

        ds = external.dataset_spec(dataset)
        return external.prepare_inputs(raw, pid, ds, targets if targets is not None else ds.outputs(), stats, extra,
                                       scale, slew_k)
    inp = prepare_profile(raw, pid, stats)
    if not extra:
        return inp
    phi = np.concatenate([inp.phi, sensor_channels(raw, extra, scale, slew_k).astype(np.float32)], axis=1)
    return ProfileInputs(inp.pid, np.ascontiguousarray(phi, dtype=np.float32), inp.temps, inp.y)


def build_loss(spec: RunSpec) -> tuple[CompositeLoss, LossConfig]:
    """Composite loss of the spec (degC targets: scale 1, offset 0)."""
    if spec.loss == "mse":
        cfg = load_loss_config("v1")
        cfg = replace(cfg, name="plain MSE (V1 with lambda1 = lambda2 = 0)",
                      mean=replace(cfg.mean, lambda1=0.0), peak=replace(cfg.peak, lambda2=0.0))
    else:
        src = spec.loss
        p = Path(src)
        if src not in ("v1", "v2", "v3", "v4") and not p.is_absolute():
            src = str(REPO_ROOT / p)
        cfg = load_loss_config(src)
    if spec.dataset != "measures_v2":                       # step 12: one weight per dataset output (row 0 = rotor)
        outs = SFANConfig.from_dict(model_config_dict(spec)).outputs
        w = cfg.targets.weights
        w1 = float(w[1]) if spec.loss_other_weight is None else float(spec.loss_other_weight)
        cfg = replace(cfg, targets=replace(cfg.targets, names=list(outs), weights=[float(w[0])] + [w1] * (len(outs) - 1)))
    loss = CompositeLoss(cfg, target_scale=1.0, target_offset=0.0)
    if spec.dro_norm == "global" and loss.dro is not None:      # step 9a
        d = loss.dro
        loss.dro = GlobalGroupDRO(d.n_groups, d.eta, d.ema, d.enabled)
    elif spec.dro_norm not in ("batch", "global"):
        raise ValueError(f"unknown dro_norm {spec.dro_norm!r}")
    return loss, cfg


class GlobalGroupDRO(GroupDRO):
    """Group-DRO with **globally** normalised weights (step 9a).

    ``losses.dro.GroupDRO`` normalises q_p = |V| softmax_{p in V}(eta S_p) within the batch; with fixed length-sorted
    lanes a profile only competes with the 7 others of its lane (step 4b: q only 0.82-1.23). Here::

        q_p = exp(eta S_p) / mean_{g in G} exp(eta S_g),   G = every profile seen so far (+ unseen batch members)

    so the mean of q over the training profiles is 1 (after the first epoch G = all training profiles) and a profile's
    weight reflects its rank among all of them; the batch mean of q is no longer 1 (the batch loss scale moves with the
    batch's difficulty -- the epoch total is the globally weighted mean). Statistics / update rule / eta / EMA as the
    parent (eta in K^-1, applied after the composite loss's ramp q = 1 + r (q_DRO - 1)).
    """

    @torch.no_grad()
    def weights(self, ids: Tensor | Sequence[int], values: Tensor, valid: Tensor | None = None) -> Tensor:
        """q_p of the batch ([B], dtype of ``values``; 0 on invalid lanes); does not update."""
        from thermal.losses.dro import plain_average_weights

        v = values.detach().reshape(-1)
        valid_b = torch.ones_like(v, dtype=torch.bool) if valid is None else valid.reshape(-1).to(v.device)
        if not self.enabled or self.eta == 0.0:
            return plain_average_weights(valid_b, v.dtype)
        idx = self._index(ids, self.stat.device)
        seen_b = self.seen[idx]
        s = torch.where(seen_b, self.stat[idx], v.to(self.stat.dtype))
        vb = valid_b.to(self.stat.device)
        pool = torch.cat([self.stat[self.seen], s[vb & ~seen_b]])
        if pool.numel() == 0:
            return torch.zeros_like(v)
        log_norm = torch.logsumexp(self.eta * pool, dim=0) - math.log(pool.numel())
        q = torch.exp(self.eta * s - log_norm)
        q = torch.where(vb, q, torch.zeros_like(q))
        return q.to(device=v.device, dtype=v.dtype)


# ----------------------------------------------------------------------------------------------
# trainable wrapper (parameter groups)
# ----------------------------------------------------------------------------------------------
class Trainable(nn.Module):
    """Wraps the model so that ``train.loop.make_optimizer`` sees the plan-§6 parameter groups."""

    FAST = ("delta", "R", "R_raw", "Wc_raw", "Wl")   # log tau0 parametrisation, residues and the step-22 series
    # weights: lr_dyn, no weight decay
    PHYS = ("eta", "varpi", "cu_alpha_logit", "t_amb", "tau_nu")  # boundary / spine weights, copper coefficient, the
    # step-18 ambient constant and innovation time constant: lr_net, no weight decay

    def __init__(self, core: nn.Module, lr_net: float, lr_dyn: float, wd_net: float) -> None:
        super().__init__()
        self.core = core
        self.lr_net, self.lr_dyn, self.wd_net = float(lr_net), float(lr_dyn), float(wd_net)

    def param_groups(self) -> list[dict[str, Any]]:
        """[{fast: delta, R}, {phys: eta, varpi}, {nets}] (empty groups dropped)."""
        fast, phys, nets = [], [], []
        for name, p in self.core.named_parameters():
            if not p.requires_grad:
                continue
            leaf = name.rsplit(".", 1)[-1]
            (fast if leaf in self.FAST else phys if leaf in self.PHYS else nets).append(p)
        groups = [
            {"params": fast, "lr": self.lr_dyn, "weight_decay": 0.0, "name": "fast(delta,R)"},
            {"params": phys, "lr": self.lr_net, "weight_decay": 0.0, "name": "phys(eta,varpi)"},
            {"params": nets, "lr": self.lr_net, "weight_decay": self.wd_net, "name": "nets"},
        ]
        return [g for g in groups if g["params"]]


# ----------------------------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------------------------
def augment_raw(raw: np.ndarray, rng: np.random.Generator, noise_frac: float, shift_k: float,
                limits: Mapping[str, float] | None = None) -> np.ndarray:
    """Copy of a raw profile [T, 12] with current/voltage noise and a joint temperature shift.

    Noise: u_d, u_q, i_d, i_q += N(0, (noise_frac * physical limit)^2) per sample (135 V / 320 A). Shift:
    one delta ~ U(-shift_k, shift_k) added to coolant, ambient and the four targets.
    """
    out = np.array(raw, dtype=np.float64, copy=True)
    T = out.shape[0]
    if noise_frac > 0:
        for c in NOISE_COLUMNS:
            sd = noise_frac * (physical_limit_for(c) if limits is None else physical_limit_for(c, limits))
            out[:, _COL[c]] += rng.normal(0.0, sd, T)
    if shift_k > 0:
        delta = rng.uniform(-shift_k, shift_k)
        for c in SHIFT_COLUMNS:
            out[:, _COL[c]] += delta
    return out


def _truncate(x: np.ndarray, n: int | None) -> np.ndarray:
    return x if n is None else x[:n]


def eval_profiles_for(spec: RunSpec, data: FoldData) -> list[EvalProfile]:
    """Held-out profiles to evaluate (optionally restricted / truncated for smoke tests)."""
    evs = [p for p in data.evals if spec.eval_ids is None or p.pid in spec.eval_ids]
    if spec.truncate is not None:
        evs = [replace(p, y=p.y[:spec.truncate],
                       peaks_mask=None if p.peaks_mask is None else p.peaks_mask[:spec.truncate],
                       valid=None if p.valid is None else p.valid[:spec.truncate]) for p in evs]
    return evs


def profile_arrays(inp: ProfileInputs) -> ProfileArrays:
    """Validation container for ``fit``: x = phi, y = targets (degC), extra = coolant / ambient (+ ``valid`` = the
    scored frames (label_ok, and input_ok with held_inputs) when the inputs carry validity weights, step 13 mask mode:
    the validation score uses those samples)."""
    extra = {"coolant": inp.temps[:, 0], "ambient": inp.temps[:, 1]}
    if inp.w is not None:
        extra["valid"] = np.asarray(inp.w) > 0.5
    return ProfileArrays(inp.pid, inp.phi, inp.y.astype(np.float64), extra)


@torch.no_grad()
def predict_inputs(model: nn.Module, inp: ProfileInputs | ProfileArrays, init: str = "cold",
                   return_aux: bool = False, slew_k: float = 1.0):
    """Full-profile prediction [T, 4] (numpy float64, degC) of one profile; optional aux (SFAN). Observer (S2) and
    step-18 S3 models get the slew-limited measured sensor (``slew_k`` K/step) as ``sensor``, as ``predict_batch``."""
    if isinstance(inp, ProfileInputs):
        phi, tc, ta, y = inp.phi, inp.temps[:, 0], inp.temps[:, 1], inp.y
    else:
        phi, tc, ta, y = inp.x, inp.extra["coolant"], inp.extra["ambient"], inp.y
    dev = next(model.parameters()).device
    f = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32), device=dev)[None]  # noqa: E731
    y0 = f(y[0])
    if isinstance(model, SFAN):
        kw = {}
        if model.cfg.observer or model.cfg.innovation_on:
            row = model.innovation_row if model.cfg.innovation_on else model.sensor_row
            kw["sensor"] = f(sensor_signal(np.asarray(y), slew_k, row))
        out = model.forward_profiles(f(phi), f(tc), f(ta), None, init=init, y0=y0, return_aux=return_aux, **kw)
    else:
        out = model.forward_profiles(f(phi), f(tc), f(ta), None, init=init, y0=y0)
    yhat = out.y[0].detach().cpu().numpy().astype(np.float64)
    if return_aux:
        return yhat, out
    return yhat


# ----------------------------------------------------------------------------------------------
# ridge warm start of the Foster spine (stage 0, adapted to the SFAN parametrisation)
# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def ridge_warm_start(model: SFAN, inputs: Mapping[int, ProfileInputs], every: int = 8, burn_in_s: float = BURN_IN_S,
                     alpha: float = 1e-6, batch_size: int = 8, loss_frames: str = "all") -> dict[str, Any]:
    """Least-squares Foster spine at the INITIAL poles, loss net and eta (cold init, no augmentation). Every row is
    fitted by default; with label weights (step 13 mask mode) and ``loss_frames`` 'valid' only the valid rows.

    The step-1 ridge Foster spine cannot be copied 1:1 (8 physical loss channels, a direct T_c path and an
    intercept, unconstrained boundary weights; SFAN has J channels of which J-1 are learned, pi = softmax and
    no direct path). Instead the SFAN spine itself is fitted in closed form on the training profiles:
    features = the model's own state trajectories (b_k, P_k,j) at initialisation, rows after the 20-min
    burn-in, every ``every``-th sample. (1) y_o ~ sum_k w_k b_k + sum_kj R_kj P_kj (ridge, no intercept);
    (2) pi_o = max(w, 1e-3) / sum (projection onto the simplex; varpi = log pi_o); (3) refit R with pi fixed:
    y_o - pi_o . b = sum R P. Sets ``varpi`` and ``R`` via ``SFAN.set_spine``; returns fit diagnostics.
    """
    cfg = model.cfg
    burn = int(round(burn_in_s / cfg.ts_s))
    feats, targs = [], []
    lanes = make_lanes({p: it.length for p, it in inputs.items()}, batch_size)
    for ids in lanes:
        b = pack(inputs, ids)
        out = model.forward_profiles(b.phi, b.coolant, b.ambient, b.mask, init="cold", return_aux=True)
        Ps, bb = out.aux["P_states"], out.aux["b"]                          # [B, T, K, J], [B, T, K]
        T = b.phi.shape[1]
        keep = b.mask & (torch.arange(T)[None, :] >= burn) & (torch.arange(T)[None, :] % every == 0)
        if b.w is not None and loss_frames != "all":                        # step 13 mask mode: valid labels only
            keep = keep & (b.w > 0.5)
        F = torch.cat([bb, Ps.flatten(2)], dim=-1)[keep]
        feats.append(F.double().numpy())
        targs.append(b.y[keep].double().numpy())
    X, Y = np.concatenate(feats), np.concatenate(targs)
    K, KJ = cfg.K, cfg.K * cfg.J
    reg = alpha * np.trace(X.T @ X) / X.shape[1]
    W = np.linalg.solve(X.T @ X + reg * np.eye(X.shape[1]), X.T @ Y)          # [K + KJ, 4]
    wb = W[:K].T                                                            # [4, K]
    pi = np.maximum(wb, 1e-3)
    pi = pi / pi.sum(axis=1, keepdims=True)
    S = X[:, K:]
    resid = Y - X[:, :K] @ pi.T
    reg_s = alpha * np.trace(S.T @ S) / S.shape[1]
    R = np.linalg.solve(S.T @ S + reg_s * np.eye(KJ), S.T @ resid).T          # [4, KJ]
    pred = X[:, :K] @ pi.T + S @ R.T
    model.set_spine(R=torch.as_tensor(R.reshape(4, K, cfg.J)), varpi=torch.as_tensor(np.log(pi)))
    rmse = np.sqrt(((pred - Y) ** 2).mean(axis=0))
    rmse_free = np.sqrt(((X @ W - Y) ** 2).mean(axis=0))
    return {"rows": int(X.shape[0]), "every": every, "alpha_rel": alpha, "sum_w_boundary": wb.sum(axis=1).tolist(),
            "pi": pi.tolist(), "rmse_k_projected": rmse.tolist(), "rmse_k_unconstrained": rmse_free.tolist()}


# ----------------------------------------------------------------------------------------------
# learned constants
# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def learned_constants(model: nn.Module, stats: ScalingStats, tau_observed: Mapping[str, Any] | None = None
                      ) -> dict[str, Any]:
    """Physical constants of a trained model (JSON-serialisable): poles, schedule range, spine, readout."""
    speeds = np.array([0.0, 500, 1000, 2000, 3000, 4000, 5000, 6000])
    coolants = np.array([20.0, 40.0, 60.0, 80.0])
    names = list(model.cfg.phi_base) if isinstance(model, SFAN) else list(PHI_NAMES)
    s_n, s_c = stats.scale_for(["motor_speed"])[0], stats.scale_for(["coolant"])[0]
    s_n2 = stats.scale_for(["n2"])[0]

    n_phi = int(getattr(model.cfg, "n_phi", len(names)))

    def phi_grid() -> torch.Tensor:
        phi = torch.zeros(len(coolants), len(speeds), n_phi)
        for i, tc in enumerate(coolants):
            for j, n in enumerate(speeds):
                phi[i, j, names.index("motor_speed")] = n / s_n
                phi[i, j, names.index("n2")] = n * n / s_n2
                phi[i, j, names.index("coolant")] = tc / s_c
        return phi

    out: dict[str, Any] = {"schedule_grid": {"speed_rpm": speeds.tolist(), "coolant_c": coolants.tolist(),
                                             "note": "other phi channels 0; tau_s[coolant][speed][pole]"}}
    if isinstance(model, SFAN):
        cfg = model.cfg
        tau0 = model.dyn.tau0().double().numpy()
        bvec = np.asarray(cfg.beta_per_pole) if cfg.beta_slow is not None else None   # step 15: per-pole range
        out.update({
            "arch": "sfan", "config": cfg.to_dict(), "param_counts": model.param_counts(), "n_state": model.n_state,
            "tau0_s": tau0.tolist(), "tau0_min": (tau0 / 60.0).tolist(),
            "tau_bounds_s": {"min": ((tau0 * math.exp(-cfg.beta)) if bvec is None else tau0 * np.exp(-bvec)).tolist()
                             if cfg.schedule else tau0.tolist(),
                             "max": ((tau0 * math.exp(cfg.beta)) if bvec is None else tau0 * np.exp(bvec)).tolist()
                             if cfg.schedule else tau0.tolist()},
            "eta": float(model.dyn.eta), "sigmoid_eta": float(torch.sigmoid(model.dyn.eta)),
            "pi": model.dyn.pi().double().numpy().tolist(),
            "R_k": model.dyn.R.double().numpy().tolist(),
            "R_layout": f"R[o][k][j], o = ({', '.join(cfg.outputs)}), j = (i_s2 anchored, learned...)",
            "tau_r_s": cfg.tau_r_s, "r_max_k": cfg.r_max_k, "margin_max_k": cfg.margin_max_k,
            "state_layout": state_layout_tag(model),
        })
        if bvec is not None:
            out["beta_per_pole"] = bvec.tolist()
        lg = model.dyn.log_a(model.net.schedule(phi_grid())) if cfg.schedule else None
        tau = (-cfg.ts_s / lg).double().numpy() if lg is not None else np.broadcast_to(tau0, (4, 8, cfg.K))
        out["schedule_grid"]["tau_s"] = np.asarray(tau).tolist()
        out["tau_at_speed_s"] = {"coolant_c": 40.0, "speed_0rpm": np.asarray(tau)[1, 0].tolist(),
                                 "speed_6000rpm": np.asarray(tau)[1, -1].tolist()}
        if cfg.drift:
            dn = model.drift_net
            leak_tau = cfg.drift_init_tau_s if model.has_q else cfg.drift_lambda_tau_s
            out["drift"] = {"z_max_k": dn.z_max, "kappa_max": dn.kappa_max, "tau_obs_min_s": cfg.drift_tau_obs_min_s,
                            "gain_schedule": cfg.drift_gain_schedule, "leak_tau_s": leak_tau,
                            "lambda_tau_s_plan_form": cfg.drift_lambda_tau_s, "z_inputs": cfg.drift_z_inputs,
                            "masked_phi": list(cfg.drift_masked_phi),
                            "kappa_weight": dn.gain.weight.double().numpy().ravel().tolist(),
                            "kappa_bias": float(dn.gain.bias), "kappa_at_phi0_frac": float(torch.sigmoid(dn.gain.bias)),
                            "phi_names": list(names) + list(cfg.extra_phi_names),
                            "steady_blend_at_kappa_max": dn.kappa_max / (dn.kappa_max - math.expm1(-cfg.ts_s / leak_tau))}
        if cfg.observer:
            l_s, l_b = model.obs.gains()
            out["observer"] = {"l_max": model.obs.l_max, "s_scale_k": model.obs.s_scale, "sensor": cfg.observer_sensor,
                               "l_s_per_k": l_s.double().numpy().tolist(), "l_b": l_b.double().numpy().tolist(),
                               "gate_weight": model.obs.gate.weight.double().numpy().ravel().tolist(),
                               "gate_bias": float(model.obs.gate.bias)}
        if cfg.copper_residue_nonneg or cfg.feedback_on:     # step 10 (R_k above is already the effective R)
            out["step10"] = step10_constants(model)
        head = model.net.head
        if head is not None and hasattr(head, "readout"):
            w, b = head.readout_params()                       # margin row last (also with margin_detach)
            out["readout"] = {"weight": w.double().numpy().tolist(), "bias": b.double().numpy().tolist(),
                              "rows": list(cfg.query_names) + (["mu"] if cfg.margin_head else [])}
        elif head is not None:
            w, b = head.readout_params()
            out["readout"] = {"weight": w.double().numpy().tolist(),
                              "bias": b.double().numpy().tolist(), "dense_hidden": head.out.in_features}
    else:
        cfg = model.cfg
        tau0 = model.tau0().double().numpy()
        out.update({"arch": "spen", "config": cfg.to_dict(), "param_counts": model.param_counts(),
                    "tau0_s": tau0.tolist(), "tau0_min": (tau0 / 60.0).tolist(),
                    "eta": float(model.eta), "sigmoid_eta": float(torch.sigmoid(model.eta))})
        tau = (-cfg.ts_s / model.log_a(phi_grid())).double().numpy()
        tau = np.broadcast_to(tau, (len(coolants), len(speeds), cfg.n_out))
        out["schedule_grid"]["tau_s"] = np.asarray(tau).tolist()
        out["tau_at_speed_s"] = {"coolant_c": 40.0, "speed_0rpm": tau[1, 0].tolist(), "speed_6000rpm": tau[1, -1].tolist()}
    if tau_observed is not None:
        out["tau_observed_s"] = dict(tau_observed)
    return _jsonable(out)


def write_constants(path: Path | str, consts: Mapping[str, Any]) -> None:
    """Write ``learned_constants.json``."""
    Path(path).write_text(json.dumps(_jsonable(consts), indent=1) + "\n", encoding="utf-8")


def read_constants(path: Path | str) -> dict[str, Any]:
    """Read ``learned_constants.json``."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


@torch.no_grad()
def observed_tau_range(model: nn.Module, inputs: Sequence[ProfileInputs]) -> dict[str, Any]:
    """min / max / p5 / p95 of the scheduled time constants over the given profiles (per pole / output)."""
    taus = []
    for inp in inputs:
        phi = torch.as_tensor(inp.phi)
        lg = model.dyn.log_a(model.net.schedule(phi)) if isinstance(model, SFAN) else model.log_a(phi)
        taus.append((-float(getattr(model.cfg, "ts_s", TS_S)) / lg).double().numpy().reshape(-1, lg.shape[-1]))
    t = np.concatenate(taus)
    return {"profiles": [int(i.pid) for i in inputs], "min": t.min(0).tolist(), "max": t.max(0).tolist(),
            "p5": np.percentile(t, 5, axis=0).tolist(), "p95": np.percentile(t, 95, axis=0).tolist()}


# ----------------------------------------------------------------------------------------------
# training curves
# ----------------------------------------------------------------------------------------------
def save_curves(history: Sequence[Mapping[str, Any]], terms: Sequence[Mapping[str, Any]], path: Path, title: str,
                val_label: str = "71", first: str = "pm") -> None:
    """Training curves: train loss + pm MSE / smooth-max per epoch, cold-init validation L-inf (``val_label``: the
    validation profiles, 71 on fold C; mean over the profiles)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    ax[0].semilogy(ep, [h["train_loss"] for h in history], lw=1)
    ax[0].set_title("training loss (composite)")
    if terms:
        e2 = [t["epoch"] for t in terms]
        ax[1].semilogy(e2, [t.get(f"{first}/mse_k2", np.nan) for t in terms], lw=1, label=f"{first} MSE [K²]")
        ax[1].semilogy(e2, [t.get(f"{first}/sm_k", np.nan) for t in terms], lw=1, label=f"{first} top-2 % |e| [K]")
        ax[1].semilogy(e2, [t.get(f"{first}/linf_max_k", np.nan) for t in terms], lw=1,
                       label=f"{first} max L∞ (batch) [K]")
        ax[1].legend(fontsize=7)
        ax[1].set_title("training terms (augmented, train init)")
    ev = [h for h in history if "val_score" in h]
    ax[2].plot([h["epoch"] for h in ev], [h.get("val_linf_robust_after_burn_in", np.nan) for h in ev], ".-", ms=3,
               label="robust L∞ >20 min")
    ax[2].plot([h["epoch"] for h in ev], [h.get("val_linf", np.nan) for h in ev], ".-", ms=3, label="raw L∞")
    best = [h for h in ev if h.get("is_best")]
    if best:
        ax[2].axvline(best[-1]["epoch"], color="k", lw=0.6, ls="--")
    ax[2].set_title(f"validation {val_label}, cold init [K]" + (" (mean)" if "," in val_label else ""))
    ax[2].legend(fontsize=7)
    for a in ax:
        a.set_xlabel("epoch")
        a.grid(alpha=0.3)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------
# the run
# ----------------------------------------------------------------------------------------------
def train_config(spec: RunSpec) -> TrainConfig:
    """Trainer settings for this spec."""
    return TrainConfig(
        epochs=spec.epochs, lr=spec.lr_net, weight_decay=spec.weight_decay, optimizer="adamw", schedule="cosine",
        warmup_epochs=spec.warmup_epochs, min_lr=spec.min_lr, grad_clip=spec.grad_clip, ema_decay=spec.ema_decay,
        eval_every=spec.eval_every, patience=spec.patience, min_epochs=spec.min_epochs,
        score_metric="linf_robust_after_burn_in", score_target=0, score_max_weight=0.5, restore_best=spec.restore_best,
        device=spec.device, num_threads=spec.threads, seed=spec.seed, metric_ts_s=ts_of(spec))


def ts_of(spec: RunSpec) -> float:
    """Sample time of the spec's dataset (0.5 s measures_v2, 1 s for the step-12 datasets)."""
    if spec.dataset == "measures_v2":
        return TS_S
    from thermal.data.external import dataset_spec

    return dataset_spec(spec.dataset).ts_s


@dataclass
class RunContext:
    """Dataset-dependent pieces of a run (step 12): scaling, input preparation, augmentation, targets, Ts."""

    stats: ScalingStats
    prepare: Callable[[np.ndarray, int], ProfileInputs]
    augment: Callable[[np.ndarray, np.random.Generator], np.ndarray]
    targets: tuple[str, ...]
    ts: float
    decimate: Mapping[str, int] | None
    scaling: str
    loss_frames: str = "all"            # step 13 mask mode: the frames of the training signal (``loss_weights``)


def loss_weights(batch: ProfileBatch, loss_frames: str = "all") -> tuple[Tensor | None, Tensor | None]:
    """(weights, peak_mask) of the loss call: the scored frames ``batch.w`` (label_ok, and input_ok with held_inputs)
    and ``batch.w > 0.5`` (step 13 mask mode,
    ``loss_frames: valid``); (None, None) -- the plain loss of every run before mask mode, on every frame -- without
    label weights or under ``loss_frames: all`` (the default)."""
    if loss_frames not in ("valid", "all"):
        raise ValueError(f"loss_frames must be 'valid' or 'all', got {loss_frames!r}")
    if batch.w is None or loss_frames == "all":
        return None, None
    return batch.w, batch.w > 0.5


def run_context(spec: RunSpec) -> RunContext:
    """measures_v2: the step-2b..11 functions with their arguments (bit-identical); 'rwth' / 'hust': the step-12
    registry (``thermal.data.external``) -- physical stats of the dataset's phi, its augmentation columns, the model
    config's output names as targets (must be a registered output set), Ts of the dataset."""
    if spec.dataset == "measures_v2":
        stats = physical_scaling_stats()
        extra, sensor_scale = extra_phi_of(spec)
        return RunContext(
            stats, lambda raw, pid: prepare_with_sensors(raw, pid, stats, extra, sensor_scale, spec.sensor_slew_k),
            lambda raw, rng: augment_raw(raw, rng, spec.noise_frac, spec.shift_k), tuple(TARGET_COLUMNS), TS_S,
            FOLD_DECIMATE.get(spec.fold), "physical limits (features.PHYSICAL_LIMITS)")
    from thermal.data import external

    ds = external.dataset_spec(spec.dataset)
    cfg = SFANConfig.from_dict(model_config_dict(spec))
    if tuple(cfg.phi_base) != tuple(ds.phi_names):
        raise ValueError(f"model phi_names {cfg.phi_base} differ from the {ds.name} phi {ds.phi_names}")
    outs = tuple(cfg.outputs)
    external.output_set_of(ds.name, outs)
    stats = external.scaling_stats(ds)
    extra, scale = tuple(cfg.extra_phi_names), float(cfg.sensor_scale_c)
    return RunContext(
        stats, lambda raw, pid: external.prepare_inputs(raw, pid, ds, outs, stats, extra, scale, spec.sensor_slew_k),
        lambda raw, rng: external.augment_raw(raw, rng, spec.noise_frac, spec.shift_k, ds), outs, ds.ts_s, None,
        f"physical limits of {ds.name} (thermal.data.external.DATASETS['{ds.name}'].phi_scale)", ds.loss_frames)


# ----------------------------------------------------------------------------------------------
# step 15: state layout tag, diagnostics, restart selection score
# ----------------------------------------------------------------------------------------------
#: Part widths of the flat state (``SFANState.flat``) of the step-15 baseline sfan_v3d: K 8 x J 6 loss states, 8
#: boundary states, 5 low-passed corrections (4 point rows + margin), pending inputs J + 1 = 7 and 5 -> tag 'v3d-73'.
V3D_STATE_LAYOUT: tuple[tuple[str, int], ...] = (("s", 48), ("b", 8), ("c", 5), ("u", 7), ("cp", 5))


def state_layout_parts(model: SFAN) -> tuple[tuple[str, int], ...]:
    """(part, width) of the flat state in ``SFANState.flat`` order, absent parts skipped: s (Hammerstein loss states,
    K*J) or x (Wiener filtered phi, K*n_phi), b, c (corrections), e / q (drift), u / cp (pending inputs of the delayed
    form), d / o (pending drift / observer inputs), fb (pending step-10 feedback)."""
    cfg = model.cfg
    n_u, n_c = model.n_pending
    n_d, n_o = model.n_pending_extra
    parts = (("s" if cfg.hammerstein else "x", cfg.K * model.state_width), ("b", cfg.K), ("c", model.n_corr_state),
             ("e", 1 if cfg.drift else 0), ("q", 1 if model.has_q else 0), ("u", n_u), ("cp", n_c), ("d", n_d),
             ("o", n_o), ("fb", model.n_pending_fb), ("sr", model.n_series))
    out = tuple((k, int(w)) for k, w in parts if w)
    if sum(w for _, w in out) != model.n_state:                      # pragma: no cover - guards the layout table
        raise RuntimeError(f"state parts {out} do not add up to n_state {model.n_state}")
    return out


def state_layout_tag(model: nn.Module) -> str | None:
    """State layout tag of a model: 'v3d-73' for the baseline layout (``V3D_STATE_LAYOUT``), else
    'sfan-<n_state>-<part><width>-...' (e.g. a drift model 'sfan-77-s48-b8-c5-e1-q1-u7-cp5-d2'); None for SPEN. Written
    to model.pt, learned_constants.json and metrics.json; ``check_state_layout`` compares it at load time."""
    if not isinstance(model, SFAN):
        return None
    parts = state_layout_parts(model)
    if parts == V3D_STATE_LAYOUT:
        return f"v3d-{model.n_state}"
    return f"sfan-{model.n_state}-" + "-".join(f"{k}{w}" for k, w in parts)


def check_state_layout(model: nn.Module, tag: str | None, where: str = "") -> None:
    """Raise ``ValueError`` when a stored tag (checkpoint / constants) differs from the layout of the model built from
    the stored config; no check when the tag is absent (runs before step 15)."""
    if tag is None:
        return
    have = state_layout_tag(model)
    if have != tag:
        raise ValueError(f"state layout mismatch{where}: stored {tag!r}, model built from its config {have!r}")


#: What ``backbone_only`` measures (written next to the numbers in metrics.json).
BACKBONE_DEFINITION: str = (
    "SFANOutput.y_lin of the same forward pass = the scheduled Foster spine with the correction output forced to "
    "zero; the corrections feed only the outputs (never the loss / boundary states), so this equals the model with "
    "its correction head output zeroed (tests/test_restart_windows.py); drift models: y_lin also excludes the drift "
    "state; pm metrics per validation profile (mae, linf, linf_robust_after_burn_in; eval.metrics.profile_metrics), "
    "means over the profiles, next to the full model's")


@torch.no_grad()
def correction_share(model: SFAN, inputs: Sequence[ProfileInputs], init: str = "oracle-lsq",
                     batch_size: int = 8) -> float:
    """Mean over the profiles of mean_t |cbar_pm,t| / r_max (the rotor row of the low-passed corrections,
    ``SFANOutput.corrections``) under ``init`` (the specification gate (iii): training sessions under T2 = lsq); 0.0 for a
    model without corrections."""
    if not model.cfg.corrections or not inputs:
        return 0.0
    row = model.dyn.point_rows[0]
    d = {inp.pid: inp for inp in inputs}
    per = []
    for ids in make_lanes({p: i.length for p, i in d.items()}, batch_size):
        _, out, b = predict_batch(model, [d[p] for p in ids], init, return_aux=True)
        c = out.corrections[..., row].abs().double()
        per += [float(c[i, :n].mean()) / float(model.cfg.r_max_k) for i, n in enumerate(b.lengths.tolist())]
    return float(np.mean(per))


@torch.no_grad()
def backbone_only_metrics(model: SFAN, inputs: Sequence[ProfileInputs], ts: float = TS_S,
                          inits: Sequence[str] = ("cold", "oracle-lsq")) -> dict[str, Any]:
    """Validation pm metrics of the backbone (``BACKBONE_DEFINITION``) and of the full model per init:
    {definition, <init>: {backbone: {pm_mae, pm_linf, pm_linf_robust_after_burn_in}, full: {...},
    per_profile: {pid: {backbone, full}}}} (means over the profiles; NaN-aware)."""
    from thermal.eval.metrics import nanmean_finite, profile_metrics

    keys = ("mae", "linf", "linf_robust_after_burn_in")
    out: dict[str, Any] = {"definition": BACKBONE_DEFINITION}
    if not inputs:
        return out
    for init in inits:
        _, o, _ = predict_batch(model, inputs, init, return_aux=True)
        per: dict[str, dict[str, dict[str, float]]] = {}
        for i, inp in enumerate(inputs):
            n = inp.length
            valid = None if inp.w is None else np.asarray(inp.w) > 0.5
            y = np.asarray(inp.y[:, 0], dtype=np.float64)
            per[str(inp.pid)] = {
                kind: {f"pm_{k}": m[k] for k in keys}
                for kind, yy in (("backbone", o.y_lin), ("full", o.y))
                for m in (profile_metrics(y, yy[i, :n, 0].double().numpy(), ts=ts, valid=valid),)}
        out[init] = {kind: {f"pm_{k}": nanmean_finite(per[p][kind][f"pm_{k}"] for p in per) for k in keys}
                     for kind in ("backbone", "full")}
        out[init]["per_profile"] = per
    return out


def run_diagnostics(model: nn.Module, train_inputs: Sequence[ProfileInputs], val_inputs: Sequence[ProfileInputs],
                    ts: float = TS_S) -> dict[str, Any] | None:
    """Trailing metrics.json keys of every SFAN run (step 15): state_layout, correction_share (training sessions,
    lsq), backbone_only (validation profiles, cold and lsq); None for SPEN. Step 16, models with a
    jointly trained initializer only: ``correction_share_f0`` (the same share under the init 'f0') and backbone_only
    also under 'f0' (key ``backbone_only['f0']``); every other model's keys and values unchanged."""
    if not isinstance(model, SFAN):
        return None
    if not model.has_f0:
        return {"state_layout": state_layout_tag(model), "correction_share": correction_share(model, train_inputs),
                "backbone_only": backbone_only_metrics(model, val_inputs, ts)}
    return {"state_layout": state_layout_tag(model), "correction_share": correction_share(model, train_inputs),
            "correction_share_f0": correction_share(model, train_inputs, init="f0"),
            "backbone_only": backbone_only_metrics(model, val_inputs, ts, inits=("cold", "oracle-lsq", "f0"))}


def restart_select_evaluator(ts: float, stash: dict[str, Any] | None = None) -> Callable[..., tuple[float, dict]]:
    """Validation hook of score A, same signature and status rules as ``loop.evaluate_profiles``:
    score = 1/2 base composite (``loop.evaluate_profiles``) + 1/2 mean pm robust L-inf of the cold-restart grid of
    every validation profile (``restart_windows.cold_restart_rows``); +inf when either part is +inf. ``info`` (and
    ``stash``, read by ``TrailingColumnsRun``) gains the ``restart_windows.breakdown_columns()`` values."""
    def evaluate(model: nn.Module, predict_profile: Callable, profiles: Sequence[ProfileArrays], cfg: TrainConfig,
                 warn_state: dict[str, Any] | None = None) -> tuple[float, dict[str, float]]:
        base, info = _base_evaluate_profiles(model, predict_profile, profiles, cfg, warn_state)
        core = model.core if isinstance(model, Trainable) else model
        was_training = core.training
        core.eval()
        rows: list[dict[str, Any]] = []
        for p in profiles:
            rows += rw.cold_restart_rows(core, p.pid, p.x, p.extra["coolant"], p.extra["ambient"], p.y, ts,
                                         p.extra.get("valid"))
        core.train(was_training)
        restart = rw.restart_score(rows)
        extra = {"val_score_base": base, "val_restart_linf_robust": restart, **rw.breakdown_means(rows)}
        if stash is not None:
            stash.clear()
            stash.update(extra)
        info.update(extra)
        return rw.selection_score(base, restart), info
    return evaluate


@contextmanager
def selection_evaluator(fn: Callable[..., tuple[float, dict]] | None):
    """For the duration of the block, ``train.loop.fit`` scores its validation evaluations with ``fn`` (its
    module-level ``evaluate_profiles`` is replaced and restored on exit; ``fit`` and its signature are unchanged).
    None: no change (the base selection)."""
    if fn is None:
        yield
        return
    from thermal.train import loop as _loop

    if _loop.evaluate_profiles is not _base_evaluate_profiles:
        raise RuntimeError("selection_evaluator blocks cannot be nested")
    _loop.evaluate_profiles = fn
    try:
        yield
    finally:
        _loop.evaluate_profiles = _base_evaluate_profiles


class TrailingColumnsRun(RunDir):
    """The primary run folder, whose log.csv rows get ``columns`` appended (values popped from ``stash``, written by
    the selection hook of the same epoch; blank on the epochs without an evaluation)."""

    def __init__(self, base: RunDir, columns: Sequence[str], stash: dict[str, Any]) -> None:
        self.name, self.path, self._log_fields = base.name, base.path, None
        self.columns, self.stash = list(columns), stash

    def log(self, row: Mapping[str, Any]) -> None:
        super().log({**row, **{k: self.stash.pop(k, "") for k in self.columns}})


def run_sfan(spec: RunSpec, runs_root: Path | str = RUNS_DIR, data: FoldData | None = None,
             log=print) -> dict[str, Any]:
    """Train + evaluate one spec; writes the run folders; returns {eval_init: metrics} (+ timing)."""
    t_start = time.perf_counter()
    torch.set_num_threads(spec.threads)
    ctx = run_context(spec)
    if data is None:
        data = (load_fold_data(spec.fold, spec.dg) if spec.dataset == "measures_v2" else
                load_fold_data(spec.fold, spec.dg, dataset=spec.dataset, targets=ctx.targets))
    if spec.cv_group is not None:                       # step 5b: CV fold model (training pool minus one group)
        data = cv_fold_data(data, spec.cv_group, spec.cv_val)
    stats = ctx.stats
    prepare = ctx.prepare

    train_ids = tuple(spec.train_ids) if spec.train_ids is not None else tuple(data.fold.train)
    if spec.train_on_val:                               # step 9a published practice: val profiles join the training set
        train_ids = tuple(sorted(set(train_ids) | set(data.fold.val)))
    raw_train = {p: _truncate(data.raw[p], spec.truncate) for p in train_ids}
    evals = eval_profiles_for(spec, data)
    eval_inputs = {p.pid: prepare(_truncate(data.raw[p.pid], spec.truncate), p.pid) for p in evals}
    val_ids = [p for p in data.fold.val if p in eval_inputs]
    val_profiles = [profile_arrays(eval_inputs[p]) for p in val_ids]
    clean_train = {p: prepare(r, p) for p, r in raw_train.items()}

    seed_everything(spec.seed)
    torch.manual_seed(spec.seed)                       # seed immediately before construction
    model = build_model(spec)
    # step 16: the spec's evaluation protocols and training init must match the built model
    has_f0 = isinstance(model, SFAN) and model.has_f0
    if ("f0" in [t for t, _ in spec.eval_inits]) != has_f0:
        raise ValueError(f"spec {spec.variant!r}: evaluation protocol 'f0' {'listed' if not has_f0 else 'missing'} but "
                         f"the built model {'has no' if not has_f0 else 'has a'} jointly trained initializer")
    if spec.init_train == "f0" and not has_f0:
        raise ValueError(f"spec {spec.variant!r}: init_train 'f0' but the built model has no jointly trained initializer")
    warm_info = None
    if spec.warm_start == "ridge":
        if not isinstance(model, SFAN):
            raise ValueError("ridge warm start is defined for SFAN only")
        warm_info = ridge_warm_start(model, clean_train, loss_frames=ctx.loss_frames)
        log(f"ridge warm start: {json.dumps(warm_info)[:400]}")
    elif spec.warm_start != "none":
        raise ValueError(f"unknown warm_start {spec.warm_start!r}")
    wrapper = Trainable(model, spec.lr_net, spec.lr_dyn, spec.weight_decay)
    loss_fn, loss_cfg = build_loss(spec)
    if spec.device != "cpu":                            # gpu-runs: loss buffers (target scale / offset) on the device
        loss_fn.to(spec.device)
    burn = int(round(BURN_IN_S / ctx.ts))
    lengths = {p: int(r.shape[0]) for p, r in raw_train.items()}
    terms: list[dict[str, Any]] = []
    is_sfan = isinstance(model, SFAN)
    is_fb = is_sfan and model.cfg.feedback_on            # step 10: teacher forcing + closed-loop fine-tune
    needs_sensor = is_sfan and model.cfg.innovation_on   # step 18 S3: the measured sensor rides with every batch
    tf_clean = {p: teacher_signal(inp.y, spec.sensor_slew_k) for p, inp in clean_train.items()} if is_fb else {}
    sampler: rw.WindowSampler | None = None                # step 15 R-A: restart windows (default off)
    if spec.restart_windows:
        if not is_sfan or model.cfg.observer or is_fb:
            raise ValueError("restart windows are defined for SFAN models without observer / step-10 feedback")
        if loss_fn.dro is not None:
            raise ValueError("restart windows with group-DRO are not defined (window lanes repeat session ids)")
        sampler = rw.WindowSampler(ctx.ts, spec.restart_window_s, spec.restart_t0_min_s, spec.restart_tail_s,
                                   spec.restart_batch, spec.restart_cold_frac, tuple(spec.restart_s_range),
                                   spec.restart_b_sd_k)
        n_el = len(sampler.eligible(lengths))
        log(f"restart windows: {n_el} of {len(lengths)} training sessions long enough "
            f"(>= {(spec.restart_t0_min_s + spec.restart_tail_s) / 60:.0f} min); {spec.restart_batch} windows per batch")
    win_ks = (model.cfg.K, model.state_width) if is_sfan else (0, 0)
    corr_on = loss_cfg.corr_l2.enabled                    # step 15 B1: corrections passed to the loss
    if corr_on and not (is_sfan and model.cfg.corrections):
        raise ValueError("loss corr_l2 needs an SFAN model with corrections")

    def make_batches(offset: int = 0):
        """Epoch generator; ``offset`` shifts the loss schedule, augmentation draws and lane order (fine-tune)."""
        def batches(epoch: int):
            ep = epoch + offset
            loss_fn.set_epoch(ep)
            loss_fn.train()
            rng = np.random.default_rng([spec.seed, ep])
            aug = {p: prepare(ctx.augment(r, rng), p) for p, r in raw_train.items()}
            # step 15 R-A: window batches from their own stream on the same augmented profiles (base streams untouched)
            windows = sampler.stream(aug, spec.seed, ep, *win_ks) if sampler is not None else None
            for ids in make_lanes(lengths, spec.batch_size, shuffle=True, seed=spec.seed * 100_003 + ep):
                b = pack(aug, ids)
                if is_fb:       # measured (T_sw, T_pm) + this epoch's joint temperature shift, delayed one step
                    shifts = {p: float(aug[p].y[0, 1]) - float(clean_train[p].y[0, 1]) for p in ids}
                    yield b, teacher_feedback(b, tf_clean, shifts)
                elif needs_sensor:  # step 18 S3: the measured sensor of the (augmented) profiles, as predict_batch
                    yield b, sensor_batch(aug, ids, b.mask.shape[1], model.innovation_row, spec.sensor_slew_k)
                else:
                    yield b
                if windows is not None:                   # 1:1 interleave: one window batch after each session batch
                    item = next(windows, None)
                    if item is not None:
                        yield item
        return batches

    batches = make_batches(0)

    def loss_of(out, batch: ProfileBatch, extra: Mapping[str, float] | None = None, window: bool = False):
        lmask = batch.mask
        if spec.burn_in_mask:
            lmask = lmask & (torch.arange(batch.mask.shape[1], device=batch.mask.device)[None, :] >= burn)
        upper = out.upper() if (is_sfan and out.margin is not None) else None
        weights, peak_mask = loss_weights(batch, ctx.loss_frames)
        kw: dict[str, Any] = {}                     # step 15 keywords; empty (the call unchanged) by default
        if window:                                  # restart-window batch: the start term (if configured) applies
            kw["window_ts_s"] = ctx.ts
        if corr_on:                                 # B1 corr_l2: point corrections / r_max
            kw["corrections"] = out.corrections[..., model.dyn.point_rows] / float(model.cfg.r_max_k)
        if weights is not None:     # step 13 mask mode: label weights; the lane mask stays (masked frames still scan)
            loss, logs = loss_fn(out.y, batch.y, lmask, weights=weights, upper=upper,
                                 profile_ids=torch.tensor(batch.ids), peak_mask=peak_mask, **kw)
        else:                       # every run before mask mode, and mask mode with loss_frames: all
            loss, logs = loss_fn(out.y, batch.y, lmask, upper=upper, profile_ids=torch.tensor(batch.ids), **kw)
        if torch.isfinite(loss):    # a non-finite loss: skipped and counted by the trainer (train.loop), not logged
            if window:              # step 15: window terms under their own keys (train_terms.csv 'win/...')
                terms.append({"epoch": loss_fn.epoch, **{f"win/{k}": v for k, v in logs.items() if k != "epoch"},
                              **(extra or {})})
            else:
                terms.append({"epoch": loss_fn.epoch, **logs, **(extra or {})})
        return loss

    def on_model(m: nn.Module, batch: ProfileBatch) -> ProfileBatch:
        """gpu-runs: the batch on the model's device (the trainer's ``to_device`` leaves a ProfileBatch as it is)."""
        dev = next(m.parameters()).device
        return batch if batch.phi.device == dev else batch.to(dev)

    def window_step(m: SFAN, item: rw.RestartWindowBatch):
        """Step 15 R-A: the window lanes from their initial states (cold / perturbed own, no gradient), the loss."""
        if item.batch.phi.device != next(m.parameters()).device:
            item = item.to(next(m.parameters()).device)
        st = rw.restart_initial_state(m, item, spec.init_train)
        wb = item.batch
        out = m.forward_profiles(wb.phi, wb.coolant, wb.ambient, wb.mask, init=st)
        return loss_of(out, wb, window=True)

    def step(wr: Trainable, batch: ProfileBatch, carry: Any):
        m = wr.core
        if isinstance(batch, rw.RestartWindowBatch):    # step 15 R-A (never produced with restart_windows off)
            return window_step(m, batch), carry
        kw = {}
        if is_fb:                                         # phase 1: teacher forcing (one parallel scan)
            batch, kw["feedback"] = batch
        elif needs_sensor:                                # step 18 S3: the measured sensor [B, T]
            batch, sens = batch
            kw["sensor"] = sens.to(next(m.parameters()).device)
        batch = on_model(m, batch)
        out = m.forward_profiles(batch.phi, batch.coolant, batch.ambient, batch.mask, init=spec.init_train,
                                 y0=batch.y0, **kw)
        return loss_of(out, batch), carry

    def step_cl(wr: Trainable, item: Any, carry: Any):
        """Phase 2 (closed-loop fine-tune): fixed-point passes from the teacher signal, the last one with gradient."""
        m = wr.core
        batch, fb = item
        batch = on_model(m, batch)
        args = (batch.phi, batch.coolant, batch.ambient, batch.mask)
        resid = []
        with torch.no_grad():
            for _ in range(max(0, spec.fb_finetune_passes - 1)):
                o = m.forward_profiles(*args, init=spec.init_train, y0=batch.y0, feedback=fb)
                fb_new = m.feedback_sequence(o.y, o.aux["fb0"])
                resid.append(masked_max_abs(fb_new - fb, batch.mask))
                fb = fb_new
        out = m.forward_profiles(*args, init=spec.init_train, y0=batch.y0, feedback=fb)
        with torch.no_grad():
            r_last = masked_max_abs(m.feedback_sequence(out.y, out.aux["fb0"]) - fb, batch.mask)
        if resid and r_last > spec.fb_divergence_k and r_last > resid[-1]:
            raise FloatingPointError(f"closed-loop fixed point diverges: pass residuals {resid + [r_last]} K "
                                     f"(epoch {loss_fn.epoch}, batch {batch.ids})")
        extra = {"fp_resid_first_k": resid[0] if resid else float("nan"), "fp_resid_last_k": r_last}
        return loss_of(out, batch, extra), carry

    def predict_val(wr: Trainable, prof: ProfileArrays) -> np.ndarray:
        return predict_inputs(wr.core, prof, init="cold", slew_k=spec.sensor_slew_k)

    primary = RunDir(spec.primary_name, runs_root)
    for f in ("done.json",):
        if primary.file(f).exists():
            primary.file(f).unlink()
    tcfg = train_config(spec)
    n_params = int(model.param_counts()["total"])
    # step 16: f0 models name the initializer's share and the instantiated total (masked schedule weights included)
    f0_note = (f" (incl. f0 {model.param_counts()['f0']}; {sum(p.numel() for p in model.parameters())} as instantiated)"
               if has_f0 else "")
    log(f"[{spec.primary_name}] params {n_params}{f0_note}, train profiles {len(train_ids)}, val {val_ids}, "
        f"epochs <= {spec.epochs}")
    fit_run: RunDir = primary
    evaluator = None
    if spec.select_score == "restart":                  # step 15 score A + log.csv trailing columns
        if not is_sfan:
            raise ValueError("select_score 'restart' is defined for SFAN models")
        stash: dict[str, Any] = {}
        evaluator = restart_select_evaluator(ctx.ts, stash)
        fit_run = TrailingColumnsRun(primary, rw.breakdown_columns(), stash)
    elif spec.select_score != "base":
        raise ValueError(f"unknown select_score {spec.select_score!r}")
    with selection_evaluator(evaluator):
        res: FitResult = fit_or_fail(primary, spec, t_start, "train", log, wrapper, batches, step, predict_val,
                                     val_profiles, tcfg, run=fit_run)
    log(f"[{spec.primary_name}] best epoch {res.best_epoch} score {res.best_score:.3f} after {res.epochs_run} epochs "
        f"({res.train_time_s:.0f} s)" + _nonfinite_note(res))
    model.cpu()                                           # gpu-runs: analysis / evaluation on the CPU (no-op on CPU)
    model.eval()
    fb_info: dict[str, Any] | None = None
    train_time_total = res.train_time_s
    if is_fb:                                             # step 10: loop gain after teacher forcing, then phase 2
        t_fb = time.perf_counter()
        torch.save({"state_dict": model.state_dict(), "arch": spec.arch, "config": model.cfg.to_dict()},
                   primary.file("model_teacher.pt"))
        lg = loop_gain(model, list(clean_train.values()), init="oracle-lsq")
        fb_info = {"phase1": {"best_epoch": res.best_epoch, "best_val_score_closed_loop": res.best_score,
                              "epochs_run": res.epochs_run, "train_time_s": res.train_time_s},
                   "loop_gain_after_teacher": lg["max"], "constants_after_teacher": step10_constants(model)}
        log(f"[{spec.primary_name}] loop gain after teacher forcing: {json.dumps(_jsonable(lg['max']))}")
        if spec.fb_finetune_epochs > 0:
            f = spec.fb_finetune_lr_factor
            wr2 = Trainable(model, spec.lr_net * f, spec.lr_dyn * f, spec.weight_decay)
            tcfg2 = replace(tcfg, epochs=spec.fb_finetune_epochs, lr=spec.lr_net * f, min_lr=spec.lr_net * f * 0.1,
                            warmup_epochs=0, ema_decay=spec.fb_finetune_ema, patience=None, min_epochs=0,
                            restore_best=True)
            res2 = fit_or_fail(primary, spec, t_start, "finetune", log, wr2, make_batches(spec.epochs), step_cl,
                               predict_val, val_profiles, tcfg2, run=None)
            model.cpu()
            model.eval()
            ft_terms = [t for t in terms if int(t["epoch"]) >= spec.epochs]
            for h in res2.history:                        # per-epoch fixed-point residuals of the training passes
                rows = [t for t in ft_terms if int(t["epoch"]) == spec.epochs + int(h["epoch"])]
                if rows:
                    h["fp_resid_last_max_k"] = float(np.max([t["fp_resid_last_k"] for t in rows]))
                    h["fp_resid_first_max_k"] = float(np.max([t["fp_resid_first_k"] for t in rows]))
            write_history_csv(primary.file("log_finetune.csv"), res2.history)
            fb_info["finetune"] = {
                "epochs": spec.fb_finetune_epochs, "passes": spec.fb_finetune_passes, "lr_factor": f,
                "ema_decay": spec.fb_finetune_ema, "best_epoch": res2.best_epoch,
                "best_val_score_closed_loop": res2.best_score, "train_time_s": res2.train_time_s,
                "fp_resid_last_k": {"max": float(np.max([t["fp_resid_last_k"] for t in ft_terms])),
                                    "median": float(np.median([t["fp_resid_last_k"] for t in ft_terms]))},
                "fp_resid_first_k": {"max": float(np.max([t["fp_resid_first_k"] for t in ft_terms])),
                                     "median": float(np.median([t["fp_resid_first_k"] for t in ft_terms]))}}
            log(f"[{spec.primary_name}] closed-loop fine-tune: best epoch {res2.best_epoch} score {res2.best_score:.3f} "
                f"({res2.train_time_s:.0f} s); last-pass residual max {fb_info['finetune']['fp_resid_last_k']['max']:.4f} K")
        fb_info["time_s"] = time.perf_counter() - t_fb
        train_time_total = res.train_time_s + fb_info["time_s"]

    # per-epoch mean of the logged loss components
    by_ep: dict[int, list[dict[str, Any]]] = {}
    for t in terms:
        by_ep.setdefault(int(t["epoch"]), []).append(t)
    # (keys = union over the epoch's rows in first-seen order: equal to the first row's keys whenever every row has the
    # same keys, i.e. every run without restart windows; step-15 window rows add their 'win/' keys)
    terms_ep = [{"epoch": e, **{k: float(np.mean([r[k] for r in rs if k in r]))
                                for k in dict.fromkeys(k for r in rs for k in r) if k != "epoch"}}
                for e, rs in sorted(by_ep.items())]
    if terms_ep:
        keys = list(terms_ep[0].keys())
        with open(primary.file("train_terms.csv"), "w", encoding="utf-8") as fh:
            fh.write(",".join(keys) + "\n")
            for r in terms_ep:
                fh.write(",".join(f"{r.get(k, float('nan')):.6g}" for k in keys) + "\n")
    if spec.figures:
        try:
            save_curves(res.history, terms_ep, primary.file("curves.png"), spec.primary_name,
                        ",".join(str(p) for p in val_ids) or "-", first=ctx.targets[0])
        except Exception as exc:  # pragma: no cover - plotting must never kill a finished run
            log(f"curves failed: {exc}")

    tau_obs = observed_tau_range(model, [eval_inputs[p.pid] for p in evals if p.split == "test"] or
                                 list(eval_inputs.values()))
    consts = learned_constants(model, stats, tau_obs)
    layout = {"state_layout": state_layout_tag(model)} if is_sfan else {}       # step 15: checked at load
    torch.save({"state_dict": model.state_dict(), "arch": spec.arch, "config": model.cfg.to_dict(), **layout},
               primary.file("model.pt"))
    write_constants(primary.file("learned_constants.json"), consts)
    # step 15 (the specification gate (iii), §36.3): diagnostics of every SFAN run, trailing keys of every metrics.json
    t_diag = time.perf_counter()
    try:
        diag = run_diagnostics(model, list(clean_train.values()), [eval_inputs[p] for p in val_ids], ctx.ts)
    except Exception as exc:  # pragma: no cover - a diagnostic must never kill a finished run
        diag = {"state_layout": state_layout_tag(model), "correction_share": None,
                **({"correction_share_f0": None} if has_f0 else {}), "backbone_only": None,
                "diagnostics_error": repr(exc)} if is_sfan else None
        log(f"[{spec.primary_name}] diagnostics failed: {exc!r}")
    if diag is not None and diag.get("correction_share") is not None:
        log(f"[{spec.primary_name}] diagnostics ({time.perf_counter() - t_diag:.0f} s): state layout "
            f"{diag['state_layout']}, correction share {diag['correction_share']:.4f}"
            + (f" (lsq), {diag['correction_share_f0']:.4f} (f0)" if diag.get("correction_share_f0") is not None
               else ""))

    results: dict[str, Any] = {}
    base_meta = {
        "model": spec.arch, "variant": spec.variant, "fold": spec.fold, "seed": spec.seed,
        "init_train": spec.init_train, "burn_in_mask": spec.burn_in_mask, "warm_start": spec.warm_start,
        "warm_start_info": warm_info, "deglitch": spec.dg.as_dict(), "scaling": ctx.scaling,
        "loss": loss_cfg.name, "loss_version": loss_cfg.version, "n_params": n_params,
        "param_counts": model.param_counts(),
        "n_state": int(model.n_state) if is_sfan else model.cfg.n_out * (2 if model.cfg.delayed_injection else 1),
        "train_time_s": train_time_total, "best_epoch": res.best_epoch, "best_val_score": res.best_score,
        "epochs_run": res.epochs_run, "stopped_early": res.stopped_early,
        "weights": "best validation epoch (EMA)" if spec.restore_best else "final epoch (EMA)",
        "epoch_time_s_median": float(np.median([h["epoch_time_s"] for h in res.history])) if res.history else None,
        "primary_run": spec.primary_name,
    }
    if fb_info is not None:
        base_meta["feedback"] = fb_info
    if spec.dataset != "measures_v2":
        from thermal.data.external import LABEL_OK, dataset_spec, eval_note

        base_meta.update({"dataset": spec.dataset, "ts_s": ctx.ts, "targets": list(ctx.targets),
                          "train_ids": [int(p) for p in train_ids], "n_profiles_cache": len(data.raw),
                          **eval_note(data)})
        if LABEL_OK in dataset_spec(spec.dataset).columns:    # step 13 mask mode: the frames of the training signal
            base_meta["loss_frames"] = ctx.loss_frames
    config = {"spec": spec.as_dict(), "model_config": model.cfg.to_dict(), "loss": loss_cfg.to_dict(),
              "train": config_dict(tcfg), "fold": spec.fold, "seed": spec.seed, "deglitch": spec.dg.as_dict(),
              "command": " ".join(sys.argv)}
    for tag, init_arg in spec.eval_inits:
        t1 = time.perf_counter()
        preds = {p.pid: predict_inputs(model, eval_inputs[p.pid], init=init_arg) for p in evals}
        name = spec.run_name(tag)
        run = primary if name == primary.name else RunDir(name, runs_root)
        meta = {"run_name": name, "group": name.rsplit("__s", 1)[0], "init": tag, "init_arg": init_arg,
                "oracle_rule": init_arg.split("-", 1)[1] if init_arg.startswith("oracle-") else
                ("y0" if init_arg == "oracle" else None),
                "predict_time_s": time.perf_counter() - t1, **base_meta}
        results[tag] = write_run(run, meta, {**config, "eval_init": tag}, preds, evals, ctx.targets, ctx.decimate,
                                 ts=ctx.ts)
        if diag is not None:                              # step 15: trailing keys (after 'splits')
            results[tag] = {**results[tag], **diag}
            run.write_metrics(results[tag])
        if run is not primary:
            for f in ("log.csv", "learned_constants.json", "model.pt"):
                shutil.copyfile(primary.file(f), run.file(f))
        pm = results[tag]["splits"]["test"][ctx.targets[0]] if "test" in results[tag]["splits"] else None
        if pm is not None:
            log(f"[{name}] test {ctx.targets[0]} pooled MSE {pm['pooled']['mse']:.2f}  L∞ max {pm['metrics']['linf']['max']:.2f}  "
                f"robust>20min max {pm['metrics']['linf_robust_after_burn_in']['max']:.2f}")
    done = {"primary": spec.primary_name, "folders": [spec.run_name(t) for t, _ in spec.eval_inits],
            "wall_s": time.perf_counter() - t_start, "train_time_s": train_time_total, "epochs_run": res.epochs_run}
    primary.file("done.json").write_text(json.dumps(done, indent=1) + "\n", encoding="utf-8")
    results["_done"] = done
    return results


def is_done(spec: RunSpec, runs_root: Path | str = RUNS_DIR) -> bool:
    """True when the primary folder of ``spec`` holds ``done.json`` (all evaluation folders written) that does not
    record a failed run (``logging.run_complete``)."""
    return run_complete(Path(runs_root) / spec.primary_name)


def _nonfinite_note(res: FitResult) -> str:
    """Log suffix naming the skipped non-finite training steps (empty when there were none)."""
    return f"; {res.n_nonfinite_loss} non-finite loss step(s) skipped" if res.n_nonfinite_loss else ""


def fit_or_fail(primary: RunDir, spec: RunSpec, t_start: float, phase: str, log: Callable[[str], Any],
                *args: Any, **kwargs: Any) -> FitResult:
    """``loop.fit`` that, when the trainer aborts on consecutive non-finite losses (``NonFiniteLossError``), writes
    ``done.json`` with ``status: failed`` into the primary folder (``is_done`` False) and re-raises."""
    try:
        return fit(*args, **kwargs)
    except NonFiniteLossError as exc:
        done = {"primary": spec.primary_name, "status": "failed", "phase": phase, "error": str(exc),
                "epoch": exc.epoch, "batch": exc.batch, "n_consecutive_nonfinite": exc.consecutive,
                "n_nonfinite_loss": exc.total, "wall_s": time.perf_counter() - t_start}
        primary.file("done.json").write_text(json.dumps(done, indent=1) + "\n", encoding="utf-8")
        log(f"[{spec.primary_name}] FAILED ({phase}): {exc}")
        raise


# ----------------------------------------------------------------------------------------------
# step 3: batched prediction, restart probe, stage-2 fine-tunes on a frozen base (drift state, S2 observer)
# ----------------------------------------------------------------------------------------------
def sensor_signal(y: np.ndarray, slew_k: float = 1.0, row: int = 1) -> np.ndarray:
    """Measured sensor signal for the S2 observer [T] (degC): target column ``row`` (stator winding), slew-limited
    ``slew_k`` K/step (the C-contract de-glitch)."""
    return slew_limit(np.asarray(y[:, row], dtype=np.float64), slew_k)


def sensor_batch(inputs: Mapping[int, ProfileInputs], ids: Sequence[int], T: int, row: int, slew_k: float) -> Tensor:
    """Step 18 S3: the measured sensor of the lanes ``ids`` as one padded [B, T] float32 tensor (slew-limited as in
    ``predict_batch``; a lane is padded with its last value, the padded steps hold the scan state anyway)."""
    sens = np.zeros((len(ids), T), dtype=np.float32)
    for i, pid in enumerate(ids):
        sg = sensor_signal(inputs[int(pid)].y, slew_k, row)
        sens[i, :len(sg)], sens[i, len(sg):] = sg, sg[-1]
    return torch.from_numpy(sens)


@torch.no_grad()
def predict_batch(model: nn.Module, inputs: Sequence[ProfileInputs], init: str = "cold", slew_k: float = 1.0,
                  return_aux: bool = False):
    """Full-profile predictions of several profiles in one padded batch: list of [T_p, 4] numpy float64 (degC).

    Observer models get the slew-limited measured stator winding as ``sensor``; every lane is independent (masked
    steps hold), so the result equals one call per profile up to float32 rounding."""
    ids = [inp.pid for inp in inputs]
    d = {inp.pid: inp for inp in inputs}
    b = pack(d, ids)
    kw = {}
    if isinstance(model, SFAN) and (model.cfg.observer or model.cfg.innovation_on):   # S2 observer / step-18 S3
        row = model.innovation_row if model.cfg.innovation_on else model.sensor_row
        sens = np.zeros(b.mask.shape, dtype=np.float32)
        for i, inp in enumerate(inputs):
            s = sensor_signal(inp.y, slew_k, row)
            sens[i, :len(s)], sens[i, len(s):] = s, s[-1]
        kw["sensor"] = torch.from_numpy(sens)
    out = model.forward_profiles(b.phi, b.coolant, b.ambient, b.mask, init=init, y0=b.y0, return_aux=return_aux, **kw)
    preds = [out.y[i, :n].double().numpy() for i, n in enumerate(b.lengths.tolist())]
    return (preds, out, b) if return_aux else preds


@torch.no_grad()
def running_start_state(model: SFAN, phi0: Tensor, coolant0: Tensor, ambient0: Tensor, y0: Tensor,
                        steady_corrections: bool = False, iters: int = 300, damping: float = 0.5,
                        tol_k: float = 1e-5) -> SFANState:
    """Initial state of the **running-start** oracle rule (step 9a decision (b); evaluation only, no
    retraining, implemented as a state override passed to ``SFAN.forward_profiles(init=<SFANState>)``).

    The 'oracle-lsq' rule of ``SFAN.init_state`` starts the loss states and the correction low-pass at 0 -- a motor
    at rest with no history -- which is the wrong assumption for a session that was running before t = 0 (fold C's
    53: 593 rpm / 98 A at t = 0, rotor +32 K); the step-9a audit shows the fold-C lsq worst case is the resulting
    1-5 min start transient (56 of the 69 sessions start at standstill, where other histories apply). Running start
    = the steady state of the t = 0 operating point:

        s_k,j = P_j(0)  for every pole k             (Hammerstein loss states; P(0) = channels(phi_0))
        b     = T_b(0) 1 + Pi^T (Pi Pi^T + lambda I)^-1 (y0 - R P(0) - c_pts - T_b(0))      (the lsq fit of all four
                                                                                            measured temperatures)
        cbar  = 0 (as every other rule; ``steady_corrections=False``, the declared rule), or the correction input of
                the t = 0 state (``True``: the low-pass at its steady value, c_pts = its pm/sw/st/sy rows). The boundary
                tokens depend on b, so b solves the fixed point b = fit(c(b)); the plain iteration oscillates (Pi Pi^T is
                ill-conditioned, cond ~ 10^3), so it is damped: b <- b + ``damping`` (fit(c(b)) - b) until max |db| <
                ``tol_k`` or ``iters`` steps (converges in 40-60 steps on the fold-C/A'/B' starts, 1e-6 K)

    Pending inputs stay empty (the first step injects u_0, keeping s steady under a constant operating point).
    Hammerstein models without drift / observer only."""
    cfg = model.cfg
    if not cfg.hammerstein or cfg.drift or cfg.observer:
        raise ValueError("running start is defined for Hammerstein SFAN models without drift state / observer")
    B = coolant0.shape[0]
    P0 = model.channels(phi0)                                                  # [B, J]
    s = P0[:, None, :].expand(B, cfg.K, cfg.J).clone()
    tb0 = model.dyn.boundary(coolant0, ambient0)
    Pi = model.dyn.pi()
    gram = Pi @ Pi.T + cfg.oracle_ridge * torch.eye(Pi.shape[0], dtype=Pi.dtype, device=Pi.device)
    base = y0 - torch.einsum("bkj,okj->bo", s, model.dyn.R)

    def fit(c_pts: Tensor) -> Tensor:
        w = torch.linalg.solve(gram, (base - c_pts - tb0[:, None]).T)
        return tb0[:, None] + (Pi.T @ w).T

    c = torch.zeros(B, cfg.n_corr, dtype=y0.dtype, device=y0.device) if cfg.corrections else None
    b = fit(torch.zeros_like(y0))
    if steady_corrections and cfg.corrections:
        for _ in range(max(1, iters)):
            rho, mu = model.net.head_outputs(phi0, model.dyn.tokens(s, b, coolant0))
            c = model.dyn.correction_inputs(rho, mu)
            step = fit(c[:, model.dyn.point_rows]) - b
            b = b + damping * step
            if float(step.abs().max()) * damping < tol_k:
                break
        rho, mu = model.net.head_outputs(phi0, model.dyn.tokens(s, b, coolant0))
        c = model.dyn.correction_inputs(rho, mu)                     # the low-pass state consistent with the final b
    return SFANState(s, b, c)


@torch.no_grad()
def predict_running_start(model: SFAN, inputs: Sequence[ProfileInputs], steady_corrections: bool = False,
                          batch_size: int = 8) -> dict[int, np.ndarray]:
    """{pid: [T, 4] degC} under the running-start rule (``running_start_state``), lanes of ``batch_size``."""
    d = {inp.pid: inp for inp in inputs}
    out: dict[int, np.ndarray] = {}
    for ids in make_lanes({p: i.length for p, i in d.items()}, batch_size):
        b = pack(d, ids)
        st = running_start_state(model, b.phi[:, 0], b.coolant[:, 0], b.ambient[:, 0], b.y0, steady_corrections)
        o = model.forward_profiles(b.phi, b.coolant, b.ambient, b.mask, init=st)
        for i, n in enumerate(b.lengths.tolist()):
            out[int(ids[i])] = o.y[i, :n].double().numpy()
    return out


def recovery_time_s(err: np.ndarray, thr: float, ts: float = TS_S) -> float:
    """First time after which |err| stays below ``thr`` for the rest of the signal (s); 0 if always below, inf if
    the last sample is above."""
    above = np.flatnonzero(np.abs(np.asarray(err)) >= thr)
    if above.size == 0:
        return 0.0
    if above[-1] == len(err) - 1:
        return float("inf")
    return float((above[-1] + 1) * ts)


def robust_error(y: np.ndarray, yhat: np.ndarray) -> np.ndarray:
    """yhat - med5(y) with spike steps set to 0 (the metric of ``linf_robust``)."""
    from thermal.eval.metrics import compute_spike_mask, median5

    e = np.asarray(yhat, dtype=np.float64) - median5(y)
    e[compute_spike_mask(y)] = 0.0
    return e


@torch.no_grad()
def restart_probe(model: nn.Module, inp: ProfileInputs, t0s_s: Sequence[float], slew_k: float = 1.0,
                  burn_in_s: float = BURN_IN_S) -> list[dict[str, Any]]:
    """Cold re-start of the model at t0 inside a held-out profile (a synthetic warm start: rotor hot, model state at
    T_b(t0)); per t0 the pm robust L-inf after the burn-in and the recovery times to 5 / 2.5 K (robust error)."""
    out = []
    for t0 in t0s_s:
        i0 = int(round(t0 / TS_S))
        if i0 >= inp.length - int(burn_in_s / TS_S):
            continue
        sub = ProfileInputs(inp.pid, inp.phi[i0:], inp.temps[i0:], inp.y[i0:])
        yh = predict_batch(model, [sub], "cold", slew_k)[0][:, 0]
        y = sub.y[:, 0].astype(np.float64)
        e = robust_error(y, yh)
        nb = int(round(burn_in_s / TS_S))
        out.append({"pid": inp.pid, "t0_s": float(t0), "start_offset_k": float(y[0] - sub.temps[0, 0]),
                    "e0_k": float(yh[0] - y[0]), "linf_robust_after_burn_in": float(np.abs(e[nb:]).max()),
                    "linf_robust_first_burn_in": float(np.abs(e[:nb]).max()),
                    "recovery_5k_s": recovery_time_s(e, 5.0), "recovery_2p5k_s": recovery_time_s(e, 2.5)})
    return out


#: Stage-2 variants (frozen base + new parts): name -> kind and model overrides.
STAGE2_VARIANTS: dict[str, dict[str, Any]] = {
    "drift30": {"kind": "drift", "model": {"drift": True, "drift_tau_obs_min_s": 1800.0}},
    "drift10": {"kind": "drift", "model": {"drift": True, "drift_tau_obs_min_s": 600.0}},
    "drift5": {"kind": "drift", "model": {"drift": True, "drift_tau_obs_min_s": 300.0}},
    "drift10m": {"kind": "drift", "model": {"drift": True, "drift_tau_obs_min_s": 600.0, "drift_z_inputs": "phi_m"}},
    "drift5m": {"kind": "drift", "model": {"drift": True, "drift_tau_obs_min_s": 300.0, "drift_z_inputs": "phi_m"}},
    # init-uncertainty schedule (step-3 proposal): gain x q, q = 1 after a cold start decaying with 30 min, leak = q's
    "drift5u": {"kind": "drift", "model": {"drift": True, "drift_tau_obs_min_s": 300.0, "drift_gain_schedule": "init"}},
    "drift10u": {"kind": "drift", "model": {"drift": True, "drift_tau_obs_min_s": 600.0, "drift_gain_schedule": "init"}},
    "drift5um": {"kind": "drift", "model": {"drift": True, "drift_tau_obs_min_s": 300.0, "drift_gain_schedule": "init",
                                            "drift_z_inputs": "phi_m"}},
    # flux-proxy observability ablation (the specification step 3): the drift net does not see psi_q, psi_d
    "drift5u-nopsi": {"kind": "drift", "model": {"drift": True, "drift_tau_obs_min_s": 300.0, "drift_gain_schedule": "init",
                                                 "drift_masked_phi": ["psi_q", "psi_d"]}},
    "s2": {"kind": "observer", "model": {"observer": True, "observer_tau_min_s": 300.0}},
}


@dataclass
class Stage2Spec:
    """A stage-2 fine-tune: new parts (drift state or S2 observer) trained on a frozen, finished base run.

    Drift (§6 "-> drift state"): the base pm outputs are cached once (no augmentation) for every
    training profile under the oracle and cold init and for ``restarts`` cold re-starts at random t0 (synthetic warm
    starts); z is first fitted statically to pm (``pretrain_z_steps``), then z and kappa are trained end to end through
    the drift scan with the V1 loss (stator outputs = the frozen base). Observer (S2): windows of ``window_steps``
    from cold starts (t0 = 0) and from the base's oracle trajectory at a 30-min grid, a share ``unperturbed_frac`` as
    they are and the rest with the boundary states shifted by U(-perturb_k, perturb_k) (default 32 lanes: 11 cold,
    11 unperturbed, 10 shifted); the step loop runs over the window with the V1 loss. Early stopping on 71 (cold) as
    in step 2b; evaluation and run folders as ``run_sfan`` (variant ``<base variant>-<name>``).
    """

    base_run: str
    name: str = "drift10"
    suffix: str = ""                                    # appended to the run variant (recipe variants of one name)
    kind: str = ""
    model: dict[str, Any] = field(default_factory=dict)
    epochs: int = 150
    min_epochs: int = 50
    patience: int = 20
    eval_every: int = 5
    lr: float = 3e-3
    min_lr: float = 1e-4
    weight_decay: float = 1e-4
    ema_decay: float = 0.99
    batch_size: int = 16
    restarts: int = 2
    pretrain_z_steps: int = 2000
    window_steps: int = 3600
    window_lanes: int = 32
    perturb_k: float = 20.0
    unperturbed_frac: float = 1.0 / 3.0                 # observer: share of trajectory windows without state shift
    threads: int = 2
    loss: str = "configs/loss/v1.yaml"
    train_ids: tuple[int, ...] | None = None
    eval_ids: tuple[int, ...] | None = None
    truncate: int | None = None

    def __post_init__(self) -> None:
        v = STAGE2_VARIANTS.get(self.name, {})
        if not self.kind:
            self.kind = v.get("kind", "drift")
        self.model = {**v.get("model", {}), **self.model}
        if self.kind not in ("drift", "observer"):
            raise ValueError(f"unknown stage-2 kind {self.kind!r}")

    def as_dict(self) -> dict[str, Any]:
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in
                ((k, getattr(self, k)) for k in self.__dataclass_fields__)}


def _load_base(run_dir: Path) -> tuple[SFAN, dict[str, Any], dict[str, Any]]:
    """(model, base spec dict, base model config dict) of a finished run folder."""
    import yaml

    ck = torch.load(run_dir / "model.pt", weights_only=False)
    if ck["arch"] != "sfan":
        raise ValueError("stage 2 needs an SFAN base")
    base = SFAN(SFANConfig.from_dict(ck["config"]))
    base.load_state_dict(ck["state_dict"])
    # step 15: the stored state layout tag (model.pt, learned_constants.json; absent before step 15) must match
    check_state_layout(base, ck.get("state_layout"), f" in {run_dir / 'model.pt'}")
    if (run_dir / "learned_constants.json").exists():
        check_state_layout(base, read_constants(run_dir / "learned_constants.json").get("state_layout"),
                           f" in {run_dir / 'learned_constants.json'}")
    spec = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))["spec"]
    return base.eval(), spec, ck["config"]


def _pad_items(items: Sequence[Mapping[str, np.ndarray]], keys: Sequence[str]) -> dict[str, Any]:
    """Right-pad per-item arrays (time first) into [B, T, ...] tensors (+ mask); pads repeat the last value
    (phi pads with 0)."""
    lens = np.array([np.asarray(it[keys[0]]).shape[0] for it in items])
    T = int(lens.max())
    out: dict[str, Any] = {}
    for k in keys:
        a0 = np.asarray(items[0][k])
        buf = np.zeros((len(items), T) + a0.shape[1:], dtype=np.float32)
        for i, it in enumerate(items):
            a = np.asarray(it[k], dtype=np.float32)
            buf[i, :len(a)] = a
            if k != "phi":
                buf[i, len(a):] = a[-1]
        out[k] = torch.from_numpy(buf)
    out["mask"] = torch.from_numpy(np.arange(T)[None, :] < lens[:, None])
    return out


def run_stage2(spec2: Stage2Spec, runs_root: Path | str = RUNS_DIR, data: FoldData | None = None,
               log=print) -> dict[str, Any]:
    """Train the stage-2 parts of ``spec2`` on its frozen base and write the run folders (see ``Stage2Spec``)."""
    t_start = time.perf_counter()
    torch.set_num_threads(spec2.threads)
    runs_root = Path(runs_root)
    base, bspec, bcfg = _load_base(runs_root / spec2.base_run)
    spec = RunSpec.from_variant(
        f"{bspec['variant']}-{spec2.name}{spec2.suffix}", model_yaml=bspec.get("model_yaml"),
        model={**(bspec.get("model") or {}), **spec2.model}, fold=bspec["fold"], seed=int(bspec["seed"]),
        epochs=spec2.epochs, min_epochs=spec2.min_epochs, patience=spec2.patience, eval_every=spec2.eval_every,
        lr_net=spec2.lr, min_lr=spec2.min_lr, weight_decay=spec2.weight_decay, ema_decay=spec2.ema_decay,
        batch_size=spec2.batch_size, deglitch=bspec["deglitch"], deglitch_max_step_k=bspec["deglitch_max_step_k"],
        sensor_slew_k=bspec.get("sensor_slew_k", 1.0), threads=spec2.threads, loss=spec2.loss,
        train_ids=spec2.train_ids, eval_ids=spec2.eval_ids, truncate=spec2.truncate, warmup_epochs=2)
    data = data or load_fold_data(spec.fold, spec.dg)
    stats = physical_scaling_stats()
    cfg2 = SFANConfig.from_dict({**bcfg, **spec2.model})
    extra, scale = tuple(cfg2.extra_phi_names), float(cfg2.sensor_scale_c)

    def prepare(raw: np.ndarray, pid: int) -> ProfileInputs:
        return prepare_with_sensors(raw, pid, stats, extra, scale, spec.sensor_slew_k)

    train_ids = tuple(spec.train_ids) if spec.train_ids is not None else tuple(data.fold.train)
    clean_train = {p: prepare(_truncate(data.raw[p], spec.truncate), p) for p in train_ids}
    evals = eval_profiles_for(spec, data)
    eval_inputs = {p.pid: prepare(_truncate(data.raw[p.pid], spec.truncate), p.pid) for p in evals}
    val_ids = [p for p in data.fold.val if p in eval_inputs]
    val_profiles = [profile_arrays(eval_inputs[p]) for p in val_ids]

    seed_everything(spec.seed)
    torch.manual_seed(spec.seed)
    model = SFAN(cfg2)
    missing, unexpected = model.load_state_dict(base.state_dict(), strict=False)
    new_prefix = ("drift_net.", "obs.")
    if unexpected or any(not k.startswith(new_prefix) for k in missing):
        raise RuntimeError(f"base / stage-2 mismatch: missing {missing}, unexpected {unexpected}")
    n_params = int(model.param_counts()["total"])           # before freezing (counts only trainable parameters)
    for n, p in model.named_parameters():
        p.requires_grad_(n.startswith(new_prefix))
    loss_fn, loss_cfg = build_loss(spec)
    rng = np.random.default_rng([spec.seed, 7])
    info: dict[str, Any] = {"base_run": spec2.base_run, "kind": spec2.kind, "stage2": spec2.as_dict()}

    if spec2.kind == "drift":
        items = []
        with torch.no_grad():
            for p, inp in clean_train.items():
                scen = [("oracle-lsq", 0), ("cold", 0)]
                T = inp.length
                for _ in range(spec2.restarts):
                    if T > 4 * int(BURN_IN_S / TS_S):
                        scen.append(("cold", int(rng.integers(int(0.1 * T), int(0.7 * T)))))
                for si, (init, i0) in enumerate(scen):
                    sub = ProfileInputs(p, inp.phi[i0:], inp.temps[i0:], inp.y[i0:])
                    yb = predict_batch(base, [sub], init)[0]
                    items.append({"phi": sub.phi, "coolant": sub.temps[:, 0], "m": yb[:, 0], "y_base": yb,
                                  "y": sub.y, "id": p * 10 + si, "scenario": init if i0 == 0 else "restart"})
        info["n_items"] = len(items)
        # stage 2a: static fit of the pseudo-measurement to pm (oracle items, every 4th sample)
        dn = model.drift_net
        if spec2.pretrain_z_steps > 0:
            # plan form z(phi): oracle items (each profile once); residual form z(phi, m): every scenario, so z learns
            # to follow pm also where the base estimate m is wrong (cold starts, restarts)
            rows = [it for it in items if it["scenario"] == "oracle-lsq" or cfg2.drift_z_inputs == "phi_m"]
            X = torch.from_numpy(np.concatenate([it["phi"][::4] for it in rows]))
            TC = torch.from_numpy(np.concatenate([it["coolant"][::4] for it in rows]).astype(np.float32))
            M = torch.from_numpy(np.concatenate([it["m"][::4] for it in rows]).astype(np.float32))
            Y = torch.from_numpy(np.concatenate([it["y"][::4, 0] for it in rows]).astype(np.float32))
            opt = torch.optim.Adam(list(dn.fc.parameters()) + list(dn.out.parameters()), lr=3e-3)
            gen = torch.Generator().manual_seed(spec.seed)
            for it_ in range(spec2.pretrain_z_steps):
                idx = torch.randint(0, X.shape[0], (4096,), generator=gen)
                z, _ = dn(X[idx], TC[idx], M[idx])
                lz = (z - Y[idx]).square().mean()
                opt.zero_grad()
                lz.backward()
                opt.step()
            with torch.no_grad():
                z, _ = dn(X, TC, M)
                info["pretrain_z_rmse_k"] = float((z - Y).square().mean().sqrt())
            log(f"[stage2 drift] static z fit: train RMSE {info['pretrain_z_rmse_k']:.2f} K on {X.shape[0]} rows")
        lengths = {i: len(it["m"]) for i, it in enumerate(items)}

        def batches(epoch: int):
            loss_fn.set_epoch(epoch)
            loss_fn.train()
            for ids in make_lanes(lengths, spec.batch_size, shuffle=True, seed=spec.seed * 100_003 + epoch):
                b = _pad_items([items[i] for i in ids], ("phi", "coolant", "m", "y_base", "y"))
                b["ids"] = torch.tensor([items[i]["id"] for i in ids])
                yield b

        def step(wr: Trainable, b: dict, carry: Any):
            e = wr.core.drift_correction(b["phi"], b["coolant"], b["m"], b["mask"])[0]
            yhat = torch.cat([(b["m"] + e)[..., None], b["y_base"][..., 1:]], dim=-1)
            loss, _ = loss_fn(yhat, b["y"], b["mask"], profile_ids=b["ids"])
            return loss, carry          # non-finite: skipped / counted / aborted by the trainer (train.loop)
    else:
        # oracle trajectory states of the base on a grid of window starts (segment chaining is exact)
        W = spec2.window_steps
        grid: list[tuple[int, int, Any]] = []
        with torch.no_grad():
            for p, inp in clean_train.items():
                st = None
                for i0 in range(0, inp.length - W, W):
                    if st is not None:
                        grid.append((p, i0, st))
                    sub = ProfileInputs(p, inp.phi[i0:i0 + W], inp.temps[i0:i0 + W], inp.y[i0:i0 + W])
                    b = pack({p: sub}, [p])
                    st = base.forward_profiles(b.phi, b.coolant, b.ambient, None, init=st if st is not None else
                                               "oracle-lsq", y0=b.y0).final_state
        info["n_window_starts"] = len(grid)
        sensors = {p: sensor_signal(inp.y, spec.sensor_slew_k, model.sensor_row) for p, inp in clean_train.items()}

        def window(p: int, i0: int) -> dict[str, np.ndarray]:
            inp = clean_train[p]
            sl = slice(i0, i0 + W)
            return {"phi": inp.phi[sl], "coolant": inp.temps[sl, 0], "ambient": inp.temps[sl, 1], "y": inp.y[sl],
                    "sensor": sensors[p][sl]}

        def batches(epoch: int):
            loss_fn.set_epoch(epoch)
            loss_fn.train()
            r = np.random.default_rng([spec.seed, epoch, 11])
            n_cold = int(round((1.0 - spec2.unperturbed_frac) * spec2.window_lanes / 2))
            pids = list(clean_train)
            cold_p = [pids[i] for i in r.choice(len(pids), size=min(n_cold, len(pids)), replace=False)]
            pert = [grid[i] for i in r.choice(len(grid), size=spec2.window_lanes - len(cold_p), replace=False)]
            n_zero = int(round(spec2.unperturbed_frac * spec2.window_lanes))
            items = [window(p, 0) for p in cold_p] + [window(p, i0) for p, i0, _ in pert]
            b = _pad_items(items, ("phi", "coolant", "ambient", "y", "sensor"))
            with torch.no_grad():
                cold = model.init_state(b["phi"][:len(cold_p), 0], b["coolant"][:len(cold_p), 0],
                                        b["ambient"][:len(cold_p), 0], "cold")
                cold = model.fill_pending(cold, b["phi"][:len(cold_p), 0], b["coolant"][:len(cold_p), 0],
                                          b["ambient"][:len(cold_p), 0])
                sts = [st for _, _, st in pert]
                delta = torch.from_numpy(r.uniform(-spec2.perturb_k, spec2.perturb_k, len(sts)).astype(np.float32))
                delta[:n_zero] = 0.0                                    # unperturbed trajectory windows
                stacked = {f: torch.cat([getattr(cold, f)] + [getattr(s, f) for s in sts], 0)
                           for f in ("s", "b", "c", "u_prev", "c_prev")}
                stacked["b"][len(cold_p):] += delta[:, None]
                stacked["u_prev"][len(cold_p):, -1] += delta          # pending T_b consistent with the shift
            b["init"] = SFANState(**stacked)
            b["ids"] = torch.tensor([p * 10 for p in cold_p] + [p * 10 + 1 for p, _, _ in pert])
            yield b

        def step(wr: Trainable, b: dict, carry: Any):
            out = wr.core.forward_profiles(b["phi"], b["coolant"], b["ambient"], b["mask"], init=b["init"],
                                           sensor=b["sensor"])
            loss, _ = loss_fn(out.y, b["y"], b["mask"], profile_ids=b["ids"])
            return loss, carry          # non-finite: skipped / counted / aborted by the trainer (train.loop)

    def predict_val(wr: Trainable, prof: ProfileArrays) -> np.ndarray:
        inp = ProfileInputs(prof.pid, prof.x, np.stack([prof.extra["coolant"], prof.extra["ambient"]], 1),
                            prof.y.astype(np.float32))
        return predict_batch(wr.core, [inp], "cold", spec.sensor_slew_k)[0]

    wrapper = Trainable(model, spec.lr_net, spec.lr_dyn, spec.weight_decay)
    primary = RunDir(spec.primary_name, runs_root)
    if primary.file("done.json").exists():
        primary.file("done.json").unlink()
    tcfg = train_config(spec)
    n_new = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"[{spec.primary_name}] stage 2 ({spec2.kind}) on {spec2.base_run}: {n_new} new params, total {n_params}")
    res: FitResult = fit_or_fail(primary, spec, t_start, "stage2", log, wrapper, batches, step, predict_val,
                                 val_profiles, tcfg, run=primary)
    log(f"[{spec.primary_name}] best epoch {res.best_epoch} score {res.best_score:.3f} after {res.epochs_run} epochs "
        f"({res.train_time_s:.0f} s)" + _nonfinite_note(res))
    model.eval()
    model.load_state_dict(base.state_dict(), strict=False)     # exact base weights (the EMA rounds frozen ones)
    for p in model.parameters():
        p.requires_grad_(True)
    return _finish_run(model, spec, evals, eval_inputs, primary, res, stats, runs_root, log, t_start,
                       extra_meta={"stage2": info, "n_params_new": n_new, "base_train_time_s": _base_train_time(
                           runs_root / spec2.base_run)}, loss_cfg=loss_cfg)


def _base_train_time(run_dir: Path) -> float | None:
    try:
        return float(json.loads((run_dir / "metrics.json").read_text())["train_time_s"])
    except Exception:  # pragma: no cover
        return None


def _finish_run(model: SFAN, spec: RunSpec, evals: Sequence[EvalProfile], eval_inputs: Mapping[int, ProfileInputs],
                primary: RunDir, res: FitResult, stats: ScalingStats, runs_root: Path, log, t_start: float,
                extra_meta: Mapping[str, Any], loss_cfg: LossConfig) -> dict[str, Any]:
    """Learned constants, model.pt and the evaluation folders of a stage-2 run (batched prediction)."""
    tau_obs = observed_tau_range(model, [eval_inputs[p.pid] for p in evals if p.split == "test"] or
                                 list(eval_inputs.values()))
    consts = learned_constants(model, stats, tau_obs)
    torch.save({"state_dict": model.state_dict(), "arch": "sfan", "config": model.cfg.to_dict(),
                "state_layout": state_layout_tag(model)}, primary.file("model.pt"))   # step 15: checked at load
    write_constants(primary.file("learned_constants.json"), consts)
    tcfg = train_config(spec)
    base_meta = {
        "model": spec.arch, "variant": spec.variant, "fold": spec.fold, "seed": spec.seed,
        "init_train": "stage2", "burn_in_mask": False, "warm_start": "stage2", "deglitch": spec.dg.as_dict(),
        "scaling": "physical limits (features.PHYSICAL_LIMITS)", "loss": loss_cfg.name, "loss_version": loss_cfg.version,
        "n_params": int(model.param_counts()["total"]), "param_counts": model.param_counts(),
        "n_state": int(model.n_state), "train_time_s": res.train_time_s, "best_epoch": res.best_epoch,
        "best_val_score": res.best_score, "epochs_run": res.epochs_run, "stopped_early": res.stopped_early,
        "weights": "best validation epoch (EMA)", "primary_run": spec.primary_name, **extra_meta,
    }
    config = {"spec": spec.as_dict(), "model_config": model.cfg.to_dict(), "loss": loss_cfg.to_dict(),
              "train": config_dict(tcfg), "fold": spec.fold, "seed": spec.seed, "deglitch": spec.dg.as_dict(),
              "command": " ".join(sys.argv), "stage2": extra_meta.get("stage2")}
    results: dict[str, Any] = {}
    for tag, init_arg in spec.eval_inits:
        t1 = time.perf_counter()
        pl = predict_batch(model, [eval_inputs[p.pid] for p in evals], init_arg, spec.sensor_slew_k)
        preds = {p.pid: y for p, y in zip(evals, pl)}
        name = spec.run_name(tag)
        run = primary if name == primary.name else RunDir(name, runs_root)
        meta = {"run_name": name, "group": name.rsplit("__s", 1)[0], "init": tag, "init_arg": init_arg,
                "oracle_rule": init_arg.split("-", 1)[1] if init_arg.startswith("oracle-") else None,
                "predict_time_s": time.perf_counter() - t1, **base_meta}
        results[tag] = write_run(run, meta, {**config, "eval_init": tag}, preds, evals, TARGET_COLUMNS, None)
        if run is not primary:
            for f in ("log.csv", "learned_constants.json", "model.pt"):
                shutil.copyfile(primary.file(f), run.file(f))
        pm = results[tag]["splits"]["test"]["pm"] if "test" in results[tag]["splits"] else None
        if pm is not None:
            log(f"[{name}] test pm pooled MSE {pm['pooled']['mse']:.2f}  L∞ max {pm['metrics']['linf']['max']:.2f}  "
                f"robust>20min max {pm['metrics']['linf_robust_after_burn_in']['max']:.2f}")
    done = {"primary": spec.primary_name, "folders": [spec.run_name(t) for t, _ in spec.eval_inits],
            "wall_s": time.perf_counter() - t_start, "train_time_s": res.train_time_s, "epochs_run": res.epochs_run}
    primary.file("done.json").write_text(json.dumps(done, indent=1) + "\n", encoding="utf-8")
    results["_done"] = done
    return results


# ----------------------------------------------------------------------------------------------
# step 5b: cross-validation fold models of version Q (§19, §23)
# ----------------------------------------------------------------------------------------------
#: Validation substitute when the fold's val profile lies in the held-out CV group. Fold C: 71 is in group 1 -> 63,
#: the nearest near-coolant profile outside group 1 by duration / pm max / mean speed / mean current / mean coolant
#: (2.3 h, pm max 71.6 degC, pm(0) - T_c(0) = -0.5 K; 71: 2.0 h, 77.5 degC, -2.0 K). 72 is closer on load but starts
#: 6.4 K above coolant (warm class), so the cold-init validation score would measure a different start class.
CV_VAL_SUBSTITUTE: dict[str, dict[int, int]] = {"C": {71: 63}}

#: Step 5b registry: CV fold models of the deployed default (sfan_v3d, V1, 800 epochs) -- one per CV group of fold C.
VARIANTS.update({f"v3d-cv{g}": {"model_yaml": "configs/model/sfan_v3d.yaml", "epochs": 800,
                                "loss": "configs/loss/v1.yaml", "cv_group": g} for g in range(5)})


def cv_groups_of(fold_name: str) -> list[list[int]]:
    """The 5 hour-balanced CV groups of a fold's non-test pool (``data/processed/splits.json``)."""
    from thermal.data.load import load_config, resolve
    from thermal.data.splits import load_splits

    proc = resolve(load_config()["paths"]["processed_dir"])
    return load_splits(proc / "splits.json")[1][fold_name]


def cv_val_of(fold, group: Sequence[int], cv_val: int | None = None) -> int:
    """Validation (early-stopping) profile of a CV fold model: ``cv_val``, else the fold's val profile, else its
    registered substitute when the val profile is in the held-out group."""
    if cv_val is not None:
        if cv_val in group:
            raise ValueError(f"cv_val {cv_val} lies in the held-out group")
        return int(cv_val)
    v = int(fold.val[0])
    if v in group:
        v = CV_VAL_SUBSTITUTE[fold.name][v]
    return v


def cv_fold_data(data: FoldData, g: int, cv_val: int | None = None) -> FoldData:
    """FoldData of the CV fold model for group ``g``: train = pool - group - val, val = (``cv_val_of``), evaluated
    profiles = test (headline split, for CV+), val and the held-out group as split ``'cal'`` (out-of-fold scores)."""
    from types import SimpleNamespace

    from thermal.data.load import load_config, load_profiles
    from thermal.data.splits import Fold
    from thermal.eval.evaluate import eval_profiles

    group = tuple(sorted(int(p) for p in cv_groups_of(data.fold.name)[g]))
    val = cv_val_of(data.fold, group, cv_val)
    pool = set(data.fold.pool)
    if not set(group) <= pool:
        raise ValueError(f"CV group {g} is not inside the pool of fold {data.fold.name}")
    train = tuple(sorted(pool - set(group) - {val}))
    fold = Fold(data.fold.name, train, (val,), (), tuple(data.fold.test))
    roles = SimpleNamespace(test=tuple(data.fold.test), val=(val,), cal=group)
    thr = float(load_config().get("metrics", {}).get("start_class_threshold_k", 5.0))
    evals = eval_profiles(roles, load_profiles(), data.peaks, ("test", "val", "cal"), threshold_k=thr)
    extra = {**data.extra, "cv_group": int(g), "cv_val": int(val), "cv_members": list(group), "n_train": len(train)}
    return FoldData(fold, data.raw, data.stats, data.peaks, evals, data.deglitch, extra)


# ----------------------------------------------------------------------------------------------
# step 5b: the version-Q margin head on a frozen base (V3 pinball tau 0.95; detached margin path)
# ----------------------------------------------------------------------------------------------
#: Stage-2 margin heads: name -> upper-head loss. ``q95`` = V3 (pinball tau 0.95 on y+ = stopgrad(y_pm) +
#: margin); ``v2asym`` = V2's asymmetric under-prediction term on the upper head only (squared, rho 4; ablation).
MARGIN_HEADS: dict[str, dict[str, Any]] = {
    "q95": {"loss": "pinball", "tau": 0.95},
    "v2asym": {"loss": "asym", "rho": 4.0, "asym_kind": "sq"},
}
#: Restart probe of step 3 (non-test synthetic warm starts): cold re-starts inside 58 / 71 at these t0.
RESTART_PIDS: tuple[int, ...] = (58, 71)
RESTART_T0_S: tuple[float, ...] = (1800.0, 3600.0, 5400.0, 7200.0)
#: Evaluation protocols of the upper bound: (tag, init argument).
UPPER_EVAL_INITS: tuple[tuple[str, str], ...] = (("oracle", "oracle-lsq"), ("cold", "cold"), ("oracle-pm", "oracle-pm"))


@dataclass
class MarginSpec:
    """A stage-2 margin head: the margin row of the detached margin path (``SFANConfig.margin_detach``) trained on a
    frozen, finished SFAN run with an upper-head loss; every other parameter is the base's (y_pm bit-identical).

    Training data: the base's own training profiles under the ``scenarios`` init protocols (oracle: every valid step
    except label spikes; cold: also without the first ``burn_in_s`` -- the conformal score masks of the evaluation);
    the head reads cached stop-gradient features (``head.margin_inputs``) and the exact low-pass of the model. Adam,
    cosine lr ``lr`` -> ``min_lr`` over ``epochs``, lanes of ``batch_size`` (profile, scenario) items, no early
    stopping (11 parameters, a convex-like quantile fit; the run logs the training curve).
    """

    base_run: str
    name: str = "q95"
    loss: str = ""                                      # pinball | asym (filled from MARGIN_HEADS)
    tau: float = 0.95
    rho: float = 4.0
    asym_kind: str = "sq"
    scenarios: tuple[str, ...] = ("oracle-lsq", "cold")
    burn_in_s: float = BURN_IN_S
    exclude_spikes: bool = True
    epochs: int = 100
    batch_size: int = 16
    lr: float = 1e-2
    min_lr: float = 1e-4
    threads: int = 2

    def __post_init__(self) -> None:
        for k, val in MARGIN_HEADS.get(self.name, {}).items():      # registry values where not overridden
            if k == "loss":
                self.loss = self.loss or val
            elif getattr(self, k) == getattr(MarginSpec, k):
                setattr(self, k, val)
        self.loss = self.loss or "pinball"
        if self.loss not in ("pinball", "asym"):
            raise ValueError(f"unknown upper-head loss {self.loss!r}")
        self.scenarios = tuple(self.scenarios)

    @property
    def run_name(self) -> str:
        """``<arch>__<base variant>-<name>__<fold>__oracle__<dg>__s<seed>`` (one folder, every init protocol)."""
        parts = self.base_run.split("__")
        if len(parts) != 6:
            raise ValueError(f"unexpected base run name {self.base_run!r}")
        parts[1] = f"{parts[1]}-{self.name}"
        return "__".join(parts)

    def as_dict(self) -> dict[str, Any]:
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in
                ((k, getattr(self, k)) for k in self.__dataclass_fields__)}


def margin_detached_model(base: SFAN) -> SFAN:
    """Copy of a base SFAN in the detached margin layout (``margin_detach=True``), base weights loaded (the legacy
    margin row becomes ``out_mu``), eval mode."""
    if not base.cfg.margin_head:
        raise ValueError("the base has no margin head")
    m = SFAN(replace(base.cfg, margin_detach=True))
    m.load_state_dict(base.state_dict())
    return m.eval()


def margin_from_features(model: SFAN, feat: Tensor, mask: Tensor | None = None) -> Tensor:
    """margin [B, T] from cached margin features [B, T, H]: OnePole_tau_r(M_max sigmoid(margin row(feat))) with the
    model's own low-pass (delayed injection c_-1 = c_0, cbar_-1 = 0: the fresh-state convention of
    ``forward_profiles`` under the cold / oracle init) -- equals ``forward_profiles(...).margin``."""
    from thermal.models.scan import chunked_scan

    cfg = model.cfg
    c = cfg.margin_max_k * torch.sigmoid(model.net.head.margin_layer()(feat))       # [B, T, 1]
    c_in = SFAN._delay(c, None) if cfg.delayed_injection else c
    la = torch.full_like(c, model.dyn.log_a_r())
    return chunked_scan(la, c_in, c.new_zeros(c.shape[0], 1), mask, cfg.chunk, check=False)[..., 0]


@torch.no_grad()
def margin_items(model: SFAN, inputs: Sequence[ProfileInputs], init: str, burn_in_s: float = 0.0,
                 exclude_spikes: bool = True, batch_size: int = 8) -> list[dict[str, Any]]:
    """Cached stage-2 inputs per profile: margin features ``feat`` [T, H] (stop-gradient head features at the model's
    own tokens), ``yhat`` [T] (y_pm of the frozen base), ``y`` [T] (measured pm), ``w`` [T] (1 = step counts: the
    conformal ``score_mask`` with ``burn_in_s`` and label spikes removed)."""
    from thermal.eval.conformal import score_mask

    d = {inp.pid: inp for inp in inputs}
    out = []
    lengths = {p: inp.length for p, inp in d.items()}
    for ids in make_lanes(lengths, batch_size):
        b = pack(d, ids)
        o = model.forward_profiles(b.phi, b.coolant, b.ambient, b.mask, init=init, y0=b.y0, return_aux=True)
        B, T, F = b.phi.shape
        tok = o.aux["tokens"]
        feat = model.net.head.margin_inputs(b.phi.reshape(B * T, F), tok.reshape(B * T, tok.shape[-1])).reshape(B, T, -1)
        for i, n in enumerate(b.lengths.tolist()):
            y = d[ids[i]].y[:, 0].astype(np.float64)
            w = score_mask(y, TS_S, burn_in_s, exclude_spikes)
            out.append({"pid": int(ids[i]), "init": init, "feat": feat[i, :n].numpy(), "yhat": o.y[i, :n, 0].numpy(),
                        "y": y.astype(np.float32), "w": w.astype(np.float32)})
    return out


def margin_loss(spec: MarginSpec, y: Tensor, upper: Tensor, lmask: Tensor) -> Tensor:
    """Upper-head loss: per-profile mean pinball (V3) or squared asymmetric loss (V2 term) over the counted steps,
    then the mean over profiles."""
    from thermal.losses.asym import asymmetric_loss
    from thermal.losses.common import masked_mean, mean_over_profiles
    from thermal.losses.pinball import pinball_loss

    if spec.loss == "pinball":
        return pinball_loss(y, upper, lmask, spec.tau)
    per = masked_mean(asymmetric_loss(upper - y, spec.rho, spec.asym_kind), lmask)
    return mean_over_profiles(per, lmask)


def train_margin_head(model: SFAN, items: Sequence[Mapping[str, Any]], spec: MarginSpec, seed: int = 0,
                      log=print) -> list[dict[str, Any]]:
    """Fit the margin row of ``model`` (detached layout) on cached ``items`` (``margin_items``); in place. Returns the
    per-epoch history (loss, pooled coverage and mean margin over the counted steps)."""
    layer = model.net.head.margin_layer()
    for p in model.parameters():
        p.requires_grad_(False)
    for p in layer.parameters():
        p.requires_grad_(True)
    torch.manual_seed(seed)
    opt = torch.optim.Adam(layer.parameters(), lr=spec.lr)
    lengths = {i: len(it["y"]) for i, it in enumerate(items)}
    hist = []
    for epoch in range(spec.epochs):
        lr = spec.min_lr + 0.5 * (spec.lr - spec.min_lr) * (1.0 + math.cos(math.pi * epoch / max(1, spec.epochs)))
        for g in opt.param_groups:
            g["lr"] = lr
        tot = n_cov = n_all = 0.0
        msum = 0.0
        losses = []
        for ids in make_lanes(lengths, spec.batch_size, shuffle=True, seed=seed * 100_003 + epoch):
            b = _pad_items([items[i] for i in ids], ("feat", "yhat", "y", "w"))
            lmask = b["mask"] & (b["w"] > 0.5)
            margin = margin_from_features(model, b["feat"], b["mask"])
            upper = b["yhat"] + margin
            loss = margin_loss(spec, b["y"], upper, lmask)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
            with torch.no_grad():
                n_cov += float(((b["y"] <= upper) & lmask).sum())
                n_all += float(lmask.sum())
                msum += float(torch.where(lmask, margin, torch.zeros(())).sum())
            tot += 1
        hist.append({"epoch": epoch, "lr": lr, "loss": float(np.mean(losses)), "coverage": n_cov / max(n_all, 1.0),
                     "mean_margin_k": msum / max(n_all, 1.0)})
        if epoch % 20 == 0 or epoch == spec.epochs - 1:
            h = hist[-1]
            log(f"[margin {spec.name}] epoch {epoch}: loss {h['loss']:.4f} coverage {h['coverage']:.4f} "
                f"mean margin {h['mean_margin_k']:.2f} K")
    for p in model.parameters():
        p.requires_grad_(False)
    return hist


@torch.no_grad()
def upper_predictions(model: SFAN, inputs: Sequence[ProfileInputs], init: str, batch_size: int = 8
                      ) -> dict[int, dict[str, np.ndarray]]:
    """{pid: {y, yhat, margin, yplus}} (pm, degC / K, float64) of full profiles under ``init``."""
    d = {inp.pid: inp for inp in inputs}
    out: dict[int, dict[str, np.ndarray]] = {}
    for ids in make_lanes({p: inp.length for p, inp in d.items()}, batch_size):
        b = pack(d, ids)
        o = model.forward_profiles(b.phi, b.coolant, b.ambient, b.mask, init=init, y0=b.y0)
        up = o.upper()
        for i, n in enumerate(b.lengths.tolist()):
            out[int(ids[i])] = {"y": d[ids[i]].y[:n, 0].astype(np.float64), "yhat": o.y[i, :n, 0].double().numpy(),
                                "margin": o.margin[i, :n].double().numpy(), "yplus": up[i, :n].double().numpy()}
    return out


def base_spec_of(run_dir: Path) -> RunSpec:
    """RunSpec of a finished run folder (config.yaml 'spec'; fields of older runs default)."""
    import yaml

    sp = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))["spec"]
    names = set(RunSpec.__dataclass_fields__)
    return RunSpec(**{k: (tuple(v) if isinstance(v, list) and k in ("train_ids", "eval_ids") else v)
                      for k, v in sp.items() if k in names})


def run_margin_head(mspec: MarginSpec, runs_root: Path | str = RUNS_DIR, data: FoldData | None = None,
                    log=print) -> dict[str, Any]:
    """Train the margin head of ``mspec`` on its frozen base and write ``reports/runs/<mspec.run_name>/``:
    model.pt (detached layout), config.yaml, margin_train.json (history, checks, timing), upper_preds.npz
    (``<tag>/<split>/p<pid>/{y,yhat,margin,yplus}`` for every evaluated profile and init protocol, plus
    ``restart/p<pid>_t<t0>/...`` cold re-starts of the step-3 restart probe when 58 / 71 are held out) and done.json."""
    import yaml

    t0 = time.perf_counter()
    torch.set_num_threads(mspec.threads)
    runs_root = Path(runs_root)
    base_dir = runs_root / mspec.base_run
    base, _, _ = _load_base(base_dir)
    bspec = base_spec_of(base_dir)
    data = data or load_fold_data(bspec.fold, bspec.dg)
    if bspec.cv_group is not None:
        data = cv_fold_data(data, bspec.cv_group, bspec.cv_val)
    stats = physical_scaling_stats()
    extra, scale = tuple(base.cfg.extra_phi_names), float(base.cfg.sensor_scale_c)

    def prepare(pid: int) -> ProfileInputs:
        return prepare_with_sensors(_truncate(data.raw[pid], bspec.truncate), pid, stats, extra, scale,
                                    bspec.sensor_slew_k)

    train_ids = tuple(bspec.train_ids) if bspec.train_ids is not None else tuple(data.fold.train)
    train_inputs = [prepare(p) for p in train_ids]
    evals = eval_profiles_for(bspec, data)
    eval_inputs = {p.pid: prepare(p.pid) for p in evals}
    model = margin_detached_model(base)
    items = []
    for init in mspec.scenarios:
        burn = mspec.burn_in_s if init == "cold" else 0.0
        items += margin_items(model, train_inputs, init, burn, mspec.exclude_spikes)
    t_feat = time.perf_counter() - t0
    log(f"[{mspec.run_name}] {len(items)} training items ({len(train_ids)} profiles x {list(mspec.scenarios)}), "
        f"features {t_feat:.0f} s")
    hist = train_margin_head(model, items, mspec, seed=int(bspec.seed), log=log)
    t_train = time.perf_counter() - t0 - t_feat
    model.eval()

    # checks: y bit-identical to the base, cached margin == forward margin
    chk_inp = [eval_inputs[evals[0].pid]]
    checks: dict[str, Any] = {}
    with torch.no_grad():
        for tag, init in UPPER_EVAL_INITS[:2]:
            b = pack({chk_inp[0].pid: chk_inp[0]}, [chk_inp[0].pid])
            ob = base.forward_profiles(b.phi, b.coolant, b.ambient, None, init=init, y0=b.y0)
            oq = model.forward_profiles(b.phi, b.coolant, b.ambient, None, init=init, y0=b.y0)
            checks[f"y_bit_identical_{tag}"] = bool(torch.equal(ob.y, oq.y))
        it = items[0]
        fwd = upper_predictions(model, [next(x for x in train_inputs if x.pid == it["pid"])], it["init"])[it["pid"]]
        cached = margin_from_features(model, torch.from_numpy(it["feat"])[None])[0].double().numpy()
        checks["cached_vs_forward_margin_max_abs_k"] = float(np.abs(cached - fwd["margin"]).max())
    if not all(v for k, v in checks.items() if k.startswith("y_bit")):
        raise RuntimeError(f"margin training moved y_pm: {checks}")

    run = RunDir(mspec.run_name, runs_root)
    if run.file("done.json").exists():
        run.file("done.json").unlink()
    arrays: dict[str, np.ndarray] = {}
    split_of = {p.pid: p.split for p in evals}
    for tag, init in UPPER_EVAL_INITS:
        preds = upper_predictions(model, list(eval_inputs.values()), init)
        for pid, d in preds.items():
            for k, v in d.items():
                arrays[f"{tag}/{split_of[pid]}/p{pid:03d}/{k}"] = v
    n_restart = 0
    for pid in RESTART_PIDS:
        if pid not in eval_inputs:
            continue
        inp = eval_inputs[pid]
        for t0s in RESTART_T0_S:
            i0 = int(round(t0s / TS_S))
            if i0 >= inp.length - int(BURN_IN_S / TS_S):
                continue
            sub = ProfileInputs(pid, inp.phi[i0:], inp.temps[i0:], inp.y[i0:])
            d = upper_predictions(model, [sub], "cold")[pid]
            for k, v in d.items():
                arrays[f"restart/p{pid:03d}_t{int(t0s)}/{k}"] = v
            n_restart += 1
    np.savez_compressed(run.file("upper_preds.npz"), **arrays)
    torch.save({"state_dict": model.state_dict(), "arch": "sfan", "config": model.cfg.to_dict()}, run.file("model.pt"))
    meta = {"run_name": mspec.run_name, "base_run": mspec.base_run, "margin": mspec.as_dict(),
            "base_spec": bspec.as_dict(), "cv": {k: data.extra.get(k) for k in ("cv_group", "cv_val", "cv_members")},
            "train_ids": list(train_ids), "eval": {p.pid: p.split for p in evals}, "n_items": len(items),
            "n_restart": n_restart, "n_params_trained": sum(p.numel() for p in model.net.head.margin_layer().parameters()),
            "margin_row": {"weight": model.net.head.margin_layer().weight.detach().double().numpy().ravel().tolist(),
                           "bias": model.net.head.margin_layer().bias.detach().double().numpy().ravel().tolist()},
            "checks": checks, "history": hist, "features_time_s": t_feat, "train_time_s": t_train,
            "wall_s": time.perf_counter() - t0, "command": " ".join(sys.argv)}
    run.file("margin_train.json").write_text(json.dumps(_jsonable(meta), indent=1) + "\n", encoding="utf-8")
    run.file("config.yaml").write_text(yaml.safe_dump({"margin": mspec.as_dict(), "base_run": mspec.base_run,
                                                       "model_config": model.cfg.to_dict()}, sort_keys=False),
                                       encoding="utf-8")
    done = {"primary": mspec.run_name, "wall_s": time.perf_counter() - t0, "final": hist[-1] if hist else None}
    run.file("done.json").write_text(json.dumps(done, indent=1) + "\n", encoding="utf-8")
    log(f"[{mspec.run_name}] done in {done['wall_s']:.0f} s; checks {checks}")
    return meta


# ----------------------------------------------------------------------------------------------
# step 5b: version F -- what-if chaining of piecewise-constant load segments (§19)
# ----------------------------------------------------------------------------------------------
def whatif_chain(model: SFAN, state: SFANState, segments: Sequence[tuple[Tensor, Tensor, Tensor, int]],
                 correction: str = "frozen", refresh_steps: int | None = None) -> tuple[list[Any], SFANState]:
    """What-if forecast of a load scenario: chained closed-form holds of piecewise-constant segments.

    ``segments`` = [(phi [B, F], coolant [B], ambient [B], n_steps), ...] applied in order from ``state`` (the state
    after the present step t). Per segment the state is advanced with ``SFAN.hold_state`` (poles, loss channels and --
    for ``correction='frozen'`` -- the corrections re-evaluated once at the segment's input and its start state) and
    the outputs at the segment end are read with the same spine / correction / drift rules as ``forecast_hold``.
    Returns ([SFANStepOutput at the end of each segment], final state). The spine part is exact (equals the step
    roll-out of the same piecewise-constant inputs); the corrections are frozen per segment (the roll-out
    re-evaluates them every step; ``'none'`` / ``'current'`` as in ``forecast_hold``). ``refresh_steps`` = M splits
    every segment into closed-form sub-holds of <= M steps, so frozen corrections are re-evaluated every M steps
    (M = 1 reproduces the step roll-out; cost: ceil(N / M) evaluations per segment instead of 1).
    """
    outs, st = [], state
    for phi, tc, ta, n in segments:
        n, m = int(n), int(refresh_steps or n)
        while n > 0:
            k = min(m, n)
            st = model.hold_state(st, phi, tc, ta, k, correction)
            n -= k
        y_lin = model.dyn.spine(model.loss_states(st.s), st.b)
        outs.append(model._outputs(y_lin, st.c, st.e))
    return outs, st


def idle_phi(raw_row: np.ndarray, stats: ScalingStats, zero: Sequence[str] = ("u_d", "u_q", "i_d", "i_q",
                                                                               "motor_speed")) -> np.ndarray:
    """phi [F] of the operating point ``raw_row`` [12] with the ``zero`` columns set to 0 (default: standstill, no
    current -- the "idle" segment of a what-if scenario; coolant and ambient kept)."""
    r = np.array(raw_row, dtype=np.float64, copy=True)[None]
    for c in zero:
        r[0, _COL[c]] = 0.0
    return prepare_profile(r, 0, stats).phi[0]


def phi_current_scaled(raw_rows: np.ndarray, rho: np.ndarray, stats: ScalingStats) -> np.ndarray:
    """phi [B, F] of the operating points ``raw_rows`` [B, 12] with the currents i_d, i_q scaled by ``rho`` [B]
    (voltages, speed, coolant and ambient held: a counterfactual load; i_s^2, P_el, ... follow from the C-contract
    feature definitions)."""
    r = np.array(raw_rows, dtype=np.float64, copy=True)
    rho = np.asarray(rho, dtype=np.float64).reshape(-1)
    r[:, _COL["i_d"]] *= rho
    r[:, _COL["i_q"]] *= rho
    return prepare_profile(r, 0, stats).phi


@torch.no_grad()
def current_headroom(model: SFAN, state: SFANState, raw_rows: np.ndarray, coolant: Tensor, ambient: Tensor,
                     n_steps: int, t_lim: float, stats: ScalingStats, rho_max: float = 2.0, iters: int = 30,
                     correction: str = "frozen", grid: int = 9) -> dict[str, np.ndarray]:
    """Current-scaling headroom of the full model (step-5b alternative to the copper-channel closed form).

    rho* = the largest current scale rho in [0, rho_max] with y_hold(t+N | currents x rho held) <= T_lim, found by
    bisection (``iters`` steps) on the full closed-form hold forecast (every loss channel, the corrections -- frozen at
    the scaled input -- and the poles; the schedule reads speed and coolant only, so the poles do not move with rho).
    One ``forecast_hold`` call per candidate ("one evaluation per candidate load"). Counterfactual:
    the voltages are held at their present values. Returns per origin: rho, infeasible (even rho = 0 exceeds T_lim),
    capped (rho_max still below T_lim), y at rho = 1 (the hold forecast), identity residual |y(rho*) - T_lim| (bracketed
    origins), non-monotone flag (y not non-decreasing on a ``grid``-point rho grid, 1e-6 K tolerance).
    """
    dt = coolant.dtype

    def y_of(rho: np.ndarray) -> np.ndarray:
        phi = torch.as_tensor(phi_current_scaled(raw_rows, rho, stats), dtype=dt)
        return model.forecast_hold(state, phi, coolant, ambient, int(n_steps), correction).y[:, 0].double().numpy()

    B = raw_rows.shape[0]
    lo, hi = np.zeros(B), np.full(B, float(rho_max))
    y_lo, y_hi, y_one = y_of(lo), y_of(hi), y_of(np.ones(B))
    infeasible, capped = y_lo > t_lim, y_hi <= t_lim
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        up = y_of(mid) <= t_lim
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    rho = np.where(infeasible, 0.0, np.where(capped, float(rho_max), lo))
    br = ~infeasible & ~capped
    resid = np.full(B, np.nan)
    if br.any():
        resid[br] = np.abs(y_of(hi)[br] - t_lim)      # hi: the smallest bracketed scale with y > T_lim, -> rho*
    ys = np.stack([y_of(np.full(B, g)) for g in np.linspace(0.0, rho_max, grid)])
    nonmono = (np.diff(ys, axis=0) < -1e-6).any(axis=0)
    return {"rho": rho, "infeasible": infeasible, "capped": capped, "y_rho1": y_one, "y_rho0": y_lo,
            "identity_resid": resid, "nonmonotone": nonmono, "bracket_width": hi - lo}


# ----------------------------------------------------------------------------------------------
# step 10: version A-fb -- temperature-dependent losses (reports/step10_feedback_pilot.md)
# ----------------------------------------------------------------------------------------------
def teacher_signal(y: np.ndarray, slew_k: float = 1.0) -> np.ndarray:
    """Measured fed-back temperatures [T, 2] = (T_sw, T_pm) in degC (float32) for the teacher forcing of step-10
    feedback models: the target columns slew-limited with ``slew_k`` K/step (the C-contract de-glitch of the S1
    sensor path, ``sensor_channels``). The limiter is shift-equivariant, so an augmentation shift can be added after."""
    return slew_limit(np.asarray(y, dtype=np.float64)[:, list(FEEDBACK_ROWS)], slew_k).astype(np.float32)


def teacher_feedback(batch: ProfileBatch, signals: Mapping[int, np.ndarray],
                     shifts: Mapping[int, float] | None = None) -> Tensor:
    """Delayed teacher-forcing feedback [B, T, 2] (degC) of a packed batch: per lane ``signals[pid]`` (+ the
    profile's augmentation shift), padded with its last value, delayed one step: fb_0 = y_0, fb_t = y_t-1."""
    B, T = batch.mask.shape
    out = np.empty((B, T, len(FEEDBACK_ROWS)), dtype=np.float32)
    for i, p in enumerate(batch.ids):
        sig = signals[int(p)][:T] + (0.0 if shifts is None else float(shifts[int(p)]))
        n = len(sig)
        out[i, :n], out[i, n:] = sig, sig[-1]
    return SFAN._delay(torch.from_numpy(out).to(batch.phi.dtype), None)


def masked_max_abs(x: Tensor, mask: Tensor | None) -> float:
    """max |x| over the valid steps (x [B, T, ...], mask [B, T])."""
    a = x.detach().abs()
    if mask is not None:
        m = mask.reshape(mask.shape + (1,) * (a.ndim - mask.ndim))
        a = torch.where(m, a, torch.zeros((), dtype=a.dtype))
    return float(a.max()) if a.numel() else 0.0


def write_history_csv(path: Path | str, history: Sequence[Mapping[str, Any]]) -> None:
    """A trainer history (``FitResult.history``) as CSV (union of the keys, first-seen order; blanks for missing)."""
    keys: list[str] = []
    for h in history:
        keys += [k for k in h if k not in keys]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(",".join(keys) + "\n")
        for h in history:
            fh.write(",".join("" if h.get(k) is None else (f"{h[k]:.6g}" if isinstance(h[k], float) else str(h[k]))
                              for k in keys) + "\n")


@torch.no_grad()
def step10_constants(model: SFAN) -> dict[str, Any]:
    """Step-10 constants of an SFAN (any variant with the anchored copper channel): DC gains per output and channel
    G_o,j = sum_k R_o,k,j [K per unit P], the copper residues per pole, alpha, the feedback weight bound."""
    cfg = model.cfg
    R = model.dyn.R.detach().double()
    out: dict[str, Any] = {
        "outputs": list(TARGET_COLUMNS), "dc_gain_k": R.sum(1).numpy().tolist(),
        "dc_gain_abs_k": R.abs().sum(1).numpy().tolist(),
        "copper_dc_gain_k": dict(zip(TARGET_COLUMNS, R[:, :, 0].sum(1).numpy().tolist())),
        "copper_residues_k": R[:, :, 0].numpy().tolist(), "copper_residue_min_k": float(R[:, :, 0].min()),
        "copper_residue_nonneg": bool(cfg.copper_residue_nonneg), "copper_temp_coeff": bool(cfg.copper_temp_coeff),
        "feedback_inputs": bool(cfg.feedback_inputs),
    }
    if cfg.copper_temp_coeff:
        out["alpha_cu_per_k"] = float(model.dyn.alpha_cu())
        out["alpha_cu_max_per_k"] = cfg.copper_alpha_max_per_k
    if cfg.feedback_inputs:
        w = model.net.loss.fb_weight().detach().double()
        out.update({"fb_w_max": cfg.feedback_w_max, "fb_weight_absmax": float(w.abs().max()),
                    "fb_weight": w.numpy().tolist(),
                    "fb_weight_at_bound_frac": float((w.abs() > 0.99 * cfg.feedback_w_max).double().mean())})
    return out


def _cat_states(states: Sequence[SFANState]) -> SFANState:
    """Concatenate states along the batch (a field is kept when present in every state)."""
    from dataclasses import fields as dc_fields

    kw = {}
    for f in dc_fields(SFANState):
        vals = [getattr(st, f.name) for st in states]
        kw[f.name] = torch.cat(vals, 0) if all(v is not None for v in vals) else None
    return SFANState(**kw)


@torch.no_grad()
def predict_step_loop(model: SFAN, inputs: Sequence[ProfileInputs], init: str = "cold",
                      batch_size: int = 8) -> dict[int, np.ndarray]:
    """{pid: [T, 4] degC} from the sequential step loop (``SFAN.forward_step_loop``; feedback models: TRUE
    self-feedback, each step reads its own previous output) -- the deployment / future export reference."""
    d = {inp.pid: inp for inp in inputs}
    out: dict[int, np.ndarray] = {}
    for ids in make_lanes({p: i.length for p, i in d.items()}, batch_size):
        b = pack(d, ids)
        o = model.forward_step_loop(b.phi, b.coolant, b.ambient, b.mask, init=init, y0=b.y0)
        for i, n in enumerate(b.lengths.tolist()):
            out[int(ids[i])] = o.y[i, :n].double().numpy()
    return out


@torch.no_grad()
def predict_training_pass(model: SFAN, inputs: Sequence[ProfileInputs], init: str = "oracle-lsq", passes: int = 3,
                          slew_k: float = 1.0, batch_size: int = 8) -> dict[int, np.ndarray]:
    """{pid: [T, 4]} of the closed-loop fine-tune's training forward on clean inputs: pass 1 teacher-forced (measured
    T_sw, T_pm delayed), passes 2..``passes`` fed by the previous pass's own delayed outputs; the last pass is what the
    loss sees during the fine-tune ("the final training pass")."""
    d = {inp.pid: inp for inp in inputs}
    sig = {p: teacher_signal(i.y, slew_k) for p, i in d.items()}
    out: dict[int, np.ndarray] = {}
    for ids in make_lanes({p: i.length for p, i in d.items()}, batch_size):
        b = pack(d, ids)
        fb = teacher_feedback(b, sig)
        o = None
        for _ in range(max(1, passes)):
            o = model.forward_profiles(b.phi, b.coolant, b.ambient, b.mask, init=init, y0=b.y0, feedback=fb)
            fb = model.feedback_sequence(o.y, o.aux["fb0"])
        for i, n in enumerate(b.lengths.tolist()):
            out[int(ids[i])] = o.y[i, :n].double().numpy()
    return out


def _eig2_absmax(L: Tensor) -> Tensor:
    """Spectral radius of 2 x 2 matrices L [..., 2, 2] (closed form)."""
    tr = L[..., 0, 0] + L[..., 1, 1]
    det = L[..., 0, 0] * L[..., 1, 1] - L[..., 0, 1] * L[..., 1, 0]
    disc = tr * tr - 4.0 * det
    sq = torch.sqrt(disc.clamp_min(0.0))
    real = torch.maximum((tr + sq).abs(), (tr - sq).abs()) / 2.0
    return torch.where(disc >= 0, real, torch.sqrt(det.clamp_min(0.0)))


@torch.no_grad()
def loop_gain(model: SFAN, inputs: Sequence[ProfileInputs], init: str = "oracle-lsq", h_k: float = 0.5,
              batch_size: int = 8) -> dict[str, Any]:
    """Empirical loop gain of the temperature feedback (step 10) at the operating points of ``inputs``.

    The closed-loop trajectory (fixed point, ``init``) gives the fed-back (T_sw, T_pm)_t-1 at every step; the loss
    channels are differentiated by central finite differences (+- ``h_k``) w.r.t. each fed-back temperature, and the
    loop matrix is L_t[r, c] = sum_j G[r, j] dP_j,t / dT_c with the spine's DC gain G[r, j] = sum_k R_r,k,j from loss
    channel j to the fed-back output r in (T_sw, T_pm) [K per unit P] -- the static (DC) loop gain at that operating
    point. Reported per profile and overall (max over the valid steps): the spectral radius rho(L_t), the induced
    inf-norm ||L_t||_inf, the copper part L_cu = G[sw, 1] dP_1/dT_sw and the bound ||L_abs||_inf with
    L_abs[r, c] = sum_j (sum_k |R_r,k,j|) |dP_j/dT_c| (the L1 norm of the P -> T impulse response bounds the sup-norm
    gain of each path: a sufficient contraction condition of the spine loop when < 1). The correction head is not in
    these numbers (it reads the states, not the fed-back temperatures; the two-init test covers the full model)."""
    cfg = model.cfg
    if not cfg.feedback_on:
        raise ValueError("loop_gain needs a step-10 feedback model")
    R = model.dyn.R.detach().double()
    rows = list(FEEDBACK_ROWS)
    G = R.sum(1)[rows]                                                         # [2, J]
    Gabs = R.abs().sum(1)[rows]
    d = {inp.pid: inp for inp in inputs}
    per: dict[int, dict[str, Any]] = {}
    keys = ("rho", "norm_inf", "norm_inf_abs", "L_cu")
    for ids in make_lanes({p: i.length for p, i in d.items()}, batch_size):
        b = pack(d, ids)
        o = model.forward_profiles(b.phi, b.coolant, b.ambient, b.mask, init=init, y0=b.y0)
        fb = model.feedback_sequence(o.y, o.aux["fb0"])
        dP = []
        for c in range(len(rows)):
            e = torch.zeros(len(rows), dtype=fb.dtype)
            e[c] = h_k
            dP.append((model.channels(b.phi, fb=fb + e) - model.channels(b.phi, fb=fb - e)).double() / (2.0 * h_k))
        dP = torch.stack(dP, -1)                                               # [B, T, J, 2]
        L = torch.einsum("rj,btjc->btrc", G, dP)
        Labs = torch.einsum("rj,btjc->btrc", Gabs, dP.abs())
        vals = {"rho": _eig2_absmax(L), "norm_inf": L.abs().sum(-1).amax(-1), "norm_inf_abs": Labs.sum(-1).amax(-1),
                "L_cu": G[0, 0] * dP[..., 0, 0]}
        is2 = b.phi[..., model.copper_idx].double()
        for i, n in enumerate(b.lengths.tolist()):
            r = {}
            for k in keys:
                v = vals[k][i, :n]
                j = int(torch.argmax(v.abs()))
                r[k] = float(v[j])
                if k == "rho":
                    r["rho_at"] = {"t_h": j * TS_S / 3600.0, "i_s2_scaled": float(is2[i, j]),
                                   "T_sw_fb_c": float(fb[i, j, 0]), "T_pm_fb_c": float(fb[i, j, 1])}
            r["rho_mean"] = float(vals["rho"][i, :n].mean())
            r["fb_passes"] = int(o.aux["fb_passes"])
            r["fb_resid_k"] = float(o.aux["fb_resid_k"])
            per[int(ids[i])] = r
    mx = {k: max(abs(v[k]) for v in per.values()) for k in keys}
    arg = max(per, key=lambda p: per[p]["rho"])
    mx["rho_profile"] = int(arg)
    mx["rho_at"] = per[arg]["rho_at"]
    out = {"init": init, "h_k": h_k, "n_profiles": len(per), "G_fb_rows_k": G.numpy().tolist(),
           "G_abs_fb_rows_k": Gabs.numpy().tolist(), "max": mx, "per_profile": per}
    if cfg.copper_temp_coeff:
        a = float(model.dyn.alpha_cu())
        max_is2 = max(float(i.phi[:, model.copper_idx].max()) for i in inputs)
        out["copper_reference"] = {"alpha_per_k": a, "G_sw_cu_k": float(G[0, 0]),
                                   "L_cu_at_full_scale": a * float(G[0, 0]),        # i~_s^2 = 1 (370 A)
                                   "max_i_s2_scaled": max_is2, "L_cu_at_max_i_s2": a * float(G[0, 0]) * max_is2}
    return out


@torch.no_grad()
def two_init_convergence(model: SFAN, inp: ProfileInputs, inits: Sequence[str] = ("oracle-lsq", "cold"),
                         thr_k: float = 0.1, step_loop: bool = True) -> dict[str, Any]:
    """Contraction test: the model run over one profile from two initial states (default: lsq oracle and cold); the
    output difference Delta(t) = max_o |y_a - y_b| must decay below ``thr_k``. Sequential step loop by default (TRUE
    self-feedback for feedback models). Returns Delta at t = 0, the times after which Delta stays below 1 K / thr_k,
    the final Delta, and the decay time constant fitted to ln Delta (least squares) between the 1-K and thr_k times."""
    b = pack({inp.pid: inp}, [inp.pid])
    sts = [model.init_state(b.phi[:, 0], b.coolant[:, 0], b.ambient[:, 0], i, b.y0) for i in inits]
    st = _cat_states(sts)
    n = len(inits)
    phi, tc, ta = b.phi.expand(n, -1, -1), b.coolant.expand(n, -1), b.ambient.expand(n, -1)
    if step_loop:
        o = model.forward_step_loop(phi, tc, ta, None, init=st)
    else:
        o = model.forward_profiles(phi, tc, ta, None, init=st)
    dd = (o.y[0] - o.y[1]).abs().double().numpy()                               # [T, 4]
    dmax = dd.max(1)
    t1, t2 = recovery_time_s(dmax, 1.0), recovery_time_s(dmax, thr_k)
    tau = float("nan")
    if math.isfinite(t1) and math.isfinite(t2) and t2 > t1 + 60.0:
        i1, i2 = int(t1 / TS_S), int(t2 / TS_S)
        seg = dmax[i1:i2]
        keep = seg > 0
        if keep.sum() > 10:
            tt = np.arange(i1, i2)[keep] * TS_S
            slope = np.polyfit(tt, np.log(seg[keep]), 1)[0]
            tau = float(-1.0 / slope) if slope < 0 else float("inf")
    return {"pid": inp.pid, "inits": list(inits), "step_loop": step_loop, "delta0_k": float(dmax[0]),
            "delta0_per_output_k": dd[0].tolist(), "delta_max_k": float(dmax.max()),
            "t_below_1k_s": t1, f"t_below_{thr_k:g}k_s": t2, "t_below_thr_s": t2, "thr_k": thr_k,
            "final_delta_k": float(dmax[-1]), "tau_fit_s": tau,
            "per_output_t_below_thr_s": [recovery_time_s(dd[:, j], thr_k) for j in range(dd.shape[1])],
            "duration_s": float(len(dmax) * TS_S)}


@torch.no_grad()
def predict_closed_loop(model: SFAN, inputs: Sequence[ProfileInputs], init: str = "cold", tol_k: float | None = None,
                        max_passes: int | None = None, batch_size: int = 8) -> dict[int, np.ndarray]:
    """{pid: [T, 4] degC} of the closed-loop fixed point (``SFAN.forward_closed_loop``) with an optional tolerance /
    pass cap (default: the model config's); plain ``forward_profiles`` for models without feedback."""
    d = {inp.pid: inp for inp in inputs}
    out: dict[int, np.ndarray] = {}
    for ids in make_lanes({p: i.length for p, i in d.items()}, batch_size):
        b = pack(d, ids)
        o = model.forward_closed_loop(b.phi, b.coolant, b.ambient, b.mask, init=init, y0=b.y0, tol_k=tol_k,
                                      max_passes=max_passes)
        for i, n in enumerate(b.lengths.tolist()):
            out[int(ids[i])] = o.y[i, :n].double().numpy()
    return out


# ----------------------------------------------------------------------------------------------
# step 11 (the specification follow-up): the declared start rule 'oracle-start' and the learned initial-state estimator
# f0 'oracle-f0' (version "SFAN-init"; ``thermal.models.sfan_init``). Evaluation-time state overrides only: no trained
# SFAN weight changes, the default forward is untouched.
# ----------------------------------------------------------------------------------------------
_PHI_IDX = {n: i for i, n in enumerate(PHI_NAMES)}


def operating_point(phi0: Tensor) -> tuple[Tensor, Tensor]:
    """(|n| in rpm, i_s in A) of the physically scaled phi [B, >= 14] (the specification limits: n / 6500 rpm, i_d, i_q /
    320 A) -- the inputs-only description of the operating point used by the start rule."""
    n = phi0[:, _PHI_IDX["motor_speed"]].abs() * physical_limit_for("motor_speed")
    i_dq = physical_limit_for("i_d")
    i_s = torch.hypot(phi0[:, _PHI_IDX["i_d"]] * i_dq, phi0[:, _PHI_IDX["i_q"]] * i_dq)
    return n, i_s


def is_running(phi0: Tensor, n_thr_rpm: float, i_thr_a: float) -> Tensor:
    """Bool [B]: the motor runs at t = 0 when |n(0)| > ``n_thr_rpm`` or i_s(0) > ``i_thr_a`` (inputs only;
    thresholds = inf switch a criterion off, a negative n_thr makes every start 'running')."""
    n, i_s = operating_point(phi0)
    return (n > n_thr_rpm) | (i_s > i_thr_a)


@torch.no_grad()
def start_rule_state(model: SFAN, phi0: Tensor, coolant0: Tensor, ambient0: Tensor, y0: Tensor, n_thr_rpm: float,
                     i_thr_a: float, steady_corrections: bool = True) -> SFANState:
    """Initial state of the declared start rule 'oracle-start' (step 11 A): lanes whose motor runs at t = 0
    (``is_running``) start from ``running_start_state(..., steady_corrections)`` (loss states at the steady state of
    the t = 0 operating point, boundary lsq fit, correction low-pass at its steady value), standstill lanes from the
    lsq rule (``SFAN.init_state('oracle-lsq')``). The running-start state is computed on the running lanes only, so
    every lane's state is independent of the other lanes of the batch."""
    st = model.init_state(phi0, coolant0, ambient0, "oracle-lsq", y0)
    run = is_running(phi0, n_thr_rpm, i_thr_a)
    if not bool(run.any()):
        return st
    i = torch.nonzero(run).flatten()
    sr = running_start_state(model, phi0[i], coolant0[i], ambient0[i], y0[i], steady_corrections)
    s, b = st.s.clone(), st.b.clone()
    s[i], b[i] = sr.s, sr.b
    c = st.c
    if c is not None:
        c = c.clone()
        c[i] = sr.c
    return SFANState(s, b, c, e=st.e, q=st.q)


def predict_start_rule(model: SFAN, inputs: Sequence[ProfileInputs], n_thr_rpm: float, i_thr_a: float,
                       steady_corrections: bool = True, batch_size: int = 8) -> dict[int, np.ndarray]:
    """{pid: [T, 4] degC} under 'oracle-start' (``start_rule_state``)."""
    from thermal.models.sfan_init import predict_with_state_fn

    return predict_with_state_fn(
        model, inputs,
        lambda p, tc, ta, y0: start_rule_state(model, p, tc, ta, y0, n_thr_rpm, i_thr_a, steady_corrections),
        batch_size)


def window_metrics(yhat: np.ndarray, y: np.ndarray, rob_ref: np.ndarray, spike: np.ndarray) -> dict[str, float]:
    """Error metrics of one restart window: yhat, y [n, 4] degC; rob_ref = med5 of the measured pm and spike = its
    spike mask over the same steps (both computed on the whole profile, then sliced)."""
    e = np.asarray(yhat, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    er = np.asarray(yhat[:, 0], dtype=np.float64) - rob_ref
    er[spike] = 0.0
    return {"pm_linf": float(np.abs(e[:, 0]).max()), "pm_linf_robust": float(np.abs(er).max()),
            "pm_mse": float(np.mean(e[:, 0] ** 2)), "t4_mse": float(np.mean(e ** 2)),
            "t4_linf": float(np.abs(e).max()), "pm_e0": float(e[0, 0])}


@torch.no_grad()
def oracle_restarts(model: SFAN, inp: ProfileInputs, t0s: Sequence[int], state_fns: Mapping[str, Any],
                    horizon_s: float = 1800.0, free_yhat: np.ndarray | None = None) -> list[dict[str, Any]]:
    """Restart probe under oracle-type rules (step 11): the model is restarted before step t0 (``t0s`` in steps) with
    the initial state ``state_fns[rule](phi0, coolant0, ambient0, y0)`` built from the inputs and the four measured
    temperatures AT t0 only, rolled out for ``horizon_s`` (truncated at the profile end) and scored against the
    measured temperatures (``window_metrics``; robust pm reference on the whole profile). ``free_yhat`` [T, 4] (the
    continuous run from the session start) is scored on the same windows as rule 'free' (a model with the full input
    history). One row per (t0, rule)."""
    from thermal.eval.metrics import compute_spike_mask, median5
    from thermal.models.sfan_init import window_batch

    H = int(round(horizon_s / TS_S))
    t0s = [int(t) for t in t0s]
    wb = window_batch({inp.pid: inp}, [inp.pid] * len(t0s), t0s, H)
    ypm = inp.y[:, 0].astype(np.float64)
    med, spike = median5(ypm), compute_spike_mask(ypm)
    n_rpm, i_s = operating_point(wb["phi"][:, 0])
    lens = wb["mask"].sum(1).tolist()
    preds: dict[str, np.ndarray] = {}
    for rule, fn in state_fns.items():
        st = fn(wb["phi"][:, 0], wb["coolant"][:, 0], wb["ambient"][:, 0], wb["y0"])
        preds[rule] = model.forward_profiles(wb["phi"], wb["coolant"], wb["ambient"], wb["mask"], init=st).y.double().numpy()
    rows = []
    for w, t0 in enumerate(t0s):
        n = int(lens[w])
        sl = slice(t0, t0 + n)
        base = {"pid": inp.pid, "t0": t0, "t0_s": t0 * TS_S, "n_steps": n, "n0_rpm": float(n_rpm[w]),
                "is0_a": float(i_s[w]), "pm_minus_coolant_k": float(inp.y[t0, 0] - inp.temps[t0, 0])}
        cand = dict(preds)
        if free_yhat is not None:
            cand["free"] = None
        for rule in cand:
            yh = free_yhat[sl] if rule == "free" else preds[rule][w, :n]
            rows.append({**base, "rule": rule, **window_metrics(yh, inp.y[sl], med[sl], spike[sl])})
    return rows


def run_f0_training(run_dir: Path | str, f0_cfg: Any, out_dir: Path | str, exclude_ids: Sequence[int] = (),
                    log=print) -> dict[str, Any]:
    """Train f0 (``thermal.models.sfan_init.train_f0``) for the finished run in ``run_dir`` on its own training
    profiles (CV fold models: pool - group - val) minus ``exclude_ids``; writes ``out_dir/{f0.pt, log.csv,
    f0_info.json}``. Returns the info dict."""
    from thermal.models.sfan_init import train_f0

    run_dir, out_dir = Path(run_dir), Path(out_dir)
    torch.set_num_threads(int(f0_cfg.threads))
    model, _, _ = _load_base(run_dir)
    spec = base_spec_of(run_dir)
    data = load_fold_data(spec.fold, spec.dg)
    train_ids = (cv_fold_data(data, spec.cv_group, spec.cv_val).fold.train if spec.cv_group is not None
                 else data.fold.train)
    ids = [int(p) for p in train_ids if int(p) not in set(int(x) for x in exclude_ids)]
    stats = physical_scaling_stats()
    inputs = {p: prepare_with_sensors(data.raw[p], p, stats) for p in ids}
    f0, history, info = train_f0(model, inputs, f0_cfg, log=log)
    out_dir.mkdir(parents=True, exist_ok=True)
    info = {**info, "base_run": run_dir.name, "fold": spec.fold, "seed": spec.seed, "cv_group": spec.cv_group,
            "train_ids": ids, "excluded_ids": sorted(int(x) for x in exclude_ids), "f0_config": f0_cfg.to_dict()}
    f0.save(out_dir / "f0.pt", info)
    write_history_csv(out_dir / "log.csv", history)
    (out_dir / "f0_info.json").write_text(json.dumps(_jsonable(info), indent=1) + "\n", encoding="utf-8")
    return info
