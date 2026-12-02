"""Losses V1-V4, implemented in step 4a (see reports/step4a_losses.md).

Modules: ``common`` (tensor conventions, masked per-profile reductions), ``peak`` (top-k / LSE soft
maxima, label-spike mask, beta schedule), ``asym`` (hot-region weights, asymmetric under-prediction
penalty), ``pinball`` (quantile loss + coverage for the upper head), ``ewma_error`` (one-pole filtered
error via the model's chunked scan), ``dro`` (group-DRO profile weights), ``composite`` (V1-V4 builder
from ``configs/loss/v*.yaml``).
"""

from thermal.losses.composite import CompositeLoss, LossConfig, load_loss_config, preset

__all__ = ["CompositeLoss", "LossConfig", "load_loss_config", "preset"]
