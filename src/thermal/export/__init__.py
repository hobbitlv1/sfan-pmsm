"""Export, quantization and STM32N6 deployment helpers (step 7a).

Modules (model-agnostic; defaults in ``configs/export/n6.yaml``):

* :mod:`~thermal.export.to_onnx` -- per-step cell export: classic exporter opset 13 -> opset 21 / IR 10, checker,
  guarded onnxsim, ORT-vs-torch float check, ``<name>.meta.json``;
* :mod:`~thermal.export.quantize` -- guarded ``quant_pre_process``, static int8 QDQ (per-channel, MinMax /
  Percentile, + Tanh), Q/DQ table and axis check, shared-scale residual-Add overrides, stratified calibration set;
* :mod:`~thermal.export.verify_stateful_ort` -- float vs int8 (ORT_DISABLE_ALL reference), stateful replay with a
  numpy state, ``stedgeai validate -vi`` golden files;
* :mod:`~thermal.export.stedgeai` -- command templates for the three builds, mismatch-ladder profiles, analyze /
  validate report parsers;
* :mod:`~thermal.export.c_header`, :mod:`~thermal.export.testvectors` -- generated C constants / test-vector
  headers for the M55 firmware;
* :mod:`~thermal.export.onnx_utils` -- shared graph / ORT helpers.
"""
