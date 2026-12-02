# Step 17.1 -- the quantization ladder completed: a16w8 across seeds, a16w16, an independent engineBuilt, gated, rendered by `scripts/17_quant_ladder.py`. Model: SFAN v3d, fold C, seeds 0–2 (`reports/runs/sfan__v3-dense__C__oracle__dg-slew1__s{0,1,2}`), 1,355 parameters (loss net 325, schedule 32, head 765 in the cell; dynamics 233 on the M55). Machine-readable: `reports/step17_quant_ladder.json`; build and gate records `reports/export/step17/{build,gate}.json`.

**Gate (step 7b §7, unchanged).** Per build and seed, 14 stateful replays (fold-C test G {16, 20, 48, 53, 60} + 58 + 71, lsq (oracle) and cold init): the quantised cell in ORT `ORT_DISABLE_ALL` with the numpy fp64 M55 update against the step-7b fp32 replay with the same update. Per profile on pm: ΔL∞ ≤ 0.2 K, ‖ŷ_q − ŷ_fp32‖∞ ≤ 0.3 K, |OLS trend × duration| ≤ 0.1 K; growth (|mean last hour| ≤ |mean first hour| + 0.1 K) beside, not part of the verdict. A build passes when all three hold on every profile of every seed.

**Decision (fixed in §37.1).** a16w16 passes the gate on every profile of every seed: a documented alternative, with the analyzer's figures beside it when they exist; the deployed build stays m55_fp32.

## 1. The ladder (one table)

Rows marked 7b / 7c are read from `reports/export/step7b_results.json` and `reports/export/qat/step7c_results.json` (cited, not recomputed); rows marked 17 are new. Worst values over the 14 replays of the seed, in K. Bytes = the quantised ONNX file (fp32 cell: 8,047 B).

| build | engine | weights / activations | seed | src | worst ΔL∞ | worst ‖Δŷ_pm‖∞ | worst trend | ΔL∞ | ‖Δŷ‖ | trend | growth | **gate** | worst ‖Δŷ‖ sw/st/sy | mean \|Δŷ_pm\| | bytes |
|---|---|---|---|---|---:|---:|---:|---|---|---|---|---|---|---:|---:|
| full int8 (`int8_full`, scope full_int8) | onnxruntime | int8 per channel / int8 | 0 | 7b | 0.231 | 0.875 | 0.206 | x | x | x | ok | **fail (ΔL∞, ‖Δŷ‖, trend)** | 1.59/1.00/0.62 | 0.160 | 16,694 |
| full int8 (`int8_full`, scope full_int8) | onnxruntime | int8 per channel / int8 | 1 | 7b | 0.662 | 1.123 | 0.609 | x | x | x | ok | **fail (ΔL∞, ‖Δŷ‖, trend)** | 1.56/0.89/0.78 | 0.220 | 16,685 |
| full int8 (`int8_full`, scope full_int8) | onnxruntime | int8 per channel / int8 | 2 | 7b | 0.156 | 0.903 | 0.377 | ok | x | x | ok | **fail (‖Δŷ‖, trend)** | 1.17/0.99/0.84 | 0.172 | 16,712 |
| readout-hybrid (`int8_hybrid_readout`, scope hybrid) | onnxruntime | int8 per channel / int8 | 0 | 7b | 0.227 | 0.894 | 0.223 | x | x | x | ok | **fail (ΔL∞, ‖Δŷ‖, trend)** | 1.64/0.95/0.67 | 0.160 | 13,862 |
| readout-hybrid (`int8_hybrid_readout`, scope hybrid) | onnxruntime | int8 per channel / int8 | 1 | 7b | 0.663 | 1.112 | 0.591 | x | x | x | ok | **fail (ΔL∞, ‖Δŷ‖, trend)** | 1.53/0.90/0.79 | 0.218 | 13,853 |
| readout-hybrid (`int8_hybrid_readout`, scope hybrid) | onnxruntime | int8 per channel / int8 | 2 | 7b | 0.162 | 0.939 | 0.381 | ok | x | x | ok | **fail (‖Δŷ‖, trend)** | 1.20/0.96/0.85 | 0.172 | 13,880 |
| head-float (`int8_hybrid`, scope head_float) | onnxruntime | int8 per channel / int8 | 0 | 7b | 0.050 | 0.299 | 0.259 | ok | ok | x | ok | **fail (trend)** | 0.59/0.40/0.24 | 0.067 | 11,966 |
| head-float (`int8_hybrid`, scope head_float) | onnxruntime | int8 per channel / int8 | 1 | 7b | 0.136 | 0.368 | 0.151 | ok | x | x | ok | **fail (‖Δŷ‖, trend)** | 0.42/0.30/0.19 | 0.077 | 11,966 |
| head-float (`int8_hybrid`, scope head_float) | onnxruntime | int8 per channel / int8 | 2 | 7b | 0.195 | 0.526 | 0.397 | ok | x | x | ok | **fail (‖Δŷ‖, trend)** | 0.52/0.38/0.22 | 0.072 | 11,975 |
| a16w8 (`a16_full_minmax`) | onnxruntime | int8 per channel / int16 | 0 | 7b | 0.088 | 0.253 | 0.107 | ok | ok | x | ok | **fail (trend)** | 0.22/0.15/0.12 | 0.032 | 16,700 |
| QAT best (head_float, learnable scales, vs original fp32) | onnxruntime | int8 per channel / int8 (head float) | 0 | 7c | 0.056 | 0.288 | 0.235 | ok | ok | x | ok | **fail (trend)** | 0.41/0.31/0.19 | 0.046 | 11,966 |
| a16w8 | onnxruntime | int8 per channel / int16 | 1 | 17 | 0.125 | 0.139 | 0.060 | ok | ok | ok | ok | **PASS** | 0.23/0.15/0.19 | 0.031 | 16,690 |
| a16w8 | onnxruntime | int8 per channel / int16 | 2 | 17 | 0.168 | 0.281 | 0.118 | ok | ok | x | ok | **fail (trend)** | 0.26/0.16/0.13 | 0.056 | 16,716 |
| a16w16 | onnxruntime | int16 per tensor / int16 | 0 | 17 | 0.001 | 0.245 | 0.003 | ok | ok | ok | ok | **PASS** | 0.16/0.09/0.06 | 0.000 | 17,031 |
| a16w16 | onnxruntime | int16 per tensor / int16 | 1 | 17 | 0.001 | 0.007 | 0.001 | ok | ok | ok | ok | **PASS** | 0.00/0.00/0.00 | 0.001 | 17,021 |
| a16w16 | onnxruntime | int16 per tensor / int16 | 2 | 17 | 0.001 | 0.002 | 0.001 | ok | ok | ok | ok | **PASS** | 0.06/0.00/0.00 | 0.000 | 17,047 |
| quark-a8w8 (Quark `A8W8`) | amd-quark | int8 per tensor / int8 | 0 | 17 | 0.438 | 1.273 | 0.266 | x | x | x | x | **fail (ΔL∞, ‖Δŷ‖, trend)** | 1.71/1.15/0.90 | 0.317 | 17,064 |
| quark-a8w8 (Quark `A8W8`) | amd-quark | int8 per tensor / int8 | 1 | 17 | 0.439 | 1.060 | 0.252 | x | x | x | x | **fail (ΔL∞, ‖Δŷ‖, trend)** | 1.50/1.21/0.87 | 0.208 | 17,064 |
| quark-a8w8 (Quark `A8W8`) | amd-quark | int8 per tensor / int8 | 2 | 17 | 0.402 | 1.606 | 0.554 | x | x | x | x | **fail (ΔL∞, ‖Δŷ‖, trend)** | 1.57/1.38/0.98 | 0.257 | 17,064 |
| quark-a16w16 (Quark `INT16_CNN_DEFAULT`) | amd-quark | int16 per tensor / uint16 | 0 | 17 | 0.000 | 0.245 | 0.003 | ok | ok | ok | ok | **PASS** | 0.16/0.09/0.06 | 0.000 | 18,262 |
| quark-a16w16 (Quark `INT16_CNN_DEFAULT`) | amd-quark | int16 per tensor / uint16 | 1 | 17 | 0.001 | 0.007 | 0.001 | ok | ok | ok | ok | **PASS** | 0.00/0.00/0.00 | 0.001 | 18,262 |
| quark-a16w16 (Quark `INT16_CNN_DEFAULT`) | amd-quark | int16 per tensor / uint16 | 2 | 17 | 0.001 | 0.003 | 0.001 | ok | ok | ok | ok | **PASS** | 0.06/0.00/0.00 | 0.001 | 18,262 |
| a16w8 QAT (7c recipe, int16 activations), seed 0 | onnxruntime | int8 per channel / int16 | 0 | 17 (e) | 0.058 | 0.350 | 0.054 | ok | x | ok | ok | **fail (‖Δŷ‖)** | 0.25/0.12/0.22 | 0.023 | 16,700 |
| limits | | | | | ≤ 0.2 | ≤ 0.3 | ≤ 0.1 | | | | | | | | |

Sources of the old rows: 7b: step 7b §7; 7c: step 7c §6.

## 2. Verdict per build across seeds

| build | seeds | worst ΔL∞ | worst ‖Δŷ_pm‖∞ | worst trend | growth on every seed | failing criteria | **verdict** |
|---|---|---:|---:|---:|---|---|---|
| a16w8 | 0, 1, 2 | 0.168 | 0.281 | 0.118 | ok | trend | **fail** |
| a16w16 | 0, 1, 2 | 0.001 | 0.245 | 0.003 | ok | – | **PASS** |
| quark-a8w8 | 0, 1, 2 | 0.439 | 1.606 | 0.554 | x | ΔL∞, ‖Δŷ‖, trend | **fail** |
| quark-a16w16 | 0, 1, 2 | 0.001 | 0.245 | 0.003 | ok | – | **PASS** |
| int8 full | 0, 1, 2 | 0.662 | 1.123 | 0.609 | ok | ΔL∞, ‖Δŷ‖, trend | **fail** |
| int8 readout-hybrid | 0, 1, 2 | 0.663 | 1.112 | 0.591 | ok | ΔL∞, ‖Δŷ‖, trend | **fail** |
| int8 head-float | 0, 1, 2 | 0.195 | 0.526 | 0.397 | ok | ‖Δŷ‖, trend | **fail** |

a16w8 across seeds: seed 0 is the step-7b row (not rebuilt), seeds 1–2 are new.

**Per profile, new builds** (‖Δŷ_pm‖∞ in K, oracle (lsq) / cold; * = a criterion failed on that replay):

| build | seed | 16 | 20 | 48 | 53 | 60 | 58 | 71 |
|---|---|---|---|---|---|---|---|---|
| a16w8 | 1 | 0.027 / 0.026 | 0.094 / 0.095 | 0.085 / 0.086 | 0.139 / 0.098 | 0.081 / 0.075 | 0.094 / 0.095 | 0.074 / 0.073 |
| a16w8 | 2 | 0.034 / 0.034 | 0.281 / 0.281 | 0.208 / 0.208 | 0.167 / 0.168 | 0.117 / 0.117 | 0.210* / 0.210* | 0.125 / 0.124 |
| a16w16 | 0 | 0.003 / 0.003 | 0.002 / 0.002 | 0.001 / 0.001 | 0.245 / 0.001 | 0.042 / 0.043 | 0.001 / 0.001 | 0.044 / 0.046 |
| a16w16 | 1 | 0.003 / 0.003 | 0.003 / 0.003 | 0.001 / 0.001 | 0.002 / 0.001 | 0.007 / 0.007 | 0.002 / 0.002 | 0.006 / 0.006 |
| a16w16 | 2 | 0.002 / 0.002 | 0.002 / 0.002 | 0.001 / 0.001 | 0.001 / 0.002 | 0.001 / 0.001 | 0.001 / 0.001 | 0.001 / 0.001 |
| quark-a8w8 | 0 | 0.892* / 0.950* | 1.273* / 1.273* | 1.119* / 1.102* | 1.117* / 1.072* | 1.032* / 0.996* | 1.031* / 1.036* | 0.881* / 0.884* |
| quark-a8w8 | 1 | 0.992* / 0.926* | 1.060* / 1.060* | 0.863* / 0.780* | 0.786* / 0.788* | 0.774* / 0.828* | 0.764* / 0.796* | 0.690* / 0.677* |
| quark-a8w8 | 2 | 0.860* / 0.839* | 1.590* / 1.606* | 1.150* / 1.161* | 0.906* / 0.936* | 0.844* / 0.780* | 1.082* / 1.034* | 1.225* / 1.138* |
| quark-a16w16 | 0 | 0.002 / 0.002 | 0.002 / 0.002 | 0.001 / 0.001 | 0.245 / 0.001 | 0.042 / 0.043 | 0.001 / 0.001 | 0.044 / 0.046 |
| quark-a16w16 | 1 | 0.003 / 0.003 | 0.003 / 0.003 | 0.001 / 0.001 | 0.001 / 0.001 | 0.007 / 0.007 | 0.002 / 0.002 | 0.006 / 0.006 |
| quark-a16w16 | 2 | 0.003 / 0.003 | 0.002 / 0.002 | 0.002 / 0.001 | 0.001 / 0.001 | 0.001 / 0.001 | 0.002 / 0.002 | 0.001 / 0.001 |

For reference (not re-measured here): step 7b §5 found, on seed 0, the state tokens outside the calibrated range on 158 steps of profile 53 under oracle (lsq) init (the first 79 s after the +32 K warm start), none under cold init. The token range of every build here comes from the same calibration rows (the ORT builds through the 7b overrides, Quark from the rows, whose extremes stratum holds the pool minimum and maximum).

## 3. The builds

* **fp32 cells.** Seed 0: `reports/export/sfan_v3d_s0_fp32.onnx`. `reports/export/` carries seed 0 only, so seeds 1–2 were re-exported with the step-7b recipe (`sfan_export.export_sfan_cell`, the 512 real check rows of 7b) into `reports/export/step17/`; every re-export (seeds 0–2) is byte-identical to the step-7b file: s0 yes, s1 yes, s2 yes. The preprocessed graphs (`quant_pre_process`) equal the step-7b `*_fp32_pre.onnx`: s0 yes, s1 yes, s2 yes.
* **Calibration.** The step-7b set unchanged, per seed `models/export/sfan_v3d_s{seed}/calib.npz`: 4,096 real rows of the fold-C training pool (oracle stride 1 + cold stride 4; seed 0 strata {'extremes': 61, 'top': 1024, 'uniform': 3011, 'extra': 0}), MinMax, the input ranges of 7b `quant.json` as `TensorQuantOverrides` (φ [−1, 1], tokens = pool range). The 1,024 rows of the gate profiles (`eval_samples.npz`) are 7b's held-out check rows, used here only for the per-output comparison below.
* **a16w8, seeds 1–2.** `thermal.export.quantize.quantize_qdq_a16(..., 'a16w8')` = the step-7b `quantize_a16` recipe (QDQ, activations QInt16 asymmetric, weights QInt8 symmetric per channel, int32 biases, ORT op list + Tanh, MinMax). Byte-identical to the 7b files (built in 7b's quant stage, never gated): s1 yes, s2 yes.
* **a16w16, seeds 0–2.** The same call with `'a16w16'`: weights QInt16 symmetric **per tensor** (zero point 0), everything else unchanged (activations QInt16 asymmetric as in a16w8, int32 biases). Weight scales widened by onnxruntime's int32-bias adjustment (a non-zero weight tensor not reaching ±qmax): none in any build; all-zero weight tensors (scale 1): head.out_mu.weight_quantized (the untrained margin row, μ ≡ 0.5, as in every 7b file).

| build | seed | bytes | Q/DQ (role:zero-point dtype:mode) | max \|zp\| weight / activation | max \|ΔP\| | max \|Δg\| | max \|Δρ\| | SQNR P / g / ρ [dB] |
|---|---|---:|---|---|---:|---:|---:|---|
| a16w8 | 1 | 16,690 | activation:int16:per-tensor ×32, bias:int32:per-channel ×6, bias:int32:per-tensor ×1, weight:int8:per-channel ×6, weight:int8:per-tensor ×1 | 0 / 9149 | 3.38e-03 | 6.58e-03 | 1.70e-02 | 53.5 / 57.7 / 37.4 |
| a16w8 | 2 | 16,716 | activation:int16:per-tensor ×32, bias:int32:per-channel ×6, bias:int32:per-tensor ×1, weight:int8:per-channel ×6, weight:int8:per-tensor ×1 | 0 / 15454 | 3.71e-03 | 8.40e-03 | 1.47e-02 | 51.5 / 57.1 / 40.4 |
| a16w16 | 0 | 17,031 | activation:int16:per-tensor ×32, bias:int32:per-tensor ×7, weight:int16:per-tensor ×7 | 0 / 10968 | 9.37e-05 | 1.31e-04 | 5.63e-02 | 89.5 / 89.1 / 53.7 |
| a16w16 | 1 | 17,021 | activation:int16:per-tensor ×32, bias:int32:per-tensor ×7, weight:int16:per-tensor ×7 | 0 / 9149 | 1.35e-04 | 1.34e-04 | 5.13e-04 | 89.6 / 87.1 / 72.9 |
| a16w16 | 2 | 17,047 | activation:int16:per-tensor ×32, bias:int32:per-tensor ×7, weight:int16:per-tensor ×7 | 0 / 15454 | 1.03e-04 | 1.12e-04 | 4.83e-04 | 89.2 / 89.6 / 72.1 |
| quark-a8w8 | 0 | 17,064 | activation:int8:per-tensor ×32, bias:int32:per-tensor ×7, weight:int8:per-tensor ×7 | 0 / 0 | 2.53e-02 | 3.44e-02 | 1.76e-01 | 39.8 / 39.3 / 22.9 |
| quark-a8w8 | 1 | 17,064 | activation:int8:per-tensor ×32, bias:int32:per-tensor ×7, weight:int8:per-tensor ×7 | 0 / 0 | 2.09e-02 | 3.82e-02 | 1.59e-01 | 40.7 / 39.4 / 23.0 |
| quark-a8w8 | 2 | 17,064 | activation:int8:per-tensor ×32, bias:int32:per-tensor ×7, weight:int8:per-tensor ×7 | 0 / 0 | 2.54e-02 | 3.64e-02 | 1.43e-01 | 39.1 / 39.0 / 22.6 |
| quark-a16w16 | 0 | 18,262 | activation:uint16:per-tensor ×32, bias:int32:per-tensor ×7, weight:int16:per-tensor ×7 | 0 / 43736 | 7.54e-05 | 1.31e-04 | 5.63e-02 | 89.7 / 88.8 / 53.7 |
| quark-a16w16 | 1 | 18,262 | activation:uint16:per-tensor ×32, bias:int32:per-tensor ×7, weight:int16:per-tensor ×7 | 0 / 41917 | 1.35e-04 | 1.35e-04 | 4.71e-04 | 89.6 / 87.1 / 73.0 |
| quark-a16w16 | 2 | 18,262 | activation:uint16:per-tensor ×32, bias:int32:per-tensor ×7, weight:int16:per-tensor ×7 | 0 / 43802 | 9.02e-05 | 1.23e-04 | 5.40e-04 | 89.5 / 89.4 / 72.2 |

Per-output columns: the cell alone (no state) on the 1,024 held-out real rows of 7b §6, quantised vs fp32, `ORT_DISABLE_ALL`. The Q/DQ tables are `reports/export/step17/*_qdq_table.txt`; rows not `ok`: none. Dequantised weights vs the fp32 weights, worst over every Gemm of every build: 0.500 weight steps (0.5 = rounding only).

* **Reference.** The stored step-7b fp32 replays are the reference (as in 7b). Replaying the fp32 cell here reproduces them to s0 7.6e-06 K, s1 7.6e-06 K, s2 7.6e-06 K (max over 14 replays; the stored replay is float32-rounded).
* **Wall times.** Build 72 s, gate 848 s on the Mac CPU (torch 2 threads, ORT 1 thread).

## 4. The independent engine (AMD Quark)

* **Installed** in a scratch virtual environment outside the repository (never in the project's): `amd-quark` 0.13 (Python 3.11.9, onnxruntime 1.31.1, onnx 1.22.0, torch 2.15.0 pulled in by Quark's ONNX custom-op JIT build), run as a subprocess on explicit file paths; the project interpreter never imports it.
* **Configurations** (`quark.onnx.quantization.config.custom_config.get_default_config`, the predefined post-training configurations): `quark-a8w8` = `A8W8`; `quark-a16w16` = `INT16_CNN_DEFAULT`. `A8W8`: MinMax, int8 symmetric activations, int8 per-tensor weights, int32 biases. `INT16_CNN_DEFAULT`: MinMax, uint16 (asymmetric) activations, int16 per-tensor weights, int32 biases. Both with Quark's defaults (`include_cle=True`, `optimize_model=True`); no `TensorQuantOverrides` (Quark's own input ranges from the same calibration rows). Quark has no predefined `A16W16` name; `INT16_CNN_DEFAULT` is its plain 16-bit weight-and-activation PTQ configuration (the `*_ACCURATE` variants add fast fine-tuning / Percentile, the `*_TRANSFORMER_*` ones a moving average).
* **Output format.** Q/DQ ops of the domains ai.onnx, com.microsoft, run unchanged by the project's onnxruntime in the same replay code. Dequantised Quark weights vs the fp32 weights, worst Gemm: quark-a8w8 s0 0.500, quark-a8w8 s1 0.500, quark-a8w8 s2 0.499, quark-a16w16 s0 0.498, quark-a16w16 s1 0.499, quark-a16w16 s2 0.500 weight steps (≤ 0.5 = rounding only, i.e. the default cross-layer equalisation did not transform the weights).

## 5. Notes and deviations from the wording of §37.1

* **Calibration set.** §37.1 describes the step-7b calibration set as "1,024 real rows of the gate profiles". The 7b calibration set is the 4,096 training-pool rows above (1,024 of them the top-2 % pm stratum); the 1,024 gate-profile rows are 7b's held-out check set (`eval_samples.npz`, 7b §6). The binding clause "the step-7b calibration set unchanged" was followed: every build here, ORT and Quark, is calibrated on `calib.npz`; no gate-profile row was used for calibration.
* **fp32 files of seeds 1–2.** §37.1 names `reports/export/sfan_v3d_s{seed}_fp32.onnx`; only seed 0 is there. Seeds 1–2 are the step-7b export-stage files (`models/export/`), re-exported here byte-identically and copied with their 7b `.meta.json` to `reports/export/step17/`.
* **Zero points.** a16w16 weights (and int32 biases) have zero point 0 (symmetric); its int16 activations keep the asymmetric MinMax ranges of the a16w8 recipe (`ActivationSymmetric` False), so activation zero points are not 0, exactly as in the 7b a16w8 files.
* **quark-a8w8 is not the 7b int8 recipe:** Quark's `A8W8` uses symmetric int8 activations and per-tensor weights (7b: asymmetric activations, per-channel weights, input overrides). It is the engine's own int8 configuration, read as the cross-check it was registered as.
* **Cost.** 77 s of replays per build and seed on the Mac CPU (14 replays, 363,244 steps), not the ≈ 15 min of §37.1.
* Not done here (not this block): the Developer Cloud `analyze` of the a16w16 / a16w8 files (§37.1 d) and the conditional a16w8 QAT rung (§37.1 e). [Both done later the same day: §37.1 d in §6 below (Developer Cloud); §37.1 e in §7 below and the last row of §1 (a16w8 QAT, seed 0: fail on ‖Δŷ‖, 0.350 K on 53 / lsq).]
* Nothing adopted; no row enters the published-numbers comparison; the deployed build stays `m55_fp32`.

## 6. Reproduce

```bash
python -I scripts/17_quant_ladder.py build --quark-python <venv>/bin/python --quark-workdir <scratch>
python -I scripts/17_quant_ladder.py gate
python -I scripts/17_quant_ladder.py render
python -I -m pytest -q -p no:cacheprovider tests/test_step17_quant.py
```

## 6. the specification d — the toolchain's answer (ST Edge AI Developer Cloud, Core 4.1.0-20707; added after the gate render; records in `reports/export/step17/devcloud_a16w16_s0_analyze.txt` and `devcloud_a16w8_s1_analyze.txt`)

Both int16-activation files are imported by the Developer Cloud as model type `STAI_FORMAT_S16` and are accepted by `stedgeai analyze` on both paths. The analyzer's figures (the board runs of the benchmark step were not made; the earlier int8 probes of step 7 cover the farm):

| file | path | target | macc | weights | activations | FLASH total (RT + weights) | RAM total | epochs |
|---|---|---|---:|---:|---:|---:|---:|---|
| a16w16 (seed 0) | Neural-ART (`--st-neural-art`, epoch controller on) | stm32n6npu | 1,197 | 2,754 B (int16, −43.6 % vs float) | 256 B | 54,736 B (RT 51,982) | 285 B | 23: 4 EC (hardware) + 19 SW (DequantizeLinear / Tanh(float) / Sigmoid(float) / QuantizeLinear) |
| a16w16 (seed 0) | M55 only (`--target stm32n6`) | stm32n6 | 2,206 | 4,880 B (dequantized to float) | 292 B | 14,204 B (Cloud table; RT ≈ 8 KiB) | 624 B | software only |
| a16w8 (seed 1) | Neural-ART | stm32n6npu | 1,197 | 1,586 B (int8) | 256 B | 53,914 B (RT 52,328) | 285 B | 23: 4 EC + 19 SW, the same table |
| a16w8 (seed 1) | M55 only | stm32n6 | 2,206 | 4,880 B (dequantized to float) | 292 B | 12,822 B (RT 7,942) | 624 B | software only |

Reading. On the Neural-ART path the four Gemm layers compile to four epoch-controller blobs whose input and output buffers are `STAI_FORMAT_S16` (the int16 activations are accepted at the hardware epochs; the weights keep their 2- or 1-byte width), while every QuantizeLinear / DequantizeLinear and every tanh / sigmoid runs as a float software epoch on the M55; the 19 software epochs are the cost of the int16 ladder on this graph. On the M55-only path the Q/DQ file is executed as float with int16 inputs and outputs, so it offers nothing over `m55_fp32` (the same 1,220 float items). The deployed build stays `m55_fp32` (the decision fixed). Because (d) shows int16 activations accepted on the Neural-ART path, the conditional rung (e), an int16-activation QAT of the a16w8 build with the 7c recipe, is due.

## 7. the specification e — the a16w8 QAT rung (seed 0; appended by `scripts/17_quant_ladder.py render --append-build qat-a16w8`; records in `reports/export/step17/qat_a16w8/`)

**Row** (appended as the last row of the §1 table): | a16w8 QAT (7c recipe, int16 activations), seed 0 | onnxruntime | int8 per channel / int16 | 0 | 17 (e) | 0.058 | 0.350 | 0.054 | ok | x | ok | ok | **fail (‖Δŷ‖)** | 0.25/0.12/0.22 | 0.023 | 16,700 |

**Recipe.** The step-7c recipe of its default full-scope tag `full_int8_frozen` (`scripts/07_qat.py`), unchanged except the activation grid: the base run `sfan__v3-dense__C__oracle__dg-slew1__s0`; fake quantisation at the 16 activation points of the step-7b `a16_full_minmax` file (int16, asymmetric, its MinMax scale / zero point, frozen); weights int8 per channel (max|W|/127, recomputed every call), biases int32 (ORT's rule); 50 epochs, V1 loss fully ramped (`set_epoch(800 + e)`), AdamW, cosine 3e-4 → 1e-5 (dynamics 1e-03 → 3.3e-05), EMA 0.99, clip 1.0, 8 lanes of full profiles, the 7c augmentation, oracle-init training, best epoch on profile 71 (cold, fake quantisation on), seed 0, 2 threads. Export: fp32 cell → `quant_pre_process` → the `quantize_qdq_a16(..., 'a16w8')` call with every activation pinned to the training (scale, zero point) (`qat.quantize_a16_pinned`), calibration rows `calib.npz` (the 7b set). Before the run, the 8-bit 7c tag `full_int8_frozen` was re-run for one epoch in a scratch folder with the current code (the cosine schedule is per epoch, so epoch 0 runs at the full learning rate as in 7c): epoch-0 training loss 4.206854909658432, start scores 3.447052 (fake quant) / 3.259409 (float), equal to the digit to the 7c record (`models/export/qat/full_int8_frozen/train.json`); the 7c recipe is reproduced by the current code.

**Training.** 50 epochs in 201 s (3.4 min; median 3.9 s per epoch) on the Mac CPU, 2 torch threads, shared with a concurrent CPU job; validation score (1.5 × robust L∞ after burn-in, profile 71, cold) at the start 3.338 with fake quantisation (the 7b a16w8 cell), float base 3.259; best epoch 34, score 3.245. Log `reports/export/step17/qat_a16w8/train_log.csv`, record `train.json`.

**File.** `reports/export/step17/qat_a16w8/sfan_v3d_s0_qat_a16w8.onnx`, 16,700 B (7b a16w8 16,700 B; fp32 cell 8,047 B); Q/DQ table `sfan_v3d_s0_qat_a16w8_qdq_table.txt` (rows not ok: 0); the same Q/DQ structure, op histogram and zero-point dtypes as the 7b a16w8 file (yes; activation:int16:per-tensor ×32, bias:int32:per-channel ×6, bias:int32:per-tensor ×1, weight:int8:per-channel ×6, weight:int8:per-tensor ×1); activation (scale, zero point) equal to the training ones (yes) and, the scales being frozen, to the 7b file's (yes); weight scales widened by ORT: 0.

**Training graph against the file** (7c's check). Every quantised constant of the file equals the fake-quant cell's bit for bit (dequantised weights and int32 biases of the 7 Gemms: max |Δ| 0); every activation quantiser rounds as ORT's: on ORT's own tensors of the 1,024 held-out rows, 0 of 182,272 QuantizeLinear outputs differ from round(x / s) + z (torch's reciprocal multiplication would differ on 24: hence the division in `qat.DivFixedQParamsFakeQuantize` at 16 bits); the pinned route on the base weights reproduces the 7b a16w8 file byte for byte (yes). **Not bit for bit at the outputs:** the float arithmetic between quantisers differs by float32 rounding (Gemm accumulation order, MLAS tanh / sigmoid against torch's; max |Δ| 9.5e-07 on ORT's inputs), which on the 256× finer int16 grid flips 66 of the following roundings on the 1,024 rows; the cell outputs then differ by P ≤ 3 / 3 LSB on 16 / 66 rows, g ≤ 1 / 4 LSB on 17 / 33 rows, rho ≤ 2 / 6 LSB on 9 / 33 rows (held-out 1,024 / calibration 4,096 rows; μ identical). At int8 (7c) the same float differences never crossed a rounding boundary. The direct classic export is not available at 16 bits (the exporter's fake-quant symbolic is 8-bit only); the override route is the 7c gate route.

**Gate** (the specification §7 unchanged; 14 replays, ORT `ORT_DISABLE_ALL` + numpy fp64 M55 update with the QAT model's constants, as 7c). Worst over the 14 replays, K:

| reference | worst ΔL∞ | worst ‖Δŷ_pm‖∞ | worst trend | ΔL∞ | ‖Δŷ‖ | trend | growth | **gate** | worst profile | mean \|Δŷ_pm\| |
|---|---:|---:|---:|---|---|---|---|---|---|---:|
| **original fp32** (the row) | 0.058 | 0.350 | 0.054 | ok | x | ok | ok | **fail (‖Δŷ‖)** | 53/oracle | 0.023 |
| own float (the QAT weights, fake quant off) | 0.067 | 0.215 | 0.046 | ok | ok | ok | ok | **PASS** | 53/oracle | 0.033 |
| QAT float vs original fp32 (no quantisation) | 0.064 | 0.145 | 0.062 | ok | ok | ok | ok | **PASS** | 53/oracle | 0.020 |
| limits | ≤ 0.2 | ≤ 0.3 | ≤ 0.1 | | | | | | | |

Per profile against the original fp32 (‖Δŷ_pm‖∞ / OLS trend × duration / ΔL∞, K, oracle (lsq) / cold; * = that criterion failed on that replay):

| | 16 | 20 | 48 | 53 | 60 | 58 | 71 |
|---|---|---|---|---|---|---|---|
| ‖Δŷ_pm‖∞ | 0.065 / 0.070 | 0.070 / 0.073 | 0.038 / 0.035 | 0.350* / 0.058 | 0.074 / 0.076 | 0.067 / 0.064 | 0.038 / 0.040 |
| trend | -0.017 / -0.002 | -0.014 / -0.006 | -0.040 / -0.018 | -0.049 / -0.017 | -0.010 / -0.016 | -0.054 / -0.046 | -0.031 / -0.029 |
| ΔL∞ | 0.011 / 0.016 | 0.058 / 0.013 | 0.010 / 0.014 | 0.055 / 0.005 | 0.010 / 0.007 | 0.008 / 0.009 | 0.009 / 0.012 |

Reference re-checked: the original fp32 cell replayed here reproduces the stored 7b replay to 7.6e-06 K (14 replays); the QAT fp32 cell replay equals the QAT model's `forward_profiles` in float64 to 4.6e-06 K. Gate wall time 44 s.

**Accuracy parity on test G** (7c §7; pooled pm MSE and per-profile L∞ against the original fp32 replay; limits ΔMSE ≤ +0.05 K², every ΔL∞ ≤ +0.2 K; 'int8' in the record = the quantised a16w8 cell):

| build | oracle ΔMSE / worst ΔL∞ | cold ΔMSE / worst ΔL∞ | parity |
|---|---|---|---|
| QAT float (fake quant off) | +0.012 / +0.064 | -0.012 / +0.011 | pass |
| QAT a16w8 (the file) | -0.007 / +0.055 | -0.000 / +0.016 | pass |
| original fp32 (pooled MSE, K²) | 0.833 | 7.691 | |

**Reading, as fixed.** One seed is registered for (e), so the verdict is a seed-0 verdict: **fail (‖Δŷ‖)** against the original fp32 (the a16w8 PTQ row of the same seed, 7b: 0.088 / 0.253 / 0.107, fail (trend)); the gate's pass rule (every profile of every seed) cannot be read on one seed. Failing replay(s): 53/oracle (‖Δŷ‖ 0.350, ΔL∞ 0.055, trend -0.049 K); every other replay ≤ 0.076 K. Against its own float model the file is within 0.215 K (53/oracle; PASS), and the fine-tune alone moved the float function by up to 0.145 K from the original (53/oracle); the 37.1 addendum found the int16 floor on 53 / lsq (seed 0) for every int16 PTQ build (0.245–0.253 K). Nothing is adopted; the deployed build stays `m55_fp32` (§37.1).

**How the row was appended (the one-read rule).** The gate of this build was run once (`gate --append-build qat-a16w8`, which refuses once `reports/export/step17/qat_a16w8/gate.json` exists) and wrote only that file; the ladder's `reports/export/step17/build.json` and `gate.json` were checked byte-identical before and after every append stage (md5 `build.json` 6541b46b…, `gate.json` df67a503…). `render --append-build` loaded `reports/step17_quant_ladder.json` (which round-trips byte for byte), refused if a row of this build or label existed, appended one row to `rows` and one record to a new key `appended`, and checked that every other key and the 22 earlier rows are equal to the loaded ones; in this markdown it inserted the one table line above `| limits |` in §1 and added this section, and checked that removing those lines gives the previous file byte for byte (previous md5 json 765fc9eb…, md d8009777…). A second append is refused.
