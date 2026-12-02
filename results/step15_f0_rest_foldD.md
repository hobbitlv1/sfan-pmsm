# Step 15 R-B2: the rest-trained start rule on fold D

<!-- foldD:begin -->
Fold-D read (`scripts/15_f0_rest.py test-read-d`, done once): variants `v3d-v1`, `v3d-rpos`, seeds 0, 1, 2, the eight D sessions 11, 18, 32, 41, 46, 47, 64, 73; lsq = `oracle`, cold = `cold`, f0-rest = `oracle-f0rest`; mean ± sd over the seeds (ddof 0); the decision is the §34 larger-sd rule.

Readings fixed in code before the read: (1) first-20-min max |e| = robust convention of `saved_state.window_metrics` (med5 reference, spike-masked): the nan-aware max of the w0-1, w1-5, w5-20 robust maxima (= the [0, 20) min window); (2) first-20-min MAE = plain MAE over every sample of [0, 20) min (2,400 samples; the whole session when shorter), pooled sample-weighted; (3) 0.25 Hz = the B' convention: `evaluate.evaluate_predictions(..., decimate_splits={'test': 8})` on the stored y / yhat (non-overlapping 8-sample block means of label and prediction), `headline_row(summary, 'test@0.25Hz')`; (4) nothing to fix (D1) = on every D session lsq's seed-mean first-20-min max |e| <= its seed-mean robust max after the burn-in; sessions shorter than the burn-in (rbi NaN) skipped and listed; a NaN first-20-min max fails it; (5) a non-finite comparison (n/a) fails every gate; (6) stator-only D3 failure = D1, D2, D4 pass, both pm D3 keys not worse, D3 fails on a 4-target key (owner's judgment, never a pre-registered pass); (7) adopt = both variants read and passing D1-D4; combined stator-only flag = not adopted and each variant either passing or failing with a stator-only D3 failure.

**Table T1-D. Fold D, the eight test sessions pooled, per variant and start**

| variant | start | pm MSE [K²] | pm L∞ [K] | pm robust >20 min max / mean [K] | 4-target MSE [K²] | 4-target L∞ [K] | first-20-min pm MAE [K] | pm MSE 0.25 Hz [K²] | 4-target MSE 0.25 Hz [K²] | 4-target L∞ 0.25 Hz [K] |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v3d-v1` | lsq | 0.98 ± 0.07 | 5.74 ± 0.32 | 3.28 ± 0.27 / 2.01 ± 0.13 | 1.063 ± 0.059 | 8.42 ± 1.83 | 0.97 ± 0.03 | 0.98 ± 0.07 | 1.058 ± 0.059 | 8.27 ± 1.89 |
|  | cold | 9.67 ± 0.23 | 30.58 ± 0.24 | 4.38 ± 0.30 / 2.69 ± 0.10 | 3.762 ± 0.086 | 30.58 ± 0.24 | 4.48 ± 0.05 | 9.67 ± 0.23 | 3.757 ± 0.086 | 29.89 ± 0.30 |
|  | **f0-rest** | 0.74 ± 0.02 | 4.20 ± 0.15 | 2.84 ± 0.12 / 1.91 ± 0.10 | 0.908 ± 0.044 | 8.64 ± 1.81 | 0.76 ± 0.01 | 0.74 ± 0.02 | 0.903 ± 0.044 | 8.54 ± 1.80 |
| `v3d-rpos` | lsq | 1.03 ± 0.08 | 5.66 ± 0.31 | 3.38 ± 0.32 / 2.00 ± 0.11 | 1.087 ± 0.032 | 8.28 ± 1.86 | 0.98 ± 0.03 | 1.02 ± 0.08 | 1.082 ± 0.032 | 8.16 ± 1.88 |
|  | cold | 9.81 ± 0.25 | 30.60 ± 0.28 | 4.56 ± 0.34 / 2.70 ± 0.09 | 3.807 ± 0.074 | 30.60 ± 0.28 | 4.51 ± 0.05 | 9.80 ± 0.25 | 3.802 ± 0.074 | 29.90 ± 0.34 |
|  | **f0-rest** | 0.78 ± 0.03 | 4.07 ± 0.09 | 2.92 ± 0.30 / 1.89 ± 0.08 | 0.923 ± 0.026 | 8.47 ± 1.85 | 0.73 ± 0.02 | 0.77 ± 0.03 | 0.917 ± 0.026 | 8.37 ± 1.85 |

**Table T2-D (v3d-v1). pm per session [K]**: raw L∞, first-20-min robust max |e| and robust max after the 20-min burn-in (rbi; – for a session shorter than the burn-in)

| session | start class | h | lsq L∞ | lsq first-20 max | lsq rbi | cold L∞ | cold first-20 max | cold rbi | **f0-rest** L∞ | **f0-rest** first-20 max | **f0-rest** rbi |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | near_coolant | 1.10 | 1.78 ± 0.17 | 1.07 ± 0.17 | 1.78 ± 0.17 | 5.69 ± 0.01 | 5.69 ± 0.01 | 2.96 ± 0.13 | 1.83 ± 0.24 | 1.46 ± 0.08 | 1.82 ± 0.24 |
| 18 | near_coolant | 5.24 | 1.64 ± 0.20 | 0.64 ± 0.15 | 1.63 ± 0.20 | 4.88 ± 0.02 | 4.88 ± 0.02 | 2.84 ± 0.20 | 1.66 ± 0.15 | 1.28 ± 0.22 | 1.62 ± 0.18 |
| 32 | near_coolant | 2.91 | 2.17 ± 0.13 | 1.79 ± 0.43 | 1.99 ± 0.18 | 2.12 ± 0.04 | 1.89 ± 0.26 | 1.94 ± 0.11 | 2.09 ± 0.12 | 1.83 ± 0.37 | 1.95 ± 0.18 |
| 41 | hot_coolant | 2.32 | 3.30 ± 0.27 | 1.33 ± 0.16 | 3.28 ± 0.27 | 10.12 ± 0.16 | 10.12 ± 0.16 | 4.38 ± 0.30 | 2.86 ± 0.12 | 0.87 ± 0.26 | 2.84 ± 0.12 |
| 46 | hot_coolant | 0.30 | 4.66 ± 0.98 | 4.16 ± 1.09 | – | 8.27 ± 0.57 | 8.02 ± 0.45 | – | 4.04 ± 0.15 | 3.49 ± 0.14 | – |
| 47 | warm | 0.30 | 5.41 ± 0.50 | 4.44 ± 0.44 | – | 30.58 ± 0.24 | 30.06 ± 0.25 | – | 4.20 ± 0.15 | 2.99 ± 0.15 | – |
| 64 | near_coolant | 0.87 | 2.63 ± 0.64 | 2.39 ± 0.66 | 1.35 ± 0.25 | 2.31 ± 0.04 | 1.91 ± 0.20 | 1.74 ± 0.28 | 2.40 ± 0.48 | 2.10 ± 0.42 | 1.23 ± 0.13 |
| 73 | near_coolant | 2.33 | 2.35 ± 0.12 | 1.05 ± 0.21 | 2.02 ± 0.20 | 2.47 ± 0.08 | 1.61 ± 0.26 | 2.25 ± 0.07 | 2.37 ± 0.08 | 1.08 ± 0.06 | 2.01 ± 0.20 |

**Table T2-D (v3d-rpos). pm per session [K]**: raw L∞, first-20-min robust max |e| and robust max after the 20-min burn-in (rbi; – for a session shorter than the burn-in)

| session | start class | h | lsq L∞ | lsq first-20 max | lsq rbi | cold L∞ | cold first-20 max | cold rbi | **f0-rest** L∞ | **f0-rest** first-20 max | **f0-rest** rbi |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | near_coolant | 1.10 | 1.68 ± 0.16 | 1.02 ± 0.15 | 1.68 ± 0.16 | 5.66 ± 0.01 | 5.66 ± 0.01 | 2.85 ± 0.15 | 1.70 ± 0.22 | 1.36 ± 0.03 | 1.70 ± 0.22 |
| 18 | near_coolant | 5.24 | 1.67 ± 0.18 | 0.65 ± 0.27 | 1.66 ± 0.18 | 4.84 ± 0.01 | 4.84 ± 0.01 | 2.95 ± 0.23 | 1.72 ± 0.13 | 1.24 ± 0.31 | 1.65 ± 0.17 |
| 32 | near_coolant | 2.91 | 2.25 ± 0.17 | 1.93 ± 0.43 | 1.92 ± 0.02 | 2.16 ± 0.12 | 2.01 ± 0.26 | 1.87 ± 0.07 | 2.20 ± 0.07 | 1.98 ± 0.37 | 1.88 ± 0.02 |
| 41 | hot_coolant | 2.32 | 3.41 ± 0.32 | 1.39 ± 0.20 | 3.38 ± 0.32 | 10.10 ± 0.19 | 10.10 ± 0.19 | 4.56 ± 0.34 | 2.95 ± 0.30 | 0.93 ± 0.27 | 2.92 ± 0.30 |
| 46 | hot_coolant | 0.30 | 4.56 ± 0.96 | 4.12 ± 1.11 | – | 8.61 ± 0.73 | 8.32 ± 0.58 | – | 4.00 ± 0.15 | 3.44 ± 0.12 | – |
| 47 | warm | 0.30 | 5.39 ± 0.50 | 4.45 ± 0.43 | – | 30.60 ± 0.28 | 30.07 ± 0.29 | – | 3.93 ± 0.07 | 2.71 ± 0.07 | – |
| 64 | near_coolant | 0.87 | 2.67 ± 0.72 | 2.42 ± 0.77 | 1.31 ± 0.24 | 2.34 ± 0.09 | 1.96 ± 0.24 | 1.76 ± 0.32 | 2.31 ± 0.42 | 2.01 ± 0.37 | 1.19 ± 0.11 |
| 73 | near_coolant | 2.33 | 2.33 ± 0.14 | 1.03 ± 0.28 | 2.03 ± 0.21 | 2.43 ± 0.11 | 1.59 ± 0.23 | 2.21 ± 0.05 | 2.36 ± 0.10 | 1.09 ± 0.08 | 2.03 ± 0.23 |

**Table T3-D. The pre-registered gates D1–D4 per variant, f0-rest vs that variant's own lsq** (Δ = f0-rest − lsq, seed means; threshold = the larger seed sd)

D1 pooled pm raw L∞ better than lsq; indistinguishable passes only with nothing to fix; D2 pooled first-20-min pm MAE better or indistinguishable; D3 pm and 4-target pooled MSE at 2 Hz and 0.25 Hz not worse; D4 4-target raw L∞ (2 Hz) not worse.

| variant | gate | value | f0-rest | lsq | Δ | threshold | verdict | pass |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `v3d-v1` | D1 | linf_max | 4.20 ± 0.15 | 5.74 ± 0.32 | -1.535 | 0.317 | better (better than lsq) | PASS |
|  | D2 | first20_mae | 0.76 ± 0.01 | 0.97 ± 0.03 | -0.209 | 0.031 | better | PASS |
|  | D3 | pooled_mse | 0.74 ± 0.02 | 0.98 ± 0.07 | -0.241 | 0.069 | better | PASS |
|  | D3 | t4_pooled_mse | 0.908 ± 0.044 | 1.063 ± 0.059 | -0.155 | 0.059 | better | PASS |
|  | D3 | pooled_mse_025 | 0.74 ± 0.02 | 0.98 ± 0.07 | -0.241 | 0.068 | better | PASS |
|  | D3 | t4_pooled_mse_025 | 0.903 ± 0.044 | 1.058 ± 0.059 | -0.155 | 0.059 | better | PASS |
|  | D3 | all four |  |  |  |  | worse / n/a: none | PASS |
|  | D4 | t4_linf_max | 8.64 ± 1.81 | 8.42 ± 1.83 | 0.226 | 1.834 | indistinguishable | PASS |
|  | all | D1–D4 |  |  |  |  | stator-only D3 failure: no | PASS |
| `v3d-rpos` | D1 | linf_max | 4.07 ± 0.09 | 5.66 ± 0.31 | -1.595 | 0.310 | better (better than lsq) | PASS |
|  | D2 | first20_mae | 0.73 ± 0.02 | 0.98 ± 0.03 | -0.243 | 0.033 | better | PASS |
|  | D3 | pooled_mse | 0.78 ± 0.03 | 1.03 ± 0.08 | -0.249 | 0.078 | better | PASS |
|  | D3 | t4_pooled_mse | 0.923 ± 0.026 | 1.087 ± 0.032 | -0.164 | 0.032 | better | PASS |
|  | D3 | pooled_mse_025 | 0.77 ± 0.03 | 1.02 ± 0.08 | -0.249 | 0.078 | better | PASS |
|  | D3 | t4_pooled_mse_025 | 0.917 ± 0.026 | 1.082 ± 0.032 | -0.164 | 0.032 | better | PASS |
|  | D3 | all four |  |  |  |  | worse / n/a: none | PASS |
|  | D4 | t4_linf_max | 8.47 ± 1.85 | 8.28 ± 1.86 | 0.191 | 1.862 | indistinguishable | PASS |
|  | all | D1–D4 |  |  |  |  | stator-only D3 failure: no | PASS |

**Table T3b-D. D1's "nothing to fix" condition on lsq** (seed means; it decides D1 only when D1 is indistinguishable)

| variant | session | lsq first-20-min max [K] | lsq rbi [K] | status |
| --- | --- | ---: | ---: | --- |
| `v3d-v1` | 11 | 1.07 | 1.78 | ok |
|  | 18 | 0.64 | 1.63 | ok |
|  | 32 | 1.79 | 1.99 | ok |
|  | 41 | 1.33 | 3.28 | ok |
|  | 46 | 4.16 | – | skipped (shorter than the burn-in) |
|  | 47 | 4.44 | – | skipped (shorter than the burn-in) |
|  | 64 | 2.39 | 1.35 | violated |
|  | 73 | 1.05 | 2.02 | ok |
|  | nothing to fix |  |  | no (6 sessions evaluated; skipped 46, 47) |
| `v3d-rpos` | 11 | 1.02 | 1.68 | ok |
|  | 18 | 0.65 | 1.66 | ok |
|  | 32 | 1.93 | 1.92 | violated |
|  | 41 | 1.39 | 3.38 | ok |
|  | 46 | 4.12 | – | skipped (shorter than the burn-in) |
|  | 47 | 4.45 | – | skipped (shorter than the burn-in) |
|  | 64 | 2.42 | 1.31 | violated |
|  | 73 | 1.03 | 2.03 | ok |
|  | nothing to fix |  |  | no (6 sessions evaluated; skipped 46, 47) |

**Table T4-D. Combined verdict** (the rule becomes the declared comparable start rule only if D1–D4 hold on both variants)

| variant | D1 | D2 | D3 | D4 | all four | stator-only D3 failure | outcome |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `v3d-v1` | PASS | PASS | PASS | PASS | PASS | no | pass |
| `v3d-rpos` | PASS | PASS | PASS | PASS | PASS | no | pass |
| **both** |  |  |  |  | **adopt** | no | **adopted: D1-D4 hold on both variants (pre-registered pass)** |

**Table T5-D. f0 trainings and checks**

| f0 | samples (at t0 = 0) | training profiles | excluded | params | train time [s] | lsq re-run vs stored [K] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| sfan__v3d-v1__D__oracle__dg-slew1__s0__dense5-sp-rest | 14603 (4838) | 59 | 11 18 32 41 46 47 64 73 | 443 | 690 | 8.4e-05 |
| sfan__v3d-v1__D__oracle__dg-slew1__s1__dense5-sp-rest | 14603 (4838) | 59 | 11 18 32 41 46 47 64 73 | 443 | 699 | 6.1e-05 |
| sfan__v3d-v1__D__oracle__dg-slew1__s2__dense5-sp-rest | 14603 (4838) | 59 | 11 18 32 41 46 47 64 73 | 443 | 699 | 1.6e-04 |
| sfan__v3d-rpos__D__oracle__dg-slew1__s0__dense5-sp-rest | 14603 (4838) | 59 | 11 18 32 41 46 47 64 73 | 443 | 566 | 6.1e-05 |
| sfan__v3d-rpos__D__oracle__dg-slew1__s1__dense5-sp-rest | 14603 (4838) | 59 | 11 18 32 41 46 47 64 73 | 443 | 565 | 7.6e-05 |
| sfan__v3d-rpos__D__oracle__dg-slew1__s2__dense5-sp-rest | 14603 (4838) | 59 | 11 18 32 41 46 47 64 73 | 443 | 567 | 6.9e-05 |

Checks over the 18 folders read: recomputed per-session metrics vs `per_profile.csv` max 0.0e+00; cached rotor label vs stored y max 0.0e+00 K; headline fields of `metrics.json` vs recomputed from `preds.npz` max 0.0e+00; lsq re-run tolerance 0.05 K.

<!-- foldD:end -->
