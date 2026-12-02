# Step 20: the retrained GRU out of fold on the 33 RWTH cv cycles

Written by `scripts/20_rwth_oof.py collect` (git 4914b4a942424c3509dc7c67515c18a104c11c12). GRU runs: `reports/runs/step20/rwth` (30); SFAN runs: `reports/runs/step12/rwth` (15, `v3d-rwth-A`, lsq start = the `oracle` folders, used as stored). Cycles 32 and 34 (role hpo) are not read: every stored array goes through a reader that refuses the role hpo and cycles 32 / 34.

GRU device (all 30 runs): **cuda**, cuda: NVIDIA GeForce RTX 4070 SUPER; 1 thread(s) per run.

## Outcome (derived mechanically)

**does not hold**: the lead does not hold out of fold: the lead on cycles 32 and 34 is a property of those two cycles; the wording of the paper is the authors' decision.
- GRU ref: pooled-MAE verdict indistinguishable, cycle-paired interval includes zero -> holds: no; level-spread ratio 1.039 (< 0.8: no)
- GRU hpobest: pooled-MAE verdict better, cycle-paired interval includes zero -> holds: no; level-spread ratio 0.956 (< 0.8: no)
- Note: hpobest: pooled MAE 'better' but the cycle-paired interval includes zero: the pooled lead is not confirmed cycle by cycle; counted as not holding

## Signal 1: pooled over the 33 held-out cycles (rotor, K / K²; seed mean ± sd, ddof 0)

| row | MAE | MSE | RMSE | worst case |
|---|---|---|---|---|
| SFAN v3d-rwth-A (stored, lsq) | 1.355 ± 0.002 | 3.047 ± 0.095 | 1.745 ± 0.027 | 6.046 ± 0.322 |
| GRU ref | 1.323 ± 0.061 | 2.984 ± 0.306 | 1.725 ± 0.088 | 9.566 ± 2.291 |
| GRU hpobest | 1.294 ± 0.043 | 2.902 ± 0.146 | 1.703 ± 0.043 | 7.877 ± 0.576 |

Per seed (MAE / MSE / RMSE / worst case):

- SFAN v3d-rwth-A (stored, lsq): s0 1.353 / 2.914 / 1.707 / 5.758; s1 1.356 / 3.130 / 1.769 / 6.496; s2 1.357 / 3.097 / 1.760 / 5.883
- GRU ref: s0 1.266 / 2.663 / 1.632 / 7.497; s1 1.407 / 3.396 / 1.843 / 12.759; s2 1.295 / 2.894 / 1.701 / 8.441
- GRU hpobest: s0 1.244 / 2.708 / 1.646 / 7.380; s1 1.350 / 2.939 / 1.714 / 7.568; s2 1.290 / 3.059 / 1.749 / 8.684

Verdicts against SFAN (§34 rule: d = GRU - SFAN, threshold = the larger seed sd):

| row | MAE | MSE | RMSE | worst case |
|---|---|---|---|---|
| GRU ref | indistinguishable (d -0.033, thr 0.061) | indistinguishable (d -0.063, thr 0.306) | indistinguishable (d -0.020, thr 0.088) | worse (d 3.520, thr 2.291) |
| GRU hpobest | better (d -0.061, thr 0.043) | indistinguishable (d -0.145, thr 0.146) | indistinguishable (d -0.042, thr 0.043) | worse (d 1.832, thr 0.576) |

## Signal 2: cycle-paired MAE difference GRU - SFAN (each cycle one unit; percentile bootstrap, 10,000 resamples, seed 20261109, 95 %)

| row | mean difference (K) | 95 % interval | side | cycles GRU lower | cycles SFAN lower | ties |
|---|---|---|---|---|---|---|
| GRU ref | 0.032 | [-0.327, 0.374] | includes zero | 17 | 16 | 0 |
| GRU hpobest | -0.038 | [-0.396, 0.293] | includes zero | 15 | 18 | 0 |

## Signal 3: per-cycle level (mean residual per cycle, seed mean; sd over the 33 cycles, ddof 0)

| row | sd of the per-cycle mean residual (K) | ratio to SFAN | Pearson r with SFAN |
|---|---|---|---|
| SFAN v3d-rwth-A (stored, lsq) | 1.468 | 1 | 1 |
| GRU ref | 1.525 | 1.039 | 0.402 |
| GRU hpobest | 1.403 | 0.956 | 0.356 |

Per cycle (seed-mean rotor MAE and mean residual, K):

| cycle | fold | setpoint (°C) | duration (min) | MAE SFAN v3d-rwth-A (stored, lsq) | MAE GRU ref | MAE GRU hpobest | mean res. SFAN v3d-rwth-A (stored, lsq) | mean res. GRU ref | mean res. GRU hpobest |
|---|---|---|---|---|---|---|---|---|---|
| 1 | cv2 | 20 | 46.9 | 2.702 | 3.733 | 4.650 | 2.688 | 3.730 | 4.650 |
| 2 | cv4 | 20 | 36.2 | 0.514 | 1.507 | 0.938 | 0.346 | 1.440 | 0.830 |
| 3 | cv0 | 20 | 33.4 | 0.543 | 1.506 | 1.530 | 0.023 | -1.450 | -1.278 |
| 4 | cv4 | 20 | 25.2 | 1.111 | 0.880 | 1.226 | -0.954 | 0.770 | 1.005 |
| 5 | cv3 | 20 | 41.0 | 0.699 | 0.559 | 0.937 | 0.666 | 0.335 | 0.921 |
| 6 | cv2 | 20 | 27.3 | 1.435 | 1.291 | 0.958 | -1.414 | 0.123 | -0.712 |
| 7 | cv3 | 20 | 25.7 | 2.272 | 3.610 | 1.722 | -2.164 | -3.571 | -1.427 |
| 8 | cv0 | 20 | 85.6 | 0.951 | 1.687 | 1.539 | -0.139 | 1.662 | 1.426 |
| 9 | cv1 | 20 | 29.0 | 0.784 | 2.381 | 1.517 | -0.712 | -2.377 | -1.509 |
| 10 | cv2 | 40 | 17.3 | 1.108 | 2.196 | 1.626 | 0.071 | 2.128 | 1.456 |
| 11 | cv1 | 40 | 22.9 | 2.672 | 0.913 | 0.818 | 2.628 | -0.691 | -0.485 |
| 13 | cv0 | 40 | 31.4 | 1.441 | 1.144 | 1.425 | 1.355 | -0.960 | -1.168 |
| 15 | cv2 | 40 | 54.2 | 4.073 | 0.954 | 0.830 | 4.031 | 0.473 | 0.087 |
| 16 | cv3 | 40 | 53.7 | 1.617 | 1.341 | 1.538 | -0.648 | 1.228 | 1.440 |
| 17 | cv1 | 20 | 83.3 | 1.718 | 1.199 | 1.021 | -1.655 | -0.526 | -0.476 |
| 18 | cv0 | 30 | 13.0 | 1.404 | 0.812 | 1.083 | -1.261 | -0.160 | -0.421 |
| 19 | cv3 | 30 | 34.1 | 1.519 | 0.825 | 0.798 | 1.491 | -0.583 | -0.346 |
| 20 | cv3 | 30 | 102.7 | 1.098 | 1.552 | 1.768 | 1.022 | 1.541 | 1.739 |
| 21 | cv1 | 25 | 68.2 | 0.600 | 0.888 | 0.840 | 0.161 | -0.375 | -0.510 |
| 22 | cv0 | 30 | 74.7 | 0.776 | 1.173 | 1.291 | 0.007 | -0.531 | -0.216 |
| 24 | cv4 | 30 | 99.8 | 2.808 | 1.048 | 0.752 | 2.693 | 0.658 | -0.126 |
| 25 | cv1 | 35 | 64.8 | 0.721 | 1.335 | 1.410 | 0.567 | -1.317 | -1.279 |
| 26 | cv0 | 20 | 19.4 | 2.448 | 0.812 | 0.818 | -2.440 | -0.480 | -0.461 |
| 27 | cv4 | 25 | 88.6 | 0.508 | 2.312 | 1.978 | -0.175 | 2.311 | 1.978 |
| 28 | cv4 | 40 | 32.8 | 2.322 | 3.876 | 3.455 | -1.992 | -3.869 | -3.432 |
| 29 | cv2 | 30 | 192.0 | 1.117 | 0.925 | 0.944 | 1.000 | 0.099 | 0.257 |
| 30 | cv1 | 30 | 49.3 | 1.036 | 0.980 | 1.073 | -0.966 | -0.933 | -0.814 |
| 31 | cv2 | 30 | 44.9 | 0.964 | 1.216 | 2.027 | 0.923 | 1.153 | 2.027 |
| 33 | cv1 | 25 | 185.2 | 1.531 | 1.243 | 1.102 | 0.650 | -0.436 | -0.100 |
| 35 | cv0 | 25 | 71.9 | 0.946 | 1.062 | 0.989 | -0.922 | 0.580 | 0.686 |
| 36 | cv4 | 30 | 27.2 | 0.396 | 0.607 | 0.432 | 0.134 | -0.246 | 0.003 |
| 37 | cv3 | 25 | 98.1 | 1.050 | 0.753 | 0.849 | -0.860 | -0.287 | 0.411 |
| 38 | cv2 | 25 | 169.4 | 1.344 | 0.962 | 1.103 | -0.508 | 0.333 | 0.517 |

## Signal 4 (diagnostic): leave-one-cycle-out R² of the per-cycle mean residual (ridge 1.0, standardised features, unpenalised intercept; SST about the mean of the 33 cycles)

| row | (a) start offsets | (b) cycle-level input statistics |
|---|---|---|
| SFAN v3d-rwth-A (stored, lsq) | -0.206 | 0.045 |
| GRU ref | -0.196 | -0.515 |
| GRU hpobest | -0.153 | -0.602 |

(a) rotor0_minus_coolant0, stator0_minus_coolant0; (b) mean_abs_i, mean_i2, mean_abs_speed, mean_speed2, mean_abs_i_abs_speed, mean_coolant, sd_coolant, duration_h, share_abs_speed_lt_10 (raw cache values).

## GRU runs

| run | epochs run | best epoch | train time (s) | median epoch time (s) |
|---|---|---|---|---|
| gru__ref__rwthA-cv0__oracle__dg-slew2__s0 | 230 | 129 | 72 | 0.32 |
| gru__ref__rwthA-cv1__oracle__dg-slew2__s0 | 205 | 104 | 62 | 0.30 |
| gru__ref__rwthA-cv2__oracle__dg-slew2__s0 | 345 | 244 | 89 | 0.30 |
| gru__ref__rwthA-cv3__oracle__dg-slew2__s0 | 255 | 154 | 76 | 0.32 |
| gru__ref__rwthA-cv4__oracle__dg-slew2__s0 | 355 | 254 | 98 | 0.33 |
| gru__hpobest__rwthA-cv0__oracle__dg-slew2__s0 | 340 | 239 | 95 | 0.32 |
| gru__hpobest__rwthA-cv1__oracle__dg-slew2__s0 | 290 | 189 | 82 | 0.29 |
| gru__hpobest__rwthA-cv2__oracle__dg-slew2__s0 | 450 | 349 | 113 | 0.30 |
| gru__hpobest__rwthA-cv3__oracle__dg-slew2__s0 | 465 | 364 | 128 | 0.25 |
| gru__hpobest__rwthA-cv4__oracle__dg-slew2__s0 | 380 | 279 | 111 | 0.27 |
| gru__ref__rwthA-cv0__oracle__dg-slew2__s1 | 225 | 124 | 67 | 0.32 |
| gru__ref__rwthA-cv1__oracle__dg-slew2__s1 | 320 | 219 | 85 | 0.28 |
| gru__ref__rwthA-cv2__oracle__dg-slew2__s1 | 365 | 264 | 87 | 0.24 |
| gru__ref__rwthA-cv3__oracle__dg-slew2__s1 | 455 | 354 | 119 | 0.25 |
| gru__ref__rwthA-cv4__oracle__dg-slew2__s1 | 340 | 239 | 100 | 0.32 |
| gru__hpobest__rwthA-cv0__oracle__dg-slew2__s1 | 275 | 174 | 82 | 0.32 |
| gru__hpobest__rwthA-cv1__oracle__dg-slew2__s1 | 210 | 109 | 50 | 0.23 |
| gru__hpobest__rwthA-cv2__oracle__dg-slew2__s1 | 460 | 359 | 118 | 0.30 |
| gru__hpobest__rwthA-cv3__oracle__dg-slew2__s1 | 340 | 239 | 104 | 0.32 |
| gru__hpobest__rwthA-cv4__oracle__dg-slew2__s1 | 445 | 344 | 122 | 0.33 |
| gru__ref__rwthA-cv0__oracle__dg-slew2__s2 | 295 | 194 | 94 | 0.32 |
| gru__ref__rwthA-cv1__oracle__dg-slew2__s2 | 310 | 209 | 79 | 0.26 |
| gru__ref__rwthA-cv2__oracle__dg-slew2__s2 | 245 | 144 | 66 | 0.30 |
| gru__ref__rwthA-cv3__oracle__dg-slew2__s2 | 415 | 314 | 108 | 0.25 |
| gru__ref__rwthA-cv4__oracle__dg-slew2__s2 | 265 | 164 | 74 | 0.32 |
| gru__hpobest__rwthA-cv0__oracle__dg-slew2__s2 | 370 | 269 | 101 | 0.25 |
| gru__hpobest__rwthA-cv1__oracle__dg-slew2__s2 | 455 | 354 | 118 | 0.23 |
| gru__hpobest__rwthA-cv2__oracle__dg-slew2__s2 | 365 | 264 | 100 | 0.30 |
| gru__hpobest__rwthA-cv3__oracle__dg-slew2__s2 | 435 | 334 | 110 | 0.25 |
| gru__hpobest__rwthA-cv4__oracle__dg-slew2__s2 | 375 | 274 | 66 | 0.18 |

Definitions: the module docstring of `scripts/20_rwth_oof.py`. Nothing is adopted and no model changes in this step; nothing enters the paper without the authors' decision.
