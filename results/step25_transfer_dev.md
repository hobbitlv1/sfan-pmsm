# Step 25: the RWTH cross-validation pool of the headline-form twins (dev read, once)

Read once on host `windows-pc`, by `scripts/25_transfer_reads.py dev`; the marker `reports/step25_transfer_dev.read.json` was written before the first prediction file was opened. Twin runs `reports/runs/step25_transfer_rpos`, GRU runs of step 20 `reports/runs/step20/rwth` (unchanged). Cycles 32 and 34 were not read: every stored array went through `20_rwth_oof.GuardedNpz`, a cv-fold run gave its test split only and a fold-paper run its validation cycle only; no metrics.json of a twin was opened.

## Selection (twin arm against twin base, as the rule gives it)

**Selected for the single test read: v3d-rpos-rwth-S1S3.**

- v3d-rpos-rwth-A2 (base v3d-rpos-rwth-A): status **not_better**
- v3d-rpos-rwth-S3 (base v3d-rpos-rwth-S1): status **passes_not_read (the other S arm has the lower cv MSE)**
- v3d-rpos-rwth-S1S3 (base v3d-rpos-rwth-S1): status **passes**

## The development matrix of step 18 (`18_rwth_anchoring.dev_read` with the twin names)

## Step 18 development read

Runs root `reports/runs/step25_transfer_rpos/rwth`; cv folds cv0, cv1, cv2, cv3, cv4 x seeds [0, 1, 2] (15 runs per row); lsq = the 'oracle' folder of step 12. The fold-paper runs contribute their validation cycle 25 only; their test split was not loaded.

### cv pool (rotor over the test cycles of each fold; seed mean +- sd, ddof 0)

| variant | init | n | pooled MSE [K^2] | MAE [K] | Linf [K] | bias [K] | stator MAE [K] | stator bias [K] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v3d-rpos-rwth-A2 | lsq | 15 | 2.39 +- 0.69 | 1.21 +- 0.21 | 5.03 +- 0.64 | 0.22 +- 0.35 | 1.41 +- 0.30 | 0.05 +- 0.28 |
| v3d-rpos-rwth-A2 | cold | 15 | 5.15 +- 1.49 | 1.58 +- 0.25 | 15.80 +- 3.59 | -0.80 +- 0.47 | 1.74 +- 0.30 | -0.79 +- 0.27 |
| v3d-rpos-rwth-S3 | lsq | 15 | 0.88 +- 0.31 | 0.68 +- 0.07 | 4.06 +- 1.43 | 0.03 +- 0.21 | 1.43 +- 0.22 | 0.05 +- 0.34 |
| v3d-rpos-rwth-S3 | cold | 15 | 1.87 +- 0.49 | 0.78 +- 0.09 | 14.42 +- 3.10 | -0.30 +- 0.25 | 1.73 +- 0.22 | -0.56 +- 0.33 |
| v3d-rpos-rwth-S1S3 | lsq | 15 | 0.87 +- 0.39 | 0.66 +- 0.08 | 4.20 +- 1.77 | 0.07 +- 0.20 | 1.33 +- 0.20 | 0.14 +- 0.28 |
| v3d-rpos-rwth-S1S3 | cold | 15 | 1.82 +- 0.49 | 0.78 +- 0.10 | 14.22 +- 3.20 | -0.28 +- 0.24 | 1.56 +- 0.19 | -0.50 +- 0.35 |
| v3d-rpos-rwth-A | lsq | 15 | 2.96 +- 0.91 | 1.33 +- 0.21 | 5.25 +- 0.70 | 0.24 +- 0.43 | 1.55 +- 0.27 | 0.10 +- 0.36 |
| v3d-rpos-rwth-A | cold | 15 | 5.30 +- 1.67 | 1.68 +- 0.27 | 14.62 +- 3.12 | -0.79 +- 0.68 | 1.84 +- 0.28 | -0.65 +- 0.45 |
| v3d-rpos-rwth-S1 | lsq | 15 | 2.31 +- 0.47 | 1.24 +- 0.11 | 4.53 +- 0.64 | 0.14 +- 0.35 | 1.42 +- 0.32 | 0.06 +- 0.37 |
| v3d-rpos-rwth-S1 | cold | 15 | 5.12 +- 1.45 | 1.67 +- 0.27 | 14.22 +- 3.19 | -0.95 +- 0.50 | 1.78 +- 0.37 | -0.73 +- 0.31 |

### Rotor bias per coolant setpoint (cv test cycles; mean +- sd over fold x seed x cycle)

| variant | init | 20 degC | 25 degC | 30 degC | 35 degC | 40 degC |
| --- | --- | --- | --- | --- | --- | --- |
| v3d-rpos-rwth-A2 | lsq | -0.50 +- 1.53 (n 33) | -0.11 +- 0.68 (n 18) | 0.30 +- 1.01 (n 27) | 0.46 +- 0.49 (n 3) | 1.03 +- 1.81 (n 18) |
| v3d-rpos-rwth-A2 | cold | -2.39 +- 2.29 (n 33) | -0.67 +- 0.80 (n 18) | -0.72 +- 1.24 (n 27) | 0.45 +- 0.07 (n 3) | -0.27 +- 1.57 (n 18) |
| v3d-rpos-rwth-S3 | lsq | -0.00 +- 0.96 (n 33) | 0.13 +- 0.21 (n 18) | 0.07 +- 0.46 (n 27) | 0.16 +- 0.17 (n 3) | 0.02 +- 0.65 (n 18) |
| v3d-rpos-rwth-S3 | cold | -0.93 +- 0.80 (n 33) | -0.05 +- 0.16 (n 18) | -0.29 +- 0.52 (n 27) | 0.10 +- 0.09 (n 3) | -0.25 +- 0.49 (n 18) |
| v3d-rpos-rwth-S1S3 | lsq | 0.11 +- 1.03 (n 33) | 0.15 +- 0.22 (n 18) | 0.09 +- 0.40 (n 27) | 0.08 +- 0.04 (n 3) | 0.02 +- 0.72 (n 18) |
| v3d-rpos-rwth-S1S3 | cold | -0.96 +- 0.87 (n 33) | -0.03 +- 0.14 (n 18) | -0.24 +- 0.54 (n 27) | 0.08 +- 0.07 (n 3) | -0.31 +- 0.53 (n 18) |
| v3d-rpos-rwth-A | lsq | -0.52 +- 1.42 (n 33) | -0.27 +- 0.64 (n 18) | 0.56 +- 1.20 (n 27) | 0.57 +- 0.42 (n 3) | 0.91 +- 2.11 (n 18) |
| v3d-rpos-rwth-A | cold | -2.76 +- 2.28 (n 33) | -0.75 +- 0.75 (n 18) | -0.41 +- 1.26 (n 27) | 1.35 +- 0.28 (n 3) | 0.53 +- 1.67 (n 18) |
| v3d-rpos-rwth-S1 | lsq | -0.46 +- 1.32 (n 33) | -0.43 +- 0.48 (n 18) | 0.58 +- 0.97 (n 27) | 0.85 +- 0.04 (n 3) | 0.92 +- 1.77 (n 18) |
| v3d-rpos-rwth-S1 | cold | -2.96 +- 2.10 (n 33) | -1.05 +- 0.73 (n 18) | -0.46 +- 1.17 (n 27) | 1.00 +- 0.08 (n 3) | 0.28 +- 1.24 (n 18) |

### Fold paper, validation cycle 25 (35 degC; the only 35-degC cycle outside the test set)

| variant | init | rotor MAE [K] | rotor Linf [K] | rotor bias [K] | stator bias [K] |
| --- | --- | --- | --- | --- | --- |
| v3d-rpos-rwth-A2 | lsq | 0.48 +- 0.08 | 1.91 +- 0.23 | 0.11 +- 0.30 | 0.27 +- 0.14 |
| v3d-rpos-rwth-A2 | cold | 0.40 +- 0.04 | 2.39 +- 0.16 | -0.03 +- 0.05 | 0.36 +- 0.04 |
| v3d-rpos-rwth-S3 | lsq | 0.35 +- 0.01 | 1.81 +- 0.08 | 0.03 +- 0.05 | 0.25 +- 0.20 |
| v3d-rpos-rwth-S3 | cold | 0.41 +- 0.01 | 3.73 +- 0.02 | -0.02 +- 0.04 | 0.84 +- 0.07 |
| v3d-rpos-rwth-S1S3 | lsq | 0.41 +- 0.01 | 2.04 +- 0.06 | 0.10 +- 0.01 | 0.15 +- 0.12 |
| v3d-rpos-rwth-S1S3 | cold | 0.44 +- 0.02 | 3.78 +- 0.04 | 0.04 +- 0.02 | 0.92 +- 0.08 |
| v3d-rpos-rwth-A | lsq | 0.59 +- 0.19 | 2.10 +- 0.41 | 0.29 +- 0.37 | 0.44 +- 0.07 |
| v3d-rpos-rwth-A | cold | 0.73 +- 0.03 | 3.76 +- 0.03 | 0.66 +- 0.03 | 1.09 +- 0.15 |
| v3d-rpos-rwth-S1 | lsq | 0.59 +- 0.10 | 2.05 +- 0.23 | 0.47 +- 0.15 | 0.68 +- 0.42 |
| v3d-rpos-rwth-S1 | cold | 0.59 +- 0.01 | 3.74 +- 0.03 | 0.44 +- 0.04 | 1.27 +- 0.50 |

### Learned constants (fold paper, lsq-trained runs, per seed)

- v3d-rpos-rwth-A2: seed 0: t_amb_c 19.899, sigmoid_eta 0.225; seed 1: t_amb_c 19.909, sigmoid_eta 0.248; seed 2: t_amb_c 19.889, sigmoid_eta 0.237
- v3d-rpos-rwth-S3: seed 0: tau_inn_s 162.746, gain_at_phi0 0.839, gain_w_norm 0.842; seed 1: tau_inn_s 223.853, gain_at_phi0 0.806, gain_w_norm 0.697; seed 2: tau_inn_s 192.922, gain_at_phi0 0.828, gain_w_norm 0.701
- v3d-rpos-rwth-S1S3: seed 0: tau_inn_s 198.183, gain_at_phi0 0.870, gain_w_norm 0.761; seed 1: tau_inn_s 223.154, gain_at_phi0 0.843, gain_w_norm 0.692; seed 2: tau_inn_s 174.646, gain_at_phi0 0.908, gain_w_norm 0.925

### Selection

- v3d-rpos-rwth-A2: status **not_better**; base v3d-rpos-rwth-A; mse: indistinguishable (diff -0.575, threshold 0.910); linf: indistinguishable (diff -0.212, threshold 0.697); finite True
- v3d-rpos-rwth-S3: status **passes_not_read (the other S arm has the lower cv MSE)**; base v3d-rpos-rwth-S1; mse: better (diff -1.427, threshold 0.473); linf: indistinguishable (diff -0.465, threshold 1.430); stator_mae: indistinguishable (diff +0.005, threshold 0.316); finite True
- v3d-rpos-rwth-S1S3: status **passes**; base v3d-rpos-rwth-S1; mse: better (diff -1.444, threshold 0.473); linf: indistinguishable (diff -0.332, threshold 1.769); stator_mae: indistinguishable (diff -0.096, threshold 0.316); finite True

**Selected for the single test read (section 38.4): v3d-rpos-rwth-S1S3.**

## The out-of-fold comparison of step 20 (`20_rwth_oof.collect` with the twin row)

## Step 20: the retrained GRU out of fold on the 33 RWTH cv cycles

Written by `scripts/20_rwth_oof.py collect` (git cd9de0e32c05763fe1737b79fecf5859fcf59417). GRU runs: `reports/runs/step20/rwth` (30); SFAN runs: `reports/runs/step25_transfer_rpos/rwth` (15, `v3d-rpos-rwth-A`, lsq start = the `oracle` folders, used as stored). Cycles 32 and 34 (role hpo) are not read: every stored array goes through a reader that refuses the role hpo and cycles 32 / 34.

GRU device (all 30 runs): **cuda**, cuda: NVIDIA GeForce RTX 4070 SUPER; 1 thread(s) per run.

### Outcome (derived mechanically)

**does not hold**: the lead does not hold out of fold: the lead on cycles 32 and 34 is a property of those two cycles; the wording of the paper is the authors' decision.
- GRU ref: pooled-MAE verdict indistinguishable, cycle-paired interval includes zero -> holds: no; level-spread ratio 1.041 (< 0.8: no)
- GRU hpobest: pooled-MAE verdict better, cycle-paired interval includes zero -> holds: no; level-spread ratio 0.957 (< 0.8: no)
- Note: hpobest: pooled MAE 'better' but the cycle-paired interval includes zero: the pooled lead is not confirmed cycle by cycle; counted as not holding

### Signal 1: pooled over the 33 held-out cycles (rotor, K / K^2; seed mean +- sd, ddof 0)

| row | MAE | MSE | RMSE | worst case |
|---|---|---|---|---|
| SFAN v3d-rpos-rwth-A (stored, lsq) | 1.354 +- 0.006 | 3.038 +- 0.116 | 1.743 +- 0.034 | 6.019 +- 0.365 |
| GRU ref | 1.323 +- 0.061 | 2.984 +- 0.306 | 1.725 +- 0.088 | 9.566 +- 2.291 |
| GRU hpobest | 1.294 +- 0.043 | 2.902 +- 0.146 | 1.703 +- 0.043 | 7.877 +- 0.576 |

Per seed (MAE / MSE / RMSE / worst case):

- SFAN v3d-rpos-rwth-A (stored, lsq): s0 1.345 / 2.877 / 1.696 / 5.648; s1 1.360 / 3.149 / 1.775 / 6.515; s2 1.356 / 3.088 / 1.757 / 5.893
- GRU ref: s0 1.266 / 2.663 / 1.632 / 7.497; s1 1.407 / 3.396 / 1.843 / 12.759; s2 1.295 / 2.894 / 1.701 / 8.441
- GRU hpobest: s0 1.244 / 2.708 / 1.646 / 7.380; s1 1.350 / 2.939 / 1.714 / 7.568; s2 1.290 / 3.059 / 1.749 / 8.684

Verdicts against SFAN (section 34 rule: d = GRU - SFAN, threshold = the larger seed sd):

| row | MAE | MSE | RMSE | worst case |
|---|---|---|---|---|
| GRU ref | indistinguishable (d -0.031, thr 0.061) | indistinguishable (d -0.054, thr 0.306) | indistinguishable (d -0.017, thr 0.088) | worse (d 3.547, thr 2.291) |
| GRU hpobest | better (d -0.059, thr 0.043) | indistinguishable (d -0.136, thr 0.146) | indistinguishable (d -0.040, thr 0.043) | worse (d 1.859, thr 0.576) |

### Signal 2: cycle-paired MAE difference GRU - SFAN (each cycle one unit; percentile bootstrap, 10,000 resamples, seed 20261109, 95 %)

| row | mean difference (K) | 95 % interval | side | cycles GRU lower | cycles SFAN lower | ties |
|---|---|---|---|---|---|---|
| GRU ref | 0.032 | [-0.326, 0.373] | includes zero | 17 | 16 | 0 |
| GRU hpobest | -0.037 | [-0.394, 0.293] | includes zero | 15 | 18 | 0 |

### Signal 3: per-cycle level (mean residual per cycle, seed mean; sd over the 33 cycles, ddof 0)

| row | sd of the per-cycle mean residual (K) | ratio to SFAN | Pearson r with SFAN |
|---|---|---|---|
| SFAN v3d-rpos-rwth-A (stored, lsq) | 1.466 | 1 | 1 |
| GRU ref | 1.525 | 1.041 | 0.403 |
| GRU hpobest | 1.403 | 0.957 | 0.357 |

Per cycle (seed-mean rotor MAE and mean residual, K):

| cycle | fold | setpoint (degC) | duration (min) | MAE SFAN v3d-rpos-rwth-A (stored, lsq) | MAE GRU ref | MAE GRU hpobest | mean res. SFAN v3d-rpos-rwth-A (stored, lsq) | mean res. GRU ref | mean res. GRU hpobest |
|---|---|---|---|---|---|---|---|---|---|
| 1 | cv2 | 20 | 46.9 | 2.693 | 3.733 | 4.650 | 2.678 | 3.730 | 4.650 |
| 2 | cv4 | 20 | 36.2 | 0.517 | 1.507 | 0.938 | 0.348 | 1.440 | 0.830 |
| 3 | cv0 | 20 | 33.4 | 0.543 | 1.506 | 1.530 | 0.020 | -1.450 | -1.278 |
| 4 | cv4 | 20 | 25.2 | 1.114 | 0.880 | 1.226 | -0.957 | 0.770 | 1.005 |
| 5 | cv3 | 20 | 41.0 | 0.694 | 0.559 | 0.937 | 0.660 | 0.335 | 0.921 |
| 6 | cv2 | 20 | 27.3 | 1.436 | 1.291 | 0.958 | -1.415 | 0.123 | -0.712 |
| 7 | cv3 | 20 | 25.7 | 2.272 | 3.610 | 1.722 | -2.165 | -3.571 | -1.427 |
| 8 | cv0 | 20 | 85.6 | 0.949 | 1.687 | 1.539 | -0.132 | 1.662 | 1.426 |
| 9 | cv1 | 20 | 29.0 | 0.772 | 2.381 | 1.517 | -0.697 | -2.377 | -1.509 |
| 10 | cv2 | 40 | 17.3 | 1.131 | 2.196 | 1.626 | 0.091 | 2.128 | 1.456 |
| 11 | cv1 | 40 | 22.9 | 2.672 | 0.913 | 0.818 | 2.629 | -0.691 | -0.485 |
| 13 | cv0 | 40 | 31.4 | 1.439 | 1.144 | 1.425 | 1.349 | -0.960 | -1.168 |
| 15 | cv2 | 40 | 54.2 | 4.048 | 0.954 | 0.830 | 4.004 | 0.473 | 0.087 |
| 16 | cv3 | 40 | 53.7 | 1.619 | 1.341 | 1.538 | -0.629 | 1.228 | 1.440 |
| 17 | cv1 | 20 | 83.3 | 1.705 | 1.199 | 1.021 | -1.641 | -0.526 | -0.476 |
| 18 | cv0 | 30 | 13.0 | 1.409 | 0.812 | 1.083 | -1.267 | -0.160 | -0.421 |
| 19 | cv3 | 30 | 34.1 | 1.517 | 0.825 | 0.798 | 1.487 | -0.583 | -0.346 |
| 20 | cv3 | 30 | 102.7 | 1.100 | 1.552 | 1.768 | 1.025 | 1.541 | 1.739 |
| 21 | cv1 | 25 | 68.2 | 0.602 | 0.888 | 0.840 | 0.168 | -0.375 | -0.510 |
| 22 | cv0 | 30 | 74.7 | 0.772 | 1.173 | 1.291 | -0.005 | -0.531 | -0.216 |
| 24 | cv4 | 30 | 99.8 | 2.800 | 1.048 | 0.752 | 2.688 | 0.658 | -0.126 |
| 25 | cv1 | 35 | 64.8 | 0.725 | 1.335 | 1.410 | 0.572 | -1.317 | -1.279 |
| 26 | cv0 | 20 | 19.4 | 2.460 | 0.812 | 0.818 | -2.452 | -0.480 | -0.461 |
| 27 | cv4 | 25 | 88.6 | 0.508 | 2.312 | 1.978 | -0.162 | 2.311 | 1.978 |
| 28 | cv4 | 40 | 32.8 | 2.333 | 3.876 | 3.455 | -2.001 | -3.869 | -3.432 |
| 29 | cv2 | 30 | 192.0 | 1.120 | 0.925 | 0.944 | 1.001 | 0.099 | 0.257 |
| 30 | cv1 | 30 | 49.3 | 1.040 | 0.980 | 1.073 | -0.968 | -0.933 | -0.814 |
| 31 | cv2 | 30 | 44.9 | 0.965 | 1.216 | 2.027 | 0.922 | 1.153 | 2.027 |
| 33 | cv1 | 25 | 185.2 | 1.524 | 1.243 | 1.102 | 0.689 | -0.436 | -0.100 |
| 35 | cv0 | 25 | 71.9 | 0.945 | 1.062 | 0.989 | -0.921 | 0.580 | 0.686 |
| 36 | cv4 | 30 | 27.2 | 0.396 | 0.607 | 0.432 | 0.131 | -0.246 | 0.003 |
| 37 | cv3 | 25 | 98.1 | 1.053 | 0.753 | 0.849 | -0.863 | -0.287 | 0.411 |
| 38 | cv2 | 25 | 169.4 | 1.342 | 0.962 | 1.103 | -0.503 | 0.333 | 0.517 |

### Signal 4 (diagnostic): leave-one-cycle-out R^2 of the per-cycle mean residual (ridge 1.0, standardised features, unpenalised intercept; SST about the mean of the 33 cycles)

| row | (a) start offsets | (b) cycle-level input statistics |
|---|---|---|
| SFAN v3d-rpos-rwth-A (stored, lsq) | -0.206 | 0.046 |
| GRU ref | -0.196 | -0.515 |
| GRU hpobest | -0.153 | -0.602 |

(a) rotor0_minus_coolant0, stator0_minus_coolant0; (b) mean_abs_i, mean_i2, mean_abs_speed, mean_speed2, mean_abs_i_abs_speed, mean_coolant, sd_coolant, duration_h, share_abs_speed_lt_10 (raw cache values).

### GRU runs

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
