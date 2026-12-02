# Step 18 development read

Runs root `reports/runs/step12/rwth`; cv folds cv0, cv1, cv2, cv3, cv4 × seeds [0, 1, 2] (15 runs per row); lsq = the 'oracle' folder of step 12. The fold-paper runs contribute their validation cycle 25 only; their test split was not loaded.

## cv pool (rotor over the test cycles of each fold; seed mean ± sd, ddof 0)

| variant | init | n | pooled MSE [K²] | MAE [K] | L∞ [K] | bias [K] | stator MAE [K] | stator bias [K] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v3d-rwth-A2 | lsq | 15 | 2.39 ± 0.69 | 1.21 ± 0.21 | 5.03 ± 0.63 | 0.22 ± 0.34 | 1.41 ± 0.30 | 0.05 ± 0.27 |
| v3d-rwth-A2 | cold | 15 | 5.13 ± 1.48 | 1.58 ± 0.25 | 15.80 ± 3.59 | -0.80 ± 0.46 | 1.74 ± 0.30 | -0.79 ± 0.27 |
| v3d-rwth-S3 | lsq | 15 | 0.89 ± 0.31 | 0.68 ± 0.07 | 4.08 ± 1.44 | 0.03 ± 0.21 | 1.43 ± 0.22 | 0.05 ± 0.35 |
| v3d-rwth-S3 | cold | 15 | 1.87 ± 0.49 | 0.79 ± 0.10 | 14.41 ± 3.10 | -0.30 ± 0.24 | 1.73 ± 0.22 | -0.56 ± 0.33 |
| v3d-rwth-S1S3 | lsq | 15 | 0.88 ± 0.40 | 0.66 ± 0.08 | 4.21 ± 1.80 | 0.07 ± 0.21 | 1.33 ± 0.20 | 0.14 ± 0.28 |
| v3d-rwth-S1S3 | cold | 15 | 1.82 ± 0.49 | 0.78 ± 0.10 | 14.23 ± 3.19 | -0.28 ± 0.24 | 1.56 ± 0.19 | -0.50 ± 0.36 |
| v3d-rwth-A | lsq | 15 | 2.97 ± 0.91 | 1.33 ± 0.21 | 5.25 ± 0.70 | 0.24 ± 0.43 | 1.55 ± 0.27 | 0.10 ± 0.37 |
| v3d-rwth-A | cold | 15 | 5.31 ± 1.67 | 1.68 ± 0.27 | 14.61 ± 3.12 | -0.79 ± 0.68 | 1.85 ± 0.28 | -0.65 ± 0.45 |
| v3d-rwth-S1 | lsq | 15 | 2.31 ± 0.47 | 1.24 ± 0.11 | 4.53 ± 0.62 | 0.14 ± 0.35 | 1.43 ± 0.32 | 0.06 ± 0.36 |
| v3d-rwth-S1 | cold | 15 | 5.13 ± 1.44 | 1.67 ± 0.27 | 14.23 ± 3.19 | -0.95 ± 0.50 | 1.78 ± 0.38 | -0.73 ± 0.31 |

## Rotor bias per coolant setpoint (cv test cycles; mean ± sd over fold × seed × cycle)

| variant | init | 20 °C | 25 °C | 30 °C | 35 °C | 40 °C |
| --- | --- | --- | --- | --- | --- | --- |
| v3d-rwth-A2 | lsq | -0.49 ± 1.53 (n 33) | -0.10 ± 0.68 (n 18) | 0.31 ± 1.01 (n 27) | 0.46 ± 0.49 (n 3) | 1.04 ± 1.81 (n 18) |
| v3d-rwth-A2 | cold | -2.38 ± 2.29 (n 33) | -0.66 ± 0.80 (n 18) | -0.72 ± 1.24 (n 27) | 0.45 ± 0.08 (n 3) | -0.27 ± 1.57 (n 18) |
| v3d-rwth-S3 | lsq | -0.01 ± 0.97 (n 33) | 0.13 ± 0.21 (n 18) | 0.06 ± 0.46 (n 27) | 0.17 ± 0.17 (n 3) | 0.03 ± 0.66 (n 18) |
| v3d-rwth-S3 | cold | -0.93 ± 0.79 (n 33) | -0.05 ± 0.16 (n 18) | -0.29 ± 0.51 (n 27) | 0.11 ± 0.08 (n 3) | -0.25 ± 0.49 (n 18) |
| v3d-rwth-S1S3 | lsq | 0.12 ± 1.05 (n 33) | 0.16 ± 0.22 (n 18) | 0.09 ± 0.40 (n 27) | 0.07 ± 0.05 (n 3) | 0.02 ± 0.71 (n 18) |
| v3d-rwth-S1S3 | cold | -0.96 ± 0.87 (n 33) | -0.02 ± 0.14 (n 18) | -0.24 ± 0.54 (n 27) | 0.08 ± 0.07 (n 3) | -0.31 ± 0.53 (n 18) |
| v3d-rwth-A | lsq | -0.52 ± 1.42 (n 33) | -0.28 ± 0.64 (n 18) | 0.56 ± 1.20 (n 27) | 0.57 ± 0.42 (n 3) | 0.91 ± 2.12 (n 18) |
| v3d-rwth-A | cold | -2.77 ± 2.29 (n 33) | -0.76 ± 0.75 (n 18) | -0.41 ± 1.27 (n 27) | 1.35 ± 0.28 (n 3) | 0.53 ± 1.67 (n 18) |
| v3d-rwth-S1 | lsq | -0.46 ± 1.32 (n 33) | -0.43 ± 0.48 (n 18) | 0.58 ± 0.97 (n 27) | 0.85 ± 0.03 (n 3) | 0.93 ± 1.78 (n 18) |
| v3d-rwth-S1 | cold | -2.97 ± 2.10 (n 33) | -1.04 ± 0.73 (n 18) | -0.46 ± 1.18 (n 27) | 1.00 ± 0.08 (n 3) | 0.28 ± 1.24 (n 18) |

## Fold paper, validation cycle 25 (35 °C; the only 35-°C cycle outside the test set)

| variant | init | rotor MAE [K] | rotor L∞ [K] | rotor bias [K] | stator bias [K] |
| --- | --- | --- | --- | --- | --- |
| v3d-rwth-A2 | lsq | 0.48 ± 0.08 | 1.91 ± 0.23 | 0.11 ± 0.30 | 0.27 ± 0.14 |
| v3d-rwth-A2 | cold | 0.40 ± 0.04 | 2.39 ± 0.17 | -0.03 ± 0.05 | 0.36 ± 0.04 |
| v3d-rwth-S3 | lsq | 0.35 ± 0.02 | 1.81 ± 0.08 | 0.03 ± 0.05 | 0.24 ± 0.21 |
| v3d-rwth-S3 | cold | 0.41 ± 0.01 | 3.73 ± 0.02 | -0.02 ± 0.04 | 0.83 ± 0.07 |
| v3d-rwth-S1S3 | lsq | 0.41 ± 0.01 | 2.06 ± 0.05 | 0.09 ± 0.01 | 0.16 ± 0.12 |
| v3d-rwth-S1S3 | cold | 0.45 ± 0.02 | 3.78 ± 0.04 | 0.04 ± 0.02 | 0.92 ± 0.08 |
| v3d-rwth-A | lsq | 0.59 ± 0.19 | 2.10 ± 0.41 | 0.29 ± 0.37 | 0.44 ± 0.07 |
| v3d-rwth-A | cold | 0.74 ± 0.03 | 3.76 ± 0.03 | 0.67 ± 0.03 | 1.10 ± 0.15 |
| v3d-rwth-S1 | lsq | 0.59 ± 0.10 | 2.04 ± 0.24 | 0.47 ± 0.14 | 0.67 ± 0.43 |
| v3d-rwth-S1 | cold | 0.59 ± 0.02 | 3.74 ± 0.03 | 0.45 ± 0.05 | 1.26 ± 0.52 |

## Learned constants (fold paper, lsq-trained runs, per seed)

- v3d-rwth-A2: seed 0: t_amb_c 19.897, sigmoid_eta 0.226; seed 1: t_amb_c 19.908, sigmoid_eta 0.249; seed 2: t_amb_c 19.889, sigmoid_eta 0.238
- v3d-rwth-S3: seed 0: tau_inn_s 159.925, gain_at_phi0 0.842, gain_w_norm 0.862; seed 1: tau_inn_s 223.495, gain_at_phi0 0.805, gain_w_norm 0.699; seed 2: tau_inn_s 191.909, gain_at_phi0 0.829, gain_w_norm 0.704
- v3d-rwth-S1S3: seed 0: tau_inn_s 198.497, gain_at_phi0 0.869, gain_w_norm 0.763; seed 1: tau_inn_s 228.697, gain_at_phi0 0.844, gain_w_norm 0.693; seed 2: tau_inn_s 174.359, gain_at_phi0 0.910, gain_w_norm 0.956

## Selection

- v3d-rwth-A2: status **not_better**; base v3d-rwth-A; mse: indistinguishable (diff -0.580, threshold 0.913); linf: indistinguishable (diff -0.223, threshold 0.697); finite True
- v3d-rwth-S3: status **passes_not_read (the other S arm has the lower cv MSE)**; base v3d-rwth-S1; mse: better (diff -1.429, threshold 0.474); linf: indistinguishable (diff -0.445, threshold 1.442); stator_mae: indistinguishable (diff +0.004, threshold 0.319); finite True
- v3d-rwth-S1S3: status **passes**; base v3d-rwth-S1; mse: better (diff -1.440, threshold 0.474); linf: indistinguishable (diff -0.319, threshold 1.797); stator_mae: indistinguishable (diff -0.100, threshold 0.319); finite True

**Selected for the single test read (§38.4): v3d-rwth-S1S3.**
