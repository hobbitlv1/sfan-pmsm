# Step 16 (search on validation; read recorded in §36.19): the GRU retrained under our protocol, tuned on validation (variant hpobest: the winner of the 22-configuration search, selected by the fold-C validation score alone and applied unchanged here), beside SFAN's rows

Read once (`scripts/16_gru_collect.py`); seed mean ± sd (ddof 0) over seeds 0–2; the SFAN metric code (`thermal.eval.ensemble.headline_row` on each run's metrics.json). GRU: one-layer GRU, hidden 83, linear 4-output head, 24,987 parameters (+ 1,577 for the oracle start map), our 14 φ inputs at 2 Hz, plain MSE on the four standardised targets, Adam 0.0003, no weight decay, TBPTT 512, early stopping on the fold's validation sessions (patience 20 evaluations of 5 epochs, cap 800), two starts as two trainings (oracle: h₀ from the t = 0 temperatures and φ(0); cold: h₀ = 0). Nothing to adopt: a comparison row. The dissertation's borrowed fold-C GRU row: pm 2.2 K² / 4.1 K, 4-target 1.15 K² / 5.46 K (24.7 k parameters, a single run selected for the lowest test worst case among its top five, start from the first measured sample).

**Table G1. Test sessions, pooled** (pm MSE / raw L∞; robust L∞ after the 20-min burn-in, max / mean; 4-target MSE / L∞)

| fold | model | pm MSE [K²] | pm L∞ [K] | pm robust >20 min max / mean [K] | 4-target MSE [K²] | 4-target L∞ [K] |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| C (16, 20, 48, 53, 60) | SFAN v3d, f0-rest (declared comparable, §36.15) | 0.50 ± 0.06 | 3.30 ± 0.11 | 2.68 ± 0.11 / 1.95 ± 0.04 | 0.583 ± 0.049 | 5.02 ± 0.29 |
|  | SFAN v3d, lsq (previous declared rule) | 0.80 ± 0.05 | 7.11 ± 0.99 | 2.73 ± 0.06 / 2.09 ± 0.07 | 0.686 ± 0.056 | 7.14 ± 0.95 |
|  | SFAN v3d, cold | 7.88 ± 0.19 | 30.56 ± 0.05 | 9.04 ± 0.13 / 3.79 ± 0.03 | 2.640 ± 0.072 | 30.56 ± 0.05 |
|  | GRU (our retrain, tuned on validation, §36.18), oracle start | 1.50 ± 0.38 | 9.46 ± 2.61 | 3.61 ± 0.39 / 2.71 ± 0.07 | 0.911 ± 0.117 | 10.34 ± 1.80 |
|  | GRU (our retrain, tuned on validation, §36.18), cold start (h0 = 0, own training) | 15.87 ± 5.85 | 29.08 ± 1.44 | 7.58 ± 1.37 / 5.91 ± 1.36 | 5.179 ± 1.762 | 33.34 ± 1.73 |
|  | GRU (dissertation, borrowed; single run) | 2.2 | 4.1 | – | 1.15 | 5.46 |
| A' (60, 62, 74) | SFAN v3d, f0-rest (declared comparable, §36.15) | 1.02 ± 0.07 | 5.67 ± 0.19 | 5.66 ± 0.19 / 3.24 ± 0.11 | 0.944 ± 0.040 | 5.67 ± 0.19 |
|  | SFAN v3d, lsq (previous declared rule) | 0.99 ± 0.07 | 5.65 ± 0.19 | 5.64 ± 0.19 / 3.24 ± 0.07 | 0.950 ± 0.040 | 5.65 ± 0.19 |
|  | SFAN v3d, cold | 1.52 ± 0.09 | 9.61 ± 0.32 | 5.67 ± 0.19 / 3.22 ± 0.11 | 1.204 ± 0.027 | 12.13 ± 0.15 |
|  | GRU (our retrain, tuned on validation, §36.18), oracle start | 1.56 ± 1.16 | 5.46 ± 0.55 | 5.29 ± 0.75 / 3.32 ± 0.18 | 0.963 ± 0.329 | 6.24 ± 0.48 |
|  | GRU (our retrain, tuned on validation, §36.18), cold start (h0 = 0, own training) | 4.99 ± 1.04 | 29.58 ± 1.09 | 6.66 ± 0.50 / 4.75 ± 0.43 | 3.111 ± 0.590 | 34.78 ± 2.66 |
| B' (65, 72) | SFAN v3d, f0-rest (declared comparable, §36.15) | 0.74 ± 0.08 | 4.28 ± 0.17 | 3.02 ± 0.13 / 2.73 ± 0.10 | 0.818 ± 0.019 | 4.90 ± 0.30 |
|  | SFAN v3d, lsq (previous declared rule) | 0.77 ± 0.06 | 4.96 ± 0.22 | 2.97 ± 0.15 / 2.67 ± 0.13 | 0.781 ± 0.013 | 5.00 ± 0.27 |
|  | SFAN v3d, cold | 3.12 ± 0.13 | 12.08 ± 0.24 | 4.48 ± 0.21 / 3.42 ± 0.03 | 1.472 ± 0.023 | 12.08 ± 0.24 |
|  | GRU (our retrain, tuned on validation, §36.18), oracle start | 1.34 ± 0.45 | 3.87 ± 0.45 | 3.55 ± 0.47 / 3.16 ± 0.45 | 1.263 ± 0.378 | 5.84 ± 0.61 |
|  | GRU (our retrain, tuned on validation, §36.18), cold start (h0 = 0, own training) | 5.04 ± 1.63 | 30.27 ± 0.70 | 5.27 ± 0.62 / 4.77 ± 0.46 | 2.924 ± 0.754 | 36.55 ± 1.89 |

**Table G1b. B' at 0.25 Hz** (the pfNDM / complexNDM rate; 4-target MSE / L∞; pfNDM 0.903 / 6.59, complexNDM 1.07 / 5.63)

| model | 4-target MSE [K²] | 4-target L∞ [K] | pm MSE [K²] | pm L∞ [K] |
| --- | ---: | ---: | ---: | ---: |
| SFAN v3d, f0-rest (declared comparable, §36.15) | 0.810 ± 0.019 | 4.69 ± 0.25 | 0.727 ± 0.077 | 2.73 ± 0.12 |
| SFAN v3d, lsq (previous declared rule) | 0.773 ± 0.013 | 4.69 ± 0.25 | 0.761 ± 0.063 | 3.08 ± 0.21 |
| SFAN v3d, cold | 1.464 ± 0.023 | 10.20 ± 0.24 | 3.111 ± 0.131 | 10.20 ± 0.24 |
| GRU (our retrain, tuned on validation, §36.18), oracle start | 1.256 ± 0.378 | 5.58 ± 0.48 | 1.322 ± 0.451 | 3.35 ± 0.35 |
| GRU (our retrain, tuned on validation, §36.18), cold start (h0 = 0, own training) | 2.891 ± 0.758 | 15.96 ± 6.25 | 4.995 ± 1.629 | 13.96 ± 3.44 |

**Table G2. pm raw L∞ per test session [K]** (seed mean ± sd)

| C (16, 20, 48, 53, 60): model | 16 | 20 | 48 | 53 | 60 |
| --- | ---: | ---: | ---: | ---: | ---: |
| SFAN v3d, f0-rest (declared comparable, §36.15) | 0.93 ± 0.23 | 2.68 ± 0.11 | 3.30 ± 0.11 | 2.68 ± 0.04 | 2.53 ± 0.12 |
| SFAN v3d, lsq (previous declared rule) | 1.09 ± 0.19 | 2.69 ± 0.12 | 3.32 ± 0.14 | 7.11 ± 0.99 | 2.62 ± 0.13 |
| SFAN v3d, cold | 4.24 ± 0.27 | 5.29 ± 0.26 | 17.27 ± 0.22 | 30.56 ± 0.05 | 2.49 ± 0.13 |
| GRU (our retrain, tuned on validation, §36.18), oracle start | 3.49 ± 1.16 | 3.42 ± 0.99 | 4.30 ± 0.95 | 9.46 ± 2.61 | 3.24 ± 0.59 |
| GRU (our retrain, tuned on validation, §36.18), cold start (h0 = 0, own training) | 24.94 ± 0.78 | 25.03 ± 0.79 | 25.42 ± 1.01 | 29.08 ± 1.44 | 14.86 ± 0.70 |

| A' (60, 62, 74): model | 60 | 62 | 74 |
| --- | ---: | ---: | ---: |
| SFAN v3d, f0-rest (declared comparable, §36.15) | 2.73 ± 0.22 | 2.83 ± 0.26 | 5.67 ± 0.19 |
| SFAN v3d, lsq (previous declared rule) | 2.80 ± 0.21 | 2.73 ± 0.31 | 5.65 ± 0.19 |
| SFAN v3d, cold | 2.64 ± 0.17 | 3.17 ± 0.34 | 9.61 ± 0.32 |
| GRU (our retrain, tuned on validation, §36.18), oracle start | 3.83 ± 0.38 | 3.32 ± 0.35 | 5.46 ± 0.55 |
| GRU (our retrain, tuned on validation, §36.18), cold start (h0 = 0, own training) | 17.84 ± 0.72 | 29.58 ± 1.09 | 25.79 ± 1.78 |

| B' (65, 72): model | 65 | 72 |
| --- | ---: | ---: |
| SFAN v3d, f0-rest (declared comparable, §36.15) | 3.12 ± 0.28 | 4.28 ± 0.17 |
| SFAN v3d, lsq (previous declared rule) | 3.08 ± 0.30 | 4.96 ± 0.22 |
| SFAN v3d, cold | 3.08 ± 0.30 | 12.08 ± 0.24 |
| GRU (our retrain, tuned on validation, §36.18), oracle start | 3.80 ± 0.53 | 3.79 ± 0.41 |
| GRU (our retrain, tuned on validation, §36.18), cold start (h0 = 0, own training) | 30.27 ± 0.70 | 17.03 ± 0.65 |

**Table G3. GRU training facts per run** (best epoch / epochs run; validation score = pooled MSE of the four standardised targets on the fold's validation sessions; device)

| fold | start | seed | best epoch / epochs run | best val score | parameters (+ start map) | train time [s] | device |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| C | oracle | 0 | 259 / 360 | 0.000941 | 24987 (+ 1577) | 902 | cuda |
| C | oracle | 1 | 209 / 310 | 0.000852 | 24987 (+ 1577) | 785 | cuda |
| C | oracle | 2 | 384 / 485 | 0.000737 | 24987 (+ 1577) | 1181 | cuda |
| C | cold | 0 | 179 / 280 | 0.002162 | 24987 (+ 0) | 720 | cuda |
| C | cold | 1 | 274 / 375 | 0.002995 | 24987 (+ 0) | 931 | cuda |
| C | cold | 2 | 254 / 355 | 0.001742 | 24987 (+ 0) | 878 | cuda |
| A_prime | oracle | 0 | 274 / 375 | 0.001426 | 24987 (+ 1577) | 972 | cuda |
| A_prime | oracle | 1 | 214 / 315 | 0.001656 | 24987 (+ 1577) | 810 | cuda |
| A_prime | oracle | 2 | 194 / 295 | 0.001495 | 24987 (+ 1577) | 742 | cuda |
| A_prime | cold | 0 | 79 / 180 | 0.005175 | 24987 (+ 0) | 481 | cuda |
| A_prime | cold | 1 | 184 / 285 | 0.005003 | 24987 (+ 0) | 726 | cuda |
| A_prime | cold | 2 | 74 / 175 | 0.005807 | 24987 (+ 0) | 461 | cuda |
| B_prime | oracle | 0 | 179 / 280 | 0.001874 | 24987 (+ 1577) | 758 | cuda |
| B_prime | oracle | 1 | 139 / 240 | 0.002055 | 24987 (+ 1577) | 643 | cuda |
| B_prime | oracle | 2 | 364 / 465 | 0.001194 | 24987 (+ 1577) | 561 | cuda |
| B_prime | cold | 0 | 129 / 230 | 0.003534 | 24987 (+ 0) | 626 | cuda |
| B_prime | cold | 1 | 129 / 230 | 0.004388 | 24987 (+ 0) | 575 | cuda |
| B_prime | cold | 2 | 84 / 185 | 0.003716 | 24987 (+ 0) | 319 | cuda |

