# Step 16 (E1): the GRU retrained under our protocol, beside SFAN's rows

Read once (`scripts/16_gru_collect.py`); seed mean ± sd (ddof 0) over seeds 0–2; the SFAN metric code (`thermal.eval.ensemble.headline_row` on each run's metrics.json). GRU: one-layer GRU, hidden 83, linear 4-output head, 24,987 parameters (+ 1,577 for the oracle start map), our 14 φ inputs at 2 Hz, plain MSE on the four standardised targets, Adam 1e-3, TBPTT 512, early stopping on the fold's validation sessions (patience 100 epochs, cap 800), two starts as two trainings (oracle: h₀ from the t = 0 temperatures and φ(0); cold: h₀ = 0). Nothing to adopt (the specification B): a comparison row. The dissertation's borrowed fold-C GRU row: pm 2.2 K² / 4.1 K, 4-target 1.15 K² / 5.46 K (24.7 k parameters, a single run selected for the lowest test worst case among its top five, start from the first measured sample).

**Table G1. Test sessions, pooled** (pm MSE / raw L∞; robust L∞ after the 20-min burn-in, max / mean; 4-target MSE / L∞)

| fold | model | pm MSE [K²] | pm L∞ [K] | pm robust >20 min max / mean [K] | 4-target MSE [K²] | 4-target L∞ [K] |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| C (16, 20, 48, 53, 60) | SFAN v3d, f0-rest (declared comparable, §36.15) | 0.50 ± 0.06 | 3.30 ± 0.11 | 2.68 ± 0.11 / 1.95 ± 0.04 | 0.583 ± 0.049 | 5.02 ± 0.29 |
|  | SFAN v3d, lsq (previous declared rule) | 0.80 ± 0.05 | 7.11 ± 0.99 | 2.73 ± 0.06 / 2.09 ± 0.07 | 0.686 ± 0.056 | 7.14 ± 0.95 |
|  | SFAN v3d, cold | 7.88 ± 0.19 | 30.56 ± 0.05 | 9.04 ± 0.13 / 3.79 ± 0.03 | 2.640 ± 0.072 | 30.56 ± 0.05 |
|  | GRU (our retrain, matched protocol), oracle start | 6.01 ± 1.72 | 8.73 ± 1.81 | 8.09 ± 1.75 / 4.84 ± 0.98 | 3.350 ± 0.337 | 9.83 ± 1.45 |
|  | GRU (our retrain, matched protocol), cold start (h0 = 0, own training) | 15.09 ± 2.81 | 38.95 ± 2.99 | 8.07 ± 1.28 / 6.20 ± 0.95 | 5.993 ± 1.129 | 38.95 ± 2.99 |
|  | GRU (dissertation, borrowed; single run) | 2.2 | 4.1 | – | 1.15 | 5.46 |
| A' (60, 62, 74) | SFAN v3d, f0-rest (declared comparable, §36.15) | 1.02 ± 0.07 | 5.67 ± 0.19 | 5.66 ± 0.19 / 3.24 ± 0.11 | 0.944 ± 0.040 | 5.67 ± 0.19 |
|  | SFAN v3d, lsq (previous declared rule) | 0.99 ± 0.07 | 5.65 ± 0.19 | 5.64 ± 0.19 / 3.24 ± 0.07 | 0.950 ± 0.040 | 5.65 ± 0.19 |
|  | SFAN v3d, cold | 1.52 ± 0.09 | 9.61 ± 0.32 | 5.67 ± 0.19 / 3.22 ± 0.11 | 1.204 ± 0.027 | 12.13 ± 0.15 |
|  | GRU (our retrain, matched protocol), oracle start | 4.37 ± 0.84 | 8.52 ± 1.10 | 7.41 ± 0.46 / 5.42 ± 0.44 | 3.044 ± 0.442 | 9.68 ± 1.42 |
|  | GRU (our retrain, matched protocol), cold start (h0 = 0, own training) | 7.56 ± 1.75 | 29.46 ± 2.63 | 6.19 ± 0.68 / 5.13 ± 0.40 | 3.803 ± 0.977 | 29.96 ± 1.97 |
| B' (65, 72) | SFAN v3d, f0-rest (declared comparable, §36.15) | 0.74 ± 0.08 | 4.28 ± 0.17 | 3.02 ± 0.13 / 2.73 ± 0.10 | 0.818 ± 0.019 | 4.90 ± 0.30 |
|  | SFAN v3d, lsq (previous declared rule) | 0.77 ± 0.06 | 4.96 ± 0.22 | 2.97 ± 0.15 / 2.67 ± 0.13 | 0.781 ± 0.013 | 5.00 ± 0.27 |
|  | SFAN v3d, cold | 3.12 ± 0.13 | 12.08 ± 0.24 | 4.48 ± 0.21 / 3.42 ± 0.03 | 1.472 ± 0.023 | 12.08 ± 0.24 |
|  | GRU (our retrain, matched protocol), oracle start | 3.99 ± 1.19 | 5.90 ± 0.64 | 4.71 ± 0.31 / 4.17 ± 0.22 | 2.247 ± 0.247 | 7.56 ± 2.14 |
|  | GRU (our retrain, matched protocol), cold start (h0 = 0, own training) | 6.45 ± 2.06 | 31.83 ± 1.96 | 6.54 ± 0.43 / 5.42 ± 0.41 | 4.691 ± 1.032 | 34.07 ± 3.92 |

**Table G1b. B' at 0.25 Hz** (the pfNDM / complexNDM rate; 4-target MSE / L∞; pfNDM 0.903 / 6.59, complexNDM 1.07 / 5.63)

| model | 4-target MSE [K²] | 4-target L∞ [K] | pm MSE [K²] | pm L∞ [K] |
| --- | ---: | ---: | ---: | ---: |
| SFAN v3d, f0-rest (declared comparable, §36.15) | 0.810 ± 0.019 | 4.69 ± 0.25 | 0.727 ± 0.077 | 2.73 ± 0.12 |
| SFAN v3d, lsq (previous declared rule) | 0.773 ± 0.013 | 4.69 ± 0.25 | 0.761 ± 0.063 | 3.08 ± 0.21 |
| SFAN v3d, cold | 1.464 ± 0.023 | 10.20 ± 0.24 | 3.111 ± 0.131 | 10.20 ± 0.24 |
| GRU (our retrain, matched protocol), oracle start | 2.239 ± 0.247 | 6.96 ± 2.19 | 3.975 ± 1.193 | 4.88 ± 0.50 |
| GRU (our retrain, matched protocol), cold start (h0 = 0, own training) | 4.660 ± 1.032 | 13.56 ± 4.40 | 6.401 ± 2.061 | 10.80 ± 2.02 |

**Table G2. pm raw L∞ per test session [K]** (seed mean ± sd)

| C (16, 20, 48, 53, 60): model | 16 | 20 | 48 | 53 | 60 |
| --- | ---: | ---: | ---: | ---: | ---: |
| SFAN v3d, f0-rest (declared comparable, §36.15) | 0.93 ± 0.23 | 2.68 ± 0.11 | 3.30 ± 0.11 | 2.68 ± 0.04 | 2.53 ± 0.12 |
| SFAN v3d, lsq (previous declared rule) | 1.09 ± 0.19 | 2.69 ± 0.12 | 3.32 ± 0.14 | 7.11 ± 0.99 | 2.62 ± 0.13 |
| SFAN v3d, cold | 4.24 ± 0.27 | 5.29 ± 0.26 | 17.27 ± 0.22 | 30.56 ± 0.05 | 2.49 ± 0.13 |
| GRU (our retrain, matched protocol), oracle start | 2.80 ± 0.46 | 5.93 ± 1.07 | 7.21 ± 2.87 | 7.70 ± 0.61 | 3.87 ± 0.30 |
| GRU (our retrain, matched protocol), cold start (h0 = 0, own training) | 18.61 ± 0.80 | 18.67 ± 0.77 | 38.58 ± 3.23 | 38.15 ± 2.03 | 18.84 ± 3.03 |

| A' (60, 62, 74): model | 60 | 62 | 74 |
| --- | ---: | ---: | ---: |
| SFAN v3d, f0-rest (declared comparable, §36.15) | 2.73 ± 0.22 | 2.83 ± 0.26 | 5.67 ± 0.19 |
| SFAN v3d, lsq (previous declared rule) | 2.80 ± 0.21 | 2.73 ± 0.31 | 5.65 ± 0.19 |
| SFAN v3d, cold | 2.64 ± 0.17 | 3.17 ± 0.34 | 9.61 ± 0.32 |
| GRU (our retrain, matched protocol), oracle start | 4.84 ± 0.13 | 5.04 ± 1.16 | 8.52 ± 1.10 |
| GRU (our retrain, matched protocol), cold start (h0 = 0, own training) | 14.84 ± 1.30 | 24.45 ± 0.30 | 29.46 ± 2.63 |

| B' (65, 72): model | 65 | 72 |
| --- | ---: | ---: |
| SFAN v3d, f0-rest (declared comparable, §36.15) | 3.12 ± 0.28 | 4.28 ± 0.17 |
| SFAN v3d, lsq (previous declared rule) | 3.08 ± 0.30 | 4.96 ± 0.22 |
| SFAN v3d, cold | 3.08 ± 0.30 | 12.08 ± 0.24 |
| GRU (our retrain, matched protocol), oracle start | 5.32 ± 0.37 | 4.95 ± 1.27 |
| GRU (our retrain, matched protocol), cold start (h0 = 0, own training) | 31.83 ± 1.96 | 17.61 ± 2.32 |

**Table G3. GRU training facts per run** (best epoch / epochs run; validation score = pooled MSE of the four standardised targets on the fold's validation sessions; device)

| fold | start | seed | best epoch / epochs run | best val score | parameters (+ start map) | train time [s] | device |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| C | oracle | 0 | 169 / 270 | 0.001753 | 24987 (+ 1577) | 672 | cuda |
| C | oracle | 1 | 294 / 395 | 0.001015 | 24987 (+ 1577) | 985 | cuda |
| C | oracle | 2 | 144 / 245 | 0.001039 | 24987 (+ 1577) | 605 | cuda |
| C | cold | 0 | 109 / 210 | 0.002313 | 24987 (+ 0) | 531 | cuda |
| C | cold | 1 | 94 / 195 | 0.004199 | 24987 (+ 0) | 502 | cuda |
| C | cold | 2 | 139 / 240 | 0.003246 | 24987 (+ 0) | 595 | cuda |
| A_prime | oracle | 0 | 109 / 210 | 0.004144 | 24987 (+ 1577) | 517 | cuda |
| A_prime | oracle | 1 | 114 / 215 | 0.004610 | 24987 (+ 1577) | 511 | cuda |
| A_prime | oracle | 2 | 44 / 145 | 0.004157 | 24987 (+ 1577) | 380 | cuda |
| A_prime | cold | 0 | 69 / 170 | 0.007790 | 24987 (+ 0) | 408 | cuda |
| A_prime | cold | 1 | 74 / 175 | 0.005776 | 24987 (+ 0) | 444 | cuda |
| A_prime | cold | 2 | 74 / 175 | 0.007250 | 24987 (+ 0) | 424 | cuda |
| B_prime | oracle | 0 | 179 / 280 | 0.002225 | 24987 (+ 1577) | 750 | cuda |
| B_prime | oracle | 1 | 179 / 280 | 0.003171 | 24987 (+ 1577) | 747 | cuda |
| B_prime | oracle | 2 | 39 / 140 | 0.004021 | 24987 (+ 1577) | 322 | cuda |
| B_prime | cold | 0 | 74 / 175 | 0.005870 | 24987 (+ 0) | 476 | cuda |
| B_prime | cold | 1 | 39 / 140 | 0.008353 | 24987 (+ 0) | 384 | cuda |
| B_prime | cold | 2 | 29 / 130 | 0.007662 | 24987 (+ 0) | 220 | cuda |

