# Step 17: the retrained baselines on the two transfer datasets, against SFAN v3d (step 12)

The models retrained on the step-12 transfer sets under the unchanged step-12 contracts (`thermal.data.external`: Ts 1 s, the 2 K/step slew limiter, the φ sets and physical limits, the folds RWTH `paper` (test {32, 34}, val {25}, 35 training cycles) and HUST `released` (test {6, 15}, val {13}, held out {14}, 12 training sessions)), read once per model class per dataset by `scripts/17_baselines_collect.py read --dataset <rwth|hust>`; metrics through `thermal.train.transfer.published_rows` (the code of `reports/step12_tables.json`), seed mean ± sd (ddof 0) over seeds 0–2. Nothing adopted (the specification "Decision"): the rows go into the retrained-baselines record (REPORT §5.8 and §9.3; the paper: a second block of the retrained-baselines table or a table of its own beside `tab:transfer`); the step-12 SFAN rows and the published numbers are not re-read and not moved, and no retrained row is placed beside a published number (the 37.2 rule).

**Verdict rule.** §34 larger-sd rule: a row is called better / worse than its SFAN comparator only when the three-seed means differ by more than the larger of the two seed sds (ddof 0); otherwise indistinguishable; n/a when a value is not finite; better = lower error than SFAN. Oracle-class rows (GRU / LSTM oracle, tcn-oracle: the measured outputs at t = 0, the step-12 lsq information set) against SFAN v3d lsq t=0; cold-class rows (GRU / LSTM cold, tcn-cold, EWMA-TCN, RF, HGB) against SFAN v3d cold; RWTH version A rows against SFAN v3d-rwth-A, version S1 rows against SFAN v3d-rwth-S1, HUST rows against SFAN v3d-hust4. Signals: RWTH rotor MAE and L∞ over {32, 34} concatenated; HUST rotor MSE and L∞ over {6, 15} concatenated (primary), the four-node mean MSE and max L∞ of hust4 (secondary).

## RWTH 48 V drive cycles, fold `paper`

Classes read: GRU (`gru`); LSTM (`lstm`); raw-input TCN (`tcn`); random forest (`rf`); histogram gradient boosting (`hgb`). EWMA-TCN: not applicable: RWTH logs no voltages, so the 12 TPEL inputs of the EWMA-TCN do not exist.

Training rows: 120,122 (35 sessions, 33.4 h at 1 s; data/processed/rwth/splits.json (fold paper) + profiles.npz lengths).

### rwthA

| model | start class | parameters | samples / parameter | rotor MAE [K] | rotor RMSE [K] | rotor L∞ [K] | MAE 32 / 34 | L∞ 32 / 34 | stator MAE / L∞ | verdict MAE / L∞ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| SFAN v3d-rwth-A (lsq t=0; step 12) | SFAN comparator (oracle) | 1,039 | 115.6 | 1.55 ± 0.19 | 1.67 ± 0.14 | 3.50 ± 0.09 | – | – | 1.98 ± 0.20 / 5.15 ± 0.62 | – |
| SFAN v3d-rwth-A (cold; step 12) | SFAN comparator (cold) | 1,039 | 115.6 | 1.87 ± 0.03 | 1.98 ± 0.03 | 4.77 ± 0.16 | – | – | 2.17 ± 0.11 / 6.24 ± 0.67 | – |
| GRU (fixed recipe), oracle start [RWTH A] | oracle | 23,906 (23,076 + 830) | 5.0 | 1.14 ± 0.11 | 1.32 ± 0.13 | 3.35 ± 0.33 | 1.02 / 1.45 | 3.00 / 3.30 | 1.20 ± 0.09 / 2.79 ± 0.07 | better / indist. (vs lsq) |
| GRU (fixed recipe), cold start [RWTH A] | cold | 23,076 | 5.2 | 1.09 ± 0.13 | 1.30 ± 0.12 | 7.89 ± 0.61 | 0.92 / 1.53 | 4.18 / 7.89 | 1.30 ± 0.12 / 6.95 ± 0.76 | better / worse (vs cold) |
| GRU (Paderborn-tuned), oracle start [RWTH A] | oracle | 23,906 (23,076 + 830) | 5.0 | 1.17 ± 0.24 | 1.34 ± 0.21 | 3.59 ± 0.42 | 1.03 / 1.51 | 3.47 / 3.35 | 1.21 ± 0.20 / 2.72 ± 0.05 | better / indist. (vs lsq) |
| GRU (Paderborn-tuned), cold start [RWTH A] | cold | 23,076 | 5.2 | 0.99 ± 0.03 | 1.21 ± 0.03 | 11.02 ± 1.10 | 0.82 / 1.40 | 7.34 / 11.02 | 1.18 ± 0.10 / 8.32 ± 0.59 | better / worse (vs cold) |
| LSTM (fixed recipe), oracle start [RWTH A] | oracle | 24,284 (22,864 + 1,420) | 4.9 | 1.55 ± 0.13 | 1.77 ± 0.09 | 4.95 ± 0.48 | 1.44 / 1.81 | 4.09 / 4.69 | 1.40 ± 0.09 / 4.21 ± 0.64 | indist. / worse (vs lsq) |
| LSTM (fixed recipe), cold start [RWTH A] | cold | 22,864 | 5.3 | 1.47 ± 0.19 | 1.69 ± 0.24 | 8.12 ± 1.40 | 1.33 / 1.80 | 3.74 / 8.12 | 1.34 ± 0.10 / 7.15 ± 0.21 | better / worse (vs cold) |
| LSTM (Paderborn-tuned), oracle start [RWTH A] | oracle | 15,292 (14,192 + 1,100) | 7.9 | 1.33 ± 0.21 | 1.50 ± 0.21 | 4.16 ± 0.30 | 1.19 / 1.67 | 3.86 / 4.14 | 1.00 ± 0.12 / 3.38 ± 0.18 | better / worse (vs lsq) |
| LSTM (Paderborn-tuned), cold start [RWTH A] | cold | 14,192 | 8.5 | 1.55 ± 0.30 | 1.86 ± 0.39 | 8.17 ± 0.72 | 1.41 / 1.89 | 5.30 / 8.17 | 1.25 ± 0.17 / 7.10 ± 1.24 | better / worse (vs cold) |
| TCN raw input, tcn-oracle [RWTH A] | oracle | 25,166 | 4.8 | 1.14 ± 0.11 | 1.47 ± 0.17 | 5.43 ± 0.91 | 0.95 / 1.61 | 4.42 / 5.43 | 1.07 ± 0.13 / 4.04 ± 0.61 | better / worse (vs lsq) |
| TCN raw input, tcn-cold [RWTH A] | cold | 25,004 | 4.8 | 1.55 ± 0.03 | 1.78 ± 0.04 | 8.60 ± 1.28 | 1.51 / 1.66 | 4.08 / 8.60 | 1.44 ± 0.10 / 9.19 ± 0.48 | better / worse (vs cold) |
| random forest (fixed recipe) [RWTH A] | cold | 588,696 leaves (sd 28) | 0.2 / leaf | 2.18 ± 0.01 | 2.83 ± 0.01 | 13.00 ± 0.18 | 2.08 / 2.44 | 9.17 / 13.00 | 2.33 ± 0.06 / 13.18 ± 0.17 | worse / worse (vs cold) |
| random forest (Paderborn-tuned = fixed) [RWTH A] | cold | 588,696 leaves (sd 28) | 0.2 / leaf | 2.18 ± 0.01 | 2.83 ± 0.01 | 13.00 ± 0.18 | 2.08 / 2.44 | 9.17 / 13.00 | 2.33 ± 0.06 / 13.18 ± 0.17 | worse / worse (vs cold) |
| HGB (fixed recipe) [RWTH A] | cold | 31,000 leaves | 3.9 / leaf | 4.14 ± 0.00 | 4.59 ± 0.00 | 10.55 ± 0.00 | 4.57 / 3.07 | 10.50 / 10.55 | 5.44 ± 0.00 / 11.29 ± 0.00 | worse / worse (vs cold) |
| HGB (Paderborn-tuned, 63 / 0.03) [RWTH A] | cold | 63,000 leaves | 1.9 / leaf | 3.42 ± 0.00 | 3.93 ± 0.00 | 11.13 ± 0.00 | 3.63 / 2.91 | 10.72 / 11.13 | 4.46 ± 0.00 / 12.10 ± 0.00 | worse / worse (vs cold) |

### rwthS1

| model | start class | parameters | samples / parameter | rotor MAE [K] | rotor RMSE [K] | rotor L∞ [K] | MAE 32 / 34 | L∞ 32 / 34 | stator MAE / L∞ | verdict MAE / L∞ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| SFAN v3d-rwth-S1 (lsq t=0; step 12) | SFAN comparator (oracle) | 1,065 | 112.8 | 1.47 ± 0.33 | 1.61 ± 0.32 | 3.46 ± 0.51 | – | – | 1.87 ± 0.46 / 4.34 ± 0.66 | – |
| SFAN v3d-rwth-S1 (cold; step 12) | SFAN comparator (cold) | 1,065 | 112.8 | 1.81 ± 0.23 | 1.91 ± 0.23 | 3.84 ± 0.27 | – | – | 2.03 ± 0.42 / 4.98 ± 0.70 | – |
| GRU (fixed recipe), oracle start [RWTH S1] | oracle | 24,238 (23,325 + 913) | 5.0 | 0.83 ± 0.14 | 0.96 ± 0.17 | 2.82 ± 0.62 | 0.77 / 1.00 | 2.39 / 2.72 | 0.68 ± 0.16 / 1.85 ± 0.47 | better / better (vs lsq) |
| GRU (fixed recipe), cold start [RWTH S1] | cold | 23,325 | 5.1 | 0.57 ± 0.12 | 0.73 ± 0.10 | 7.28 ± 2.01 | 0.49 / 0.76 | 6.17 / 6.20 | 0.43 ± 0.30 / 5.18 ± 1.84 | better / worse (vs cold) |
| GRU (Paderborn-tuned), oracle start [RWTH S1] | oracle | 24,238 (23,325 + 913) | 5.0 | 0.78 ± 0.04 | 0.91 ± 0.07 | 2.72 ± 0.53 | 0.69 / 1.01 | 2.28 / 2.72 | 0.50 ± 0.11 / 2.26 ± 0.97 | better / better (vs lsq) |
| GRU (Paderborn-tuned), cold start [RWTH S1] | cold | 23,325 | 5.1 | 0.53 ± 0.13 | 0.68 ± 0.14 | 6.53 ± 1.96 | 0.48 / 0.67 | 4.75 / 6.53 | 0.15 ± 0.04 / 4.95 ± 1.14 | better / worse (vs cold) |
| LSTM (fixed recipe), oracle start [RWTH S1] | oracle | 24,710 (23,148 + 1,562) | 4.9 | 0.85 ± 0.19 | 1.03 ± 0.22 | 4.23 ± 0.89 | 0.89 / 0.74 | 4.23 / 3.50 | 0.32 ± 0.12 / 1.68 ± 0.62 | better / indist. (vs lsq) |
| LSTM (fixed recipe), cold start [RWTH S1] | cold | 23,148 | 5.2 | 0.76 ± 0.07 | 0.94 ± 0.04 | 7.03 ± 2.07 | 0.71 / 0.88 | 5.06 / 6.74 | 0.31 ± 0.08 / 5.10 ± 1.98 | better / worse (vs cold) |
| LSTM (Paderborn-tuned), oracle start [RWTH S1] | oracle | 15,622 (14,412 + 1,210) | 7.7 | 1.00 ± 0.16 | 1.16 ± 0.18 | 4.90 ± 0.24 | 1.07 / 0.84 | 4.90 / 3.88 | 0.39 ± 0.09 / 1.52 ± 0.07 | better / worse (vs lsq) |
| LSTM (Paderborn-tuned), cold start [RWTH S1] | cold | 14,412 | 8.3 | 0.55 ± 0.09 | 0.73 ± 0.08 | 6.70 ± 1.69 | 0.47 / 0.72 | 5.00 / 6.40 | 0.21 ± 0.04 / 3.81 ± 1.86 | better / worse (vs cold) |
| TCN raw input, tcn-oracle [RWTH S1] | oracle | 25,247 | 4.8 | 1.14 ± 0.17 | 1.37 ± 0.16 | 4.58 ± 0.31 | 1.07 / 1.33 | 4.10 / 4.34 | 0.93 ± 0.13 / 3.38 ± 0.12 | indist. / worse (vs lsq) |
| TCN raw input, tcn-cold [RWTH S1] | cold | 25,085 | 4.8 | 0.61 ± 0.06 | 0.81 ± 0.04 | 7.84 ± 0.47 | 0.55 / 0.78 | 7.84 / 5.62 | 0.46 ± 0.06 / 7.28 ± 3.10 | better / worse (vs cold) |

**Verdicts, RWTH 48 V drive cycles, fold `paper`** (cell = verdict (Δ = row − SFAN seed mean; |Δ| against the threshold = the larger of the two seed sds, ddof 0))

| model | against | rotor MAE [K] | rotor L∞ [K] |
| --- | --- | --- | --- |
| GRU (fixed recipe), oracle start [RWTH A] | SFAN lsq | better (-0.41; > 0.19) | indistinguishable (-0.15; ≤ 0.33) |
| GRU (fixed recipe), cold start [RWTH A] | SFAN cold | better (-0.77; > 0.13) | worse (+3.11; > 0.61) |
| GRU (Paderborn-tuned), oracle start [RWTH A] | SFAN lsq | better (-0.38; > 0.24) | indistinguishable (+0.09; ≤ 0.42) |
| GRU (Paderborn-tuned), cold start [RWTH A] | SFAN cold | better (-0.88; > 0.03) | worse (+6.25; > 1.10) |
| LSTM (fixed recipe), oracle start [RWTH A] | SFAN lsq | indistinguishable (-0.00; ≤ 0.19) | worse (+1.46; > 0.48) |
| LSTM (fixed recipe), cold start [RWTH A] | SFAN cold | better (-0.40; > 0.19) | worse (+3.35; > 1.40) |
| LSTM (Paderborn-tuned), oracle start [RWTH A] | SFAN lsq | better (-0.22; > 0.21) | worse (+0.66; > 0.30) |
| LSTM (Paderborn-tuned), cold start [RWTH A] | SFAN cold | better (-0.32; > 0.30) | worse (+3.40; > 0.72) |
| TCN raw input, tcn-oracle [RWTH A] | SFAN lsq | better (-0.41; > 0.19) | worse (+1.93; > 0.91) |
| TCN raw input, tcn-cold [RWTH A] | SFAN cold | better (-0.31; > 0.03) | worse (+3.82; > 1.28) |
| random forest (fixed recipe) [RWTH A] | SFAN cold | worse (+0.32; > 0.03) | worse (+8.23; > 0.18) |
| random forest (Paderborn-tuned = fixed) [RWTH A] | SFAN cold | worse (+0.32; > 0.03) | worse (+8.23; > 0.18) |
| HGB (fixed recipe) [RWTH A] | SFAN cold | worse (+2.28; > 0.03) | worse (+5.78; > 0.16) |
| HGB (Paderborn-tuned, 63 / 0.03) [RWTH A] | SFAN cold | worse (+1.55; > 0.03) | worse (+6.35; > 0.16) |
| GRU (fixed recipe), oracle start [RWTH S1] | SFAN lsq | better (-0.63; > 0.33) | better (-0.64; > 0.62) |
| GRU (fixed recipe), cold start [RWTH S1] | SFAN cold | better (-1.24; > 0.23) | worse (+3.44; > 2.01) |
| GRU (Paderborn-tuned), oracle start [RWTH S1] | SFAN lsq | better (-0.69; > 0.33) | better (-0.73; > 0.53) |
| GRU (Paderborn-tuned), cold start [RWTH S1] | SFAN cold | better (-1.28; > 0.23) | worse (+2.69; > 1.96) |
| LSTM (fixed recipe), oracle start [RWTH S1] | SFAN lsq | better (-0.62; > 0.33) | indistinguishable (+0.78; ≤ 0.89) |
| LSTM (fixed recipe), cold start [RWTH S1] | SFAN cold | better (-1.05; > 0.23) | worse (+3.19; > 2.07) |
| LSTM (Paderborn-tuned), oracle start [RWTH S1] | SFAN lsq | better (-0.46; > 0.33) | worse (+1.44; > 0.51) |
| LSTM (Paderborn-tuned), cold start [RWTH S1] | SFAN cold | better (-1.27; > 0.23) | worse (+2.86; > 1.69) |
| TCN raw input, tcn-oracle [RWTH S1] | SFAN lsq | indistinguishable (-0.33; ≤ 0.33) | worse (+1.13; > 0.51) |
| TCN raw input, tcn-cold [RWTH S1] | SFAN cold | better (-1.20; > 0.23) | worse (+4.00; > 0.47) |

**Tree sizes, RWTH 48 V drive cycles, fold `paper`** (leaves and serialized bytes, seed mean ± sd; every training row)

| model | leaves | serialized [MB] | training rows / leaf | hyper-parameters |
| --- | ---: | ---: | ---: | --- |
| random forest (fixed recipe) [RWTH A] | 588,696 ± 28 | 94.2 ± 0.0 | 0.20 | {"max_features": 0.3333333333333333, "min_samples_leaf": 20, "n_estimators": 200} |
| random forest (Paderborn-tuned = fixed) [RWTH A] | 588,696 ± 28 | 94.2 ± 0.0 | 0.20 | {"max_features": 0.3333333333333333, "min_samples_leaf": 20, "n_estimators": 200} |
| HGB (fixed recipe) [RWTH A] | 31,000 ± 0 | 3.8 ± 0.0 | 3.87 | {"l2_regularization": 0.0, "learning_rate": 0.05, "max_iter": 500, "max_leaf_nodes": 31} |
| HGB (Paderborn-tuned, 63 / 0.03) [RWTH A] | 63,000 ± 0 | 7.4 ± 0.0 | 1.91 | {"l2_regularization": 0.0, "learning_rate": 0.03, "max_iter": 500, "max_leaf_nodes": 63} |

**Training facts, RWTH 48 V drive cycles, fold `paper`** (best epoch / epochs run; validation score as each recipe defines it)

| model | seed | best epoch / epochs run | best val score | train time [s] |
| --- | ---: | ---: | ---: | ---: |
| GRU (fixed recipe), oracle start [RWTH A] | 0 | 269 / 370 | 0.001887 | 894 |
| GRU (fixed recipe), oracle start [RWTH A] | 1 | 354 / 455 | 0.002130 | 1049 |
| GRU (fixed recipe), oracle start [RWTH A] | 2 | 169 / 270 | 0.002432 | 871 |
| GRU (fixed recipe), cold start [RWTH A] | 0 | 104 / 205 | 0.004467 | 511 |
| GRU (fixed recipe), cold start [RWTH A] | 1 | 244 / 345 | 0.004114 | 794 |
| GRU (fixed recipe), cold start [RWTH A] | 2 | 319 / 420 | 0.003434 | 1210 |
| GRU (Paderborn-tuned), oracle start [RWTH A] | 0 | 414 / 515 | 0.002497 | 1248 |
| GRU (Paderborn-tuned), oracle start [RWTH A] | 1 | 274 / 375 | 0.002955 | 862 |
| GRU (Paderborn-tuned), oracle start [RWTH A] | 2 | 314 / 415 | 0.002066 | 1178 |
| GRU (Paderborn-tuned), cold start [RWTH A] | 0 | 414 / 515 | 0.003863 | 1246 |
| GRU (Paderborn-tuned), cold start [RWTH A] | 1 | 289 / 390 | 0.005281 | 892 |
| GRU (Paderborn-tuned), cold start [RWTH A] | 2 | 109 / 210 | 0.006594 | 602 |
| LSTM (fixed recipe), oracle start [RWTH A] | 0 | 414 / 515 | 0.003667 | 1188 |
| LSTM (fixed recipe), oracle start [RWTH A] | 1 | 404 / 505 | 0.004024 | 1150 |
| LSTM (fixed recipe), oracle start [RWTH A] | 2 | 329 / 430 | 0.007195 | 1334 |
| LSTM (fixed recipe), cold start [RWTH A] | 0 | 279 / 380 | 0.007398 | 893 |
| LSTM (fixed recipe), cold start [RWTH A] | 1 | 529 / 630 | 0.003635 | 1382 |
| LSTM (fixed recipe), cold start [RWTH A] | 2 | 254 / 355 | 0.005822 | 1107 |
| LSTM (Paderborn-tuned), oracle start [RWTH A] | 0 | 264 / 365 | 0.006716 | 640 |
| LSTM (Paderborn-tuned), oracle start [RWTH A] | 1 | 474 / 575 | 0.003765 | 1328 |
| LSTM (Paderborn-tuned), oracle start [RWTH A] | 2 | 269 / 370 | 0.004217 | 838 |
| LSTM (Paderborn-tuned), cold start [RWTH A] | 0 | 329 / 430 | 0.006216 | 750 |
| LSTM (Paderborn-tuned), cold start [RWTH A] | 1 | 629 / 730 | 0.007798 | 1597 |
| LSTM (Paderborn-tuned), cold start [RWTH A] | 2 | 249 / 350 | 0.008560 | 801 |
| TCN raw input, tcn-oracle [RWTH A] | 0 | 204 / 305 | 0.007507 | 231 |
| TCN raw input, tcn-oracle [RWTH A] | 1 | 329 / 430 | 0.005533 | 287 |
| TCN raw input, tcn-oracle [RWTH A] | 2 | 454 / 555 | 0.005916 | 472 |
| TCN raw input, tcn-cold [RWTH A] | 0 | 229 / 330 | 0.008188 | 248 |
| TCN raw input, tcn-cold [RWTH A] | 1 | 184 / 285 | 0.008743 | 174 |
| TCN raw input, tcn-cold [RWTH A] | 2 | 714 / 800 | 0.006798 | 649 |
| random forest (fixed recipe) [RWTH A] | 0 | – | 0.108549 | 143 |
| random forest (fixed recipe) [RWTH A] | 1 | – | 0.113619 | 153 |
| random forest (fixed recipe) [RWTH A] | 2 | – | 0.110303 | 172 |
| random forest (Paderborn-tuned = fixed) [RWTH A] | 0 | – | 0.108549 | 194 |
| random forest (Paderborn-tuned = fixed) [RWTH A] | 1 | – | 0.113619 | 178 |
| random forest (Paderborn-tuned = fixed) [RWTH A] | 2 | – | 0.110303 | 171 |
| HGB (fixed recipe) [RWTH A] | 0 | – | 0.187373 | 35 |
| HGB (fixed recipe) [RWTH A] | 1 | – | 0.187373 | 35 |
| HGB (fixed recipe) [RWTH A] | 2 | – | 0.187373 | 36 |
| HGB (Paderborn-tuned, 63 / 0.03) [RWTH A] | 0 | – | 0.160327 | 47 |
| HGB (Paderborn-tuned, 63 / 0.03) [RWTH A] | 1 | – | 0.160327 | 47 |
| HGB (Paderborn-tuned, 63 / 0.03) [RWTH A] | 2 | – | 0.160327 | 47 |
| GRU (fixed recipe), oracle start [RWTH S1] | 0 | 594 / 695 | 0.000879 | 1682 |
| GRU (fixed recipe), oracle start [RWTH S1] | 1 | 144 / 245 | 0.001856 | 510 |
| GRU (fixed recipe), oracle start [RWTH S1] | 2 | 394 / 495 | 0.001059 | 1350 |
| GRU (fixed recipe), cold start [RWTH S1] | 0 | 524 / 625 | 0.000698 | 1449 |
| GRU (fixed recipe), cold start [RWTH S1] | 1 | 99 / 200 | 0.003678 | 421 |
| GRU (fixed recipe), cold start [RWTH S1] | 2 | 414 / 515 | 0.000713 | 1369 |
| GRU (Paderborn-tuned), oracle start [RWTH S1] | 0 | 414 / 515 | 0.000941 | 1183 |
| GRU (Paderborn-tuned), oracle start [RWTH S1] | 1 | 459 / 560 | 0.000688 | 1355 |
| GRU (Paderborn-tuned), oracle start [RWTH S1] | 2 | 264 / 365 | 0.001446 | 974 |
| GRU (Paderborn-tuned), cold start [RWTH S1] | 0 | 654 / 755 | 0.000912 | 1882 |
| GRU (Paderborn-tuned), cold start [RWTH S1] | 1 | 679 / 780 | 0.000615 | 2043 |
| GRU (Paderborn-tuned), cold start [RWTH S1] | 2 | 344 / 445 | 0.001168 | 1206 |
| LSTM (fixed recipe), oracle start [RWTH S1] | 0 | 184 / 285 | 0.003010 | 679 |
| LSTM (fixed recipe), oracle start [RWTH S1] | 1 | 469 / 570 | 0.001968 | 1437 |
| LSTM (fixed recipe), oracle start [RWTH S1] | 2 | 254 / 355 | 0.003023 | 964 |
| LSTM (fixed recipe), cold start [RWTH S1] | 0 | 149 / 250 | 0.004479 | 559 |
| LSTM (fixed recipe), cold start [RWTH S1] | 1 | 294 / 395 | 0.003310 | 1176 |
| LSTM (fixed recipe), cold start [RWTH S1] | 2 | 449 / 550 | 0.001428 | 1405 |
| LSTM (Paderborn-tuned), oracle start [RWTH S1] | 0 | 274 / 375 | 0.002495 | 698 |
| LSTM (Paderborn-tuned), oracle start [RWTH S1] | 1 | 234 / 335 | 0.002761 | 810 |
| LSTM (Paderborn-tuned), oracle start [RWTH S1] | 2 | 199 / 300 | 0.003331 | 744 |
| LSTM (Paderborn-tuned), cold start [RWTH S1] | 0 | 509 / 610 | 0.001805 | 1387 |
| LSTM (Paderborn-tuned), cold start [RWTH S1] | 1 | 229 / 330 | 0.003356 | 760 |
| LSTM (Paderborn-tuned), cold start [RWTH S1] | 2 | 419 / 520 | 0.002587 | 896 |
| TCN raw input, tcn-oracle [RWTH S1] | 0 | 279 / 380 | 0.004511 | 284 |
| TCN raw input, tcn-oracle [RWTH S1] | 1 | 324 / 425 | 0.005149 | 369 |
| TCN raw input, tcn-oracle [RWTH S1] | 2 | 404 / 505 | 0.004166 | 439 |
| TCN raw input, tcn-cold [RWTH S1] | 0 | 289 / 390 | 0.002725 | 291 |
| TCN raw input, tcn-cold [RWTH S1] | 1 | 709 / 800 | 0.002619 | 671 |
| TCN raw input, tcn-cold [RWTH S1] | 2 | 374 / 475 | 0.002659 | 404 |

## HUST 13-node IPMSM, fold `released`

Classes read: GRU (`gru`); LSTM (`lstm`); raw-input TCN (`tcn`); EWMA-TCN (`ewma_tcn`); random forest (`rf`); histogram gradient boosting (`hgb`).

Training rows: 75,027 (12 sessions, 20.8 h at 1 s; data/processed/hust/splits.json (fold released) + profiles.npz lengths).

### hust4

| model | start class | parameters | samples / parameter | rotor MSE [K²] | rotor L∞ [K] | 4-node mean MSE [K²] | 4-node max L∞ [K] | held-out 14 rotor MSE / L∞ | verdict rotor MSE / L∞ | verdict 4-node MSE / L∞ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| SFAN v3d-hust4 (lsq t=0; step 12) | SFAN comparator (oracle) | 1,355 | 55.4 | 2.40 ± 0.27 | 3.85 ± 0.12 | 1.44 ± 0.12 | 3.95 ± 0.18 | – | – | – |
| SFAN v3d-hust4 (cold; step 12) | SFAN comparator (cold) | 1,355 | 55.4 | 4.23 ± 0.28 | 4.91 ± 0.13 | 2.20 ± 0.07 | 5.62 ± 0.01 | – | – | – |
| GRU (fixed recipe), oracle start [HUST hust4] | oracle | 26,564 (24,987 + 1,577) | 2.8 | 10.14 ± 7.44 | 7.18 ± 1.53 | 4.51 ± 1.58 | 7.92 ± 0.68 | 143.54 ± 51.60 / 15.97 ± 1.84 | worse / worse (vs lsq) | worse / worse |
| GRU (fixed recipe), cold start [HUST hust4] | cold | 24,987 | 3.0 | 20.09 ± 9.61 | 19.52 ± 0.82 | 15.03 ± 0.47 | 19.52 ± 0.82 | 37.24 ± 20.62 / 18.50 ± 0.83 | worse / worse (vs cold) | worse / worse |
| GRU (Paderborn-tuned), oracle start [HUST hust4] | oracle | 26,564 (24,987 + 1,577) | 2.8 | 17.08 ± 3.84 | 9.07 ± 0.94 | 6.94 ± 0.20 | 9.36 ± 0.53 | 104.73 ± 25.17 / 13.58 ± 2.85 | worse / worse (vs lsq) | worse / worse |
| GRU (Paderborn-tuned), cold start [HUST hust4] | cold | 24,987 | 3.0 | 34.25 ± 1.49 | 21.10 ± 0.37 | 13.23 ± 1.15 | 21.10 ± 0.37 | 15.49 ± 6.36 / 20.13 ± 0.39 | worse / worse (vs cold) | worse / worse |
| LSTM (fixed recipe), oracle start [HUST hust4] | oracle | 27,694 (24,996 + 2,698) | 2.7 | 29.94 ± 18.47 | 15.94 ± 7.94 | 17.77 ± 15.43 | 16.08 ± 8.13 | 120.43 ± 83.55 / 14.08 ± 6.03 | worse / worse (vs lsq) | worse / worse |
| LSTM (fixed recipe), cold start [HUST hust4] | cold | 24,996 | 3.0 | 54.33 ± 15.59 | 19.24 ± 0.67 | 26.36 ± 11.08 | 19.24 ± 0.67 | 23.35 ± 14.10 / 18.23 ± 0.69 | worse / worse (vs cold) | worse / worse |
| LSTM (Paderborn-tuned), oracle start [HUST hust4] | oracle | 17,934 (15,844 + 2,090) | 4.2 | 32.97 ± 30.94 | 13.23 ± 3.08 | 16.94 ± 12.75 | 13.23 ± 3.08 | 65.23 ± 69.57 / 11.48 ± 4.25 | indist. / worse (vs lsq) | worse / worse |
| LSTM (Paderborn-tuned), cold start [HUST hust4] | cold | 15,844 | 4.7 | 33.17 ± 8.32 | 19.78 ± 0.43 | 15.22 ± 1.49 | 19.78 ± 0.43 | 21.53 ± 1.91 / 18.79 ± 0.45 | worse / worse (vs cold) | worse / worse |
| TCN raw input, tcn-oracle [HUST hust4] | oracle | 25,951 | 2.9 | 16.44 ± 5.07 | 10.85 ± 0.21 | 6.45 ± 0.73 | 10.85 ± 0.21 | 330.10 ± 93.56 / 22.67 ± 3.22 | worse / worse (vs lsq) | worse / worse |
| TCN raw input, tcn-cold [HUST hust4] | cold | 25,627 | 2.9 | 15.77 ± 1.91 | 10.73 ± 0.72 | 7.05 ± 0.77 | 10.73 ± 0.72 | 23.23 ± 6.68 / 8.77 ± 1.15 | worse / worse (vs cold) | worse / worse |
| EWMA-TCN (step-1 recipe) [HUST hust4] | cold | 7,924 | 9.5 | 55.95 ± 4.95 | 25.11 ± 1.46 | 22.18 ± 2.25 | 25.22 ± 1.60 | 16.37 ± 4.65 / 7.22 ± 1.28 | worse / worse (vs cold) | worse / worse |
| random forest (fixed recipe) [HUST hust4] | cold | 362,426 leaves (sd 102) | 0.2 / leaf | 23.98 ± 0.01 | 21.10 ± 0.39 | 16.00 ± 0.37 | 21.10 ± 0.39 | 49.03 ± 3.27 / 12.78 ± 0.42 | worse / worse (vs cold) | worse / worse |
| random forest (Paderborn-tuned = fixed) [HUST hust4] | cold | 362,426 leaves (sd 102) | 0.2 / leaf | 23.98 ± 0.01 | 21.10 ± 0.39 | 16.00 ± 0.37 | 21.10 ± 0.39 | 49.03 ± 3.27 / 12.78 ± 0.42 | worse / worse (vs cold) | worse / worse |
| HGB (fixed recipe) [HUST hust4] | cold | 62,000 leaves | 1.2 / leaf | 46.29 ± 0.00 | 21.47 ± 0.00 | 21.92 ± 0.00 | 23.54 ± 0.00 | 13.39 ± 0.00 / 11.69 ± 0.00 | worse / worse (vs cold) | worse / worse |
| HGB (Paderborn-tuned, 63 / 0.03) [HUST hust4] | cold | 126,000 leaves | 0.6 / leaf | 43.39 ± 0.00 | 23.02 ± 0.00 | 20.80 ± 0.00 | 28.11 ± 0.00 | 11.28 ± 0.00 / 10.31 ± 0.00 | worse / worse (vs cold) | worse / worse |

Per node, hust4 (MSE [K²] / L∞ [K] over 6 + 15 concatenated, seed means):

| model | active_wind | slotside | outer_yoke |
| --- | ---: | ---: | ---: |
| SFAN v3d-hust4 (lsq t=0; step 12) | 1.15 / 3.46 | 1.50 / 3.90 | 0.73 / 2.98 |
| SFAN v3d-hust4 (cold; step 12) | 1.55 / 4.41 | 1.95 / 5.62 | 1.06 / 3.10 |
| GRU (fixed recipe), oracle start [HUST hust4] | 2.98 / 5.82 | 3.66 / 5.74 | 1.24 / 4.01 |
| GRU (fixed recipe), cold start [HUST hust4] | 14.95 / 12.87 | 16.06 / 13.72 | 9.01 / 7.39 |
| GRU (Paderborn-tuned), oracle start [HUST hust4] | 4.06 / 6.60 | 5.63 / 7.11 | 0.98 / 3.86 |
| GRU (Paderborn-tuned), cold start [HUST hust4] | 7.10 / 13.57 | 9.29 / 14.74 | 2.30 / 5.87 |
| LSTM (fixed recipe), oracle start [HUST hust4] | 16.19 / 12.59 | 21.98 / 14.05 | 2.99 / 5.04 |
| LSTM (fixed recipe), cold start [HUST hust4] | 20.30 / 11.36 | 26.78 / 12.80 | 4.05 / 6.40 |
| LSTM (Paderborn-tuned), oracle start [HUST hust4] | 12.80 / 9.39 | 17.09 / 10.93 | 4.89 / 5.63 |
| LSTM (Paderborn-tuned), cold start [HUST hust4] | 10.08 / 10.94 | 12.36 / 11.97 | 5.29 / 6.62 |
| TCN raw input, tcn-oracle [HUST hust4] | 3.28 / 6.49 | 5.11 / 6.78 | 0.98 / 3.44 |
| TCN raw input, tcn-cold [HUST hust4] | 4.28 / 6.65 | 5.55 / 7.22 | 2.60 / 4.85 |
| EWMA-TCN (step-1 recipe) [HUST hust4] | 15.09 / 20.62 | 15.56 / 20.40 | 2.13 / 4.59 |
| random forest (fixed recipe) [HUST hust4] | 16.77 / 16.76 | 21.24 / 19.94 | 2.04 / 5.53 |
| random forest (Paderborn-tuned = fixed) [HUST hust4] | 16.77 / 16.76 | 21.24 / 19.94 | 2.04 / 5.53 |
| HGB (fixed recipe) [HUST hust4] | 16.78 / 21.68 | 24.02 / 23.54 | 0.60 / 3.02 |
| HGB (Paderborn-tuned, 63 / 0.03) [HUST hust4] | 19.63 / 24.79 | 19.52 / 28.11 | 0.65 / 3.39 |

**Verdicts, HUST 13-node IPMSM, fold `released`** (cell = verdict (Δ = row − SFAN seed mean; |Δ| against the threshold = the larger of the two seed sds, ddof 0))

| model | against | rotor MSE [K²] | rotor L∞ [K] | 4-node mean MSE [K²] | 4-node max L∞ [K] |
| --- | --- | --- | --- | --- | --- |
| GRU (fixed recipe), oracle start [HUST hust4] | SFAN lsq | worse (+7.74; > 7.44) | worse (+3.32; > 1.53) | worse (+3.06; > 1.58) | worse (+3.97; > 0.68) |
| GRU (fixed recipe), cold start [HUST hust4] | SFAN cold | worse (+15.86; > 9.61) | worse (+14.62; > 0.82) | worse (+12.83; > 0.47) | worse (+13.90; > 0.82) |
| GRU (Paderborn-tuned), oracle start [HUST hust4] | SFAN lsq | worse (+14.67; > 3.84) | worse (+5.22; > 0.94) | worse (+5.49; > 0.20) | worse (+5.41; > 0.53) |
| GRU (Paderborn-tuned), cold start [HUST hust4] | SFAN cold | worse (+30.02; > 1.49) | worse (+16.19; > 0.37) | worse (+11.04; > 1.15) | worse (+15.47; > 0.37) |
| LSTM (fixed recipe), oracle start [HUST hust4] | SFAN lsq | worse (+27.54; > 18.47) | worse (+12.09; > 7.94) | worse (+16.33; > 15.43) | worse (+12.12; > 8.13) |
| LSTM (fixed recipe), cold start [HUST hust4] | SFAN cold | worse (+50.10; > 15.59) | worse (+14.33; > 0.67) | worse (+24.17; > 11.08) | worse (+13.61; > 0.67) |
| LSTM (Paderborn-tuned), oracle start [HUST hust4] | SFAN lsq | indistinguishable (+30.57; ≤ 30.94) | worse (+9.38; > 3.08) | worse (+15.49; > 12.75) | worse (+9.28; > 3.08) |
| LSTM (Paderborn-tuned), cold start [HUST hust4] | SFAN cold | worse (+28.94; > 8.32) | worse (+14.87; > 0.43) | worse (+13.02; > 1.49) | worse (+14.15; > 0.43) |
| TCN raw input, tcn-oracle [HUST hust4] | SFAN lsq | worse (+14.04; > 5.07) | worse (+7.00; > 0.21) | worse (+5.01; > 0.73) | worse (+6.90; > 0.21) |
| TCN raw input, tcn-cold [HUST hust4] | SFAN cold | worse (+11.54; > 1.91) | worse (+5.82; > 0.72) | worse (+4.85; > 0.77) | worse (+5.10; > 0.72) |
| EWMA-TCN (step-1 recipe) [HUST hust4] | SFAN cold | worse (+51.72; > 4.95) | worse (+20.20; > 1.46) | worse (+19.98; > 2.25) | worse (+19.59; > 1.60) |
| random forest (fixed recipe) [HUST hust4] | SFAN cold | worse (+19.75; > 0.28) | worse (+16.19; > 0.39) | worse (+13.81; > 0.37) | worse (+15.47; > 0.39) |
| random forest (Paderborn-tuned = fixed) [HUST hust4] | SFAN cold | worse (+19.75; > 0.28) | worse (+16.19; > 0.39) | worse (+13.81; > 0.37) | worse (+15.47; > 0.39) |
| HGB (fixed recipe) [HUST hust4] | SFAN cold | worse (+42.07; > 0.28) | worse (+16.56; > 0.13) | worse (+19.72; > 0.07) | worse (+17.92; > 0.01) |
| HGB (Paderborn-tuned, 63 / 0.03) [HUST hust4] | SFAN cold | worse (+39.16; > 0.28) | worse (+18.11; > 0.13) | worse (+18.60; > 0.07) | worse (+22.48; > 0.01) |

**Tree sizes, HUST 13-node IPMSM, fold `released`** (leaves and serialized bytes, seed mean ± sd; every training row)

| model | leaves | serialized [MB] | training rows / leaf | hyper-parameters |
| --- | ---: | ---: | ---: | --- |
| random forest (fixed recipe) [HUST hust4] | 362,426 ± 102 | 69.6 ± 0.0 | 0.21 | {"max_features": 0.3333333333333333, "min_samples_leaf": 20, "n_estimators": 200} |
| random forest (Paderborn-tuned = fixed) [HUST hust4] | 362,426 ± 102 | 69.6 ± 0.0 | 0.21 | {"max_features": 0.3333333333333333, "min_samples_leaf": 20, "n_estimators": 200} |
| HGB (fixed recipe) [HUST hust4] | 62,000 ± 0 | 8.1 ± 0.0 | 1.21 | {"l2_regularization": 0.0, "learning_rate": 0.05, "max_iter": 500, "max_leaf_nodes": 31} |
| HGB (Paderborn-tuned, 63 / 0.03) [HUST hust4] | 126,000 ± 0 | 15.2 ± 0.0 | 0.60 | {"l2_regularization": 0.0, "learning_rate": 0.03, "max_iter": 500, "max_leaf_nodes": 63} |

**Training facts, HUST 13-node IPMSM, fold `released`** (best epoch / epochs run; validation score as each recipe defines it)

| model | seed | best epoch / epochs run | best val score | train time [s] |
| --- | ---: | ---: | ---: | ---: |
| GRU (fixed recipe), oracle start [HUST hust4] | 0 | 254 / 355 | 0.014818 | 753 |
| GRU (fixed recipe), oracle start [HUST hust4] | 1 | 209 / 310 | 0.025276 | 600 |
| GRU (fixed recipe), oracle start [HUST hust4] | 2 | 104 / 205 | 0.027978 | 386 |
| GRU (fixed recipe), cold start [HUST hust4] | 0 | 349 / 450 | 0.030168 | 964 |
| GRU (fixed recipe), cold start [HUST hust4] | 1 | 144 / 245 | 0.040281 | 467 |
| GRU (fixed recipe), cold start [HUST hust4] | 2 | 309 / 410 | 0.027490 | 742 |
| GRU (Paderborn-tuned), oracle start [HUST hust4] | 0 | 179 / 280 | 0.024350 | 596 |
| GRU (Paderborn-tuned), oracle start [HUST hust4] | 1 | 414 / 515 | 0.011538 | 972 |
| GRU (Paderborn-tuned), oracle start [HUST hust4] | 2 | 179 / 280 | 0.027693 | 515 |
| GRU (Paderborn-tuned), cold start [HUST hust4] | 0 | 469 / 570 | 0.015964 | 1248 |
| GRU (Paderborn-tuned), cold start [HUST hust4] | 1 | 739 / 800 | 0.018500 | 1624 |
| GRU (Paderborn-tuned), cold start [HUST hust4] | 2 | 334 / 435 | 0.029782 | 790 |
| LSTM (fixed recipe), oracle start [HUST hust4] | 0 | 579 / 680 | 0.016279 | 1569 |
| LSTM (fixed recipe), oracle start [HUST hust4] | 1 | 4 / 105 | 0.554590 | 199 |
| LSTM (fixed recipe), oracle start [HUST hust4] | 2 | 764 / 800 | 0.016074 | 1479 |
| LSTM (fixed recipe), cold start [HUST hust4] | 0 | 329 / 430 | 0.047436 | 913 |
| LSTM (fixed recipe), cold start [HUST hust4] | 1 | 529 / 630 | 0.022569 | 1185 |
| LSTM (fixed recipe), cold start [HUST hust4] | 2 | 474 / 575 | 0.018923 | 1099 |
| LSTM (Paderborn-tuned), oracle start [HUST hust4] | 0 | 429 / 530 | 0.024600 | 1056 |
| LSTM (Paderborn-tuned), oracle start [HUST hust4] | 1 | 654 / 755 | 0.020311 | 1513 |
| LSTM (Paderborn-tuned), oracle start [HUST hust4] | 2 | 529 / 630 | 0.026360 | 1205 |
| LSTM (Paderborn-tuned), cold start [HUST hust4] | 0 | 474 / 575 | 0.031623 | 1152 |
| LSTM (Paderborn-tuned), cold start [HUST hust4] | 1 | 374 / 475 | 0.034783 | 983 |
| LSTM (Paderborn-tuned), cold start [HUST hust4] | 2 | 649 / 750 | 0.025788 | 1216 |
| TCN raw input, tcn-oracle [HUST hust4] | 0 | 139 / 240 | 0.053976 | 164 |
| TCN raw input, tcn-oracle [HUST hust4] | 1 | 274 / 375 | 0.026354 | 175 |
| TCN raw input, tcn-oracle [HUST hust4] | 2 | 99 / 200 | 0.051115 | 92 |
| TCN raw input, tcn-cold [HUST hust4] | 0 | 339 / 440 | 0.031927 | 256 |
| TCN raw input, tcn-cold [HUST hust4] | 1 | 329 / 430 | 0.030375 | 198 |
| TCN raw input, tcn-cold [HUST hust4] | 2 | 484 / 585 | 0.045386 | 272 |
| EWMA-TCN (step-1 recipe) [HUST hust4] | 0 | 0 / 16 | 13.800107 | 15 |
| EWMA-TCN (step-1 recipe) [HUST hust4] | 1 | 0 / 16 | 12.609915 | 12 |
| EWMA-TCN (step-1 recipe) [HUST hust4] | 2 | 1 / 17 | 16.226483 | 12 |
| random forest (fixed recipe) [HUST hust4] | 0 | – | 0.046674 | 127 |
| random forest (fixed recipe) [HUST hust4] | 1 | – | 0.052515 | 132 |
| random forest (fixed recipe) [HUST hust4] | 2 | – | 0.057226 | 147 |
| random forest (Paderborn-tuned = fixed) [HUST hust4] | 0 | – | 0.046674 | 167 |
| random forest (Paderborn-tuned = fixed) [HUST hust4] | 1 | – | 0.052515 | 167 |
| random forest (Paderborn-tuned = fixed) [HUST hust4] | 2 | – | 0.057226 | 158 |
| HGB (fixed recipe) [HUST hust4] | 0 | – | 0.057647 | 83 |
| HGB (fixed recipe) [HUST hust4] | 1 | – | 0.057647 | 79 |
| HGB (fixed recipe) [HUST hust4] | 2 | – | 0.057647 | 79 |
| HGB (Paderborn-tuned, 63 / 0.03) [HUST hust4] | 0 | – | 0.057132 | 105 |
| HGB (Paderborn-tuned, 63 / 0.03) [HUST hust4] | 1 | – | 0.057132 | 83 |
| HGB (Paderborn-tuned, 63 / 0.03) [HUST hust4] | 2 | – | 0.057132 | 82 |

**Notes.**

- Caveat: the recipes were tuned on Paderborn and are transferred, not retuned (every tuned row: the GRU's §36.18 winner, the HGB grid winner of 37.2 D; the RF winner is its fixed recipe); no search ran on these datasets.
- Caveat: RWTH's test cycles 32 and 34 are inferred, not named by the paper (step 12 §0.2).
- Caveat: the HUST LSTM published row (Liu 2024) is on the authors' own test cycle, not on sessions 6 + 15 (step 12 §0.11); it is not a comparator here.
- Caveat: the small sets show the recurrent models' overfitting (a few training rows per parameter, and the rows are strongly autocorrelated: the independent unit is the cycle / session, 35 on RWTH, 12 on HUST), which is part of what the comparison measures.
- Caveat: the EWMA spans (840, 1320, 3360, 6360 samples) and the EWMA-TCN window (32 samples) are unchanged in samples: at Ts = 1 s they span twice the time of the 2-Hz Paderborn set ("the EWMA spans unchanged").
- Caveat: the S1 oracle start map and the S1 tcn-oracle see phi(0), which includes the measured winding temperature at t = 0.
- SFAN comparators: the step-12 record (`reports/step12_tables.json`, per-seed values; every cell checked against `reports/step12_tables.md` before the read), not re-read; their parameter counts from the same JSON's timing rows.
- Parameters of an oracle GRU / LSTM row include its start map Linear(O + F → state); the tcn-oracle has no start map (its first-level weights on the O constant t = 0 channels are inside its count); trees: leaves.
- Samples per parameter = every row of the fold's training sessions / the effective count (trees: / the seed-mean leaves; fitted on every row).
- Reads: hust ['ewma_tcn', 'rf', 'hgb'] (SFAN rows: first read); rwth ['rf', 'hgb'] (SFAN rows: first read); rwth ['gru', 'tcn'] (SFAN rows: re-read, identical to the stored rows); hust ['gru', 'tcn'] (SFAN rows: re-read, identical to the stored rows); rwth ['lstm'] (SFAN rows: re-read, identical to the stored rows); hust ['lstm'] (SFAN rows: re-read, identical to the stored rows).

