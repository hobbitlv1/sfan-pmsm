# Step 17: the baselines retrained under the protocol, against SFAN v3d

Read per model class (one read per model class, after all its folders exist) by `scripts/17_baselines_collect.py`: GRU (`gru`); LSTM (`lstm`); raw-input TCN (`tcn`); EWMA-TCN (`ewma_tcn`); random forest (`rf`); histogram gradient boosting (`hgb`). Every model class is read.

Seed mean ± sd (ddof 0) over seeds 0–2; the SFAN metric code (`thermal.eval.ensemble.headline_row` on each run's metrics.json) through `scripts/16_gru_collect.py` itself (`read_folder`, `summarise`): the SFAN rows are the step-16 report's (same folders, same functions); every model row is read by the same functions. Inputs: the 14 φ channels at 2 Hz with the slew de-glitch (`dg-slew1`), the four standardised targets (the EWMA-TCN and the trees: see the notes). Nothing to adopt (the specification "Decision"): a "retrained baselines" table of the ablation record (REPORT §5.8, the paper's ablation section), the GRU rows moved into it; no row of this read is placed beside the published numbers.

**Verdict rule.** §34 larger-sd rule: a row is called better / worse than its SFAN comparator only when the three-seed means differ by more than the larger of the two seed sds (ddof 0); otherwise indistinguishable; n/a when a value is not finite. The verdict is the row's: better = lower error than SFAN. Oracle-class rows (GRU / LSTM oracle, tcn-oracle: the lsq information set) against SFAN v3d f0-rest and against SFAN v3d lsq; cold-class rows (GRU / LSTM cold, tcn-cold, EWMA-TCN, RF, HGB) against SFAN v3d cold. Signals: pooled pm MSE and pm raw L∞ (primary), 4-target MSE and L∞ (secondary); the B' 0.25-Hz values are shown, not judged.

**Table B0. Parameters and training samples per parameter** (training rows of the fold / effective parameters; rows from `reports/step17_samples_per_param.json` via `size_ladder.train_rows`)

| model | start class | parameters (effective) | samples / parameter, C (1,149,194 rows, 62 sessions) | samples / parameter, A' (1,178,135 rows, 63 sessions) | samples / parameter, B' (1,242,039 rows, 66 sessions) |
| --- | --- | ---: | ---: | ---: | ---: |
| GRU (fixed recipe, §36.14 B), oracle start | oracle | 26,564 (24,987 + 1,577) | 43.3 | 44.4 | 46.8 |
| GRU (fixed recipe, §36.14 B), cold start (h₀ = 0) | cold | 24,987 | 46.0 | 47.1 | 49.7 |
| GRU (tuned on validation, §36.18), oracle start | oracle | 26,564 (24,987 + 1,577) | 43.3 | 44.4 | 46.8 |
| GRU (tuned on validation, §36.18), cold start (h₀ = 0) | cold | 24,987 | 46.0 | 47.1 | 49.7 |
| LSTM (fixed recipe, §37.2 A), oracle start | oracle | 27,694 (24,996 + 2,698) | 41.5 | 42.5 | 44.8 |
| LSTM (fixed recipe, §37.2 A), cold start (h₀ = c₀ = 0) | cold | 24,996 | 46.0 | 47.1 | 49.7 |
| LSTM (tuned on validation, §37.2 A), oracle start | oracle | 17,934 (15,844 + 2,090) | 64.1 | 65.7 | 69.3 |
| LSTM (tuned on validation, §37.2 A), cold start (h₀ = c₀ = 0) | cold | 15,844 | 72.5 | 74.4 | 78.4 |
| TCN, raw input (§37.2 B), tcn-oracle (t = 0 temperatures as four constant inputs) | oracle | 25,951 | 44.3 | 45.4 | 47.9 |
| TCN, raw input (§37.2 B), tcn-cold (zero padding before t = 0) | cold | 25,627 | 44.8 | 46.0 | 48.5 |
| EWMA-TCN (step-1 recipe, §37.2 C)ᵃ | cold | 7,924 | 145.0 | 148.7 | 156.7 |
| random forest (fixed recipe, §37.2 D)ᵇ | cold | 564,261 leaves (sd 29) | 2.0 / leaf | 2.0 / leaf | 2.0 / leaf |
| random forest (tuned on val 71, §37.2 D)ᵇ | cold | 564,261 leaves (sd 29) | 2.0 / leaf | 2.0 / leaf | 2.0 / leaf |
| HGB (fixed recipe, §37.2 D)ᵇ | cold | 62,000 leaves | 18.5 / leaf | 19.0 / leaf | 20.0 / leaf |
| HGB (tuned on val 71, §37.2 D)ᵇ | cold | 126,000 leaves | 9.1 / leaf | 9.4 / leaf | 9.9 / leaf |
| SFAN v3d, f0-rest (declared comparable, §36.15) | oracle (lsq information) | 1,355 | 848.1 | 869.5 | 916.6 |
| SFAN v3d, lsq (previous declared rule) | oracle (lsq information) | 1,355 | 848.1 | 869.5 | 916.6 |
| SFAN v3d, cold | cold | 1,355 | 848.1 | 869.5 | 916.6 |

**Table B0b. Tree sizes per fold** (leaves and serialized bytes, seed mean ± sd; fitted rows per leaf = every 10th training row / leaves)

| fold | model | leaves | serialized [MB] | fitted rows / leaf | training rows / leaf | hyper-parameters |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| C | random forest (fixed recipe, §37.2 D)ᵇ | 564,261 ± 29 | 108.4 ± 0.0 | 0.2 ± 0.0 | 2.0 | {"max_features": 0.3333333333333333, "min_samples_leaf": 20, "n_estimators": 200} |
| C | random forest (tuned on val 71, §37.2 D)ᵇ | 564,261 ± 29 | 108.4 ± 0.0 | 0.2 ± 0.0 | 2.0 | {"max_features": 0.3333333333333333, "min_samples_leaf": 20, "n_estimators": 200} |
| C | HGB (fixed recipe, §37.2 D)ᵇ | 62,000 ± 0 | 8.1 ± 0.0 | 1.9 ± 0.0 | 18.5 | {"l2_regularization": 0.0, "learning_rate": 0.05, "max_iter": 500, "max_leaf_nodes": 31} |
| C | HGB (tuned on val 71, §37.2 D)ᵇ | 126,000 ± 0 | 15.2 ± 0.0 | 0.9 ± 0.0 | 9.1 | {"l2_regularization": 0.0, "learning_rate": 0.03, "max_iter": 500, "max_leaf_nodes": 63} |
| A' | random forest (fixed recipe, §37.2 D)ᵇ | 578,708 ± 129 | 111.1 ± 0.0 | 0.2 ± 0.0 | 2.0 | {"max_features": 0.3333333333333333, "min_samples_leaf": 20, "n_estimators": 200} |
| A' | random forest (tuned on val 71, §37.2 D)ᵇ | 578,708 ± 129 | 111.1 ± 0.0 | 0.2 ± 0.0 | 2.0 | {"max_features": 0.3333333333333333, "min_samples_leaf": 20, "n_estimators": 200} |
| A' | HGB (fixed recipe, §37.2 D)ᵇ | 62,000 ± 0 | 8.1 ± 0.0 | 1.9 ± 0.0 | 19.0 | {"l2_regularization": 0.0, "learning_rate": 0.05, "max_iter": 500, "max_leaf_nodes": 31} |
| A' | HGB (tuned on val 71, §37.2 D)ᵇ | 126,000 ± 0 | 15.2 ± 0.0 | 0.9 ± 0.0 | 9.4 | {"l2_regularization": 0.0, "learning_rate": 0.03, "max_iter": 500, "max_leaf_nodes": 63} |
| B' | random forest (fixed recipe, §37.2 D)ᵇ | 609,985 ± 47 | 117.2 ± 0.0 | 0.2 ± 0.0 | 2.0 | {"max_features": 0.3333333333333333, "min_samples_leaf": 20, "n_estimators": 200} |
| B' | random forest (tuned on val 71, §37.2 D)ᵇ | 609,985 ± 47 | 117.2 ± 0.0 | 0.2 ± 0.0 | 2.0 | {"max_features": 0.3333333333333333, "min_samples_leaf": 20, "n_estimators": 200} |
| B' | HGB (fixed recipe, §37.2 D)ᵇ | 62,000 ± 0 | 8.1 ± 0.0 | 2.0 ± 0.0 | 20.0 | {"l2_regularization": 0.0, "learning_rate": 0.05, "max_iter": 500, "max_leaf_nodes": 31} |
| B' | HGB (tuned on val 71, §37.2 D)ᵇ | 126,000 ± 0 | 15.2 ± 0.0 | 1.0 ± 0.0 | 9.9 | {"l2_regularization": 0.0, "learning_rate": 0.03, "max_iter": 500, "max_leaf_nodes": 63} |

**Table B1. Fold C (16, 20, 48, 53, 60): test sessions, pooled** (pm MSE / raw L∞, 4-target MSE / L∞; verdict of the row against SFAN v3d on pm MSE / pm L∞)

| model | start class | parameters | samples / parameter | pm MSE [K²] | pm L∞ [K] | 4-target MSE [K²] | 4-target L∞ [K] | vs SFAN f0-rest | vs SFAN lsq | vs SFAN cold |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| SFAN v3d, f0-rest (declared comparable, §36.15) | SFAN (comparator) | 1,355 | 848.1 | 0.50 ± 0.06 | 3.30 ± 0.11 | 0.583 ± 0.049 | 5.02 ± 0.29 | – | – | – |
| SFAN v3d, lsq (previous declared rule) | SFAN (comparator) | 1,355 | 848.1 | 0.80 ± 0.05 | 7.11 ± 0.99 | 0.686 ± 0.056 | 7.14 ± 0.95 | – | – | – |
| SFAN v3d, cold | SFAN (comparator) | 1,355 | 848.1 | 7.88 ± 0.19 | 30.56 ± 0.05 | 2.640 ± 0.072 | 30.56 ± 0.05 | – | – | – |
| GRU (fixed recipe, §36.14 B), oracle start | oracle | 26,564 (24,987 + 1,577) | 43.3 | 6.01 ± 1.72 | 8.73 ± 1.81 | 3.350 ± 0.337 | 9.83 ± 1.45 | worse / worse | worse / indist. | – |
| GRU (fixed recipe, §36.14 B), cold start (h₀ = 0) | cold | 24,987 | 46.0 | 15.09 ± 2.81 | 38.95 ± 2.99 | 5.993 ± 1.129 | 38.95 ± 2.99 | – | – | worse / worse |
| GRU (tuned on validation, §36.18), oracle start | oracle | 26,564 (24,987 + 1,577) | 43.3 | 1.50 ± 0.38 | 9.46 ± 2.61 | 0.911 ± 0.117 | 10.34 ± 1.80 | worse / worse | worse / indist. | – |
| GRU (tuned on validation, §36.18), cold start (h₀ = 0) | cold | 24,987 | 46.0 | 15.87 ± 5.85 | 29.08 ± 1.44 | 5.179 ± 1.762 | 33.34 ± 1.73 | – | – | worse / better |
| LSTM (fixed recipe, §37.2 A), oracle start | oracle | 27,694 (24,996 + 2,698) | 41.5 | 3.08 ± 0.68 | 11.01 ± 3.02 | 2.069 ± 0.926 | 18.38 ± 11.23 | worse / worse | worse / worse | – |
| LSTM (fixed recipe, §37.2 A), cold start (h₀ = c₀ = 0) | cold | 24,996 | 46.0 | 13.55 ± 4.26 | 35.29 ± 8.29 | 5.406 ± 1.103 | 41.58 ± 4.54 | – | – | worse / indist. |
| LSTM (tuned on validation, §37.2 A), oracle start | oracle | 17,934 (15,844 + 2,090) | 64.1 | 3.03 ± 1.06 | 14.75 ± 6.73 | 1.556 ± 0.420 | 22.14 ± 4.01 | worse / worse | worse / worse | – |
| LSTM (tuned on validation, §37.2 A), cold start (h₀ = c₀ = 0) | cold | 15,844 | 72.5 | 10.46 ± 3.26 | 26.32 ± 1.99 | 5.011 ± 1.011 | 40.46 ± 10.71 | – | – | indist. / better |
| TCN, raw input (§37.2 B), tcn-oracle (t = 0 temperatures as four constant inputs) | oracle | 25,951 | 44.3 | 13.79 ± 3.09 | 16.72 ± 1.57 | 9.126 ± 1.405 | 16.72 ± 1.57 | worse / worse | worse / worse | – |
| TCN, raw input (§37.2 B), tcn-cold (zero padding before t = 0) | cold | 25,627 | 44.8 | 15.03 ± 0.70 | 30.22 ± 0.95 | 6.813 ± 0.832 | 30.22 ± 0.95 | – | – | worse / indist. |
| EWMA-TCN (step-1 recipe, §37.2 C)ᵃ | cold | 7,924 | 145.0 | 23.06 ± 3.86 | 26.40 ± 3.49 | 12.464 ± 2.241 | 34.26 ± 6.23 | – | – | worse / better |
| random forest (fixed recipe, §37.2 D)ᵇ | cold | 564,261 leaves (sd 29) | 2.0 | 27.49 ± 0.26 | 22.93 ± 0.35 | 15.911 ± 0.121 | 33.10 ± 0.37 | – | – | worse / better |
| random forest (tuned on val 71, §37.2 D)ᵇ | cold | 564,261 leaves (sd 29) | 2.0 | 27.49 ± 0.26 | 22.93 ± 0.35 | 15.911 ± 0.121 | 33.10 ± 0.37 | – | – | worse / better |
| HGB (fixed recipe, §37.2 D)ᵇ | cold | 62,000 leaves | 18.5 | 18.57 ± 0.00 | 20.63 ± 0.00 | 10.175 ± 0.000 | 24.28 ± 0.00 | – | – | worse / better |
| HGB (tuned on val 71, §37.2 D)ᵇ | cold | 126,000 leaves | 9.1 | 20.47 ± 0.00 | 22.26 ± 0.00 | 11.101 ± 0.000 | 33.52 ± 0.00 | – | – | worse / better |

**Table B2. Fold A' (60, 62, 74): test sessions, pooled** (pm MSE / raw L∞, 4-target MSE / L∞; verdict of the row against SFAN v3d on pm MSE / pm L∞)

| model | start class | parameters | samples / parameter | pm MSE [K²] | pm L∞ [K] | 4-target MSE [K²] | 4-target L∞ [K] | vs SFAN f0-rest | vs SFAN lsq | vs SFAN cold |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| SFAN v3d, f0-rest (declared comparable, §36.15) | SFAN (comparator) | 1,355 | 869.5 | 1.02 ± 0.07 | 5.67 ± 0.19 | 0.944 ± 0.040 | 5.67 ± 0.19 | – | – | – |
| SFAN v3d, lsq (previous declared rule) | SFAN (comparator) | 1,355 | 869.5 | 0.99 ± 0.07 | 5.65 ± 0.19 | 0.950 ± 0.040 | 5.65 ± 0.19 | – | – | – |
| SFAN v3d, cold | SFAN (comparator) | 1,355 | 869.5 | 1.52 ± 0.09 | 9.61 ± 0.32 | 1.204 ± 0.027 | 12.13 ± 0.15 | – | – | – |
| GRU (fixed recipe, §36.14 B), oracle start | oracle | 26,564 (24,987 + 1,577) | 44.4 | 4.37 ± 0.84 | 8.52 ± 1.10 | 3.044 ± 0.442 | 9.68 ± 1.42 | worse / worse | worse / worse | – |
| GRU (fixed recipe, §36.14 B), cold start (h₀ = 0) | cold | 24,987 | 47.1 | 7.56 ± 1.75 | 29.46 ± 2.63 | 3.803 ± 0.977 | 29.96 ± 1.97 | – | – | worse / worse |
| GRU (tuned on validation, §36.18), oracle start | oracle | 26,564 (24,987 + 1,577) | 44.4 | 1.56 ± 1.16 | 5.46 ± 0.55 | 0.963 ± 0.329 | 6.24 ± 0.48 | indist. / indist. | indist. / indist. | – |
| GRU (tuned on validation, §36.18), cold start (h₀ = 0) | cold | 24,987 | 47.1 | 4.99 ± 1.04 | 29.58 ± 1.09 | 3.111 ± 0.590 | 34.78 ± 2.66 | – | – | worse / worse |
| LSTM (fixed recipe, §37.2 A), oracle start | oracle | 27,694 (24,996 + 2,698) | 42.5 | 2.72 ± 0.59 | 8.65 ± 2.96 | 1.826 ± 0.466 | 17.44 ± 3.96 | worse / worse | worse / worse | – |
| LSTM (fixed recipe, §37.2 A), cold start (h₀ = c₀ = 0) | cold | 24,996 | 47.1 | 5.69 ± 1.24 | 23.81 ± 0.68 | 3.913 ± 0.913 | 32.03 ± 5.72 | – | – | worse / worse |
| LSTM (tuned on validation, §37.2 A), oracle start | oracle | 17,934 (15,844 + 2,090) | 65.7 | 3.22 ± 0.71 | 7.27 ± 2.82 | 1.913 ± 0.315 | 15.59 ± 2.04 | worse / indist. | worse / indist. | – |
| LSTM (tuned on validation, §37.2 A), cold start (h₀ = c₀ = 0) | cold | 15,844 | 74.4 | 9.12 ± 2.41 | 27.54 ± 2.17 | 4.292 ± 1.145 | 32.35 ± 5.65 | – | – | worse / worse |
| TCN, raw input (§37.2 B), tcn-oracle (t = 0 temperatures as four constant inputs) | oracle | 25,951 | 45.4 | 4.33 ± 0.67 | 8.03 ± 0.10 | 4.477 ± 0.608 | 13.67 ± 1.41 | worse / worse | worse / worse | – |
| TCN, raw input (§37.2 B), tcn-cold (zero padding before t = 0) | cold | 25,627 | 46.0 | 5.77 ± 0.30 | 22.63 ± 1.56 | 3.039 ± 0.255 | 22.63 ± 1.56 | – | – | worse / worse |
| EWMA-TCN (step-1 recipe, §37.2 C)ᵃ | cold | 7,924 | 148.7 | 15.15 ± 0.98 | 18.29 ± 2.84 | 11.372 ± 0.903 | 20.28 ± 1.64 | – | – | worse / worse |
| random forest (fixed recipe, §37.2 D)ᵇ | cold | 578,708 leaves (sd 129) | 2.0 | 21.18 ± 0.21 | 17.31 ± 0.37 | 12.800 ± 0.196 | 17.79 ± 0.38 | – | – | worse / worse |
| random forest (tuned on val 71, §37.2 D)ᵇ | cold | 578,708 leaves (sd 129) | 2.0 | 21.18 ± 0.21 | 17.31 ± 0.37 | 12.800 ± 0.196 | 17.79 ± 0.38 | – | – | worse / worse |
| HGB (fixed recipe, §37.2 D)ᵇ | cold | 62,000 leaves | 19.0 | 10.41 ± 0.00 | 13.89 ± 0.00 | 5.851 ± 0.000 | 13.89 ± 0.00 | – | – | worse / worse |
| HGB (tuned on val 71, §37.2 D)ᵇ | cold | 126,000 leaves | 9.4 | 11.94 ± 0.00 | 10.97 ± 0.00 | 6.585 ± 0.000 | 15.75 ± 0.00 | – | – | worse / worse |

**Table B3. Fold B' (65, 72): test sessions, pooled** (pm MSE / raw L∞, 4-target MSE / L∞; verdict of the row against SFAN v3d on pm MSE / pm L∞)

| model | start class | parameters | samples / parameter | pm MSE [K²] | pm L∞ [K] | 4-target MSE [K²] | 4-target L∞ [K] | vs SFAN f0-rest | vs SFAN lsq | vs SFAN cold |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| SFAN v3d, f0-rest (declared comparable, §36.15) | SFAN (comparator) | 1,355 | 916.6 | 0.74 ± 0.08 | 4.28 ± 0.17 | 0.818 ± 0.019 | 4.90 ± 0.30 | – | – | – |
| SFAN v3d, lsq (previous declared rule) | SFAN (comparator) | 1,355 | 916.6 | 0.77 ± 0.06 | 4.96 ± 0.22 | 0.781 ± 0.013 | 5.00 ± 0.27 | – | – | – |
| SFAN v3d, cold | SFAN (comparator) | 1,355 | 916.6 | 3.12 ± 0.13 | 12.08 ± 0.24 | 1.472 ± 0.023 | 12.08 ± 0.24 | – | – | – |
| GRU (fixed recipe, §36.14 B), oracle start | oracle | 26,564 (24,987 + 1,577) | 46.8 | 3.99 ± 1.19 | 5.90 ± 0.64 | 2.247 ± 0.247 | 7.56 ± 2.14 | worse / worse | worse / worse | – |
| GRU (fixed recipe, §36.14 B), cold start (h₀ = 0) | cold | 24,987 | 49.7 | 6.45 ± 2.06 | 31.83 ± 1.96 | 4.691 ± 1.032 | 34.07 ± 3.92 | – | – | worse / worse |
| GRU (tuned on validation, §36.18), oracle start | oracle | 26,564 (24,987 + 1,577) | 46.8 | 1.34 ± 0.45 | 3.87 ± 0.45 | 1.263 ± 0.378 | 5.84 ± 0.61 | worse / indist. | worse / better | – |
| GRU (tuned on validation, §36.18), cold start (h₀ = 0) | cold | 24,987 | 49.7 | 5.04 ± 1.63 | 30.27 ± 0.70 | 2.924 ± 0.754 | 36.55 ± 1.89 | – | – | worse / worse |
| LSTM (fixed recipe, §37.2 A), oracle start | oracle | 27,694 (24,996 + 2,698) | 44.8 | 2.46 ± 0.68 | 6.52 ± 2.61 | 1.617 ± 0.157 | 10.38 ± 1.07 | worse / indist. | worse / indist. | – |
| LSTM (fixed recipe, §37.2 A), cold start (h₀ = c₀ = 0) | cold | 24,996 | 49.7 | 11.65 ± 3.98 | 31.70 ± 2.47 | 5.754 ± 1.757 | 33.05 ± 2.99 | – | – | worse / worse |
| LSTM (tuned on validation, §37.2 A), oracle start | oracle | 17,934 (15,844 + 2,090) | 69.3 | 3.89 ± 1.66 | 6.22 ± 1.26 | 2.714 ± 1.203 | 8.81 ± 0.10 | worse / worse | worse / worse | – |
| LSTM (tuned on validation, §37.2 A), cold start (h₀ = c₀ = 0) | cold | 15,844 | 78.4 | 12.06 ± 2.88 | 32.42 ± 4.31 | 6.154 ± 1.849 | 39.22 ± 1.68 | – | – | worse / worse |
| TCN, raw input (§37.2 B), tcn-oracle (t = 0 temperatures as four constant inputs) | oracle | 25,951 | 47.9 | 6.99 ± 1.49 | 9.83 ± 0.59 | 6.087 ± 0.443 | 10.57 ± 1.09 | worse / worse | worse / worse | – |
| TCN, raw input (§37.2 B), tcn-cold (zero padding before t = 0) | cold | 25,627 | 48.5 | 8.33 ± 1.45 | 18.48 ± 3.03 | 5.197 ± 0.942 | 18.48 ± 3.03 | – | – | worse / worse |
| EWMA-TCN (step-1 recipe, §37.2 C)ᵃ | cold | 7,924 | 156.7 | 20.41 ± 1.24 | 24.32 ± 4.66 | 14.447 ± 1.273 | 48.28 ± 5.31 | – | – | worse / worse |
| random forest (fixed recipe, §37.2 D)ᵇ | cold | 609,985 leaves (sd 47) | 2.0 | 27.93 ± 0.50 | 16.74 ± 0.43 | 16.822 ± 0.432 | 44.74 ± 1.40 | – | – | worse / worse |
| random forest (tuned on val 71, §37.2 D)ᵇ | cold | 609,985 leaves (sd 47) | 2.0 | 27.93 ± 0.50 | 16.74 ± 0.43 | 16.822 ± 0.432 | 44.74 ± 1.40 | – | – | worse / worse |
| HGB (fixed recipe, §37.2 D)ᵇ | cold | 62,000 leaves | 20.0 | 18.69 ± 0.00 | 15.69 ± 0.00 | 8.497 ± 0.000 | 23.18 ± 0.00 | – | – | worse / worse |
| HGB (tuned on val 71, §37.2 D)ᵇ | cold | 126,000 leaves | 9.9 | 19.10 ± 0.00 | 16.10 ± 0.00 | 9.009 ± 0.000 | 22.56 ± 0.00 | – | – | worse / worse |

**Table B4. B' at 0.25 Hz** (the pfNDM / complexNDM rate, where the folder has it; 4-target MSE / L∞, pm MSE / L∞; shown, not judged)

| model | 4-target MSE [K²] | 4-target L∞ [K] | pm MSE [K²] | pm L∞ [K] |
| --- | ---: | ---: | ---: | ---: |
| SFAN v3d, f0-rest (declared comparable, §36.15) | 0.810 ± 0.019 | 4.69 ± 0.25 | 0.727 ± 0.077 | 2.73 ± 0.12 |
| SFAN v3d, lsq (previous declared rule) | 0.773 ± 0.013 | 4.69 ± 0.25 | 0.761 ± 0.063 | 3.08 ± 0.21 |
| SFAN v3d, cold | 1.464 ± 0.023 | 10.20 ± 0.24 | 3.111 ± 0.131 | 10.20 ± 0.24 |
| GRU (fixed recipe, §36.14 B), oracle start | 2.239 ± 0.247 | 6.96 ± 2.19 | 3.975 ± 1.193 | 4.88 ± 0.50 |
| GRU (fixed recipe, §36.14 B), cold start (h₀ = 0) | 4.660 ± 1.032 | 13.56 ± 4.40 | 6.401 ± 2.061 | 10.80 ± 2.02 |
| GRU (tuned on validation, §36.18), oracle start | 1.256 ± 0.378 | 5.58 ± 0.48 | 1.322 ± 0.451 | 3.35 ± 0.35 |
| GRU (tuned on validation, §36.18), cold start (h₀ = 0) | 2.891 ± 0.758 | 15.96 ± 6.25 | 4.995 ± 1.629 | 13.96 ± 3.44 |
| LSTM (fixed recipe, §37.2 A), oracle start | 1.599 ± 0.157 | 8.54 ± 0.93 | 2.445 ± 0.681 | 5.98 ± 2.45 |
| LSTM (fixed recipe, §37.2 A), cold start (h₀ = c₀ = 0) | 5.722 ± 1.756 | 23.27 ± 5.05 | 11.617 ± 3.979 | 19.29 ± 4.18 |
| LSTM (tuned on validation, §37.2 A), oracle start | 2.691 ± 1.197 | 7.07 ± 1.36 | 3.872 ± 1.658 | 5.80 ± 1.27 |
| LSTM (tuned on validation, §37.2 A), cold start (h₀ = c₀ = 0) | 6.087 ± 1.869 | 25.26 ± 7.32 | 12.006 ± 2.898 | 20.50 ± 7.70 |
| TCN, raw input (§37.2 B), tcn-oracle (t = 0 temperatures as four constant inputs) | 5.992 ± 0.452 | 10.27 ± 1.01 | 6.922 ± 1.493 | 8.71 ± 0.49 |
| TCN, raw input (§37.2 B), tcn-cold (zero padding before t = 0) | 5.100 ± 0.937 | 15.56 ± 2.70 | 8.253 ± 1.452 | 15.56 ± 2.70 |
| EWMA-TCN (step-1 recipe, §37.2 C)ᵃ | 14.408 ± 1.269 | 47.41 ± 5.85 | 20.384 ± 1.236 | 23.61 ± 4.01 |
| random forest (fixed recipe, §37.2 D)ᵇ | 16.789 ± 0.431 | 43.96 ± 1.26 | 27.895 ± 0.499 | 15.91 ± 0.38 |
| random forest (tuned on val 71, §37.2 D)ᵇ | 16.789 ± 0.431 | 43.96 ± 1.26 | 27.895 ± 0.499 | 15.91 ± 0.38 |
| HGB (fixed recipe, §37.2 D)ᵇ | 8.448 ± 0.000 | 22.32 ± 0.00 | 18.647 ± 0.000 | 15.27 ± 0.00 |
| HGB (tuned on val 71, §37.2 D)ᵇ | 8.960 ± 0.000 | 20.18 ± 0.00 | 19.061 ± 0.000 | 15.70 ± 0.00 |

**Table B5. Retrained baselines against SFAN v3d** (§34 verdict of the row; cell = verdict (Δ = row − SFAN seed mean; |Δ| against the threshold = the larger of the two seed sds, ddof 0); primary signals pm MSE [K²] and pm raw L∞ [K])

| model | against | C: pm MSE | C: pm L∞ | A': pm MSE | A': pm L∞ | B': pm MSE | B': pm L∞ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GRU (fixed recipe, §36.14 B), oracle start | SFAN f0-rest | worse (+5.51; > 1.72) | worse (+5.43; > 1.81) | worse (+3.36; > 0.84) | worse (+2.85; > 1.10) | worse (+3.25; > 1.19) | worse (+1.62; > 0.64) |
| GRU (fixed recipe, §36.14 B), oracle start | SFAN lsq | worse (+5.21; > 1.72) | indistinguishable (+1.61; ≤ 1.81) | worse (+3.38; > 0.84) | worse (+2.87; > 1.10) | worse (+3.21; > 1.19) | worse (+0.94; > 0.64) |
| GRU (fixed recipe, §36.14 B), cold start (h₀ = 0) | SFAN cold | worse (+7.21; > 2.81) | worse (+8.39; > 2.99) | worse (+6.05; > 1.75) | worse (+19.85; > 2.63) | worse (+3.33; > 2.06) | worse (+19.75; > 1.96) |
| GRU (tuned on validation, §36.18), oracle start | SFAN f0-rest | worse (+1.00; > 0.38) | worse (+6.16; > 2.61) | indistinguishable (+0.55; ≤ 1.16) | indistinguishable (-0.21; ≤ 0.55) | worse (+0.60; > 0.45) | indistinguishable (-0.41; ≤ 0.45) |
| GRU (tuned on validation, §36.18), oracle start | SFAN lsq | worse (+0.69; > 0.38) | indistinguishable (+2.35; ≤ 2.61) | indistinguishable (+0.57; ≤ 1.16) | indistinguishable (-0.19; ≤ 0.55) | worse (+0.56; > 0.45) | better (-1.09; > 0.45) |
| GRU (tuned on validation, §36.18), cold start (h₀ = 0) | SFAN cold | worse (+7.99; > 5.85) | better (-1.47; > 1.44) | worse (+3.48; > 1.04) | worse (+19.97; > 1.09) | worse (+1.91; > 1.63) | worse (+18.19; > 0.70) |
| LSTM (fixed recipe, §37.2 A), oracle start | SFAN f0-rest | worse (+2.58; > 0.68) | worse (+7.71; > 3.02) | worse (+1.71; > 0.59) | worse (+2.98; > 2.96) | worse (+1.72; > 0.68) | indistinguishable (+2.24; ≤ 2.61) |
| LSTM (fixed recipe, §37.2 A), oracle start | SFAN lsq | worse (+2.27; > 0.68) | worse (+3.90; > 3.02) | worse (+1.73; > 0.59) | worse (+3.00; > 2.96) | worse (+1.69; > 0.68) | indistinguishable (+1.56; ≤ 2.61) |
| LSTM (fixed recipe, §37.2 A), cold start (h₀ = c₀ = 0) | SFAN cold | worse (+5.68; > 4.26) | indistinguishable (+4.73; ≤ 8.29) | worse (+4.18; > 1.24) | worse (+14.20; > 0.68) | worse (+8.53; > 3.98) | worse (+19.62; > 2.47) |
| LSTM (tuned on validation, §37.2 A), oracle start | SFAN f0-rest | worse (+2.53; > 1.06) | worse (+11.45; > 6.73) | worse (+2.20; > 0.71) | indistinguishable (+1.60; ≤ 2.82) | worse (+3.15; > 1.66) | worse (+1.94; > 1.26) |
| LSTM (tuned on validation, §37.2 A), oracle start | SFAN lsq | worse (+2.23; > 1.06) | worse (+7.64; > 6.73) | worse (+2.23; > 0.71) | indistinguishable (+1.62; ≤ 2.82) | worse (+3.12; > 1.66) | worse (+1.27; > 1.26) |
| LSTM (tuned on validation, §37.2 A), cold start (h₀ = c₀ = 0) | SFAN cold | indistinguishable (+2.59; ≤ 3.26) | better (-4.24; > 1.99) | worse (+7.61; > 2.41) | worse (+17.93; > 2.17) | worse (+8.94; > 2.88) | worse (+20.34; > 4.31) |
| TCN, raw input (§37.2 B), tcn-oracle (t = 0 temperatures as four constant inputs) | SFAN f0-rest | worse (+13.29; > 3.09) | worse (+13.43; > 1.57) | worse (+3.31; > 0.67) | worse (+2.37; > 0.19) | worse (+6.25; > 1.49) | worse (+5.55; > 0.59) |
| TCN, raw input (§37.2 B), tcn-oracle (t = 0 temperatures as four constant inputs) | SFAN lsq | worse (+12.99; > 3.09) | worse (+9.61; > 1.57) | worse (+3.34; > 0.67) | worse (+2.38; > 0.19) | worse (+6.22; > 1.49) | worse (+4.87; > 0.59) |
| TCN, raw input (§37.2 B), tcn-cold (zero padding before t = 0) | SFAN cold | worse (+7.15; > 0.70) | indistinguishable (-0.34; ≤ 0.95) | worse (+4.26; > 0.30) | worse (+13.02; > 1.56) | worse (+5.21; > 1.45) | worse (+6.40; > 3.03) |
| EWMA-TCN (step-1 recipe, §37.2 C)ᵃ | SFAN cold | worse (+15.19; > 3.86) | better (-4.16; > 3.49) | worse (+13.63; > 0.98) | worse (+8.68; > 2.84) | worse (+17.29; > 1.24) | worse (+12.24; > 4.66) |
| random forest (fixed recipe, §37.2 D)ᵇ | SFAN cold | worse (+19.61; > 0.26) | better (-7.63; > 0.35) | worse (+19.66; > 0.21) | worse (+7.70; > 0.37) | worse (+24.81; > 0.50) | worse (+4.66; > 0.43) |
| random forest (tuned on val 71, §37.2 D)ᵇ | SFAN cold | worse (+19.61; > 0.26) | better (-7.63; > 0.35) | worse (+19.66; > 0.21) | worse (+7.70; > 0.37) | worse (+24.81; > 0.50) | worse (+4.66; > 0.43) |
| HGB (fixed recipe, §37.2 D)ᵇ | SFAN cold | worse (+10.69; > 0.19) | better (-9.93; > 0.05) | worse (+8.89; > 0.09) | worse (+4.28; > 0.32) | worse (+15.56; > 0.13) | worse (+3.61; > 0.24) |
| HGB (tuned on val 71, §37.2 D)ᵇ | SFAN cold | worse (+12.59; > 0.19) | better (-8.29; > 0.05) | worse (+10.42; > 0.09) | worse (+1.36; > 0.32) | worse (+15.98; > 0.13) | worse (+4.02; > 0.24) |

**Table B5b. The same on the secondary signals** (4-target MSE [K²] and 4-target L∞ [K])

| model | against | C: 4-target MSE | C: 4-target L∞ | A': 4-target MSE | A': 4-target L∞ | B': 4-target MSE | B': 4-target L∞ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GRU (fixed recipe, §36.14 B), oracle start | SFAN f0-rest | worse (+2.77; > 0.34) | worse (+4.81; > 1.45) | worse (+2.10; > 0.44) | worse (+4.01; > 1.42) | worse (+1.43; > 0.25) | worse (+2.66; > 2.14) |
| GRU (fixed recipe, §36.14 B), oracle start | SFAN lsq | worse (+2.66; > 0.34) | worse (+2.69; > 1.45) | worse (+2.09; > 0.44) | worse (+4.02; > 1.42) | worse (+1.47; > 0.25) | worse (+2.56; > 2.14) |
| GRU (fixed recipe, §36.14 B), cold start (h₀ = 0) | SFAN cold | worse (+3.35; > 1.13) | worse (+8.39; > 2.99) | worse (+2.60; > 0.98) | worse (+17.82; > 1.97) | worse (+3.22; > 1.03) | worse (+21.99; > 3.92) |
| GRU (tuned on validation, §36.18), oracle start | SFAN f0-rest | worse (+0.33; > 0.12) | worse (+5.33; > 1.80) | indistinguishable (+0.02; ≤ 0.33) | worse (+0.58; > 0.48) | worse (+0.45; > 0.38) | worse (+0.94; > 0.61) |
| GRU (tuned on validation, §36.18), oracle start | SFAN lsq | worse (+0.23; > 0.12) | worse (+3.20; > 1.80) | indistinguishable (+0.01; ≤ 0.33) | worse (+0.59; > 0.48) | worse (+0.48; > 0.38) | worse (+0.85; > 0.61) |
| GRU (tuned on validation, §36.18), cold start (h₀ = 0) | SFAN cold | worse (+2.54; > 1.76) | worse (+2.78; > 1.73) | worse (+1.91; > 0.59) | worse (+22.65; > 2.66) | worse (+1.45; > 0.75) | worse (+24.47; > 1.89) |
| LSTM (fixed recipe, §37.2 A), oracle start | SFAN f0-rest | worse (+1.49; > 0.93) | worse (+13.36; > 11.23) | worse (+0.88; > 0.47) | worse (+11.77; > 3.96) | worse (+0.80; > 0.16) | worse (+5.48; > 1.07) |
| LSTM (fixed recipe, §37.2 A), oracle start | SFAN lsq | worse (+1.38; > 0.93) | worse (+11.24; > 11.23) | worse (+0.88; > 0.47) | worse (+11.79; > 3.96) | worse (+0.84; > 0.16) | worse (+5.39; > 1.07) |
| LSTM (fixed recipe, §37.2 A), cold start (h₀ = c₀ = 0) | SFAN cold | worse (+2.77; > 1.10) | worse (+11.03; > 4.54) | worse (+2.71; > 0.91) | worse (+19.90; > 5.72) | worse (+4.28; > 1.76) | worse (+20.97; > 2.99) |
| LSTM (tuned on validation, §37.2 A), oracle start | SFAN f0-rest | worse (+0.97; > 0.42) | worse (+17.12; > 4.01) | worse (+0.97; > 0.32) | worse (+9.92; > 2.04) | worse (+1.90; > 1.20) | worse (+3.91; > 0.30) |
| LSTM (tuned on validation, §37.2 A), oracle start | SFAN lsq | worse (+0.87; > 0.42) | worse (+15.00; > 4.01) | worse (+0.96; > 0.32) | worse (+9.94; > 2.04) | worse (+1.93; > 1.20) | worse (+3.81; > 0.27) |
| LSTM (tuned on validation, §37.2 A), cold start (h₀ = c₀ = 0) | SFAN cold | worse (+2.37; > 1.01) | indistinguishable (+9.90; ≤ 10.71) | worse (+3.09; > 1.15) | worse (+20.22; > 5.65) | worse (+4.68; > 1.85) | worse (+27.14; > 1.68) |
| TCN, raw input (§37.2 B), tcn-oracle (t = 0 temperatures as four constant inputs) | SFAN f0-rest | worse (+8.54; > 1.41) | worse (+11.71; > 1.57) | worse (+3.53; > 0.61) | worse (+8.00; > 1.41) | worse (+5.27; > 0.44) | worse (+5.67; > 1.09) |
| TCN, raw input (§37.2 B), tcn-oracle (t = 0 temperatures as four constant inputs) | SFAN lsq | worse (+8.44; > 1.41) | worse (+9.58; > 1.57) | worse (+3.53; > 0.61) | worse (+8.02; > 1.41) | worse (+5.31; > 0.44) | worse (+5.57; > 1.09) |
| TCN, raw input (§37.2 B), tcn-cold (zero padding before t = 0) | SFAN cold | worse (+4.17; > 0.83) | indistinguishable (-0.34; ≤ 0.95) | worse (+1.84; > 0.26) | worse (+10.49; > 1.56) | worse (+3.73; > 0.94) | worse (+6.40; > 3.03) |
| EWMA-TCN (step-1 recipe, §37.2 C)ᵃ | SFAN cold | worse (+9.82; > 2.24) | indistinguishable (+3.71; ≤ 6.23) | worse (+10.17; > 0.90) | worse (+8.14; > 1.64) | worse (+12.98; > 1.27) | worse (+36.21; > 5.31) |
| random forest (fixed recipe, §37.2 D)ᵇ | SFAN cold | worse (+13.27; > 0.12) | worse (+2.55; > 0.37) | worse (+11.60; > 0.20) | worse (+5.66; > 0.38) | worse (+15.35; > 0.43) | worse (+32.66; > 1.40) |
| random forest (tuned on val 71, §37.2 D)ᵇ | SFAN cold | worse (+13.27; > 0.12) | worse (+2.55; > 0.37) | worse (+11.60; > 0.20) | worse (+5.66; > 0.38) | worse (+15.35; > 0.43) | worse (+32.66; > 1.40) |
| HGB (fixed recipe, §37.2 D)ᵇ | SFAN cold | worse (+7.54; > 0.07) | better (-6.27; > 0.05) | worse (+4.65; > 0.03) | worse (+1.75; > 0.15) | worse (+7.03; > 0.02) | worse (+11.11; > 0.24) |
| HGB (tuned on val 71, §37.2 D)ᵇ | SFAN cold | worse (+8.46; > 0.07) | worse (+2.96; > 0.05) | worse (+5.38; > 0.03) | worse (+3.61; > 0.15) | worse (+7.54; > 0.02) | worse (+10.49; > 0.24) |

**Table B6. pm raw L∞ per test session [K]** (seed mean ± sd; per seed in the JSON)

| C (16, 20, 48, 53, 60): model | 16 | 20 | 48 | 53 | 60 |
| --- | ---: | ---: | ---: | ---: | ---: |
| SFAN v3d, f0-rest (declared comparable, §36.15) | 0.93 ± 0.23 | 2.68 ± 0.11 | 3.30 ± 0.11 | 2.68 ± 0.04 | 2.53 ± 0.12 |
| SFAN v3d, lsq (previous declared rule) | 1.09 ± 0.19 | 2.69 ± 0.12 | 3.32 ± 0.14 | 7.11 ± 0.99 | 2.62 ± 0.13 |
| SFAN v3d, cold | 4.24 ± 0.27 | 5.29 ± 0.26 | 17.27 ± 0.22 | 30.56 ± 0.05 | 2.49 ± 0.13 |
| GRU (fixed recipe, §36.14 B), oracle start | 2.80 ± 0.46 | 5.93 ± 1.07 | 7.21 ± 2.87 | 7.70 ± 0.61 | 3.87 ± 0.30 |
| GRU (fixed recipe, §36.14 B), cold start (h₀ = 0) | 18.61 ± 0.80 | 18.67 ± 0.77 | 38.58 ± 3.23 | 38.15 ± 2.03 | 18.84 ± 3.03 |
| GRU (tuned on validation, §36.18), oracle start | 3.49 ± 1.16 | 3.42 ± 0.99 | 4.30 ± 0.95 | 9.46 ± 2.61 | 3.24 ± 0.59 |
| GRU (tuned on validation, §36.18), cold start (h₀ = 0) | 24.94 ± 0.78 | 25.03 ± 0.79 | 25.42 ± 1.01 | 29.08 ± 1.44 | 14.86 ± 0.70 |
| LSTM (fixed recipe, §37.2 A), oracle start | 2.06 ± 0.57 | 6.05 ± 0.78 | 8.97 ± 3.70 | 9.60 ± 2.05 | 4.09 ± 0.30 |
| LSTM (fixed recipe, §37.2 A), cold start (h₀ = c₀ = 0) | 15.84 ± 4.35 | 15.00 ± 4.37 | 28.02 ± 2.07 | 15.74 ± 8.63 | 24.24 ± 16.10 |
| LSTM (tuned on validation, §37.2 A), oracle start | 2.33 ± 0.87 | 5.36 ± 0.53 | 5.29 ± 0.68 | 14.75 ± 6.73 | 4.73 ± 0.51 |
| LSTM (tuned on validation, §37.2 A), cold start (h₀ = c₀ = 0) | 9.63 ± 6.98 | 11.64 ± 5.36 | 26.32 ± 1.99 | 16.77 ± 5.88 | 10.69 ± 3.60 |
| TCN, raw input (§37.2 B), tcn-oracle (t = 0 temperatures as four constant inputs) | 6.05 ± 1.61 | 9.90 ± 0.63 | 11.63 ± 4.25 | 16.57 ± 1.52 | 6.97 ± 0.34 |
| TCN, raw input (§37.2 B), tcn-cold (zero padding before t = 0) | 4.22 ± 1.25 | 7.99 ± 1.14 | 28.59 ± 0.82 | 30.04 ± 1.16 | 9.08 ± 0.58 |
| EWMA-TCN (step-1 recipe, §37.2 C)ᵃ | 11.22 ± 3.63 | 13.84 ± 1.61 | 26.40 ± 3.49 | 20.81 ± 2.28 | 11.71 ± 1.02 |
| random forest (fixed recipe, §37.2 D)ᵇ | 11.66 ± 0.10 | 15.01 ± 0.48 | 13.87 ± 0.29 | 22.93 ± 0.35 | 10.65 ± 0.30 |
| random forest (tuned on val 71, §37.2 D)ᵇ | 11.66 ± 0.10 | 15.01 ± 0.48 | 13.87 ± 0.29 | 22.93 ± 0.35 | 10.65 ± 0.30 |
| HGB (fixed recipe, §37.2 D)ᵇ | 9.43 ± 0.00 | 14.08 ± 0.00 | 17.19 ± 0.00 | 20.63 ± 0.00 | 8.82 ± 0.00 |
| HGB (tuned on val 71, §37.2 D)ᵇ | 10.74 ± 0.00 | 18.40 ± 0.00 | 17.03 ± 0.00 | 22.26 ± 0.00 | 8.33 ± 0.00 |

| A' (60, 62, 74): model | 60 | 62 | 74 |
| --- | ---: | ---: | ---: |
| SFAN v3d, f0-rest (declared comparable, §36.15) | 2.73 ± 0.22 | 2.83 ± 0.26 | 5.67 ± 0.19 |
| SFAN v3d, lsq (previous declared rule) | 2.80 ± 0.21 | 2.73 ± 0.31 | 5.65 ± 0.19 |
| SFAN v3d, cold | 2.64 ± 0.17 | 3.17 ± 0.34 | 9.61 ± 0.32 |
| GRU (fixed recipe, §36.14 B), oracle start | 4.84 ± 0.13 | 5.04 ± 1.16 | 8.52 ± 1.10 |
| GRU (fixed recipe, §36.14 B), cold start (h₀ = 0) | 14.84 ± 1.30 | 24.45 ± 0.30 | 29.46 ± 2.63 |
| GRU (tuned on validation, §36.18), oracle start | 3.83 ± 0.38 | 3.32 ± 0.35 | 5.46 ± 0.55 |
| GRU (tuned on validation, §36.18), cold start (h₀ = 0) | 17.84 ± 0.72 | 29.58 ± 1.09 | 25.79 ± 1.78 |
| LSTM (fixed recipe, §37.2 A), oracle start | 3.84 ± 0.21 | 4.08 ± 0.67 | 8.65 ± 2.96 |
| LSTM (fixed recipe, §37.2 A), cold start (h₀ = c₀ = 0) | 12.94 ± 1.86 | 21.09 ± 4.51 | 21.77 ± 1.17 |
| LSTM (tuned on validation, §37.2 A), oracle start | 4.12 ± 0.74 | 4.75 ± 0.41 | 7.24 ± 2.84 |
| LSTM (tuned on validation, §37.2 A), cold start (h₀ = c₀ = 0) | 10.47 ± 4.26 | 16.18 ± 6.77 | 27.41 ± 2.34 |
| TCN, raw input (§37.2 B), tcn-oracle (t = 0 temperatures as four constant inputs) | 6.23 ± 0.57 | 5.29 ± 0.56 | 8.03 ± 0.10 |
| TCN, raw input (§37.2 B), tcn-cold (zero padding before t = 0) | 7.49 ± 0.30 | 5.45 ± 0.54 | 22.63 ± 1.56 |
| EWMA-TCN (step-1 recipe, §37.2 C)ᵃ | 15.21 ± 1.25 | 12.52 ± 0.56 | 18.04 ± 3.04 |
| random forest (fixed recipe, §37.2 D)ᵇ | 17.31 ± 0.37 | 11.33 ± 0.68 | 13.58 ± 0.44 |
| random forest (tuned on val 71, §37.2 D)ᵇ | 17.31 ± 0.37 | 11.33 ± 0.68 | 13.58 ± 0.44 |
| HGB (fixed recipe, §37.2 D)ᵇ | 11.96 ± 0.00 | 9.28 ± 0.00 | 13.89 ± 0.00 |
| HGB (tuned on val 71, §37.2 D)ᵇ | 9.55 ± 0.00 | 10.95 ± 0.00 | 10.97 ± 0.00 |

| B' (65, 72): model | 65 | 72 |
| --- | ---: | ---: |
| SFAN v3d, f0-rest (declared comparable, §36.15) | 3.12 ± 0.28 | 4.28 ± 0.17 |
| SFAN v3d, lsq (previous declared rule) | 3.08 ± 0.30 | 4.96 ± 0.22 |
| SFAN v3d, cold | 3.08 ± 0.30 | 12.08 ± 0.24 |
| GRU (fixed recipe, §36.14 B), oracle start | 5.32 ± 0.37 | 4.95 ± 1.27 |
| GRU (fixed recipe, §36.14 B), cold start (h₀ = 0) | 31.83 ± 1.96 | 17.61 ± 2.32 |
| GRU (tuned on validation, §36.18), oracle start | 3.80 ± 0.53 | 3.79 ± 0.41 |
| GRU (tuned on validation, §36.18), cold start (h₀ = 0) | 30.27 ± 0.70 | 17.03 ± 0.65 |
| LSTM (fixed recipe, §37.2 A), oracle start | 6.52 ± 2.61 | 4.74 ± 0.66 |
| LSTM (fixed recipe, §37.2 A), cold start (h₀ = c₀ = 0) | 31.70 ± 2.47 | 13.80 ± 1.97 |
| LSTM (tuned on validation, §37.2 A), oracle start | 6.22 ± 1.26 | 5.87 ± 1.43 |
| LSTM (tuned on validation, §37.2 A), cold start (h₀ = c₀ = 0) | 32.42 ± 4.31 | 13.80 ± 2.94 |
| TCN, raw input (§37.2 B), tcn-oracle (t = 0 temperatures as four constant inputs) | 9.83 ± 0.59 | 8.14 ± 0.51 |
| TCN, raw input (§37.2 B), tcn-cold (zero padding before t = 0) | 18.48 ± 3.03 | 11.22 ± 1.06 |
| EWMA-TCN (step-1 recipe, §37.2 C)ᵃ | 22.54 ± 5.90 | 23.16 ± 3.04 |
| random forest (fixed recipe, §37.2 D)ᵇ | 16.74 ± 0.43 | 15.02 ± 0.31 |
| random forest (tuned on val 71, §37.2 D)ᵇ | 16.74 ± 0.43 | 15.02 ± 0.31 |
| HGB (fixed recipe, §37.2 D)ᵇ | 15.69 ± 0.00 | 15.61 ± 0.00 |
| HGB (tuned on val 71, §37.2 D)ᵇ | 16.10 ± 0.00 | 13.89 ± 0.00 |

**Table B7. Training facts per run** (best epoch / epochs run; validation score as each recipe defines it; the trees have no epochs)

| fold | model | seed | best epoch / epochs run | best val score | n_params (run) | train time [s] | device |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| C | GRU (fixed recipe, §36.14 B), oracle start | 0 | 169 / 270 | 0.001753 | 24,987 | 672 | cuda |
| C | GRU (fixed recipe, §36.14 B), oracle start | 1 | 294 / 395 | 0.001015 | 24,987 | 985 | cuda |
| C | GRU (fixed recipe, §36.14 B), oracle start | 2 | 144 / 245 | 0.001039 | 24,987 | 605 | cuda |
| C | GRU (fixed recipe, §36.14 B), cold start (h₀ = 0) | 0 | 109 / 210 | 0.002313 | 24,987 | 531 | cuda |
| C | GRU (fixed recipe, §36.14 B), cold start (h₀ = 0) | 1 | 94 / 195 | 0.004199 | 24,987 | 502 | cuda |
| C | GRU (fixed recipe, §36.14 B), cold start (h₀ = 0) | 2 | 139 / 240 | 0.003246 | 24,987 | 595 | cuda |
| C | GRU (tuned on validation, §36.18), oracle start | 0 | 259 / 360 | 0.000941 | 24,987 | 902 | cuda |
| C | GRU (tuned on validation, §36.18), oracle start | 1 | 209 / 310 | 0.000852 | 24,987 | 785 | cuda |
| C | GRU (tuned on validation, §36.18), oracle start | 2 | 384 / 485 | 0.000737 | 24,987 | 1181 | cuda |
| C | GRU (tuned on validation, §36.18), cold start (h₀ = 0) | 0 | 179 / 280 | 0.002162 | 24,987 | 720 | cuda |
| C | GRU (tuned on validation, §36.18), cold start (h₀ = 0) | 1 | 274 / 375 | 0.002995 | 24,987 | 931 | cuda |
| C | GRU (tuned on validation, §36.18), cold start (h₀ = 0) | 2 | 254 / 355 | 0.001742 | 24,987 | 878 | cuda |
| C | LSTM (fixed recipe, §37.2 A), oracle start | 0 | 319 / 420 | 0.001878 | 24,996 | 1979 | cuda |
| C | LSTM (fixed recipe, §37.2 A), oracle start | 1 | 234 / 335 | 0.001785 | 24,996 | 1036 | cuda |
| C | LSTM (fixed recipe, §37.2 A), oracle start | 2 | 279 / 380 | 0.002067 | 24,996 | 1626 | cuda |
| C | LSTM (fixed recipe, §37.2 A), cold start (h₀ = c₀ = 0) | 0 | 174 / 275 | 0.003710 | 24,996 | 868 | cuda |
| C | LSTM (fixed recipe, §37.2 A), cold start (h₀ = c₀ = 0) | 1 | 354 / 455 | 0.002542 | 24,996 | 2119 | cuda |
| C | LSTM (fixed recipe, §37.2 A), cold start (h₀ = c₀ = 0) | 2 | 199 / 300 | 0.005483 | 24,996 | 1287 | cuda |
| C | LSTM (tuned on validation, §37.2 A), oracle start | 0 | 484 / 585 | 0.001306 | 15,844 | 2665 | cuda |
| C | LSTM (tuned on validation, §37.2 A), oracle start | 1 | 234 / 335 | 0.001540 | 15,844 | 1500 | cuda |
| C | LSTM (tuned on validation, §37.2 A), oracle start | 2 | 374 / 475 | 0.001413 | 15,844 | 2198 | cuda |
| C | LSTM (tuned on validation, §37.2 A), cold start (h₀ = c₀ = 0) | 0 | 169 / 270 | 0.007493 | 15,844 | 1206 | cuda |
| C | LSTM (tuned on validation, §37.2 A), cold start (h₀ = c₀ = 0) | 1 | 344 / 445 | 0.004392 | 15,844 | 1983 | cuda |
| C | LSTM (tuned on validation, §37.2 A), cold start (h₀ = c₀ = 0) | 2 | 274 / 375 | 0.003801 | 15,844 | 1746 | cuda |
| C | TCN, raw input (§37.2 B), tcn-oracle (t = 0 temperatures as four constant inputs) | 0 | 294 / 395 | 0.006407 | 25,951 | 244 | cuda |
| C | TCN, raw input (§37.2 B), tcn-oracle (t = 0 temperatures as four constant inputs) | 1 | 329 / 430 | 0.004957 | 25,951 | 261 | cuda |
| C | TCN, raw input (§37.2 B), tcn-oracle (t = 0 temperatures as four constant inputs) | 2 | 334 / 435 | 0.005942 | 25,951 | 193 | cuda |
| C | TCN, raw input (§37.2 B), tcn-cold (zero padding before t = 0) | 0 | 379 / 480 | 0.005883 | 25,627 | 271 | cuda |
| C | TCN, raw input (§37.2 B), tcn-cold (zero padding before t = 0) | 1 | 449 / 550 | 0.005830 | 25,627 | 289 | cuda |
| C | TCN, raw input (§37.2 B), tcn-cold (zero padding before t = 0) | 2 | 184 / 285 | 0.008345 | 25,627 | 149 | cuda |
| C | EWMA-TCN (step-1 recipe, §37.2 C)ᵃ | 0 | 3 / 19 | 10.587495 | 7,924 | 275 | cpu |
| C | EWMA-TCN (step-1 recipe, §37.2 C)ᵃ | 1 | 2 / 18 | 9.027857 | 7,924 | 247 | cpu |
| C | EWMA-TCN (step-1 recipe, §37.2 C)ᵃ | 2 | 0 / 16 | 10.598671 | 7,924 | 214 | cpu |
| C | random forest (fixed recipe, §37.2 D)ᵇ | 0 | – | 0.041897 | 564,270 leaves | 116 | cpu |
| C | random forest (fixed recipe, §37.2 D)ᵇ | 1 | – | 0.043312 | 564,290 leaves | 113 | cpu |
| C | random forest (fixed recipe, §37.2 D)ᵇ | 2 | – | 0.043580 | 564,222 leaves | 94 | cpu |
| C | random forest (tuned on val 71, §37.2 D)ᵇ | 0 | – | 0.041897 | 564,270 leaves | 89 | cpu |
| C | random forest (tuned on val 71, §37.2 D)ᵇ | 1 | – | 0.043312 | 564,290 leaves | 97 | cpu |
| C | random forest (tuned on val 71, §37.2 D)ᵇ | 2 | – | 0.043580 | 564,222 leaves | 102 | cpu |
| C | HGB (fixed recipe, §37.2 D)ᵇ | 0 | – | 0.032963 | 62,000 leaves | 48 | cpu |
| C | HGB (fixed recipe, §37.2 D)ᵇ | 1 | – | 0.032963 | 62,000 leaves | 67 | cpu |
| C | HGB (fixed recipe, §37.2 D)ᵇ | 2 | – | 0.032963 | 62,000 leaves | 80 | cpu |
| C | HGB (tuned on val 71, §37.2 D)ᵇ | 0 | – | 0.029198 | 126,000 leaves | 149 | cpu |
| C | HGB (tuned on val 71, §37.2 D)ᵇ | 1 | – | 0.029198 | 126,000 leaves | 100 | cpu |
| C | HGB (tuned on val 71, §37.2 D)ᵇ | 2 | – | 0.029198 | 126,000 leaves | 107 | cpu |
| A' | GRU (fixed recipe, §36.14 B), oracle start | 0 | 109 / 210 | 0.004144 | 24,987 | 517 | cuda |
| A' | GRU (fixed recipe, §36.14 B), oracle start | 1 | 114 / 215 | 0.004610 | 24,987 | 511 | cuda |
| A' | GRU (fixed recipe, §36.14 B), oracle start | 2 | 44 / 145 | 0.004157 | 24,987 | 380 | cuda |
| A' | GRU (fixed recipe, §36.14 B), cold start (h₀ = 0) | 0 | 69 / 170 | 0.007790 | 24,987 | 408 | cuda |
| A' | GRU (fixed recipe, §36.14 B), cold start (h₀ = 0) | 1 | 74 / 175 | 0.005776 | 24,987 | 444 | cuda |
| A' | GRU (fixed recipe, §36.14 B), cold start (h₀ = 0) | 2 | 74 / 175 | 0.007250 | 24,987 | 424 | cuda |
| A' | GRU (tuned on validation, §36.18), oracle start | 0 | 274 / 375 | 0.001426 | 24,987 | 972 | cuda |
| A' | GRU (tuned on validation, §36.18), oracle start | 1 | 214 / 315 | 0.001656 | 24,987 | 810 | cuda |
| A' | GRU (tuned on validation, §36.18), oracle start | 2 | 194 / 295 | 0.001495 | 24,987 | 742 | cuda |
| A' | GRU (tuned on validation, §36.18), cold start (h₀ = 0) | 0 | 79 / 180 | 0.005175 | 24,987 | 481 | cuda |
| A' | GRU (tuned on validation, §36.18), cold start (h₀ = 0) | 1 | 184 / 285 | 0.005003 | 24,987 | 726 | cuda |
| A' | GRU (tuned on validation, §36.18), cold start (h₀ = 0) | 2 | 74 / 175 | 0.005807 | 24,987 | 461 | cuda |
| A' | LSTM (fixed recipe, §37.2 A), oracle start | 0 | 294 / 395 | 0.002515 | 24,996 | 1821 | cuda |
| A' | LSTM (fixed recipe, §37.2 A), oracle start | 1 | 264 / 365 | 0.003306 | 24,996 | 1691 | cuda |
| A' | LSTM (fixed recipe, §37.2 A), oracle start | 2 | 459 / 560 | 0.002312 | 24,996 | 2695 | cuda |
| A' | LSTM (fixed recipe, §37.2 A), cold start (h₀ = c₀ = 0) | 0 | 124 / 225 | 0.010318 | 24,996 | 1018 | cuda |
| A' | LSTM (fixed recipe, §37.2 A), cold start (h₀ = c₀ = 0) | 1 | 139 / 240 | 0.007592 | 24,996 | 1110 | cuda |
| A' | LSTM (fixed recipe, §37.2 A), cold start (h₀ = c₀ = 0) | 2 | 199 / 300 | 0.008271 | 24,996 | 1445 | cuda |
| A' | LSTM (tuned on validation, §37.2 A), oracle start | 0 | 189 / 290 | 0.003090 | 15,844 | 1417 | cuda |
| A' | LSTM (tuned on validation, §37.2 A), oracle start | 1 | 164 / 265 | 0.004152 | 15,844 | 1020 | cuda |
| A' | LSTM (tuned on validation, §37.2 A), oracle start | 2 | 209 / 310 | 0.003524 | 15,844 | 1100 | cuda |
| A' | LSTM (tuned on validation, §37.2 A), cold start (h₀ = c₀ = 0) | 0 | 334 / 435 | 0.007209 | 15,844 | 1764 | cuda |
| A' | LSTM (tuned on validation, §37.2 A), cold start (h₀ = c₀ = 0) | 1 | 284 / 385 | 0.006623 | 15,844 | 1321 | cuda |
| A' | LSTM (tuned on validation, §37.2 A), cold start (h₀ = c₀ = 0) | 2 | 184 / 285 | 0.007866 | 15,844 | 857 | cuda |
| A' | TCN, raw input (§37.2 B), tcn-oracle (t = 0 temperatures as four constant inputs) | 0 | 334 / 435 | 0.006581 | 25,951 | 236 | cuda |
| A' | TCN, raw input (§37.2 B), tcn-oracle (t = 0 temperatures as four constant inputs) | 1 | 499 / 600 | 0.005227 | 25,951 | 601 | cuda |
| A' | TCN, raw input (§37.2 B), tcn-oracle (t = 0 temperatures as four constant inputs) | 2 | 444 / 545 | 0.008008 | 25,951 | 558 | cuda |
| A' | TCN, raw input (§37.2 B), tcn-cold (zero padding before t = 0) | 0 | 519 / 620 | 0.005881 | 25,627 | 343 | cuda |
| A' | TCN, raw input (§37.2 B), tcn-cold (zero padding before t = 0) | 1 | 289 / 390 | 0.006274 | 25,627 | 603 | cuda |
| A' | TCN, raw input (§37.2 B), tcn-cold (zero padding before t = 0) | 2 | 244 / 345 | 0.007931 | 25,627 | 437 | cuda |
| A' | EWMA-TCN (step-1 recipe, §37.2 C)ᵃ | 0 | 0 / 16 | 20.352801 | 7,924 | 374 | cpu |
| A' | EWMA-TCN (step-1 recipe, §37.2 C)ᵃ | 1 | 0 / 16 | 20.477589 | 7,924 | 373 | cpu |
| A' | EWMA-TCN (step-1 recipe, §37.2 C)ᵃ | 2 | 0 / 16 | 21.286834 | 7,924 | 390 | cpu |
| A' | random forest (fixed recipe, §37.2 D)ᵇ | 0 | – | 0.047427 | 578,663 leaves | 114 | cpu |
| A' | random forest (fixed recipe, §37.2 D)ᵇ | 1 | – | 0.046704 | 578,884 leaves | 116 | cpu |
| A' | random forest (fixed recipe, §37.2 D)ᵇ | 2 | – | 0.046381 | 578,578 leaves | 115 | cpu |
| A' | random forest (tuned on val 71, §37.2 D)ᵇ | 0 | – | 0.047427 | 578,663 leaves | 116 | cpu |
| A' | random forest (tuned on val 71, §37.2 D)ᵇ | 1 | – | 0.046704 | 578,884 leaves | 115 | cpu |
| A' | random forest (tuned on val 71, §37.2 D)ᵇ | 2 | – | 0.046381 | 578,578 leaves | 116 | cpu |
| A' | HGB (fixed recipe, §37.2 D)ᵇ | 0 | – | 0.026537 | 62,000 leaves | 55 | cpu |
| A' | HGB (fixed recipe, §37.2 D)ᵇ | 1 | – | 0.026537 | 62,000 leaves | 72 | cpu |
| A' | HGB (fixed recipe, §37.2 D)ᵇ | 2 | – | 0.026537 | 62,000 leaves | 61 | cpu |
| A' | HGB (tuned on val 71, §37.2 D)ᵇ | 0 | – | 0.028344 | 126,000 leaves | 99 | cpu |
| A' | HGB (tuned on val 71, §37.2 D)ᵇ | 1 | – | 0.028344 | 126,000 leaves | 93 | cpu |
| A' | HGB (tuned on val 71, §37.2 D)ᵇ | 2 | – | 0.028344 | 126,000 leaves | 94 | cpu |
| B' | GRU (fixed recipe, §36.14 B), oracle start | 0 | 179 / 280 | 0.002225 | 24,987 | 750 | cuda |
| B' | GRU (fixed recipe, §36.14 B), oracle start | 1 | 179 / 280 | 0.003171 | 24,987 | 747 | cuda |
| B' | GRU (fixed recipe, §36.14 B), oracle start | 2 | 39 / 140 | 0.004021 | 24,987 | 322 | cuda |
| B' | GRU (fixed recipe, §36.14 B), cold start (h₀ = 0) | 0 | 74 / 175 | 0.005870 | 24,987 | 476 | cuda |
| B' | GRU (fixed recipe, §36.14 B), cold start (h₀ = 0) | 1 | 39 / 140 | 0.008353 | 24,987 | 384 | cuda |
| B' | GRU (fixed recipe, §36.14 B), cold start (h₀ = 0) | 2 | 29 / 130 | 0.007662 | 24,987 | 220 | cuda |
| B' | GRU (tuned on validation, §36.18), oracle start | 0 | 179 / 280 | 0.001874 | 24,987 | 758 | cuda |
| B' | GRU (tuned on validation, §36.18), oracle start | 1 | 139 / 240 | 0.002055 | 24,987 | 643 | cuda |
| B' | GRU (tuned on validation, §36.18), oracle start | 2 | 364 / 465 | 0.001194 | 24,987 | 561 | cuda |
| B' | GRU (tuned on validation, §36.18), cold start (h₀ = 0) | 0 | 129 / 230 | 0.003534 | 24,987 | 626 | cuda |
| B' | GRU (tuned on validation, §36.18), cold start (h₀ = 0) | 1 | 129 / 230 | 0.004388 | 24,987 | 575 | cuda |
| B' | GRU (tuned on validation, §36.18), cold start (h₀ = 0) | 2 | 84 / 185 | 0.003716 | 24,987 | 319 | cuda |
| B' | LSTM (fixed recipe, §37.2 A), oracle start | 0 | 184 / 285 | 0.003472 | 24,996 | 1469 | cuda |
| B' | LSTM (fixed recipe, §37.2 A), oracle start | 1 | 354 / 455 | 0.002551 | 24,996 | 2144 | cuda |
| B' | LSTM (fixed recipe, §37.2 A), oracle start | 2 | 189 / 290 | 0.003970 | 24,996 | 1437 | cuda |
| B' | LSTM (fixed recipe, §37.2 A), cold start (h₀ = c₀ = 0) | 0 | 134 / 235 | 0.006252 | 24,996 | 1220 | cuda |
| B' | LSTM (fixed recipe, §37.2 A), cold start (h₀ = c₀ = 0) | 1 | 139 / 240 | 0.005773 | 24,996 | 1224 | cuda |
| B' | LSTM (fixed recipe, §37.2 A), cold start (h₀ = c₀ = 0) | 2 | 204 / 305 | 0.005996 | 24,996 | 1388 | cuda |
| B' | LSTM (tuned on validation, §37.2 A), oracle start | 0 | 239 / 340 | 0.004321 | 15,844 | 1043 | cuda |
| B' | LSTM (tuned on validation, §37.2 A), oracle start | 1 | 224 / 325 | 0.003356 | 15,844 | 955 | cuda |
| B' | LSTM (tuned on validation, §37.2 A), oracle start | 2 | 149 / 250 | 0.003258 | 15,844 | 552 | cuda |
| B' | LSTM (tuned on validation, §37.2 A), cold start (h₀ = c₀ = 0) | 0 | 184 / 285 | 0.005425 | 15,844 | 891 | cuda |
| B' | LSTM (tuned on validation, §37.2 A), cold start (h₀ = c₀ = 0) | 1 | 154 / 255 | 0.005642 | 15,844 | 659 | cuda |
| B' | LSTM (tuned on validation, §37.2 A), cold start (h₀ = c₀ = 0) | 2 | 149 / 250 | 0.004030 | 15,844 | 529 | cuda |
| B' | TCN, raw input (§37.2 B), tcn-oracle (t = 0 temperatures as four constant inputs) | 0 | 159 / 260 | 0.008191 | 25,951 | 130 | cuda |
| B' | TCN, raw input (§37.2 B), tcn-oracle (t = 0 temperatures as four constant inputs) | 1 | 349 / 450 | 0.005022 | 25,951 | 273 | cuda |
| B' | TCN, raw input (§37.2 B), tcn-oracle (t = 0 temperatures as four constant inputs) | 2 | 279 / 380 | 0.011310 | 25,951 | 195 | cuda |
| B' | TCN, raw input (§37.2 B), tcn-cold (zero padding before t = 0) | 0 | 184 / 285 | 0.006498 | 25,627 | 146 | cuda |
| B' | TCN, raw input (§37.2 B), tcn-cold (zero padding before t = 0) | 1 | 284 / 385 | 0.005239 | 25,627 | 234 | cuda |
| B' | TCN, raw input (§37.2 B), tcn-cold (zero padding before t = 0) | 2 | 219 / 320 | 0.007475 | 25,627 | 170 | cuda |
| B' | EWMA-TCN (step-1 recipe, §37.2 C)ᵃ | 0 | 0 / 16 | 12.001017 | 7,924 | 403 | cpu |
| B' | EWMA-TCN (step-1 recipe, §37.2 C)ᵃ | 1 | 0 / 16 | 16.305686 | 7,924 | 403 | cpu |
| B' | EWMA-TCN (step-1 recipe, §37.2 C)ᵃ | 2 | 0 / 16 | 16.179296 | 7,924 | 408 | cpu |
| B' | random forest (fixed recipe, §37.2 D)ᵇ | 0 | – | 0.061043 | 609,943 leaves | 129 | cpu |
| B' | random forest (fixed recipe, §37.2 D)ᵇ | 1 | – | 0.061853 | 610,050 leaves | 125 | cpu |
| B' | random forest (fixed recipe, §37.2 D)ᵇ | 2 | – | 0.062374 | 609,961 leaves | 116 | cpu |
| B' | random forest (tuned on val 71, §37.2 D)ᵇ | 0 | – | 0.061043 | 609,943 leaves | 114 | cpu |
| B' | random forest (tuned on val 71, §37.2 D)ᵇ | 1 | – | 0.061853 | 610,050 leaves | 112 | cpu |
| B' | random forest (tuned on val 71, §37.2 D)ᵇ | 2 | – | 0.062374 | 609,961 leaves | 115 | cpu |
| B' | HGB (fixed recipe, §37.2 D)ᵇ | 0 | – | 0.037445 | 62,000 leaves | 56 | cpu |
| B' | HGB (fixed recipe, §37.2 D)ᵇ | 1 | – | 0.037445 | 62,000 leaves | 55 | cpu |
| B' | HGB (fixed recipe, §37.2 D)ᵇ | 2 | – | 0.037445 | 62,000 leaves | 56 | cpu |
| B' | HGB (tuned on val 71, §37.2 D)ᵇ | 0 | – | 0.043379 | 126,000 leaves | 84 | cpu |
| B' | HGB (tuned on val 71, §37.2 D)ᵇ | 1 | – | 0.043379 | 126,000 leaves | 89 | cpu |
| B' | HGB (tuned on val 71, §37.2 D)ᵇ | 2 | – | 0.043379 | 126,000 leaves | 119 | cpu |

**Notes.**

- ᵃ EWMA-TCN, inputs: the EWMA-TCN keeps the step-1 YAML (`configs/model/ewma_tcn_baseline.yaml`, unchanged): 108 EWMA features of the 12 TPEL inputs (7 raw + 5 derived), not the 14 φ channels of the common paragraph (the specification C addendum, deviation 1).
- ᵃ EWMA-TCN, early stopping: the step-1 recipe (plateau schedule, patience 15 on the validation pm robust-L∞ composite, best weights restored) stopped every run after 16–19 epochs with the best epoch at 0–3 (the specification C addendum: seven of the nine rows are the weights after one epoch); the recipe was pre-registered unchanged and is kept. Best epochs read from the runs (seeds 0 / 1 / 2): C 3 / 2 / 0; A' 0 / 0 / 0; B' 0 / 0 / 0.
- ᵇ Trees: the "parameters" of a tree model are its leaves (RF: over the 200 trees; HGB: over every boosting tree of the four per-target models), so labelled, with the serialized bytes (`len(pickle.dumps(model))`) beside: a size, not a count of trained weights comparable with a network's.
- ᵇ Trees: training samples per leaf use the fold's training rows like every other row; the trees were fitted on every 10th of those rows, whose ratio is shown beside ("fitted rows / leaf").
- ᵇ Trees: HGB with early stopping off draws no random numbers below 200,000 rows, so its three seeds give one model (`static_baselines` reading 5): its seed sd is 0 and its verdict threshold is SFAN's sd alone.
- ᵇ random forest tuned: hyper-parameters {"max_features": 0.3333333333333333, "min_samples_leaf": 20, "n_estimators": 200} (equal to the winner in `step17_static_grid.json`).
- ᵇ histogram gradient boosting tuned: hyper-parameters {"l2_regularization": 0.0, "learning_rate": 0.03, "max_iter": 500, "max_leaf_nodes": 63} (equal to the winner in `step17_static_grid.json`).
- Parameters: effective parameters of an oracle row include its start map (Linear(18 → state): GRU 19·H, LSTM 19·2H for [h₀; c₀]); the tcn-oracle has no start map (its 324 first-level weights on the four constant t = 0 channels are inside its 25,951); cold rows have none.
- Parameters: the SFAN rows' count is their metrics.json `n_params` (the f0-rest initializer, evaluated once at t = 0, is not counted).
- Samples-per-parameter caveat: the 2-Hz rows are strongly autocorrelated, so the independent unit is the session (62 / 63 / 66 training sessions in C / A' / B').
- Samples-per-parameter caveat: the published models were trained on the complement of their own test sets, which may differ from ours by a validation session.
- Reads: ['gru', 'ewma_tcn', 'rf', 'hgb'] (SFAN rows: first read); ['lstm'] (SFAN rows: re-read, identical to the stored rows); ['tcn'] (SFAN rows: re-read, identical to the stored rows).

