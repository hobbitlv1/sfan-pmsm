# Step 25: the tuned GRU's tallies and the ratio statements for v3d-rpos

Written by `scripts/25_headline_tallies.py collect`. Self-check on the submitted form: pass (tally_f0-rest better 10, tie 5, worse 0 of 15, tally_lsq better 9, tie 5, worse 1 of 15, stored_classes 24, ratio_ranges 8, quoted_numbers 8).

Rule: pilot.compare(GRU per-seed values, SFAN per-seed values): the difference of the seed means against the larger of the two population sds; the class read from SFAN's side (the GRU worse = SFAN better). Submitted rbi_max cells: the same rule on the stored (mean, sd) pairs (compare_summary).

## Changes (9)

- tally against f0-rest, B' \| rotor worst case \| against f0-rest: tie -> worse
- tally against f0-rest (line 600): better 10, tie 5, worse 0 of 15 -> better 10, tie 4, worse 1 of 15
- quoted number 4.28 in (4.28 against 3.87~K) (B' \| rotor worst case \| SFAN v3d f0-rest \| mean over seeds): -> 4.40
- quoted number 5.67 in (5.67 against 6.24~K) (A' \| four-target worst case \| SFAN v3d f0-rest \| mean over seeds): -> 5.55
- ratio lstm_vs_declared_602 (line 602): 2.7--6.2 -> 2.5--6.2
- ratio tcn_cold_vs_cold_602 (line 602): 1.9--3.8 -> 1.9--3.6
- ratio lstm_vs_declared_977 (line 977): 2.7--6.2 -> 2.5--6.2
- ratio stateless_vs_cold_977 (line 977): 2.4--14 -> 2.4--13
- ratio stateless_vs_declared_977 (line 977): 10--55 -> 10--56

## Cross-checks

| check | compared | status | note |
| --- | --- | --- | --- |
| GRU rbi_max: mean and population sd of the gathered seeds = the stored summary (step17_baselines) | 6 | pass |  |
| GRU rotor and four-target fields per seed = the stored per-seed values (step17_baselines) | 36 | pass |  |
| SFAN lsq per seed = the cells rules.lsq.pm_mse / pm_linf (every fold) and t4_mse / t4_linf (C, A') of step25_headline_tables | 30 | pass | rules.lsq.t4_mse.B_prime: not compared (the cell's source split 'test@0.25Hz'; on B' this record holds the 0.25 Hz value, the tally cell is 2 Hz); rules.lsq.t4_linf.B_prime: not compared (the cell's source split 'test@0.25Hz'; on B' this record holds the 0.25 Hz value, the tally cell is 2 Hz) |
| SFAN declared start C, A' per seed = folds.<fold>.rungs.default.per_seed[f0-rest] of step17_size_ladder (four stored fields) | 24 | pass |  |
| fold-B' record (declared start on B'): run names, 2 Hz keys = its headline rows, rotor cells = rules.f0-rest.pm_*.B_prime of step25_headline_tables | 18 | pass |  |

Retrained record: f0-rest: 6 rotor cells: class, means and sds of both forms checked (verdict_cells[].rows[]); lsq: 6 rotor cells: the record stores only the word of each comparison against lsq (lsq_comparisons[].new and .submitted_form, from the baseline's side): the words were checked, no means

## Tally against f0-rest (line 600)

> SFAN v3d was better in 10 of the 15 cells, tied in 5 and worse in none

Printed better 10, tie 5, worse 0 of 15; submitted form better 10, tie 5, worse 0 of 15; new better 10, tie 4, worse 1 of 15.

| fold | new | submitted form |
| --- | --- | --- |
| C | better 5, tie 0, worse 0 of 5 | better 5, tie 0, worse 0 of 5 |
| A' | better 1, tie 4, worse 0 of 5 | better 1, tie 4, worse 0 of 5 |
| B' | better 4, tie 0, worse 1 of 5 | better 4, tie 1, worse 0 of 5 |

| cell | GRU | SFAN new | diff | thr | class new | submitted (GRU vs SFAN, diff, thr) | class submitted | mark |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C \| rotor MSE \| against f0-rest | 1.497 +- 0.378 | 0.494 +- 0.052 | 1.003 | 0.378 | better | 1.497 +- 0.378 vs 0.498 +- 0.056, 0.999, 0.378 | better |  |
| C \| rotor worst case \| against f0-rest | 9.463 +- 2.609 | 3.254 +- 0.231 | 6.209 | 2.609 | better | 9.463 +- 2.609 vs 3.299 +- 0.109, 6.164, 2.609 | better |  |
| C \| four-target MSE \| against f0-rest | 0.911 +- 0.117 | 0.579 +- 0.047 | 0.332 | 0.117 | better | 0.911 +- 0.117 vs 0.583 +- 0.049, 0.328, 0.117 | better |  |
| C \| four-target worst case \| against f0-rest | 10.344 +- 1.803 | 5.051 +- 0.423 | 5.294 | 1.803 | better | 10.344 +- 1.803 vs 5.018 +- 0.290, 5.327, 1.803 | better |  |
| C \| robust rotor worst case after burn-in \| against f0-rest | 3.611 +- 0.395 | 2.712 +- 0.180 | 0.899 | 0.395 | better | 3.611 +- 0.395 vs 2.678 +- 0.114, 0.933, 0.395 | better |  |
| A' \| rotor MSE \| against f0-rest | 1.562 +- 1.161 | 1.068 +- 0.048 | 0.493 | 1.161 | tie | 1.562 +- 1.161 vs 1.016 +- 0.069, 0.546, 1.161 | tie |  |
| A' \| rotor worst case \| against f0-rest | 5.464 +- 0.547 | 5.520 +- 0.152 | -0.057 | 0.547 | tie | 5.464 +- 0.547 vs 5.669 +- 0.189, -0.205, 0.547 | tie |  |
| A' \| four-target MSE \| against f0-rest | 0.963 +- 0.329 | 0.950 +- 0.040 | 0.013 | 0.329 | tie | 0.963 +- 0.329 vs 0.944 +- 0.040, 0.019, 0.329 | tie |  |
| A' \| four-target worst case \| against f0-rest | 6.245 +- 0.481 | 5.553 +- 0.195 | 0.692 | 0.481 | better | 6.245 +- 0.481 vs 5.669 +- 0.189, 0.576, 0.481 | better |  |
| A' \| robust rotor worst case after burn-in \| against f0-rest | 5.294 +- 0.748 | 5.512 +- 0.152 | -0.217 | 0.748 | tie | 5.294 +- 0.748 vs 5.660 +- 0.189, -0.366, 0.748 | tie |  |
| B' \| rotor MSE \| against f0-rest | 1.336 +- 0.451 | 0.764 +- 0.092 | 0.572 | 0.451 | better | 1.336 +- 0.451 vs 0.740 +- 0.077, 0.596, 0.451 | better |  |
| B' \| rotor worst case \| against f0-rest | 3.868 +- 0.450 | 4.395 +- 0.088 | -0.527 | 0.450 | worse | 3.868 +- 0.450 vs 4.277 +- 0.175, -0.409, 0.450 | tie | CHANGED |
| B' \| four-target MSE \| against f0-rest | 1.263 +- 0.378 | 0.816 +- 0.013 | 0.448 | 0.378 | better | 1.263 +- 0.378 vs 0.818 +- 0.019, 0.445, 0.378 | better |  |
| B' \| four-target worst case \| against f0-rest | 5.844 +- 0.610 | 5.017 +- 0.279 | 0.827 | 0.610 | better | 5.844 +- 0.610 vs 4.900 +- 0.299, 0.944, 0.610 | better |  |
| B' \| robust rotor worst case after burn-in \| against f0-rest | 3.549 +- 0.473 | 3.032 +- 0.098 | 0.517 | 0.473 | better | 3.549 +- 0.473 vs 3.021 +- 0.131, 0.528, 0.473 | better |  |

## Tally against lsq (line 600)

> Against the lsq start the tally was 9 better, 5 tied and 1 worse

Printed better 9, tie 5, worse 1 of 15; submitted form better 9, tie 5, worse 1 of 15; new better 9, tie 5, worse 1 of 15.

| fold | new | submitted form |
| --- | --- | --- |
| C | better 4, tie 1, worse 0 of 5 | better 4, tie 1, worse 0 of 5 |
| A' | better 1, tie 4, worse 0 of 5 | better 1, tie 4, worse 0 of 5 |
| B' | better 4, tie 0, worse 1 of 5 | better 4, tie 0, worse 1 of 5 |

| cell | GRU | SFAN new | diff | thr | class new | submitted (GRU vs SFAN, diff, thr) | class submitted | mark |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C \| rotor MSE \| against lsq | 1.497 +- 0.378 | 0.812 +- 0.056 | 0.685 | 0.378 | better | 1.497 +- 0.378 vs 0.803 +- 0.046, 0.694, 0.378 | better |  |
| C \| rotor worst case \| against lsq | 9.463 +- 2.609 | 7.021 +- 1.288 | 2.442 | 2.609 | tie | 9.463 +- 2.609 vs 7.115 +- 0.985, 2.348, 2.609 | tie |  |
| C \| four-target MSE \| against lsq | 0.911 +- 0.117 | 0.687 +- 0.053 | 0.224 | 0.117 | better | 0.911 +- 0.117 vs 0.686 +- 0.056, 0.225, 0.117 | better |  |
| C \| four-target worst case \| against lsq | 10.344 +- 1.803 | 7.470 +- 0.679 | 2.874 | 1.803 | better | 10.344 +- 1.803 vs 7.142 +- 0.948, 3.202, 1.803 | better |  |
| C \| robust rotor worst case after burn-in \| against lsq | 3.611 +- 0.395 | 2.824 +- 0.081 | 0.787 | 0.395 | better | 3.611 +- 0.395 vs 2.734 +- 0.057, 0.877, 0.395 | better |  |
| A' \| rotor MSE \| against lsq | 1.562 +- 1.161 | 1.031 +- 0.056 | 0.530 | 1.161 | tie | 1.562 +- 1.161 vs 0.987 +- 0.066, 0.574, 1.161 | tie |  |
| A' \| rotor worst case \| against lsq | 5.464 +- 0.547 | 5.506 +- 0.153 | -0.043 | 0.547 | tie | 5.464 +- 0.547 vs 5.652 +- 0.190, -0.188, 0.547 | tie |  |
| A' \| four-target MSE \| against lsq | 0.963 +- 0.329 | 0.956 +- 0.036 | 0.007 | 0.329 | tie | 0.963 +- 0.329 vs 0.950 +- 0.040, 0.013, 0.329 | tie |  |
| A' \| four-target worst case \| against lsq | 6.245 +- 0.481 | 5.558 +- 0.219 | 0.687 | 0.481 | better | 6.245 +- 0.481 vs 5.652 +- 0.190, 0.593, 0.481 | better |  |
| A' \| robust rotor worst case after burn-in \| against lsq | 5.294 +- 0.748 | 5.498 +- 0.153 | -0.204 | 0.748 | tie | 5.294 +- 0.748 vs 5.643 +- 0.190, -0.349, 0.748 | tie |  |
| B' \| rotor MSE \| against lsq | 1.336 +- 0.451 | 0.793 +- 0.070 | 0.543 | 0.451 | better | 1.336 +- 0.451 vs 0.774 +- 0.063, 0.562, 0.451 | better |  |
| B' \| rotor worst case \| against lsq | 3.868 +- 0.450 | 4.961 +- 0.142 | -1.093 | 0.450 | worse | 3.868 +- 0.450 vs 4.956 +- 0.218, -1.087, 0.450 | worse |  |
| B' \| four-target MSE \| against lsq | 1.263 +- 0.378 | 0.784 +- 0.006 | 0.479 | 0.378 | better | 1.263 +- 0.378 vs 0.781 +- 0.013, 0.482, 0.378 | better |  |
| B' \| four-target worst case \| against lsq | 5.844 +- 0.610 | 5.061 +- 0.249 | 0.783 | 0.610 | better | 5.844 +- 0.610 vs 4.997 +- 0.266, 0.847, 0.610 | better |  |
| B' \| robust rotor worst case after burn-in \| against lsq | 3.549 +- 0.473 | 2.963 +- 0.147 | 0.586 | 0.473 | better | 3.549 +- 0.473 vs 2.966 +- 0.154, 0.582, 0.473 | better |  |

## Numbers quoted in brackets at line 600

| quote | number | cell | submitted form | new | same |
| --- | --- | --- | --- | --- | --- |
| (4.28 against 3.87~K) | 4.28 | B' \| rotor worst case \| SFAN v3d f0-rest \| mean over seeds | 4.2773 | 4.40 (4.3950) | NO |
| (4.28 against 3.87~K) | 3.87 | B' \| rotor worst case \| tuned GRU (gru/hpobest/oracle) \| mean over seeds | 3.8683 | 3.87 (3.8683) | yes |
| (5.67 against 6.24~K) | 5.67 | A' \| four-target worst case \| SFAN v3d f0-rest \| mean over seeds | 5.6686 | 5.55 (5.5531) | NO |
| (5.67 against 6.24~K) | 6.24 | A' \| four-target worst case \| tuned GRU (gru/hpobest/oracle) \| mean over seeds | 6.2450 | 6.24 (6.2450) | yes |
| (rotor MSE 0.56--3.19~\Ksq{} per seed) | 0.56 | A' \| rotor MSE \| tuned GRU (gru/hpobest/oracle) \| min over seeds | 0.5555 | 0.56 (0.5555) | yes |
| (rotor MSE 0.56--3.19~\Ksq{} per seed) | 3.19 | A' \| rotor MSE \| tuned GRU (gru/hpobest/oracle) \| max over seeds | 3.1888 | 3.19 (3.1888) | yes |
| (3.87~K) | 3.87 | B' \| rotor worst case \| tuned GRU (gru/hpobest/oracle) \| mean over seeds | 3.8683 | 3.87 (3.8683) | yes |
| (4.96~K) | 4.96 | B' \| rotor worst case \| SFAN v3d lsq \| mean over seeds | 4.9556 | 4.96 (4.9609) | yes |

## Ratio statements (baseline mean rotor MSE / SFAN mean rotor MSE of the same fold)

| id | line | printed | submitted form (min cell; max cell) | new (min cell; max cell) | same |
| --- | --- | --- | --- | --- | --- |
| lstm_vs_declared_602 | 602 | 2.7--6.2 | 2.7--6.2 (lstm/ref/oracle A' 2.68; lstm/ref/oracle C 6.18) | 2.5--6.2 (lstm/ref/oracle A' 2.55; lstm/ref/oracle C 6.23) | NO |
| tcn_oracle_vs_declared_602 | 602 | 4--28 | 4--28 (tcn/oracle/oracle A' 4.26; tcn/oracle/oracle C 27.71) | 4--28 (tcn/oracle/oracle A' 4.05; tcn/oracle/oracle C 27.92) | yes |
| tcn_cold_vs_cold_602 | 602 | 1.9--3.8 | 1.9--3.8 (tcn/cold/cold C 1.91; tcn/cold/cold A' 3.81) | 1.9--3.6 (tcn/cold/cold C 1.91; tcn/cold/cold A' 3.61) | NO |
| gru_tuned_vs_declared_977 | 977 | 1.5--3.0 | 1.5--3.0 (gru/hpobest/oracle A' 1.54; gru/hpobest/oracle C 3.01) | 1.5--3.0 (gru/hpobest/oracle A' 1.46; gru/hpobest/oracle C 3.03) | yes |
| lstm_vs_declared_977 | 977 | 2.7--6.2 | 2.7--6.2 (lstm/ref/oracle A' 2.68; lstm/ref/oracle C 6.18) | 2.5--6.2 (lstm/ref/oracle A' 2.55; lstm/ref/oracle C 6.23) | NO |
| tcn_oracle_vs_declared_977 | 977 | 4--28 | 4--28 (tcn/oracle/oracle A' 4.26; tcn/oracle/oracle C 27.71) | 4--28 (tcn/oracle/oracle A' 4.05; tcn/oracle/oracle C 27.92) | yes |
| stateless_vs_cold_977 | 977 | 2.4--14 | 2.4--14 (hgb/ref/cold C 2.36; rf/ref/cold A' 13.97) | 2.4--13 (hgb/ref/cold C 2.36; rf/ref/cold A' 13.24) | NO |
| stateless_vs_declared_977 | 977 | 10--55 | 10--55 (hgb/ref/cold A' 10.24; rf/ref/cold C 55.22) | 10--56 (hgb/ref/cold A' 9.74; rf/ref/cold C 55.65) | NO |

## Inputs

- baselines: `reports/step17_baselines.json` sha256 e4da90524086545f585855f478297b36a0caa7385fb186e3073d3c4e5d986fe8
- gather_pc: `reports/step25_tallies_gather_pc.json` sha256 9146e57faff3044968684dd22a371fc589efdb924208e7f984a14feed349a5ba
- gather_mac: `reports/step25_tallies_gather_mac.json` sha256 6b7f48509c37b12b36740f6c130fe8668cee1b0d73c2604a70b3a3f39040b1d7
- headline: `reports/step25_headline_tables.json` sha256 f55a5013749b8b7d7734b3312ce47e34c4ffe2de75519ffd081999af827ed2ec
- bprime: `reports/step25_headline_bprime.json` sha256 d4e5abdcfce569cd76ed75191e6301417bdca907b387d004d788babb5d168828
- ladder: `reports/step17_size_ladder.json` sha256 83fa4576b1e700ddfc0afb7206b20860de51d80bf35fe542778e88146983b0ae
- retrained: `reports/step25_headline_retrained.json` sha256 dbba9a4b7af8afb73ecb1bf8eb62b250fdcd9bf0f3625353d37aafb4a22bd4ba

## Notes

- Fold B': the headline record's four-target cells are the 0.25 Hz values; the tally cells are 2 Hz. The lsq four-target values on B' come from the pc gather record and are not cross-checked against the headline record. The declared start on B' comes from the fold-B' record (2 Hz keys).
- Numerators of the ratios are unchanged (stored baseline means); only the SFAN denominators are new.
