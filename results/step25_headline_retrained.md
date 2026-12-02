# Step 25 (71.5 last paragraph (verdicts by the larger-sd rule)): tab:retrained for the headline form v3d-rpos

Written by `scripts/25_headline_retrained.py collect` from `reports/step17_baselines.json` (baselines and the submitted SFAN form) and `reports/step25_headline_tables.json` (the new SFAN per-seed values). No run folder was opened. Self-check on the submitted form: pass (record_classes 120, sfan_cells 18, baseline_values 78, verdict_cells 78, bold_marks 12, rf_fixed_equals_searched 6, sentence_claims 15).

Rule: pilot.compare(baseline per-seed values, SFAN per-seed values): a baseline is 'better' / 'worse' than SFAN v3d when the difference of the seed means exceeds the larger of the two seed sds (ddof 0), else 'tie'; measured-start columns against SFAN v3d f0-rest, zero-start columns against SFAN v3d cold; bold: every stored row of the class worse.

## Changes (21)

- SFAN cell C \| measured \| SFAN v3d \| rotor MSE: 0.50 +- 0.06 -> 0.49 +- 0.05
- SFAN cell C \| measured \| SFAN v3d \| worst case: 3.30 +- 0.11 -> 3.25 +- 0.23
- SFAN cell C \| measured \| SFAN v3d, lsq \| rotor MSE: 0.80 +- 0.05 -> 0.81 +- 0.06
- SFAN cell C \| measured \| SFAN v3d, lsq \| worst case: 7.11 +- 0.99 -> 7.02 +- 1.29
- SFAN cell C \| zero \| SFAN v3d \| rotor MSE: 7.88 +- 0.19 -> 7.88 +- 0.20
- SFAN cell C \| zero \| SFAN v3d \| worst case: 30.56 +- 0.05 -> 30.53 +- 0.06
- SFAN cell A' \| measured \| SFAN v3d \| rotor MSE: 1.02 +- 0.07 -> 1.07 +- 0.05
- SFAN cell A' \| measured \| SFAN v3d \| worst case: 5.67 +- 0.19 -> 5.52 +- 0.15
- SFAN cell A' \| measured \| SFAN v3d, lsq \| rotor MSE: 0.99 +- 0.07 -> 1.03 +- 0.06
- SFAN cell A' \| measured \| SFAN v3d, lsq \| worst case: 5.65 +- 0.19 -> 5.51 +- 0.15
- SFAN cell A' \| zero \| SFAN v3d \| rotor MSE: 1.52 +- 0.09 -> 1.60 +- 0.08
- SFAN cell A' \| zero \| SFAN v3d \| worst case: 9.61 +- 0.32 -> 9.67 +- 0.41
- SFAN cell B' \| measured \| SFAN v3d \| rotor MSE: 0.74 +- 0.08 -> 0.76 +- 0.09
- SFAN cell B' \| measured \| SFAN v3d \| worst case: 4.28 +- 0.17 -> 4.40 +- 0.09
- SFAN cell B' \| measured \| SFAN v3d, lsq \| rotor MSE: 0.77 +- 0.06 -> 0.79 +- 0.07
- SFAN cell B' \| measured \| SFAN v3d, lsq \| worst case: 4.96 +- 0.22 -> 4.96 +- 0.14
- SFAN cell B' \| zero \| SFAN v3d \| rotor MSE: 3.12 +- 0.13 -> 3.17 +- 0.15
- SFAN cell B' \| zero \| SFAN v3d \| worst case: 12.08 +- 0.24 -> 12.15 +- 0.17
- verdict B' \| measured \| GRU, tuned on validation \| worst case: tie -> better
- sentence gru_tuned_vs_declared (line 600), tally against class: worse 3, tie 3, better 0 of 6 -> worse 3, tie 2, better 1 of 6
- sentence gru_tuned_vs_declared (line 600), where:tie against class: A' \| measured \| GRU, tuned on validation \| rotor MSE; A' \| measured \| GRU, tuned on validation \| worst case; B' \| measured \| GRU, tuned on validation \| worst case -> A' \| measured \| GRU, tuned on validation \| rotor MSE; A' \| measured \| GRU, tuned on validation \| worst case

## SFAN cells

| cell | new | submitted | same |
| --- | --- | --- | --- |
| C \| measured \| SFAN v3d \| rotor MSE | 0.49 +- 0.05 | 0.50 +- 0.06 | NO |
| C \| measured \| SFAN v3d \| worst case | 3.25 +- 0.23 | 3.30 +- 0.11 | NO |
| C \| measured \| SFAN v3d, lsq \| rotor MSE | 0.81 +- 0.06 | 0.80 +- 0.05 | NO |
| C \| measured \| SFAN v3d, lsq \| worst case | 7.02 +- 1.29 | 7.11 +- 0.99 | NO |
| C \| zero \| SFAN v3d \| rotor MSE | 7.88 +- 0.20 | 7.88 +- 0.19 | NO |
| C \| zero \| SFAN v3d \| worst case | 30.53 +- 0.06 | 30.56 +- 0.05 | NO |
| A' \| measured \| SFAN v3d \| rotor MSE | 1.07 +- 0.05 | 1.02 +- 0.07 | NO |
| A' \| measured \| SFAN v3d \| worst case | 5.52 +- 0.15 | 5.67 +- 0.19 | NO |
| A' \| measured \| SFAN v3d, lsq \| rotor MSE | 1.03 +- 0.06 | 0.99 +- 0.07 | NO |
| A' \| measured \| SFAN v3d, lsq \| worst case | 5.51 +- 0.15 | 5.65 +- 0.19 | NO |
| A' \| zero \| SFAN v3d \| rotor MSE | 1.60 +- 0.08 | 1.52 +- 0.09 | NO |
| A' \| zero \| SFAN v3d \| worst case | 9.67 +- 0.41 | 9.61 +- 0.32 | NO |
| B' \| measured \| SFAN v3d \| rotor MSE | 0.76 +- 0.09 | 0.74 +- 0.08 | NO |
| B' \| measured \| SFAN v3d \| worst case | 4.40 +- 0.09 | 4.28 +- 0.17 | NO |
| B' \| measured \| SFAN v3d, lsq \| rotor MSE | 0.79 +- 0.07 | 0.77 +- 0.06 | NO |
| B' \| measured \| SFAN v3d, lsq \| worst case | 4.96 +- 0.14 | 4.96 +- 0.22 | NO |
| B' \| zero \| SFAN v3d \| rotor MSE | 3.17 +- 0.15 | 3.12 +- 0.13 | NO |
| B' \| zero \| SFAN v3d \| worst case | 12.15 +- 0.17 | 12.08 +- 0.24 | NO |

## Verdict cells (baseline against SFAN v3d of its class)

| cell | new | submitted | same | new: baseline vs SFAN (diff, threshold) | submitted form |
| --- | --- | --- | --- | --- | --- |
| C \| measured \| GRU, fixed recipe \| rotor MSE | worse | worse | yes | gru/ref/oracle: 6.01 +- 1.72 vs 0.49 +- 0.05 (diff +5.51, thr 1.72) | gru/ref/oracle: 6.01 +- 1.72 vs 0.50 +- 0.06 (diff +5.51, thr 1.72) |
| C \| measured \| GRU, tuned on validation \| rotor MSE | worse | worse | yes | gru/hpobest/oracle: 1.50 +- 0.38 vs 0.49 +- 0.05 (diff +1.00, thr 0.38) | gru/hpobest/oracle: 1.50 +- 0.38 vs 0.50 +- 0.06 (diff +1.00, thr 0.38) |
| C \| measured \| LSTM, fixed recipe (width 71) \| rotor MSE | worse | worse | yes | lstm/ref/oracle: 3.08 +- 0.68 vs 0.49 +- 0.05 (diff +2.58, thr 0.68) | lstm/ref/oracle: 3.08 +- 0.68 vs 0.50 +- 0.06 (diff +2.58, thr 0.68) |
| C \| measured \| LSTM, tuned on validation (width 55) \| rotor MSE | worse | worse | yes | lstm/hpobest/oracle: 3.03 +- 1.06 vs 0.49 +- 0.05 (diff +2.54, thr 1.06) | lstm/hpobest/oracle: 3.03 +- 1.06 vs 0.50 +- 0.06 (diff +2.53, thr 1.06) |
| C \| measured \| raw-input TCN \| rotor MSE | worse | worse | yes | tcn/oracle/oracle: 13.79 +- 3.09 vs 0.49 +- 0.05 (diff +13.30, thr 3.09) | tcn/oracle/oracle: 13.79 +- 3.09 vs 0.50 +- 0.06 (diff +13.29, thr 3.09) |
| C \| measured \| GRU, fixed recipe \| worst case | worse | worse | yes | gru/ref/oracle: 8.73 +- 1.81 vs 3.25 +- 0.23 (diff +5.47, thr 1.81) | gru/ref/oracle: 8.73 +- 1.81 vs 3.30 +- 0.11 (diff +5.43, thr 1.81) |
| C \| measured \| GRU, tuned on validation \| worst case | worse | worse | yes | gru/hpobest/oracle: 9.46 +- 2.61 vs 3.25 +- 0.23 (diff +6.21, thr 2.61) | gru/hpobest/oracle: 9.46 +- 2.61 vs 3.30 +- 0.11 (diff +6.16, thr 2.61) |
| C \| measured \| LSTM, fixed recipe (width 71) \| worst case | worse | worse | yes | lstm/ref/oracle: 11.01 +- 3.02 vs 3.25 +- 0.23 (diff +7.76, thr 3.02) | lstm/ref/oracle: 11.01 +- 3.02 vs 3.30 +- 0.11 (diff +7.71, thr 3.02) |
| C \| measured \| LSTM, tuned on validation (width 55) \| worst case | worse | worse | yes | lstm/hpobest/oracle: 14.75 +- 6.73 vs 3.25 +- 0.23 (diff +11.50, thr 6.73) | lstm/hpobest/oracle: 14.75 +- 6.73 vs 3.30 +- 0.11 (diff +11.45, thr 6.73) |
| C \| measured \| raw-input TCN \| worst case | worse | worse | yes | tcn/oracle/oracle: 16.72 +- 1.57 vs 3.25 +- 0.23 (diff +13.47, thr 1.57) | tcn/oracle/oracle: 16.72 +- 1.57 vs 3.30 +- 0.11 (diff +13.43, thr 1.57) |
| C \| zero \| GRU, fixed recipe \| rotor MSE | worse | worse | yes | gru/ref/cold: 15.09 +- 2.81 vs 7.88 +- 0.20 (diff +7.21, thr 2.81) | gru/ref/cold: 15.09 +- 2.81 vs 7.88 +- 0.19 (diff +7.21, thr 2.81) |
| C \| zero \| GRU, tuned on validation \| rotor MSE | worse | worse | yes | gru/hpobest/cold: 15.87 +- 5.85 vs 7.88 +- 0.20 (diff +7.99, thr 5.85) | gru/hpobest/cold: 15.87 +- 5.85 vs 7.88 +- 0.19 (diff +7.99, thr 5.85) |
| C \| zero \| LSTM, fixed recipe (width 71) \| rotor MSE | worse | worse | yes | lstm/ref/cold: 13.55 +- 4.26 vs 7.88 +- 0.20 (diff +5.67, thr 4.26) | lstm/ref/cold: 13.55 +- 4.26 vs 7.88 +- 0.19 (diff +5.68, thr 4.26) |
| C \| zero \| LSTM, tuned on validation (width 55) \| rotor MSE | tie | tie | yes | lstm/hpobest/cold: 10.46 +- 3.26 vs 7.88 +- 0.20 (diff +2.58, thr 3.26) | lstm/hpobest/cold: 10.46 +- 3.26 vs 7.88 +- 0.19 (diff +2.59, thr 3.26) |
| C \| zero \| raw-input TCN \| rotor MSE | worse | worse | yes | tcn/cold/cold: 15.03 +- 0.70 vs 7.88 +- 0.20 (diff +7.15, thr 0.70) | tcn/cold/cold: 15.03 +- 0.70 vs 7.88 +- 0.19 (diff +7.15, thr 0.70) |
| C \| zero \| EWMA-TCN \| rotor MSE | worse | worse | yes | ewma_tcn/tpel/cold: 23.06 +- 3.86 vs 7.88 +- 0.20 (diff +15.18, thr 3.86) | ewma_tcn/tpel/cold: 23.06 +- 3.86 vs 7.88 +- 0.19 (diff +15.19, thr 3.86) |
| C \| zero \| random forest (fixed = searched) \| rotor MSE | worse | worse | yes | rf/ref/cold: 27.49 +- 0.26 vs 7.88 +- 0.20 (diff +19.61, thr 0.26); rf/tuned/cold: 27.49 +- 0.26 vs 7.88 +- 0.20 (diff +19.61, thr 0.26) | rf/ref/cold: 27.49 +- 0.26 vs 7.88 +- 0.19 (diff +19.61, thr 0.26); rf/tuned/cold: 27.49 +- 0.26 vs 7.88 +- 0.19 (diff +19.61, thr 0.26) |
| C \| zero \| gradient boosting, fixed / searched \| rotor MSE | worse | worse | yes | hgb/ref/cold: 18.57 +- 0.00 vs 7.88 +- 0.20 (diff +10.69, thr 0.20); hgb/tuned/cold: 20.47 +- 0.00 vs 7.88 +- 0.20 (diff +12.59, thr 0.20) | hgb/ref/cold: 18.57 +- 0.00 vs 7.88 +- 0.19 (diff +10.69, thr 0.19); hgb/tuned/cold: 20.47 +- 0.00 vs 7.88 +- 0.19 (diff +12.59, thr 0.19) |
| C \| zero \| GRU, fixed recipe \| worst case | worse | worse | yes | gru/ref/cold: 38.95 +- 2.99 vs 30.53 +- 0.06 (diff +8.42, thr 2.99) | gru/ref/cold: 38.95 +- 2.99 vs 30.56 +- 0.05 (diff +8.39, thr 2.99) |
| C \| zero \| GRU, tuned on validation \| worst case | better | better | yes | gru/hpobest/cold: 29.08 +- 1.44 vs 30.53 +- 0.06 (diff -1.45, thr 1.44) | gru/hpobest/cold: 29.08 +- 1.44 vs 30.56 +- 0.05 (diff -1.47, thr 1.44) |
| C \| zero \| LSTM, fixed recipe (width 71) \| worst case | tie | tie | yes | lstm/ref/cold: 35.29 +- 8.29 vs 30.53 +- 0.06 (diff +4.76, thr 8.29) | lstm/ref/cold: 35.29 +- 8.29 vs 30.56 +- 0.05 (diff +4.73, thr 8.29) |
| C \| zero \| LSTM, tuned on validation (width 55) \| worst case | better | better | yes | lstm/hpobest/cold: 26.32 +- 1.99 vs 30.53 +- 0.06 (diff -4.21, thr 1.99) | lstm/hpobest/cold: 26.32 +- 1.99 vs 30.56 +- 0.05 (diff -4.24, thr 1.99) |
| C \| zero \| raw-input TCN \| worst case | tie | tie | yes | tcn/cold/cold: 30.22 +- 0.95 vs 30.53 +- 0.06 (diff -0.31, thr 0.95) | tcn/cold/cold: 30.22 +- 0.95 vs 30.56 +- 0.05 (diff -0.34, thr 0.95) |
| C \| zero \| EWMA-TCN \| worst case | better | better | yes | ewma_tcn/tpel/cold: 26.40 +- 3.49 vs 30.53 +- 0.06 (diff -4.13, thr 3.49) | ewma_tcn/tpel/cold: 26.40 +- 3.49 vs 30.56 +- 0.05 (diff -4.16, thr 3.49) |
| C \| zero \| random forest (fixed = searched) \| worst case | better | better | yes | rf/ref/cold: 22.93 +- 0.35 vs 30.53 +- 0.06 (diff -7.60, thr 0.35); rf/tuned/cold: 22.93 +- 0.35 vs 30.53 +- 0.06 (diff -7.60, thr 0.35) | rf/ref/cold: 22.93 +- 0.35 vs 30.56 +- 0.05 (diff -7.63, thr 0.35); rf/tuned/cold: 22.93 +- 0.35 vs 30.56 +- 0.05 (diff -7.63, thr 0.35) |
| C \| zero \| gradient boosting, fixed / searched \| worst case | better | better | yes | hgb/ref/cold: 20.63 +- 0.00 vs 30.53 +- 0.06 (diff -9.90, thr 0.06); hgb/tuned/cold: 22.26 +- 0.00 vs 30.53 +- 0.06 (diff -8.27, thr 0.06) | hgb/ref/cold: 20.63 +- 0.00 vs 30.56 +- 0.05 (diff -9.93, thr 0.05); hgb/tuned/cold: 22.26 +- 0.00 vs 30.56 +- 0.05 (diff -8.29, thr 0.05) |
| A' \| measured \| GRU, fixed recipe \| rotor MSE | worse | worse | yes | gru/ref/oracle: 4.37 +- 0.84 vs 1.07 +- 0.05 (diff +3.30, thr 0.84) | gru/ref/oracle: 4.37 +- 0.84 vs 1.02 +- 0.07 (diff +3.36, thr 0.84) |
| A' \| measured \| GRU, tuned on validation \| rotor MSE | tie | tie | yes | gru/hpobest/oracle: 1.56 +- 1.16 vs 1.07 +- 0.05 (diff +0.49, thr 1.16) | gru/hpobest/oracle: 1.56 +- 1.16 vs 1.02 +- 0.07 (diff +0.55, thr 1.16) |
| A' \| measured \| LSTM, fixed recipe (width 71) \| rotor MSE | worse | worse | yes | lstm/ref/oracle: 2.72 +- 0.59 vs 1.07 +- 0.05 (diff +1.65, thr 0.59) | lstm/ref/oracle: 2.72 +- 0.59 vs 1.02 +- 0.07 (diff +1.71, thr 0.59) |
| A' \| measured \| LSTM, tuned on validation (width 55) \| rotor MSE | worse | worse | yes | lstm/hpobest/oracle: 3.22 +- 0.71 vs 1.07 +- 0.05 (diff +2.15, thr 0.71) | lstm/hpobest/oracle: 3.22 +- 0.71 vs 1.02 +- 0.07 (diff +2.20, thr 0.71) |
| A' \| measured \| raw-input TCN \| rotor MSE | worse | worse | yes | tcn/oracle/oracle: 4.33 +- 0.67 vs 1.07 +- 0.05 (diff +3.26, thr 0.67) | tcn/oracle/oracle: 4.33 +- 0.67 vs 1.02 +- 0.07 (diff +3.31, thr 0.67) |
| A' \| measured \| GRU, fixed recipe \| worst case | worse | worse | yes | gru/ref/oracle: 8.52 +- 1.10 vs 5.52 +- 0.15 (diff +3.00, thr 1.10) | gru/ref/oracle: 8.52 +- 1.10 vs 5.67 +- 0.19 (diff +2.85, thr 1.10) |
| A' \| measured \| GRU, tuned on validation \| worst case | tie | tie | yes | gru/hpobest/oracle: 5.46 +- 0.55 vs 5.52 +- 0.15 (diff -0.06, thr 0.55) | gru/hpobest/oracle: 5.46 +- 0.55 vs 5.67 +- 0.19 (diff -0.21, thr 0.55) |
| A' \| measured \| LSTM, fixed recipe (width 71) \| worst case | worse | worse | yes | lstm/ref/oracle: 8.65 +- 2.96 vs 5.52 +- 0.15 (diff +3.13, thr 2.96) | lstm/ref/oracle: 8.65 +- 2.96 vs 5.67 +- 0.19 (diff +2.98, thr 2.96) |
| A' \| measured \| LSTM, tuned on validation (width 55) \| worst case | tie | tie | yes | lstm/hpobest/oracle: 7.27 +- 2.82 vs 5.52 +- 0.15 (diff +1.75, thr 2.82) | lstm/hpobest/oracle: 7.27 +- 2.82 vs 5.67 +- 0.19 (diff +1.60, thr 2.82) |
| A' \| measured \| raw-input TCN \| worst case | worse | worse | yes | tcn/oracle/oracle: 8.03 +- 0.10 vs 5.52 +- 0.15 (diff +2.51, thr 0.15) | tcn/oracle/oracle: 8.03 +- 0.10 vs 5.67 +- 0.19 (diff +2.37, thr 0.19) |
| A' \| zero \| GRU, fixed recipe \| rotor MSE | worse | worse | yes | gru/ref/cold: 7.56 +- 1.75 vs 1.60 +- 0.08 (diff +5.96, thr 1.75) | gru/ref/cold: 7.56 +- 1.75 vs 1.52 +- 0.09 (diff +6.05, thr 1.75) |
| A' \| zero \| GRU, tuned on validation \| rotor MSE | worse | worse | yes | gru/hpobest/cold: 4.99 +- 1.04 vs 1.60 +- 0.08 (diff +3.39, thr 1.04) | gru/hpobest/cold: 4.99 +- 1.04 vs 1.52 +- 0.09 (diff +3.48, thr 1.04) |
| A' \| zero \| LSTM, fixed recipe (width 71) \| rotor MSE | worse | worse | yes | lstm/ref/cold: 5.69 +- 1.24 vs 1.60 +- 0.08 (diff +4.10, thr 1.24) | lstm/ref/cold: 5.69 +- 1.24 vs 1.52 +- 0.09 (diff +4.18, thr 1.24) |
| A' \| zero \| LSTM, tuned on validation (width 55) \| rotor MSE | worse | worse | yes | lstm/hpobest/cold: 9.12 +- 2.41 vs 1.60 +- 0.08 (diff +7.52, thr 2.41) | lstm/hpobest/cold: 9.12 +- 2.41 vs 1.52 +- 0.09 (diff +7.61, thr 2.41) |
| A' \| zero \| raw-input TCN \| rotor MSE | worse | worse | yes | tcn/cold/cold: 5.77 +- 0.30 vs 1.60 +- 0.08 (diff +4.17, thr 0.30) | tcn/cold/cold: 5.77 +- 0.30 vs 1.52 +- 0.09 (diff +4.26, thr 0.30) |
| A' \| zero \| EWMA-TCN \| rotor MSE | worse | worse | yes | ewma_tcn/tpel/cold: 15.15 +- 0.98 vs 1.60 +- 0.08 (diff +13.55, thr 0.98) | ewma_tcn/tpel/cold: 15.15 +- 0.98 vs 1.52 +- 0.09 (diff +13.63, thr 0.98) |
| A' \| zero \| random forest (fixed = searched) \| rotor MSE | worse | worse | yes | rf/ref/cold: 21.18 +- 0.21 vs 1.60 +- 0.08 (diff +19.58, thr 0.21); rf/tuned/cold: 21.18 +- 0.21 vs 1.60 +- 0.08 (diff +19.58, thr 0.21) | rf/ref/cold: 21.18 +- 0.21 vs 1.52 +- 0.09 (diff +19.66, thr 0.21); rf/tuned/cold: 21.18 +- 0.21 vs 1.52 +- 0.09 (diff +19.66, thr 0.21) |
| A' \| zero \| gradient boosting, fixed / searched \| rotor MSE | worse | worse | yes | hgb/ref/cold: 10.41 +- 0.00 vs 1.60 +- 0.08 (diff +8.81, thr 0.08); hgb/tuned/cold: 11.94 +- 0.00 vs 1.60 +- 0.08 (diff +10.34, thr 0.08) | hgb/ref/cold: 10.41 +- 0.00 vs 1.52 +- 0.09 (diff +8.89, thr 0.09); hgb/tuned/cold: 11.94 +- 0.00 vs 1.52 +- 0.09 (diff +10.42, thr 0.09) |
| A' \| zero \| GRU, fixed recipe \| worst case | worse | worse | yes | gru/ref/cold: 29.46 +- 2.63 vs 9.67 +- 0.41 (diff +19.79, thr 2.63) | gru/ref/cold: 29.46 +- 2.63 vs 9.61 +- 0.32 (diff +19.85, thr 2.63) |
| A' \| zero \| GRU, tuned on validation \| worst case | worse | worse | yes | gru/hpobest/cold: 29.58 +- 1.09 vs 9.67 +- 0.41 (diff +19.91, thr 1.09) | gru/hpobest/cold: 29.58 +- 1.09 vs 9.61 +- 0.32 (diff +19.97, thr 1.09) |
| A' \| zero \| LSTM, fixed recipe (width 71) \| worst case | worse | worse | yes | lstm/ref/cold: 23.81 +- 0.68 vs 9.67 +- 0.41 (diff +14.14, thr 0.68) | lstm/ref/cold: 23.81 +- 0.68 vs 9.61 +- 0.32 (diff +14.20, thr 0.68) |
| A' \| zero \| LSTM, tuned on validation (width 55) \| worst case | worse | worse | yes | lstm/hpobest/cold: 27.54 +- 2.17 vs 9.67 +- 0.41 (diff +17.86, thr 2.17) | lstm/hpobest/cold: 27.54 +- 2.17 vs 9.61 +- 0.32 (diff +17.93, thr 2.17) |
| A' \| zero \| raw-input TCN \| worst case | worse | worse | yes | tcn/cold/cold: 22.63 +- 1.56 vs 9.67 +- 0.41 (diff +12.95, thr 1.56) | tcn/cold/cold: 22.63 +- 1.56 vs 9.61 +- 0.32 (diff +13.02, thr 1.56) |
| A' \| zero \| EWMA-TCN \| worst case | worse | worse | yes | ewma_tcn/tpel/cold: 18.29 +- 2.84 vs 9.67 +- 0.41 (diff +8.61, thr 2.84) | ewma_tcn/tpel/cold: 18.29 +- 2.84 vs 9.61 +- 0.32 (diff +8.68, thr 2.84) |
| A' \| zero \| random forest (fixed = searched) \| worst case | worse | worse | yes | rf/ref/cold: 17.31 +- 0.37 vs 9.67 +- 0.41 (diff +7.64, thr 0.41); rf/tuned/cold: 17.31 +- 0.37 vs 9.67 +- 0.41 (diff +7.64, thr 0.41) | rf/ref/cold: 17.31 +- 0.37 vs 9.61 +- 0.32 (diff +7.70, thr 0.37); rf/tuned/cold: 17.31 +- 0.37 vs 9.61 +- 0.32 (diff +7.70, thr 0.37) |
| A' \| zero \| gradient boosting, fixed / searched \| worst case | worse | worse | yes | hgb/ref/cold: 13.89 +- 0.00 vs 9.67 +- 0.41 (diff +4.22, thr 0.41); hgb/tuned/cold: 10.97 +- 0.00 vs 9.67 +- 0.41 (diff +1.29, thr 0.41) | hgb/ref/cold: 13.89 +- 0.00 vs 9.61 +- 0.32 (diff +4.28, thr 0.32); hgb/tuned/cold: 10.97 +- 0.00 vs 9.61 +- 0.32 (diff +1.36, thr 0.32) |
| B' \| measured \| GRU, fixed recipe \| rotor MSE | worse | worse | yes | gru/ref/oracle: 3.99 +- 1.19 vs 0.76 +- 0.09 (diff +3.22, thr 1.19) | gru/ref/oracle: 3.99 +- 1.19 vs 0.74 +- 0.08 (diff +3.25, thr 1.19) |
| B' \| measured \| GRU, tuned on validation \| rotor MSE | worse | worse | yes | gru/hpobest/oracle: 1.34 +- 0.45 vs 0.76 +- 0.09 (diff +0.57, thr 0.45) | gru/hpobest/oracle: 1.34 +- 0.45 vs 0.74 +- 0.08 (diff +0.60, thr 0.45) |
| B' \| measured \| LSTM, fixed recipe (width 71) \| rotor MSE | worse | worse | yes | lstm/ref/oracle: 2.46 +- 0.68 vs 0.76 +- 0.09 (diff +1.70, thr 0.68) | lstm/ref/oracle: 2.46 +- 0.68 vs 0.74 +- 0.08 (diff +1.72, thr 0.68) |
| B' \| measured \| LSTM, tuned on validation (width 55) \| rotor MSE | worse | worse | yes | lstm/hpobest/oracle: 3.89 +- 1.66 vs 0.76 +- 0.09 (diff +3.13, thr 1.66) | lstm/hpobest/oracle: 3.89 +- 1.66 vs 0.74 +- 0.08 (diff +3.15, thr 1.66) |
| B' \| measured \| raw-input TCN \| rotor MSE | worse | worse | yes | tcn/oracle/oracle: 6.99 +- 1.49 vs 0.76 +- 0.09 (diff +6.23, thr 1.49) | tcn/oracle/oracle: 6.99 +- 1.49 vs 0.74 +- 0.08 (diff +6.25, thr 1.49) |
| B' \| measured \| GRU, fixed recipe \| worst case | worse | worse | yes | gru/ref/oracle: 5.90 +- 0.64 vs 4.40 +- 0.09 (diff +1.50, thr 0.64) | gru/ref/oracle: 5.90 +- 0.64 vs 4.28 +- 0.17 (diff +1.62, thr 0.64) |
| B' \| measured \| GRU, tuned on validation \| worst case | better | tie | NO | gru/hpobest/oracle: 3.87 +- 0.45 vs 4.40 +- 0.09 (diff -0.53, thr 0.45) | gru/hpobest/oracle: 3.87 +- 0.45 vs 4.28 +- 0.17 (diff -0.41, thr 0.45) |
| B' \| measured \| LSTM, fixed recipe (width 71) \| worst case | tie | tie | yes | lstm/ref/oracle: 6.52 +- 2.61 vs 4.40 +- 0.09 (diff +2.12, thr 2.61) | lstm/ref/oracle: 6.52 +- 2.61 vs 4.28 +- 0.17 (diff +2.24, thr 2.61) |
| B' \| measured \| LSTM, tuned on validation (width 55) \| worst case | worse | worse | yes | lstm/hpobest/oracle: 6.22 +- 1.26 vs 4.40 +- 0.09 (diff +1.83, thr 1.26) | lstm/hpobest/oracle: 6.22 +- 1.26 vs 4.28 +- 0.17 (diff +1.94, thr 1.26) |
| B' \| measured \| raw-input TCN \| worst case | worse | worse | yes | tcn/oracle/oracle: 9.83 +- 0.59 vs 4.40 +- 0.09 (diff +5.43, thr 0.59) | tcn/oracle/oracle: 9.83 +- 0.59 vs 4.28 +- 0.17 (diff +5.55, thr 0.59) |
| B' \| zero \| GRU, fixed recipe \| rotor MSE | worse | worse | yes | gru/ref/cold: 6.45 +- 2.06 vs 3.17 +- 0.15 (diff +3.29, thr 2.06) | gru/ref/cold: 6.45 +- 2.06 vs 3.12 +- 0.13 (diff +3.33, thr 2.06) |
| B' \| zero \| GRU, tuned on validation \| rotor MSE | worse | worse | yes | gru/hpobest/cold: 5.04 +- 1.63 vs 3.17 +- 0.15 (diff +1.87, thr 1.63) | gru/hpobest/cold: 5.04 +- 1.63 vs 3.12 +- 0.13 (diff +1.91, thr 1.63) |
| B' \| zero \| LSTM, fixed recipe (width 71) \| rotor MSE | worse | worse | yes | lstm/ref/cold: 11.65 +- 3.98 vs 3.17 +- 0.15 (diff +8.49, thr 3.98) | lstm/ref/cold: 11.65 +- 3.98 vs 3.12 +- 0.13 (diff +8.53, thr 3.98) |
| B' \| zero \| LSTM, tuned on validation (width 55) \| rotor MSE | worse | worse | yes | lstm/hpobest/cold: 12.06 +- 2.88 vs 3.17 +- 0.15 (diff +8.90, thr 2.88) | lstm/hpobest/cold: 12.06 +- 2.88 vs 3.12 +- 0.13 (diff +8.94, thr 2.88) |
| B' \| zero \| raw-input TCN \| rotor MSE | worse | worse | yes | tcn/cold/cold: 8.33 +- 1.45 vs 3.17 +- 0.15 (diff +5.17, thr 1.45) | tcn/cold/cold: 8.33 +- 1.45 vs 3.12 +- 0.13 (diff +5.21, thr 1.45) |
| B' \| zero \| EWMA-TCN \| rotor MSE | worse | worse | yes | ewma_tcn/tpel/cold: 20.41 +- 1.24 vs 3.17 +- 0.15 (diff +17.25, thr 1.24) | ewma_tcn/tpel/cold: 20.41 +- 1.24 vs 3.12 +- 0.13 (diff +17.29, thr 1.24) |
| B' \| zero \| random forest (fixed = searched) \| rotor MSE | worse | worse | yes | rf/ref/cold: 27.93 +- 0.50 vs 3.17 +- 0.15 (diff +24.76, thr 0.50); rf/tuned/cold: 27.93 +- 0.50 vs 3.17 +- 0.15 (diff +24.76, thr 0.50) | rf/ref/cold: 27.93 +- 0.50 vs 3.12 +- 0.13 (diff +24.81, thr 0.50); rf/tuned/cold: 27.93 +- 0.50 vs 3.12 +- 0.13 (diff +24.81, thr 0.50) |
| B' \| zero \| gradient boosting, fixed / searched \| rotor MSE | worse | worse | yes | hgb/ref/cold: 18.69 +- 0.00 vs 3.17 +- 0.15 (diff +15.52, thr 0.15); hgb/tuned/cold: 19.10 +- 0.00 vs 3.17 +- 0.15 (diff +15.94, thr 0.15) | hgb/ref/cold: 18.69 +- 0.00 vs 3.12 +- 0.13 (diff +15.56, thr 0.13); hgb/tuned/cold: 19.10 +- 0.00 vs 3.12 +- 0.13 (diff +15.98, thr 0.13) |
| B' \| zero \| GRU, fixed recipe \| worst case | worse | worse | yes | gru/ref/cold: 31.83 +- 1.96 vs 12.15 +- 0.17 (diff +19.68, thr 1.96) | gru/ref/cold: 31.83 +- 1.96 vs 12.08 +- 0.24 (diff +19.75, thr 1.96) |
| B' \| zero \| GRU, tuned on validation \| worst case | worse | worse | yes | gru/hpobest/cold: 30.27 +- 0.70 vs 12.15 +- 0.17 (diff +18.12, thr 0.70) | gru/hpobest/cold: 30.27 +- 0.70 vs 12.08 +- 0.24 (diff +18.19, thr 0.70) |
| B' \| zero \| LSTM, fixed recipe (width 71) \| worst case | worse | worse | yes | lstm/ref/cold: 31.70 +- 2.47 vs 12.15 +- 0.17 (diff +19.55, thr 2.47) | lstm/ref/cold: 31.70 +- 2.47 vs 12.08 +- 0.24 (diff +19.62, thr 2.47) |
| B' \| zero \| LSTM, tuned on validation (width 55) \| worst case | worse | worse | yes | lstm/hpobest/cold: 32.42 +- 4.31 vs 12.15 +- 0.17 (diff +20.27, thr 4.31) | lstm/hpobest/cold: 32.42 +- 4.31 vs 12.08 +- 0.24 (diff +20.34, thr 4.31) |
| B' \| zero \| raw-input TCN \| worst case | worse | worse | yes | tcn/cold/cold: 18.48 +- 3.03 vs 12.15 +- 0.17 (diff +6.33, thr 3.03) | tcn/cold/cold: 18.48 +- 3.03 vs 12.08 +- 0.24 (diff +6.40, thr 3.03) |
| B' \| zero \| EWMA-TCN \| worst case | worse | worse | yes | ewma_tcn/tpel/cold: 24.32 +- 4.66 vs 12.15 +- 0.17 (diff +12.16, thr 4.66) | ewma_tcn/tpel/cold: 24.32 +- 4.66 vs 12.08 +- 0.24 (diff +12.24, thr 4.66) |
| B' \| zero \| random forest (fixed = searched) \| worst case | worse | worse | yes | rf/ref/cold: 16.74 +- 0.43 vs 12.15 +- 0.17 (diff +4.59, thr 0.43); rf/tuned/cold: 16.74 +- 0.43 vs 12.15 +- 0.17 (diff +4.59, thr 0.43) | rf/ref/cold: 16.74 +- 0.43 vs 12.08 +- 0.24 (diff +4.66, thr 0.43); rf/tuned/cold: 16.74 +- 0.43 vs 12.08 +- 0.24 (diff +4.66, thr 0.43) |
| B' \| zero \| gradient boosting, fixed / searched \| worst case | worse | worse | yes | hgb/ref/cold: 15.69 +- 0.00 vs 12.15 +- 0.17 (diff +3.54, thr 0.17); hgb/tuned/cold: 16.10 +- 0.00 vs 12.15 +- 0.17 (diff +3.94, thr 0.17) | hgb/ref/cold: 15.69 +- 0.00 vs 12.08 +- 0.24 (diff +3.61, thr 0.24); hgb/tuned/cold: 16.10 +- 0.00 vs 12.08 +- 0.24 (diff +4.02, thr 0.24) |

## Bold marks (every baseline of the class worse)

| cell | new | submitted | same |
| --- | --- | --- | --- |
| C \| measured \| SFAN v3d \| rotor MSE | True | True | yes |
| C \| measured \| SFAN v3d \| worst case | True | True | yes |
| C \| zero \| SFAN v3d \| rotor MSE | False | False | yes |
| C \| zero \| SFAN v3d \| worst case | False | False | yes |
| A' \| measured \| SFAN v3d \| rotor MSE | False | False | yes |
| A' \| measured \| SFAN v3d \| worst case | False | False | yes |
| A' \| zero \| SFAN v3d \| rotor MSE | True | True | yes |
| A' \| zero \| SFAN v3d \| worst case | True | True | yes |
| B' \| measured \| SFAN v3d \| rotor MSE | True | True | yes |
| B' \| measured \| SFAN v3d \| worst case | False | False | yes |
| B' \| zero \| SFAN v3d \| rotor MSE | True | True | yes |
| B' \| zero \| SFAN v3d \| worst case | True | True | yes |

## Sentences that count verdict cells of tab:retrained

### gru_tuned_vs_declared (line 600 at writing; found now: 600)

> SFAN v3d was better in 10 of the 15 cells, tied in 5 and worse in none

Note: The sentence counts 15 cells (five metrics per fold). Recounted: its six rotor cells of tab:retrained (per its breakdown: C better on all five, B' tie on the rotor L-inf, A' tie on four). The other nine (four-target MSE and L-inf at 2 Hz, robust rotor L-inf after burn-in) have no new SFAN value in the source of 71.23 and are not recounted. The next sentence ('better than the tuned GRU on C and B' and indistinguishable from it on A'') rests on the same 15 cells.

| claim | against | printed | submitted form | new | same |
| --- | --- | --- | --- | --- | --- |
| tally | class | worse 3, tie 3, better 0 of 6 | worse 3, tie 3, better 0 of 6 | worse 3, tie 2, better 1 of 6 | NO |
| where:tie | class | A' \| measured \| GRU, tuned on validation \| rotor MSE; A' \| measured \| GRU, tuned on validation \| worst case; B' \| measured \| GRU, tuned on validation \| worst case | A' \| measured \| GRU, tuned on validation \| rotor MSE; A' \| measured \| GRU, tuned on validation \| worst case; B' \| measured \| GRU, tuned on validation \| worst case | A' \| measured \| GRU, tuned on validation \| rotor MSE; A' \| measured \| GRU, tuned on validation \| worst case | NO |

### gru_tuned_vs_lsq (line 600 at writing; found now: 600)

> Against the lsq start the tally was 9 better, 5 tied and 1 worse

Note: Comparisons against lsq, which tab:retrained prints without a verdict (the record's verdicts.lsq). The sentence counts 15 cells, nine outside this table; recounted: the one cell it names among its six rotor cells (the GRU's B' rotor L-inf lower than that of lsq).

| claim | against | printed | submitted form | new | same |
| --- | --- | --- | --- | --- | --- |
| where:better | lsq | B' \| measured \| GRU, tuned on validation \| worst case | B' \| measured \| GRU, tuned on validation \| worst case | B' \| measured \| GRU, tuned on validation \| worst case | yes |

### lstm_mse (line 602 at writing; found now: 602)

> The LSTM was worse than SFAN v3d on the pooled rotor MSE on every fold under both recipes and both starts, with one tie

| claim | against | printed | submitted form | new | same |
| --- | --- | --- | --- | --- | --- |
| tally | class | worse 11, tie 1, better 0 of 12 | worse 11, tie 1, better 0 of 12 | worse 11, tie 1, better 0 of 12 | yes |
| where:tie | class | C \| zero \| LSTM, tuned on validation (width 55) \| rotor MSE | C \| zero \| LSTM, tuned on validation (width 55) \| rotor MSE | C \| zero \| LSTM, tuned on validation (width 55) \| rotor MSE | yes |

### lstm_linf_measured (line 602 at writing; found now: 602)

> indistinguishable from SFAN v3d on one fold per recipe

| claim | against | printed | submitted form | new | same |
| --- | --- | --- | --- | --- | --- |
| tally | class | worse 2, tie 1, better 0 of 3 | worse 2, tie 1, better 0 of 3 | worse 2, tie 1, better 0 of 3 | yes |
| tally | class | worse 2, tie 1, better 0 of 3 | worse 2, tie 1, better 0 of 3 | worse 2, tie 1, better 0 of 3 | yes |

### tcn (line 602 at writing; found now: 602)

> The convolutional network was worse than SFAN v3d on both signals on every fold with the $t=0$ temperatures

Note: Also counts 'and on the pooled MSE without them' (the zero-start TCN).

| claim | against | printed | submitted form | new | same |
| --- | --- | --- | --- | --- | --- |
| tally | class | worse 6, tie 0, better 0 of 6 | worse 6, tie 0, better 0 of 6 | worse 6, tie 0, better 0 of 6 | yes |
| tally | class | worse 3, tie 0, better 0 of 3 | worse 3, tie 0, better 0 of 3 | worse 3, tie 0, better 0 of 3 | yes |

### stateless_mse (line 602 at writing; found now: 602)

> Every one of them was worse than SFAN v3d on the pooled rotor MSE on all three folds beyond the larger seed sd

| claim | against | printed | submitted form | new | same |
| --- | --- | --- | --- | --- | --- |
| tally | class | worse 9, tie 0, better 0 of 9 | worse 9, tie 0, better 0 of 9 | worse 9, tie 0, better 0 of 9 | yes |

### stateless_better_cell (line 602 at writing; found now: 602)

> The one cell in which a stateless model read better than SFAN v3d, the fold-C worst case under the cold start

| claim | against | printed | submitted form | new | same |
| --- | --- | --- | --- | --- | --- |
| rows:better | class | C \| zero \| worst case | C \| zero \| worst case | C \| zero \| worst case | yes |

### discussion_none_better (line 977 at writing; found now: 977)

> none of the retrained architectures was better than SFAN v3d on the pooled error on any Paderborn fold

| claim | against | printed | submitted form | new | same |
| --- | --- | --- | --- | --- | --- |
| where:better | class | none | none | none | yes |

### discussion_gru_tuned_closest (line 977 at writing; found now: 977)

> the GRU tuned on validation data was the closest (1.5--3.0 times the pooled MSE of the declared start, indistinguishable on \Ap{})

Note: The ratio '1.5--3.0 times' is a value, not recomputed here.

| claim | against | printed | submitted form | new | same |
| --- | --- | --- | --- | --- | --- |
| where:tie | class | A' \| measured \| GRU, tuned on validation \| rotor MSE | A' \| measured \| GRU, tuned on validation \| rotor MSE | A' \| measured \| GRU, tuned on validation \| rotor MSE | yes |

### discussion_five_of_eight (line 977 at writing; found now: 977)

> five of the eight zero-start columns of Table~\ref{tab:retrained} read better there

Note: 'there': the fold-C test set, worst case, zero start.

| claim | against | printed | submitted form | new | same |
| --- | --- | --- | --- | --- | --- |
| count:better | class | better 5 of 8 | better 5 of 8 | better 5 of 8 | yes |

### conclusions_none_better (line 1008 at writing; found now: 1008)

> none of the retrained architectures (a GRU tuned on validation data, an LSTM, a raw-input convolutional network, a moving-average network and two tree ensembles) was better than SFAN v3d on the pooled error on any Paderborn fold

| claim | against | printed | submitted form | new | same |
| --- | --- | --- | --- | --- | --- |
| where:better | class | none | none | none | yes |

## Comparisons against lsq (not printed in the table; used by the lsq tally)

| cell | new | submitted form | same |
| --- | --- | --- | --- |
| C \| measured \| GRU, fixed recipe \| rotor MSE \| against lsq | worse | worse | yes |
| C \| measured \| GRU, tuned on validation \| rotor MSE \| against lsq | worse | worse | yes |
| C \| measured \| LSTM, fixed recipe (width 71) \| rotor MSE \| against lsq | worse | worse | yes |
| C \| measured \| LSTM, tuned on validation (width 55) \| rotor MSE \| against lsq | worse | worse | yes |
| C \| measured \| raw-input TCN \| rotor MSE \| against lsq | worse | worse | yes |
| C \| measured \| GRU, fixed recipe \| worst case \| against lsq | tie | tie | yes |
| C \| measured \| GRU, tuned on validation \| worst case \| against lsq | tie | tie | yes |
| C \| measured \| LSTM, fixed recipe (width 71) \| worst case \| against lsq | worse | worse | yes |
| C \| measured \| LSTM, tuned on validation (width 55) \| worst case \| against lsq | worse | worse | yes |
| C \| measured \| raw-input TCN \| worst case \| against lsq | worse | worse | yes |
| A' \| measured \| GRU, fixed recipe \| rotor MSE \| against lsq | worse | worse | yes |
| A' \| measured \| GRU, tuned on validation \| rotor MSE \| against lsq | tie | tie | yes |
| A' \| measured \| LSTM, fixed recipe (width 71) \| rotor MSE \| against lsq | worse | worse | yes |
| A' \| measured \| LSTM, tuned on validation (width 55) \| rotor MSE \| against lsq | worse | worse | yes |
| A' \| measured \| raw-input TCN \| rotor MSE \| against lsq | worse | worse | yes |
| A' \| measured \| GRU, fixed recipe \| worst case \| against lsq | worse | worse | yes |
| A' \| measured \| GRU, tuned on validation \| worst case \| against lsq | tie | tie | yes |
| A' \| measured \| LSTM, fixed recipe (width 71) \| worst case \| against lsq | worse | worse | yes |
| A' \| measured \| LSTM, tuned on validation (width 55) \| worst case \| against lsq | tie | tie | yes |
| A' \| measured \| raw-input TCN \| worst case \| against lsq | worse | worse | yes |
| B' \| measured \| GRU, fixed recipe \| rotor MSE \| against lsq | worse | worse | yes |
| B' \| measured \| GRU, tuned on validation \| rotor MSE \| against lsq | worse | worse | yes |
| B' \| measured \| LSTM, fixed recipe (width 71) \| rotor MSE \| against lsq | worse | worse | yes |
| B' \| measured \| LSTM, tuned on validation (width 55) \| rotor MSE \| against lsq | worse | worse | yes |
| B' \| measured \| raw-input TCN \| rotor MSE \| against lsq | worse | worse | yes |
| B' \| measured \| GRU, fixed recipe \| worst case \| against lsq | worse | worse | yes |
| B' \| measured \| GRU, tuned on validation \| worst case \| against lsq | better | better | yes |
| B' \| measured \| LSTM, fixed recipe (width 71) \| worst case \| against lsq | tie | tie | yes |
| B' \| measured \| LSTM, tuned on validation (width 55) \| worst case \| against lsq | worse | worse | yes |
| B' \| measured \| raw-input TCN \| worst case \| against lsq | worse | worse | yes |

## Sources

- sfan_new: reports/step25_headline_tables.json: cells rules.<start>.pm_<mse\|linf>.<fold>, values.per_seed
- sfan_submitted: reports/step17_baselines.json: sfan.folds.<fold>.per_seed.<label>.test[*]
- baselines: reports/step17_baselines.json: classes.<class>.folds.<fold>.<row>.per_seed.test[*]
- verdict_function: thermal.eval.pilot.compare (the call of thermal.eval.baselines_collect._verdicts)
- submitted_cells: paper/symmetry/main.tex, tab:retrained (constants SUBMITTED_ROWS of this tool; the table is the same in the submission commit b8b5bc5)
- sentences: paper/symmetry/main.tex (lines found at run time; constants SENTENCES of this tool)

Not collected: the parameter rows (no SFAN per-seed value); the baseline values (unchanged, reproduced by the self-check); the nine cells of the tuned GRU's 15-cell tallies outside this table; the ratios quoted in the sentences.
