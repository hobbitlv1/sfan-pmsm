# Step 25: the residual analysis, submitted beside the headline form

Written by `scripts/25_headline_residuals.py compare`. Submitted: the values printed in `reports/step15_residuals.md` (sha256 9e13f14f8b21ace2b5eed62520f6c19304de993f4a555ed1f9b77bdae0e272c4), each verified on its line before the comparison. New: `reports/step25_headline_residuals.json` (sha256 6c39eefd78c461df2da8e308692feeec180938a34df2e92ac3eaf947633e5474), made on machine `AMD64` (Windows-10-10.0.26300-SP0), torch 2.10.0+cu128, 4 threads, commit 76b6c1264a9892a71b9852c685cf0325515d566c. Difference = new minus submitted. The submitted record was computed on the Mac (4 threads); a difference in the last printed digit can come from the machine and not from the model form. Submitted values are as printed in the report (rounded), so a difference within half a unit of the last digit is rounding.

## A. restart windows: the sentences

| item | unit | source | submitted | new | difference |
|---|---|---|---|---|---|
| restarts, class session_starts (n) | count | md line 62 | 66 | 66 | +0 |
| restarts, class mid_session (n) | count | md line 66 | 810 | 810 | +0 |
| restarts, class hot_coolant (n) | count | md line 58 | 103 | 103 | +0 |
| restarts, class warm (n) | count | md line 74 (pair table) | 634 | 634 | +0 |
| mid-session: lsq MAE minus free-run MAE, smallest of the four windows | K | md line 436 | 1.06 | 0.90 | -0.16 |
| mid-session: lsq MAE minus free-run MAE, largest of the four windows | K | md line 436 | 1.65 | 1.58 | -0.07 |
| mid-session, lsq, MAE in 0-1 min | K | md line 66 | 1.98 | 1.82 | -0.16 |
| mid-session, lsq, MAE in 1-5 min | K | md line 66 | 2.10 | 2.13 | +0.03 |
| mid-session, lsq, MAE in 5-20 min | K | md line 66 | 2.56 | 2.50 | -0.06 |
| mid-session, lsq, MAE in 20-30 min | K | md line 66 | 2.07 | 2.13 | +0.06 |
| mid-session, free, MAE in 0-1 min | K | md line 69 | 0.92 | 0.92 | +0.00 |
| mid-session, free, MAE in 1-5 min | K | md line 69 | 0.89 | 0.89 | +0.00 |
| mid-session, free, MAE in 5-20 min | K | md line 69 | 0.91 | 0.92 | +0.01 |
| mid-session, free, MAE in 20-30 min | K | md line 69 | 0.92 | 0.92 | +0.00 |
| mid-session, 5-20 min: signed part of the linear (spine) part | K | md line 84 | -1.45 | -1.63 | -0.18 |
| mid-session, 5-20 min: signed part of the correction | K | md line 84 | 2.87 | 2.81 | -0.06 |

## B. restart-window figure: median over restarts of the window maximum

| item | unit | source | submitted | new | difference |
|---|---|---|---|---|---|
| session_starts, lsq, 0-1 min | K | md line 62 | 1.10 | 1.13 | +0.03 |
| session_starts, lsq, 1-5 min | K | md line 62 | 1.51 | 1.63 | +0.12 |
| session_starts, lsq, 5-20 min | K | md line 62 | 2.03 | 2.09 | +0.06 |
| session_starts, lsq, 20-30 min | K | md line 62 | 1.72 | 1.66 | -0.06 |
| session_starts, cold, 0-1 min | K | md line 63 | 4.81 | 4.80 | -0.01 |
| session_starts, cold, 1-5 min | K | md line 63 | 4.11 | 4.03 | -0.08 |
| session_starts, cold, 5-20 min | K | md line 63 | 3.44 | 3.35 | -0.09 |
| session_starts, cold, 20-30 min | K | md line 63 | 2.44 | 2.40 | -0.04 |
| session_starts, run-steady, 0-1 min | K | md line 64 | 0.82 | 0.85 | +0.03 |
| session_starts, run-steady, 1-5 min | K | md line 64 | 1.43 | 1.39 | -0.04 |
| session_starts, run-steady, 5-20 min | K | md line 64 | 2.07 | 2.05 | -0.02 |
| session_starts, run-steady, 20-30 min | K | md line 64 | 1.82 | 1.90 | +0.08 |
| session_starts, free, 0-1 min | K | md line 65 | 1.10 | 1.13 | +0.03 |
| session_starts, free, 1-5 min | K | md line 65 | 1.51 | 1.63 | +0.12 |
| session_starts, free, 5-20 min | K | md line 65 | 2.03 | 2.09 | +0.06 |
| session_starts, free, 20-30 min | K | md line 65 | 1.72 | 1.66 | -0.06 |
| mid_session, lsq, 0-1 min | K | md line 66 | 2.51 | 2.28 | -0.23 |
| mid_session, lsq, 1-5 min | K | md line 66 | 3.19 | 3.02 | -0.17 |
| mid_session, lsq, 5-20 min | K | md line 66 | 3.50 | 3.35 | -0.15 |
| mid_session, lsq, 20-30 min | K | md line 66 | 2.72 | 2.76 | +0.04 |
| mid_session, cold, 0-1 min | K | md line 67 | 21.85 | 21.88 | +0.03 |
| mid_session, cold, 1-5 min | K | md line 67 | 20.73 | 20.69 | -0.04 |
| mid_session, cold, 5-20 min | K | md line 67 | 14.90 | 14.91 | +0.01 |
| mid_session, cold, 20-30 min | K | md line 67 | 5.63 | 5.67 | +0.04 |
| mid_session, run-steady, 0-1 min | K | md line 68 | 0.68 | 0.70 | +0.02 |
| mid_session, run-steady, 1-5 min | K | md line 68 | 1.61 | 1.63 | +0.02 |
| mid_session, run-steady, 5-20 min | K | md line 68 | 2.70 | 2.71 | +0.01 |
| mid_session, run-steady, 20-30 min | K | md line 68 | 2.34 | 2.32 | -0.02 |
| mid_session, free, 0-1 min | K | md line 69 | 1.06 | 1.07 | +0.01 |
| mid_session, free, 1-5 min | K | md line 69 | 1.28 | 1.29 | +0.01 |
| mid_session, free, 5-20 min | K | md line 69 | 1.93 | 1.92 | -0.01 |
| mid_session, free, 20-30 min | K | md line 69 | 1.78 | 1.75 | -0.03 |
| warm, lsq, 0-1 min | K | not in the report | n/a | 2.36 | n/a |
| warm, lsq, 1-5 min | K | not in the report | n/a | 3.07 | n/a |
| warm, lsq, 5-20 min | K | not in the report | n/a | 3.37 | n/a |
| warm, lsq, 20-30 min | K | not in the report | n/a | 2.78 | n/a |
| warm, cold, 0-1 min | K | not in the report | n/a | 27.06 | n/a |
| warm, cold, 1-5 min | K | not in the report | n/a | 25.48 | n/a |
| warm, cold, 5-20 min | K | not in the report | n/a | 18.70 | n/a |
| warm, cold, 20-30 min | K | not in the report | n/a | 6.65 | n/a |
| warm, run-steady, 0-1 min | K | not in the report | n/a | 0.65 | n/a |
| warm, run-steady, 1-5 min | K | not in the report | n/a | 1.57 | n/a |
| warm, run-steady, 5-20 min | K | not in the report | n/a | 2.53 | n/a |
| warm, run-steady, 20-30 min | K | not in the report | n/a | 2.16 | n/a |
| warm, free, 0-1 min | K | not in the report | n/a | 1.05 | n/a |
| warm, free, 1-5 min | K | not in the report | n/a | 1.28 | n/a |
| warm, free, 5-20 min | K | not in the report | n/a | 1.92 | n/a |
| warm, free, 20-30 min | K | not in the report | n/a | 1.74 | n/a |
| hot_coolant, lsq, 0-1 min | K | md line 58 | 2.00 | 2.09 | +0.09 |
| hot_coolant, lsq, 1-5 min | K | md line 58 | 2.81 | 2.77 | -0.04 |
| hot_coolant, lsq, 5-20 min | K | md line 58 | 3.62 | 3.61 | -0.01 |
| hot_coolant, lsq, 20-30 min | K | md line 58 | 2.86 | 2.87 | +0.01 |
| hot_coolant, cold, 0-1 min | K | md line 59 | 6.78 | 7.06 | +0.28 |
| hot_coolant, cold, 1-5 min | K | md line 59 | 6.28 | 6.43 | +0.15 |
| hot_coolant, cold, 5-20 min | K | md line 59 | 4.48 | 4.59 | +0.11 |
| hot_coolant, cold, 20-30 min | K | md line 59 | 3.53 | 3.58 | +0.05 |
| hot_coolant, run-steady, 0-1 min | K | md line 60 | 0.89 | 0.96 | +0.07 |
| hot_coolant, run-steady, 1-5 min | K | md line 60 | 1.93 | 1.95 | +0.02 |
| hot_coolant, run-steady, 5-20 min | K | md line 60 | 3.27 | 3.51 | +0.24 |
| hot_coolant, run-steady, 20-30 min | K | md line 60 | 2.92 | 3.00 | +0.08 |
| hot_coolant, free, 0-1 min | K | md line 61 | 1.20 | 1.18 | -0.02 |
| hot_coolant, free, 1-5 min | K | md line 61 | 1.36 | 1.31 | -0.05 |
| hot_coolant, free, 5-20 min | K | md line 61 | 1.44 | 1.63 | +0.19 |
| hot_coolant, free, 20-30 min | K | md line 61 | 1.56 | 1.63 | +0.07 |

## C. residual analysis (fold models, non-test pool)

| item | unit | source | submitted | new | difference |
|---|---|---|---|---|---|
| fold-C models, lsq, rotor MAE of the full model | K | md line 106 | 0.64 | 0.65 | +0.01 |
| fold-C models, lsq, rotor MAE of the linear Foster part | K | md line 106 | 2.60 | 2.88 | +0.28 |
| fold-C models, worst sample per session: correction kept the sign | count | md line 127 | 133 | 127 | -6 |
| fold-C models, worst samples (session x seed) | count | md line 127 | 174 | 174 | +0 |
| C s0: samples with |g| > 0.95, pole 6 | % | md line 210 | 31.8 | 31.8 | +0.0 |
| C s0: samples with |g| > 0.95, pole 7 | % | md line 210 | 12.5 | 11.9 | -0.6 |
| C s1: samples with |g| > 0.95, pole 6 | % | md line 211 | 31.7 | 32.0 | +0.3 |
| C s1: samples with |g| > 0.95, pole 7 | % | md line 211 | 19.0 | 18.7 | -0.3 |
| C s2: samples with |g| > 0.95, pole 6 | % | md line 212 | 30.8 | 31.1 | +0.3 |
| C s2: samples with |g| > 0.95, pole 7 | % | md line 212 | 25.0 | 24.7 | -0.3 |
| A_prime s0: samples with |g| > 0.95, pole 6 | % | md line 213 | 31.3 | 31.9 | +0.6 |
| A_prime s0: samples with |g| > 0.95, pole 7 | % | md line 213 | 14.3 | 13.6 | -0.7 |
| A_prime s1: samples with |g| > 0.95, pole 6 | % | md line 214 | 30.9 | 31.6 | +0.7 |
| A_prime s1: samples with |g| > 0.95, pole 7 | % | md line 214 | 18.0 | 18.2 | +0.2 |
| A_prime s2: samples with |g| > 0.95, pole 6 | % | md line 215 | 31.0 | 31.1 | +0.1 |
| A_prime s2: samples with |g| > 0.95, pole 7 | % | md line 215 | 17.8 | 18.2 | +0.4 |
| B_prime s0: samples with |g| > 0.95, pole 6 | % | md line 216 | 27.6 | 27.7 | +0.1 |
| B_prime s0: samples with |g| > 0.95, pole 7 | % | md line 216 | 19.2 | 18.2 | -1.0 |
| B_prime s1: samples with |g| > 0.95, pole 6 | % | md line 217 | 24.9 | 25.1 | +0.2 |
| B_prime s1: samples with |g| > 0.95, pole 7 | % | md line 217 | 12.7 | 12.2 | -0.5 |
| B_prime s2: samples with |g| > 0.95, pole 6 | % | md line 218 | 21.6 | 21.0 | -0.6 |
| B_prime s2: samples with |g| > 0.95, pole 7 | % | md line 218 | 26.4 | 26.0 | -0.4 |
| pole 1, min over the nine models of the share with |g| > 0.95 | % | from md lines 210-218 | 0.0 | 0.0 | +0.0 |
| pole 1, max over the nine models of the share with |g| > 0.95 | % | from md lines 210-218 | 100.0 | 100.0 | +0.0 |
| pole 2, min over the nine models of the share with |g| > 0.95 | % | from md lines 210-218 | 0.0 | 0.0 | +0.0 |
| pole 2, max over the nine models of the share with |g| > 0.95 | % | from md lines 210-218 | 67.8 | 56.8 | -11.0 |
| pole 3, min over the nine models of the share with |g| > 0.95 | % | from md lines 210-218 | 0.0 | 0.0 | +0.0 |
| pole 3, max over the nine models of the share with |g| > 0.95 | % | from md lines 210-218 | 0.0 | 0.0 | +0.0 |
| pole 4, min over the nine models of the share with |g| > 0.95 | % | from md lines 210-218 | 0.0 | 0.0 | +0.0 |
| pole 4, max over the nine models of the share with |g| > 0.95 | % | from md lines 210-218 | 0.0 | 0.0 | +0.0 |
| pole 5, min over the nine models of the share with |g| > 0.95 | % | from md lines 210-218 | 0.0 | 0.0 | +0.0 |
| pole 5, max over the nine models of the share with |g| > 0.95 | % | from md lines 210-218 | 4.5 | 7.0 | +2.5 |
| pole 6, min over the nine models of the share with |g| > 0.95 | % | from md lines 210-218 | 21.6 | 21.0 | -0.6 |
| pole 6, max over the nine models of the share with |g| > 0.95 | % | from md lines 210-218 | 31.8 | 32.0 | +0.2 |
| pole 7, min over the nine models of the share with |g| > 0.95 | % | from md lines 210-218 | 12.5 | 11.9 | -0.6 |
| pole 7, max over the nine models of the share with |g| > 0.95 | % | from md lines 210-218 | 26.4 | 26.0 | -0.4 |
| pole 8, min over the nine models of the share with |g| > 0.95 | % | from md lines 210-218 | 0.0 | 0.0 | +0.0 |
| pole 8, max over the nine models of the share with |g| > 0.95 | % | from md lines 210-218 | 0.0 | 0.0 | +0.0 |
| pole 6, share with |g| > 0.95 over the nine models, lowest | % | md line 231 | 21.6 | 21.0 | -0.6 |
| pole 6, share with |g| > 0.95 over the nine models, highest | % | md line 231 | 31.8 | 32.0 | +0.2 |
| pole 7, share with |g| > 0.95 over the nine models, lowest | % | md line 231 | 12.5 | 11.9 | -0.6 |
| pole 7, share with |g| > 0.95 over the nine models, highest | % | md line 231 | 26.4 | 26.0 | -0.4 |
| poles 6-7, share with |g| > 0.95, lowest over the nine models | % | md line 451 | 12.5 | 11.9 | -0.6 |
| poles 6-7, share with |g| > 0.95, highest over the nine models | % | md line 451 | 31.8 | 32.0 | +0.2 |
| C models: per-session offset share of the pm MSE after the burn-in, lsq (seed mean) | fraction | md line 279 | 0.34 | 0.35 | +0.01 |
| C models: the same under cold (seed mean) | fraction | md line 279 | 0.43 | 0.43 | +0.00 |
| A_prime models: per-session offset share of the pm MSE after the burn-in, lsq (seed mean) | fraction | md line 280 | 0.33 | 0.33 | +0.00 |
| A_prime models: the same under cold (seed mean) | fraction | md line 280 | 0.39 | 0.39 | +0.00 |
| B_prime models: per-session offset share of the pm MSE after the burn-in, lsq (seed mean) | fraction | md line 281 | 0.31 | 0.30 | -0.01 |
| B_prime models: the same under cold (seed mean) | fraction | md line 281 | 0.40 | 0.40 | +0.00 |
| offset share over the three folds, lsq, low | % | md line 292 | 31 | 30 | -1 |
| offset share over the three folds, lsq, high | % | md line 292 | 34 | 35 | +1 |
| offset share over the three folds, cold, low | % | md line 292 | 39 | 39 | +0 |
| offset share over the three folds, cold, high | % | md line 292 | 43 | 43 | +0 |

## D. residue statistics (parameters)

| item | unit | source | submitted | new | difference |
|---|---|---|---|---|---|
| models with the copper-to-rotor residues negative on the four fastest poles | count | md line 221 | 9 | 0 | -9 |
| models | count | md line 221 | 9 | 9 | +0 |
| models with any negative copper-to-rotor residue | count | not in the report | n/a | 0 | n/a |
| copper step response of the rotor, minimum, least deep of the nine | K | md line 222 | -3.4 | 0.0 | +3.4 |
| copper step response of the rotor, minimum, deepest of the nine | K | md line 222 | -7.4 | 0.0 | +7.4 |
| C s0: copper step response of the rotor, minimum | K | md line 183 | -3.68 | 0.01 | +3.69 |
| C s1: copper step response of the rotor, minimum | K | md line 184 | -5.22 | 0.01 | +5.23 |
| C s2: copper step response of the rotor, minimum | K | md line 185 | -3.40 | 0.01 | +3.41 |
| A_prime s0: copper step response of the rotor, minimum | K | md line 186 | -3.72 | 0.01 | +3.73 |
| A_prime s1: copper step response of the rotor, minimum | K | md line 187 | -6.17 | 0.01 | +6.18 |
| A_prime s2: copper step response of the rotor, minimum | K | md line 188 | -3.76 | 0.01 | +3.77 |
| B_prime s0: copper step response of the rotor, minimum | K | md line 189 | -4.24 | 0.01 | +4.25 |
| B_prime s1: copper step response of the rotor, minimum | K | md line 190 | -7.38 | 0.01 | +7.39 |
| B_prime s2: copper step response of the rotor, minimum | K | md line 191 | -4.33 | 0.01 | +4.34 |
