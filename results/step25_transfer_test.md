# Step 25: the test read of the headline-form twins (once)

Read once on host `windows-pc`, by `scripts/25_transfer_reads.py test`; the marker `reports/step25_transfer_test.read.json` was written before the first prediction file was opened. Twin runs `reports/runs/step25_transfer_rpos`. RWTH fold `paper` (test cycles 32 + 34), HUST fold `released` (test sessions 6 + 15); seeds 0-2, mean +- sd (ddof 0). The rows of the twins of v3d-rwth-A, v3d-rwth-S1, v3d-hust4 and v3d-hust10 by the functions of the step-12 collector, every start; verdicts against the published numbers by the rule of section 33 (lsq is the comparable start). The shipped third-order network is the stored row of step 12.

## The step-12 rows of the twins

### RWTH, fold `paper` (test 32 + 34 concatenated, rotor) - section 0.3 comparison

| model | init | seeds | MAE [K] | RMSE [K] | Linf [K] | MAE 32 / 34 | Linf 32 / 34 | bias 32 / 34 [K] | robust Linf >20 min | pooled MSE [K^2] | stator MAE / Linf |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TNN-VN (Ramones 2025, Table 5, mean +- std of 5 runs) | measured (presumed) | 5 | 1.56 +- 0.71 | 1.89 +- 0.81 | 6.18 +- 1.78 | - | - | - | - | - | - |
| TNN-VN best run (selected on the validation cycles) | measured (presumed) | 5 | 0.76 | 0.87 | 3.75 | - | - | - | - | - | - |
| grey-box LPTN (Ramones 2025, Table 5) | measured (presumed) | 5 | 1.22 | 1.48 | 5.05 | - | - | - | - | - | - |
| SFAN v3d-rpos-rwth-A | lsq t=0 | 0,1,2 | 1.55 +- 0.19 | 1.66 +- 0.14 | 3.49 +- 0.09 | 1.50 +- 0.25 / 1.67 +- 0.06 | 3.20 +- 0.08 / 3.49 +- 0.09 | 1.46 +- 0.27 / 1.64 +- 0.06 | 3.04 +- 0.18 | 2.79 +- 0.46 | 1.98 +- 0.20 / 5.13 +- 0.61 |
| SFAN v3d-rpos-rwth-A | cold | 0,1,2 | 1.86 +- 0.03 | 1.97 +- 0.03 | 4.77 +- 0.17 | 1.71 +- 0.07 / 2.25 +- 0.08 | 3.36 +- 0.10 / 4.77 +- 0.17 | 1.68 +- 0.08 / 2.25 +- 0.08 | 3.37 +- 0.21 | 3.89 +- 0.10 | 2.16 +- 0.10 / 6.22 +- 0.66 |
| SFAN v3d-rpos-rwth-A | rotor rule | 0,1,2 | 1.70 +- 0.03 | 1.78 +- 0.04 | 3.49 +- 0.09 | 1.74 +- 0.07 / 1.60 +- 0.09 | 3.38 +- 0.11 / 3.41 +- 0.13 | 1.72 +- 0.08 / 1.57 +- 0.09 | 3.10 +- 0.18 | 3.18 +- 0.13 | 2.02 +- 0.11 / 5.15 +- 0.53 |
| SFAN v3d-rpos-rwth-S1 | lsq t=0 | 0,1,2 | 1.47 +- 0.32 | 1.61 +- 0.31 | 3.45 +- 0.49 | 1.50 +- 0.38 / 1.38 +- 0.17 | 3.45 +- 0.49 / 3.01 +- 0.19 | 1.47 +- 0.38 / 1.33 +- 0.17 | 3.27 +- 0.47 | 2.67 +- 1.05 | 1.87 +- 0.46 / 4.36 +- 0.67 |
| SFAN v3d-rpos-rwth-S1 | cold | 0,1,2 | 1.81 +- 0.23 | 1.91 +- 0.22 | 3.85 +- 0.25 | 1.80 +- 0.25 / 1.84 +- 0.17 | 3.61 +- 0.37 / 3.68 +- 0.14 | 1.79 +- 0.25 / 1.83 +- 0.17 | 3.41 +- 0.36 | 3.70 +- 0.86 | 2.03 +- 0.42 / 4.98 +- 0.68 |
| SFAN v3d-rpos-rwth-S1 | rotor rule | 0,1,2 | 1.68 +- 0.23 | 1.79 +- 0.23 | 3.63 +- 0.37 | 1.83 +- 0.25 / 1.29 +- 0.17 | 3.63 +- 0.37 / 2.92 +- 0.20 | 1.82 +- 0.25 / 1.24 +- 0.18 | 3.40 +- 0.38 | 3.25 +- 0.84 | 1.90 +- 0.40 / 4.42 +- 0.59 |

### HUST, fold `released` (test 6 + 15 concatenated) - section 0.3 comparison

| model | init | seeds | rotor MSE / Linf | active winding MSE / Linf | stator MSE / Linf | node-mean MSE / max Linf (nodes) | rotor robust Linf >20 min |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LPTN-informed LSTM (Liu 2024, Table V / Fig. 10) | measured (oracle LPTN) | - | 4.04 / 4.70 | 2.47 / 4.00 | 1.02 / 3.00 | 2.04 / 4.70 (10) | - |
| third-order LPTN (Liu 2024, Table V) | measured (oracle LPTN) | - | - | - | - | 10.60 / 8.79 (10) | - |
| SFAN v3d-rpos-hust10 | lsq t=0 | 0,1,2 | 11.68 +- 3.47 / 6.46 +- 0.78 | 0.83 +- 0.21 / 2.98 +- 0.41 | 0.61 +- 0.19 / 3.06 +- 0.32 | 1.92 +- 0.29 / 6.46 +- 0.78 (10) | 5.39 +- 0.61 |
| SFAN v3d-rpos-hust10 | cold | 0,1,2 | 7.73 +- 1.39 / 5.52 +- 0.39 | 1.46 +- 0.19 / 4.71 +- 0.27 | 0.92 +- 0.14 / 3.61 +- 0.09 | 2.00 +- 0.14 / 5.79 +- 0.13 (10) | 5.15 +- 0.78 |
| SFAN v3d-rpos-hust10 | rotor rule | 0,1,2 | 7.11 +- 1.61 / 5.17 +- 0.55 | 0.85 +- 0.19 / 3.20 +- 0.26 | 0.51 +- 0.13 / 3.16 +- 0.16 | 1.42 +- 0.22 / 5.17 +- 0.55 (10) | 4.93 +- 0.75 |
| SFAN v3d-rpos-hust4 | lsq t=0 | 0,1,2 | 2.44 +- 0.24 / 3.84 +- 0.15 | 1.25 +- 0.10 / 3.54 +- 0.11 | - | 1.50 +- 0.04 / 4.05 +- 0.16 (4) | 3.19 +- 0.07 |
| SFAN v3d-rpos-hust4 | cold | 0,1,2 | 4.30 +- 0.33 / 4.91 +- 0.12 | 1.60 +- 0.05 / 4.42 +- 0.02 | - | 2.25 +- 0.06 / 5.63 +- 0.00 (4) | 3.85 +- 0.04 |
| SFAN v3d-rpos-hust4 | rotor rule | 0,1,2 | 3.36 +- 0.38 / 3.99 +- 0.21 | 0.96 +- 0.03 / 2.95 +- 0.07 | - | 1.58 +- 0.11 / 3.99 +- 0.21 (4) | 3.71 +- 0.08 |

### RWTH `paper`: section 0.3 decision rule (rotor over 32 + 34; our 3-seed mean vs published; better / worse only if the difference exceeds our seed std)

| SFAN | init | MAE | RMSE | Linf | vs TNN-VN mean (1.56 / 1.89 / 6.18) | vs grey-box LPTN (1.22 / 1.48 / 5.05) | vs TNN-VN best run (0.76 / 0.87 / 3.75; info only) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v3d-rpos-rwth-A | oracle | 1.55 +- 0.19 | 1.66 +- 0.14 | 3.49 +- 0.09 | indistinguishable / better / better | worse / worse / better | worse / worse / better |
| v3d-rpos-rwth-A | cold | 1.86 +- 0.03 | 1.97 +- 0.03 | 4.77 +- 0.17 | worse / worse / better | worse / worse / better | worse / worse / worse |
| v3d-rpos-rwth-A | oracle-pm | 1.70 +- 0.03 | 1.78 +- 0.04 | 3.49 +- 0.09 | worse / better / better | worse / worse / better | worse / worse / better |
| v3d-rpos-rwth-S1 | oracle | 1.47 +- 0.32 | 1.61 +- 0.31 | 3.45 +- 0.49 | indistinguishable / indistinguishable / better | indistinguishable / indistinguishable / better | worse / worse / indistinguishable |
| v3d-rpos-rwth-S1 | cold | 1.81 +- 0.23 | 1.91 +- 0.22 | 3.85 +- 0.25 | worse / indistinguishable / better | worse / worse / better | worse / worse / indistinguishable |
| v3d-rpos-rwth-S1 | oracle-pm | 1.68 +- 0.23 | 1.79 +- 0.23 | 3.63 +- 0.37 | indistinguishable / indistinguishable / better | worse / worse / better | worse / worse / indistinguishable |

### HUST `released`: section 0.3 decision rule (6 + 15 concatenated; our 3-seed mean vs the reference; better / worse only if the difference exceeds our seed std)

| SFAN | init | vs paper LSTM: rotor MSE / Linf | winding MSE / Linf | stator MSE / Linf | node-mean MSE / max Linf (10 nodes) | vs shipped LPTN: rotor MSE / Linf | winding MSE / Linf | stator MSE / Linf |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v3d-rpos-hust10 | oracle | worse / worse | better / better | better / indistinguishable | indistinguishable / worse | worse / better | better / better | better / better |
| v3d-rpos-hust10 | cold | worse / worse | better / worse | indistinguishable / worse | indistinguishable / worse | worse / better | better / better | better / better |
| v3d-rpos-hust10 | oracle-pm | worse / indistinguishable | better / better | better / worse | better / indistinguishable | indistinguishable / better | better / better | better / better |
| v3d-rpos-hust4 | oracle | better / better | better / better | - / - | - (4 nodes) | better / better | better / better | - / - |
| v3d-rpos-hust4 | cold | indistinguishable / worse | better / worse | - / - | - (4 nodes) | better / better | better / better | - / - |
| v3d-rpos-hust4 | oracle-pm | better / better | better / better | - / - | - (4 nodes) | better / better | better / better | - / - |


Shipped third-order network on 6 + 15 (stored row of step 12, not re-read): rotor MSE 5.95 K^2, L-inf 7.32 K.

## The ten-output sentence

- v3d-rpos-hust10 (lsq): node-mean MSE 1.92 +- 0.29 K^2 against 2.04 (published LSTM): **indistinguishable**; rotor MSE 11.68 +- 3.47 K^2 against 4.04: **worse**.

## The arm selected by the dev read

## Step 18 test read (once)

Fold paper, test cycles 32 + 34 concatenated, seeds 0-2 (mean +- sd, ddof 0). Verdicts: section 34 larger-sd rule against the SFAN base and the section 37.5 GRU rows (oracle rows against the arm's lsq rows, cold against cold); the step-12 section 0.3 rule (beyond our seed sd) against the published numbers. The test cycles were not blind for this step (disclosure): every number below carries fold C's status.

### v3d-rpos-rwth-S1S3 (class S, base v3d-rpos-rwth-S1)

| row | init | MAE [K] | RMSE [K] | Linf [K] | MSE [K^2] | bias 32 / 34 [K] | stator MAE [K] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v3d-rpos-rwth-S1S3 | lsq | 0.61 +- 0.03 | 0.73 +- 0.03 | 2.56 +- 0.03 | 0.54 +- 0.05 | -0.00 / +0.31 | 1.67 +- 0.05 |
| v3d-rpos-rwth-S1 | lsq | 1.47 +- 0.32 | 1.61 +- 0.31 | 3.45 +- 0.49 | 2.67 +- 1.05 | +1.47 / +1.33 | 1.87 +- 0.46 |
| v3d-rpos-rwth-S1S3 | cold | 0.63 +- 0.02 | 0.77 +- 0.03 | 3.42 +- 0.04 | 0.60 +- 0.04 | +0.01 / +0.39 | 1.73 +- 0.08 |
| v3d-rpos-rwth-S1 | cold | 1.81 +- 0.23 | 1.91 +- 0.22 | 3.85 +- 0.25 | 3.70 +- 0.86 | +1.79 / +1.83 | 2.03 +- 0.42 |
| GRU ref (rwthS1, section 37.5) | oracle | 0.83 +- 0.14 | 0.96 +- 0.17 | 2.82 +- 0.62 | 0.94 +- 0.34 | - | 0.68 +- 0.16 |
| GRU hpobest (rwthS1, section 37.5) | oracle | 0.78 +- 0.04 | 0.91 +- 0.07 | 2.72 +- 0.53 | 0.84 +- 0.13 | - | 0.50 +- 0.11 |
| GRU ref (rwthS1, section 37.5) | cold | 0.57 +- 0.12 | 0.73 +- 0.10 | 7.28 +- 2.01 | 0.55 +- 0.15 | - | 0.43 +- 0.30 |
| GRU hpobest (rwthS1, section 37.5) | cold | 0.53 +- 0.13 | 0.68 +- 0.14 | 6.53 +- 1.96 | 0.49 +- 0.18 | - | 0.15 +- 0.04 |

- **lsq vs the SFAN base v3d-rpos-rwth-S1:** mae better (-0.86; thr 0.32), rmse better (-0.87; thr 0.31), linf better (-0.88; thr 0.49), mse better (-2.13; thr 1.05), stator_mae indistinguishable (-0.20; thr 0.46)
- **lsq vs GRU ref (oracle start):** mae better (-0.23; thr 0.14), rmse better (-0.22; thr 0.17), linf indistinguishable (-0.26; thr 0.62), mse better (-0.40; thr 0.34)
- **lsq vs GRU hpobest (oracle start):** mae better (-0.17; thr 0.04), rmse better (-0.18; thr 0.07), linf indistinguishable (-0.16; thr 0.53), mse better (-0.29; thr 0.13)
- **lsq vs TNN-VN mean (step-12 section 0.3 rule):** mae better, rmse better, linf better
- **lsq vs grey-box LPTN (step-12 section 0.3 rule):** mae better, rmse better, linf better
- **cold vs the SFAN base v3d-rpos-rwth-S1:** mae better (-1.18; thr 0.23), rmse better (-1.14; thr 0.22), linf better (-0.43; thr 0.25), mse better (-3.10; thr 0.86), stator_mae indistinguishable (-0.31; thr 0.42)
- **cold vs GRU ref (cold):** mae indistinguishable (+0.06; thr 0.12), rmse indistinguishable (+0.04; thr 0.10), linf better (-3.86; thr 2.01), mse indistinguishable (+0.05; thr 0.15)
- **cold vs GRU hpobest (cold):** mae indistinguishable (+0.10; thr 0.13), rmse indistinguishable (+0.09; thr 0.14), linf better (-3.11; thr 1.96), mse indistinguishable (+0.11; thr 0.18)
