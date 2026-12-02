# Step 18 test read (once)

Fold paper, test cycles 32 + 34 concatenated, seeds 0–2 (mean ± sd, ddof 0). Verdicts: §34 larger-sd rule against the SFAN base and the §37.5 GRU rows (oracle rows against the arm's lsq rows, cold against cold); the step-12 §0.3 rule (beyond our seed sd) against the published numbers. The test cycles were not blind for this step (disclosure): every number below carries fold C's status.

## v3d-rwth-S1S3 (class S, base v3d-rwth-S1)

| row | init | MAE [K] | RMSE [K] | L∞ [K] | MSE [K²] | bias 32 / 34 [K] | stator MAE [K] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v3d-rwth-S1S3 | lsq | 0.61 ± 0.03 | 0.74 ± 0.03 | 2.58 ± 0.01 | 0.55 ± 0.05 | +0.00 / +0.31 | 1.68 ± 0.05 |
| v3d-rwth-S1 | lsq | 1.47 ± 0.33 | 1.61 ± 0.32 | 3.46 ± 0.51 | 2.68 ± 1.09 | +1.47 / +1.33 | 1.87 ± 0.46 |
| v3d-rwth-S1S3 | cold | 0.64 ± 0.03 | 0.78 ± 0.02 | 3.42 ± 0.04 | 0.60 ± 0.04 | +0.01 / +0.39 | 1.73 ± 0.07 |
| v3d-rwth-S1 | cold | 1.81 ± 0.23 | 1.91 ± 0.23 | 3.84 ± 0.27 | 3.70 ± 0.90 | +1.79 / +1.84 | 2.03 ± 0.42 |
| GRU ref (rwthS1, §37.5) | oracle | 0.83 ± 0.14 | 0.96 ± 0.17 | 2.82 ± 0.62 | 0.94 ± 0.34 | – | 0.68 ± 0.16 |
| GRU hpobest (rwthS1, §37.5) | oracle | 0.78 ± 0.04 | 0.91 ± 0.07 | 2.72 ± 0.53 | 0.84 ± 0.13 | – | 0.50 ± 0.11 |
| GRU ref (rwthS1, §37.5) | cold | 0.57 ± 0.12 | 0.73 ± 0.10 | 7.28 ± 2.01 | 0.55 ± 0.15 | – | 0.43 ± 0.30 |
| GRU hpobest (rwthS1, §37.5) | cold | 0.53 ± 0.13 | 0.68 ± 0.14 | 6.53 ± 1.96 | 0.49 ± 0.18 | – | 0.15 ± 0.04 |

- **lsq vs the SFAN base v3d-rwth-S1:** mae better (-0.86; thr 0.33), rmse better (-0.87; thr 0.32), linf better (-0.88; thr 0.51), mse better (-2.13; thr 1.09), stator_mae indistinguishable (-0.19; thr 0.46)
- **lsq vs GRU ref (oracle start):** mae better (-0.22; thr 0.14), rmse better (-0.22; thr 0.17), linf indistinguishable (-0.24; thr 0.62), mse better (-0.39; thr 0.34)
- **lsq vs GRU hpobest (oracle start):** mae better (-0.17; thr 0.04), rmse better (-0.17; thr 0.07), linf indistinguishable (-0.14; thr 0.53), mse better (-0.29; thr 0.13)
- **lsq vs TNN-VN mean (step-12 §0.3 rule):** mae better, rmse better, linf better
- **lsq vs grey-box LPTN (step-12 §0.3 rule):** mae better, rmse better, linf better
- **cold vs the SFAN base v3d-rwth-S1:** mae better (-1.18; thr 0.23), rmse better (-1.13; thr 0.23), linf better (-0.43; thr 0.27), mse better (-3.10; thr 0.90), stator_mae indistinguishable (-0.30; thr 0.42)
- **cold vs GRU ref (cold):** mae indistinguishable (+0.06; thr 0.12), rmse indistinguishable (+0.04; thr 0.10), linf better (-3.86; thr 2.01), mse indistinguishable (+0.06; thr 0.15)
- **cold vs GRU hpobest (cold):** mae indistinguishable (+0.10; thr 0.13), rmse indistinguishable (+0.09; thr 0.14), linf better (-3.11; thr 1.96), mse indistinguishable (+0.12; thr 0.18)

