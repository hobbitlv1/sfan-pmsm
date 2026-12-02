# Step 24 test reads (each test set once)

Status of every number: test set visible during design. Note on Q: the cross-validation numbers of the filter are out of fold for the network parameters and in sample for Q, for the model order and for the variant.

## RWTH, cycles 32 and 34, fold paper, seeds 0-2 (test set visible during design)

Selected configuration rw2-K1; Q [2.946868306054363e-07, 0.00015309801031414524]. SFAN sensor row (named by the comparator file): v3d-rpos-rwth-S1S3; sensor-free row: v3d-rpos-rwth-A.

| row | MAE [K] | RMSE [K] | worst [K] | bias 32 / 34 [K] |
| --- | --- | --- | --- | --- |
| open/rw2/measured | 5.86 +- 0.07 | 6.21 +- 0.07 | 9.37 +- 0.01 | +6.28 / +4.80 |
| open/rw2/zero | 5.89 +- 0.07 | 6.22 +- 0.07 | 9.42 +- 0.01 | +6.25 / +5.00 |
| rw2-K1/F/measured | 2.44 +- 0.02 | 2.70 +- 0.03 | 5.55 +- 0.04 | +2.48 / +1.24 |
| rw2-K1/F/zero | 2.57 +- 0.02 | 3.04 +- 0.08 | 17.77 +- 1.83 | +2.36 / +0.75 |
| rw2-K1/P/measured | 2.45 +- 0.02 | 2.70 +- 0.03 | 5.56 +- 0.04 | +2.48 / +1.24 |
| rw2-K1/P/zero | 2.57 +- 0.02 | 3.04 +- 0.08 | 17.56 +- 1.81 | +2.37 / +0.77 |
| rw2-K3/F/measured | 1.27 +- 0.07 | 1.60 +- 0.05 | 5.36 +- 0.04 | +0.92 / -0.14 |
| rw2-K3/F/zero | 1.27 +- 0.07 | 1.60 +- 0.05 | 5.37 +- 0.04 | +0.92 / -0.08 |
| rw2-K3/P/measured | 1.27 +- 0.07 | 1.60 +- 0.05 | 5.37 +- 0.04 | +0.92 / -0.14 |
| rw2-K3/P/zero | 1.27 +- 0.07 | 1.60 +- 0.05 | 5.37 +- 0.04 | +0.92 / -0.08 |

- sensor/measured, rw2-K1/F/measured against v3d-rpos-rwth-S1S3 (lsq) (test set visible during design): mae worse, rmse worse, linf worse
- sensor-free/measured, open/rw2/measured against v3d-rpos-rwth-A (lsq) (test set visible during design): mae worse, rmse worse, linf worse
- sensor/zero, rw2-K1/F/zero against v3d-rpos-rwth-S1S3 (cold) (test set visible during design): mae worse, rmse worse, linf worse
- sensor-free/zero, open/rw2/zero against v3d-rpos-rwth-A (cold) (test set visible during design): mae worse, rmse worse, linf worse
- extended-filter row: rw2-K3; Q [0.003887996248347149, 2.69756956643408, 6.940749829583864e-05]
- extended-filter row sensor/measured, rw2-K3/F/measured against v3d-rpos-rwth-S1S3 (lsq) (test set visible during design): mae worse, rmse worse, linf worse
- extended-filter row sensor/zero, rw2-K3/F/zero against v3d-rpos-rwth-S1S3 (cold) (test set visible during design): mae worse, rmse worse, linf worse

## Paderborn, test sessions of C, A' and B', seeds 0-2 (test set visible during design)

### C [16, 20, 48, 53, 60]

| start | rotor MSE [K^2] | rotor worst [K] | 4-target MSE | 4-target worst |
| --- | --- | --- | --- | --- |
| measured | 14.663 +- 0.834 | 13.02 +- 0.56 | 5.310 +- 0.268 | 13.02 +- 0.56 |
| zero | 22.747 +- 1.074 | 29.21 +- 0.02 | 7.554 +- 0.316 | 29.21 +- 0.02 |
- measured start against SFAN v3d f0-rest (lsq beside, no verdict) (test set visible during design): pooled_mse worse, linf_max worse
- zero start against SFAN v3d cold (test set visible during design): pooled_mse worse, linf_max better

### A_prime [60, 62, 74]

| start | rotor MSE [K^2] | rotor worst [K] | 4-target MSE | 4-target worst |
| --- | --- | --- | --- | --- |
| measured | 19.905 +- 1.315 | 9.26 +- 0.31 | 6.845 +- 0.454 | 9.26 +- 0.31 |
| zero | 22.136 +- 1.366 | 14.83 +- 0.25 | 7.575 +- 0.474 | 14.83 +- 0.25 |
- measured start against SFAN v3d f0-rest (lsq beside, no verdict) (test set visible during design): pooled_mse worse, linf_max worse
- zero start against SFAN v3d cold (test set visible during design): pooled_mse worse, linf_max worse

### B_prime [65, 72]

| start | rotor MSE [K^2] | rotor worst [K] | 4-target MSE | 4-target worst |
| --- | --- | --- | --- | --- |
| measured | 24.380 +- 1.748 | 9.21 +- 0.28 | 8.338 +- 0.625 | 9.21 +- 0.28 |
| measured at 0.25 Hz | 24.371 +- 1.748 | 9.15 +- 0.34 | 8.331 +- 0.625 | 9.15 +- 0.34 |
| zero | 26.883 +- 1.824 | 11.72 +- 0.04 | 9.084 +- 0.648 | 11.72 +- 0.04 |
| zero at 0.25 Hz | 26.874 +- 1.824 | 9.83 +- 0.04 | 9.076 +- 0.648 | 9.83 +- 0.04 |
- measured start against SFAN v3d f0-rest (lsq beside, no verdict) (test set visible during design): pooled_mse worse, linf_max worse
- zero start against SFAN v3d cold (test set visible during design): pooled_mse worse, linf_max better

