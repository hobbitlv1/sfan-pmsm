# Step 24 development read

Status of every number: test set visible during design. No test cycle and no test session was loaded. Note on Q: the cross-validation numbers of the filter are out of fold for the network parameters and in sample for Q, for the model order and for the variant.

## RWTH

Status: complete.

Cv pool: the 33 test cycles of cv0..cv4, each from the model of its fold and seed; seed mean +- sd (ddof 0) of values pooled within a seed.

| row | pooled MSE [K^2] | MAE [K] | RMSE [K] | worst [K] |
| --- | --- | --- | --- | --- |
| open/rw2/measured | 15.866 +- 0.516 | 3.15 +- 0.02 | 3.98 +- 0.06 | 13.47 +- 0.29 |
| open/rw2/zero | 18.694 +- 0.840 | 3.38 +- 0.04 | 4.32 +- 0.10 | 20.24 +- 0.17 |
| open/rw3/measured | 17.999 +- 4.511 | 3.27 +- 0.30 | 4.21 +- 0.52 | 16.78 +- 6.04 |
| open/rw3/zero | 22.321 +- 6.004 | 3.61 +- 0.35 | 4.68 +- 0.62 | 22.03 +- 3.30 |
| rw2-K1/F/measured | 6.723 +- 1.197 | 1.97 +- 0.10 | 2.58 +- 0.22 | 13.76 +- 1.52 |
| rw2-K1/F/zero | 8.975 +- 0.679 | 2.10 +- 0.08 | 2.99 +- 0.11 | 36.85 +- 3.79 |
| rw2-K1/P/measured | 6.726 +- 1.192 | 1.97 +- 0.10 | 2.58 +- 0.22 | 13.77 +- 1.52 |
| rw2-K1/P/zero | 8.952 +- 0.687 | 2.10 +- 0.08 | 2.99 +- 0.11 | 36.47 +- 3.67 |
| rw2-K2/F/measured | 6.698 +- 3.100 | 1.80 +- 0.30 | 2.52 +- 0.57 | 14.80 +- 3.26 |
| rw2-K2/F/zero | 7.668 +- 3.044 | 1.89 +- 0.30 | 2.72 +- 0.52 | 19.56 +- 0.00 |
| rw2-K2/P/measured | 6.699 +- 3.100 | 1.80 +- 0.30 | 2.52 +- 0.57 | 14.81 +- 3.25 |
| rw2-K2/P/zero | 7.670 +- 3.045 | 1.89 +- 0.30 | 2.72 +- 0.52 | 19.56 +- 0.00 |
| rw2-K3/F/measured | 7.029 +- 3.035 | 1.87 +- 0.29 | 2.59 +- 0.54 | 14.37 +- 2.61 |
| rw2-K3/F/zero | 8.063 +- 3.028 | 1.97 +- 0.28 | 2.79 +- 0.51 | 19.56 +- 0.00 |
| rw2-K3/P/measured | 7.030 +- 3.035 | 1.87 +- 0.29 | 2.59 +- 0.54 | 14.38 +- 2.61 |
| rw2-K3/P/zero | 8.065 +- 3.028 | 1.97 +- 0.28 | 2.79 +- 0.51 | 19.56 +- 0.00 |
| rw3-K1/F/measured | 11.701 +- 6.823 | 2.25 +- 0.67 | 3.26 +- 1.05 | 17.23 +- 4.21 |
| rw3-K1/F/zero | 12.684 +- 6.506 | 2.35 +- 0.64 | 3.43 +- 0.94 | 20.15 +- 0.84 |
| rw3-K1/P/measured | 11.700 +- 6.822 | 2.25 +- 0.67 | 3.26 +- 1.05 | 17.23 +- 4.21 |
| rw3-K1/P/zero | 12.686 +- 6.509 | 2.35 +- 0.64 | 3.43 +- 0.94 | 20.15 +- 0.84 |
| rw3-K2/F/measured | 11.875 +- 6.692 | 2.25 +- 0.66 | 3.29 +- 1.01 | 17.91 +- 4.12 |
| rw3-K2/F/zero | 12.835 +- 6.451 | 2.35 +- 0.65 | 3.46 +- 0.93 | 20.65 +- 0.87 |
| rw3-K2/P/measured | 11.878 +- 6.683 | 2.25 +- 0.66 | 3.29 +- 1.01 | 17.91 +- 4.11 |
| rw3-K2/P/zero | 12.837 +- 6.443 | 2.35 +- 0.65 | 3.46 +- 0.92 | 20.62 +- 0.85 |
| rw3-K3/F/measured | 11.787 +- 6.777 | 2.24 +- 0.68 | 3.27 +- 1.03 | 17.37 +- 4.45 |
| rw3-K3/F/zero | 12.732 +- 6.485 | 2.36 +- 0.65 | 3.44 +- 0.94 | 20.17 +- 0.83 |
| rw3-K3/P/measured | 11.787 +- 6.775 | 2.24 +- 0.68 | 3.27 +- 1.03 | 17.36 +- 4.44 |
| rw3-K3/P/zero | 12.736 +- 6.486 | 2.36 +- 0.65 | 3.44 +- 0.94 | 20.16 +- 0.83 |

Gates (open loop, measured start, pooled cv rotor MAE, mean over seeds, at most 3.0 K):
- rw2: 3.149 K, FAILS
- rw3: 3.265 K, FAILS

Eligibility of the extended filter (decided on the cv pool alone):
- rw2-K3: eligible: the search has a result and the pooled cv values under the measured start are finite for all three seeds
- rw3-K3: eligible: the search has a result and the pooled cv values under the measured start are finite for all three seeds

Selection (the specification with the six candidates; a K3 configuration that is not eligible is skipped):
- rw2-K2 against rw2-K1: diff -0.0255 K^2, threshold 3.0995 K^2, does not replace
- rw3-K1 against rw2-K1: diff +4.9774 K^2, threshold 6.8233 K^2, does not replace
- rw3-K2 against rw2-K1: diff +5.1515 K^2, threshold 6.6920 K^2, does not replace
- rw2-K3 against rw2-K1: diff +0.3056 K^2, threshold 3.0346 K^2, does not replace
- rw3-K3 against rw2-K1: diff +5.0636 K^2, threshold 6.7774 K^2, does not replace
- **selected: rw2-K1** (row a of the test read)
- **extended-filter row: rw2-K3** (row c of the test read; the selected configuration is not a K3 configuration: the traversal with rw2-K3 the incumbent and rw3-K3 the challenger, by the rule)
  - K3 traversal: rw3-K3 against rw2-K3: diff +4.7580 K^2, threshold 6.7774 K^2, does not replace
- cv pool comparison: computed against v3d-rpos-rwth-S1S3 and v3d-rpos-rwth-A
- cv pool sensor/measured: rw2-K1/F/measured against v3d-rpos-rwth-S1S3 (lsq): mse worse (+5.895; thr 1.197), mae worse (+1.321; thr 0.104), worst worse (+6.179; thr 1.524)
- cv pool sensor/zero: rw2-K1/F/zero against v3d-rpos-rwth-S1S3 (cold): mse worse (+7.258; thr 0.679), mae worse (+1.336; thr 0.081), worst worse (+17.150; thr 3.785)
- cv pool sensor-free/measured: open/rw2/measured against v3d-rpos-rwth-A (lsq): mse worse (+12.829; thr 0.516), mae worse (+1.795; thr 0.025), worst worse (+7.452; thr 0.365)
- cv pool sensor-free/zero: open/rw2/zero against v3d-rpos-rwth-A (cold): mse worse (+13.673; thr 0.840), mae worse (+1.728; thr 0.120), worst worse (+0.380; thr 0.167)
- cv pool comparison of the extended-filter row: computed against v3d-rpos-rwth-S1S3
- cv pool extended-filter row sensor/measured: rw2-K3/F/measured against v3d-rpos-rwth-S1S3 (lsq): mse worse (+6.200; thr 3.035), mae worse (+1.216; thr 0.287), worst worse (+6.795; thr 2.613)
- cv pool extended-filter row sensor/zero: rw2-K3/F/zero against v3d-rpos-rwth-S1S3 (cold): mse worse (+6.347; thr 3.028), mae worse (+1.203; thr 0.283), worst better (-0.142; thr 0.053)

## Paderborn development gate (pb4-dev on session 58)

Status: complete.
Pooled rotor MSE 18.388 +- 1.224 K^2 (gate at most 30.0 K^2): passes.
