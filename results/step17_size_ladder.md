# Step 17: accuracy against size — the test curves of the size ladder

Six new sizes of the step-16 default model (`s17-size-{xs, s, m, l, xl, xxl}`) and the default (`v3d-rpos`), recipe §31, seeds 0–2; read by `scripts/17_size_ladder.py read --fold F`, once per fold, after the non-test knee (`reports/step17_size_knee.md`). Descriptive: nothing is decided on these numbers and nothing is adopted (the specification 'Decision'). Definitions: `src/thermal/eval/size_ladder.py`.

| rung | variant | K | J | loss_hidden | dense_hidden | parameters (effective) | states | f0-rest parameters | training samples per parameter, fold C |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `xs` | `s17-size-xs` | 4 | 3 | 8 | 5 | 408 | 30 | 212 | 2,817 |
| `s` | `s17-size-s` | 6 | 4 | 12 | 8 | 775 | 45 | 289 | 1,483 |
| `m` | `s17-size-m` | 8 | 4 | 16 | 10 | 1,097 | 55 | 337 | 1,048 |
| **`default`** | `v3d-rpos` | 8 | 6 | 16 | 10 | 1,355 | 73 | 443 | 848 |
| `l` | `s17-size-l` | 8 | 8 | 24 | 16 | 2,341 | 91 | 549 | 491 |
| `xl` | `s17-size-xl` | 12 | 8 | 32 | 24 | 4,281 | 127 | 741 | 268 |
| `xxl` | `s17-size-xxl` | 16 | 10 | 48 | 32 | 8,223 | 197 | 1,135 | 140 |

<!-- step17-size:begin -->
## Fold C — test sessions 16, 20, 48, 53, 60

Read (`scripts/17_size_ladder.py read --fold C`, once). Seeds 0, 1, 2, mean ± sd (ddof 0). Training rows 1,149,194 (62 sessions, 159.61027777777778 h; source: step17_samples_per_param.json). Starts: f0-rest = `oracle-f0rest`, lsq = `oracle`, cold = `cold`. Metrics: `ensemble.headline_row(metrics.json['splits'], 'test')` at 2 Hz.

| rung | parameters | states | f0-rest parameters | training samples per parameter | start | pm MSE [K²] | pm L∞ [K] | 4-target MSE [K²] | 4-target L∞ [K] |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `xs` | 408 | 30 | 212 | 2,817 | f0-rest | 1.33 ± 0.03 | 7.97 ± 0.37 | 1.369 ± 0.046 | 9.07 ± 0.28 |
|  |  |  |  |  | lsq | 1.40 ± 0.05 | 7.97 ± 0.37 | 1.445 ± 0.061 | 9.06 ± 0.29 |
|  |  |  |  |  | cold | 9.20 ± 0.10 | 30.37 ± 0.09 | 3.540 ± 0.055 | 30.37 ± 0.09 |
| `s` | 775 | 45 | 289 | 1,483 | f0-rest | 0.68 ± 0.03 | 3.72 ± 0.18 | 0.793 ± 0.035 | 5.05 ± 0.24 |
|  |  |  |  |  | lsq | 0.78 ± 0.05 | 4.23 ± 0.56 | 0.859 ± 0.050 | 5.92 ± 0.86 |
|  |  |  |  |  | cold | 7.78 ± 0.58 | 30.41 ± 0.06 | 2.814 ± 0.143 | 30.41 ± 0.06 |
| `m` | 1,097 | 55 | 337 | 1,048 | f0-rest | 0.56 ± 0.04 | 3.14 ± 0.03 | 0.644 ± 0.040 | 5.32 ± 0.59 |
|  |  |  |  |  | lsq | 0.84 ± 0.08 | 7.01 ± 0.17 | 0.784 ± 0.058 | 7.01 ± 0.17 |
|  |  |  |  |  | cold | 7.78 ± 0.37 | 30.39 ± 0.09 | 2.696 ± 0.123 | 30.39 ± 0.09 |
| **`default`** | 1,355 | 73 | 443 | 848 | f0-rest | 0.49 ± 0.05 | 3.25 ± 0.23 | 0.579 ± 0.047 | 5.05 ± 0.42 |
|  |  |  |  |  | lsq | 0.81 ± 0.06 | 7.02 ± 1.29 | 0.687 ± 0.053 | 7.47 ± 0.68 |
|  |  |  |  |  | cold | 7.88 ± 0.20 | 30.53 ± 0.06 | 2.637 ± 0.078 | 30.53 ± 0.06 |
| `l` | 2,341 | 91 | 549 | 491 | f0-rest | 0.48 ± 0.05 | 3.17 ± 0.11 | 0.521 ± 0.028 | 4.56 ± 0.05 |
|  |  |  |  |  | lsq | 0.91 ± 0.14 | 8.82 ± 0.63 | 0.649 ± 0.045 | 8.82 ± 0.63 |
|  |  |  |  |  | cold | 7.89 ± 0.22 | 30.79 ± 0.27 | 2.567 ± 0.094 | 30.79 ± 0.27 |
| `xl` | 4,281 | 127 | 741 | 268 | f0-rest | 0.48 ± 0.05 | 2.99 ± 0.24 | 0.456 ± 0.017 | 4.47 ± 0.26 |
|  |  |  |  |  | lsq | 0.72 ± 0.11 | 6.14 ± 0.70 | 0.542 ± 0.039 | 6.19 ± 0.66 |
|  |  |  |  |  | cold | 7.83 ± 0.06 | 30.48 ± 0.05 | 2.523 ± 0.030 | 30.48 ± 0.05 |
| `xxl` | 8,223 | 197 | 1,135 | 140 | f0-rest | 0.53 ± 0.17 | 2.81 ± 0.06 | 0.486 ± 0.047 | 4.28 ± 0.19 |
|  |  |  |  |  | lsq | 0.71 ± 0.21 | 5.07 ± 0.80 | 0.565 ± 0.066 | 5.07 ± 0.80 |
|  |  |  |  |  | cold | 7.80 ± 0.29 | 30.52 ± 0.11 | 2.539 ± 0.082 | 30.52 ± 0.11 |

Training samples per parameter, two caveats: (1) the 2-Hz rows are strongly autocorrelated, so the independent unit is the session (62 / 63 / 66 training sessions in C / A' / B'); (2) the published models were trained on the complement of their own test sets, which may differ from ours by a validation session.

## Fold A' — test sessions 60, 62, 74 (descriptive panel)

Read (`scripts/17_size_ladder.py read --fold A_prime`, once). Seeds 0, 1, 2, mean ± sd (ddof 0). Training rows 1,178,135 (63 sessions, 163.6298611111111 h; source: step17_samples_per_param.json). Starts: f0-rest = `oracle-f0rest`, lsq = `oracle`, cold = `cold`. Metrics: `ensemble.headline_row(metrics.json['splits'], 'test')` at 2 Hz.

| rung | parameters | states | f0-rest parameters | training samples per parameter | start | pm MSE [K²] | pm L∞ [K] | 4-target MSE [K²] | 4-target L∞ [K] |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `xs` | 408 | 30 | 212 | 2,888 | f0-rest | 1.52 ± 0.12 | 5.36 ± 0.16 | 1.399 ± 0.056 | 6.34 ± 0.28 |
|  |  |  |  |  | lsq | 1.53 ± 0.10 | 5.37 ± 0.16 | 1.428 ± 0.049 | 6.35 ± 0.27 |
|  |  |  |  |  | cold | 2.20 ± 0.12 | 10.79 ± 0.52 | 1.711 ± 0.051 | 12.37 ± 0.33 |
| `s` | 775 | 45 | 289 | 1,520 | f0-rest | 1.19 ± 0.09 | 4.98 ± 0.12 | 1.093 ± 0.021 | 5.94 ± 0.08 |
|  |  |  |  |  | lsq | 1.12 ± 0.05 | 4.99 ± 0.12 | 1.105 ± 0.031 | 5.98 ± 0.09 |
|  |  |  |  |  | cold | 2.06 ± 0.23 | 11.29 ± 0.86 | 1.441 ± 0.065 | 12.93 ± 0.67 |
| `m` | 1,097 | 55 | 337 | 1,074 | f0-rest | 1.00 ± 0.04 | 4.95 ± 0.28 | 0.994 ± 0.034 | 5.64 ± 0.31 |
|  |  |  |  |  | lsq | 0.96 ± 0.02 | 4.96 ± 0.26 | 1.013 ± 0.022 | 5.76 ± 0.42 |
|  |  |  |  |  | cold | 1.92 ± 0.27 | 11.33 ± 1.13 | 1.368 ± 0.047 | 13.15 ± 0.57 |
| **`default`** | 1,355 | 73 | 443 | 869 | f0-rest | 1.07 ± 0.05 | 5.52 ± 0.15 | 0.950 ± 0.040 | 5.55 ± 0.19 |
|  |  |  |  |  | lsq | 1.03 ± 0.06 | 5.51 ± 0.15 | 0.956 ± 0.036 | 5.56 ± 0.22 |
|  |  |  |  |  | cold | 1.60 ± 0.08 | 9.67 ± 0.41 | 1.221 ± 0.019 | 12.16 ± 0.15 |
| `l` | 2,341 | 91 | 549 | 503 | f0-rest | 0.90 ± 0.04 | 4.97 ± 0.06 | 0.817 ± 0.008 | 5.10 ± 0.05 |
|  |  |  |  |  | lsq | 0.84 ± 0.05 | 4.96 ± 0.06 | 0.823 ± 0.009 | 5.26 ± 0.21 |
|  |  |  |  |  | cold | 1.51 ± 0.13 | 10.83 ± 0.16 | 1.097 ± 0.038 | 12.72 ± 0.20 |
| `xl` | 4,281 | 127 | 741 | 275 | f0-rest | 0.91 ± 0.07 | 4.79 ± 0.02 | 0.889 ± 0.061 | 5.32 ± 0.34 |
|  |  |  |  |  | lsq | 0.88 ± 0.04 | 4.76 ± 0.03 | 0.919 ± 0.064 | 5.76 ± 0.43 |
|  |  |  |  |  | cold | 1.63 ± 0.13 | 11.13 ± 0.45 | 1.235 ± 0.073 | 12.72 ± 0.34 |
| `xxl` | 8,223 | 197 | 1,135 | 143 | f0-rest | 0.73 ± 0.02 | 5.10 ± 0.12 | 0.746 ± 0.109 | 5.11 ± 0.13 |
|  |  |  |  |  | lsq | 0.79 ± 0.04 | 5.08 ± 0.11 | 0.796 ± 0.115 | 5.27 ± 0.24 |
|  |  |  |  |  | cold | 1.28 ± 0.04 | 9.63 ± 0.67 | 1.074 ± 0.115 | 12.50 ± 0.30 |

Training samples per parameter, two caveats: (1) the 2-Hz rows are strongly autocorrelated, so the independent unit is the session (62 / 63 / 66 training sessions in C / A' / B'); (2) the published models were trained on the complement of their own test sets, which may differ from ours by a validation session.

## Fold B' — test sessions 65, 72 (descriptive panel)

Read (`scripts/17_size_ladder.py read --fold B_prime`, once). Seeds 0, 1, 2, mean ± sd (ddof 0). Training rows 1,242,039 (66 sessions, 172.50541666666666 h; source: step17_samples_per_param.json). Starts: f0-rest = `oracle-f0rest`, lsq = `oracle`, cold = `cold`. Metrics: `ensemble.headline_row(metrics.json['splits'], 'test')` at 2 Hz.

| rung | parameters | states | f0-rest parameters | training samples per parameter | start | pm MSE [K²] | pm L∞ [K] | 4-target MSE [K²] | 4-target L∞ [K] |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `xs` | 408 | 30 | 212 | 3,044 | f0-rest | 0.84 ± 0.08 | 4.83 ± 0.59 | 1.172 ± 0.036 | 5.28 ± 0.17 |
|  |  |  |  |  | lsq | 0.83 ± 0.08 | 4.64 ± 0.24 | 1.174 ± 0.046 | 5.30 ± 0.19 |
|  |  |  |  |  | cold | 2.92 ± 0.31 | 11.38 ± 0.34 | 1.799 ± 0.076 | 11.38 ± 0.34 |
| `s` | 775 | 45 | 289 | 1,603 | f0-rest | 0.72 ± 0.09 | 4.51 ± 0.23 | 0.951 ± 0.058 | 4.91 ± 0.06 |
|  |  |  |  |  | lsq | 0.75 ± 0.09 | 5.38 ± 0.19 | 0.926 ± 0.056 | 5.38 ± 0.19 |
|  |  |  |  |  | cold | 3.17 ± 0.28 | 12.52 ± 0.34 | 1.655 ± 0.121 | 12.52 ± 0.34 |
| `m` | 1,097 | 55 | 337 | 1,132 | f0-rest | 0.79 ± 0.05 | 4.21 ± 0.27 | 0.891 ± 0.050 | 4.86 ± 0.11 |
|  |  |  |  |  | lsq | 0.81 ± 0.06 | 5.08 ± 0.53 | 0.851 ± 0.033 | 5.23 ± 0.42 |
|  |  |  |  |  | cold | 2.97 ± 0.26 | 11.85 ± 0.67 | 1.493 ± 0.083 | 11.85 ± 0.67 |
| **`default`** | 1,355 | 73 | 443 | 917 | f0-rest | 1.01 ± 0.28 | 4.77 ± 0.58 | 0.981 ± 0.222 | 5.32 ± 0.25 |
|  |  |  |  |  | lsq | 1.00 ± 0.25 | 5.14 ± 0.11 | 0.949 ± 0.226 | 5.32 ± 0.20 |
|  |  |  |  |  | cold | 3.30 ± 0.20 | 12.07 ± 0.05 | 1.622 ± 0.196 | 12.07 ± 0.05 |
| `l` | 2,341 | 91 | 549 | 531 | f0-rest | 0.90 ± 0.33 | 4.64 ± 0.33 | 0.940 ± 0.284 | 5.07 ± 0.64 |
|  |  |  |  |  | lsq | 0.97 ± 0.28 | 4.98 ± 0.11 | 0.924 ± 0.270 | 5.21 ± 0.37 |
|  |  |  |  |  | cold | 3.43 ± 0.20 | 12.80 ± 0.22 | 1.638 ± 0.256 | 12.80 ± 0.22 |
| `xl` | 4,281 | 127 | 741 | 290 | f0-rest | 0.52 ± 0.02 | 4.40 ± 0.07 | 0.658 ± 0.022 | 4.54 ± 0.13 |
|  |  |  |  |  | lsq | 0.63 ± 0.03 | 4.99 ± 0.44 | 0.683 ± 0.022 | 5.13 ± 0.25 |
|  |  |  |  |  | cold | 2.94 ± 0.04 | 11.80 ± 0.07 | 1.353 ± 0.028 | 11.80 ± 0.07 |
| `xxl` | 8,223 | 197 | 1,135 | 151 | f0-rest | 0.47 ± 0.03 | 4.66 ± 0.48 | 0.639 ± 0.047 | 4.81 ± 0.29 |
|  |  |  |  |  | lsq | 0.59 ± 0.01 | 4.54 ± 0.32 | 0.651 ± 0.048 | 4.61 ± 0.27 |
|  |  |  |  |  | cold | 2.94 ± 0.12 | 11.70 ± 0.41 | 1.340 ± 0.092 | 11.70 ± 0.41 |

Training samples per parameter, two caveats: (1) the 2-Hz rows are strongly autocorrelated, so the independent unit is the session (62 / 63 / 66 training sessions in C / A' / B'); (2) the published models were trained on the complement of their own test sets, which may differ from ours by a validation session.

<!-- step17-size:end -->
