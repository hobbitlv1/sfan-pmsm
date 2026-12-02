# Step 25: the transfer cells and verdicts of the twins beside the submitted ones

Written from `reports/step25_transfer_dev.json`, `reports/step25_transfer_test.json` and the stored baseline rows `reports/step17_transfer_baselines.json`; no file of a run was opened. Selected arm(s): v3d-rpos-rwth-S1S3.

**32 cell(s) or mark(s) differ from the submitted paper as printed.**

- RWTH | SFAN v3d, sensor-free | worst case
- RWTH | SFAN v3d, with the winding sensor | mean error
- RWTH | SFAN v3d, with the winding sensor | worst case
- RWTH | SFAN v3d, winding sensor and innovation correction | worst case
- HUST | SFAN v3d, four outputs | mean error
- HUST | SFAN v3d, four outputs | worst case
- rwthA | oracle | SFAN v3d | worst case
- rwthA | cold | SFAN v3d | mean error
- rwthA | cold | SFAN v3d | worst case
- rwthS1 | oracle | SFAN v3d | mean error
- rwthS1 | oracle | SFAN v3d | worst case
- rwthS1 | oracle | raw-input TCN | verdict (mean / worst)
- rwthS1 | oracle | SFAN v3d, winding sensor and innovation correction | worst case
- rwthS1 | cold | SFAN v3d | worst case
- rwthS1 | cold | SFAN v3d, winding sensor and innovation correction | mean error
- hust4 | oracle | SFAN v3d | mean error
- hust4 | oracle | SFAN v3d | worst case
- hust4 | cold | SFAN v3d | mean error
- hust4 | cold | SFAN v3d | worst case
- v3d-rpos-rwth-S1S3 | lsq | RMSE
- v3d-rpos-rwth-S1S3 | lsq | bias 32
- v3d-rpos-rwth-S1S3 | lsq | stator MAE
- hust10 | node-mean MSE (lsq)
- hust10 | verdict node-mean MSE against the LSTM
- cv pool | v3d-rpos-rwth-S1S3 | rotor MSE (lsq)
- cv pool | v3d-rpos-rwth-S3 | rotor MSE (lsq)
- cv pool | v3d-rpos-rwth-A | rotor MSE (lsq)
- learned constants | v3d-rpos-rwth-S1S3 | tau [s]
- sfan | rotor MAE
- sfan | worst case
- gru-ref | cycle-paired MAE difference
- gru-hpobest | cycle-paired MAE difference

## tab:transfer, the SFAN cells

| cell | new | submitted | same |
| --- | --- | --- | --- |
| RWTH; SFAN v3d, sensor-free; mean error | 1.55 +- 0.19 | 1.55 +- 0.19 | yes |
| RWTH; SFAN v3d, sensor-free; worst case | 3.49 +- 0.09 | 3.50 +- 0.09 | NO |
| RWTH; SFAN v3d, with the winding sensor; mean error | 1.47 +- 0.32 | 1.47 +- 0.33 | NO |
| RWTH; SFAN v3d, with the winding sensor; worst case | 3.45 +- 0.49 | 3.46 +- 0.51 | NO |
| RWTH; SFAN v3d, winding sensor and innovation correction; mean error | 0.61 +- 0.03 | 0.61 +- 0.03 | yes |
| RWTH; SFAN v3d, winding sensor and innovation correction; worst case | 2.56 +- 0.03 | 2.58 +- 0.01 | NO |
| HUST; SFAN v3d, four outputs; mean error | 2.44 +- 0.24 | 2.40 +- 0.27 | NO |
| HUST; SFAN v3d, four outputs; worst case | 3.84 +- 0.15 | 3.85 +- 0.12 | NO |

## Bold marks (the captions' rule)

| block | new | submitted | same |
| --- | --- | --- | --- |
| tab:transfer; RWTH; mean_error | SFAN v3d, winding sensor and innovation correction | SFAN v3d, winding sensor and innovation correction | yes |
| tab:transfer; RWTH; worst_case | SFAN v3d, winding sensor and innovation correction | SFAN v3d, winding sensor and innovation correction | yes |
| tab:transfer; HUST; mean_error | SFAN v3d, four outputs | SFAN v3d, four outputs | yes |
| tab:transfer; HUST; worst_case | SFAN v3d, four outputs | SFAN v3d, four outputs | yes |
| tab:transferretrained; rwthA; oracle; mean_error | None | None | yes |
| tab:transferretrained; rwthA; oracle; worst_case | None | None | yes |
| tab:transferretrained; rwthA; cold; mean_error | None | None | yes |
| tab:transferretrained; rwthA; cold; worst_case | SFAN v3d | SFAN v3d | yes |
| tab:transferretrained; rwthS1; oracle; mean_error | SFAN v3d, winding sensor and innovation correction | SFAN v3d, winding sensor and innovation correction | yes |
| tab:transferretrained; rwthS1; oracle; worst_case | None | None | yes |
| tab:transferretrained; rwthS1; cold; mean_error | None | None | yes |
| tab:transferretrained; rwthS1; cold; worst_case | SFAN v3d, winding sensor and innovation correction | SFAN v3d, winding sensor and innovation correction | yes |
| tab:transferretrained; hust4; oracle; mean_error | None | None | yes |
| tab:transferretrained; hust4; oracle; worst_case | SFAN v3d | SFAN v3d | yes |
| tab:transferretrained; hust4; cold; mean_error | SFAN v3d | SFAN v3d | yes |
| tab:transferretrained; hust4; cold; worst_case | SFAN v3d | SFAN v3d | yes |

## tab:transferretrained, rwthA, oracle (SFAN v3d-rpos-rwth-A, init oracle); verdict of each model against SFAN v3d (record = the signed-residue cell of 37.5)

| cell | new | submitted | same |
| --- | --- | --- | --- |
| rwthA; oracle; SFAN v3d; mean error | 1.55 +- 0.19 | 1.55 +- 0.19 | yes |
| rwthA; oracle; SFAN v3d; worst case | 3.49 +- 0.09 | 3.50 +- 0.09 | NO |
| rwthA; oracle; GRU, fixed recipe; verdict (mean / worst) | better / tie | better / tie | yes |
| rwthA; oracle; GRU, Paderborn-tuned; verdict (mean / worst) | better / tie | better / tie | yes |
| rwthA; oracle; LSTM, fixed recipe; verdict (mean / worst) | tie / worse | tie / worse | yes |
| rwthA; oracle; LSTM, Paderborn-tuned (width 55); verdict (mean / worst) | better / worse | better / worse | yes |
| rwthA; oracle; raw-input TCN; verdict (mean / worst) | better / worse | better / worse | yes |
- rwthA | oracle | GRU, fixed recipe | verdict (mean / worst): record (signed-residue form) better / tie
- rwthA | oracle | GRU, Paderborn-tuned | verdict (mean / worst): record (signed-residue form) better / tie
- rwthA | oracle | LSTM, fixed recipe | verdict (mean / worst): record (signed-residue form) tie / worse
- rwthA | oracle | LSTM, Paderborn-tuned (width 55) | verdict (mean / worst): record (signed-residue form) better / worse
- rwthA | oracle | raw-input TCN | verdict (mean / worst): record (signed-residue form) better / worse

## tab:transferretrained, rwthA, cold (SFAN v3d-rpos-rwth-A, init cold); verdict of each model against SFAN v3d (record = the signed-residue cell of 37.5)

| cell | new | submitted | same |
| --- | --- | --- | --- |
| rwthA; cold; SFAN v3d; mean error | 1.86 +- 0.03 | 1.87 +- 0.03 | NO |
| rwthA; cold; SFAN v3d; worst case | 4.77 +- 0.17 | 4.77 +- 0.16 | NO |
| rwthA; cold; GRU, fixed recipe; verdict (mean / worst) | better / worse | better / worse | yes |
| rwthA; cold; GRU, Paderborn-tuned; verdict (mean / worst) | better / worse | better / worse | yes |
| rwthA; cold; LSTM, fixed recipe; verdict (mean / worst) | better / worse | better / worse | yes |
| rwthA; cold; LSTM, Paderborn-tuned (width 55); verdict (mean / worst) | better / worse | better / worse | yes |
| rwthA; cold; raw-input TCN; verdict (mean / worst) | better / worse | better / worse | yes |
| rwthA; cold; random forest; verdict (mean / worst) | worse / worse | worse / worse | yes |
| rwthA; cold; gradient boosting, fixed / searched; verdict (mean / worst) | worse / worse | worse / worse | yes |
- rwthA | cold | GRU, fixed recipe | verdict (mean / worst): record (signed-residue form) better / worse
- rwthA | cold | GRU, Paderborn-tuned | verdict (mean / worst): record (signed-residue form) better / worse
- rwthA | cold | LSTM, fixed recipe | verdict (mean / worst): record (signed-residue form) better / worse
- rwthA | cold | LSTM, Paderborn-tuned (width 55) | verdict (mean / worst): record (signed-residue form) better / worse
- rwthA | cold | raw-input TCN | verdict (mean / worst): record (signed-residue form) better / worse
- rwthA | cold | random forest | verdict (mean / worst): record (signed-residue form) worse / worse
- rwthA | cold | gradient boosting, fixed / searched | verdict (mean / worst): record (signed-residue form) worse / worse

## tab:transferretrained, rwthS1, oracle (SFAN v3d-rpos-rwth-S1, init oracle); verdict of each model against SFAN v3d (record = the signed-residue cell of 37.5)

| cell | new | submitted | same |
| --- | --- | --- | --- |
| rwthS1; oracle; SFAN v3d; mean error | 1.47 +- 0.32 | 1.47 +- 0.33 | NO |
| rwthS1; oracle; SFAN v3d; worst case | 3.45 +- 0.49 | 3.46 +- 0.51 | NO |
| rwthS1; oracle; GRU, fixed recipe; verdict (mean / worst) | better / better | better / better | yes |
| rwthS1; oracle; GRU, Paderborn-tuned; verdict (mean / worst) | better / better | better / better | yes |
| rwthS1; oracle; LSTM, fixed recipe; verdict (mean / worst) | better / tie | better / tie | yes |
| rwthS1; oracle; LSTM, Paderborn-tuned (width 55); verdict (mean / worst) | better / worse | better / worse | yes |
| rwthS1; oracle; raw-input TCN; verdict (mean / worst) | better / worse | tie / worse | NO |
| rwthS1; oracle; SFAN v3d, winding sensor and innovation correction; mean error | 0.61 +- 0.03 | 0.61 +- 0.03 | yes |
| rwthS1; oracle; SFAN v3d, winding sensor and innovation correction; worst case | 2.56 +- 0.03 | 2.58 +- 0.01 | NO |
| rwthS1; oracle; SFAN v3d, winding sensor and innovation correction; verdict against the GRU columns (mean / worst) | better / tie | better / tie | yes |
- rwthS1 | oracle | GRU, fixed recipe | verdict (mean / worst): record (signed-residue form) better / better
- rwthS1 | oracle | GRU, Paderborn-tuned | verdict (mean / worst): record (signed-residue form) better / better
- rwthS1 | oracle | LSTM, fixed recipe | verdict (mean / worst): record (signed-residue form) better / tie
- rwthS1 | oracle | LSTM, Paderborn-tuned (width 55) | verdict (mean / worst): record (signed-residue form) better / worse
- rwthS1 | oracle | raw-input TCN | verdict (mean / worst): record (signed-residue form) tie / worse

## tab:transferretrained, rwthS1, cold (SFAN v3d-rpos-rwth-S1, init cold); verdict of each model against SFAN v3d (record = the signed-residue cell of 37.5)

| cell | new | submitted | same |
| --- | --- | --- | --- |
| rwthS1; cold; SFAN v3d; mean error | 1.81 +- 0.23 | 1.81 +- 0.23 | yes |
| rwthS1; cold; SFAN v3d; worst case | 3.85 +- 0.25 | 3.84 +- 0.27 | NO |
| rwthS1; cold; GRU, fixed recipe; verdict (mean / worst) | better / worse | better / worse | yes |
| rwthS1; cold; GRU, Paderborn-tuned; verdict (mean / worst) | better / worse | better / worse | yes |
| rwthS1; cold; LSTM, fixed recipe; verdict (mean / worst) | better / worse | better / worse | yes |
| rwthS1; cold; LSTM, Paderborn-tuned (width 55); verdict (mean / worst) | better / worse | better / worse | yes |
| rwthS1; cold; raw-input TCN; verdict (mean / worst) | better / worse | better / worse | yes |
| rwthS1; cold; SFAN v3d, winding sensor and innovation correction; mean error | 0.63 +- 0.02 | 0.64 +- 0.03 | NO |
| rwthS1; cold; SFAN v3d, winding sensor and innovation correction; worst case | 3.42 +- 0.04 | 3.42 +- 0.04 | yes |
| rwthS1; cold; SFAN v3d, winding sensor and innovation correction; verdict against the GRU columns (mean / worst) | tie / better | tie / better | yes |
- rwthS1 | cold | GRU, fixed recipe | verdict (mean / worst): record (signed-residue form) better / worse
- rwthS1 | cold | GRU, Paderborn-tuned | verdict (mean / worst): record (signed-residue form) better / worse
- rwthS1 | cold | LSTM, fixed recipe | verdict (mean / worst): record (signed-residue form) better / worse
- rwthS1 | cold | LSTM, Paderborn-tuned (width 55) | verdict (mean / worst): record (signed-residue form) better / worse
- rwthS1 | cold | raw-input TCN | verdict (mean / worst): record (signed-residue form) better / worse

## tab:transferretrained, hust4, oracle (SFAN v3d-rpos-hust4, init oracle); verdict of each model against SFAN v3d (record = the signed-residue cell of 37.5)

| cell | new | submitted | same |
| --- | --- | --- | --- |
| hust4; oracle; SFAN v3d; mean error | 2.44 +- 0.24 | 2.40 +- 0.27 | NO |
| hust4; oracle; SFAN v3d; worst case | 3.84 +- 0.15 | 3.85 +- 0.12 | NO |
| hust4; oracle; GRU, fixed recipe; verdict (mean / worst) | worse / worse | worse / worse | yes |
| hust4; oracle; GRU, Paderborn-tuned; verdict (mean / worst) | worse / worse | worse / worse | yes |
| hust4; oracle; LSTM, fixed recipe; verdict (mean / worst) | worse / worse | worse / worse | yes |
| hust4; oracle; LSTM, Paderborn-tuned (width 55); verdict (mean / worst) | tie / worse | tie / worse | yes |
| hust4; oracle; raw-input TCN; verdict (mean / worst) | worse / worse | worse / worse | yes |
- hust4 | oracle | GRU, fixed recipe | verdict (mean / worst): record (signed-residue form) worse / worse
- hust4 | oracle | GRU, Paderborn-tuned | verdict (mean / worst): record (signed-residue form) worse / worse
- hust4 | oracle | LSTM, fixed recipe | verdict (mean / worst): record (signed-residue form) worse / worse
- hust4 | oracle | LSTM, Paderborn-tuned (width 55) | verdict (mean / worst): record (signed-residue form) tie / worse
- hust4 | oracle | raw-input TCN | verdict (mean / worst): record (signed-residue form) worse / worse

## tab:transferretrained, hust4, cold (SFAN v3d-rpos-hust4, init cold); verdict of each model against SFAN v3d (record = the signed-residue cell of 37.5)

| cell | new | submitted | same |
| --- | --- | --- | --- |
| hust4; cold; SFAN v3d; mean error | 4.30 +- 0.33 | 4.23 +- 0.28 | NO |
| hust4; cold; SFAN v3d; worst case | 4.91 +- 0.12 | 4.91 +- 0.13 | NO |
| hust4; cold; GRU, fixed recipe; verdict (mean / worst) | worse / worse | worse / worse | yes |
| hust4; cold; GRU, Paderborn-tuned; verdict (mean / worst) | worse / worse | worse / worse | yes |
| hust4; cold; LSTM, fixed recipe; verdict (mean / worst) | worse / worse | worse / worse | yes |
| hust4; cold; LSTM, Paderborn-tuned (width 55); verdict (mean / worst) | worse / worse | worse / worse | yes |
| hust4; cold; raw-input TCN; verdict (mean / worst) | worse / worse | worse / worse | yes |
| hust4; cold; EWMA-TCN; verdict (mean / worst) | worse / worse | worse / worse | yes |
| hust4; cold; random forest; verdict (mean / worst) | worse / worse | worse / worse | yes |
| hust4; cold; gradient boosting, fixed / searched; verdict (mean / worst) | worse / worse | worse / worse | yes |
- hust4 | cold | GRU, fixed recipe | verdict (mean / worst): record (signed-residue form) worse / worse
- hust4 | cold | GRU, Paderborn-tuned | verdict (mean / worst): record (signed-residue form) worse / worse
- hust4 | cold | LSTM, fixed recipe | verdict (mean / worst): record (signed-residue form) worse / worse
- hust4 | cold | LSTM, Paderborn-tuned (width 55) | verdict (mean / worst): record (signed-residue form) worse / worse
- hust4 | cold | raw-input TCN | verdict (mean / worst): record (signed-residue form) worse / worse
- hust4 | cold | EWMA-TCN | verdict (mean / worst): record (signed-residue form) worse / worse
- hust4 | cold | random forest | verdict (mean / worst): record (signed-residue form) worse / worse
- hust4 | cold | gradient boosting, fixed / searched | verdict (mean / worst): record (signed-residue form) worse / worse

## The innovation row in the level-anchoring paragraph (lsq)

| cell | new | submitted | same |
| --- | --- | --- | --- |
| v3d-rpos-rwth-S1S3; lsq; RMSE | 0.73 +- 0.03 | 0.74 +- 0.03 | NO |
| v3d-rpos-rwth-S1S3; lsq; bias 32 | -0.00 | +0.00 | NO |
| v3d-rpos-rwth-S1S3; lsq; bias 34 | +0.31 | +0.31 | yes |
| v3d-rpos-rwth-S1S3; lsq; stator MAE | 1.67 | 1.68 | NO |

## The ten-output sentence

| cell | new | submitted | same |
| --- | --- | --- | --- |
| hust10; node-mean MSE (lsq) | 1.92 | 1.84 | NO |
| hust10; verdict node-mean MSE against the LSTM | indistinguishable | better | NO |
| hust10; verdict rotor MSE against the LSTM | worse | worse | yes |

## The level-anchoring paragraph and the selection

| cell | new | submitted | same |
| --- | --- | --- | --- |
| cv pool; v3d-rpos-rwth-S1; rotor MSE (lsq) | 2.31 +- 0.47 | 2.31 +- 0.47 | yes |
| cv pool; v3d-rpos-rwth-S1S3; rotor MSE (lsq) | 0.87 +- 0.39 | 0.88 +- 0.40 | NO |
| cv pool; v3d-rpos-rwth-S3; rotor MSE (lsq) | 0.88 +- 0.31 | 0.89 +- 0.31 | NO |
| cv pool; v3d-rpos-rwth-A2; rotor MSE (lsq) | 2.39 | 2.39 | yes |
| cv pool; v3d-rpos-rwth-A; rotor MSE (lsq) | 2.96 | 2.97 | NO |
| cv pool; A2 against A; MSE threshold | 0.91 | 0.91 | yes |
| selection; v3d-rpos-rwth-S1S3; status | passes | passes | yes |
| selection; v3d-rpos-rwth-S3; status | passes_not_read | passes_not_read | yes |
| selection; v3d-rpos-rwth-A2; status | not_better | not_better | yes |
| selection; selected arms | v3d-rpos-rwth-S1S3 | v3d-rpos-rwth-S1S3 | yes |
| learned constants; v3d-rpos-rwth-S1S3; tau [s] | 175-223 | 174-229 | NO |
| learned constants; v3d-rpos-rwth-S1S3; G at phi = 0 | 0.84-0.91 | 0.84-0.91 | yes |

## tab:rwthoof and its paragraph

| cell | new | submitted | same |
| --- | --- | --- | --- |
| sfan; rotor MAE | 1.354 +- 0.006 | 1.355 +- 0.002 | NO |
| sfan; worst case | 6.02 +- 0.36 | 6.05 +- 0.32 | NO |
| sfan; sd of the per-cycle mean residual | 1.47 | 1.47 | yes |
| gru-ref; rotor MAE | 1.323 +- 0.061 | 1.323 +- 0.061 | yes |
| gru-ref; worst case | 9.57 +- 2.29 | 9.57 +- 2.29 | yes |
| gru-ref; sd of the per-cycle mean residual | 1.53 | 1.53 | yes |
| gru-ref; verdict MAE | indistinguishable | indistinguishable | yes |
| gru-ref; verdict worst case | worse | worse | yes |
| gru-ref; cycle-paired MAE difference | +0.032 (-0.326 to +0.373) | +0.032 (-0.327 to +0.374) | NO |
| gru-ref; cycles on which the GRU is lower | 17 of 33 | 17 of 33 | yes |
| gru-ref; Pearson r with SFAN | 0.40 | 0.40 | yes |
| gru-hpobest; rotor MAE | 1.294 +- 0.043 | 1.294 +- 0.043 | yes |
| gru-hpobest; worst case | 7.88 +- 0.58 | 7.88 +- 0.58 | yes |
| gru-hpobest; sd of the per-cycle mean residual | 1.40 | 1.40 | yes |
| gru-hpobest; verdict MAE | better | better | yes |
| gru-hpobest; verdict worst case | worse | worse | yes |
| gru-hpobest; cycle-paired MAE difference | -0.037 (-0.394 to +0.293) | -0.038 (-0.396 to +0.293) | NO |
| gru-hpobest; cycles on which the GRU is lower | 15 of 33 | 15 of 33 | yes |
| gru-hpobest; Pearson r with SFAN | 0.36 | 0.36 | yes |
| outcome | does not hold | does not hold | yes |

Largest leave-one-cycle-out R^2: 0.05 (submitted: at most 0.05).

## Section-33 verdicts against the published numbers (twin beside the signed-residue record)

| row | against | metric | twin | record (signed) | same |
| --- | --- | --- | --- | --- | --- |
| v3d-rpos-rwth-A / oracle | TNN-VN mean | mae | indistinguishable | indistinguishable | yes |
| v3d-rpos-rwth-A / oracle | TNN-VN mean | rmse | better | better | yes |
| v3d-rpos-rwth-A / oracle | TNN-VN mean | linf | better | better | yes |
| v3d-rpos-rwth-A / oracle | grey-box LPTN | mae | worse | worse | yes |
| v3d-rpos-rwth-A / oracle | grey-box LPTN | rmse | worse | worse | yes |
| v3d-rpos-rwth-A / oracle | grey-box LPTN | linf | better | better | yes |
| v3d-rpos-rwth-A / oracle | TNN-VN best run (information only) | mae | worse | worse | yes |
| v3d-rpos-rwth-A / oracle | TNN-VN best run (information only) | rmse | worse | worse | yes |
| v3d-rpos-rwth-A / oracle | TNN-VN best run (information only) | linf | better | better | yes |
| v3d-rpos-rwth-A / cold | TNN-VN mean | mae | worse | worse | yes |
| v3d-rpos-rwth-A / cold | TNN-VN mean | rmse | worse | worse | yes |
| v3d-rpos-rwth-A / cold | TNN-VN mean | linf | better | better | yes |
| v3d-rpos-rwth-A / cold | grey-box LPTN | mae | worse | worse | yes |
| v3d-rpos-rwth-A / cold | grey-box LPTN | rmse | worse | worse | yes |
| v3d-rpos-rwth-A / cold | grey-box LPTN | linf | better | better | yes |
| v3d-rpos-rwth-A / cold | TNN-VN best run (information only) | mae | worse | worse | yes |
| v3d-rpos-rwth-A / cold | TNN-VN best run (information only) | rmse | worse | worse | yes |
| v3d-rpos-rwth-A / cold | TNN-VN best run (information only) | linf | worse | worse | yes |
| v3d-rpos-rwth-A / oracle-pm | TNN-VN mean | mae | worse | worse | yes |
| v3d-rpos-rwth-A / oracle-pm | TNN-VN mean | rmse | better | better | yes |
| v3d-rpos-rwth-A / oracle-pm | TNN-VN mean | linf | better | better | yes |
| v3d-rpos-rwth-A / oracle-pm | grey-box LPTN | mae | worse | worse | yes |
| v3d-rpos-rwth-A / oracle-pm | grey-box LPTN | rmse | worse | worse | yes |
| v3d-rpos-rwth-A / oracle-pm | grey-box LPTN | linf | better | better | yes |
| v3d-rpos-rwth-A / oracle-pm | TNN-VN best run (information only) | mae | worse | worse | yes |
| v3d-rpos-rwth-A / oracle-pm | TNN-VN best run (information only) | rmse | worse | worse | yes |
| v3d-rpos-rwth-A / oracle-pm | TNN-VN best run (information only) | linf | better | better | yes |
| v3d-rpos-rwth-S1 / oracle | TNN-VN mean | mae | indistinguishable | indistinguishable | yes |
| v3d-rpos-rwth-S1 / oracle | TNN-VN mean | rmse | indistinguishable | indistinguishable | yes |
| v3d-rpos-rwth-S1 / oracle | TNN-VN mean | linf | better | better | yes |
| v3d-rpos-rwth-S1 / oracle | grey-box LPTN | mae | indistinguishable | indistinguishable | yes |
| v3d-rpos-rwth-S1 / oracle | grey-box LPTN | rmse | indistinguishable | indistinguishable | yes |
| v3d-rpos-rwth-S1 / oracle | grey-box LPTN | linf | better | better | yes |
| v3d-rpos-rwth-S1 / oracle | TNN-VN best run (information only) | mae | worse | worse | yes |
| v3d-rpos-rwth-S1 / oracle | TNN-VN best run (information only) | rmse | worse | worse | yes |
| v3d-rpos-rwth-S1 / oracle | TNN-VN best run (information only) | linf | indistinguishable | indistinguishable | yes |
| v3d-rpos-rwth-S1 / cold | TNN-VN mean | mae | worse | worse | yes |
| v3d-rpos-rwth-S1 / cold | TNN-VN mean | rmse | indistinguishable | indistinguishable | yes |
| v3d-rpos-rwth-S1 / cold | TNN-VN mean | linf | better | better | yes |
| v3d-rpos-rwth-S1 / cold | grey-box LPTN | mae | worse | worse | yes |
| v3d-rpos-rwth-S1 / cold | grey-box LPTN | rmse | worse | worse | yes |
| v3d-rpos-rwth-S1 / cold | grey-box LPTN | linf | better | better | yes |
| v3d-rpos-rwth-S1 / cold | TNN-VN best run (information only) | mae | worse | worse | yes |
| v3d-rpos-rwth-S1 / cold | TNN-VN best run (information only) | rmse | worse | worse | yes |
| v3d-rpos-rwth-S1 / cold | TNN-VN best run (information only) | linf | indistinguishable | indistinguishable | yes |
| v3d-rpos-rwth-S1 / oracle-pm | TNN-VN mean | mae | indistinguishable | indistinguishable | yes |
| v3d-rpos-rwth-S1 / oracle-pm | TNN-VN mean | rmse | indistinguishable | indistinguishable | yes |
| v3d-rpos-rwth-S1 / oracle-pm | TNN-VN mean | linf | better | better | yes |
| v3d-rpos-rwth-S1 / oracle-pm | grey-box LPTN | mae | worse | worse | yes |
| v3d-rpos-rwth-S1 / oracle-pm | grey-box LPTN | rmse | worse | worse | yes |
| v3d-rpos-rwth-S1 / oracle-pm | grey-box LPTN | linf | better | better | yes |
| v3d-rpos-rwth-S1 / oracle-pm | TNN-VN best run (information only) | mae | worse | worse | yes |
| v3d-rpos-rwth-S1 / oracle-pm | TNN-VN best run (information only) | rmse | worse | worse | yes |
| v3d-rpos-rwth-S1 / oracle-pm | TNN-VN best run (information only) | linf | indistinguishable | indistinguishable | yes |
| v3d-rpos-hust10 / oracle | paper | rotor/mse | worse | worse | yes |
| v3d-rpos-hust10 / oracle | paper | rotor/linf | worse | worse | yes |
| v3d-rpos-hust10 / oracle | paper | active_wind/mse | better | better | yes |
| v3d-rpos-hust10 / oracle | paper | active_wind/linf | better | better | yes |
| v3d-rpos-hust10 / oracle | paper | stator/mse | better | better | yes |
| v3d-rpos-hust10 / oracle | paper | stator/linf | indistinguishable | indistinguishable | yes |
| v3d-rpos-hust10 / oracle | paper | node_mean_mse | indistinguishable | better | NO |
| v3d-rpos-hust10 / oracle | paper | node_max_linf | worse | worse | yes |
| v3d-rpos-hust10 / oracle | lptn | rotor/mse | worse | worse | yes |
| v3d-rpos-hust10 / oracle | lptn | rotor/linf | better | better | yes |
| v3d-rpos-hust10 / oracle | lptn | active_wind/mse | better | better | yes |
| v3d-rpos-hust10 / oracle | lptn | active_wind/linf | better | better | yes |
| v3d-rpos-hust10 / oracle | lptn | stator/mse | better | better | yes |
| v3d-rpos-hust10 / oracle | lptn | stator/linf | better | better | yes |
| v3d-rpos-hust10 / cold | paper | rotor/mse | worse | worse | yes |
| v3d-rpos-hust10 / cold | paper | rotor/linf | worse | worse | yes |
| v3d-rpos-hust10 / cold | paper | active_wind/mse | better | better | yes |
| v3d-rpos-hust10 / cold | paper | active_wind/linf | worse | worse | yes |
| v3d-rpos-hust10 / cold | paper | stator/mse | indistinguishable | indistinguishable | yes |
| v3d-rpos-hust10 / cold | paper | stator/linf | worse | worse | yes |
| v3d-rpos-hust10 / cold | paper | node_mean_mse | indistinguishable | indistinguishable | yes |
| v3d-rpos-hust10 / cold | paper | node_max_linf | worse | worse | yes |
| v3d-rpos-hust10 / cold | lptn | rotor/mse | worse | indistinguishable | NO |
| v3d-rpos-hust10 / cold | lptn | rotor/linf | better | better | yes |
| v3d-rpos-hust10 / cold | lptn | active_wind/mse | better | better | yes |
| v3d-rpos-hust10 / cold | lptn | active_wind/linf | better | better | yes |
| v3d-rpos-hust10 / cold | lptn | stator/mse | better | better | yes |
| v3d-rpos-hust10 / cold | lptn | stator/linf | better | better | yes |
| v3d-rpos-hust10 / oracle-pm | paper | rotor/mse | worse | worse | yes |
| v3d-rpos-hust10 / oracle-pm | paper | rotor/linf | indistinguishable | indistinguishable | yes |
| v3d-rpos-hust10 / oracle-pm | paper | active_wind/mse | better | better | yes |
| v3d-rpos-hust10 / oracle-pm | paper | active_wind/linf | better | better | yes |
| v3d-rpos-hust10 / oracle-pm | paper | stator/mse | better | better | yes |
| v3d-rpos-hust10 / oracle-pm | paper | stator/linf | worse | worse | yes |
| v3d-rpos-hust10 / oracle-pm | paper | node_mean_mse | better | better | yes |
| v3d-rpos-hust10 / oracle-pm | paper | node_max_linf | indistinguishable | indistinguishable | yes |
| v3d-rpos-hust10 / oracle-pm | lptn | rotor/mse | indistinguishable | indistinguishable | yes |
| v3d-rpos-hust10 / oracle-pm | lptn | rotor/linf | better | better | yes |
| v3d-rpos-hust10 / oracle-pm | lptn | active_wind/mse | better | better | yes |
| v3d-rpos-hust10 / oracle-pm | lptn | active_wind/linf | better | better | yes |
| v3d-rpos-hust10 / oracle-pm | lptn | stator/mse | better | better | yes |
| v3d-rpos-hust10 / oracle-pm | lptn | stator/linf | better | better | yes |
| v3d-rpos-hust4 / oracle | paper | rotor/mse | better | better | yes |
| v3d-rpos-hust4 / oracle | paper | rotor/linf | better | better | yes |
| v3d-rpos-hust4 / oracle | paper | active_wind/mse | better | better | yes |
| v3d-rpos-hust4 / oracle | paper | active_wind/linf | better | better | yes |
| v3d-rpos-hust4 / oracle | lptn | rotor/mse | better | better | yes |
| v3d-rpos-hust4 / oracle | lptn | rotor/linf | better | better | yes |
| v3d-rpos-hust4 / oracle | lptn | active_wind/mse | better | better | yes |
| v3d-rpos-hust4 / oracle | lptn | active_wind/linf | better | better | yes |
| v3d-rpos-hust4 / cold | paper | rotor/mse | indistinguishable | indistinguishable | yes |
| v3d-rpos-hust4 / cold | paper | rotor/linf | worse | worse | yes |
| v3d-rpos-hust4 / cold | paper | active_wind/mse | better | better | yes |
| v3d-rpos-hust4 / cold | paper | active_wind/linf | worse | worse | yes |
| v3d-rpos-hust4 / cold | lptn | rotor/mse | better | better | yes |
| v3d-rpos-hust4 / cold | lptn | rotor/linf | better | better | yes |
| v3d-rpos-hust4 / cold | lptn | active_wind/mse | better | better | yes |
| v3d-rpos-hust4 / cold | lptn | active_wind/linf | better | better | yes |
| v3d-rpos-hust4 / oracle-pm | paper | rotor/mse | better | better | yes |
| v3d-rpos-hust4 / oracle-pm | paper | rotor/linf | better | better | yes |
| v3d-rpos-hust4 / oracle-pm | paper | active_wind/mse | better | better | yes |
| v3d-rpos-hust4 / oracle-pm | paper | active_wind/linf | better | better | yes |
| v3d-rpos-hust4 / oracle-pm | lptn | rotor/mse | better | better | yes |
| v3d-rpos-hust4 / oracle-pm | lptn | rotor/linf | better | better | yes |
| v3d-rpos-hust4 / oracle-pm | lptn | active_wind/mse | better | better | yes |
| v3d-rpos-hust4 / oracle-pm | lptn | active_wind/linf | better | better | yes |
| v3d-rpos-rwth-S1S3 / oracle | TNN-VN mean | mae | better | better | yes |
| v3d-rpos-rwth-S1S3 / oracle | TNN-VN mean | rmse | better | better | yes |
| v3d-rpos-rwth-S1S3 / oracle | TNN-VN mean | linf | better | better | yes |
| v3d-rpos-rwth-S1S3 / oracle | grey-box LPTN | mae | better | better | yes |
| v3d-rpos-rwth-S1S3 / oracle | grey-box LPTN | rmse | better | better | yes |
| v3d-rpos-rwth-S1S3 / oracle | grey-box LPTN | linf | better | better | yes |

Rules: tab:transfer verdicts and the section-33 words by `transfer_analysis.verdict` (better / worse only when |mean - published| exceeds the seed sd, ddof 0); tab:transferretrained by `pilot.compare` (the larger-sd rule; 'better' = the baseline lower than SFAN v3d; 'indistinguishable' printed as 'tie'); the innovation column against the GRU columns by `18_rwth_anchoring.larger_sd_verdict`; bold by the captions' rule. The submitted cells are copied from `paper/symmetry/main.tex`.
