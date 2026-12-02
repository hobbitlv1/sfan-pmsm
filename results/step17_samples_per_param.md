# Step 17: training samples per parameter

Written by `scripts/17_samples_per_param.py` (deterministic; no model, no prediction, no metric read). Training rows from `measures_v2.csv` (1,330,816 rows, 69 sessions, one row = one 2-Hz sample), folds from configs/data.yaml folds via thermal.data.splits.make_fold (train = every other session). Hours = rows / 2 / 3,600. Samples per parameter = training rows / effective parameters (a 0.25-Hz model: rows / 8, its 8-sample block means), rounded half up.

**Caveats (carried with these numbers wherever they appear).**

1. The 2-Hz rows are strongly autocorrelated, so they are not independent samples: the independent unit is the session (62 / 63 / 66 / 59 training sessions on folds C / A' / B' / D). Samples per parameter is a size ratio, not a count of independent observations.
2. The published models were trained on the complement of their own test sets, which may differ from our training split of the same fold by a validation session (ours holds the fold's validation and HPO sessions out of training); their ratios are computed with our fold's training rows.

**Table S1. Training data per fold**

| fold | test | val | HPO | training sessions | training rows | hours |
| --- | --- | --- | --- | ---: | ---: | ---: |
| C | 16, 20, 48, 53, 60 | 71 | 58 | 62 | 1,149,194 | 159.6 |
| A' | 60, 62, 74 | 58, 65, 72 | – | 63 | 1,178,135 | 163.6 |
| B' | 65, 72 | 58 | – | 66 | 1,242,039 | 172.5 |
| D | 11, 18, 32, 41, 46, 47, 64, 73 | 71 | 58 | 59 | 1,172,107 | 162.8 |

**Table S2. Training samples per parameter** (every model on every fold's training rows; the own protocol column names the folds a model was or will be trained on)

| model | class | effective parameters | rate | own protocol | C | A' | B' | D | note |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | --- |
| SFAN v3d-rpos, rung xs (K 4, J 3, loss 8, dense 5) | ladder | 408 | 2 Hz | C, A', B' | 2,817 | 2,888 | 3,044 | 2,873 | s17-size-xs |
| SFAN v3d-rpos, rung s (K 6, J 4, loss 12, dense 8) | ladder | 775 | 2 Hz | C, A', B' | 1,483 | 1,520 | 1,603 | 1,512 | s17-size-s |
| SFAN v3d-rpos, rung m (K 8, J 4, loss 16, dense 10) | ladder | 1,097 | 2 Hz | C, A', B' | 1,048 | 1,074 | 1,132 | 1,068 | s17-size-m |
| SFAN v3d-rpos, default (K 8, J 6, loss 16, dense 10) | ladder | 1,355 | 2 Hz | C, A', B', D | 848 | 869 | 917 | 865 | v3d-rpos, the headline model (+ 443 for the f0-rest initializer, evaluated once at t = 0) |
| SFAN v3d-rpos, rung l (K 8, J 8, loss 24, dense 16) | ladder | 2,341 | 2 Hz | C, A', B' | 491 | 503 | 531 | 501 | s17-size-l |
| SFAN v3d-rpos, rung xl (K 12, J 8, loss 32, dense 24) | ladder | 4,281 | 2 Hz | C, A', B' | 268 | 275 | 290 | 274 | s17-size-xl |
| SFAN v3d-rpos, rung xxl (K 16, J 10, loss 48, dense 32) | ladder | 8,223 | 2 Hz | C, A', B' | 140 | 143 | 151 | 143 | s17-size-xxl |
| GRU retrain (hidden 83), cold start | retrained | 24,987 | 2 Hz | C, A', B' | 46 | 47 | 50 | 47 | recurrent + head; §36.14 B fixed recipe and the §36.18 search's winner (same width) |
| GRU retrain (hidden 83), oracle start | retrained | 26,564 | 2 Hz | C, A', B' | 43 | 44 | 47 | 44 | 24,987 + 1,577 start map |
| LSTM (hidden 71), cold start | retrained | 24,996 | 2 Hz | C, A', B' | 46 | 47 | 50 | 47 | §37.2 A, budget-matched to the GRU; recurrent + head |
| LSTM (hidden 71), oracle start | retrained | 27,694 | 2 Hz | C, A', B' | 41 | 43 | 45 | 42 | 24,996 + 2,698 start map ([h0; c0]) |
| raw-input TCN, cold (12 levels, kernel 3, 27 channels) | retrained | 25,627 | 2 Hz | C, A', B' | 45 | 46 | 48 | 46 | §37.2 B; receptive field 8,191 steps |
| raw-input TCN, oracle (+ 4 constant t = 0 temperature channels) | retrained | 25,951 | 2 Hz | C, A', B' | 44 | 45 | 48 | 45 | §37.2 B |
| EWMA-TCN (step 1, TPEL-style, 108 EWMA features) | retrained | 7,924 | 2 Hz | C, A', B' | 145 | 149 | 157 | 148 | 7.9 k; §37.2 C on the three folds |
| TNN port (step 1) | retrained | 506 | 2 Hz | C, A' | 2,271 | 2,328 | 2,455 | 2,316 | our port of the TNN |
| GRU, Kirchgässner dissertation 2024 | published | 24,700 | 2 Hz | C | 47 | 48 | 50 | 47 | 24.7 k as published |
| TNN, same dissertation | published | 1,800 | 2 Hz | C | 638 | 655 | 690 | 651 | 1.8 k as published |
| stateless TCN, same dissertation | published | 49,000 | 2 Hz | C | 23 | 24 | 25 | 24 | 49 k as published |
| TNN with hyper-parameter search, EAAI 2023 | published | 1,500 | 2 Hz | A' | 766 | 785 | 828 | 781 | 1.5 k as published |
| TNN small, same paper | published | 64 | 2 Hz | A' | 17,956 | 18,408 | 19,407 | 18,314 | 64 as published |
| pfNDM, IEEE TVT 2025 | published | 15,200 | 0.25 Hz | B' | 9 | 10 | 10 | 10 | 15.2 k as published; trained at 0.25 Hz |
| complexNDM, arXiv 2511.16093 | published | 8,000 | 2 Hz | B' | 144 | 147 | 155 | 147 | 8 k as published; counted at 2 Hz |

Not listed: the random forest and gradient boosting of §37.2 D (their size column is the number of leaves, known only after the fits) and the LSTM search widths 55 / 110 of §37.2 A (15,844 / 55,884 parameters; the selected width is known after the search).

Training sessions, fold C (62): 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19, 21, 23, 24, 26, 27, 29, 30, 31, 32, 36, 41, 42, 43, 44, 45, 46, 47, 49, 50, 51, 52, 54, 55, 56, 57, 59, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 72, 73, 74, 75, 76, 78, 79, 80, 81.

Training sessions, fold A' (63): 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 23, 24, 26, 27, 29, 30, 31, 32, 36, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 59, 61, 63, 64, 66, 67, 68, 69, 70, 71, 73, 75, 76, 78, 79, 80, 81.

Training sessions, fold B' (66): 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 23, 24, 26, 27, 29, 30, 31, 32, 36, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 59, 60, 61, 62, 63, 64, 66, 67, 68, 69, 70, 71, 73, 74, 75, 76, 78, 79, 80, 81.

Training sessions, fold D (59): 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17, 19, 20, 21, 23, 24, 26, 27, 29, 30, 31, 36, 42, 43, 44, 45, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 59, 60, 61, 62, 63, 65, 66, 67, 68, 69, 70, 72, 74, 75, 76, 78, 79, 80, 81.
