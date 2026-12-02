# Step 25: the upper bound, submitted records beside the headline-form record

Written by `scripts/25_headline_bound.py compare`; difference = new minus submitted, computed from the stored values. Values printed with the digits of the paper (kelvin two decimals, percent and minutes one decimal); the full stored values are in `reports/step25_headline_bound_compare.json`. The fold-C rows come from `q95` of the submitted record and `fold_c.q95` of the new one; the A' and B' rows from `offset_transfer.results.<fold>.<init>@<alpha>.<q95-head variant>.all` and `transfer.results.<fold>.<init>@<alpha>.all`.

- submitted record `reports/step5b_q.json` (sha256 200f5b4174a57099006208853a7ca0a2a84902ca9d144be5ccc4b8a571a3cb1b)
- submitted_transfer record `reports/step9a_tables.json` (sha256 66ddc9631ad37bbbabce43c58caf67db93fa3484a374c6fd3d8671dbc1caae0b)
- new record `reports/step25_headline_bound.json` (sha256 e6abe027457d4a0f9cbc49cfb51dfeded9d705825ef3e536f60e9ffe22003570)

The check on the submitted records (`submitted_check`): every number it compares with the paper is reproduced from the two submitted records.


## fold C, known state

| item | unit | submitted | new | difference |
|---|---|---|---|---|
| offset c_conf, alpha 0.10 | K | 3.80 | 3.85 | +0.05 |
| pooled out-of-fold scores n, alpha 0.10 | count | 64 | 64 | +0 |
| order statistic k, alpha 0.10 | count | 59 | 59 | +0 |
| offset c_conf, alpha 0.05 | K | 4.42 | 4.55 | +0.12 |
| pooled out-of-fold scores n, alpha 0.05 | count | 64 | 64 | +0 |
| order statistic k, alpha 0.05 | count | 62 | 62 | +0 |
| sessions with no valid score (null in modes.max.scores) | count | 0 | 0 | +0 |
| their ids | ids | none | none | only submitted: none; only new: none |
| alpha 0.10: coverage, mean over seeds | % (difference in points) | 100.0 | 100.0 | +0.0 |
| alpha 0.10: lowest session coverage | % (difference in points) | 100.0 | 100.0 | +0.0 |
| alpha 0.10: mean margin, mean over seeds | K | 5.32 | 5.38 | +0.06 |
| alpha 0.10: sessions violated | count | 0 | 0 | +0 |
| alpha 0.10: session evaluations | count | 15 | 15 | +0 |
| alpha 0.10: largest violation per seed | K | 0.00, 0.00, 0.00 | 0.00, 0.00, 0.00 | +0.00, +0.00, +0.00 |
| alpha 0.10: longest violation | s | 0.0 | 0.0 | +0.0 |
| alpha 0.10: longest violation | min | 0.0 | 0.0 | +0.0 |
| alpha 0.10: violated (seed, session) pairs of the calibrated bound | seed/session | none | none | only submitted: none; only new: none |
| alpha 0.10: cross-validation-plus, sessions violated | count | 0 | 0 | +0 |
| alpha 0.10: cross-validation-plus, sessions | count | 5 | 5 | +0 |
| alpha 0.10: cross-validation-plus, violation episodes per session | session: episodes | 16: 0, 20: 0, 48: 0, 53: 0, 60: 0 | 16: 0, 20: 0, 48: 0, 53: 0, 60: 0 | 16: +0, 20: +0, 48: +0, 53: +0, 60: +0 |

## fold C, cold start, 20-min burn-in

| item | unit | submitted | new | difference |
|---|---|---|---|---|
| offset c_conf, alpha 0.10 | K | 2.80 | 2.75 | -0.05 |
| pooled out-of-fold scores n, alpha 0.10 | count | 62 | 62 | +0 |
| order statistic k, alpha 0.10 | count | 57 | 57 | +0 |
| offset c_conf, alpha 0.05 | K | 3.57 | 3.48 | -0.09 |
| pooled out-of-fold scores n, alpha 0.05 | count | 62 | 62 | +0 |
| order statistic k, alpha 0.05 | count | 60 | 60 | +0 |
| sessions with no valid score (null in modes.max.scores) | count | 2 | 2 | +0 |
| their ids | ids | 46, 47 | 46, 47 | only submitted: none; only new: none |
| alpha 0.10: coverage, mean over seeds | % (difference in points) | 98.7 | 98.6 | -0.1 |
| alpha 0.10: lowest session coverage | % (difference in points) | 94.2 | 93.4 | -0.8 |
| alpha 0.10: mean margin, mean over seeds | K | 4.28 | 4.22 | -0.05 |
| alpha 0.10: sessions violated | count | 3 | 3 | +0 |
| alpha 0.10: session evaluations | count | 15 | 15 | +0 |
| alpha 0.10: largest violation per seed | K | 4.44, 4.27, 4.54 | 4.47, 4.16, 4.67 | +0.03, -0.11, +0.13 |
| alpha 0.10: longest violation | s | 789.0 | 821.0 | +32.0 |
| alpha 0.10: longest violation | min | 13.2 | 13.7 | +0.5 |
| alpha 0.10: violated (seed, session) pairs of the calibrated bound | seed/session | s0/53: 11 episodes, 4.44 K; s1/53: 18 episodes, 4.27 K; s2/53: 30 episodes, 4.54 K | s0/53: 15 episodes, 4.47 K; s1/53: 17 episodes, 4.16 K; s2/53: 26 episodes, 4.67 K | only submitted: none; only new: none |
| alpha 0.10: cross-validation-plus, sessions violated | count | 1 | 1 | +0 |
| alpha 0.10: cross-validation-plus, sessions | count | 5 | 5 | +0 |
| alpha 0.10: cross-validation-plus, violation episodes per session | session: episodes | 16: 0, 20: 0, 48: 0, 53: 29, 60: 0 | 16: 0, 20: 0, 48: 0, 53: 19, 60: 0 | 16: +0, 20: +0, 48: +0, 53: -10, 60: +0 |

## fold A', known state, alpha 0.10 (the fold-C offset)

| item | unit | submitted | new | difference |
|---|---|---|---|---|
| sessions violated | count | 0 | 0 | +0 |
| session evaluations | count | 9 | 9 | +0 |
| mean margin | K | 5.47 | 5.54 | +0.07 |
| largest violation | K | 0.00 | 0.00 | +0.00 |
| longest violation | s | 0.0 | 0.0 | +0.0 |
| longest violation | min | 0.0 | 0.0 | +0.0 |
| violated (seed, session) pairs | session/seed | none | none | only submitted: none; only new: none |

## fold A', known state, alpha 0.05 (the fold-C offset)

| item | unit | submitted | new | difference |
|---|---|---|---|---|
| sessions violated | count | 0 | 0 | +0 |
| session evaluations | count | 9 | 9 | +0 |
| mean margin | K | 6.09 | 6.23 | +0.14 |
| largest violation | K | 0.00 | 0.00 | +0.00 |
| longest violation | s | 0.0 | 0.0 | +0.0 |
| longest violation | min | 0.0 | 0.0 | +0.0 |
| violated (seed, session) pairs | session/seed | none | none | only submitted: none; only new: none |

## fold A', cold start, 20-min burn-in, alpha 0.10 (the fold-C offset)

| item | unit | submitted | new | difference |
|---|---|---|---|---|
| sessions violated | count | 0 | 0 | +0 |
| session evaluations | count | 9 | 9 | +0 |
| mean margin | K | 4.48 | 4.44 | -0.04 |
| largest violation | K | 0.00 | 0.00 | +0.00 |
| longest violation | s | 0.0 | 0.0 | +0.0 |
| longest violation | min | 0.0 | 0.0 | +0.0 |
| violated (seed, session) pairs | session/seed | none | none | only submitted: none; only new: none |

## fold A', cold start, 20-min burn-in, alpha 0.05 (the fold-C offset)

| item | unit | submitted | new | difference |
|---|---|---|---|---|
| sessions violated | count | 0 | 0 | +0 |
| session evaluations | count | 9 | 9 | +0 |
| mean margin | K | 5.25 | 5.17 | -0.08 |
| largest violation | K | 0.00 | 0.00 | +0.00 |
| longest violation | s | 0.0 | 0.0 | +0.0 |
| longest violation | min | 0.0 | 0.0 | +0.0 |
| violated (seed, session) pairs | session/seed | none | none | only submitted: none; only new: none |

## fold B', known state, alpha 0.10 (the fold-C offset)

| item | unit | submitted | new | difference |
|---|---|---|---|---|
| sessions violated | count | 0 | 0 | +0 |
| session evaluations | count | 6 | 6 | +0 |
| mean margin | K | 5.14 | 5.19 | +0.05 |
| largest violation | K | 0.00 | 0.00 | +0.00 |
| longest violation | s | 0.0 | 0.0 | +0.0 |
| longest violation | min | 0.0 | 0.0 | +0.0 |
| violated (seed, session) pairs | session/seed | none | none | only submitted: none; only new: none |

## fold B', known state, alpha 0.05 (the fold-C offset)

| item | unit | submitted | new | difference |
|---|---|---|---|---|
| sessions violated | count | 0 | 0 | +0 |
| session evaluations | count | 6 | 6 | +0 |
| mean margin | K | 5.76 | 5.88 | +0.12 |
| largest violation | K | 0.00 | 0.00 | +0.00 |
| longest violation | s | 0.0 | 0.0 | +0.0 |
| longest violation | min | 0.0 | 0.0 | +0.0 |
| violated (seed, session) pairs | session/seed | none | none | only submitted: none; only new: none |

## fold B', cold start, 20-min burn-in, alpha 0.10 (the fold-C offset)

| item | unit | submitted | new | difference |
|---|---|---|---|---|
| sessions violated | count | 3 | 3 | +0 |
| session evaluations | count | 6 | 6 | +0 |
| mean margin | K | 4.13 | 4.08 | -0.05 |
| largest violation | K | 0.88 | 0.97 | +0.08 |
| longest violation | s | 59.5 | 85.0 | +25.5 |
| longest violation | min | 1.0 | 1.4 | +0.4 |
| violated (seed, session) pairs | session/seed | 72/s0, 72/s1, 72/s2 | 72/s0, 72/s1, 72/s2 | only submitted: none; only new: none |

## fold B', cold start, 20-min burn-in, alpha 0.05 (the fold-C offset)

| item | unit | submitted | new | difference |
|---|---|---|---|---|
| sessions violated | count | 1 | 2 | +1 |
| session evaluations | count | 6 | 6 | +0 |
| mean margin | K | 4.90 | 4.80 | -0.10 |
| largest violation | K | 0.12 | 0.24 | +0.13 |
| longest violation | s | 0.5 | 0.5 | +0.0 |
| longest violation | min | 0.0 | 0.0 | +0.0 |
| violated (seed, session) pairs | session/seed | 72/s0 | 72/s0, 72/s2 | only submitted: none; only new: 72/s2 |

## the paper's sums, known state, alpha 0.10, three folds

| item | unit | submitted | new | difference |
|---|---|---|---|---|
| sessions violated over the three folds (paper: 0) | count | 0 | 0 | +0 |
| session evaluations over the three folds (paper: 30) | count | 30 | 30 | +0 |
| smallest of the three folds' mean margins (paper: 5.1) | K | 5.14 | 5.19 | +0.05 |
| largest of the three folds' mean margins (paper: 5.5) | K | 5.47 | 5.54 | +0.07 |
| the range printed with one decimal (paper: 5.1--5.5) | K | 5.1--5.5 | 5.2--5.5 | n/a |

## Test sessions of A' and B' in the fold-C calibration pool (`fold_c.cv_groups` of the new record)

| fold | session | calibration group |
|---|---|---|
| A' | 60 | not in the pool |
| A' | 62 | 4 |
| A' | 74 | 0 |
| B' | 65 | 1 |
| B' | 72 | 3 |
