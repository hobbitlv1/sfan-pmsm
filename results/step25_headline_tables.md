# Step 25: the comparison table and the start-rule table of the headline form (v3d-rpos)

Collected on host `windows-pc` by `scripts/25_headline_tables.py collect`. Arithmetic on reads already made: no model was evaluated, no test session was read anew. Declared start (f0-rest): folds C and A' from `reports/step17_size_ladder.json` (reference rung), fold B' from `reports/step25_headline_bprime.json`. lsq and cold: the stored folders of the headline runs, fold C under `reports/runs`, folds A' and B' under `reports/runs_minep800`. Seed mean +- sd in the population form (ddof 0). New cells are printed with the decimals of the submitted cell; the submitted cell (`v3d-v1`, another model form) is shown beside each for orientation only.

## 1. Comparison with published models (tab:sota)

### Fold C

| metric | published (lowest in the row) | f0-rest, new | f0-rest, submitted | lsq, new | lsq, submitted | verdict expected / got |
| --- | --- | --- | --- | --- | --- | --- |
| rotor MSE [K^2] | GRU and TNN (dissertation, both 2.2): 2.2 | **0.49 +- 0.05** | **0.50 +- 0.06** | 0.81 [0.64, 0.98] | 0.80 [0.66, 0.94] | lower / lower |
| rotor worst case L-inf [K] | GRU (dissertation): 4.1 | **3.25 +- 0.23** | **3.30 +- 0.11** | 7.02 [3.10, 10.94] | 7.11 [4.12, 10.11] | lower / lower |
| four-target MSE [K^2] | GRU (dissertation): 1.15 | **0.58 +- 0.05** | **0.58 +- 0.05** | 0.69 [0.53, 0.85] | 0.69 [0.52, 0.86] | lower / lower |
| four-target worst case L-inf [K] | GRU (dissertation): 5.46 | 5.05 +- 0.42 | **5.02 +- 0.29** | 7.47 [5.41, 9.53] | 7.14 [4.26, 10.03] | tie / tie |

Verdict words got: rotor MSE lower, rotor worst case lower, four-target MSE lower, four-target worst case tie. Expected: rotor MSE lower, rotor worst case lower, four-target MSE lower, four-target worst case tie (**AGREES**). Submitted sentence: "lower on all four metrics."

### Fold A'

| metric | published (lowest in the row) | f0-rest, new | f0-rest, submitted | lsq, new | lsq, submitted | verdict expected / got |
| --- | --- | --- | --- | --- | --- | --- |
| rotor MSE [K^2] | OLTEM (table value, text 3.63): 3.77 | **1.07 +- 0.05** | **1.02 +- 0.07** | 1.03 [0.86, 1.20] | 0.99 [0.79, 1.19] | lower / lower |
| rotor worst case L-inf [K] | OLTEM (table value, text 5.83): 5.7 | **5.52 +- 0.15** | 5.67 +- 0.19 | 5.51 [5.04, 5.97] | 5.65 [5.07, 6.23] | lower / lower |
| four-target MSE [K^2] | OLS, loss features: 2.68 | **0.95 +- 0.04** | **0.94 +- 0.04** | 0.96 [0.85, 1.07] | 0.95 [0.83, 1.07] | lower / lower |
| four-target worst case L-inf [K] | TNN small: 5.84 | **5.55 +- 0.19** | 5.67 +- 0.19 | 5.56 [4.89, 6.22] | 5.65 [5.07, 6.23] | lower / lower |

Verdict words got: rotor MSE lower, rotor worst case lower, four-target MSE lower, four-target worst case lower. Expected: rotor MSE lower, rotor worst case lower, four-target MSE lower, four-target worst case lower (**AGREES**). Submitted sentence: "MSE lower (rotor and four-target), worst case tie (both)."

### Fold B'

| metric | published (lowest in the row) | f0-rest, new | f0-rest, submitted | lsq, new | lsq, submitted | verdict expected / got |
| --- | --- | --- | --- | --- | --- | --- |
| four-target MSE [K^2] | pfNDM: 0.903 +- 0.13 | 0.808 +- 0.013 | 0.810 +- 0.019 | 0.776 [0.758, 0.795] | 0.773 [0.733, 0.814] | point / point |
| four-target worst case L-inf [K] | complexNDM: 5.63 +- 0.63 | **4.80 +- 0.20** | **4.69 +- 0.25** | 4.80 [4.18, 5.42] | 4.69 [3.92, 5.46] | lower / lower |
| window protocol, MSE [K^2] / L-inf [K] | pfNDM in its own window protocol, 0.903 / 6.59 | 0.829 +- 0.082 / 6.90 +- 0.57 | 0.798 +- 0.045 / 7.12 +- 0.26 | 0.761 +- 0.008 / 4.80 +- 0.20 | 0.756 +- 0.018 / 4.69 +- 0.25 | none / none |

Verdict words got: four-target MSE point, four-target worst case lower, window protocol none. Expected: four-target MSE point, four-target worst case lower, window protocol none (**AGREES**). Submitted sentence: "MSE point, worst case lower, window protocol none."

### Note b: session-bootstrap 95 % intervals of the lsq MSE cells

| fold | metric | new | submitted |
| --- | --- | --- | --- |
| C | rotor MSE [K^2] | 0.45--1.11 | 0.46--1.07 |
| C | four-target MSE [K^2] | 0.56--0.80 | 0.58--0.79 |
| A' | rotor MSE [K^2] | 0.47--1.86 | 0.42--1.82 |
| A' | four-target MSE [K^2] | 0.65--1.34 | 0.64--1.35 |
| B' | four-target MSE [K^2] | 0.720--0.924 | 0.713--0.931 |

Bold (caption of tab:sota): the lower value where the difference exceeds the seed spread. Ties and point-estimate margins inside a published spread are not marked. The lsq column is never marked.

## 2. Verdicts in full (on the unrounded m and s, P as printed, margin = P - m)

| fold | metric | comparator | m | s | P | p | margin | verdict | inside p | bold | expected | agrees |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- | --- |
| C | rotor MSE [K^2] | GRU and TNN (dissertation, both 2.2) | 0.4940 | 0.0516 | 2.2 | - | 1.7060 | **lower** | - | f0-rest | lower | yes |
| C | rotor worst case L-inf [K] | GRU (dissertation) | 3.2539 | 0.2309 | 4.1 | - | 0.8461 | **lower** | - | f0-rest | lower | yes |
| C | four-target MSE [K^2] | GRU (dissertation) | 0.5791 | 0.0466 | 1.15 | - | 0.5709 | **lower** | - | f0-rest | lower | yes |
| C | four-target worst case L-inf [K] | GRU (dissertation) | 5.0506 | 0.4231 | 5.46 | - | 0.4094 | **tie** | - | - | tie | yes |
| A' | rotor MSE [K^2] | OLTEM (table value, text 3.63) | 1.0684 | 0.0476 | 3.77 | - | 2.7016 | **lower** | - | f0-rest | lower | yes |
| A' | rotor worst case L-inf [K] | OLTEM (table value, text 5.83) | 5.5201 | 0.1516 | 5.7 | - | 0.1799 | **lower** | - | f0-rest | lower | yes |
| A' | four-target MSE [K^2] | OLS, loss features | 0.9505 | 0.0396 | 2.68 | - | 1.7295 | **lower** | - | f0-rest | lower | yes |
| A' | four-target worst case L-inf [K] | TNN small | 5.5531 | 0.1949 | 5.84 | - | 0.2869 | **lower** | - | f0-rest | lower | yes |
| B' | four-target MSE [K^2] | pfNDM | 0.8077 | 0.0130 | 0.903 | 0.13 | 0.0953 | **point** | yes | - | point | yes |
| B' | four-target worst case L-inf [K] | complexNDM | 4.8013 | 0.2041 | 5.63 | 0.63 | 0.8287 | **lower** | no | f0-rest | lower | yes |
| B' | window protocol, MSE [K^2] / L-inf [K] | pfNDM in its own window protocol, 0.903 / 6.59 | - | - | - | - | - | **none** | - | - | none | yes |

Rule: the window protocol is "none" before any margin is computed; |margin| <= s is "tie" (precedence over the rules below); margin > s is "point" if margin <= p, else "lower"; margin < -s is "higher". The expected words are a check, never forced.

## 3. Start-rule table (tab:rules), rows declared start, lsq and cold

### Rotor (pm), 2 Hz

| rule |  | C: MSE | C: L-inf | A': MSE | A': L-inf | B': MSE | B': L-inf |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| f0-rest (declared) | new | 0.49 +- 0.05 | 3.25 +- 0.23 | 1.07 +- 0.05 | 5.52 +- 0.15 | 0.76 +- 0.09 | 4.40 +- 0.09 |
|  | submitted | 0.50 +- 0.06 | 3.30 +- 0.11 | 1.02 +- 0.07 | 5.67 +- 0.19 | 0.74 +- 0.08 | 4.28 +- 0.17 |
| lsq (least-squares fit) | new | 0.81 +- 0.06 | 7.02 +- 1.29 | 1.03 +- 0.06 | 5.51 +- 0.15 | 0.79 +- 0.07 | 4.96 +- 0.14 |
|  | submitted | 0.80 +- 0.05 | 7.11 +- 0.99 | 0.99 +- 0.07 | 5.65 +- 0.19 | 0.77 +- 0.06 | 4.96 +- 0.22 |
| cold (no stored state) | new | 7.88 +- 0.20 | 30.53 +- 0.06 | 1.60 +- 0.08 | 9.67 +- 0.41 | 3.17 +- 0.15 | 12.15 +- 0.17 |
|  | submitted | 7.88 +- 0.19 | 30.56 +- 0.05 | 1.52 +- 0.09 | 9.61 +- 0.32 | 3.12 +- 0.13 | 12.08 +- 0.24 |

### Four targets, B' at 0.25 Hz

| rule |  | C: MSE | C: L-inf | A': MSE | A': L-inf | B': MSE | B': L-inf |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| f0-rest (declared) | new | 0.58 +- 0.05 | 5.05 +- 0.42 | 0.95 +- 0.04 | 5.55 +- 0.19 | 0.808 +- 0.013 | 4.80 +- 0.20 |
|  | submitted | 0.58 +- 0.05 | 5.02 +- 0.29 | 0.94 +- 0.04 | 5.67 +- 0.19 | 0.810 +- 0.019 | 4.69 +- 0.25 |
| lsq (least-squares fit) | new | 0.69 +- 0.05 | 7.47 +- 0.68 | 0.96 +- 0.04 | 5.56 +- 0.22 | 0.776 +- 0.006 | 4.80 +- 0.20 |
|  | submitted | 0.69 +- 0.06 | 7.14 +- 0.95 | 0.95 +- 0.04 | 5.65 +- 0.19 | 0.773 +- 0.013 | 4.69 +- 0.25 |
| cold (no stored state) | new | 2.64 +- 0.08 | 30.53 +- 0.06 | 1.22 +- 0.02 | 12.16 +- 0.15 | 1.47 +- 0.01 | 10.27 +- 0.17 |
|  | submitted | 2.64 +- 0.07 | 30.56 +- 0.05 | 1.20 +- 0.03 | 12.13 +- 0.15 | 1.46 +- 0.02 | 10.20 +- 0.24 |

Not collected: the two post hoc rows of tab:rules (all states steady, rotor-only fit) keep their submitted numbers with the label of the signed-residue form.

## 4. Cross-check: the per-seed lsq and cold numbers read here against the records that hold them

Status: **MATCH** (88 values compared, largest difference 0.000000000, tolerance 0.0005).

* ladder row sfan__v3d-rpos__B_prime__oracle__dg-slew1__s0 (seed 0, epochs_run 330): another run, not compared
* ladder row sfan__v3d-rpos__B_prime__cold__dg-slew1__s0 (seed 0, epochs_run 330): another run, not compared

## 5. Missing cells

None.

## 6. Sources

| cell | source | function |
| --- | --- | --- |
| sota.C.f0-rest.pm_mse | file: reports/step17_size_ladder.json, keys: ['folds.C.rungs.default.per_seed[f0-rest].pooled_mse'] | scripts/17_size_ladder.py read -> thermal.eval.size_ladder.read (ensemble.headline_row, split test); seeds by 11_start_rule.ms (ddof 0) |
| sota.C.lsq.pm_mse | root: reports/runs, folders: ['sfan__v3d-rpos__C__oracle__dg-slew1__s0', 'sfan__v3d-rpos__C__oracle__dg-slew1__s1', 'sfan__v3d-rpos__C__oracle__dg-slew1__s2'], rate: 2 Hz, target: pm, key: pooled_mse | preds.npz -> ensemble.load_preds, 09_collect_results._rate, ensemble.error_stats, ensemble.pooled, ensemble.seed_ci: the body of 09_collect_results.stats_section |
| sota.C.f0-rest.pm_linf | file: reports/step17_size_ladder.json, keys: ['folds.C.rungs.default.per_seed[f0-rest].linf_max'] | scripts/17_size_ladder.py read -> thermal.eval.size_ladder.read (ensemble.headline_row, split test); seeds by 11_start_rule.ms (ddof 0) |
| sota.C.lsq.pm_linf | root: reports/runs, folders: ['sfan__v3d-rpos__C__oracle__dg-slew1__s0', 'sfan__v3d-rpos__C__oracle__dg-slew1__s1', 'sfan__v3d-rpos__C__oracle__dg-slew1__s2'], rate: 2 Hz, target: pm, key: linf | preds.npz -> ensemble.load_preds, 09_collect_results._rate, ensemble.error_stats, ensemble.pooled, ensemble.seed_ci: the body of 09_collect_results.stats_section |
| sota.C.f0-rest.t4_mse | file: reports/step17_size_ladder.json, keys: ['folds.C.rungs.default.per_seed[f0-rest].t4_pooled_mse'] | scripts/17_size_ladder.py read -> thermal.eval.size_ladder.read (ensemble.headline_row, split test); seeds by 11_start_rule.ms (ddof 0) |
| sota.C.lsq.t4_mse | root: reports/runs, folders: ['sfan__v3d-rpos__C__oracle__dg-slew1__s0', 'sfan__v3d-rpos__C__oracle__dg-slew1__s1', 'sfan__v3d-rpos__C__oracle__dg-slew1__s2'], rate: 2 Hz, target: t4, key: pooled_mse | preds.npz -> ensemble.load_preds, 09_collect_results._rate, ensemble.error_stats, ensemble.pooled, ensemble.seed_ci: the body of 09_collect_results.stats_section |
| sota.C.f0-rest.t4_linf | file: reports/step17_size_ladder.json, keys: ['folds.C.rungs.default.per_seed[f0-rest].t4_linf_max'] | scripts/17_size_ladder.py read -> thermal.eval.size_ladder.read (ensemble.headline_row, split test); seeds by 11_start_rule.ms (ddof 0) |
| sota.C.lsq.t4_linf | root: reports/runs, folders: ['sfan__v3d-rpos__C__oracle__dg-slew1__s0', 'sfan__v3d-rpos__C__oracle__dg-slew1__s1', 'sfan__v3d-rpos__C__oracle__dg-slew1__s2'], rate: 2 Hz, target: t4, key: linf | preds.npz -> ensemble.load_preds, 09_collect_results._rate, ensemble.error_stats, ensemble.pooled, ensemble.seed_ci: the body of 09_collect_results.stats_section |
| sota.A_prime.f0-rest.pm_mse | file: reports/step17_size_ladder.json, keys: ['folds.A_prime.rungs.default.per_seed[f0-rest].pooled_mse'] | scripts/17_size_ladder.py read -> thermal.eval.size_ladder.read (ensemble.headline_row, split test); seeds by 11_start_rule.ms (ddof 0) |
| sota.A_prime.lsq.pm_mse | root: reports/runs_minep800, folders: ['sfan__v3d-rpos__A_prime__oracle__dg-slew1__s0', 'sfan__v3d-rpos__A_prime__oracle__dg-slew1__s1', 'sfan__v3d-rpos__A_prime__oracle__dg-slew1__s2'], rate: 2 Hz, target: pm, key: pooled_mse | preds.npz -> ensemble.load_preds, 09_collect_results._rate, ensemble.error_stats, ensemble.pooled, ensemble.seed_ci: the body of 09_collect_results.stats_section |
| sota.A_prime.f0-rest.pm_linf | file: reports/step17_size_ladder.json, keys: ['folds.A_prime.rungs.default.per_seed[f0-rest].linf_max'] | scripts/17_size_ladder.py read -> thermal.eval.size_ladder.read (ensemble.headline_row, split test); seeds by 11_start_rule.ms (ddof 0) |
| sota.A_prime.lsq.pm_linf | root: reports/runs_minep800, folders: ['sfan__v3d-rpos__A_prime__oracle__dg-slew1__s0', 'sfan__v3d-rpos__A_prime__oracle__dg-slew1__s1', 'sfan__v3d-rpos__A_prime__oracle__dg-slew1__s2'], rate: 2 Hz, target: pm, key: linf | preds.npz -> ensemble.load_preds, 09_collect_results._rate, ensemble.error_stats, ensemble.pooled, ensemble.seed_ci: the body of 09_collect_results.stats_section |
| sota.A_prime.f0-rest.t4_mse | file: reports/step17_size_ladder.json, keys: ['folds.A_prime.rungs.default.per_seed[f0-rest].t4_pooled_mse'] | scripts/17_size_ladder.py read -> thermal.eval.size_ladder.read (ensemble.headline_row, split test); seeds by 11_start_rule.ms (ddof 0) |
| sota.A_prime.lsq.t4_mse | root: reports/runs_minep800, folders: ['sfan__v3d-rpos__A_prime__oracle__dg-slew1__s0', 'sfan__v3d-rpos__A_prime__oracle__dg-slew1__s1', 'sfan__v3d-rpos__A_prime__oracle__dg-slew1__s2'], rate: 2 Hz, target: t4, key: pooled_mse | preds.npz -> ensemble.load_preds, 09_collect_results._rate, ensemble.error_stats, ensemble.pooled, ensemble.seed_ci: the body of 09_collect_results.stats_section |
| sota.A_prime.f0-rest.t4_linf | file: reports/step17_size_ladder.json, keys: ['folds.A_prime.rungs.default.per_seed[f0-rest].t4_linf_max'] | scripts/17_size_ladder.py read -> thermal.eval.size_ladder.read (ensemble.headline_row, split test); seeds by 11_start_rule.ms (ddof 0) |
| sota.A_prime.lsq.t4_linf | root: reports/runs_minep800, folders: ['sfan__v3d-rpos__A_prime__oracle__dg-slew1__s0', 'sfan__v3d-rpos__A_prime__oracle__dg-slew1__s1', 'sfan__v3d-rpos__A_prime__oracle__dg-slew1__s2'], rate: 2 Hz, target: t4, key: linf | preds.npz -> ensemble.load_preds, 09_collect_results._rate, ensemble.error_stats, ensemble.pooled, ensemble.seed_ci: the body of 09_collect_results.stats_section |
| sota.B_prime.f0-rest.t4_mse | file: reports/step25_headline_bprime.json, keys: ['t4_mse_025hz'] | scripts/25_headline_bprime_read.py read (ensemble.headline_row, splits test and test@0.25Hz); seeds by 11_start_rule.ms (ddof 0) |
| sota.B_prime.lsq.t4_mse | root: reports/runs_minep800, folders: ['sfan__v3d-rpos__B_prime__oracle__dg-slew1__s0', 'sfan__v3d-rpos__B_prime__oracle__dg-slew1__s1', 'sfan__v3d-rpos__B_prime__oracle__dg-slew1__s2'], rate: 0.25 Hz block, target: t4, key: pooled_mse | preds.npz -> ensemble.load_preds, 09_collect_results._rate, ensemble.error_stats, ensemble.pooled, ensemble.seed_ci: the body of 09_collect_results.stats_section |
| sota.B_prime.f0-rest.t4_linf | file: reports/step25_headline_bprime.json, keys: ['t4_linf_025hz'] | scripts/25_headline_bprime_read.py read (ensemble.headline_row, splits test and test@0.25Hz); seeds by 11_start_rule.ms (ddof 0) |
| sota.B_prime.lsq.t4_linf | root: reports/runs_minep800, folders: ['sfan__v3d-rpos__B_prime__oracle__dg-slew1__s0', 'sfan__v3d-rpos__B_prime__oracle__dg-slew1__s1', 'sfan__v3d-rpos__B_prime__oracle__dg-slew1__s2'], rate: 0.25 Hz block, target: t4, key: linf | preds.npz -> ensemble.load_preds, 09_collect_results._rate, ensemble.error_stats, ensemble.pooled, ensemble.seed_ci: the body of 09_collect_results.stats_section |
| sota.B_prime.f0-rest.window | file: reports/step25_headline_bprime.json, keys: ['win_f0rest_mse_4t', 'win_f0rest_linf_4t'] | scripts/25_headline_bprime_read.py read, window_seed (11_start_rule.window_session, 09_pfndm_protocol.pooled_metrics); seeds by 11_start_rule.ms (ddof 0) |
| sota.B_prime.lsq.window | file: reports/step25_headline_bprime.json, keys: ['win_free_mse_4t', 'win_free_linf_4t'] | scripts/25_headline_bprime_read.py read, window_seed (11_start_rule.window_session, 09_pfndm_protocol.pooled_metrics); seeds by 11_start_rule.ms (ddof 0) |
| noteb.C.pm_mse | root: reports/runs, folders: ['sfan__v3d-rpos__C__oracle__dg-slew1__s0', 'sfan__v3d-rpos__C__oracle__dg-slew1__s1', 'sfan__v3d-rpos__C__oracle__dg-slew1__s2'], rate: 2 Hz, target: pm, key: pooled_mse | preds.npz -> ensemble.load_preds, 09_collect_results._rate, ensemble.error_stats, ensemble.pooled, ensemble.seed_averaged, ensemble.session_bootstrap (20,000 draws, seed 0): the body of 09_collect_results.stats_section |
| noteb.C.t4_mse | root: reports/runs, folders: ['sfan__v3d-rpos__C__oracle__dg-slew1__s0', 'sfan__v3d-rpos__C__oracle__dg-slew1__s1', 'sfan__v3d-rpos__C__oracle__dg-slew1__s2'], rate: 2 Hz, target: t4, key: pooled_mse | preds.npz -> ensemble.load_preds, 09_collect_results._rate, ensemble.error_stats, ensemble.pooled, ensemble.seed_averaged, ensemble.session_bootstrap (20,000 draws, seed 0): the body of 09_collect_results.stats_section |
| noteb.A_prime.pm_mse | root: reports/runs_minep800, folders: ['sfan__v3d-rpos__A_prime__oracle__dg-slew1__s0', 'sfan__v3d-rpos__A_prime__oracle__dg-slew1__s1', 'sfan__v3d-rpos__A_prime__oracle__dg-slew1__s2'], rate: 2 Hz, target: pm, key: pooled_mse | preds.npz -> ensemble.load_preds, 09_collect_results._rate, ensemble.error_stats, ensemble.pooled, ensemble.seed_averaged, ensemble.session_bootstrap (20,000 draws, seed 0): the body of 09_collect_results.stats_section |
| noteb.A_prime.t4_mse | root: reports/runs_minep800, folders: ['sfan__v3d-rpos__A_prime__oracle__dg-slew1__s0', 'sfan__v3d-rpos__A_prime__oracle__dg-slew1__s1', 'sfan__v3d-rpos__A_prime__oracle__dg-slew1__s2'], rate: 2 Hz, target: t4, key: pooled_mse | preds.npz -> ensemble.load_preds, 09_collect_results._rate, ensemble.error_stats, ensemble.pooled, ensemble.seed_averaged, ensemble.session_bootstrap (20,000 draws, seed 0): the body of 09_collect_results.stats_section |
| noteb.B_prime.t4_mse | root: reports/runs_minep800, folders: ['sfan__v3d-rpos__B_prime__oracle__dg-slew1__s0', 'sfan__v3d-rpos__B_prime__oracle__dg-slew1__s1', 'sfan__v3d-rpos__B_prime__oracle__dg-slew1__s2'], rate: 0.25 Hz block, target: t4, key: pooled_mse | preds.npz -> ensemble.load_preds, 09_collect_results._rate, ensemble.error_stats, ensemble.pooled, ensemble.seed_averaged, ensemble.session_bootstrap (20,000 draws, seed 0): the body of 09_collect_results.stats_section |
| rules.f0-rest.pm_mse.C | file: reports/step17_size_ladder.json, keys: ['folds.C.rungs.default.per_seed[f0-rest].pooled_mse'] | scripts/17_size_ladder.py read -> thermal.eval.size_ladder.read (ensemble.headline_row, split test); seeds by 11_start_rule.ms (ddof 0) |
| rules.f0-rest.pm_mse.A_prime | file: reports/step17_size_ladder.json, keys: ['folds.A_prime.rungs.default.per_seed[f0-rest].pooled_mse'] | scripts/17_size_ladder.py read -> thermal.eval.size_ladder.read (ensemble.headline_row, split test); seeds by 11_start_rule.ms (ddof 0) |
| rules.f0-rest.pm_mse.B_prime | file: reports/step25_headline_bprime.json, keys: ['pm_mse_2hz'] | scripts/25_headline_bprime_read.py read (ensemble.headline_row, splits test and test@0.25Hz); seeds by 11_start_rule.ms (ddof 0) |
| rules.f0-rest.pm_linf.C | file: reports/step17_size_ladder.json, keys: ['folds.C.rungs.default.per_seed[f0-rest].linf_max'] | scripts/17_size_ladder.py read -> thermal.eval.size_ladder.read (ensemble.headline_row, split test); seeds by 11_start_rule.ms (ddof 0) |
| rules.f0-rest.pm_linf.A_prime | file: reports/step17_size_ladder.json, keys: ['folds.A_prime.rungs.default.per_seed[f0-rest].linf_max'] | scripts/17_size_ladder.py read -> thermal.eval.size_ladder.read (ensemble.headline_row, split test); seeds by 11_start_rule.ms (ddof 0) |
| rules.f0-rest.pm_linf.B_prime | file: reports/step25_headline_bprime.json, keys: ['pm_linf_2hz'] | scripts/25_headline_bprime_read.py read (ensemble.headline_row, splits test and test@0.25Hz); seeds by 11_start_rule.ms (ddof 0) |
| rules.f0-rest.t4_mse.C | file: reports/step17_size_ladder.json, keys: ['folds.C.rungs.default.per_seed[f0-rest].t4_pooled_mse'] | scripts/17_size_ladder.py read -> thermal.eval.size_ladder.read (ensemble.headline_row, split test); seeds by 11_start_rule.ms (ddof 0) |
| rules.f0-rest.t4_mse.A_prime | file: reports/step17_size_ladder.json, keys: ['folds.A_prime.rungs.default.per_seed[f0-rest].t4_pooled_mse'] | scripts/17_size_ladder.py read -> thermal.eval.size_ladder.read (ensemble.headline_row, split test); seeds by 11_start_rule.ms (ddof 0) |
| rules.f0-rest.t4_mse.B_prime | file: reports/step25_headline_bprime.json, keys: ['t4_mse_025hz'] | scripts/25_headline_bprime_read.py read (ensemble.headline_row, splits test and test@0.25Hz); seeds by 11_start_rule.ms (ddof 0) |
| rules.f0-rest.t4_linf.C | file: reports/step17_size_ladder.json, keys: ['folds.C.rungs.default.per_seed[f0-rest].t4_linf_max'] | scripts/17_size_ladder.py read -> thermal.eval.size_ladder.read (ensemble.headline_row, split test); seeds by 11_start_rule.ms (ddof 0) |
| rules.f0-rest.t4_linf.A_prime | file: reports/step17_size_ladder.json, keys: ['folds.A_prime.rungs.default.per_seed[f0-rest].t4_linf_max'] | scripts/17_size_ladder.py read -> thermal.eval.size_ladder.read (ensemble.headline_row, split test); seeds by 11_start_rule.ms (ddof 0) |
| rules.f0-rest.t4_linf.B_prime | file: reports/step25_headline_bprime.json, keys: ['t4_linf_025hz'] | scripts/25_headline_bprime_read.py read (ensemble.headline_row, splits test and test@0.25Hz); seeds by 11_start_rule.ms (ddof 0) |
| rules.lsq.pm_mse.C | root: reports/runs, folders: ['sfan__v3d-rpos__C__oracle__dg-slew1__s0', 'sfan__v3d-rpos__C__oracle__dg-slew1__s1', 'sfan__v3d-rpos__C__oracle__dg-slew1__s2'], split: test, field: pooled_mse | metrics.json -> ensemble.headline_row(splits, split) -> 11_start_rule.ms (ddof 0): the code of 11_start_rule.cmd_collect |
| rules.lsq.pm_mse.A_prime | root: reports/runs_minep800, folders: ['sfan__v3d-rpos__A_prime__oracle__dg-slew1__s0', 'sfan__v3d-rpos__A_prime__oracle__dg-slew1__s1', 'sfan__v3d-rpos__A_prime__oracle__dg-slew1__s2'], split: test, field: pooled_mse | metrics.json -> ensemble.headline_row(splits, split) -> 11_start_rule.ms (ddof 0): the code of 11_start_rule.cmd_collect |
| rules.lsq.pm_mse.B_prime | root: reports/runs_minep800, folders: ['sfan__v3d-rpos__B_prime__oracle__dg-slew1__s0', 'sfan__v3d-rpos__B_prime__oracle__dg-slew1__s1', 'sfan__v3d-rpos__B_prime__oracle__dg-slew1__s2'], split: test, field: pooled_mse | metrics.json -> ensemble.headline_row(splits, split) -> 11_start_rule.ms (ddof 0): the code of 11_start_rule.cmd_collect |
| rules.lsq.pm_linf.C | root: reports/runs, folders: ['sfan__v3d-rpos__C__oracle__dg-slew1__s0', 'sfan__v3d-rpos__C__oracle__dg-slew1__s1', 'sfan__v3d-rpos__C__oracle__dg-slew1__s2'], split: test, field: linf_max | metrics.json -> ensemble.headline_row(splits, split) -> 11_start_rule.ms (ddof 0): the code of 11_start_rule.cmd_collect |
| rules.lsq.pm_linf.A_prime | root: reports/runs_minep800, folders: ['sfan__v3d-rpos__A_prime__oracle__dg-slew1__s0', 'sfan__v3d-rpos__A_prime__oracle__dg-slew1__s1', 'sfan__v3d-rpos__A_prime__oracle__dg-slew1__s2'], split: test, field: linf_max | metrics.json -> ensemble.headline_row(splits, split) -> 11_start_rule.ms (ddof 0): the code of 11_start_rule.cmd_collect |
| rules.lsq.pm_linf.B_prime | root: reports/runs_minep800, folders: ['sfan__v3d-rpos__B_prime__oracle__dg-slew1__s0', 'sfan__v3d-rpos__B_prime__oracle__dg-slew1__s1', 'sfan__v3d-rpos__B_prime__oracle__dg-slew1__s2'], split: test, field: linf_max | metrics.json -> ensemble.headline_row(splits, split) -> 11_start_rule.ms (ddof 0): the code of 11_start_rule.cmd_collect |
| rules.lsq.t4_mse.C | root: reports/runs, folders: ['sfan__v3d-rpos__C__oracle__dg-slew1__s0', 'sfan__v3d-rpos__C__oracle__dg-slew1__s1', 'sfan__v3d-rpos__C__oracle__dg-slew1__s2'], split: test, field: t4_pooled_mse | metrics.json -> ensemble.headline_row(splits, split) -> 11_start_rule.ms (ddof 0): the code of 11_start_rule.cmd_collect |
| rules.lsq.t4_mse.A_prime | root: reports/runs_minep800, folders: ['sfan__v3d-rpos__A_prime__oracle__dg-slew1__s0', 'sfan__v3d-rpos__A_prime__oracle__dg-slew1__s1', 'sfan__v3d-rpos__A_prime__oracle__dg-slew1__s2'], split: test, field: t4_pooled_mse | metrics.json -> ensemble.headline_row(splits, split) -> 11_start_rule.ms (ddof 0): the code of 11_start_rule.cmd_collect |
| rules.lsq.t4_mse.B_prime | root: reports/runs_minep800, folders: ['sfan__v3d-rpos__B_prime__oracle__dg-slew1__s0', 'sfan__v3d-rpos__B_prime__oracle__dg-slew1__s1', 'sfan__v3d-rpos__B_prime__oracle__dg-slew1__s2'], split: test@0.25Hz, field: t4_pooled_mse | metrics.json -> ensemble.headline_row(splits, split) -> 11_start_rule.ms (ddof 0): the code of 11_start_rule.cmd_collect |
| rules.lsq.t4_linf.C | root: reports/runs, folders: ['sfan__v3d-rpos__C__oracle__dg-slew1__s0', 'sfan__v3d-rpos__C__oracle__dg-slew1__s1', 'sfan__v3d-rpos__C__oracle__dg-slew1__s2'], split: test, field: t4_linf_max | metrics.json -> ensemble.headline_row(splits, split) -> 11_start_rule.ms (ddof 0): the code of 11_start_rule.cmd_collect |
| rules.lsq.t4_linf.A_prime | root: reports/runs_minep800, folders: ['sfan__v3d-rpos__A_prime__oracle__dg-slew1__s0', 'sfan__v3d-rpos__A_prime__oracle__dg-slew1__s1', 'sfan__v3d-rpos__A_prime__oracle__dg-slew1__s2'], split: test, field: t4_linf_max | metrics.json -> ensemble.headline_row(splits, split) -> 11_start_rule.ms (ddof 0): the code of 11_start_rule.cmd_collect |
| rules.lsq.t4_linf.B_prime | root: reports/runs_minep800, folders: ['sfan__v3d-rpos__B_prime__oracle__dg-slew1__s0', 'sfan__v3d-rpos__B_prime__oracle__dg-slew1__s1', 'sfan__v3d-rpos__B_prime__oracle__dg-slew1__s2'], split: test@0.25Hz, field: t4_linf_max | metrics.json -> ensemble.headline_row(splits, split) -> 11_start_rule.ms (ddof 0): the code of 11_start_rule.cmd_collect |
| rules.cold.pm_mse.C | root: reports/runs, folders: ['sfan__v3d-rpos__C__cold__dg-slew1__s0', 'sfan__v3d-rpos__C__cold__dg-slew1__s1', 'sfan__v3d-rpos__C__cold__dg-slew1__s2'], split: test, field: pooled_mse | metrics.json -> ensemble.headline_row(splits, split) -> 11_start_rule.ms (ddof 0): the code of 11_start_rule.cmd_collect |
| rules.cold.pm_mse.A_prime | root: reports/runs_minep800, folders: ['sfan__v3d-rpos__A_prime__cold__dg-slew1__s0', 'sfan__v3d-rpos__A_prime__cold__dg-slew1__s1', 'sfan__v3d-rpos__A_prime__cold__dg-slew1__s2'], split: test, field: pooled_mse | metrics.json -> ensemble.headline_row(splits, split) -> 11_start_rule.ms (ddof 0): the code of 11_start_rule.cmd_collect |
| rules.cold.pm_mse.B_prime | root: reports/runs_minep800, folders: ['sfan__v3d-rpos__B_prime__cold__dg-slew1__s0', 'sfan__v3d-rpos__B_prime__cold__dg-slew1__s1', 'sfan__v3d-rpos__B_prime__cold__dg-slew1__s2'], split: test, field: pooled_mse | metrics.json -> ensemble.headline_row(splits, split) -> 11_start_rule.ms (ddof 0): the code of 11_start_rule.cmd_collect |
| rules.cold.pm_linf.C | root: reports/runs, folders: ['sfan__v3d-rpos__C__cold__dg-slew1__s0', 'sfan__v3d-rpos__C__cold__dg-slew1__s1', 'sfan__v3d-rpos__C__cold__dg-slew1__s2'], split: test, field: linf_max | metrics.json -> ensemble.headline_row(splits, split) -> 11_start_rule.ms (ddof 0): the code of 11_start_rule.cmd_collect |
| rules.cold.pm_linf.A_prime | root: reports/runs_minep800, folders: ['sfan__v3d-rpos__A_prime__cold__dg-slew1__s0', 'sfan__v3d-rpos__A_prime__cold__dg-slew1__s1', 'sfan__v3d-rpos__A_prime__cold__dg-slew1__s2'], split: test, field: linf_max | metrics.json -> ensemble.headline_row(splits, split) -> 11_start_rule.ms (ddof 0): the code of 11_start_rule.cmd_collect |
| rules.cold.pm_linf.B_prime | root: reports/runs_minep800, folders: ['sfan__v3d-rpos__B_prime__cold__dg-slew1__s0', 'sfan__v3d-rpos__B_prime__cold__dg-slew1__s1', 'sfan__v3d-rpos__B_prime__cold__dg-slew1__s2'], split: test, field: linf_max | metrics.json -> ensemble.headline_row(splits, split) -> 11_start_rule.ms (ddof 0): the code of 11_start_rule.cmd_collect |
| rules.cold.t4_mse.C | root: reports/runs, folders: ['sfan__v3d-rpos__C__cold__dg-slew1__s0', 'sfan__v3d-rpos__C__cold__dg-slew1__s1', 'sfan__v3d-rpos__C__cold__dg-slew1__s2'], split: test, field: t4_pooled_mse | metrics.json -> ensemble.headline_row(splits, split) -> 11_start_rule.ms (ddof 0): the code of 11_start_rule.cmd_collect |
| rules.cold.t4_mse.A_prime | root: reports/runs_minep800, folders: ['sfan__v3d-rpos__A_prime__cold__dg-slew1__s0', 'sfan__v3d-rpos__A_prime__cold__dg-slew1__s1', 'sfan__v3d-rpos__A_prime__cold__dg-slew1__s2'], split: test, field: t4_pooled_mse | metrics.json -> ensemble.headline_row(splits, split) -> 11_start_rule.ms (ddof 0): the code of 11_start_rule.cmd_collect |
| rules.cold.t4_mse.B_prime | root: reports/runs_minep800, folders: ['sfan__v3d-rpos__B_prime__cold__dg-slew1__s0', 'sfan__v3d-rpos__B_prime__cold__dg-slew1__s1', 'sfan__v3d-rpos__B_prime__cold__dg-slew1__s2'], split: test@0.25Hz, field: t4_pooled_mse | metrics.json -> ensemble.headline_row(splits, split) -> 11_start_rule.ms (ddof 0): the code of 11_start_rule.cmd_collect |
| rules.cold.t4_linf.C | root: reports/runs, folders: ['sfan__v3d-rpos__C__cold__dg-slew1__s0', 'sfan__v3d-rpos__C__cold__dg-slew1__s1', 'sfan__v3d-rpos__C__cold__dg-slew1__s2'], split: test, field: t4_linf_max | metrics.json -> ensemble.headline_row(splits, split) -> 11_start_rule.ms (ddof 0): the code of 11_start_rule.cmd_collect |
| rules.cold.t4_linf.A_prime | root: reports/runs_minep800, folders: ['sfan__v3d-rpos__A_prime__cold__dg-slew1__s0', 'sfan__v3d-rpos__A_prime__cold__dg-slew1__s1', 'sfan__v3d-rpos__A_prime__cold__dg-slew1__s2'], split: test, field: t4_linf_max | metrics.json -> ensemble.headline_row(splits, split) -> 11_start_rule.ms (ddof 0): the code of 11_start_rule.cmd_collect |
| rules.cold.t4_linf.B_prime | root: reports/runs_minep800, folders: ['sfan__v3d-rpos__B_prime__cold__dg-slew1__s0', 'sfan__v3d-rpos__B_prime__cold__dg-slew1__s1', 'sfan__v3d-rpos__B_prime__cold__dg-slew1__s2'], split: test@0.25Hz, field: t4_linf_max | metrics.json -> ensemble.headline_row(splits, split) -> 11_start_rule.ms (ddof 0): the code of 11_start_rule.cmd_collect |

