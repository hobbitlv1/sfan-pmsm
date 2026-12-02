# Step 15 R-B candidate 1: `f0-notemp-rest` (f0 trained with session starts)

Evaluation-time rules for the frozen fold-C headline models (no SFAN weight changes). Non-test evidence: step 11
Part B's restart set (58 / 71 probe, 3 seeds; five CV models on their held-out profiles); no test profile is in any
restart (asserted), no test number was read. Every number is in `reports/step15_f0_rest.json`
(tables rendered from it by `scripts/15_f0_rest.py`).

## 1. Candidates and code

Variant `dense5-sp-rest` (`configs/init/f0.yaml`) = step 11's `dense5-sp` plus session starts,
`F0Config.t0_zero_frac = 0.33` (`src/thermal/models/sfan_init.py`; default off, bit-identical): 76 samples at t0 = 0
per training profile (equal weight per session start; CV 74–77) after the unchanged random draw (fold C: 4,712 of
14,287), L_state masked for them, L_pred active (target: the measured first 30 min). **f0 rest notemp**: inputs only
(φ(0), P(0), T_c, T_a; boundary T_b(t0); 423 parameters). **f0 rest all** (an addition): plus the four
measured temperatures at t0 (443 parameters). Tests: `tests/test_step15_f0_rest.py`.

## 2. Reading, stated before any candidate number existed

* J = mean pm robust L∞ over the 30-min window (step 11), (probe + CV) / 2, per fold-C seed (one CV model set).
  Better / worse: 3-seed means differ by more than the larger seed sd (ddof 0). Cells without probe restarts (warm,
  hot-coolant session starts) use the paired, profile-clustered bootstrap 95 % CI of the CV difference. (J_s carry half
  the probe's sd; the json also holds the probe-only reading.)
* Inputs only: does f0 rest notemp beat cold and `f0 notemp` (t0 ≥ 5 min) at session starts; does it hurt
  mid-session restarts (worse than `f0 notemp`); the warm class is **unidentifiable** if its startup error (J; the
  1/5/20-min MAE alongside) is not better than cold.
* Temps at t0: f0 rest all is a candidate for the benchmark's warm-start transient only if it beats lsq at the session
  starts by more than the seed sd without hurting mid-session restarts (= not worse than the step-11 `f0 all`).

## 3. Verdict

Every reference rule reproduces the stored step-11 rows to 0.0 K (876 restarts).

**Inputs only.** f0 rest notemp cuts the session-start J of `f0 notemp` from 19.95 to 8.49 K but does **not** beat
cold there (5.39 K; Δ +3.10 K, threshold 0.03 K): near-coolant starts +4.99 K, hot-coolant +2.33 K (CV CI 0.56–4.12).
It **hurts** mid-session restarts: 10.14 vs 9.75 K (Δ +0.39, threshold 0.07; probe alone worse, CV alone
indistinguishable, CI −0.09 to 1.11).
At the 19 warm session starts (CV, one seed) it beats cold, 5.98 vs 7.81 K (CI −2.92 to −0.69), in every startup
window, so by the stated rule the warm class is **not** reported as unidentifiable. The gain is a shifted prior, not
identification: its t0 error is cold's plus ≈ 9 K in the warm (+1.74 vs −7.11 K) and near-coolant classes alike
(+7.74 vs −1.41 K; Table 6).

**Temps at t0.** f0 rest all beats lsq at the session starts: 2.30 vs 2.59 K (Δ −0.29, threshold 0.07; CV CI −0.59 to
−0.12). Mid-session it is 0.05 K worse than `f0 all` (2.26 vs 2.21 K, threshold 0.03; CV CI −0.01 to 0.05), so by the
letter of the pre-stated reference it **hurts** the mid-session restarts and is **not** a candidate (probe alone
worse too; CV half indistinguishable; 2.14 K better than lsq there). On the warm-start transient itself (19 warm
session starts) it does not beat lsq (1.84 vs 1.90 K, CI −0.27 to 0.14; lsq's 1.90 K is already below the free run's
mid-session 2.06 K). Its start gain is in the near-coolant (−0.19 K) and hot-coolant starts (−1.37 K).

## 4. Files, compute, limitations

New f0s in `reports/runs/_step11_f0/`: `<run>__dense5-sp-rest{,-notemp}` (fold C, 62 training profiles) and
`<cv run>__sel-dense5-sp-{notemp,rest-notemp,rest}` (CV, test profiles excluded); 21 trainings, 15,856 s job time at
2 threads (stored `threads` 2). Reused: step 11's `__dense5-sp`, `__dense5-sp-notemp` (fold C) and `__sel-dense5-sp`
(CV). Evaluation 30 s. The fold-C training set contains 62, 65, 72, 74 (A'/B' test sessions), as step 11's final
f0s did. The probe's six session starts are near-coolant: warm and hot-coolant start figures rest
on the single-seed CV.

<!-- tables:begin -->
**Table 1. J = mean pm robust L∞ over the 30-min window after the restart [K]: (probe + CV) / 2, mean ± sd over the three fold-C seeds** (the CV half is one model set; the session-start column weights the six near-coolant probe starts and the CV starts of every class one half each, Table 3 separates the classes)

| rule | J [K] | session starts [K] | mid-session [K] | probe J [K] | CV J [K] |
| --- | ---: | ---: | ---: | ---: | ---: |
| cold (all states at T_b(t0); inputs only) | 22.24 ± 0.12 | 5.39 ± 0.03 | 23.48 ± 0.12 | 18.13 | 26.35 |
| f0 notemp (dense5-sp, inputs only, t0 >= 5 min) | 10.38 ± 0.07 | 19.95 ± 0.14 | 9.75 ± 0.07 | 9.83 | 10.93 |
| f0 rest notemp (dense5-sp-rest, inputs only; candidate) | 10.07 ± 0.02 | 8.49 ± 0.02 | 10.14 ± 0.03 | 9.80 | 10.34 |
| lsq (4 measured temperatures at t0) | 4.28 ± 0.21 | 2.59 ± 0.07 | 4.40 ± 0.21 | 4.18 | 4.38 |
| run-steady (all-steady running start; temps) | 3.17 ± 0.04 | 2.30 ± 0.03 | 3.20 ± 0.04 | 3.61 | 2.72 |
| f0 all (dense5-sp, step 11; temps) | 2.22 ± 0.03 | 2.52 ± 0.08 | 2.21 ± 0.03 | 2.36 | 2.09 |
| f0 rest all (dense5-sp-rest, temps; candidate) | 2.26 ± 0.02 | 2.30 ± 0.07 | 2.26 ± 0.02 | 2.44 | 2.09 |
| free run, full input history (reference) | 2.09 ± 0.03 | 2.59 ± 0.07 | 2.06 ± 0.04 | 2.04 | 2.13 |

Restarts per rule: probe 246 (6 session starts), CV 630 (60 session starts).

**Table 2. Startup breakdown, windows in minutes after the restart [K]** ((probe + CV) / 2, seed mean; rotor MAE, robust max \|e\| and max under-prediction)

| rule | subset | MAE 0-1 | MAE 1-5 | MAE 5-20 | max \|e\| 0-1 | max \|e\| 1-5 | max \|e\| 5-20 | max under 0-1 | max under 1-5 | max under 5-20 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cold | start | 4.15 | 3.47 | 2.14 | 4.97 | 4.78 | 3.67 | 3.10 | 3.54 | 2.78 |
| f0 notemp | start | 18.80 | 15.10 | 8.52 | 19.95 | 18.01 | 13.39 | -17.22 | -12.78 | -4.55 |
| **f0 rest notemp** | start | 7.53 | 5.89 | 3.55 | 8.43 | 7.44 | 5.92 | -6.00 | -4.28 | -0.75 |
| lsq | start | 0.91 | 0.96 | 0.76 | 1.60 | 2.17 | 2.10 | 1.49 | 1.94 | 1.81 |
| run-steady | start | 0.57 | 0.67 | 0.76 | 1.30 | 1.68 | 2.05 | 0.58 | 1.10 | 1.59 |
| f0 all | start | 0.69 | 0.71 | 0.90 | 1.45 | 1.64 | 2.26 | 0.61 | 1.53 | 2.19 |
| **f0 rest all** | start | 0.59 | 0.53 | 0.65 | 1.29 | 1.54 | 1.94 | 0.62 | 1.23 | 1.73 |
| free | start | 0.91 | 0.96 | 0.76 | 1.60 | 2.17 | 2.10 | 1.49 | 1.94 | 1.81 |
| cold | mid | 22.31 | 18.57 | 9.48 | 23.43 | 21.89 | 15.88 | 22.31 | 21.07 | 15.06 |
| f0 notemp | mid | 8.72 | 7.64 | 5.02 | 9.47 | 8.83 | 7.43 | -0.73 | -0.25 | 0.87 |
| **f0 rest notemp** | mid | 9.13 | 8.01 | 5.09 | 9.85 | 9.27 | 7.67 | 2.03 | 2.00 | 2.26 |
| lsq | mid | 1.99 | 2.06 | 2.43 | 2.67 | 3.31 | 3.82 | 0.85 | 0.49 | -0.04 |
| run-steady | mid | 0.43 | 1.05 | 1.61 | 0.84 | 1.86 | 2.85 | 0.31 | 0.62 | 0.61 |
| f0 all | mid | 0.56 | 0.63 | 0.85 | 0.88 | 1.26 | 1.86 | 0.42 | 0.56 | 0.76 |
| **f0 rest all** | mid | 0.54 | 0.62 | 0.90 | 0.87 | 1.26 | 1.92 | 0.46 | 0.60 | 0.72 |
| free | mid | 0.85 | 0.82 | 0.84 | 1.13 | 1.37 | 1.79 | 0.16 | 0.43 | 0.79 |

**Table 3. J by start class [K]** (pm(t0) − T_c(t0): warm > +5 K, hot-coolant < −5 K; mean ± seed sd where the probe populates the cell, CV only otherwise)

| class | subset | n probe / CV | cold | f0 notemp | **f0 rest notemp** | lsq | run-steady | f0 all | **f0 rest all** | free |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| warm | start | 0 / 19 | 7.81 | 17.66 | 5.98 | 1.90 | 1.92 | 1.96 | 1.84 | 1.90 |
| warm | mid | 150 / 493 | 27.75 ± 0.12 | 9.47 ± 0.12 | 10.44 ± 0.04 | 4.47 ± 0.29 | 3.17 ± 0.07 | 2.18 ± 0.04 | 2.20 ± 0.04 | 2.09 ± 0.04 |
| near-coolant | start | 6 / 30 | 3.99 ± 0.03 | 21.08 ± 0.14 | 8.98 ± 0.02 | 2.50 ± 0.07 | 2.38 ± 0.03 | 2.52 ± 0.08 | 2.31 ± 0.07 | 2.50 ± 0.07 |
| near-coolant | mid | 36 / 39 | 10.10 ± 0.13 | 11.38 ± 0.08 | 9.39 ± 0.05 | 4.38 ± 0.31 | 3.66 ± 0.12 | 2.45 ± 0.02 | 2.53 ± 0.03 | 2.52 ± 0.07 |
| hot-coolant | start | 0 / 11 | 10.38 | 19.30 | 12.71 | 4.08 | 2.77 | 3.00 | 2.71 | 4.08 |
| hot-coolant | mid | 54 / 38 | 8.57 ± 0.15 | 10.06 ± 0.09 | 9.29 ± 0.02 | 4.18 ± 0.11 | 3.51 ± 0.09 | 2.42 ± 0.03 | 2.55 ± 0.00 | 1.89 ± 0.02 |

**Table 4a. Readings on J, inputs only** (seed-sd rule on the per-seed (probe + CV) / 2 values; CV paired difference with a profile-clustered bootstrap, 10,000 draws)

| comparison | subset | Δ J [K] | threshold [K] | seed-sd class | CV Δ [K] (95 % CI); n / profiles | CV class | reading |
| --- | --- | ---: | ---: | --- | ---: | --- | --- |
| f0-rest vs cold | all | -12.17 | 0.12 | better | -16.01 (-19.44, -12.81); 630 / 60 | better | better |
| f0-rest vs cold | start | 3.10 | 0.03 | worse | 3.48 (1.71, 5.57); 60 / 60 | worse | worse |
| f0-rest vs cold | mid | -13.34 | 0.12 | better | -18.06 (-21.88, -14.46); 570 / 57 | better | better |
| f0-rest vs cold | warm:start | – | – | – | -1.83 (-2.92, -0.69); 19 / 19 | better | better |
| f0-rest vs cold | warm:mid | -17.31 | 0.12 | better | -20.89 (-24.76, -17.23); 493 / 57 | better | better |
| f0-rest vs cold | near-coolant:start | 4.99 | 0.03 | worse | 7.26 (4.55, 10.59); 30 / 30 | worse | worse |
| f0-rest vs cold | hot-coolant:start | – | – | – | 2.33 (0.56, 4.12); 11 / 11 | worse | worse |
| f0-rest vs f0-notemp | all | -0.31 | 0.07 | better | -0.59 (-1.15, -0.01); 630 / 60 | better | better |
| f0-rest vs f0-notemp | start | -11.46 | 0.14 | better | -11.11 (-12.63, -9.49); 60 / 60 | better | better |
| f0-rest vs f0-notemp | mid | 0.39 | 0.07 | worse | 0.52 (-0.09, 1.11); 570 / 57 | indistinguishable | worse |
| f0-rest vs f0-notemp | warm:start | – | – | – | -11.68 (-14.51, -8.56); 19 / 19 | better | better |
| f0-rest vs f0-notemp | warm:mid | 0.97 | 0.12 | worse | 0.81 (0.12, 1.50); 493 / 57 | worse | worse |
| f0-rest vs f0-notemp | near-coolant:start | -12.10 | 0.14 | better | -12.40 (-14.16, -10.35); 30 / 30 | better | better |
| f0-rest vs f0-notemp | hot-coolant:start | – | – | – | -6.59 (-9.73, -3.36); 11 / 11 | better | better |
| f0-notemp vs cold | all | -11.86 | 0.12 | better | -15.42 (-19.02, -12.07); 630 / 60 | better | better |
| f0-notemp vs cold | start | 14.56 | 0.14 | worse | 14.58 (12.47, 16.65); 60 / 60 | worse | worse |
| f0-notemp vs cold | mid | -13.73 | 0.12 | better | -18.58 (-22.55, -14.80); 570 / 57 | better | better |
| f0-notemp vs cold | warm:start | – | – | – | 9.85 (6.34, 13.14); 19 / 19 | worse | worse |
| f0-notemp vs cold | warm:mid | -18.29 | 0.12 | better | -21.70 (-25.73, -17.88); 493 / 57 | better | better |
| f0-notemp vs cold | near-coolant:start | 17.09 | 0.14 | worse | 19.65 (17.76, 21.72); 30 / 30 | worse | worse |
| f0-notemp vs cold | hot-coolant:start | – | – | – | 8.92 (4.68, 13.24); 11 / 11 | worse | worse |

**Table 4b. Readings on J, temps at t0** (seed-sd rule on the per-seed (probe + CV) / 2 values; CV paired difference with a profile-clustered bootstrap, 10,000 draws)

| comparison | subset | Δ J [K] | threshold [K] | seed-sd class | CV Δ [K] (95 % CI); n / profiles | CV class | reading |
| --- | --- | ---: | ---: | --- | ---: | --- | --- |
| f0-rest-all vs lsq | all | -2.02 | 0.21 | better | -2.29 (-2.68, -1.94); 630 / 60 | better | better |
| f0-rest-all vs lsq | start | -0.29 | 0.07 | better | -0.33 (-0.59, -0.12); 60 / 60 | better | better |
| f0-rest-all vs lsq | mid | -2.14 | 0.21 | better | -2.50 (-2.91, -2.10); 570 / 57 | better | better |
| f0-rest-all vs lsq | warm:start | – | – | – | -0.07 (-0.27, 0.14); 19 / 19 | indistinguishable | indistinguishable |
| f0-rest-all vs lsq | warm:mid | -2.28 | 0.29 | better | -2.57 (-3.02, -2.13); 493 / 57 | better | better |
| f0-rest-all vs lsq | near-coolant:start | -0.19 | 0.07 | better | -0.12 (-0.23, -0.01); 30 / 30 | better | better |
| f0-rest-all vs lsq | hot-coolant:start | – | – | – | -1.37 (-2.46, -0.48); 11 / 11 | better | better |
| f0-rest-all vs f0-all | all | 0.04 | 0.03 | worse | -0.00 (-0.03, 0.03); 630 / 60 | indistinguishable | worse |
| f0-rest-all vs f0-all | start | -0.21 | 0.08 | better | -0.18 (-0.29, -0.07); 60 / 60 | better | better |
| f0-rest-all vs f0-all | mid | 0.05 | 0.03 | worse | 0.02 (-0.01, 0.05); 570 / 57 | indistinguishable | worse |
| f0-rest-all vs f0-all | warm:start | – | – | – | -0.13 (-0.33, 0.09); 19 / 19 | indistinguishable | indistinguishable |
| f0-rest-all vs f0-all | warm:mid | 0.02 | 0.04 | indistinguishable | 0.02 (-0.02, 0.05); 493 / 57 | indistinguishable | indistinguishable |
| f0-rest-all vs f0-all | near-coolant:start | -0.21 | 0.08 | better | -0.17 (-0.32, -0.01); 30 / 30 | better | better |
| f0-rest-all vs f0-all | hot-coolant:start | – | – | – | -0.29 (-0.50, -0.06); 11 / 11 | better | better |
| f0-all vs lsq | all | -2.06 | 0.21 | better | -2.29 (-2.67, -1.95); 630 / 60 | better | better |
| f0-all vs lsq | start | -0.08 | 0.08 | indistinguishable | -0.15 (-0.41, 0.09); 60 / 60 | indistinguishable | indistinguishable |
| f0-all vs lsq | mid | -2.19 | 0.21 | better | -2.52 (-2.92, -2.13); 570 / 57 | better | better |
| f0-all vs lsq | warm:start | – | – | – | 0.06 (-0.29, 0.40); 19 / 19 | indistinguishable | indistinguishable |
| f0-all vs lsq | warm:mid | -2.30 | 0.29 | better | -2.58 (-3.03, -2.16); 493 / 57 | better | better |
| f0-all vs lsq | near-coolant:start | 0.02 | 0.08 | indistinguishable | 0.05 (-0.14, 0.24); 30 / 30 | indistinguishable | indistinguishable |
| f0-all vs lsq | hot-coolant:start | – | – | – | -1.08 (-2.05, -0.25); 11 / 11 | better | better |
| f0-rest-all vs run-steady | all | -0.90 | 0.04 | better | -0.63 (-0.84, -0.43); 630 / 60 | better | better |
| f0-rest-all vs run-steady | start | -0.00 | 0.07 | indistinguishable | -0.20 (-0.46, 0.01); 60 / 60 | indistinguishable | indistinguishable |
| f0-rest-all vs run-steady | mid | -0.94 | 0.04 | better | -0.68 (-0.91, -0.46); 570 / 57 | better | better |
| f0-rest-all vs run-steady | warm:start | – | – | – | -0.09 (-0.36, 0.16); 19 / 19 | indistinguishable | indistinguishable |
| f0-rest-all vs run-steady | warm:mid | -0.97 | 0.07 | better | -0.62 (-0.87, -0.38); 493 / 57 | better | better |
| f0-rest-all vs run-steady | near-coolant:start | -0.07 | 0.07 | indistinguishable | -0.33 (-0.76, -0.02); 30 / 30 | better | indistinguishable |
| f0-rest-all vs run-steady | hot-coolant:start | – | – | – | -0.06 (-0.59, 0.44); 11 / 11 | indistinguishable | indistinguishable |

**Table 5. Warm class: candidate (a) vs its reference (b), J and the startup MAE windows**

| comparison | subset | metric | a [K] | b [K] | Δ [K] | threshold [K] | CV Δ [K] (95 % CI); n / profiles | reading |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| f0-rest vs cold | warm:start | J | 5.98 | 7.81 | -1.83 | – | -1.83 (-2.92, -0.69); 19 / 19 | better (CV bootstrap) |
| f0-rest vs cold | warm:start | MAE 0-1 min | 5.48 | 7.20 | -1.72 | – | -1.72 (-2.84, -0.55); 19 / 19 | better (CV bootstrap) |
| f0-rest vs cold | warm:start | MAE 1-5 min | 4.21 | 6.13 | -1.92 | – | -1.92 (-2.90, -0.93); 19 / 19 | better (CV bootstrap) |
| f0-rest vs cold | warm:start | MAE 5-20 min | 2.38 | 3.84 | -1.46 | – | -1.46 (-2.01, -0.88); 19 / 19 | better (CV bootstrap) |
| f0-rest vs cold | warm:mid | J | 10.44 | 27.75 | -17.31 | 0.12 | -20.89 (-24.76, -17.23); 493 / 57 | better (seed sd) |
| f0-rest vs cold | warm:mid | MAE 0-1 min | 9.55 | 26.83 | -17.27 | 0.12 | -20.55 (-24.18, -17.07); 493 / 57 | better (seed sd) |
| f0-rest vs cold | warm:mid | MAE 1-5 min | 8.29 | 22.42 | -14.13 | 0.12 | -16.57 (-19.27, -14.00); 493 / 57 | better (seed sd) |
| f0-rest vs cold | warm:mid | MAE 5-20 min | 4.89 | 11.43 | -6.54 | 0.08 | -7.91 (-8.98, -6.86); 493 / 57 | better (seed sd) |
| f0-rest-all vs lsq | warm:start | J | 1.84 | 1.90 | -0.07 | – | -0.07 (-0.27, 0.14); 19 / 19 | indistinguishable (CV bootstrap) |
| f0-rest-all vs lsq | warm:start | MAE 0-1 min | 0.49 | 0.66 | -0.17 | – | -0.17 (-0.49, 0.11); 19 / 19 | indistinguishable (CV bootstrap) |
| f0-rest-all vs lsq | warm:start | MAE 1-5 min | 0.53 | 0.60 | -0.07 | – | -0.07 (-0.28, 0.10); 19 / 19 | indistinguishable (CV bootstrap) |
| f0-rest-all vs lsq | warm:start | MAE 5-20 min | 0.89 | 0.91 | -0.01 | – | -0.01 (-0.25, 0.22); 19 / 19 | indistinguishable (CV bootstrap) |
| f0-rest-all vs lsq | warm:mid | J | 2.20 | 4.47 | -2.28 | 0.29 | -2.57 (-3.02, -2.13); 493 / 57 | better (seed sd) |
| f0-rest-all vs lsq | warm:mid | MAE 0-1 min | 0.51 | 2.14 | -1.63 | 0.38 | -1.40 (-1.62, -1.18); 493 / 57 | better (seed sd) |
| f0-rest-all vs lsq | warm:mid | MAE 1-5 min | 0.61 | 2.16 | -1.56 | 0.35 | -1.49 (-1.77, -1.24); 493 / 57 | better (seed sd) |
| f0-rest-all vs lsq | warm:mid | MAE 5-20 min | 0.87 | 2.46 | -1.60 | 0.19 | -1.92 (-2.39, -1.47); 493 / 57 | better (seed sd) |

**Table 6. Session starts: rotor error at t0, e0 = prediction − measured [K]** (by start class; (probe + CV) / 2 where the probe populates the class, CV only otherwise)

| class | n probe / CV | cold | f0 notemp | **f0 rest notemp** | lsq | run-steady | f0 all | **f0 rest all** | free |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| warm | 0 / 19 | -7.11 | 15.06 | 1.74 | -0.11 | -0.03 | 0.01 | 0.02 | -0.11 |
| near-coolant | 6 / 30 | -1.41 | 20.58 | 7.74 | -0.06 | 0.02 | 0.00 | 0.02 | -0.06 |
| hot-coolant | 0 / 11 | 9.11 | 19.25 | 12.22 | 0.05 | -0.15 | -0.04 | -0.03 | 0.05 |

<!-- tables:end -->

## 5. Single test read of f0 rest all (`reports/step15_f0_rest_test.json`)

Selection reading: the reference for "without hurting the mid-session restarts" is lsq, the
rule the candidate would replace (mid-session 2.26 vs 4.40 K); f0 rest all therefore passes the selection, and §3's
reading against `f0 all` stays as a sensitivity. The test sets of C, A', B' were then evaluated once, exactly as
step 11 evaluated `dense5-sp` (`scripts/15_f0_rest.py test-read`; run folders `<...>__oracle-f0rest__<...>` beside
step 11's; f0s `sfan__v3d-v1__{A_prime,B_prime}__oracle__dg-slew1__s{0,1,2}__dense5-sp-rest` on the folds' full
training sets, 4,424 s job time). Checks: the step-11 f0 re-run on the same inputs reproduces the stored `oracle-f0`
predictions to 0 K on all nine runs, and the window protocol's free run and step-11 f0 reproduce step 11 to 0 K².

Gate of step 11 §0.B (Table T3): **G1 PASS** (C pm L∞ 3.30 ± 0.11 K; session 53 7.11 → 2.68 K), **G2 PASS** (C after
burn-in level with the step-11 f0), **G3 FAIL** on one pair of checks: A' passes (pm MSE +0.03 K², noise 0.07) and the
B' pm MSE is now better than lsq (0.74 vs 0.77 K²; the step-11 f0 was +0.13), but the B' 4-target MSE is +0.037 K² at a
noise of 0.013 (0.818 vs 0.781; also at 0.25 Hz). **G4 FAIL**: window protocol 0.798 ± 0.045 K² against 0.774 (step-11
f0 0.781). Verdict: f0 rest all removes most of the step-11 f0's B' cost (first 30 min of 65: 1.40 → 0.49 K²; 72:
2.04 → 1.13, below lsq's 1.41) but does not pass the pre-registered gate; lsq stays the declared comparable rule and
f0 rest all is reported beside it. Its A' cost is in session 74's first 30 min (0.88 → 1.76 K²).

<!-- test:begin -->
**Table T1. Test sessions, mean ± sd over the three seeds**

| fold | rule | pm MSE [K²] | pm L∞ [K] | pm robust >20 min max / mean [K] | 4-target MSE [K²] | 4-target L∞ [K] |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| C (16, 20, 48, 53, 60) | lsq | 0.80 ± 0.05 | 7.11 ± 0.99 | 2.73 ± 0.06 / 2.09 ± 0.07 | 0.69 ± 0.06 | 7.14 ± 0.95 |
|  | f0 all (step 11) | 0.50 ± 0.05 | 3.40 ± 0.04 | 2.68 ± 0.11 / 1.95 ± 0.04 | 0.59 ± 0.05 | 4.81 ± 0.31 |
|  | **f0 rest all** | 0.50 ± 0.06 | 3.30 ± 0.11 | 2.68 ± 0.11 / 1.95 ± 0.04 | 0.58 ± 0.05 | 5.02 ± 0.29 |
| A' (60, 62, 74) | lsq | 0.99 ± 0.07 | 5.65 ± 0.19 | 5.64 ± 0.19 / 3.24 ± 0.07 | 0.95 ± 0.04 | 5.65 ± 0.19 |
|  | f0 all (step 11) | 0.98 ± 0.08 | 5.67 ± 0.19 | 5.66 ± 0.19 / 3.27 ± 0.07 | 0.94 ± 0.05 | 5.67 ± 0.19 |
|  | **f0 rest all** | 1.02 ± 0.07 | 5.67 ± 0.19 | 5.66 ± 0.19 / 3.24 ± 0.11 | 0.94 ± 0.04 | 5.67 ± 0.19 |
| B' (65, 72) | lsq | 0.77 ± 0.06 | 4.96 ± 0.22 | 2.97 ± 0.15 / 2.67 ± 0.13 | 0.78 ± 0.01 | 5.00 ± 0.27 |
|  | f0 all (step 11) | 0.90 ± 0.07 | 4.37 ± 0.19 | 3.25 ± 0.08 / 2.82 ± 0.10 | 0.89 ± 0.02 | 4.99 ± 0.27 |
|  | **f0 rest all** | 0.74 ± 0.08 | 4.28 ± 0.17 | 3.02 ± 0.13 / 2.73 ± 0.10 | 0.82 ± 0.02 | 4.90 ± 0.30 |
| B' at 0.25 Hz | lsq / f0 all (step 11) / **f0 rest all** |  |  |  | 0.773 ± 0.013 / 0.879 ± 0.020 / 0.810 ± 0.019 | 4.69 ± 0.25 / 4.73 ± 0.22 / 4.69 ± 0.25 |

**Table T2. pm raw L∞ per test session [K]** (mean ± sd over seeds)

| fold | session | lsq | f0 all (step 11) | **f0 rest all** | first 30 min pm MSE [K²] (lsq / f0 all / f0 rest all) |
| --- | --- | ---: | ---: | ---: | ---: |
| C | 16 | 1.09 ± 0.19 | 1.09 ± 0.28 | 0.93 ± 0.23 | 0.63 / 0.14 / 0.36 |
| C | 20 | 2.69 ± 0.12 | 2.68 ± 0.11 | 2.68 ± 0.11 | 0.25 / 0.41 / 0.22 |
| C | 48 | 3.32 ± 0.14 | 3.40 ± 0.04 | 3.30 ± 0.11 | 0.40 / 0.58 / 0.28 |
| C | 53 | 7.11 ± 0.99 | 2.88 ± 0.08 | 2.68 ± 0.04 | 9.06 / 0.47 / 0.30 |
| C | 60 | 2.62 ± 0.13 | 2.72 ± 0.14 | 2.53 ± 0.12 | 0.40 / 0.18 / 0.44 |
| A' | 60 | 2.80 ± 0.21 | 2.83 ± 0.24 | 2.73 ± 0.22 | 0.43 / 0.28 / 0.51 |
| A' | 62 | 2.73 ± 0.31 | 3.03 ± 0.18 | 2.83 ± 0.26 | 0.31 / 0.24 / 0.29 |
| A' | 74 | 5.65 ± 0.19 | 5.67 ± 0.19 | 5.67 ± 0.19 | 0.88 / 1.19 / 1.76 |
| B' | 65 | 3.08 ± 0.30 | 3.19 ± 0.24 | 3.12 ± 0.28 | 0.31 / 1.40 / 0.49 |
| B' | 72 | 4.96 ± 0.22 | 4.37 ± 0.19 | 4.28 ± 0.17 | 1.41 / 2.04 / 1.13 |

**Table T3. Gates of step 11 §0.B** (Δ = rule − lsq, seed means; noise = lsq's seed sd)

| gate | criterion | f0 all (step 11) | **f0 rest all** |
| --- | --- | --- | --- |
| G1 | C pm raw L∞ ≤ 3.47 K | 3.398 PASS | 3.299 PASS |
| G2 | C after burn-in not worse than lsq (Δ / lsq noise) | PASS (rbi_max -0.057 / 0.057, rbi_mean -0.136 / 0.074, pooled_mse -0.304 / 0.046) | PASS (rbi_max -0.056 / 0.057, rbi_mean -0.137 / 0.074, pooled_mse -0.305 / 0.046) |
| G3 | A', B' not worse than lsq beyond its seed noise | FAIL: B_prime/pooled_mse +0.130 (noise 0.063), B_prime/t4_pooled_mse +0.106 (noise 0.013), B_prime/t4_pooled_mse@0.25Hz +0.106 (noise 0.013) | FAIL: B_prime/t4_pooled_mse +0.037 (noise 0.013), B_prime/t4_pooled_mse@0.25Hz +0.037 (noise 0.013) |
| G4 | B' window protocol 4-target MSE ≤ 0.774 K² | 0.781 ± 0.026 FAIL | 0.798 ± 0.045 FAIL |
| all |  | FAIL | FAIL |

**Table T4. Every check against lsq (the A'/B' costs of §30)**

| check (Δ vs lsq / lsq noise) | f0 all (step 11) | **f0 rest all** |
| --- | ---: | ---: |
| A_prime/pooled_mse | -0.011 / 0.066 | +0.029 / 0.066 |
| A_prime/linf_max | +0.014 / 0.190 | +0.017 / 0.190 |
| A_prime/t4_pooled_mse | -0.008 / 0.040 | -0.006 / 0.040 |
| A_prime/t4_linf_max | +0.014 / 0.190 | +0.017 / 0.190 |
| B_prime/pooled_mse | +0.130 / 0.063 | -0.034 / 0.063 |
| B_prime/linf_max | -0.589 / 0.218 | -0.678 / 0.218 |
| B_prime/t4_pooled_mse | +0.106 / 0.013 | +0.037 / 0.013 |
| B_prime/t4_linf_max | -0.010 / 0.266 | -0.097 / 0.266 |
| B_prime/t4_pooled_mse@0.25Hz | +0.106 / 0.013 | +0.037 / 0.013 |
| B_prime/t4_linf_max@0.25Hz | +0.035 / 0.253 | +0.001 / 0.253 |
| C/rbi_max | -0.057 / 0.057 | -0.056 / 0.057 |
| C/rbi_mean | -0.136 / 0.074 | -0.137 / 0.074 |
| C/pooled_mse | -0.304 / 0.046 | -0.305 / 0.046 |

**Table T5. pfNDM window protocol on B'** (re-initialised every window from one 4-s block; pfNDM 0.903 K² / 6.59 K)

| B' window protocol | 4-target MSE [K²] | 4-target L∞ [K] | pm MSE [K²] | pm L∞ [K] |
| --- | ---: | ---: | ---: | ---: |
| free | 0.756 ± 0.018 | 4.69 ± 0.25 | 0.756 ± 0.067 | 3.08 ± 0.21 |
| f0 | 0.781 ± 0.026 | 6.52 ± 0.33 | 0.682 ± 0.009 | 5.81 ± 0.75 |
| f0rest | 0.798 ± 0.045 | 7.12 ± 0.26 | 0.763 ± 0.038 | 6.74 ± 0.68 |

<!-- test:end -->
