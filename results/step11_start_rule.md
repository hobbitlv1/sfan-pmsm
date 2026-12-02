# Step 11 — the start of a session under the comparable protocol (declared start rule, learned f0)

Context: fold-C lsq 7.11 K reflects profile 53's start transient (running start 8.01 K; all-steady 3.31 K post hoc). Code: `src/thermal/models/sfan_init.py`, `src/thermal/train/sfan_runner.py`
(step-11 hooks, additive), `scripts/11_start_rule.py`, `configs/init/f0.yaml`, `tests/test_step11_init.py`. Tables:
`reports/step11_tables.{md,json}` (every number below is quoted from them); selection evidence
`reports/step11_select.json`; evaluation details `reports/step11_eval.json`.

Evaluation only for the headline models: no SFAN weight changes (f0 is a separate ≤ 500-parameter network).

## 0. Pre-registration (written by `scripts/11_start_rule.py select-a` / `select-b` before any test profile of C, A'
or B' was evaluated under a step-11 rule)

<!-- step11:A -->
### 0.A Declared start rule

State at writing: no step-11 rule had been evaluated on any test profile of C, A' or B'. Known before: the fold-C / A' / B' test numbers of lsq, the running start (c̄ = 0), the all-steady running start and the pm rule — the rule *family* below was proposed after the fold-C test transient of profile 53 had been seen (brief of step 11); its thresholds and the correction choice are chosen here on non-test data only.

**Rule family**: at t = 0, if |n(0)| > n_thr or i_s(0) > i_thr (inputs only) → running start (`running_start_state`: loss states at the steady state of the t = 0 operating point, boundary states min-norm fitted to the four measured temperatures, correction low-pass at its steady value or 0); else lsq.

**Non-test evidence** (876 restarts; window 30 min after the restart, truncated at the profile end; the rule's state is built from φ, T_c, T_a and the four measured temperatures AT the restart only): (i) restart probe on 58 and 71 with the three fold-C headline seeds (t0 = 0 + 40 random t0 per profile and seed; 246 restarts; neither profile is in fold C's training set); (ii) the five CV fold models (step 5b, seed 0) on their held-out pool profiles (t0 = 0 + 10 random t0 each; profiles 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19, 21, 23, 24, 26, 27, 29, 30, 31, 32, 36, 41, 42, 43, 44, 45, 46, 47, 49, 50, 51, 52, 54, 55, 56, 57, 58, 59, 61, 63, 64, 66, 67, 68, 69, 70, 71, 73, 75, 76, 78, 79, 80, 81). Removed from the restarts: every test profile of C, A', B' (16, 20, 48, 53, 60, 62, 65, 72, 74); the CV models' weights were trained with 62, 65, 72, 74 in their pools (disclosed; they are A'/B' test profiles). Random t0 ∈ [5 min, T − 30 min], seeded per profile.

**Criterion (declared before the evidence was computed)**: J = ½ (mean over the probe restarts + mean over the CV restarts) of the pm robust L∞ over the window (median-5 / spike mask computed on the whole profile). Grid n_thr ∈ {always, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 4000, inf} rpm × i_thr ∈ {3, 5, 10, 20, 50, 100, 200, inf} A × correction {0, steady}; ties within 5 mK → fewest restarts moved off lsq, then c̄ = 0 before steady, then the larger thresholds.

| rule on every restart | J [K] | probe mean [K] | CV mean [K] | session starts [K] | mid-session [K] |
| --- | ---: | ---: | ---: | ---: | ---: |
| always lsq | 4.282 | 4.182 | 4.383 | 2.519 | 4.474 |
| always run (c-bar 0) | 3.644 | 3.744 | 3.545 | 3.071 | 3.644 |
| always run-steady | 3.167 | 3.612 | 2.722 | 2.363 | 3.021 |
| free run (full history; reference) | 2.085 | 2.039 | 2.131 | 2.519 | 2.072 |
| **declared: n_thr always rpm, i_thr 3 A, correction steady** | **3.167** | 3.612 | 2.722 | 2.363 | 3.021 |

Best grid points (J ascending; restarts moved off lsq out of 876):

| correction | n_thr [rpm] | i_thr [A] | J [K] | probe [K] | CV [K] | moved off lsq |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| steady | always | 3 | 3.167 | 3.612 | 2.722 | 876 |
| steady | 200 | 20 | 3.184 | 3.571 | 2.796 | 700 |
| steady | 200 | 3 | 3.184 | 3.571 | 2.797 | 702 |
| steady | 200 | 5 | 3.184 | 3.571 | 2.798 | 701 |
| steady | 200 | 10 | 3.184 | 3.571 | 2.798 | 701 |
| steady | 100 | 20 | 3.185 | 3.571 | 2.800 | 707 |
| steady | 200 | 50 | 3.186 | 3.571 | 2.801 | 697 |
| steady | 5 | 200 | 3.186 | 3.570 | 2.802 | 718 |
| steady | 5 | inf | 3.186 | 3.570 | 2.802 | 718 |
| steady | 5 | 3 | 3.186 | 3.570 | 2.802 | 722 |
| steady | 5 | 5 | 3.186 | 3.570 | 2.802 | 722 |
| steady | 5 | 10 | 3.186 | 3.570 | 2.802 | 722 |

Sub-populations (declared rule vs lsq vs the free run with full input history; mean pm robust L∞ over the window, J as above; 'none' = no restart in the class):

| restarts | declared [K] | lsq [K] | free run [K] |
| --- | ---: | ---: | ---: |
| session starts (t0 = 0) | 2.303 | 2.594 | 2.594 |
| mid-session restarts | 3.202 | 4.400 | 2.058 |
| classified running | 3.167 | 4.282 | 2.085 |
| classified standstill | none | none | none |

**Declared rule 'oracle-start'**: running ⇔ |n(0)| > always rpm or i_s(0) > 3 A; running → `running_start_state(steady_corrections=True)`; standstill → lsq. **The family collapsed to its degenerate member: every session start is treated as running, i.e. 'oracle-start' is the all-steady running start at every t = 0 (loss states at the steady state of the t = 0 operating point, correction low-pass at its steady value, boundary states lsq-fitted) — the rule §27 called 'oracle-run-steady' (post hoc there), now selected on non-test data under the criterion declared above.**

Classification of the test starts (inputs at t = 0 only, no label):

* C 16: n(0) 0 rpm, i_s(0) 2.2 A -> running (running-start rule)
* C 20: n(0) 0 rpm, i_s(0) 2.2 A -> running (running-start rule)
* C 48: n(0) 0 rpm, i_s(0) 2.3 A -> running (running-start rule)
* C 53: n(0) 593 rpm, i_s(0) 97.7 A -> running (running-start rule)
* C 60: n(0) 1 rpm, i_s(0) 2.3 A -> running (running-start rule)
* A' 60: n(0) 1 rpm, i_s(0) 2.3 A -> running (running-start rule)
* A' 62: n(0) 0 rpm, i_s(0) 2.3 A -> running (running-start rule)
* A' 74: n(0) 0 rpm, i_s(0) 2.3 A -> running (running-start rule)
* B' 65: n(0) 3029 rpm, i_s(0) 28.1 A -> running (running-start rule)
* B' 72: n(0) 0 rpm, i_s(0) 2.3 A -> running (running-start rule)

**Sensitivity of the choice (non-test only; computed after select-a and before any test evaluation; NOT used for the choice)**:

* Best non-degenerate threshold rule: correction steady, n_thr 200 rpm, i_thr 20 A, J 3.184 K (700 of 876 restarts moved off lsq). Declared − this rule: ΔJ = -0.017 K, profile-clustered bootstrap 95 % CI [-0.060, +0.026] K (P(ΔJ > 0) = 0.24; 2 probe / 60 CV profiles resampled) — the margin is small against the restart-to-restart spread.
* Choice under wider tie tolerances (same tie-break): 5 mK: n_thr always, i_thr 3, correction steady (J 3.167); 10 mK: n_thr always, i_thr 3, correction steady (J 3.167); 20 mK: n_thr 200, i_thr 50, correction steady (J 3.186); 50 mK: n_thr 500, i_thr 100, correction steady (J 3.207).

Session starts (t0 = 0) of the non-test restarts by class (standstill = |n| ≤ 10 rpm and i_s ≤ 5 A; start class from pm(0) − T_c(0), ±5 K) — 30-min windows (mean per start) and full sessions (pm and 4-target MSE pooled over the hours, pm L∞ mean per start):

| class | starts | 30 min: pm robust L∞ lsq → steady [K] | 30 min: pm MSE lsq → steady [K²] | full session: pm MSE lsq → steady [K²] | full session: 4-target MSE lsq → steady [K²] | full session: pm L∞ lsq → steady [K] | starts where steady has the lower full-session pm MSE |
| --- | ---: | --- | --- | --- | --- | --- | ---: |
| all | 66 |  |  | 1.78 → 1.68 | 1.30 → 1.28 | 3.67 → 3.56 | 37 / 66 |
| running / hot-coolant | 4 | 4.61 → 2.78 | 8.44 → 1.21 | 3.44 → 1.23 | 2.42 → 1.62 | 5.07 → 3.50 | 3 / 4 |
| running / near-coolant | 5 | 2.14 → 3.61 | 0.68 → 4.42 | 0.60 → 1.51 | 0.68 → 1.18 | 2.87 → 4.00 | 2 / 5 |
| running / warm | 5 | 2.43 → 2.47 | 3.55 → 3.80 | 3.73 → 3.24 | 2.12 → 1.96 | 4.13 → 4.23 | 2 / 5 |
| standstill / hot-coolant | 7 | 3.77 → 2.76 | 5.01 → 2.18 | 3.21 → 2.64 | 2.22 → 1.84 | 5.55 → 4.72 | 4 / 7 |
| standstill / near-coolant | 31 | 2.40 → 2.29 | 1.37 → 1.34 | 1.46 → 1.51 | 1.20 → 1.23 | 3.72 → 3.69 | 16 / 31 |
| standstill / warm | 14 | 1.71 → 1.73 | 0.96 → 1.06 | 1.49 → 1.35 | 0.98 → 0.96 | 2.34 → 2.32 | 10 / 14 |

**Expectations (corrected, still before any test evaluation under a step-11 rule; the first version of this paragraph was template text for a non-degenerate threshold)**: 'oracle-start' is the rule whose test numbers are already published ('oracle-run-steady'), so its evaluation is a reproduction check (predictions must equal the stored `oracle-run-steady` folders to ≤ 1e-4 K), not a new number: C pm 0.54 ± 0.06 K² / 3.31 ± 0.08 K (lsq 0.80 ± 0.05 / 7.11 ± 0.99); A' pm 1.29 ± 0.05 K² / 5.71 ± 0.19 K (lsq 0.99 ± 0.07 / 5.65 ± 0.19) — **the A' check is expected to FAIL on pm pooled MSE** (+0.30 K² against a seed noise of 0.07); B' 2 Hz pm 0.84 ± 0.13 / 3.84 ± 0.04 (lsq 0.77 ± 0.06 / 4.96 ± 0.22), B' 0.25 Hz 4-target 0.80 ± 0.02 / 4.69 ± 0.25 (lsq 0.773 ± 0.013 / 4.69 ± 0.25) — expected to fail narrowly on the B' MSEs. Mechanism (non-test table above): the standstill gain is carried by the hot-coolant starts (a class no test set contains), near-coolant standstill starts are mixed. **Check**: A' and B' not worse than lsq by more than the seed noise (ddof-0 std of the lsq metric over the 3 seeds) on pm pooled MSE, pm raw L∞, 4-target MSE / L∞ and (B') the 0.25-Hz 4-target MSE / L∞; reported either way.
<!-- /step11:A -->

<!-- step11:B -->
### 0.B Learned initial-state estimator f0 (version "SFAN-init")

State at writing: no f0 had been trained on any fold's full training set or evaluated on any test profile; the selection f0s below were trained on the training profiles of the fold-C headline seeds and of the five CV models, each WITHOUT any test profile of C, A', B' (16, 20, 48, 53, 60, 62, 65, 72, 74).

**f0** (`thermal.models.sfan_init`): t = 0 information only — x = [(y0 − T_b(0)) / 20 K (4), φ(0) (14), P(0) (6, the frozen model's loss channels at φ(0))] → tanh hidden layer → 48 loss states in [0, 1] (`dense`: sigmoid per state; `mix`: s_k,j = λ_k P_j(0) + (1 − λ_k) h_j with λ, h sigmoid) and the low-passed corrections (r_max tanh on the four point rows, M_max sigmoid on the margin row); the boundary states are NOT outputs but the min-norm lsq fit to y0 given the predicted s and c̄ (the lsq rule's formula and ridge). Same information as the lsq rule; less than pfNDM's f0 (16 blocks of measured temperatures).

**Training** (identical recipe for selection and final f0s): the finished model runs continuously from each training profile's start (lsq); one random t0 ≥ 5 min per minute of data; target = the model's own state before t0 (s, c̄). Loss = w_state L_state + w_pred L_pred, L_state = ½ [MSE(s)/Var(s) + mean_r MSE(c̄_r)/Var(c̄_r)], L_pred = 4-target MSE over the 30 min after a restart from the assembled state (measured targets) / the free run's MSE on the same windows. Both terms are 1 for the trivial reference (target mean; a model with the full input history), so unit weights mean equal relative importance — the state term keeps the slow loss states physical beyond the 30-min window, the prediction term aims at the scored error including the boundary-fit consequences. Adam, lr 0.01 (warm-up 50, cosine to 0.0001), 1,500 iterations × 64 samples, gradient clip 1; model weights frozen.

**Selection (declared before the evidence)**: the same restart set and criterion J as §0.A (pm robust L∞ over the 30-min window; probe and CV means weighted ½ each); ties within 10 mK → fewer parameters, then the order dense5-s, dense5-sp, mix10-s, mix10-sp. Candidates: state distillation only (-s) and 1:1 (-sp) for both architectures; the prediction-only variants (-p) were dropped before any f0 selection evidence existed (compute budget).

| rule | params | J pm robust L∞ [K] | probe [K] | CV [K] | session starts [K] | mid-session [K] | J pm raw L∞ [K] | J 4-target MSE [K²] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lsq |  | 4.282 | 4.182 | 4.383 | 2.519 | 4.474 | 4.491 | 10.238 |
| declared start rule (§0.A) |  | 3.167 | 3.612 | 2.722 | 2.363 | 3.021 | 3.439 | 4.008 |
| all-steady running start |  | 3.167 | 3.612 | 2.722 | 2.363 | 3.021 | 3.439 | 4.008 |
| free run, full input history (reference) |  | 2.085 | 2.039 | 2.131 | 2.519 | 2.072 | 2.387 | 1.082 |
| f0:dense5-s | 443 | 2.857 | 3.101 | 2.614 | 2.672 | 2.757 | 3.134 | 1.692 |
| **f0:dense5-sp (selected)** | 443 | 2.224 | 2.360 | 2.089 | 2.388 | 2.147 | 2.535 | 1.056 |
| f0:mix10-s | 459 | 3.390 | 3.873 | 2.908 | 2.550 | 3.230 | 3.637 | 2.656 |
| f0:mix10-sp | 459 | 2.346 | 2.573 | 2.120 | 2.286 | 2.244 | 2.647 | 1.190 |

**Declared f0 variant: `dense5-sp`** (dense, hidden 5, w_state 1, w_pred 1, 443 parameters). Final f0s: one per fold and seed, trained on the fold's full training set with this recipe (fold C: its 62 training profiles); ablations on the same recipe: `sw` (the stator-winding temperature is the only temperature input and the boundary fit uses the winding row only; baseline 'sw-lsq' = zero states + winding-only fit) and `notemp` (no temperature input; b = T_b(0); baseline 'cold').

**Evaluation (pre-registered)**: (1) full-session protocol on C, A', B' with f0 at t = 0 → run folders `oracle-f0` (pooled MSE, raw L∞, robust L∞ after the 20-min burn-in, 4-target, B' also 0.25 Hz), ablations `sw-f0` / `sw-lsq` / `cold-f0`, and the declared start rule `oracle-start`; (2) the pfNDM window protocol on B' with f0 as the per-window re-initialisation (y0 = block mean of block j − 1, φ / T_c / T_a at step 8j; `scripts/09_pfndm_protocol.py` machinery): pooled 4-target MSE / L∞ against the free run 0.756 ± 0.018 K² / 4.69 ± 0.25 K and pfNDM 0.903 K² / 6.59 K; (3) the restart probe on 58 / 71 with the final fold-C f0s.

**Gate for calling f0 the declared comparable init in the plan** (all must hold; 'seed noise' = ddof-0 std of the lsq metric over the 3 seeds; differences = seed mean of f0 − seed mean of lsq):
* G1 fold C pm raw L∞ ≤ 3.47 K (the all-steady 3.31 ± 0.08 K class: + 2 std);
* G2 fold C after the burn-in not worse: pm robust L∞ after burn-in (max and mean over G) and pm pooled MSE within seed noise of lsq;
* G3 A' and B' not worse than lsq beyond seed noise: pm pooled MSE, pm raw L∞, 4-target MSE / L∞ (B' at 0.25 Hz);
* G4 window protocol on B': f0's 4-target MSE ≤ the free run's 0.756 + its seed std 0.018 = 0.774 K².

f0 uses only t = 0 information (the same as the lsq rule; pfNDM's f0 sees 16 blocks = 64 s of measured temperatures), so it stays comparable.
<!-- /step11:B -->

<!-- step11:end-of-preregistration -->

<!-- results below were added after the evaluations (§0 above was written first) -->

## 1. What was built

| file | content |
| --- | --- |
| `src/thermal/models/sfan_init.py` (new) | version "SFAN-init": `F0Config` (keys of `configs/init/f0.yaml`), `F0Net` (one tanh hidden layer; `dense` = 48 sigmoid loss states, `mix` = s_k,j = λ_k P_j(0) + (1 − λ_k) h_j; corrections r_max tanh, margin row M_max sigmoid), `F0Init` (features [(y0 − T_b(0)) / 20 K, φ(0), P(0)], the hybrid state, ≤ 500 parameters asserted, save / load), `boundary_fit` (the min-norm ridge fit of `SFAN.init_state('oracle-lsq')` / `running_start_state`, factored out; measured rows all four / winding only / none), `assemble_state`, `collect_samples` (random t0 ≥ 5 min on the continuous lsq run of every training profile; target = the model's own state before t0; the free run's window error = the L_pred reference), `window_batch`, `train_f0` (SFAN frozen, Adam + cosine, L = w_state L_state + w_pred L_pred, both normalised), `predict_f0`, `predict_with_state_fn`, `lsq_rows_state` (ablation baselines). |
| `src/thermal/train/sfan_runner.py` (additive block at the end) | `operating_point` (\|n\| rpm, i_s A from the physically scaled φ), `is_running`, `start_rule_state` / `predict_start_rule` (rule 'oracle-start'; the running-start state is computed on the running lanes only), `window_metrics` + `oracle_restarts` (restart probe under oracle-type rules: the state is built from φ, T_c, T_a and the four measured temperatures at the restart; 30-min window; robust pm reference computed on the whole profile; the free run scored on the same windows), `run_f0_training` (f0 for a finished run on its own training profiles; CV fold models: pool − group − val; minus excluded ids). `sfan.py` is untouched; the step-10 golden fixture still passes. |
| `scripts/11_start_rule.py` (new) | `select-a` (Part A evidence + grid → §0.A), `select-a-sensitivity` (non-test sensitivity, not used for the choice), `train-f0 --set select\|final` (resumable job runner) / `train-one`, `select-b` (Part B evidence → §0.B), `evaluate` (run folders incl. the check oracle-start ≡ stored `oracle-run-steady`; the pfNDM window protocol on B' through `scripts/09_pfndm_protocol.py`'s functions; the 58 / 71 restart probe with the final fold-C f0s; f0 cost), `collect` (`reports/step11_tables.{md,json}`). |
| `configs/init/f0.yaml` (new) | the shared f0 recipe, the four selection candidates, the two product ablations. |
| `tests/test_step11_init.py` (new, 14 tests) | §11. |
| `reports/step11_progress.md` | the resumable progress log (the run was interrupted once for a disconnect). |

## 2. Protocol (as run)

* **Models**: the nine headline runs, unchanged (fold C `sfan__v3-dense__C__oracle__dg-slew1__s{0,1,2}`, A'/B'
  `sfan__v3d-v1__{A_prime,B_prime}__oracle__dg-slew1__s{0,1,2}`); for the selection also the five step-5b CV fold models
  `sfan__v3d-cv{0..4}__C__oracle__dg-slew1__s0`. No SFAN weight changes anywhere.
* **Information set of every rule**: φ(0), T_c(0), T_a(0) and the four measured temperatures at t = 0 (the lsq rule's);
  f0 adds nothing measured. pfNDM's f0 sees 16 blocks (64 s) of measured temperatures.
* **Selection (non-test)**: 876 restarts = the restart probe on 58 / 71 with the three fold-C seeds (t0 = 0 + 40 random
  t0 per profile and seed, 246 restarts; neither profile is in fold C's training set) + the five CV models on their
  held-out pool profiles (t0 = 0 + 10 random t0 each, 630 restarts). Every test profile of C, A', B' (16, 20, 48, 53,
  60, 62, 65, 72, 74) is excluded from the restarts and from the training sets of the selection f0s; the CV models'
  weights saw 62, 65, 72, 74 (they lie in fold C's pool). Criterion J = ½ (probe mean + CV mean) of the pm robust L∞
  over the 30-min window after the restart (§0.A, §0.B).
* **f0 training**: §0.B (1,500 iterations × 64 samples, ≈ 3 min alone / ≈ 5.5-7 min with two jobs in parallel; four
  parallel jobs gave no extra throughput — one job saturates the M4). Final f0s: one per fold and seed on the fold's
  full training set (C 62, A' 63, B' 66 profiles), plus the two product ablations on the same recipe.
* **Evaluation**: full sessions of every held-out profile of the fold (test + val (+ hpo on C)) → run folders in the
  step-1 layout (`write_run`; B' test also at 0.25 Hz), metrics as step 9a (`eval.ensemble.headline_row`): pooled MSE,
  raw L∞ (max over the test profiles), spike-robust L∞ after the 20-min burn-in (max and mean over the test profiles),
  4-target pooled MSE and L∞ (max over targets). Seeds: mean ± std (ddof 0).

## 3. Part A — the declared start rule

**The selection collapsed the rule family to the all-steady running start** (§0.A, written before any test evaluation;
`step11_select.json` "A"): on the 876 non-test restarts the best member treats every start as running and puts the
correction low-pass at its steady value (J 3.167 K; always lsq 4.282 K; always running start with c̄ = 0 3.644 K; the
free run with the full input history 2.085 K). Its margin over the best real threshold rule (steady, n_thr 200 rpm,
i_thr 20 A, J 3.184 K) is −0.017 K with a profile-clustered bootstrap 95 % CI [−0.060, +0.026] K — not resolvable; with
a 20-mK tie tolerance the procedure would have picked n_thr 200 rpm / i_thr 50 A (reported as a sensitivity only, per
a decision of the study). 'oracle-start' therefore IS the §27 'oracle-run-steady' rule, now selected on non-test
data under a pre-declared criterion; the evaluation reproduces the stored step-9a folders exactly (max |Δŷ| = 0 K on
every fold and seed, `step11_eval.json` "folders_start").

| fold (test) | rule | pm MSE [K²] | pm L∞ [K] | pm robust >20 min max [K] | 4-target MSE [K²] | 4-target L∞ [K] |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| C (16, 20, 48, 53, 60) | lsq | 0.80 ± 0.05 | 7.11 ± 0.99 | 2.73 ± 0.06 | 0.69 ± 0.06 | 7.14 ± 0.95 |
| | **oracle-start** | **0.54 ± 0.06** | **3.31 ± 0.08** | 2.69 ± 0.10 | 0.60 ± 0.05 | 5.51 ± 0.54 |
| A' (60, 62, 74) | lsq | 0.99 ± 0.07 | 5.65 ± 0.19 | 5.64 ± 0.19 | 0.95 ± 0.04 | 5.65 ± 0.19 |
| | **oracle-start** | **1.29 ± 0.05** | 5.71 ± 0.19 | 5.69 ± 0.19 | 1.03 ± 0.04 | 5.71 ± 0.19 |
| B' (65, 72), 2 Hz | lsq | 0.77 ± 0.06 | 4.96 ± 0.22 | 2.97 ± 0.15 | 0.78 ± 0.01 | 5.00 ± 0.27 |
| | **oracle-start** | 0.84 ± 0.13 | **3.84 ± 0.04** | 2.86 ± 0.18 | 0.80 ± 0.02 | 4.90 ± 0.30 |
| B' at 0.25 Hz | lsq | | | | 0.773 ± 0.013 | 4.69 ± 0.25 |
| | **oracle-start** | | | | 0.796 ± 0.024 | 4.69 ± 0.25 |

(`step11_tables.json` → folds / {C, A_prime, B_prime} / {oracle, oracle-start} / test, test@0.25Hz.)

* **Fold C**: the worst case falls from 7.11 to 3.31 ± 0.08 K (profile 53: 7.11 → 2.99 ± 0.20 K), the pooled MSE from
  0.80 to 0.54 K², and the after-burn-in errors do not get worse (robust max 2.73 → 2.69 K, mean 2.09 → 2.00 K): the
  §0.A expectation holds (C 3.3 K). The other C starts are standstill and change by ≤ 0.4 K (16 improves 1.09 → 0.67 K).
* **A' — the check fails as pre-registered**: pm pooled MSE +0.30 K² against a seed noise of 0.07 K² (4-target +0.08
  vs 0.04); L∞ +0.05 K (within noise). All three A' starts are standstill near-coolant; the non-test table of §0.A
  already showed that class mixed (full-session pm MSE 1.46 → 1.51 K², steady better on 16 of 31 starts) — the
  all-steady state over-estimates the heat stored in a motor that has been at rest (per-profile pm MSE, seed means:
  74 1.82 → 2.60 K², 60 0.63 → 0.69, 62 0.42 → 0.41; recomputed from the run folders' preds.npz).
* **B' — mixed**: pm L∞ improves 4.96 → 3.84 K (72's warm start, 4.96 → 3.77 K) but the MSEs fail the noise check
  narrowly (pm +0.06 vs 0.06; 0.25-Hz 4-target +0.023 vs 0.013 K²): 65 starts spinning near coolant (3,029 rpm, 28 A,
  pm only +1.5 K above coolant) — the 'running / near-coolant' class that got worse on the non-test data as well
  (full-session pm MSE 0.60 → 1.51 K², §0.A table).
* **Why the selection still chose it**: on the non-test session starts the all-steady rule is better on average
  (66 starts, full sessions: pm MSE pooled over 171.7 h 1.78 → 1.68 K², lower on 37 of 66) — carried by the hot-coolant
  (pm MSE 3.21 → 2.64 standstill, 3.44 → 1.23 running) and warm starts, a class no test set contains (hot coolant) or
  holds once (C 53, B' 72); and on the mid-session restarts, where lsq (a rest assumption inside a drive cycle) is
  poor (30-min pm robust L∞ 4.40 → 3.20 K). The declared rule is therefore a good rule for warm / hot-coolant / running
  starts and a slightly worse one for near-coolant rests — exactly the split the A' / B' checks expose. No single fixed
  rule is right for every start class, now with non-test evidence).

## 4. Part B — the learned initial-state estimator f0 (`dense5-sp`, 443 parameters; full sessions)

Selection (§0.B, non-test): dense5-sp J 2.224 K against lsq 4.282, the all-steady rule 3.167 and the free run with the
full input history 2.085 K; the 1:1 balance beat state distillation alone for both architectures (dense 2.857, mix
3.390 K) and the dense head beat the structured `mix` head at equal balance (mix10-sp 2.346 K).

| fold (test) | rule | pm MSE [K²] | pm L∞ [K] | pm robust >20 min max / mean [K] | 4-target MSE [K²] | 4-target L∞ [K] |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| C (16, 20, 48, 53, 60) | lsq | 0.80 ± 0.05 | 7.11 ± 0.99 | 2.73 ± 0.06 / 2.09 ± 0.07 | 0.69 ± 0.06 | 7.14 ± 0.95 |
| | oracle-start | 0.54 ± 0.06 | 3.31 ± 0.08 | 2.69 ± 0.10 / 2.00 ± 0.06 | 0.60 ± 0.05 | 5.51 ± 0.54 |
| | **oracle-f0** | **0.50 ± 0.05** | **3.40 ± 0.04** | 2.68 ± 0.11 / 1.95 ± 0.04 | 0.59 ± 0.05 | **4.81 ± 0.31** |
| A' (60, 62, 74) | lsq | 0.99 ± 0.07 | 5.65 ± 0.19 | 5.64 ± 0.19 / 3.24 ± 0.07 | 0.95 ± 0.04 | 5.65 ± 0.19 |
| | oracle-start | 1.29 ± 0.05 | 5.71 ± 0.19 | 5.69 ± 0.19 / 3.19 ± 0.08 | 1.03 ± 0.04 | 5.71 ± 0.19 |
| | **oracle-f0** | **0.98 ± 0.08** | 5.67 ± 0.19 | 5.66 ± 0.19 / 3.27 ± 0.07 | 0.94 ± 0.05 | 5.67 ± 0.19 |
| B' (65, 72), 2 Hz | lsq | 0.77 ± 0.06 | 4.96 ± 0.22 | 2.97 ± 0.15 / 2.67 ± 0.13 | 0.78 ± 0.01 | 5.00 ± 0.27 |
| | oracle-start | 0.84 ± 0.13 | 3.84 ± 0.04 | 2.86 ± 0.18 / 2.62 ± 0.13 | 0.80 ± 0.02 | 4.90 ± 0.30 |
| | **oracle-f0** | 0.90 ± 0.07 | 4.37 ± 0.19 | 3.25 ± 0.08 / 2.82 ± 0.10 | 0.89 ± 0.02 | 4.99 ± 0.27 |
| B' at 0.25 Hz | lsq / oracle-start / **oracle-f0** | | | | 0.773 ± 0.013 / 0.796 ± 0.024 / **0.879 ± 0.020** | 4.69 ± 0.25 / 4.69 ± 0.25 / **4.73 ± 0.22** |

pm raw L∞ per test profile [K] (lsq → oracle-start → oracle-f0): C 16 1.09 → 0.67 → 1.09, 20 2.69 → 2.68 → 2.68, 48
3.32 → 3.31 → 3.40, **53 7.11 → 2.99 → 2.88**, 60 2.62 → 2.49 → 2.72; A' 60 2.80 → 2.62 → 2.83, 62 2.73 → 2.95 →
3.03, 74 5.65 → 5.71 → 5.67 (the 6-K label dip at 3.02 h in every rule); B' 65 3.08 → 3.47 → 3.19, 72 4.96 → 3.77 →
4.37 (the warm start + the one-sample label blip at 102 s). pm MSE per profile, whole session / first 30 min / rest
[K²] (lsq → f0): C 53 1.24 / 9.06 / 0.26 → 0.21 / 0.47 / 0.18; A' 74 1.82 / 0.88 / 1.98 → 1.77 / 1.19 / 1.88; **B' 65
0.79 / 0.31 / 0.83 → 0.89 / 1.40 / 0.84, 72 0.74 / 1.41 / 0.53 → 0.93 / 2.04 / 0.59** (`step11_tables.json` → folds /
… / per_profile_errors).

* **Fold C**: f0 removes 53's start transient as well as the all-steady rule does (53: 7.11 → 2.88 ± 0.08 K; the C
  worst case is now an in-run error, 48 at 3.40 ± 0.04 K), has the lowest pooled MSE of every rule (0.50 ± 0.05 K²)
  and the lowest 4-target L∞ (4.81 ± 0.31 vs 5.51 all-steady, 7.14 lsq), and improves the after-burn-in errors
  (robust mean 2.09 → 1.95 K).
* **A'**: unlike the all-steady rule, f0 does not hurt the near-coolant rests — pm MSE 0.98 ± 0.08 vs lsq 0.99 ± 0.07
  (all-steady 1.29), L∞ 5.67 vs 5.65 K (74's label dip).
* **B'**: the pm worst case improves (4.96 → 4.37 K) but the MSE gets worse: pm +0.13 K² (noise 0.06), 4-target +0.106
  K² (noise 0.013), both at 2 Hz and at 0.25 Hz (0.879 ± 0.020 vs 0.773 ± 0.013). The cost sits in the first 30 min of
  BOTH sessions (65: 0.31 → 1.40 K², a near-coolant start spinning at 3,029 rpm; 72: 1.41 → 2.04 K², the warm start);
  the rest of each session is unchanged (0.83 → 0.84, 0.53 → 0.59 K²). f0's state at these two starts is a
  mid-session prior that does not fit them: the rest of the session shows the model itself is unchanged.

### 4.1 Gate (pre-registered §0.B; `step11_tables.json` → gate)

| gate | criterion | value | verdict |
| --- | --- | --- | --- |
| G1 | fold C pm raw L∞ ≤ 3.47 K | 3.398 K | **PASS** |
| G2 | fold C after burn-in not worse than lsq beyond seed noise | robust max −0.057 (noise 0.057), robust mean −0.136 (0.074), pooled MSE −0.304 (0.046) K / K² | **PASS** |
| G3 | A' and B' not worse than lsq beyond seed noise | A': pm MSE −0.011 (0.066), pm L∞ +0.014 (0.190), 4-target −0.008 / +0.014 → pass; **B': pm MSE +0.130 (0.063), 4-target MSE +0.106 (0.013), 0.25-Hz 4-target MSE +0.106 (0.013)** → fail; B' L∞ −0.589 / −0.010 / +0.035 → pass | **FAIL** (B' MSE) |
| G4 | window protocol on B': 4-target MSE ≤ 0.774 K² | 0.781 ± 0.026 K² | **FAIL** (by 0.007 K², the bound is the free run's mean + its seed std; the excess lies within f0's own seed std of 0.026) |

**Verdict: f0 is tested, not adopted as the declared comparable init** (G3 and G4 fail; reasons: B''s two session
starts, §4 and §5).

### 4.2 Product ablations (stator-winding temperature only; no temperature)

| fold | sw-lsq (zero states, winding fit) | **sw-f0** | cold | **cold-f0** (no temperature) |
| --- | --- | --- | --- | --- |
| C pm MSE / L∞ | 5.92 ± 0.09 / 26.93 ± 0.28 | 6.46 ± 0.06 / 16.92 ± 0.15 | 7.88 ± 0.19 / 30.56 ± 0.05 | 10.40 ± 0.19 / 22.94 ± 0.13 |
| A' pm MSE / L∞ | 1.45 ± 0.08 / 5.86 ± 0.22 | 4.93 ± 0.30 / 13.87 ± 0.06 | 1.52 ± 0.09 / 9.61 ± 0.32 | 11.39 ± 0.27 / 21.25 ± 0.36 |
| B' pm MSE / L∞ | 2.11 ± 0.14 / 9.96 ± 0.18 | 5.30 ± 0.38 / 20.52 ± 1.14 | 3.12 ± 0.13 / 12.08 ± 0.24 | 20.20 ± 1.85 / 37.73 ± 1.79 |

**Both product f0s are worse than their baselines at session starts**, except on warm starts: 53 (winding only 26.93 →
16.92 K, no temperature 30.56 → 9.17 K) and 48 (13.63 → 8.24, 17.27 → 4.68 K). On the near-coolant rests they
over-predict by 10-38 K within the first seconds (C 16: +14.5 K with the winding, +22.9 K without temperature; B' 65
+20.5 / +37.7 K): trained on states at t0 ≥ 5 min of drive cycles, they return the typical heat history of a running
session, and without the rotor temperature nothing tells them that a motor at standstill near the coolant temperature
has none. In the restart probe (§6, mid-session restarts) the same networks halve the error of their baselines
(winding only 13.95 → 6.76 K, no temperature 18.47 → 9.59 K). **Not usable for the product cold start as trained**: a
key-on estimator needs session-start-like training samples (long rests, t0 = 0 states) or a rest/run classifier in
front of it; the start-up policy stays.

## 5. pfNDM window protocol on B' (f0 as the per-window re-initialisation; `step11_tables.json` → window)

Stride 1 block, 6,637 windows (65: 4,868; 72: 1,769), 4-target MSE pooled over windows × 128 horizons × 4 targets; f0
gets the block mean of block j − 1 (one block, 4 s) and φ / T_c / T_a at step 8j; the free row reproduces step 9c
(0.756 ± 0.018 K² / 4.69 ± 0.25 K: yes).

| re-initialisation | 4-target MSE [K²] | 4-target L∞ [K] | pm MSE [K²] | pm L∞ [K] |
| --- | ---: | ---: | ---: | ---: |
| **f0 every window** | **0.781 ± 0.026** | 6.52 ± 0.33 | **0.682 ± 0.009** | 5.81 ± 0.75 |
| declared start rule every window (= step 9c 'steady') | 3.619 ± 0.915 | 17.95 ± 2.56 | 5.525 ± 2.004 | 12.04 ± 2.36 |
| free run (lsq at t = 0), no re-init | 0.756 ± 0.018 | 4.69 ± 0.25 | 0.756 ± 0.067 | 3.08 ± 0.21 |
| pfNDM (published, 5 seeds, torque input, 16-block f0) | 0.903 | 6.59 | – | – |
| step 9c min-change reset (best fixed reset) | 0.782 ± 0.050 | 7.91 ± 1.00 | 0.637 ± 0.029 | 7.28 ± 0.25 |

Per session (4-target MSE / L∞): f0 65 0.713 ± 0.025 / 6.11 ± 0.53, 72 0.971 ± 0.039 / 6.52 ± 0.33; free 65 0.695 ±
0.039 / 4.69 ± 0.25, 72 0.925 ± 0.048 / 3.82 ± 0.27. Horizon curve (4-target MSE, f0 / free): 0.165 / 0.743 at 4 s,
0.403 / 0.743 at 8 s, 0.845 / 0.744 at 16 s, **1.118 / 0.746 at 32 s**, 1.003 / 0.750 at 64 s, 0.776 / 0.755 at 2.1
min, 0.719 / 0.756 at 4.3 min, 0.801 / 0.765 at 8.5 min.

* **f0 is the first re-initialisation of our model that is competitive under the pfNDM protocol**: 0.781 ± 0.026 K²
  against pfNDM's 0.903 K² with one block of measured temperatures instead of 16 and without torque, and
  4.6× better than the declared fixed rule (3.62 K²); its pm MSE (0.682) is below the free run's (0.756). It does not
  beat the free run on the 4-target MSE (G4: 0.781 vs bound 0.774) and its L∞ (6.52 K) is worse than the free run's
  (4.69 K) and level with pfNDM's 6.59 K.
* The horizon curve shows the mechanism: right after the reset f0 is 4.5× better than the free run (4 s), then a
  transient peaks at 16-64 s (1.12 K² at 32 s) — the boundary states unwinding along the two weak directions of Π
  (singular values ≈ 0.045 / 0.025 vs the fit ridge 1e-3, step 9c) that the min-norm fit cannot place — then f0 is
  level with or below the free run at 2-4 min (0.776 / 0.719 vs 0.755 / 0.756 K²) and slightly above it at 8.5 min
  (0.801 vs 0.765 K²). The same signature as 9c's min-change reset.
* The comparison with pfNDM stays a protocol-matched number, not a claim of superiority on equal terms (their torque
  input, their windowed training and 16-block f0 vs our free-run-trained model and 1-block f0; 5 vs 3 seeds).

## 6. Restart probe on 58 / 71 (non-test; final fold-C f0s; `step11_tables.json` → probe)

246 restarts (t0 = 0 + 40 random t0 per profile and seed, 3 seeds), 30-min windows; the final fold-C f0s were trained
on fold C's full training set (the selection f0s without the A'/B' test profiles).

| rule | pm robust L∞ mean [K] | max [K] | session starts [K] | mid-session [K] | pm raw L∞ mean [K] | 4-target MSE mean [K²] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lsq | 4.182 | 13.55 | 2.686 | 4.219 | 4.452 | 6.283 |
| declared start rule (= all-steady) | 3.612 | 14.46 | 2.230 | 3.647 | 3.970 | 4.002 |
| running start, c̄ = 0 | 3.744 | 12.93 | 2.494 | 3.775 | 4.066 | 4.916 |
| **f0 (dense5-sp)** | **2.358** | **5.33** | 2.680 | **2.350** | 2.772 | **0.855** |
| winding only: zero states + fit | 13.710 | 49.92 | 4.115 | 13.950 | 13.800 | 34.167 |
| winding only: f0-sw | 6.914 | 20.68 | 13.117 | 6.759 | 7.121 | 6.648 |
| no temperature: cold | 18.133 | 45.33 | 4.812 | 18.466 | 18.257 | 57.015 |
| no temperature: f0-notemp | 9.830 | 28.40 | 19.351 | 9.592 | 10.055 | 18.631 |
| free run, full input history (reference) | 2.039 | 3.72 | 2.686 | 2.023 | 2.419 | 0.803 |

The final f0s reproduce the selection expectation on this signal (probe mean 2.358 K vs 2.360 K for the selection f0s;
the combined selection criterion J was 2.224 K with the CV half): for mid-session restarts f0 comes within 0.33 K of a
model with the full input history (2.350 vs 2.023 K) and cuts the worst restart from 13.6-14.5 K to 5.3 K; at the six
session starts it is level with lsq (2.680 vs 2.686 K) and behind the all-steady rule (2.230 K).

## 7. Size and inference cost (`step11_tables.json` → cost; fold C seed 0)

| f0 | parameters | MACs: f0 net | MACs: P(0) (the cell's loss net) | MACs: boundary fit | host fp32, 1 thread, batch 1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| all four temperatures | 443 | 385 | 304 | 352 | 93 µs |
| winding only | 428 | 370 | 304 | 64 | 102 µs |
| no temperature | 423 | 365 | 304 | 0 | 40 µs |

f0 runs once at key-on (or at a re-initialisation), never per step: the per-step cell, its export graph and the state
layout are unchanged. On the M55 it is ≈ 1,000 MACs once (the host time is Python overhead). Storage: 443 floats
(1.8 kB fp32) plus the boundary-fit matrix Π_rᵀ(Π_r Π_rᵀ + λI)⁻¹ (8 × 4 constants, foldable at export).

## 8. What the outcome means

* **f0 is tested, not adopted** as the declared comparable init: it passes G1 (C 3.40 K) and G2 and is neutral on A',
  but fails G3 on B''s MSE (+0.13 K² pm, +0.106 K² 4-target) and G4 narrowly (0.781 vs 0.774 K²). Both failures come
  from the start of B''s two sessions: f0 learned the state of a model inside a drive cycle and maps a start to the
  typical heat history of comparable temperatures and operating point; where the true pre-history differs (65 spinning
  up near the coolant temperature, 72 warm at standstill) its state is worse than lsq's for ≈ 30 min. lsq stays the
  declared comparable rule; f0 is a version ("SFAN-init") with a strong mid-session / window-protocol result.
* **The declared start rule (all-steady)** is reported as what it is: a rule that helps warm, hot-coolant and running
  starts (C 53 7.11 → 2.99 K; B' 72 4.96 → 3.77 K; non-test hot-coolant starts) and hurts near-coolant rests (A' MSE
  +0.30 K², fails its noise check; B' 65). The threshold sensitivity (n_thr 200 rpm / i_thr 20 A, J 3.184 vs 3.167 K)
  is not resolvable on the non-test data and is not evaluated on test.
* **No single initial-state rule using only t = 0 information is right for every start class** — now shown with
  non-test evidence for the fixed rules and with a learned estimator: the information that separates a motor at rest
  from one that has been running at the same temperatures is not in y0 and φ(0) alone. The fold-C worst case under
  the comparable protocol can be brought to the 3.3-3.4 K class (all-steady or f0), each at a cost elsewhere (A' or B').
* **Downstream consequences (if f0 were adopted later)**: the C constants header gains the f0 weights (443 floats +
  the 8 × 4 fit matrix) and a key-on routine; the NVM hand-over is unchanged (a saved running state beats any
  estimator); the product cold start still needs the start-up policy (§4.2: the winding-only and no-temperature f0s
  over-predict rests by 10-38 K).

## 9. Limitations

* f0 is distilled from the model's own continuous run on the fold's training profiles (t0 ≥ 5 min); its targets carry
  the lsq assumption of each training session's first minutes for the slow states, and its prior is that of a
  mid-session state (the reason for the B' and product-ablation failures). A training set with rest / key-on samples
  is the obvious next step; not done here (it would be design after seeing the test result).
* Selection on the 58 / 71 probe and the CV pool (seed-0 CV models, whose weights saw 62, 65, 72, 74); the selection
  f0s exclude every test profile of C, A', B', the final fold-C f0s use fold C's full training set (which contains the
  A'/B' test profiles 62, 65, 72, 74 — legitimate for fold C, disclosed).
* 3 seeds per fold; B' has 2 test sessions (one warm start); A''s worst sample under every rule is profile 74's 6-K
  label dip at 3.02 h, so A' L∞ cannot discriminate the rules.
* Information set t = 0 only (the lsq rule's); pfNDM's f0 sees 16 blocks (64 s) of measured temperatures and the
  window protocol favours a learned reset on information; torque excluded on our side.
* Part A: the selection criterion is a 30-min window metric; the A' cost is a full-session MSE effect on near-coolant
  rests, visible in the non-test full-session table of §0.A (mixed class) but not decisive under the declared J.
* Deviation from the brief: the brief's 1:1 balance was one of four candidates (state-only and 1:1 for a dense and a
  structured head); the prediction-only candidates were dropped before any selection evidence (
  compute); the recipe was fixed at 1,500 iterations from the training-loss plateau of a pilot on fold-C training data.

## 10. Files

Code: `src/thermal/models/sfan_init.py` (new), `src/thermal/train/sfan_runner.py` (additive step-11 block),
`scripts/11_start_rule.py` (new), `configs/init/f0.yaml` (new), `tests/test_step11_init.py` (new). Reports:
`reports/step11_start_rule.md`, `reports/step11_tables.{md,json}`, `reports/step11_select.json` (selection evidence,
876 restarts × rules), `reports/step11_eval.json` (window protocol per seed, probe rows, cost, the oracle-start
reproduction check), `reports/step11_progress.md`. Run folders (step-1 layout, B' also 0.25 Hz):
`reports/runs/{sfan__v3-dense__C, sfan__v3d-v1__A_prime, sfan__v3d-v1__B_prime}__{oracle-start, oracle-f0, sw-f0,
sw-lsq, cold-f0}__dg-slew1__s{0,1,2}` (45 folders; the f0 folders carry f0.pt, f0_log.csv, f0_info.json); f0 trainings
`reports/runs/_step11_f0/` (32 selection + 27 final).

Runtimes: select-a 21 s, select-a-sensitivity 32 s, f0 selection 4 s (state-only) / 317-417 s (1:1) per job, 3,092 s
for the 24 resumed jobs with 2 in parallel; select-b 14 s; final f0s 193-431 s per job, 4,960 s for 27 jobs with 2 in
parallel; evaluate 9.9 s (start rule) + 33.5 s (f0 folders, window protocol, probe, cost); collect < 10 s.

## 11. Tests (`tests/test_step11_init.py`, 14 tests)

Operating point units and the running mask (thresholds, 'always', inf); start-rule dispatch per lane against the
running-start and lsq states (both correction settings) and in full-session predictions; the shared boundary fit
equals the lsq rule exactly (s = 0, c̄ = 0), the running start (s = P(0)) and the all-steady fixed point; the assembled
state reproduces the measured rows exactly with a well-conditioned Π and a vanishing ridge (all four rows; winding
row); the f0 parameter budget for every configured variant / ablation (dense5 443, mix10 459, sw 428, notemp 423;
hidden 8 rejected); output bounds of saturated f0s (s ∈ [0, 1], |c̄| ≤ r_max, margin ∈ [0, M_max], boundary fit /
cold boundary); a tiny end-to-end on synthetic profiles (sample targets = the continuous run's state before t0, the
model's weights and requires_grad untouched by training, save / load, full-session prediction, the oracle restart
probe and window truncation); the default SFAN forward bit-identical to the step-10 golden file after the step-11
hooks were exercised.
