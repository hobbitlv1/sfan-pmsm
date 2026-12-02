# Step 10 -- version A-fb pilot: temperature-dependent losses on sfan_v3d (fold C, seed 0)

Motivation: the anchored copper channel's step gain to pm is negative in every trained signed-residue seed. Code: `src/thermal/models/sfan.py` (step-10
options, all off by default), `src/thermal/train/sfan_runner.py` (arms, teacher forcing, closed-loop fine-tune,
diagnostics), `configs/model/sfan_v3d_{rpos,fb_copper,fb_all}.yaml`, `scripts/10_feedback.py`,
`tests/test_step10_feedback.py`. Tables: `reports/step10_tables.json` (every number below is quoted from it).

**Seed 0 alone decides nothing.** This is phase 1 (implementation, tests, stability checks, one seed per new arm); the
adoption decision needs the 3-seed matrix (phase 2) and the clean confirmation on A'/B'.

## 0. Pre-registered gate (written before any test number of the new arms existed)

At the time of writing, the three seed-0 runs were training (epoch ≈ 40 of 800) and no `metrics.json` / `preds.npz`
of `v3d-rpos`, `v3d-fb-copper`, `v3d-fb-all` existed. The base numbers (step-3 `v3-dense` runs) were visible -- they are
published in `reports/step3_readout_drift.md` / `step4b_losses.md` -- and fold C is already a tuned fold:
fold-C decisions extend the disclosed tuning; A'/B' are the clean confirmation (phase 2, not now).

**Arms** (fold C, V1 loss `configs/loss/v1.yaml`, 800 epochs, same seeds as the base; paired = same seed -> same
initial weights, augmentation draws and lane order; verified: every common parameter is bit-identical at init and the
effective residues equal the base's 2 K):

| arm | config | what changes vs base |
|---|---|---|
| base | `sfan__v3-dense__C__*__s{0,1,2}` (step 3, not re-run) | -- |
| rpos | `sfan_v3d_rpos.yaml` | copper residues R_o,k,1 = softplus(r_o,k) ≥ 0 for every output o and pole k (control arm: the sign constraint alone) |
| fb-copper | `sfan_v3d_fb_copper.yaml` | rpos + P_1 = ĩ_s² (1 + α (T̂_sw,t−1 − 20 °C)), α = 0.006 σ(a) per K (init 0.0039) |
| fb-all | `sfan_v3d_fb_all.yaml` | fb-copper + (T̂_sw, T̂_pm)_t−1 / 180 °C as two extra inputs of the learned loss net (P_2..P_6), \|W_fb\| ≤ 0.25 |

**Evaluation**: fold C test G = {16, 20, 48, 53, 60}; init protocols oracle-lsq (the declared comparable rule) and cold;
feedback models are evaluated in closed loop (fixed point of the scan == the sequential step loop with self-feedback).

**Primary metrics** (rotor pm unless stated; per init protocol; lower = better):

* P1 \|e\| at argmax y, mean over the 5 profiles (metric `abs_err_at_argmax_y`; per profile listed);
* P2 mean \|e\| over the top 5 % of y, mean over the 5 profiles (`mean_abs_err_top5pct_y`);
* P3 peak-window under-prediction: per profile max over t ∈ [t* − 10 min, t* + 10 min] of (y − ŷ), t* = argmax y;
  reported as mean over the 5 profiles (decision) and max over the 5 profiles;
* P4 stator-winding pooled MSE over G.

**Secondary**: pooled pm MSE; pm raw L∞ (max over G); pm robust L∞ after the 20-min burn-in (max over G); the
profile-20 event: (a) peak shortfall y − ŷ at t* = argmax y_pm (2.80 h, end of the 5,750 rpm / 208 A segment; > 0 =
under-prediction), the same for the stator winding at its local maximum within [t*_pm − 20 min, t*_pm + 5 min];
(b) cool-down error = the most negative robust error ŷ − med5(y) of pm in [t*, t* + 30 min] (and its time); also P1-P3
on the stator winding (informational: the copper feedback acts first on the winding).

**Expected (stated before the numbers)**: the fold-C worst case (raw L∞) is NOT expected to move (profile 53's lsq
start transient; profile 20's cool-down runs at 155 A after the 208 A segment, a convection/time-constant
error rather than a loss error). The feedback is expected to act on the hot-region metrics (P1-P3), on the winding
(P4) and on the profile-20 peak shortfall.

**Stability checks (must pass before any comparison is used; failure -> stop the matrix, report, keep the arm as
"tested, not adopted")**:

1. bound on the feedback weights: hard bounds by construction -- α ≤ 0.006 / K (sigmoid parametrisation) and
   \|W_fb\| ≤ 0.25 per weight (W_fb = 0.25 tanh(V)); reported: the learned α and max \|W_fb\|;
2. empirical loop gain (finite-difference dP/dT̂ at the operating points of the closed-loop trajectories × the spine's
   DC gain from P to T_sw / T_pm): spectral radius of the 2 × 2 loop matrix, max over all 62 training profiles and the
   7 fold-C evaluation profiles, must be < 0.5 ("well below 1"); also the L1-bound version;
3. two-init convergence: the sequential step loop on test profile 20 (and 53 as a large-offset case) from the lsq and
   cold initial states; the output difference must fall below 0.1 K before the profile ends; the decay time constant
   is reported next to the same test on base and rpos (feedback-induced slowing = the content);
4. step-loop match (also the future export-equivalence test): the sequential step loop with true self-feedback vs the
   final training pass (3 fixed-point passes from the teacher signal, as in the fine-tune) over every fold-C test profile
   under both inits: max deviation ≤ 0.05 K; and vs the converged closed-loop scan ≤ 0.01 K (float32).

**Adoption rule (phase 2, 3 seeds; the step-4b rule)**: an arm is adopted only if, for BOTH oracle-lsq and cold and in
3/3 seeds, the paired difference (arm − base) is negative on at least 3 of the 4 primary metrics and none of the four
is worse by more than the base's seed-to-seed std of that metric, AND the {58, 71} selection rule (mean over 58 and 71
of the cold robust L∞ after burn-in) and the restart probe (mean robust L∞ after burn-in over the cold re-starts at
30/60/90/120 min inside 58 and 71) are not worse by more than 0.1 K (the step-4b tie tolerance) in 3/3 seeds.
Otherwise the arm is "tested, not adopted" -- a legitimate version either way. Seed 0 here only says whether the
matrix is worth running.

<!-- results below were added after the runs finished -->

## 1. What was built

**Model (`src/thermal/models/sfan.py`, all options off by default).** New `SFANConfig` fields
`copper_residue_nonneg`, `copper_temp_coeff` (+ `copper_alpha_max_per_k` 0.006, `copper_alpha_init_per_k` 0.0039,
`copper_t_ref_c` 20), `feedback_inputs` (+ `feedback_w_max` 0.25, `feedback_scale_c` 180, `feedback_t_min_c` −40,
`feedback_t_max_c` 180), `feedback_max_passes` 60, `feedback_tol_k` 1e-3.

* rpos: the residues live in `dyn.R_raw`; `dyn.R` returns the effective tensor (copper column = softplus(raw), the
  others raw), so every reader of `dyn.R` -- spine, lsq oracle init, headroom, learned constants, the step-7 export --
  sees the constrained values. Initialised with softplus⁻¹(2 K): the effective residues equal the base's 2 K exactly.
* fb-copper: P_1,t = ĩ_s,t² (1 + α (T̂_sw,t−1 − 20 °C)) with α = 0.006 σ(a) (`dyn.cu_alpha_logit`, init 0.0039) and the
  fed-back temperature clamped to [−40, 180] °C, so 0.64 ≤ 1 + α (T − 20) ≤ 1.96: P_1 stays non-negative and bounded
  (BIBO kept even in closed loop).
* fb-all: the learned loss net's first layer gets W_fb (T̂_sw, T̂_pm)_t−1 / 180 °C with W_fb = 0.25 tanh(V), V = 0 at
  init (no RNG draw: the rest of the initial weights are the base's). Not into the pole schedule, not into the readout
  (both read φ and the states only).
* The thermal network is unchanged and passive (same bounded real poles, states in [0, 1], unit DC gain from the
  boundary); only the Hammerstein source is state-dependent. Strictly proper: the fed-back value is the previous step's
  output and the delayed-injection one-pole adds one more sample, so a change of the fed-back temperature at step t
  reaches the outputs at t + 1 at the earliest (test `test_feedback_is_strictly_proper`).
* State: `SFANState.fb_prev` = the pending (T̂_sw, T̂_pm)_t−1 (73 → 75 floats); first step after a fresh initial state =
  the outputs read from that state (`output_of_state`: ≈ y(0) under lsq, T_b under cold).
* `forward_profiles(..., feedback=fb)` = one parallel scan with a given delayed feedback sequence (teacher forcing or a
  fixed-point pass); `feedback=None` on a feedback model = `forward_closed_loop`, the fixed point of the scan (waveform
  iteration to 1e-3 K), so every existing evaluation caller (`predict_inputs`, `predict_batch`, the restart probe, the
  three evaluation folders) is closed-loop and can never silently use measured temperatures; `forward_step_loop` = the
  sequential loop with true self-feedback (the reference). `hold_state` / `forecast_hold` / `headroom` / `fill_pending`
  raise `NotImplementedError` for feedback models (the closed forms become an iteration), the export cell refuses
  `feedback_inputs` models.
* Default unchanged: `tests/test_step10_feedback.py::test_default_forward_bit_identical_to_pre_step10_code` compares the
  scan (cold / lsq), final state, a 40-step loop, a hold forecast, the headroom, the parameter names, counts and state
  widths of five default configurations (default, v3d, drift 'init', observer, ZOH-Wiener) with a golden file
  (`tests/data/step10_golden_default.npz`) generated with the committed step-9 `sfan.py` before any edit: bit-identical;
  the finished base run s0, loaded with the step-10 code, reproduces its stored predictions on profiles 20 and 71
  (lsq) within 1e-3 K (`test_base_run_predictions_reproduced`; a spot check, not all seven profiles, not bit-exact).

**Runner (`src/thermal/train/sfan_runner.py`).** Variants `v3d-rpos`, `v3d-fb-copper`, `v3d-fb-all`
(`STEP10_VARIANTS`); `RunSpec.fb_finetune_{epochs, passes, lr_factor, ema}`, `fb_divergence_k`; parameter groups:
`R_raw` with the residues (lr 1e-2, no weight decay), `cu_alpha_logit` with η, ϖ (lr 3e-3, no weight decay), `fb_v` with
the nets (weight decay 1e-4); teacher forcing and the closed-loop fine-tune inside `run_sfan` (switched on only for
feedback models); helpers `teacher_signal`, `teacher_feedback`, `predict_step_loop`, `predict_training_pass`,
`predict_closed_loop`, `loop_gain`, `two_init_convergence`, `step10_constants`; `learned_constants` gets a `step10`
block. **Script** `scripts/10_feedback.py` (`train`, `diagnose`, `collect`). **Configs**
`configs/model/sfan_v3d_{rpos,fb_copper,fb_all}.yaml` (= `sfan_v3d.yaml` + the step-10 block; the test checks that
nothing else differs and that the initial weights are the base's for the same seed). **Tests** 19 new
(`tests/test_step10_feedback.py`).

## 2. Training recipe

**Phase 1 -- teacher forcing (800 epochs, the base schedule unchanged).** The fed-back temperatures are the measured
T_sw, T_pm, slew-limited at 1 K/step (the C-contract de-glitch of the S1 sensor path), shifted with the profile's
±5 K augmentation draw (the limiter is shift-equivariant), delayed one step (fb_0 = y(0), fb_t = y(t − 1)). The
scan stays parallel: one forward per batch as in the base. Validation (cold init, profile 71, every 5 epochs, the
base's early-stopping score) runs the **closed loop** -- selection must reflect the deployed model, and closed-loop
validation catches a loss net that leans on the measured temperatures (an information leak only teacher forcing
offers; fb-all could otherwise learn an observer-like shortcut that disappears or compounds in closed loop).

**Phase 2 -- closed-loop fine-tune (100 epochs).** lr 0.1 × the base on every group (3e-4 nets / η / ϖ / α, 1e-3
δ / R), cosine to a further 0.1 ×, no warm-up, EMA 0.99, gradient clip 1.0, V1 at full weight from the first epoch
(loss epoch offset 800, so the warm-up / ramp is not replayed), fresh augmentation draws and lane orders (epochs
800-899 of the same streams), closed-loop validation every 5 epochs, best restored. **Per batch three fixed-point
passes**: pass 1 teacher-forced, pass 2 (no gradient) fed by pass 1's own delayed outputs, pass 3 (with gradient, the
fed-back sequence detached) fed by pass 2's. Why passes within the batch and not "previous epoch's predictions": the
augmentation redraws the ±5 K shift and the current noise every epoch and the copper factor uses the absolute
T_sw − 20 °C (not shift-equivariant), so a previous-epoch prediction is stale by up to 10 K, and its weights are a
whole epoch old; within a batch the iteration is a contraction with the loop gain g as its rate (the spine part of the
loop is a positive system for the copper channel once its residues are non-negative, so its sup-norm gain equals its
DC gain), and the residual of pass 3 is ≈ g² × (pass-2 residual) -- measured below. The neglected gradient through the
feedback is O(g). A divergence guard aborts when the pass-to-pass change grows above 5 K.

## 3. Stability checks (seed 0) -- all four pass

Numbers from `reports/step10_tables.json` → `arms.<arm>.0.diag` (`scripts/10_feedback.py diagnose`, also stored as
`reports/runs/<run>/feedback_diag.json`) and `arms.<arm>.0.timing.feedback` (the run's `metrics.json`).

| check | criterion | fb-copper | fb-all |
|---|---|---|---|
| 1. feedback-weight bound (hard, by construction) | α ≤ 0.006 / K; \|W_fb\| ≤ 0.25 | α = 0.00529 / K (88 % of the bound; 0.00529 after phase 1) | α = 0.00527 / K; max \|W_fb\| = 0.163, 0 % of the 32 weights at the bound |
| 2. loop gain, spectral radius of the 2 × 2 loop matrix, max over the 62 training profiles (closed loop, lsq) | < 0.5 | **0.294** (copper only, = ‖L‖∞ = L1 bound; profile 36 at 3.07 h, ĩ_s² = 0.955 (361 A), T̂_sw = 124 °C) | **0.308** (‖L‖∞ 0.321, L1 bound 0.334, copper part 0.283; profile 36 at 3.01 h) |
| ... over the 7 fold-C evaluation profiles (lsq / cold) | < 0.5 | 0.277 / 0.277 (profile 58) | 0.294 / 0.294 (L1 bound 0.324; profile 58) |
| ... after the teacher-forced phase (before the fine-tune) | < 0.5 | 0.292 | 0.307 (L1 bound 0.334) |
| copper reference α · Σ_k R_sw,k,1 at ĩ_s² = 1 (370 A) | brief: ≈ 0.3 | 0.308 (G_sw,cu = 58.2 K) | 0.296 (G_sw,cu = 56.2 K) |
| 3. two-init (step loop, lsq vs cold), profile 20 | Δ < 0.1 K | Δ0 4.49 K → < 0.1 K after 5,825 s, τ_fit 2,304 s | Δ0 4.45 K → 5,373 s, τ 1,941 s |
| ... profile 53 (32 K warm start) | Δ < 0.1 K | Δ0 30.05 K → 10,028 s, τ 2,270 s (final 0.007 K) | Δ0 29.95 K → 9,590 s, τ 2,011 s (final 0.003 K) |
| ... same models, feedback switched off (α → 0, W_fb = 0), 20 / 53 | reference | 5,833 s, τ 2,300 s / 10,007 s, τ 2,271 s | 5,218 s, τ 1,935 s / 9,199 s, τ 2,026 s |
| 4. step loop (true self-feedback) vs the final training pass (3 passes from the teacher signal), max over the 5 test profiles × 4 outputs | ≤ 0.05 K | **0.0087 K** lsq / **0.0084 K** cold (largest on profile 20) | **0.0106 K** lsq / **0.0141 K** cold (largest on 20 / 53) |
| ... vs the converged closed-loop scan (tol 1e-3 K; 1e-5 K) | ≤ 0.01 K | 9.2e-5 / 9.9e-5 K (lsq), 9.9e-5 / 8.4e-5 K (cold) | 7.6e-5 / 6.1e-5 K, 6.9e-5 / 6.9e-5 K |

Reference two-init numbers (no feedback): base 20: < 0.1 K after 6,053 s, τ 2,754 s; 53: 11,081 s, τ 2,572 s; rpos
6,033 s / τ 2,763 s and 11,069 s / τ 2,545 s. **Reading**: the loop gain is well below 1 everywhere (max 0.31; the
copper value at full scale is the brief's ≈ 0.3), the fixed point converges geometrically (closed-loop evaluation: 7-8
passes to < 1e-3 K; in the fine-tune the pass-3 change was 0.046 / 0.062 K median, 0.15 / 0.17 K max over all
augmented training batches, from a teacher-vs-model gap of 6.2 / 6.4 K median, 9.0 K max), and the step loop equals
the scan to the float32 floor (≤ 1e-4 K) -- the step loop is the deployment path, so the training/deployment mismatch
of the fine-tune is ≤ 0.014 K on the test profiles. The two-init decay is NOT slowed measurably by the feedback (on vs
off within 1 % in τ; fb-all 53 reaches 0.1 K 6 min later with the feedback on): both test windows run at low to
moderate current, where α ĩ_s² G is small; at the worst operating point the copper-dominated mode would be slowed by
at most 1/(1 − 0.29) ≈ 1.4×. The feedback arms decay FASTER than base (τ 2,304 / 1,941 s vs 2,754 s) because they
learned faster slow poles (slowest pole at standstill 63.4 / 57.8 min vs 68.9 min for base, `learned_constants.json`),
not because of the feedback. Gate item "stability measured, not assumed": passed for both feedback arms; the matrix may
continue.

## 4. Learned constants: the sign constraint and the copper coefficient

DC gains G_o,j = Σ_k R_o,k,j [K per unit P] (`arms.<arm>.0.diag.constants`):

| arm | copper → pm | copper → sw | copper → st | copper → sy | pm row, channels 1..6 | sw row, channels 1..6 | min copper residue |
|---|---|---|---|---|---|---|---|
| base | 2.55 | 62.61 | 34.32 | 24.28 | 2.6, 22.9, 20.3, 31.3, 17.5, 17.4 | 62.6, 22.7, 19.0, 15.9, 23.1, 20.4 | −2.11 |
| rpos | 8.73 | 63.79 | 35.56 | 25.28 | 8.7, 21.7, 19.3, 31.7, 16.5, 16.1 | 63.8, 23.1, 18.9, 15.2, 23.0, 20.2 | +0.150 |
| fb-copper | 10.74 | 58.17 | 33.59 | 22.22 | 10.7, 21.9, 19.3, 29.5, 16.2, 15.9 | 58.2, 14.5, 16.0, 14.1, 20.3, 19.6 | +0.145 |
| fb-all | 10.13 | 56.20 | 33.30 | 23.40 | 10.1, 21.9, 19.5, 29.0, 16.1, 15.6 | 56.2, 14.5, 15.8, 14.4, 20.6, 19.6 | +0.149 |

Copper residues to pm per pole (τ0 ≈ 0.8 … 47 min): base −2.11, −1.60, −1.33, −0.82, +0.76, +2.19, +2.57, +2.88 K (the
negative fast residues are the §25 headroom finding: a negative step gain to pm at ≤ 5 min); rpos +0.15, +0.19,
+0.23, +0.30, +0.86, +1.96, +2.37, +2.68 K; fb-copper +0.15 … +3.27 K; fb-all +0.15 … +3.14 K. **The constraint costs
nothing measurable** (rpos − base on every metric within the base seed std, §5), the other channels absorb the change
(pm DC from the copper channel 2.6 → 8.7 K, the learned channels −1.3 … +0.4 K each), and with every R_pm,k,1 ≥ 0.15 K the
§4.1.8 closed-form copper headroom is feasible again by construction (G_1(N) > 0 for every N; `headroom()` was not
exercised on the rpos model here). The copper coefficient is learned at
**α = 0.0053 / K** (fb-copper 0.00529, fb-all 0.00527), 1.36 × copper's 0.0039 / K and 88 % of the 0.006 bound: the
channel also absorbs other temperature-dependent effects (or the measured winding temperature is below the hot-spot
temperature that sets the copper resistance) -- see the winding result in §5. With the feedback the winding's copper
DC gain at the reference temperature drops (63.8 → 58.2 / 56.2 K) and the hot-winding copper heating rises
(1 + 0.0053 × 100 K = 1.53 ×: ≈ 89 K per unit ĩ_s² at T̂_sw = 120 °C).

## 5. Paired seed-0 comparison (fold C test G, closed loop for the feedback arms)

`arms.<arm>.0.<init>.aggregate` and `paired.<arm>.0.<init>` of `step10_tables.json` (all columns also in
`reports/step10_tables.md`). P1-P3 on pm (K), P4 = winding pooled MSE (K²); "base std" = the base's seed-to-seed std
over seeds 0-2 (ddof 0), the noise level of one seed. Lower = better.

**Oracle (rule lsq)**

| arm | P1 \|e\| at argmax y | P2 \|e\| top-5 % y | P3 peak-window under (mean) | P3 (max) | P4 winding MSE | pm pooled MSE | pm raw L∞ | pm robust L∞ >20 min | sw \|e\| at argmax y | sw \|e\| top-5 % y | sw peak-window under |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base s0 | 0.61 | 0.59 | 1.32 | 2.74 | 0.75 | 0.83 | 8.09 | 2.74 | 0.91 | 0.76 | 1.75 |
| rpos | 0.64 | 0.60 | 1.33 | 2.74 | 0.74 | 0.87 | 8.23 | 2.74 | 0.89 | 0.75 | 1.70 |
| fb-copper | 0.54 | 0.46 | 1.23 | 2.22 | 0.75 | 0.90 | 8.77 | 2.53 | 0.77 | 0.97 | 1.79 |
| fb-all | 0.58 | 0.46 | 1.24 | 2.38 | 0.77 | 0.94 | 9.19 | 2.48 | 0.68 | 0.97 | 1.70 |
| base std (3 seeds) | 0.06 | 0.01 | 0.14 | 0.25 | 0.09 | 0.05 | 0.99 | 0.06 | 0.08 | 0.13 | 0.13 |
| Δ rpos | +0.03 | +0.01 | +0.00 | +0.00 | −0.01 | +0.04 | +0.14 | +0.00 | −0.02 | −0.01 | −0.05 |
| Δ fb-copper | −0.07 | −0.13 | −0.09 | −0.52 | −0.00 | +0.07 | +0.68 | −0.21 | −0.14 | +0.21 | +0.04 |
| Δ fb-all | −0.03 | −0.13 | −0.08 | −0.36 | +0.02 | +0.11 | +1.10 | −0.26 | −0.23 | +0.21 | −0.05 |

**Cold**

| arm | P1 | P2 | P3 (mean) | P3 (max) | P4 winding MSE | pm pooled MSE | pm raw L∞ | pm robust L∞ >20 min | sw \|e\| at argmax y | sw \|e\| top-5 % y | sw peak-window under |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base s0 | 0.57 | 0.48 | 1.41 | 2.75 | 1.04 | 7.69 | 30.61 | 9.10 | 0.91 | 0.77 | 1.75 |
| rpos | 0.56 | 0.48 | 1.41 | 2.75 | 1.02 | 7.66 | 30.60 | 9.01 | 0.89 | 0.76 | 1.70 |
| fb-copper | 0.55 | 0.38 | 1.31 | 2.43 | 1.16 | 7.55 | 30.91 | 8.72 | 0.75 | 0.97 | 1.78 |
| fb-all | 0.59 | 0.39 | 1.31 | 2.39 | 1.19 | 7.55 | 30.89 | 8.68 | 0.66 | 0.98 | 1.69 |
| base std (3 seeds) | 0.08 | 0.04 | 0.15 | 0.25 | 0.04 | 0.19 | 0.05 | 0.13 | 0.07 | 0.12 | 0.14 |
| Δ rpos | −0.01 | +0.00 | +0.01 | +0.00 | −0.02 | −0.03 | −0.01 | −0.08 | −0.02 | −0.01 | −0.05 |
| Δ fb-copper | −0.01 | −0.09 | −0.10 | −0.32 | +0.13 | −0.15 | +0.30 | −0.38 | −0.16 | +0.20 | +0.03 |
| Δ fb-all | +0.02 | −0.08 | −0.10 | −0.36 | +0.15 | −0.15 | +0.28 | −0.42 | −0.26 | +0.21 | −0.07 |

Primary metrics improved (of 4): oracle rpos 1, fb-copper 4 (P4 a tie, −0.002), fb-all 3; cold rpos 2, fb-copper 3,
fb-all 2. Primary metrics worse than the base std: none under oracle; P4 (winding MSE) for fb-copper (+0.13 vs std 0.04)
and fb-all (+0.15) under cold.

Where the changes sit (`arms.<arm>.0.oracle.per_profile`): the pm hot-region gains come from profiles 20 (top-5 %
\|e\| 1.39 → 1.06 K, fb-copper) and 48 (0.58 → 0.31 K); the winding's top-5 % loss from 48 (0.47 → 1.23 K: the
feedback model over-predicts the 128 °C winding peak of the warm start by ≈ 1.2 K on average over its hottest 5 %)
and 16 (0.32 → 0.69 K), while 20's winding improves (1.44 → 1.26 K). The pm peak window of 48 gets worse (1.76 →
2.21 K) while 20's improves (2.74 → 2.22 K). The raw pm L∞ (profile 53's lsq start transient / cold start) was not
expected to move and moves within its noise under lsq (+0.68 vs std 0.99) but by +0.30 K under cold (std 0.05).

## 6. The profile-20 event (pm 105.9 °C at 2.80 h, end of the 5,750 rpm / 208 A segment)

`arms.<arm>.0.<init>.p20_event` (oracle; cold differs by ≤ 0.01 K -- profile 20 is a near-coolant start):

| arm | pm peak shortfall y − ŷ at argmax y | sw shortfall at its local max (2.79 h, 120.9 °C) | pm ±10-min max under-prediction | cool-down min robust error ŷ − y (time) | cool-down mean robust error (30 min) |
|---|---|---|---|---|---|
| base s0 | +1.44 | +2.61 | 2.74 | −2.74 (2.872 h) | −1.13 |
| rpos | +1.48 | +2.59 | 2.74 | −2.74 (2.872 h) | −1.18 |
| fb-copper | **+1.00** | +2.64 | **2.22** | **−2.22** (2.809 h) | **−0.66** |
| fb-all | +1.06 | +2.74 | 2.38 | −2.38 (2.809 h) | −0.82 |
| base std (3 seeds) | 0.26 | 0.15 | 0.25 | 0.25 | 0.27 |

The feedback arms reach the rotor peak 0.45 K (fb-copper) / 0.38 K (fb-all) closer than base and cut the worst
cool-down under-prediction by 0.52 / 0.36 K (the worst point moves from 4.4 min to 0.6 min after the peak) -- the
fold-C after-burn-in worst case is this event, hence the robust L∞ >20 min gain in §5. The **winding** peak shortfall
does not move (2.61 → 2.64 / 2.74 K): the temperature coefficient raises the rotor's copper heating (copper → pm DC gain
2.6 → 10.7 K plus the ×1.5 hot-winding factor) more than it fixes the winding peak. rpos alone does nothing here, so the
gain is the temperature dependence, not the sign constraint. One seed: the shortfall gain is 1.7 × the base std.

## 7. Selection-side signals (non-test; the step-4b agreement rule)

| arm | {58, 71} rule (cold robust L∞ >20 min, mean) | Δ vs base | restart probe (mean robust L∞ >20 min over 7 cold re-starts in 58 / 71) | Δ vs base | restart max |
|---|---|---|---|---|---|
| base s0 | 3.15 | -- | 5.91 | -- | 12.10 |
| rpos | 3.25 | +0.10 | 5.93 | +0.02 | 12.18 |
| fb-copper | 3.08 | −0.07 | 5.98 | +0.07 | 12.54 |
| fb-all | 3.04 | −0.11 | 6.07 | +0.16 | 12.60 |

Base seed std: rule 0.15 K, restart probe 0.11 K (`base_seed_std`). The rule agrees with the test direction for both
feedback arms; the restart probe (hot-rotor unknown starts) is slightly worse for both, beyond the 0.1-K tolerance for
fb-all.

## 8. Reading of seed 0 against the pre-registered rule (seed 0 alone decides nothing)

* **rpos**: neutral -- every difference within the base std, rule +0.10 K (at the tolerance), probe +0.02 K. As an
  accuracy arm it does not "improve the primary metrics"; it is the structural control, and it costs nothing while
  making every copper residue non-negative (the §4.1.8 headroom closed form is feasible by construction; not exercised). Worth carrying into
  phase 2 as the control and as a candidate structural default (its own decision, not an accuracy claim).
* **fb-copper**: the hypothesis direction on the rotor -- P1-P3 better under both inits (P2 −0.13 / −0.09 K, P3 max
  −0.52 / −0.32 K), robust after-burn-in worst case −0.21 / −0.38 K, profile-20 peak shortfall −0.45 K, rule −0.07 K --
  but the winding pays: top-5 % \|e\| +0.21 K under both inits, cold winding MSE +0.13 K² (> 3 × std), pm pooled MSE
  +0.07 K² under lsq. Seed 0 therefore does NOT meet the pre-registered rule (cold: P4 worse than the base std).
* **fb-all**: the same pattern, weaker on the rotor peak, worse on the winding and on the restart probe (+0.16 K):
  seed 0 does not meet the rule either; the two extra inputs add 32 parameters, use 65 % of their bound and buy nothing
  over fb-copper here.
* Status after phase 1: all three arms implemented, tested and stable; fb-copper is the only one whose seed-0 signal
  justifies seeds 1-2 (with rpos as the control). Suggested (not run, a phase-2 decision): an fb-copper variant with α
  fixed at the copper value 0.0039 / K, to test whether the winding cost comes from the learned α = 0.0053 (1.36 × copper)
  absorbing other effects. If phase 2 confirms the winding cost, the arm stays "tested, not adopted".

## 9. Timing (M4, 4 threads per run, the three runs in parallel; a system indexer used ≈ 1.4 cores meanwhile)

| run | phase 1 (800 epochs) | loop gain + fine-tune (100 epochs) | train total | wall | median epoch | fine-tune epoch |
|---|---|---|---|---|---|---|
| rpos | 3,601 s | -- | 3,601 s | 3,607 s | 4.57 s | -- |
| fb-copper | 3,660 s | 603 s (fine-tune 591 s) | 4,263 s | 4,271 s | 4.59 s | 5.80 s |
| fb-all | 3,724 s | 578 s (567 s) | 4,302 s | 4,307 s | 4.67 s | 5.89 s |
| base s0 (step 3: 2 threads, 5 parallel jobs) | 5,766 s | -- | 5,766 s | 5,771 s | 7.10 s | -- |

The fine-tune adds 16 % to a feedback run (3 scan passes per batch ≈ 1.26 × a teacher-forced epoch). Diagnostics per
run (`diagnose`): 33-43 s for base / rpos (restart probe 0.2-0.3 s, two-init step loops 32-42 s), 62-68 s for the
feedback arms (step-loop match 21-25 s, loop gain over 69 profiles 7-9 s). The closed-loop evaluation needs 7-8 scan
passes per batch: 0.8-1.6 s for the 7 evaluation profiles per init protocol (base / rpos 0.4 s; `predict_time_s`).

## 10. Downstream consequences if a feedback arm were adopted

1. **Per-step cell**: fb-all's NPU cell gains two inputs ((T̃_sw, T̃_pm)_t−1 → 2 more columns of the loss net's first
   Gemm, +32 weights; `SFANExportCell` refuses such models for now); fb-copper leaves the NPU cell unchanged -- P_1 is
   formed on the M55 (one multiply-add with α, T_ref and the clamp).
2. **The C state update carries ŷ**: +2 floats of state (73 → 75: the pending T̂_sw, T̂_pm); step t's outputs must be
   formed before step t+1's loss channels (the order already used), the NVM hand-over stores them (or recomputes them
   with `output_of_state`), and the golden vectors / board replay must be generated with the step loop (the existing
   firmware is a step loop anyway; the scan-vs-loop equivalence is now a fixed-point statement, checked to ≤ 1e-4 K).
3. **Constants fingerprint changes**: α, T_ref, clamp limits, W_fb and (rpos) the softplus-constrained R. The export
   module reads `dyn.R`, which already returns the effective residues, but its constants dict / `c_header` do not yet
   carry α, T_ref, the clamp or W_fb.
4. **`hold_state` closed forms become an iteration**: with P_1 = P_1(T̂_sw(t + n)) the a^N closed form is invalid
   (hold / what-if / `current_headroom` raise `NotImplementedError` for feedback models). Options: chained sub-holds with
   the copper factor re-evaluated every M steps (as the 30-s re-freezing of the corrections, §25) or a fixed point per
   hold (contraction, loop gain < 1). The copper-channel headroom closed form of §4.1.8 becomes feasible with
   non-negative residues (rpos), but under fb-copper its copper term is ρ² ĩ_s² (1 + α (T − 20)) -- a scalar fixed point.
5. **Conformal offsets need recalibration**: the version-Q offsets (3.80 / 2.80 K at α = 0.10) were calibrated on base
   fold models; the 5 CV fold models + margin heads must be retrained with the adopted arm.
6. **Training / evaluation cost**: +16 % per run (fine-tune), closed-loop evaluation 7-8 scan passes.
7. Not combined with the drift state, the S2 observer or the Wiener variant (`SFANConfig` raises); int8 calibration would
   need the fed-back temperatures in the calibration set.

## 11. What was not done, deviations, caveats

* Phase 2 (seeds 1-2, folds A'/B') not run, by the brief. Seed 0 is one sample per arm (sign test p = 0.5).
* Not built: export / int8 / C header for feedback models; hold, what-if and headroom for feedback models; version Q
  (margin head) on a feedback base (`margin_items` would run the closed loop -- untested).
* The fine-tune's gradient is truncated at the fed-back sequence (detached); the neglected term is O(g ≤ 0.31), its
  effect not measured. Phase 2's best epoch: fb-copper 99 (still improving at the end of the 100 epochs, but by
  < 0.01 K on the validation score from epoch 84 on), fb-all 64.
* Closed-loop validation (early stopping / best-epoch selection) in phase 1 for the feedback arms; base and rpos select
  on their own (open-loop = only) prediction. Same score, profile, schedule otherwise.
* The new arms ran at 4 threads, base at 2: same initial weights, augmentation draws and lane order, but the float
  reduction order differs, so rpos − base also contains run-to-run float noise (≤ the seed std, §5).
* The two-init tests run through low/moderate load during the decay; a high-load two-init (e.g. a restart inside 20 at
  2.5 h) would probe the worst-case slowing (≤ 1.4 × from the loop gain) -- not run.
* The teacher signal is the measured winding (slew-limited); the copper hot spot is not measured, which α (1.36 × the
  copper value) may be compensating.
* The phase-1 (teacher-forced only) models in closed loop are within 0.02 K (K² for P4) of the fine-tuned ones on
  P1-P4 under both inits (`arms.<arm>.0.diag.teacher_model`), so the fine-tune mainly certifies closed-loop
  consistency here (the loop gain is ≤ 0.31 and the teacher-vs-closed-loop gap of the fed-back temperature is small).
* Fold C is tuned; every fold-C decision extends the disclosed tuning.

## 12. Reproduce

```
.venv/bin/python -I -m pytest -q tests/test_step10_feedback.py                 # 19 tests (default unchanged, scan == loop, ...)
OMP_NUM_THREADS=4 .venv/bin/python -I scripts/10_feedback.py train --arm rpos --seed 0 --threads 4
OMP_NUM_THREADS=4 .venv/bin/python -I scripts/10_feedback.py train --arm fb-copper --seed 0 --threads 4
OMP_NUM_THREADS=4 .venv/bin/python -I scripts/10_feedback.py train --arm fb-all --seed 0 --threads 4
for a in base rpos fb-copper fb-all; do .venv/bin/python -I scripts/10_feedback.py diagnose --arm $a --seed 0; done
.venv/bin/python -I scripts/10_feedback.py diagnose --arm base --seed 1; .venv/bin/python -I scripts/10_feedback.py diagnose --arm base --seed 2
.venv/bin/python -I scripts/10_feedback.py collect --seeds 0                   # -> reports/step10_tables.{json,md}
```

Run folders (step-1 layout, `reports/runs/`): `sfan__v3d-{rpos,fb-copper,fb-all}__C__{oracle,cold,oracle-pm}__dg-slew1__s0`;
the primary (`oracle`) folders also hold `feedback_diag.json`, and the feedback arms `model_teacher.pt` (phase-1
weights) and `log_finetune.csv`.
