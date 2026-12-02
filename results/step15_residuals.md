# Step 15: residual analysis of SFAN v3d

Read-only analysis of the frozen headline models (HEAD 39e5e13); no training. Source: `scripts/15_residuals.py` (4 threads, 111 s wall / 159 s CPU for the final run). `reports/step15_residuals.json` holds every number with its source runs, plus all tables (`tables_md`). Figures: `reports/figures/step15/`.

Conventions: e = ŷ − y; pm = rotor. Cells read **fold statistic ± seed sd [range of per-session seed means]**. The fold statistic is the mean of session MAEs or the maximum of session maxima. The sd is the population sd over seeds 0–2.

**Sessions.**
- *Non-test* = (fold-C training sessions + 58 + 71) minus every historical test session: 60 sessions, 152 h (46 near-coolant, 11 hot-coolant, 3 warm starts).
  - The C models trained on all of them except 58 and 71; the A'/B' models on all except 58. These are training-set residuals.
  - They are the only evidence used in §7.
- *Test* = each fold's own test sessions (tables marked TEST), not used for the ranking.

**Checks.**
- The A'/B' folders are `sfan__v3d-v1__…`: same sfan_v3d config and 1,355 parameters, different variant key.
- The forward pass reproduces the stored test predictions to 3.8e-6 K.
- `oracle-start` ≡ `oracle-run-steady` (0.0 K), so it is shown once.
- `step11_select.json` holds 30-min metrics only, so I recomputed its 876 non-test restarts per window. The recomputation reproduces the 2,628 stored values to 0.0 K.
- No test set has a hot-coolant start.
- Parallel work had uncommitted edits in `src/` (including `sfan_runner.py`) at run time. Both reproduction checks passed on the final run.

## 1. Start-up windows

| TEST fold | rule | 0-1 min | 1-5 min | 5-20 min | 20 min-end |
|---|---|---|---|---|---|
| C | lsq | 6.17 ± 0.37 [0.39–6.17] | 7.07 ± 1.05 [0.39–7.07] | 5.65 ± 1.06 [0.64–5.65] | 3.32 ± 0.14 [0.81–3.32] |
| C | cold | 30.56 ± 0.05 [1.39–30.56] | 26.93 ± 0.37 [1.44–26.93] | 19.96 ± 0.11 [1.87–19.96] | 9.11 ± 0.12 [1.43–9.11] |
| C | pm | 4.03 ± 0.37 [0.87–4.03] | 3.70 ± 0.39 [0.72–3.70] | 2.84 ± 0.07 [0.67–2.78] | 3.38 ± 0.12 [0.82–3.38] |
| C | run-steady | 2.18 ± 0.74 [0.21–2.18] | 2.26 ± 0.63 [0.26–2.24] | 2.44 ± 0.12 [0.34–2.29] | 3.31 ± 0.08 [0.62–3.31] |
| C | f0 | 1.64 ± 0.37 [0.59–1.64] | 2.20 ± 0.35 [0.62–2.07] | 3.26 ± 0.18 [0.46–3.26] | 3.29 ± 0.11 [0.53–3.29] |
| C | cold-f0 | 22.94 ± 0.13 [4.32–22.94] | 22.06 ± 0.06 [4.64–22.06] | 17.93 ± 0.20 [4.40–17.93] | 9.61 ± 0.20 [2.77–9.61] |
| A' | lsq | 1.83 ± 0.08 [0.82–1.69] | 3.04 ± 0.14 [1.77–3.01] | 2.69 ± 0.34 [1.42–2.65] | 5.65 ± 0.19 [1.74–5.65] |
| A' | cold | 9.61 ± 0.32 [0.99–9.61] | 8.59 ± 0.28 [1.31–8.59] | 4.85 ± 0.16 [1.85–4.85] | 5.68 ± 0.19 [1.92–5.68] |
| A' | pm | 4.66 ± 0.28 [0.91–4.66] | 4.05 ± 0.18 [2.26–4.05] | 2.69 ± 0.30 [1.37–2.63] | 5.71 ± 0.20 [1.81–5.71] |
| A' | run-steady | 2.00 ± 0.38 [0.60–2.00] | 5.25 ± 0.28 [1.61–5.25] | 4.43 ± 0.30 [2.02–4.43] | 5.70 ± 0.19 [1.78–5.70] |
| A' | f0 | 0.84 ± 0.04 [0.54–0.75] | 3.46 ± 0.48 [1.54–3.46] | 3.03 ± 0.18 [1.30–3.03] | 5.67 ± 0.19 [1.73–5.67] |
| A' | cold-f0 | 21.25 ± 0.36 [2.60–21.25] | 19.09 ± 0.36 [4.75–19.09] | 13.79 ± 0.09 [3.84–13.79] | 5.76 ± 0.15 [5.27–5.69] |
| B' | lsq | 2.01 ± 0.47 [1.59–2.01] | 4.96 ± 0.22 [2.06–4.96] | 2.39 ± 0.04 [2.09–2.34] | 3.60 ± 0.15 [3.08–3.60] |
| B' | cold | 9.36 ± 0.14 [2.28–9.36] | 12.08 ± 0.24 [2.45–12.08] | 8.06 ± 0.34 [2.49–8.06] | 4.80 ± 0.17 [3.08–4.80] |
| B' | pm | 2.41 ± 0.44 [1.07–2.41] | 5.31 ± 0.06 [1.95–5.31] | 2.55 ± 0.11 [2.40–2.42] | 3.41 ± 0.11 [3.08–3.41] |
| B' | run-steady | 1.70 ± 0.08 [1.26–1.69] | 3.77 ± 0.13 [2.80–3.77] | 3.29 ± 0.38 [1.46–3.29] | 3.50 ± 0.17 [3.10–3.50] |
| B' | f0 | 1.71 ± 0.19 [1.02–1.71] | 4.37 ± 0.19 [2.05–4.37] | 2.83 ± 0.28 [2.49–2.83] | 3.89 ± 0.08 [3.14–3.89] |
| B' | cold-f0 | 37.73 ± 1.79 [12.35–37.73] | 32.19 ± 1.37 [11.88–32.19] | 23.17 ± 1.02 [7.20–23.17] | 8.59 ± 0.57 [3.86–8.59] |

| NON-TEST fold (models) | start class | sessions | rule | 0-1 min MAE / max | 1-5 min MAE / max | 5-20 min MAE / max | 20 min-end MAE / max |
|---|---|---|---|---|---|---|---|
| C | warm | 3 | lsq | 1.23 / 3.21 | 0.71 / 2.73 | 0.67 / 3.79 | 0.93 / 4.82 |
| C | warm | 3 | cold | 15.95 / 30.42 | 13.09 / 27.85 | 7.57 / 19.64 | 0.97 / 4.82 |
| C | warm | 3 | run-steady | 0.66 / 2.49 | 1.21 / 3.74 | 1.08 / 4.09 | 0.94 / 4.82 |
| C | near_coolant | 46 | lsq | 0.51 / 4.67 | 0.48 / 3.73 | 0.50 / 3.85 | 0.57 / 4.58 |
| C | near_coolant | 46 | cold | 3.22 / 7.87 | 2.90 / 8.36 | 1.91 / 7.15 | 0.74 / 4.69 |
| C | near_coolant | 46 | run-steady | 0.40 / 4.31 | 0.53 / 4.34 | 0.71 / 5.62 | 0.60 / 5.33 |
| C | hot_coolant | 11 | lsq | 0.93 / 2.88 | 0.87 / 3.03 | 0.78 / 4.55 | 0.96 / 9.61 |
| C | hot_coolant | 11 | cold | 8.01 / 25.09 | 6.58 / 18.17 | 4.08 / 13.49 | 1.49 / 9.63 |
| C | hot_coolant | 11 | run-steady | 0.69 / 2.92 | 0.89 / 4.55 | 1.02 / 5.95 | 0.97 / 9.64 |

| NON-TEST restart set / class | rule | n | 0-1 min: MAE / median max / max | 1-5 min: MAE / median max / max | 5-20 min: MAE / median max / max | 20-30 min: MAE / median max / max |
|---|---|---|---|---|---|---|
| all / hot_coolant | lsq | 103 | 1.76 / 2.00 / 8.22 | 1.86 / 2.81 / 8.02 | 2.22 / 3.62 / 9.68 | 1.72 / 2.86 / 8.24 |
| all / hot_coolant | cold | 103 | 6.49 / 6.78 / 24.42 | 5.49 / 6.28 / 18.70 | 3.43 / 4.48 / 15.02 | 2.91 / 3.53 / 9.83 |
| all / hot_coolant | run-steady | 103 | 0.53 / 0.89 / 5.35 | 1.19 / 1.93 / 7.79 | 1.95 / 3.27 / 8.95 | 1.89 / 2.92 / 8.40 |
| all / hot_coolant | free | 103 | 1.12 / 1.20 / 8.22 | 0.97 / 1.36 / 8.02 | 0.82 / 1.44 / 7.44 | 0.69 / 1.56 / 5.48 |
| all / session_starts | lsq | 66 | 0.93 / 1.10 / 8.22 | 0.91 / 1.51 / 8.02 | 0.98 / 2.03 / 7.44 | 1.03 / 1.72 / 5.88 |
| all / session_starts | cold | 66 | 4.64 / 4.81 / 30.68 | 3.94 / 4.11 / 27.91 | 2.56 / 3.44 / 19.59 | 1.59 / 2.44 / 7.83 |
| all / session_starts | run-steady | 66 | 0.51 / 0.82 / 4.38 | 0.84 / 1.43 / 6.53 | 0.95 / 2.07 / 7.92 | 0.93 / 1.82 / 6.05 |
| all / session_starts | free | 66 | 0.93 / 1.10 / 8.22 | 0.91 / 1.51 / 8.02 | 0.98 / 2.03 / 7.44 | 1.03 / 1.72 / 5.88 |
| all / mid_session | lsq | 810 | 1.98 / 2.51 / 10.56 | 2.10 / 3.19 / 14.46 | 2.56 / 3.50 / 14.73 | 2.07 / 2.72 / 13.58 |
| all / mid_session | cold | 810 | 24.33 / 21.85 / 92.30 | 20.14 / 20.73 / 83.50 | 10.29 / 14.90 / 54.86 | 4.71 / 5.63 / 25.70 |
| all / mid_session | run-steady | 810 | 0.41 / 0.68 / 5.45 | 1.02 / 1.61 / 15.21 | 1.54 / 2.70 / 15.21 | 1.55 / 2.34 / 14.74 |
| all / mid_session | free | 810 | 0.92 / 1.06 / 6.38 | 0.89 / 1.28 / 7.15 | 0.91 / 1.93 / 7.15 | 0.92 / 1.78 / 7.15 |

| NON-TEST restarts | n | lsq MAE > cold [5,20) | lsq max > cold [5,20) | lsq max in [1,20) > max in [0,1) |
|---|---|---|---|---|
| all | 876 | 95/876 | 69/876 | 685/876 |
| warm | 634 | 14/634 | 3/634 | 482/634 |
| near_coolant | 139 | 45/139 | 33/139 | 115/139 |
| hot_coolant | 103 | 36/103 | 33/103 | 88/103 |
| session_starts | 66 | 12/66 | 13/66 | 54/66 |
| mid_session | 810 | 83/810 | 56/810 | 631/810 |

| NON-TEST restarts (lsq) | n | window | MAE full (lsq) | backbone MAE lsq / free | mean |cbar| lsq / free | mean |y_bb,lsq − y_bb,free| (spine-state error) | mean |cbar_lsq − cbar_free| | signed spine / correction part of (lsq − free) |
|---|---|---|---|---|---|---|---|---|
| mid_session | 810 | 0-1 min | 1.98 | 0.81 / 2.64 | 1.94 / 2.64 | 2.61 | 3.11 | 0.04 / 0.01 |
| mid_session | 810 | 1-5 min | 2.10 | 1.96 / 2.65 | 2.79 / 2.64 | 2.58 | 3.02 | -0.99 / 1.83 |
| mid_session | 810 | 5-20 min | 2.56 | 3.46 / 2.77 | 4.01 / 2.72 | 2.53 | 3.09 | -1.45 / 2.87 |
| mid_session | 810 | 20-30 min | 2.07 | 3.80 / 2.94 | 3.84 / 2.91 | 2.11 | 2.18 | -1.45 / 2.03 |
| hot_coolant | 103 | 0-1 min | 1.76 | 0.84 / 5.72 | 1.66 / 5.82 | 4.97 | 4.88 | -4.96 / 4.84 |
| hot_coolant | 103 | 1-5 min | 1.86 | 1.43 / 5.24 | 1.86 / 5.39 | 4.88 | 5.35 | -4.88 / 5.33 |
| hot_coolant | 103 | 5-20 min | 2.22 | 2.87 / 3.92 | 2.79 / 3.85 | 2.85 | 3.98 | -2.71 / 3.97 |
| hot_coolant | 103 | 20-30 min | 1.72 | 3.47 / 3.26 | 3.49 / 2.99 | 1.35 | 1.81 | -0.97 / 1.71 |

- **Test, lsq.** Start-up worst cases: C [1, 5) min 7.07 ± 1.05 K (session 53), B' 4.96 ± 0.22 K (session 72), A' ≤ 3.04 K.
  - Run-steady and f0 hold C below 3.3 K.
  - cold-f0 reaches 21.25–37.73 K in the first minute on A'/B', worse than cold there.
- **The "later transient" claim holds against the free run** (810 non-test mid-session restarts).
  - lsq MAE 1.98 / 2.10 / 2.56 / 2.07 K by window; free run 0.92 / 0.89 / 0.91 / 0.92 K.
  - The excess peaks at 5–20 min and is still 1.15 K at 20–30 min.
  - lsq's largest error in [1, 20) min comes at a median 4.5 min (test session starts) and 9.1 min (non-test session starts).
  - lsq is worse than cold in [5, 20) on 45/139 near-coolant and 36/103 hot-coolant restarts, against 14/634 warm.
- **Mechanism.** In [5, 20) min the lsq excess splits into −1.45 K from the spine (loss states start at zero) and +2.87 K from the correction (|cbar| 4.01 vs 2.72 K). The head over-corrects from state tokens it never saw in training.
- **Session starts** (t0 = 0, 66 in the restart pool): window MAE ≤ 1.03 K. The problem is mid-session restarts.

## 2. Correction dependence (backbone = spine `y_lin` of the same forward)

| NON-TEST fold (models) | rule | out | part | full MAE | backbone MAE | full max |e| | backbone max |e| | bias full / backbone | mean |cbar| |
|---|---|---|---|---|---|---|---|---|---|
| C | lsq | pm | whole | 0.64 ± 0.02 [0.17–1.85] | 2.60 ± 0.06 [0.39–6.15] | 9.61 ± 0.07 [0.50–9.61] | 12.18 ± 0.26 [0.84–12.18] | -0.05 / -0.58 | 2.56 |
| C | lsq | pm | > 20 min | 0.65 ± 0.02 [0.16–1.99] | 2.78 ± 0.07 [0.37–7.28] | 9.61 ± 0.07 [0.49–9.61] | 12.18 ± 0.26 [0.84–12.18] | -0.01 / -0.60 | 2.72 |
| C | lsq | sw | whole | 0.79 ± 0.03 [0.19–1.92] | 4.75 ± 0.12 [1.55–7.85] | 9.42 ± 0.30 [1.70–9.39] | 18.70 ± 0.33 [4.97–18.70] | -0.08 / 2.95 | 4.73 |
| C | lsq | sw | > 20 min | 0.74 ± 0.03 [0.17–2.12] | 4.71 ± 0.10 [1.35–8.16] | 8.51 ± 0.46 [1.07–8.24] | 17.20 ± 0.81 [5.82–16.64] | -0.06 / 2.89 | 4.68 |
| A' | lsq | pm | whole | 0.69 ± 0.01 [0.20–2.08] | 2.74 ± 0.14 [0.38–6.59] | 9.57 ± 0.15 [0.68–9.57] | 12.55 ± 0.28 [0.87–12.55] | -0.05 / -0.49 | 2.71 |
| A' | lsq | pm | > 20 min | 0.69 ± 0.01 [0.19–2.36] | 2.93 ± 0.15 [0.36–8.11] | 9.57 ± 0.15 [0.55–9.57] | 12.55 ± 0.28 [0.87–12.55] | 0.01 / -0.55 | 2.90 |
| A' | lsq | sw | whole | 0.81 ± 0.01 [0.27–2.04] | 4.91 ± 0.04 [1.69–8.04] | 10.09 ± 0.27 [1.79–10.09] | 19.49 ± 0.31 [5.95–19.45] | -0.07 / 2.97 | 4.86 |
| A' | lsq | sw | > 20 min | 0.76 ± 0.01 [0.18–2.23] | 4.89 ± 0.03 [1.58–8.10] | 8.91 ± 0.49 [1.05–8.61] | 18.09 ± 0.66 [6.20–17.63] | -0.02 / 2.94 | 4.83 |
| B' | lsq | pm | whole | 0.62 ± 0.01 [0.23–1.45] | 2.46 ± 0.09 [0.35–5.60] | 9.69 ± 0.13 [0.74–9.69] | 12.25 ± 0.17 [0.92–12.14] | -0.01 / -0.06 | 2.42 |
| B' | lsq | pm | > 20 min | 0.64 ± 0.01 [0.22–1.64] | 2.59 ± 0.07 [0.33–6.02] | 9.69 ± 0.13 [0.67–9.69] | 12.25 ± 0.17 [0.85–12.14] | 0.02 / -0.12 | 2.54 |
| B' | lsq | sw | whole | 0.77 ± 0.01 [0.27–1.90] | 4.77 ± 0.19 [1.74–7.57] | 10.08 ± 0.60 [2.07–9.91] | 19.67 ± 0.59 [4.60–19.49] | -0.06 / 2.90 | 4.73 |
| B' | lsq | sw | > 20 min | 0.73 ± 0.01 [0.23–2.06] | 4.77 ± 0.19 [1.63–8.22] | 8.50 ± 0.14 [1.04–8.45] | 17.72 ± 0.23 [6.09–17.55] | -0.02 / 2.86 | 4.72 |

| NON-TEST fold (models) | r(cbar, −e_bb) | r(cbar, −LP5min e_bb) | r(cbar, −LP30min e_bb) | r(cbar, −HP5min e_bb) | r(e_full, LP5min e_bb) | slow share of var(cbar) |
|---|---|---|---|---|---|---|
| C | 0.93 ± 0.00 [0.16–1.00] | 0.85 ± 0.00 [0.25–0.99] | 0.47 ± 0.03 [-0.05–0.93] | 0.35 ± 0.02 [-0.56–0.74] | 0.20 ± 0.01 [-0.90–0.94] | 0.69 ± 0.00 [0.06–0.93] |
| A' | 0.91 ± 0.02 [-0.08–1.00] | 0.82 ± 0.01 [0.07–0.99] | 0.43 ± 0.03 [-0.16–0.93] | 0.35 ± 0.02 [-0.59–0.80] | 0.19 ± 0.02 [-0.81–0.93] | 0.69 ± 0.01 [0.06–0.93] |
| B' | 0.90 ± 0.01 [-0.21–0.99] | 0.81 ± 0.00 [-0.09–0.99] | 0.43 ± 0.01 [-0.31–0.93] | 0.36 ± 0.01 [-0.47–0.76] | 0.17 ± 0.00 [-0.75–0.90] | 0.70 ± 0.01 [0.08–0.92] |

| NON-TEST fold (models) | worst sample per session | session×seed | |cbar| > 8 K | e_full same sign as e_bb | median |cbar| | median |e_bb| | median |e_full| |
|---|---|---|---|---|---|---|---|
| C | raw | 174 | 1/174 | 133/174 | 2.44 | 2.46 | 2.39 |
| C | after_burn_in | 174 | 2/174 | 137/174 | 3.09 | 2.50 | 2.22 |
| A' | raw | 174 | 5/174 | 129/174 | 2.59 | 2.39 | 2.62 |
| A' | after_burn_in | 174 | 9/174 | 132/174 | 3.11 | 2.65 | 2.42 |
| B' | raw | 174 | 2/174 | 126/174 | 2.18 | 2.24 | 2.49 |
| B' | after_burn_in | 174 | 4/174 | 128/174 | 2.44 | 2.24 | 2.33 |

| NON-TEST fold (models) | speed [rpm] | i_s [A] | % samples | mean |cbar_pm| [K] | % |cbar| > 8 K | % |r_inst| > 8 K | mean |e| full | mean |e| backbone |
|---|---|---|---|---|---|---|---|---|
| C | 0–500 | 0–25 | 18.8 | 2.72 | 4.78 | 4.80 | 0.69 | 2.82 |
| C | 0–500 | 25–75 | 1.3 | 3.55 | 1.01 | 1.05 | 0.89 | 3.90 |
| C | 0–500 | 75–150 | 3.8 | 0.89 | 0.02 | 0.02 | 0.28 | 0.92 |
| C | 0–500 | 150–250 | 3.2 | 1.97 | 0.02 | 0.03 | 0.28 | 2.11 |
| C | 0–500 | 250–400 | 1.2 | 5.13 | 4.86 | 5.26 | 0.50 | 5.13 |
| C | 500–2000 | 0–25 | 6.3 | 2.09 | 0.66 | 0.66 | 0.52 | 2.19 |
| C | 500–2000 | 25–75 | 4.6 | 3.05 | 0.43 | 0.43 | 0.60 | 3.04 |
| C | 500–2000 | 75–150 | 7.0 | 2.67 | 0.01 | 0.02 | 0.57 | 2.83 |
| C | 500–2000 | 150–250 | 4.8 | 2.50 | 0.00 | 0.00 | 0.67 | 2.53 |
| C | 500–2000 | 250–400 | 2.0 | 2.36 | 0.00 | 0.00 | 0.74 | 2.38 |
| C | 2000–4000 | 0–25 | 2.4 | 2.31 | 0.01 | 0.00 | 0.40 | 2.50 |
| C | 2000–4000 | 25–75 | 5.6 | 2.12 | 0.02 | 0.01 | 0.59 | 2.23 |
| C | 2000–4000 | 75–150 | 7.5 | 2.82 | 0.01 | 0.00 | 0.57 | 2.80 |
| C | 2000–4000 | 150–250 | 9.3 | 2.38 | 0.00 | 0.00 | 0.58 | 2.50 |
| C | 2000–4000 | 250–400 | 1.8 | 2.11 | 0.00 | 0.00 | 0.61 | 2.32 |
| C | 4000–5000 | 25–75 | 0.3 | 2.70 | 0.01 | 0.00 | 0.66 | 2.67 |
| C | 4000–5000 | 75–150 | 8.5 | 2.71 | 0.01 | 0.00 | 0.72 | 2.84 |
| C | 4000–5000 | 150–250 | 3.7 | 2.45 | 0.00 | 0.00 | 0.58 | 2.42 |
| C | 4000–5000 | 250–400 | 0.0 | 0.82 | 0.00 | 0.00 | 0.70 | 1.47 |
| C | 5000–6600 | 75–150 | 4.0 | 2.60 | 0.11 | 0.06 | 0.86 | 2.42 |
| C | 5000–6600 | 150–250 | 4.0 | 3.42 | 0.02 | 0.01 | 0.79 | 3.32 |

| NON-TEST fold (models) | novelty class (lsq) | % samples | mean |cbar_pm| [K] | % |cbar| > 8 K | mean |e| full | mean |e| backbone |
|---|---|---|---|---|---|---|
| C | in range (0 channels outside q0.5-q99.5) | 88.07 | 2.49 ± 0.06 | 0.85 | 0.59 | 2.54 |
| C | 1-2 channels outside q0.5-q99.5 | 10.02 | 2.95 ± 0.06 | 2.70 | 0.76 | 3.26 |
| C | >= 3 channels outside q0.5-q99.5 | 1.91 | 3.46 ± 0.17 | 1.33 | 1.20 | 3.01 |
| C | >= 1 channel outside train min-max | 0.94 | 3.34 ± 0.19 | 7.04 | 0.49 | 3.41 |
| C | (speed, current) cell unseen in training | 0.86 | 3.96 ± 0.38 | 0.12 | 0.79 | 4.59 |
| C | (speed, current) cell rare (< 120 train samples) | 1.13 | 2.84 ± 0.07 | 0.07 | 0.87 | 3.22 |
| C | (speed, current) cell common | 98.01 | 2.54 ± 0.06 | 1.06 | 0.61 | 2.60 |

- **The backbone is not a stand-alone model.** The offset is not identified between spine and correction: the winding spine sits at +2.95 K against −0.08 K for the full model, so the correction carries about −3 K.
  - For pm the correction is mostly time-varying: mean +0.60 K, within-session sd 2.22 K.
  - Removing it raises non-test pm MAE from 0.64 to 2.60 K.
- **It compensates a slow backbone misfit, and under-compensates it.**
  - 69 % of var(cbar) is slower than 5 min.
  - The residual stays correlated with the low-passed backbone error (r = +0.20).
  - At the worst sample of a session, the residual keeps the backbone's sign in 133/174 cases and cbar exceeds 8 K in only 1/174 (C).
  - r(cbar, −e_bb) = 0.93 is nearly tautological (unused).
- **Saturation** (|cbar| > 8 K): 1.0 / 1.7 / 1.1 % of non-test samples (C / A' / B'), never in the first minute. For the C models it concentrates below 500 rpm: 4.78 % at i_s < 25 A and 4.86 % at 250–400 A. The 250–400 A bin also has the largest mean |cbar|, 5.13 K.
- **Novelty** (C models; reference: fold training sessions, scored session left out). The correction grows from 2.49 K in range to 3.46 K with ≥ 3 channels outside q0.5–q99.5, and to 3.96 K in unseen (speed, current) cells. The error grows with it, 0.59 → 1.20 K.

## 3. Residues and time constants

| fold | seed | % R < 0 | % neg by output pm/sw/st/sy | % neg by channel cu/l2..l6 | pm copper DC [K at full i_s²] | pm copper step min [K] | copper step > 0 after [s] | cond(ΠΠᵀ+λI) |
|---|---|---|---|---|---|---|---|---|
| C | 0 | 14 | 17 / 17 / 8 / 15 | 19 / 12 / 16 / 6 / 16 / 16 | 2.55 | -3.68 | 2112 | 326 |
| C | 1 | 14 | 17 / 17 / 4 / 19 | 16 / 16 / 12 / 12 / 16 / 12 | -0.20 | -5.22 | – | 353 |
| C | 2 | 15 | 15 / 17 / 8 / 19 | 19 / 12 / 12 / 12 / 16 / 16 | 3.48 | -3.40 | 1661 | 313 |
| A' | 0 | 13 | 15 / 19 / 4 / 15 | 19 / 9 / 16 / 6 / 16 / 12 | 2.51 | -3.72 | 2163 | 321 |
| A' | 1 | 12 | 17 / 15 / 2 / 17 | 16 / 12 / 12 / 9 / 16 / 9 | -1.15 | -6.17 | – | 397 |
| A' | 2 | 15 | 15 / 21 / 6 / 17 | 19 / 9 / 12 / 12 / 16 / 19 | 3.15 | -3.76 | 1785 | 383 |
| B' | 0 | 12 | 17 / 15 / 2 / 15 | 16 / 12 / 12 / 9 / 9 / 12 | 2.47 | -4.24 | 2381 | 299 |
| B' | 1 | 12 | 19 / 10 / 2 / 19 | 16 / 12 / 12 / 12 / 12 / 9 | -1.94 | -7.38 | – | 321 |
| B' | 2 | 12 | 15 / 15 / 2 / 19 | 16 / 12 / 9 / 16 / 9 / 12 | 1.80 | -4.33 | 2955 | 334 |
| C rpos (step 10) | 0 | 12 | 12 / 19 / 6 / 12 | 0 / 12 / 19 / 6 / 19 / 19 | 8.73 | 0.01 | – | – |
| C rpos (step 10) | 1 | 12 | 10 / 19 / 4 / 17 | 0 / 16 / 12 / 16 / 16 / 16 | 7.35 | 0.01 | – | – |
| C rpos (step 10) | 2 | 14 | 12 / 21 / 6 / 17 | 0 / 16 / 16 / 16 / 19 / 19 | 9.39 | 0.01 | – | – |

| fold | seed | τ0 nominal [s] | τ at 0 rpm, 40 °C [s] | τ at 6000 rpm, 40 °C [s] | π-weighted log-mean τ pm/sw/st/sy [s] |
|---|---|---|---|---|---|
| C | 0 | 50 108 192 329 597 1241 1707 2802 | 91 195 223 226 584 1809 2495 4132 | 89 212 137 175 308 621 859 1571 | 965 354 361 264 |
| C | 1 | 49 102 185 326 603 1245 1682 2990 | 95 185 218 234 644 1866 2376 4964 | 96 196 135 197 316 623 843 1744 | 941 370 257 247 |
| C | 2 | 48 99 177 307 581 1240 1659 3206 | 92 188 197 230 772 1836 2222 5300 | 90 163 229 162 302 620 830 1830 | 948 316 347 242 |
| A' | 0 | 49 102 180 308 551 1163 1738 2753 | 92 194 212 233 569 1709 2494 4278 | 91 201 147 174 282 582 873 1517 | 928 343 343 263 |
| A' | 1 | 48 103 183 317 564 1169 1569 2470 | 91 198 205 256 568 1770 2267 4112 | 89 202 119 226 290 585 786 1396 | 838 368 258 263 |
| A' | 2 | 47 98 175 301 570 1214 1601 2627 | 89 187 200 257 625 1851 2258 4246 | 78 176 236 157 294 607 803 1477 | 872 355 272 245 |
| B' | 0 | 49 104 183 305 556 1129 1694 3001 | 84 198 236 194 691 1552 2452 4573 | 81 205 154 162 289 564 848 1641 | 948 394 283 291 |
| B' | 1 | 48 102 182 307 550 1105 1560 2573 | 90 195 226 227 547 1530 2384 4430 | 87 201 146 163 280 553 784 1584 | 916 364 253 285 |
| B' | 2 | 51 114 199 336 619 1198 1747 2958 | 85 222 216 201 803 1706 2396 4978 | 88 227 127 182 318 599 874 1739 | 990 406 290 321 |

| NON-TEST fold (models) | seed | % samples |g_k| > 0.95, poles 1..8 | min g_k | max g_k |
|---|---|---|---|---|
| C | 0 | 0.0 18.7 0.0 0.0 2.1 31.8 12.5 0.0 | 0.81 0.83 -0.49 -0.95 -0.96 -1.00 -0.99 -0.84 | 0.86 0.99 0.23 -0.41 -0.01 0.59 0.64 0.62 |
| C | 1 | 100.0 0.0 0.0 0.0 0.0 31.7 19.0 0.0 | 0.95 0.85 -0.45 -0.85 -0.94 -1.00 -1.00 -0.81 | 0.99 0.95 0.26 -0.34 0.25 0.62 0.59 0.81 |
| C | 2 | 25.3 3.3 0.0 0.0 0.0 30.8 25.0 0.0 | 0.89 0.65 -0.02 -0.96 -0.95 -1.00 -1.00 -0.85 | 0.98 0.96 0.43 -0.30 0.48 0.61 0.50 0.84 |
| A' | 0 | 1.8 43.9 0.0 0.0 3.7 31.3 14.3 0.0 | 0.88 0.90 -0.34 -0.87 -0.97 -1.00 -0.99 -0.87 | 0.95 0.99 0.26 -0.33 0.12 0.61 0.59 0.70 |
| A' | 1 | 0.0 31.8 0.0 0.0 2.8 30.9 18.0 0.0 | 0.86 0.89 -0.63 -0.58 -0.97 -1.00 -1.00 -0.84 | 0.94 0.99 0.18 -0.24 0.08 0.65 0.57 0.80 |
| A' | 2 | 0.0 6.2 0.0 0.0 1.9 31.0 17.8 0.0 | 0.72 0.79 -0.00 -0.94 -0.96 -1.00 -1.00 -0.85 | 0.94 0.97 0.49 -0.21 0.17 0.65 0.56 0.77 |
| B' | 0 | 0.0 54.4 0.0 0.0 0.0 27.6 19.2 0.0 | 0.60 0.91 -0.34 -0.96 -0.95 -1.00 -1.00 -0.88 | 0.82 0.99 0.40 -0.53 0.36 0.52 0.61 0.67 |
| B' | 1 | 0.0 37.7 0.0 0.0 4.5 24.9 12.7 0.0 | 0.86 0.90 -0.40 -0.94 -0.98 -1.00 -0.99 -0.74 | 0.90 0.99 0.36 -0.33 0.06 0.55 0.68 0.85 |
| B' | 2 | 0.0 67.8 0.0 0.0 2.9 21.6 26.4 0.0 | 0.47 0.92 -0.70 -0.94 -0.97 -1.00 -1.00 -0.81 | 0.84 1.00 0.18 -0.65 0.51 0.58 0.51 0.85 |

- 12–15 % of the residues are negative. Learned channels are not aligned across seeds, so only copper can be compared.
- **Copper → pm residues are negative on the four fastest poles and positive on the four slowest, in 9/9 checkpoints.**
  - The step response dips −3.4 to −7.4 K and turns positive only after 28–49 min.
  - The DC gain is negative on seed 1 of every fold.
  - On non-test sessions the realised copper contribution reaches −3.0 to −6.7 K. Every learned channel stays ≥ 0 (means +1.9 to +8.4 K).
  - So the copper heating travels through the learned channels.
- **`rpos`** (step 10): no dip, copper DC 7.35–9.39 K, neutral non-test signals ({58, 71} rule +0.10 / +0.15 / −0.17; restart probe +0.02 on all three seeds).
- **Time constants** agree across the checkpoints (CV 2.6–8.0 %).
  - At 40 °C coolant: 90–4,557 s at 0 rpm, 88–1,611 s at 6,000 rpm.
  - The three slowest poles are 2.8–2.9× faster at 6,000 rpm.
- **Boundary weights.** π_pm concentrates on poles 6–8 (0.26–0.43 on pole 6). cond(ΠΠᵀ + λI) = 299–397.
- **Schedule saturation.** Poles 6–7 sit at the g = −1 bound (high speed) in 21.6–31.8 % and 12.5–26.4 % of non-test samples, in all nine models. Pole 1 of C seed 1 sits at a constant g ≈ 0.95–0.99, which is a reparametrisation.

## 4. Shared versus output-specific dynamics

| NON-TEST fold (models) | out | sessions | τ(1/e) [s] | τ integral [s] | τ one-pole fit [s] |
|---|---|---|---|---|---|
| C | pm | 57 | 722 ± 23 [median 629; 6–2995] | 615 ± 16 [median 530; 46–2359] | 706 ± 20 [median 602; 50–2956] |
| C | sw | 57 | 373 ± 27 [median 288; 22–1356] | 344 ± 20 [median 281; 29–993] | 367 ± 28 [median 282; 30–1172] |
| C | st | 57 | 371 ± 42 [median 284; 22–2893] | 357 ± 30 [median 295; 23–2259] | 371 ± 36 [median 310; 23–2701] |
| C | sy | 57 | 358 ± 10 [median 178; 20–2216] | 349 ± 6 [median 241; 21–1692] | 364 ± 11 [median 240; 22–1934] |
| A' | pm | 57 | 740 ± 20 [median 548; 48–3140] | 625 ± 17 [median 495; 61–2494] | 721 ± 18 [median 551; 61–3201] |
| A' | sw | 57 | 378 ± 22 [median 283; 22–1281] | 359 ± 13 [median 274; 40–980] | 377 ± 15 [median 304; 29–1144] |
| A' | st | 57 | 384 ± 45 [median 278; 20–2566] | 366 ± 25 [median 305; 21–1964] | 382 ± 33 [median 306; 21–2264] |
| A' | sy | 57 | 368 ± 39 [median 207; 18–2301] | 355 ± 22 [median 259; 22–1813] | 372 ± 31 [median 229; 19–2098] |
| B' | pm | 57 | 739 ± 31 [median 576; 4–3028] | 617 ± 27 [median 485; 45–2410] | 714 ± 31 [median 595; 47–3045] |
| B' | sw | 57 | 386 ± 18 [median 291; 24–1375] | 364 ± 11 [median 295; 35–1042] | 388 ± 15 [median 293; 31–1185] |
| B' | st | 57 | 355 ± 18 [median 222; 20–2773] | 348 ± 7 [median 261; 22–2085] | 363 ± 9 [median 249; 22–2494] |
| B' | sy | 57 | 387 ± 33 [median 220; 17–2591] | 363 ± 19 [median 265; 16–2032] | 387 ± 19 [median 263; 17–2342] |

| NON-TEST fold (models) | pm–sw (raw / LP5min) | pm–st | pm–sy | sw–st | sw–sy | st–sy |
|---|---|---|---|---|---|---|
| C | 0.04 / 0.07 | 0.14 / 0.27 | 0.03 / 0.13 | 0.30 / 0.48 | 0.08 / 0.31 | 0.40 / 0.56 |
| A' | -0.01 / 0.02 | 0.11 / 0.22 | 0.01 / 0.10 | 0.31 / 0.48 | 0.08 / 0.30 | 0.40 / 0.55 |
| B' | 0.03 / 0.07 | 0.13 / 0.25 | 0.03 / 0.11 | 0.31 / 0.48 | 0.09 / 0.29 | 0.37 / 0.49 |

| NON-TEST fold (models) | regressors | λ/n = 0.001: Δ% CV / Δ% 58+71 | λ/n = 0.01: Δ% CV / Δ% 58+71 | λ/n = 0.1: Δ% CV / Δ% 58+71 | λ/n = 1: Δ% CV / Δ% 58+71 |
|---|---|---|---|---|---|
| C | own (s, b, cbar_pm: readout refit) | 21.9 / -2.6 | 16.6 / -1.3 | 9.6 / -1.7 | 4.8 / -1.4 |
| C | own + slow (60/120/240 min) | 27.8 / -16.5 | 20.9 / -2.9 | 13.4 / 3.0 | 7.6 / 4.6 |
| C | own + fast (5/10/20 s) | 22.0 / -2.8 | 16.7 / -1.4 | 9.8 / -1.6 | 5.1 / -1.4 |
| C | own + in-grid mid-points (control) | 33.2 / -3.9 | 23.2 / -0.8 | 11.7 / -1.2 | 5.4 / -0.9 |
| C | own + copper at nominal poles (8) | 25.7 / -4.5 | 18.8 / -1.1 | 10.5 / -1.2 | 5.1 / -1.2 |
| C | own + copper x (T^_sw - 20 °C) at nominal poles (8) | 25.4 / -4.8 | 19.3 / 0.0 | 10.7 / -1.4 | 5.1 / -1.2 |
| A' | own (s, b, cbar_pm: readout refit) | 26.2 / 7.9 | 19.4 / 6.0 | 10.9 / 2.0 | 5.3 / -0.7 |
| A' | own + slow (60/120/240 min) | 29.4 / -8.3 | 24.7 / 4.6 | 15.8 / 10.1 | 8.6 / 7.8 |
| A' | own + fast (5/10/20 s) | 26.2 / 7.4 | 19.4 / 5.7 | 11.1 / 1.6 | 5.7 / -1.1 |
| A' | own + in-grid mid-points (control) | 36.3 / 2.9 | 26.2 / 5.7 | 13.4 / 2.9 | 6.1 / -0.2 |
| A' | own + copper at nominal poles (8) | 28.5 / 7.1 | 21.0 / 6.7 | 11.9 / 2.4 | 5.8 / -0.6 |
| A' | own + copper x (T^_sw - 20 °C) at nominal poles (8) | 28.6 / 8.6 | 21.4 / 8.4 | 11.9 / 2.5 | 5.7 / -0.5 |
| B' | own (s, b, cbar_pm: readout refit) | 22.8 / 6.1 | 16.5 / 3.2 | 8.8 / 0.1 | 3.8 / -1.6 |
| B' | own + slow (60/120/240 min) | 26.6 / -1.6 | 21.1 / 6.6 | 13.2 / 8.2 | 6.6 / 5.6 |
| B' | own + fast (5/10/20 s) | 22.8 / 5.5 | 16.5 / 2.8 | 8.9 / -0.2 | 4.1 / -1.8 |
| B' | own + in-grid mid-points (control) | 32.0 / 3.6 | 21.6 / 2.5 | 10.4 / 0.6 | 4.4 / -1.2 |
| B' | own + copper at nominal poles (8) | 26.7 / 5.9 | 18.5 / 3.6 | 9.6 / 0.7 | 4.1 / -1.3 |
| B' | own + copper x (T^_sw - 20 °C) at nominal poles (8) | 27.7 / 7.9 | 19.4 / 3.5 | 9.6 / -1.1 | 3.8 / -1.8 |

| pool | fold (models) | sessions | per-session offset share of pm MSE > 20 min (lsq) | same (cold) | sd of session bias [K] | r(session bias, mean coolant / ambient / speed / pm) |
|---|---|---|---|---|---|---|
| NON-TEST | C | 58 | 0.34 ± 0.01 | 0.43 ± 0.00 | 0.58 | 0.01 / 0.04 / 0.09 / 0.07 |
| NON-TEST | A' | 58 | 0.33 ± 0.01 | 0.39 ± 0.01 | 0.62 | -0.08 / -0.03 / 0.11 / 0.04 |
| NON-TEST | B' | 58 | 0.31 ± 0.01 | 0.40 ± 0.00 | 0.52 | -0.01 / 0.06 / 0.09 / 0.06 |
| TEST | C | 5 | 0.26 ± 0.08 | 0.12 ± 0.03 | 0.33 | 0.05 / -0.33 / -0.12 / -0.06 |
| TEST | A' | 3 | 0.17 ± 0.03 | 0.18 ± 0.04 | 0.23 | -0.60 / -0.62 / -0.37 / -0.75 |
| TEST | B' | 2 | 0.18 ± 0.04 | 0.36 ± 0.04 | 0.11 | -1.00 / 1.00 / 1.00 / 1.00 |

- **Time scales.** The rotor residual decorrelates in 722 ± 23 s (median 629 s), the stator residuals in 358–373 s.
  - None exceeds the slowest scheduled pole (0/513; bound 6,412 s).
- **The rotor residual is output-specific.** Its correlation with the stator residuals is 0.03–0.14. Among the stators, winding–tooth is 0.30 and tooth–yoke 0.40.
- **No linear refit transfers across sessions.** A ridge readout of the pm residual on the model's own states, with or without extra one-pole channels (5–20 s, in-grid, 60–240 min, copper, copper × T^_sw), was scored by 5-fold session-grouped CV over the 60 non-test sessions.
  - It worsens held-out MSE at every λ and for every regressor set (+3.8 to +36.3 %).
  - The slow-pole set is worse than the plain refit at every λ. Its 58 + 71 gain (−16.5 %) turns into a loss at λ/n = 0.1.
  - Reason: 31–34 % of the residual MSE is a per-session offset (39–43 % under cold). It is uncorrelated with mean coolant, ambient, speed or rotor temperature (|r| ≤ 0.11).

## 5. Sessions

| TEST fold | rule | session | class | MAE | raw max |e| | robust max > 20 min | max under-pred. | bias |
|---|---|---|---|---|---|---|---|---|
| C | lsq | 16 | near_coolant | 0.43 ± 0.12 | 1.09 ± 0.19 | 0.80 ± 0.12 | 0.15 ± 0.08 | 0.42 ± 0.11 |
| C | lsq | 20 | near_coolant | 0.69 ± 0.07 | 2.69 ± 0.12 | 2.69 ± 0.12 | 2.59 ± 0.25 | -0.11 ± 0.17 |
| C | lsq | 48 | warm | 0.84 ± 0.15 | 3.32 ± 0.14 | 2.44 ± 0.30 | 2.71 ± 0.25 | 0.63 ± 0.22 |
| C | lsq | 53 | warm | 0.60 ± 0.05 | 7.11 ± 0.99 | 2.38 ± 0.22 | 2.53 ± 0.21 | 0.41 ± 0.16 |
| C | lsq | 60 | near_coolant | 0.55 ± 0.01 | 2.62 ± 0.13 | 2.13 ± 0.23 | 2.56 ± 0.17 | -0.08 ± 0.11 |
| C | cold | 16 | near_coolant | 0.60 ± 0.06 | 4.24 ± 0.27 | 1.43 ± 0.09 | 4.24 ± 0.27 | -0.36 ± 0.11 |
| C | cold | 20 | near_coolant | 0.83 ± 0.07 | 5.29 ± 0.26 | 2.69 ± 0.12 | 5.29 ± 0.26 | -0.30 ± 0.16 |
| C | cold | 48 | warm | 1.67 ± 0.07 | 17.27 ± 0.22 | 3.71 ± 0.10 | 17.27 ± 0.22 | -0.77 ± 0.12 |
| C | cold | 53 | warm | 2.03 ± 0.04 | 30.56 ± 0.05 | 9.04 ± 0.13 | 30.56 ± 0.05 | -1.83 ± 0.02 |
| C | cold | 60 | near_coolant | 0.59 ± 0.01 | 2.49 ± 0.13 | 2.08 ± 0.11 | 2.24 ± 0.12 | 0.20 ± 0.10 |
| C | pm | 16 | near_coolant | 0.43 ± 0.11 | 1.11 ± 0.23 | 0.82 ± 0.11 | 0.87 ± 0.49 | 0.41 ± 0.11 |
| C | pm | 20 | near_coolant | 0.69 ± 0.07 | 2.68 ± 0.12 | 2.68 ± 0.12 | 2.59 ± 0.25 | -0.10 ± 0.16 |
| C | pm | 48 | warm | 0.94 ± 0.08 | 4.03 ± 0.37 | 2.58 ± 0.17 | 4.03 ± 0.37 | 0.65 ± 0.12 |
| C | pm | 53 | warm | 0.51 ± 0.01 | 3.18 ± 0.08 | 2.66 ± 0.23 | 3.18 ± 0.08 | 0.39 ± 0.03 |
| C | pm | 60 | near_coolant | 0.55 ± 0.02 | 2.66 ± 0.06 | 2.10 ± 0.13 | 2.63 ± 0.09 | -0.06 ± 0.09 |
| C | run-steady | 16 | near_coolant | 0.23 ± 0.08 | 0.67 ± 0.13 | 0.62 ± 0.19 | 0.28 ± 0.11 | 0.21 ± 0.07 |
| C | run-steady | 20 | near_coolant | 0.68 ± 0.07 | 2.68 ± 0.12 | 2.68 ± 0.12 | 2.59 ± 0.25 | -0.12 ± 0.16 |
| C | run-steady | 48 | warm | 0.81 ± 0.11 | 3.31 ± 0.08 | 2.46 ± 0.14 | 2.08 ± 0.30 | 0.69 ± 0.14 |
| C | run-steady | 53 | warm | 0.39 ± 0.03 | 2.99 ± 0.20 | 2.15 ± 0.13 | 2.76 ± 0.25 | 0.07 ± 0.11 |
| C | run-steady | 60 | near_coolant | 0.60 ± 0.03 | 2.49 ± 0.12 | 2.07 ± 0.10 | 2.25 ± 0.10 | 0.23 ± 0.01 |
| C | f0 | 16 | near_coolant | 0.23 ± 0.10 | 1.09 ± 0.28 | 0.53 ± 0.19 | 0.20 ± 0.14 | 0.17 ± 0.15 |
| C | f0 | 20 | near_coolant | 0.70 ± 0.07 | 2.68 ± 0.11 | 2.68 ± 0.11 | 2.58 ± 0.25 | -0.16 ± 0.16 |
| C | f0 | 48 | warm | 0.74 ± 0.08 | 3.40 ± 0.04 | 2.34 ± 0.25 | 3.26 ± 0.18 | 0.39 ± 0.15 |
| C | f0 | 53 | warm | 0.35 ± 0.01 | 2.88 ± 0.08 | 2.10 ± 0.07 | 2.88 ± 0.08 | -0.01 ± 0.07 |
| C | f0 | 60 | near_coolant | 0.52 ± 0.03 | 2.72 ± 0.14 | 2.11 ± 0.17 | 2.72 ± 0.14 | -0.13 ± 0.01 |
| C | cold-f0 | 16 | near_coolant | 3.69 ± 0.21 | 22.94 ± 0.13 | 9.60 ± 0.20 | -0.17 ± 0.25 | 3.69 ± 0.21 |
| C | cold-f0 | 20 | near_coolant | 1.12 ± 0.06 | 17.38 ± 0.24 | 2.77 ± 0.06 | 2.54 ± 0.25 | 0.46 ± 0.17 |
| C | cold-f0 | 48 | warm | 0.93 ± 0.08 | 4.68 ± 0.31 | 2.32 ± 0.24 | 4.68 ± 0.31 | 0.10 ± 0.14 |
| C | cold-f0 | 53 | warm | 0.90 ± 0.01 | 9.17 ± 0.25 | 4.16 ± 0.09 | 9.17 ± 0.25 | -0.68 ± 0.05 |
| C | cold-f0 | 60 | near_coolant | 2.69 ± 0.08 | 19.49 ± 0.05 | 5.43 ± 0.21 | 1.18 ± 0.10 | 2.66 ± 0.10 |
| A' | lsq | 60 | near_coolant | 0.62 ± 0.03 | 2.80 ± 0.21 | 2.44 ± 0.24 | 2.80 ± 0.21 | -0.10 ± 0.03 |
| A' | lsq | 62 | near_coolant | 0.54 ± 0.05 | 2.73 ± 0.31 | 1.63 ± 0.07 | 2.65 ± 0.37 | -0.14 ± 0.04 |
| A' | lsq | 74 | near_coolant | 1.09 ± 0.03 | 5.65 ± 0.19 | 5.64 ± 0.19 | 3.54 ± 0.23 | -0.52 ± 0.10 |
| A' | cold | 60 | near_coolant | 0.65 ± 0.04 | 2.64 ± 0.17 | 2.22 ± 0.20 | 2.58 ± 0.22 | 0.12 ± 0.06 |
| A' | cold | 62 | near_coolant | 0.55 ± 0.06 | 3.17 ± 0.34 | 1.77 ± 0.21 | 2.26 ± 0.38 | -0.00 ± 0.07 |
| A' | cold | 74 | near_coolant | 1.29 ± 0.04 | 9.61 ± 0.32 | 5.67 ± 0.19 | 9.61 ± 0.32 | -0.94 ± 0.06 |
| A' | pm | 60 | near_coolant | 0.61 ± 0.03 | 2.75 ± 0.24 | 2.34 ± 0.20 | 2.75 ± 0.24 | -0.09 ± 0.06 |
| A' | pm | 62 | near_coolant | 0.53 ± 0.05 | 2.71 ± 0.29 | 1.64 ± 0.11 | 2.63 ± 0.38 | -0.10 ± 0.07 |
| A' | pm | 74 | near_coolant | 1.12 ± 0.04 | 5.71 ± 0.20 | 5.70 ± 0.20 | 4.66 ± 0.28 | -0.39 ± 0.07 |
| A' | run-steady | 60 | near_coolant | 0.68 ± 0.05 | 2.62 ± 0.15 | 2.22 ± 0.22 | 2.53 ± 0.23 | 0.18 ± 0.07 |
| A' | run-steady | 62 | near_coolant | 0.54 ± 0.05 | 2.95 ± 0.30 | 1.65 ± 0.12 | 2.61 ± 0.30 | -0.10 ± 0.06 |
| A' | run-steady | 74 | near_coolant | 1.36 ± 0.02 | 5.71 ± 0.19 | 5.69 ± 0.19 | 3.36 ± 0.22 | -0.02 ± 0.06 |
| A' | f0 | 60 | near_coolant | 0.61 ± 0.03 | 2.83 ± 0.24 | 2.52 ± 0.25 | 2.83 ± 0.24 | -0.10 ± 0.09 |
| A' | f0 | 62 | near_coolant | 0.55 ± 0.04 | 3.03 ± 0.18 | 1.63 ± 0.07 | 3.03 ± 0.18 | -0.21 ± 0.07 |
| A' | f0 | 74 | near_coolant | 1.09 ± 0.05 | 5.67 ± 0.19 | 5.66 ± 0.19 | 3.44 ± 0.23 | -0.42 ± 0.05 |
| A' | cold-f0 | 60 | near_coolant | 2.72 ± 0.06 | 20.31 ± 0.20 | 5.24 ± 0.04 | 1.37 ± 0.27 | 2.60 ± 0.06 |
| A' | cold-f0 | 62 | near_coolant | 1.75 ± 0.07 | 21.25 ± 0.36 | 5.66 ± 0.06 | 1.09 ± 0.21 | 1.39 ± 0.05 |
| A' | cold-f0 | 74 | near_coolant | 1.29 ± 0.04 | 5.69 ± 0.20 | 5.69 ± 0.20 | 3.34 ± 0.20 | -0.10 ± 0.04 |
| B' | lsq | 65 | near_coolant | 0.71 ± 0.04 | 3.08 ± 0.30 | 2.38 ± 0.23 | 2.73 ± 0.18 | -0.30 ± 0.05 |
| B' | lsq | 72 | warm | 0.69 ± 0.06 | 4.96 ± 0.22 | 2.97 ± 0.15 | 4.96 ± 0.22 | -0.60 ± 0.10 |
| B' | cold | 65 | near_coolant | 0.74 ± 0.04 | 3.08 ± 0.30 | 2.37 ± 0.22 | 2.77 ± 0.12 | -0.35 ± 0.06 |
| B' | cold | 72 | warm | 2.08 ± 0.06 | 12.08 ± 0.24 | 4.48 ± 0.21 | 12.08 ± 0.24 | -2.06 ± 0.08 |
| B' | pm | 65 | near_coolant | 0.70 ± 0.04 | 3.08 ± 0.30 | 2.40 ± 0.23 | 2.69 ± 0.19 | -0.27 ± 0.06 |
| B' | pm | 72 | warm | 0.66 ± 0.05 | 5.31 ± 0.06 | 2.78 ± 0.11 | 5.31 ± 0.06 | -0.54 ± 0.11 |
| B' | run-steady | 65 | near_coolant | 0.80 ± 0.08 | 3.47 ± 0.30 | 2.38 ± 0.22 | 3.29 ± 0.38 | -0.43 ± 0.12 |
| B' | run-steady | 72 | warm | 0.51 ± 0.05 | 3.77 ± 0.13 | 2.86 ± 0.18 | 3.77 ± 0.13 | -0.39 ± 0.09 |
| B' | f0 | 65 | near_coolant | 0.77 ± 0.04 | 3.19 ± 0.24 | 2.39 ± 0.23 | 2.96 ± 0.15 | -0.39 ± 0.07 |
| B' | f0 | 72 | warm | 0.77 ± 0.04 | 4.37 ± 0.19 | 3.25 ± 0.08 | 4.37 ± 0.19 | -0.70 ± 0.06 |
| B' | cold-f0 | 65 | near_coolant | 2.16 ± 0.11 | 37.73 ± 1.79 | 8.30 ± 0.57 | 2.24 ± 0.09 | 1.47 ± 0.08 |
| B' | cold-f0 | 72 | warm | 1.54 ± 0.07 | 12.35 ± 0.34 | 3.69 ± 0.16 | 2.69 ± 0.10 | 1.38 ± 0.16 |

| TEST fold | rule | worst | per seed: session, value, time, error, speed, max speed in the prior 60 min, location |
|---|---|---|---|
| C | lsq | raw | s0: p53 8.09 K @ 0.04 h (e 8.1, 2441 rpm, max60 5815, start-up (< 20 min)); s1: p53 5.77 K @ 0.01 h (e 5.8, 5169 rpm, max60 5815, start-up (< 20 min)); s2: p53 7.49 K @ 0.08 h (e 7.5, 2097 rpm, max60 5815, start-up (< 20 min)) |
| C | lsq | after_burn_in | s0: p20 2.74 K @ 2.87 h (e -2.7, 1250 rpm, max60 5750, cool-down after high speed); s1: p48 2.66 K @ 0.66 h (e 2.7, 2562 rpm, max60 5226, cool-down after high speed); s2: p20 2.80 K @ 2.86 h (e -2.8, 1250 rpm, max60 5750, cool-down after high speed) |
| C | cold | raw | s0: p53 30.61 K @ 0.00 h (e -30.6, 2946 rpm, max60 2946, start-up (< 20 min)); s1: p53 30.58 K @ 0.00 h (e -30.6, 2946 rpm, max60 2946, start-up (< 20 min)); s2: p53 30.48 K @ 0.00 h (e -30.5, 593 rpm, max60 593, start-up (< 20 min)) |
| C | cold | after_burn_in | s0: p53 9.10 K @ 0.33 h (e -9.1, 2858 rpm, max60 5878, other); s1: p53 9.16 K @ 0.33 h (e -9.2, 2858 rpm, max60 5878, other); s2: p53 8.87 K @ 0.33 h (e -8.9, 2858 rpm, max60 5878, other) |
| C | pm | raw | s0: p48 3.53 K @ 0.01 h (e -3.5, 5035 rpm, max60 5035, start-up (< 20 min)); s1: p48 4.40 K @ 0.01 h (e -4.4, 5101 rpm, max60 5101, start-up (< 20 min)); s2: p48 4.18 K @ 0.01 h (e -4.2, 5101 rpm, max60 5101, start-up (< 20 min)) |
| C | pm | after_burn_in | s0: p53 2.96 K @ 0.71 h (e 3.0, 2131 rpm, max60 5878, other); s1: p48 2.70 K @ 0.66 h (e 2.7, 2562 rpm, max60 5226, cool-down after high speed); s2: p20 2.78 K @ 2.86 h (e -2.8, 1250 rpm, max60 5750, cool-down after high speed) |
| C | run-steady | raw | s0: p48 3.33 K @ 2.39 h (e 3.3, 2190 rpm, max60 5976, other); s1: p48 3.40 K @ 2.54 h (e 3.4, 1824 rpm, max60 5340, other); s2: p48 3.21 K @ 2.54 h (e 3.2, 1824 rpm, max60 5340, other) |
| C | run-steady | after_burn_in | s0: p20 2.74 K @ 2.87 h (e -2.7, 1250 rpm, max60 5750, cool-down after high speed); s1: p48 2.55 K @ 0.66 h (e 2.6, 2562 rpm, max60 5226, cool-down after high speed); s2: p20 2.79 K @ 2.86 h (e -2.8, 1250 rpm, max60 5750, cool-down after high speed) |
| C | f0 | raw | s0: p48 3.35 K @ 2.39 h (e 3.4, 2190 rpm, max60 5976, other); s1: p48 3.39 K @ 2.54 h (e 3.4, 1824 rpm, max60 5340, other); s2: p48 3.46 K @ 0.24 h (e -3.5, 4804 rpm, max60 5226, start-up (< 20 min)) |
| C | f0 | after_burn_in | s0: p20 2.73 K @ 2.87 h (e -2.7, 1250 rpm, max60 5750, cool-down after high speed); s1: p20 2.52 K @ 4.03 h (e 2.5, 2250 rpm, max60 2250, other); s2: p20 2.78 K @ 2.86 h (e -2.8, 1250 rpm, max60 5750, cool-down after high speed) |
| C | cold-f0 | raw | s0: p16 23.05 K @ 0.00 h (e 23.1, 0 rpm, max60 0, start-up (< 20 min)); s1: p16 23.02 K @ 0.01 h (e 23.0, 0 rpm, max60 0, start-up (< 20 min)); s2: p16 22.75 K @ 0.01 h (e 22.8, 0 rpm, max60 0, start-up (< 20 min)) |
| C | cold-f0 | after_burn_in | s0: p16 9.35 K @ 0.33 h (e 9.4, 750 rpm, max60 750, other); s1: p16 9.62 K @ 0.33 h (e 9.6, 750 rpm, max60 750, other); s2: p16 9.84 K @ 0.33 h (e 9.8, 750 rpm, max60 750, other) |
| A' | lsq | raw | s0: p74 5.46 K @ 3.02 h (e 5.5, 3891 rpm, max60 5901, other); s1: p74 5.59 K @ 3.02 h (e 5.6, 3891 rpm, max60 5901, other); s2: p74 5.91 K @ 3.02 h (e 5.9, 3891 rpm, max60 5901, other) |
| A' | lsq | after_burn_in | s0: p74 5.45 K @ 3.02 h (e 5.5, 3891 rpm, max60 5901, other); s1: p74 5.58 K @ 3.02 h (e 5.6, 3891 rpm, max60 5901, other); s2: p74 5.90 K @ 3.02 h (e 5.9, 3891 rpm, max60 5901, other) |
| A' | cold | raw | s0: p74 9.17 K @ 0.01 h (e -9.2, 5174 rpm, max60 5174, start-up (< 20 min)); s1: p74 9.74 K @ 0.01 h (e -9.7, 5174 rpm, max60 5174, start-up (< 20 min)); s2: p74 9.92 K @ 0.01 h (e -9.9, 5174 rpm, max60 5174, start-up (< 20 min)) |
| A' | cold | after_burn_in | s0: p74 5.49 K @ 3.02 h (e 5.5, 3891 rpm, max60 5901, other); s1: p74 5.58 K @ 3.02 h (e 5.6, 3891 rpm, max60 5901, other); s2: p74 5.94 K @ 3.02 h (e 6.0, 3891 rpm, max60 5901, other) |
| A' | pm | raw | s0: p74 5.53 K @ 3.02 h (e 5.5, 3891 rpm, max60 5901, other); s1: p74 5.62 K @ 3.02 h (e 5.6, 3891 rpm, max60 5901, other); s2: p74 5.98 K @ 3.02 h (e 6.0, 3891 rpm, max60 5901, other) |
| A' | pm | after_burn_in | s0: p74 5.52 K @ 3.02 h (e 5.5, 3891 rpm, max60 5901, other); s1: p74 5.61 K @ 3.02 h (e 5.6, 3891 rpm, max60 5901, other); s2: p74 5.97 K @ 3.02 h (e 6.0, 3891 rpm, max60 5901, other) |
| A' | run-steady | raw | s0: p74 5.52 K @ 3.02 h (e 5.5, 3891 rpm, max60 5901, other); s1: p74 5.63 K @ 0.08 h (e 5.6, 2925 rpm, max60 5369, start-up (< 20 min)); s2: p74 5.97 K @ 3.02 h (e 6.0, 3891 rpm, max60 5901, other) |
| A' | run-steady | after_burn_in | s0: p74 5.51 K @ 3.02 h (e 5.5, 3891 rpm, max60 5901, other); s1: p74 5.61 K @ 3.02 h (e 5.6, 3891 rpm, max60 5901, other); s2: p74 5.96 K @ 3.02 h (e 6.0, 3891 rpm, max60 5901, other) |
| A' | f0 | raw | s0: p74 5.49 K @ 3.02 h (e 5.5, 3891 rpm, max60 5901, other); s1: p74 5.58 K @ 3.02 h (e 5.6, 3891 rpm, max60 5901, other); s2: p74 5.92 K @ 3.02 h (e 5.9, 3891 rpm, max60 5901, other) |
| A' | f0 | after_burn_in | s0: p74 5.49 K @ 3.02 h (e 5.5, 3891 rpm, max60 5901, other); s1: p74 5.57 K @ 3.02 h (e 5.6, 3891 rpm, max60 5901, other); s2: p74 5.91 K @ 3.02 h (e 5.9, 3891 rpm, max60 5901, other) |
| A' | cold-f0 | raw | s0: p62 21.56 K @ 0.00 h (e 21.6, 2706 rpm, max60 2706, start-up (< 20 min)); s1: p62 20.75 K @ 0.00 h (e 20.7, 2706 rpm, max60 2706, start-up (< 20 min)); s2: p62 21.43 K @ 0.00 h (e 21.4, 26 rpm, max60 26, start-up (< 20 min)) |
| A' | cold-f0 | after_burn_in | s0: p62 5.71 K @ 0.33 h (e 5.7, 2217 rpm, max60 5889, cool-down after high speed); s1: p74 5.59 K @ 3.02 h (e 5.6, 3891 rpm, max60 5901, other); s2: p74 5.96 K @ 3.02 h (e 6.0, 3891 rpm, max60 5901, other) |
| B' | lsq | raw | s0: p72 4.67 K @ 0.03 h (e -4.7, 1151 rpm, max60 1894, start-up (< 20 min)); s1: p72 5.00 K @ 0.03 h (e -5.0, 1151 rpm, max60 1894, start-up (< 20 min)); s2: p72 5.20 K @ 0.03 h (e -5.2, 1151 rpm, max60 1894, start-up (< 20 min)) |
| B' | lsq | after_burn_in | s0: p72 3.03 K @ 0.85 h (e -3.3, 771 rpm, max60 5876, cool-down after high speed); s1: p72 3.11 K @ 0.85 h (e -3.4, 771 rpm, max60 5876, cool-down after high speed); s2: p72 2.75 K @ 0.85 h (e -3.0, 771 rpm, max60 5876, cool-down after high speed) |
| B' | cold | raw | s0: p72 12.40 K @ 0.03 h (e -12.4, 1151 rpm, max60 1894, start-up (< 20 min)); s1: p72 11.98 K @ 0.03 h (e -12.0, 1151 rpm, max60 1894, start-up (< 20 min)); s2: p72 11.85 K @ 0.03 h (e -11.8, 1151 rpm, max60 1894, start-up (< 20 min)) |
| B' | cold | after_burn_in | s0: p72 4.72 K @ 0.34 h (e -4.7, 2119 rpm, max60 5876, other); s1: p72 4.21 K @ 0.34 h (e -4.2, 2119 rpm, max60 5876, other); s2: p72 4.49 K @ 0.34 h (e -4.5, 2119 rpm, max60 5876, other) |
| B' | pm | raw | s0: p72 5.35 K @ 0.03 h (e -5.3, 1151 rpm, max60 1894, start-up (< 20 min)); s1: p72 5.22 K @ 0.03 h (e -5.2, 1151 rpm, max60 1894, start-up (< 20 min)); s2: p72 5.36 K @ 0.03 h (e -5.4, 1151 rpm, max60 1894, start-up (< 20 min)) |
| B' | pm | after_burn_in | s0: p72 2.84 K @ 0.85 h (e -3.1, 771 rpm, max60 5876, cool-down after high speed); s1: p72 2.87 K @ 0.85 h (e -3.1, 771 rpm, max60 5876, cool-down after high speed); s2: p72 2.62 K @ 0.85 h (e -2.9, 771 rpm, max60 5876, cool-down after high speed) |
| B' | run-steady | raw | s0: p72 3.81 K @ 0.03 h (e -3.8, 1151 rpm, max60 1894, start-up (< 20 min)); s1: p72 3.90 K @ 0.03 h (e -3.9, 1151 rpm, max60 1894, start-up (< 20 min)); s2: p65 3.82 K @ 0.26 h (e -3.8, 3039 rpm, max60 5896, start-up (< 20 min)) |
| B' | run-steady | after_burn_in | s0: p72 2.99 K @ 0.85 h (e -3.3, 771 rpm, max60 5876, cool-down after high speed); s1: p72 2.99 K @ 0.85 h (e -3.3, 771 rpm, max60 5876, cool-down after high speed); s2: p72 2.61 K @ 0.85 h (e -2.9, 771 rpm, max60 5876, cool-down after high speed) |
| B' | f0 | raw | s0: p72 4.63 K @ 0.03 h (e -4.6, 1151 rpm, max60 1894, start-up (< 20 min)); s1: p72 4.27 K @ 0.03 h (e -4.3, 1151 rpm, max60 1894, start-up (< 20 min)); s2: p72 4.21 K @ 0.03 h (e -4.2, 1151 rpm, max60 1894, start-up (< 20 min)) |
| B' | f0 | after_burn_in | s0: p72 3.34 K @ 0.85 h (e -3.6, 771 rpm, max60 5876, cool-down after high speed); s1: p72 3.28 K @ 0.85 h (e -3.3, 800 rpm, max60 5876, cool-down after high speed); s2: p72 3.14 K @ 0.85 h (e -3.4, 771 rpm, max60 5876, cool-down after high speed) |
| B' | cold-f0 | raw | s0: p65 39.54 K @ 0.00 h (e 39.5, 4275 rpm, max60 4275, start-up (< 20 min)); s1: p65 35.30 K @ 0.00 h (e 35.3, 5737 rpm, max60 5737, start-up (< 20 min)); s2: p65 38.34 K @ 0.00 h (e 38.3, 5737 rpm, max60 5737, start-up (< 20 min)) |
| B' | cold-f0 | after_burn_in | s0: p65 8.83 K @ 0.34 h (e 9.1, 3364 rpm, max60 5896, other); s1: p65 7.51 K @ 0.34 h (e 7.8, 3364 rpm, max60 5896, other); s2: p65 8.55 K @ 0.34 h (e 8.8, 3364 rpm, max60 5896, other) |

| NON-TEST session (fold-C models) | class | held out | robust max > 20 min | raw max |e| | seed-0 robust worst: time, speed, context | seed-0 raw worst |
|---|---|---|---|---|---|---|
| 44 | near_coolant | no (trained on) | 4.51 ± 0.28 | 4.51 | 1.44 h, 4999 rpm, max60 4999, other | 1.44 h, other |
| 29 | near_coolant | no (trained on) | 4.35 ± 0.21 | 4.35 | 1.73 h, 2460 rpm, max60 5085, other | 1.73 h, other |
| 21 | near_coolant | no (trained on) | 3.90 ± 0.08 | 4.02 | 1.18 h, 4500 rpm, max60 4500, other | 0.78 h, other |
| 66 | warm | no (trained on) | 3.60 ± 0.35 | 4.82 | 3.68 h, 2970 rpm, max60 5660, other | 3.68 h, other |
| 58 | near_coolant | yes | 3.60 ± 0.14 | 3.98 | 1.90 h, 2196 rpm, max60 4802, other | 1.90 h, other |

- **Raw lsq worst cases:**
  - C: session 53 start-up, 5.8–8.1 K.
  - A': session 74 at 3.02 h, the label dip (5.5–5.9 K, oracle-type rules).
  - B': session 72 start-up, 4.7–5.2 K.
- **After 20 min:** cool-downs after 5,750–5,876 rpm runs:
  - C: session 20 at 2.86–2.87 h on two seeds, session 48 on one.
  - B': session 72 at 0.85 h.
- **Non-test** worst robust maxima (sessions 44, 29, 21, 66, 58; 3.60–4.51 K) are mid-session events. Session 56's 9.7 K raw error is a spike-masked label dip.

## 6. Temperature-dependent losses

| NON-TEST fold (models) | rule | signed e at argmax y | e < 0 at argmax y | signed e at the 1-min-mean peak | |e| top-5 % y | signed e top-5 % y | max under-pred. in peak window | slope of e vs y > 20 min [K per 10 K] | mean e lowest / highest y decile |
|---|---|---|---|---|---|---|---|---|---|
| C | lsq | -0.69 ± 0.01 [-3.34–2.67] | 142/180 | -0.15 ± 0.01 [-2.16–2.69] (107/180 < 0) | 0.70 ± 0.04 [0.04–2.67] | -0.18 ± 0.02 [-2.11–2.67] | 4.29 ± 0.20 [-2.12–4.06] | 0.01 ± 0.01 | 0.08 / 0.08 |
| C | cold | -0.80 ± 0.02 [-23.56–4.70] | 134/180 | -0.26 ± 0.02 [-21.27–5.71] (90/180 < 0) | 1.31 ± 0.03 [0.07–22.78] | -0.31 ± 0.03 [-22.78–5.75] | 30.42 ± 0.12 [-2.58–30.42] | 0.11 ± 0.00 | -0.28 / 0.13 |
| A' | lsq | -0.61 ± 0.01 [-3.80–3.11] | 129/180 | -0.07 ± 0.03 [-2.65–3.14] (97/180 < 0) | 0.75 ± 0.02 [0.14–3.12] | -0.13 ± 0.03 [-2.57–3.12] | 4.38 ± 0.20 [-2.57–4.35] | 0.01 ± 0.01 | 0.14 / 0.16 |
| A' | cold | -0.75 ± 0.01 [-23.69–3.49] | 124/180 | -0.21 ± 0.01 [-21.36–4.53] (83/180 < 0) | 1.31 ± 0.03 [0.14–22.96] | -0.29 ± 0.02 [-22.96–4.62] | 30.80 ± 0.05 [-2.53–30.80] | 0.10 ± 0.01 | -0.16 / 0.19 |
| B' | lsq | -0.62 ± 0.01 [-3.18–2.16] | 140/180 | -0.09 ± 0.02 [-2.00–2.17] (102/180 < 0) | 0.66 ± 0.01 [0.21–2.16] | -0.13 ± 0.02 [-1.94–2.16] | 3.96 ± 0.52 [-1.67–3.92] | 0.01 ± 0.00 | 0.16 / 0.15 |
| B' | cold | -0.84 ± 0.04 [-23.36–4.59] | 137/180 | -0.31 ± 0.04 [-21.00–5.63] (96/180 < 0) | 1.30 ± 0.01 [0.21–22.69] | -0.37 ± 0.05 [-22.69–5.69] | 30.53 ± 0.23 [-2.78–30.53] | 0.11 ± 0.00 | -0.23 / 0.13 |

- **Step 10:** the copper temperature coefficient cut |e| at argmax y and top-5 % |e| by 0.05–0.13 K on 3/3 seeds. It improved the peak-window worst case on 1/3 seeds and cost winding and restart accuracy, so it was not adopted.
- **Here:**
  - The slope of e against y is 0.01 K per 10 K: no temperature-dependent gain error.
  - The raw error at argmax y (−0.61 to −0.69 K) is mostly label noise. At the 1-min-mean peak it is −0.07 to −0.15 K. P1 is noise-dominated in absolute terms; paired comparisons remain valid.
  - Copper × T^_sw adds nothing over copper (CV +25.4 vs +25.7 %).

## 7. Hypotheses the residuals support (non-test evidence only)

**Initialization tracks, ranked.**
1. **Restart-aware training.**
   - Evidence: lsq exceeds the free run by 1.06–1.65 K MAE in every window up to 30 min on 810 mid-session restarts. In [5, 20) min this is mostly correction over-reaction (+2.87 vs −1.45 K from the spine).
   - Metric: restart-probe robust L∞ and [5, 20) MAE.
   - Sessions: 58/71 (C models, not trained on) and the CV held-out sessions.
2. **Saved-state recovery.**
   - Evidence: the free run (a perfect saved state) is the floor, 0.89–0.92 K against lsq's 1.98–2.56 K.
   - Pending: accuracy after a real key-off cool-down is not measurable here; it belongs to another track.
   - Sessions: as for item 1.
3. **Compact initializer.**
   - Evidence: step 11's f0 reaches J = 2.22 K, against lsq 4.28 K and free 2.09 K (876 non-test restarts). It sets loss states and the correction low-pass together, as the decomposition requires.
   - Without temperatures (cold-f0) it is unusable.
   - Remaining scope: the key-on / rest variant.
   - Sessions: as for item 1.

**Architecture, ranked.**
1. **(C), scheduling half: a wider slow-pole range.**
   - Evidence: poles 6–7 sit at the g = −1 bound in 12.5–31.8 % of non-test samples. The bound binds during the 5,750–5,876 rpm runs that set the state the worst cool-downs start from.
   - Accuracy effect untested (β = ln 3 was noise-level, one seed, older config): a cheap β sweep.
   - Metric: robust L∞ after burn-in, {58, 71} rule.
   - Sessions: all 60 non-test.
2. **(A) Non-negative copper residues.**
   - Evidence: negative fast copper residues in 9/9 checkpoints, realised copper contribution down to −6.7 K; `rpos` removes both at neutral non-test cost.
   - It moves physical consistency and headroom feasibility, not accuracy.
   - Sessions: parameters; all 60 non-test; 58/71.
3. **(D) Bounded temperature feedback.**
   - Evidence: the smoothed-peak shortfall is −0.07 to −0.15 K and the slope 0.01 K per 10 K, which caps the gain at the 0.05–0.13 K step 10 measured.
   - Metric: peak and top-5 % |e|.
   - Sessions: all 60 non-test.

**Not supported.**
- **(B) A smaller or more regularised correction.** It under-compensates (backbone sign kept at 133/174 worst samples) and rarely saturates (1.0–1.7 %), so shrinking it would raise errors.
- **A sign constraint on the correction.** Its winding offset is about −3 K, and the pm correction uses both signs.
- **(C) Output-specific poles.** pm-only poles from 5 s to 240 min give no transferable gain at any ridge strength.

A third of the remaining non-test rotor MSE is an unexplained per-session offset, which none of the architecture hypotheses addresses.

*JSON-only tables:* `t1_test_*`, `t2_test_*`, `t4_test_*`, `t6_test_hot`, `t2_nontest_sat_window`, `t2_nontest_gap_held`, `t3_nontest_pi_contrib`, `t4_nontest_readout`.
