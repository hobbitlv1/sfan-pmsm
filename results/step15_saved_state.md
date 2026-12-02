# Step 15, track T3 — saved-state recovery at key-off / key-on (bench standstills)

Generated from `reports/step15_saved_state.json` (every number is read from it) by `scripts/15_saved_state.py`; 185 s on 4 CPU threads.

## 0. Setup

- **Events**: 37 standstills (|n| < 20 rpm, i_s < 3 A, ≥ 10 min) in 24 sessions; key-off = first, key-on = last standstill sample. 13 end their session and are scored only at the key-on sample (*key-on |e|*); 24 also in the windows after key-on (truncated at the session end).
- **Models**: C `sfan__v3-dense__C__oracle__dg-slew1__s{0,1,2}`, A'/B' `sfan__v3d-v1__{A_prime,B_prime}__oracle__dg-slew1__s{0,1,2}` (no `v3-dense` A'/B' folders exist; `v3d-v1` is the same sfan_v3d model, as in step 11). Continuous runs start each session with the lsq oracle (main) or cold (§5).
- **Test vs train/val** per model fold (tests C [16, 20, 48, 53, 60], A' [60, 62, 74], B' [65, 72]; 60 is also an A' test, omitted in the brief): **7 scorable test events** (C 20, C 60, A' 60, A' 74 ×3, B' 65); all others are training/validation sessions of the scoring model. *pair* = one (model, event); *mean ± sd* = over seeds of the pair mean; *range* = across events.
- **Hold**: the key-on state replaces the state after step k_on; real inputs resume at k_on + 1. The key-off state is advanced by chained `hold_state` calls of ≤ 60 steps with idle phi and the boundary temperatures (a) at key-off, (b) at key-on, (c) linearly interpolated, on identical pieces. (c) was declared the reference before any run; off-time errors, corruptions and the stale case use it.
- **Corrections `'frozen'`**, re-frozen every 30 s (the specification default for chained holds): with τ_r = 10 s the low-pass settles on the head's correction for the idle input and the evolving state, as the step loop would; alternatives in §6.
- **Metrics (rotor)**: MAE and bias on all samples; max |e| and max under-prediction as `linf_robust` (med5 reference, spike mask excluded). Decision metric: [0, 20] min max |e|; *beats cold* = strictly smaller. **Δ_max** = largest off-time d with ≥ 90 % of the pairs with off-time ≤ d beating cold; the same 90 % rule marks the corruptions that must force a cold start.

## 1. Restart policies (lsq session start)

**Table 1 — train/val events** (K; windows: 65 pairs per seed from 24 standstills; key-on |e|: 102 pairs from 37 standstills).

| policy | key-on |e| | [0,1] max | [1,5] max | [5,20] max | [20,end] max | [0,20] MAE | [0,20] max under | [0,20] bias | **[0,20] max** | [0,20] max range |
|---|---|---|---|---|---|---|---|---|---|---|
| continuous (reference) | 1.00 ± 0.04 | 1.50 ± 0.08 | 1.66 ± 0.06 | 1.80 ± 0.06 | 2.63 ± 0.01 | 0.72 ± 0.04 | 1.84 ± 0.07 | -0.26 ± 0.07 | 2.10 ± 0.05 | 1.1–5.6 |
| saved, boundary at key-off (a) | 4.76 ± 0.05 | 5.98 ± 0.12 | 6.25 ± 0.03 | 5.56 ± 0.05 | 3.35 ± 0.01 | 3.88 ± 0.02 | 1.75 ± 0.12 | 0.99 ± 0.08 | 6.63 ± 0.06 | 1.0–19.4 |
| saved, boundary at key-on (b) | 2.97 ± 0.06 | 4.21 ± 0.01 | 4.33 ± 0.05 | 3.81 ± 0.04 | 3.10 ± 0.00 | 2.37 ± 0.03 | 3.47 ± 0.06 | -1.04 ± 0.09 | 4.81 ± 0.02 | 1.1–30.2 |
| **saved, interpolated (c)** | 3.06 ± 0.06 | 3.94 ± 0.04 | 4.05 ± 0.07 | 3.82 ± 0.07 | 2.98 ± 0.02 | 2.41 ± 0.03 | 2.43 ± 0.11 | -0.27 ± 0.08 | 4.50 ± 0.08 | 0.9–25.2 |
| saved (c), off-time x0.5 | 6.94 ± 0.07 | 6.84 ± 0.10 | 6.37 ± 0.11 | 5.32 ± 0.04 | 3.21 ± 0.03 | 3.84 ± 0.05 | 0.14 ± 0.04 | 2.41 ± 0.06 | 7.11 ± 0.09 | 1.7–17.4 |
| saved (c), off-time x2 | 7.70 ± 0.05 | 8.24 ± 0.05 | 7.59 ± 0.12 | 5.42 ± 0.09 | 3.42 ± 0.01 | 3.96 ± 0.09 | 7.51 ± 0.05 | -3.17 ± 0.11 | 8.28 ± 0.06 | 2.2–32.1 |
| corrupt: s <- 0 | 14.86 ± 0.23 | 16.81 ± 0.08 | 15.78 ± 0.05 | 11.33 ± 0.07 | 5.18 ± 0.06 | 8.88 ± 0.07 | 16.31 ± 0.08 | -8.34 ± 0.08 | 16.81 ± 0.08 | 6.1–34.3 |
| corrupt: b <- T_b(key-on) | 9.07 ± 0.08 | 12.48 ± 0.04 | 12.12 ± 0.05 | 9.47 ± 0.05 | 4.81 ± 0.03 | 7.44 ± 0.04 | 6.16 ± 0.05 | -1.36 ± 0.09 | 12.78 ± 0.02 | 2.2–34.6 |
| corrupt: s x U(0.8,1.2), mean of 5 | 3.06 ± 0.05 | 3.99 ± 0.05 | 4.08 ± 0.07 | 3.85 ± 0.07 | 2.98 ± 0.01 | 2.43 ± 0.03 | 2.44 ± 0.11 | -0.27 ± 0.08 | 4.55 ± 0.07 | 1.1–25.3 |
| corrupt: s x U(0.8,1.2), worst of 5 | 3.50 ± 0.05 | 4.45 ± 0.02 | 4.51 ± 0.07 | 4.17 ± 0.08 | 3.01 ± 0.02 | 2.68 ± 0.04 | 2.63 ± 0.08 | -0.34 ± 0.08 | 4.99 ± 0.06 | 1.3–25.7 |
| stale: saved 10 min early | 6.92 ± 0.09 | 7.87 ± 0.07 | 7.30 ± 0.10 | 5.40 ± 0.09 | 3.45 ± 0.00 | 3.95 ± 0.07 | 7.21 ± 0.05 | -3.06 ± 0.09 | 7.96 ± 0.05 | 1.2–27.8 |
| cold restart | 19.33 ± 0.02 | 20.14 ± 0.06 | 17.98 ± 0.07 | 13.09 ± 0.09 | 6.21 ± 0.07 | 10.26 ± 0.07 | 18.83 ± 0.03 | -9.41 ± 0.08 | 20.14 ± 0.06 | 2.7–53.1 |
| oracle-lsq at key-on (scale only) | 0.49 ± 0.09 | 2.86 ± 0.28 | 3.10 ± 0.20 | 2.55 ± 0.11 | 2.79 ± 0.05 | 1.21 ± 0.09 | 2.39 ± 0.09 | 0.10 ± 0.10 | 3.55 ± 0.21 | 1.9–6.4 |

**Table 2 — test events** (K; windows: 7 pairs per seed; key-on |e|: 9).

| policy | key-on |e| | [0,1] max | [1,5] max | [5,20] max | [20,end] max | [0,20] MAE | [0,20] max under | [0,20] bias | **[0,20] max** | [0,20] max range |
|---|---|---|---|---|---|---|---|---|---|---|
| continuous (reference) | 1.01 ± 0.04 | 1.57 ± 0.12 | 1.67 ± 0.22 | 2.29 ± 0.07 | 2.88 ± 0.11 | 0.77 ± 0.07 | 1.53 ± 0.08 | -0.18 ± 0.03 | 2.41 ± 0.06 | 1.3–5.6 |
| saved, boundary at key-off (a) | 7.08 ± 0.02 | 7.24 ± 0.20 | 7.81 ± 0.09 | 7.26 ± 0.03 | 3.44 ± 0.05 | 4.77 ± 0.03 | 0.97 ± 0.26 | 2.13 ± 0.09 | 8.53 ± 0.17 | 1.6–14.0 |
| saved, boundary at key-on (b) | 3.47 ± 0.05 | 4.69 ± 0.16 | 4.81 ± 0.34 | 4.39 ± 0.18 | 3.17 ± 0.03 | 2.42 ± 0.16 | 4.40 ± 0.12 | -1.59 ± 0.01 | 5.57 ± 0.14 | 2.0–9.4 |
| **saved, interpolated (c)** | 2.64 ± 0.02 | 2.90 ± 0.06 | 3.17 ± 0.29 | 3.24 ± 0.13 | 2.82 ± 0.12 | 1.58 ± 0.12 | 2.09 ± 0.15 | -0.26 ± 0.03 | 3.73 ± 0.15 | 1.7–7.0 |
| saved (c), off-time x0.5 | 6.51 ± 0.03 | 6.36 ± 0.14 | 6.11 ± 0.16 | 5.51 ± 0.04 | 3.23 ± 0.12 | 3.56 ± 0.01 | -0.24 ± 0.14 | 2.75 ± 0.04 | 7.09 ± 0.18 | 4.2–8.2 |
| saved (c), off-time x2 | 7.26 ± 0.09 | 7.70 ± 0.05 | 7.32 ± 0.12 | 5.19 ± 0.02 | 3.31 ± 0.09 | 3.68 ± 0.00 | 7.64 ± 0.14 | -3.36 ± 0.00 | 7.93 ± 0.09 | 2.6–12.0 |
| corrupt: s <- 0 | 14.68 ± 0.26 | 15.99 ± 0.11 | 15.19 ± 0.07 | 10.61 ± 0.06 | 4.90 ± 0.06 | 8.31 ± 0.03 | 15.99 ± 0.11 | -8.31 ± 0.03 | 15.99 ± 0.11 | 6.2–27.0 |
| corrupt: b <- T_b(key-on) | 8.50 ± 0.07 | 12.20 ± 0.24 | 11.94 ± 0.36 | 9.71 ± 0.22 | 4.81 ± 0.04 | 6.86 ± 0.14 | 6.52 ± 0.11 | -1.37 ± 0.01 | 13.05 ± 0.29 | 5.4–21.9 |
| corrupt: s x U(0.8,1.2), mean of 5 | 2.67 ± 0.04 | 2.94 ± 0.04 | 3.22 ± 0.26 | 3.26 ± 0.13 | 2.83 ± 0.12 | 1.60 ± 0.12 | 2.14 ± 0.19 | -0.29 ± 0.04 | 3.78 ± 0.13 | 1.7–7.2 |
| corrupt: s x U(0.8,1.2), worst of 5 | 3.01 ± 0.05 | 3.44 ± 0.15 | 3.65 ± 0.36 | 3.62 ± 0.17 | 2.84 ± 0.11 | 1.85 ± 0.15 | 2.16 ± 0.16 | -0.15 ± 0.09 | 4.30 ± 0.17 | 2.0–7.7 |
| stale: saved 10 min early | 7.18 ± 0.20 | 6.05 ± 0.15 | 5.76 ± 0.14 | 4.25 ± 0.18 | 3.15 ± 0.01 | 2.93 ± 0.09 | 6.00 ± 0.16 | -2.60 ± 0.02 | 6.27 ± 0.02 | 1.6–10.7 |
| cold restart | 17.87 ± 0.01 | 19.26 ± 0.09 | 17.66 ± 0.17 | 12.56 ± 0.10 | 6.29 ± 0.11 | 9.67 ± 0.05 | 18.60 ± 0.05 | -9.39 ± 0.05 | 19.26 ± 0.09 | 5.0–35.7 |
| oracle-lsq at key-on (scale only) | 0.46 ± 0.10 | 3.04 ± 0.77 | 3.62 ± 0.43 | 3.53 ± 0.28 | 2.97 ± 0.10 | 1.42 ± 0.15 | 2.06 ± 0.25 | 0.43 ± 0.08 | 4.31 ± 0.40 | 1.7–6.8 |

**Table 3 — test events one by one**, [0, 20] min max |e| (K, mean ± sd over seeds).

| fold | event | off-time (min) | continuous (reference) | saved, interpolated (c) | saved, boundary at key-on (b) | saved, boundary at key-off (a) | cold restart | oracle-lsq at key-on (scale only) |
|---|---|---|---|---|---|---|---|---|
| C | 20@25391 | 24.3 | 1.62 ± 0.78 | 2.47 ± 0.77 | 3.24 ± 0.78 | 1.58 ± 0.78 | 13.17 ± 0.12 | 5.95 ± 1.51 |
| C | 60@5450 | 29.2 | 1.35 ± 0.20 | 1.72 ± 0.26 | 9.08 ± 0.19 | 8.41 ± 0.30 | 35.68 ± 0.14 | 6.80 ± 0.88 |
| A' | 60@5450 | 29.2 | 1.34 ± 0.14 | 1.84 ± 0.19 | 9.38 ± 0.11 | 8.21 ± 0.12 | 35.59 ± 0.05 | 3.35 ± 2.12 |
| A' | 74@5771 | 17.4 | 1.85 ± 0.12 | 5.43 ± 0.77 | 2.25 ± 0.45 | 8.65 ± 0.43 | 13.82 ± 0.29 | 2.90 ± 0.45 |
| A' | 74@12435 | 15.0 | 3.29 ± 0.28 | 7.04 ± 0.69 | 2.04 ± 0.38 | 13.17 ± 1.19 | 5.03 ± 0.19 | 3.53 ± 0.33 |
| A' | 74@17339 | 17.4 | 5.64 ± 0.23 | 5.68 ± 0.23 | 5.63 ± 0.23 | 5.74 ± 0.23 | 17.81 ± 0.16 | 5.99 ± 0.33 |
| B' | 65@14415 | 119.8 | 1.75 ± 0.21 | 1.96 ± 0.37 | 7.38 ± 0.33 | 13.95 ± 1.27 | 13.69 ± 0.12 | 1.67 ± 0.54 |

At key-on the rotor is still far above the boundary temperature, so the cold restart starts 19.3 ± 0.0 K off (up to 53 K) and its [0, 20] min max is 20.1 ± 0.1 K (test 19.3 ± 0.1). The saved state (c) gives 4.50 ± 0.08 K (test 3.73 ± 0.15), the continuous run 2.10 ± 0.05 K (test 2.41 ± 0.06). The median event gap saved − continuous is 0.28 K; the mean is driven by the events where (c) exceeds the continuous run by > 3 K — 63@5429 (25.2 vs 2.5 K), 66@5416 (11.7 vs 1.6 K), 79@19954 (7.0 vs 2.0 K), 75@9518 (6.4 vs 2.3 K), 74@5771 (5.5 vs 1.7 K), 74@12435 (6.5 vs 3.0 K) — all with bench coolant-loop moves of 55–76 K. The lsq oracle at key-on has the smallest key-on error (0.49 ± 0.09 K) but a 3.55 ± 0.21 K [0, 20] min max: it empties the loss states.

![off-time](figures/step15_saved_state/offtime.png)

## 2. Boundary temperature during the hold

**Table 4 — paired differences between the boundary variants** (K, mean ± sd over seeds; negative = first variant better) and the share of pairs beating the cold restart ([0, 20] min max).

| comparison | train/val key-on |e| | train/val [0,20] MAE | train/val [0,20] max | test key-on |e| | test [0,20] MAE | test [0,20] max |
|---|---|---|---|---|---|---|
| keyoff − interp | 1.69 ± 0.01 | 1.47 ± 0.03 | 2.12 ± 0.13 | 4.44 ± 0.04 | 3.20 ± 0.11 | 4.80 ± 0.30 |
| keyon − interp | -0.09 ± 0.04 | -0.03 ± 0.01 | 0.31 ± 0.08 | 0.83 ± 0.06 | 0.85 ± 0.06 | 1.84 ± 0.02 |
| keyoff − keyon | 1.79 ± 0.03 | 1.50 ± 0.03 | 1.82 ± 0.07 | 3.60 ± 0.03 | 2.35 ± 0.14 | 2.96 ± 0.28 |

| variant | beats cold, all pairs | beats cold, test pairs | events lost by majority of models |
|---|---|---|---|
| saved, boundary at key-off (a) | 86.1 % of 216 | 81.0 % of 21 | 74@12435, 79@24470, 66@5416 |
| saved, boundary at key-on (b) | 100.0 % of 216 | 100.0 % of 21 | none |
| saved, interpolated (c) | 92.1 % of 216 | 85.7 % of 21 | 74@12435, 79@24470 |
| continuous (reference) | 100.0 % of 216 | 100.0 % of 21 | none |

(a) is clearly worst (2.12 ± 0.13 K above (c), train/val [0, 20] max). (b) and (c) are close on train/val (b − c: key-on |e| -0.09 ± 0.04, [0, 20] max 0.31 ± 0.08 K); on the test events (c) is better on every metric (b − c = 1.84 ± 0.02 K on the [0, 20] max), and (b) leans to under-prediction, the unsafe side for derating (max under-prediction 3.47 ± 0.06 vs 2.43 ± 0.11 K train/val, 4.40 ± 0.12 vs 2.09 ± 0.15 K test). Against cold, however, (b) never lost (100.0 %), while (c) (92.1 %) loses on 74@12435 (coolant 20 → 80 °C) and 79@24470 (coolant 16 → 70 °C): the bench heated the loop during the stop, (c) lags the rise, and a state held at the key-on boundary cannot drift far from the cold-restart state. No endpoint rule follows a non-monotone excursion (66@5416: 91 → 16 → 80 °C; 63@5429: 44 → 93 → 18 °C). Ambient barely matters: its weight σ(η) in T_b is 0.18–0.21.

![example](figures/step15_saved_state/example.png)

## 3. Off-time

**Table 5 — real key-on events by off-time** (share of pairs beating cold and median saved − cold, [0, 20] min max, K).

| off-time (min) | standstills | pairs | (c) beats cold | (c) median saved − cold | (b) beats cold | (b) median saved − cold |
|---|---|---|---|---|---|---|
| 10–15 | 2 | 18 | 55.6 % | -0.66 | 100.0 % | -2.46 |
| 15–20 | 14 | 126 | 92.9 % | -16.28 | 100.0 % | -16.09 |
| 20–35 | 5 | 45 | 100.0 % | -22.23 | 100.0 % | -20.98 |
| 35–60 | 1 | 9 | 100.0 % | -19.90 | 100.0 % | -14.90 |
| 60–160 | 2 | 18 | 100.0 % | -6.45 | 100.0 % | -4.89 |

**Table 6 — off-time sweeps** (mean [0, 20] min max |e| over pairs, K; share = pairs beating cold). Sweep A: real key-on, state saved Δ before it inside the standstill (already partly relaxed). Sweep B: real key-off state, artificial key-on at key-off + Δ (the window then covers mostly the rest of the standstill).

| Δ (min) | A: standstills | A: (c) / (b) / cold / continuous | A: share (c) / (b) | B: standstills | B: (c) / (b) / cold / continuous | B: share (c) / (b) |
|---|---|---|---|---|---|---|
| 1 | 24 | 2.12 / 2.12 / 20.06 / 2.13 | 100.0 % / 100.0 % | 37 | 1.64 / 1.65 / 32.82 / 1.64 | 100.0 % / 100.0 % |
| 2 | 24 | 2.12 / 2.12 / 20.06 / 2.13 | 100.0 % / 100.0 % | 37 | 1.63 / 1.63 / 33.37 / 1.63 | 100.0 % / 100.0 % |
| 5 | 24 | 2.21 / 2.15 / 20.06 / 2.13 | 100.0 % / 100.0 % | 37 | 1.66 / 1.62 / 30.82 / 1.64 | 100.0 % / 100.0 % |
| 10 | 24 | 2.24 / 2.50 / 20.06 / 2.13 | 99.5 % / 100.0 % | 37 | 1.98 / 1.71 / 26.77 / 1.61 | 99.1 % / 100.0 % |
| 15 | 22 | 2.84 / 3.09 / 21.47 / 2.11 | 95.5 % / 100.0 % | 31 | 2.57 / 2.25 / 24.54 / 1.71 | 97.9 % / 100.0 % |
| 20 | 8 | 2.66 / 4.46 / 22.85 / 1.81 | 100.0 % / 100.0 % | 13 | 2.91 / 2.62 / 26.49 / 1.36 | 100.0 % / 100.0 % |
| 30 | 6 | 3.74 / 6.17 / 22.34 / 1.94 | 100.0 % / 100.0 % | 11 | 3.13 / 2.23 / 20.35 / 1.46 | 100.0 % / 100.0 % |
| 45 | 2 | 2.15 / 4.13 / 13.22 / 1.70 | 100.0 % / 100.0 % | 4 | 3.52 / 2.50 / 15.59 / 1.49 | 100.0 % / 100.0 % |
| 60 | 2 | 1.62 / 5.41 / 13.22 / 1.70 | 100.0 % / 100.0 % | 4 | 7.03 / 8.41 / 16.30 / 1.35 | 75.0 % / 100.0 % |
| 90 | 2 | 2.09 / 7.35 / 13.22 / 1.70 | 100.0 % / 100.0 % | 3 | 4.02 / 3.51 / 9.72 / 0.72 | 66.7 % / 100.0 % |
| 120 | 0 | — | — | 1 | 4.88 / 1.55 / 7.25 / 0.82 | 100.0 % / 100.0 % |

No off-time in the data makes the cold restart better: on the real events the cumulative rule gives Δ_max = 119.8 min for (c) and 119.8 min for (b), the longest scorable off-time. The losses of (c) sit at 15 min (the coolant-rise events), so its cumulative share dips below 90 % between 15.0 and 29.2 min and recovers from 30.4 min. Sweep A stays ≥ 90 % up to the largest Δ with data (90 min) for both, but (b) degrades with Δ (2.1 → 7.4 K) while (c) does not (2.1 K at 90 min). Sweep B, the hot-state stress test, gives Δ_max 45 min for (c) and 120 min for (b); from 60 min on it rests on 4 standstills (62@7271, 65@14415, 66@5416, 81@7249), all with coolant ranges of 32–75 K.

![sweeps](figures/step15_saved_state/sweeps.png)

## 4. Corruption, stale state, wrong off-time

**Table 7 — effect on the [0, 20] min max** (K; train/val; paired differences mean ± sd over seeds; share = pairs still beating cold).

| case | key-on |e| | [0,20] max | − saved (c) | − cold | beats cold (all) | beats cold (test) |
|---|---|---|---|---|---|---|
| saved, interpolated (c) | 3.06 ± 0.06 | 4.50 ± 0.08 | n/a | -15.64 ± 0.06 | 92.1 % | 85.7 % |
| saved (c), off-time x0.5 | 6.94 ± 0.07 | 7.11 ± 0.09 | 2.61 ± 0.16 | -13.03 ± 0.11 | 95.4 % | 100.0 % |
| saved (c), off-time x2 | 7.70 ± 0.05 | 8.28 ± 0.06 | 3.78 ± 0.07 | -11.86 ± 0.09 | 89.8 % | 85.7 % |
| corrupt: s x U(0.8,1.2), mean of 5 | 3.06 ± 0.05 | 4.55 ± 0.07 | 0.04 ± 0.02 | -15.60 ± 0.07 | 92.6 % | 85.7 % |
| corrupt: s x U(0.8,1.2), worst of 5 | 3.50 ± 0.05 | 4.99 ± 0.06 | 0.49 ± 0.02 | -15.15 ± 0.06 | 91.2 % | 85.7 % |
| stale: saved 10 min early | 6.92 ± 0.09 | 7.96 ± 0.05 | 3.45 ± 0.08 | -12.18 ± 0.10 | 82.4 % | 90.5 % |
| corrupt: b <- T_b(key-on) | 9.07 ± 0.08 | 12.78 ± 0.02 | 8.27 ± 0.09 | -7.36 ± 0.06 | 79.2 % | 85.7 % |
| corrupt: s <- 0 | 14.86 ± 0.23 | 16.81 ± 0.08 | 12.30 ± 0.13 | -3.33 ± 0.14 | 62.5 % | 42.9 % |
| cold restart | 19.33 ± 0.02 | 20.14 ± 0.06 | 15.64 ± 0.06 | n/a | — | — |

The heat history lives in the loss states: s ← 0 is almost a cold restart (16.8 ± 0.1 K, 62.5 % beat cold); resetting b costs 8.3 ± 0.1 K; ±20 % noise on s is harmless (0.04 ± 0.02 K, worst draw 0.49 ± 0.02 K). A save 10 min before key-off adds 3.5 ± 0.1 K; a factor-2 off-time error 2.6 ± 0.2 K (×0.5, over-prediction) or 3.8 ± 0.1 K (×2, under-prediction). Below the 90 % rule: corrupt: s <- 0, corrupt: b <- T_b(key-on), stale: saved 10 min early, saved (c), off-time x2.

## 5. Cold session start instead of lsq

**Table 8 — [0, 20] min max |e|** (K) with the continuous run started cold at the session start.

| policy | lsq start, train/val | cold start, train/val | lsq start, test | cold start, test |
|---|---|---|---|---|
| continuous (reference) | 2.10 ± 0.05 | 2.13 ± 0.05 | 2.41 ± 0.06 | 2.39 ± 0.08 |
| saved, boundary at key-off (a) | 6.63 ± 0.06 | 6.66 ± 0.06 | 8.53 ± 0.17 | 8.57 ± 0.19 |
| saved, boundary at key-on (b) | 4.81 ± 0.02 | 4.77 ± 0.02 | 5.57 ± 0.14 | 5.50 ± 0.12 |
| saved, interpolated (c) | 4.50 ± 0.08 | 4.53 ± 0.09 | 3.73 ± 0.15 | 3.67 ± 0.14 |
| stale: saved 10 min early | 7.96 ± 0.05 | 7.99 ± 0.05 | 6.27 ± 0.02 | 6.20 ± 0.06 |
| corrupt: s <- 0 | 16.81 ± 0.08 | 16.82 ± 0.06 | 15.99 ± 0.11 | 15.92 ± 0.11 |
| cold restart | 20.14 ± 0.06 | 20.14 ± 0.06 | 19.26 ± 0.09 | 19.26 ± 0.09 |

Every key-off is ≥ 25 min into its session, so the start rule is forgotten (≤ 0.07 K change; (c) beats cold in 92.6 %, (b) in 100.0 %).

## 6. Sensitivity: corrections during the hold (one checkpoint)

`sfan__v3-dense__C__oracle__dg-slew1__s0`, lsq start; key-on |e| over its 37 events, maxima over the 24 with data after key-on (K).

| corrections | (a) key-on |e| | (a) [0,1] max | (a) [0,20] max | (b) key-on |e| | (b) [0,1] max | (b) [0,20] max | (c) key-on |e| | (c) [0,1] max | (c) [0,20] max |
|---|---|---|---|---|---|---|---|---|---|
| 'frozen', re-frozen every 30 s (main) | 5.00 | 5.91 | 6.77 | 3.08 | 4.27 | 4.84 | 3.03 | 3.76 | 4.35 |
| 'frozen', one freeze per hold | 5.59 | 6.45 | 6.96 | 5.14 | 6.57 | 6.88 | 3.11 | 4.09 | 4.65 |
| 'current' (key-off value held) | 5.58 | 6.42 | 6.92 | 5.84 | 7.39 | 7.57 | 3.71 | 4.86 | 5.18 |
| 'none' (0) | 7.16 | 8.22 | 8.51 | 5.74 | 6.66 | 7.00 | 4.16 | 5.13 | 5.45 |

The main setting has the lowest [0, 20] min max for every boundary variant ((c): 4.35 K vs 4.65 single freeze, 5.18 'current', 5.45 'none').

## 7. Recommendation

1. **Store the full state at key-off; at key-on advance it with the chained 30-s closed-form hold.** It lowers the [0, 20] min max by 15.6 ± 0.1 K against the cold restart (test 15.5 ± 0.1 K).
2. **Boundary: interpolate between the stored key-off and the measured key-on temperatures (c)** — 92.1 % of all pairs beat cold but only 85.7 % of the 21 test pairs ((b): 100.0 %); lowest [0, 20] max on train/val and test, less under-prediction than (b); its losses need the coolant to be heated during the stop, which a parked vehicle is not expected to do. Key-on values (b) are the conservative fallback (never worse than cold here, but biased low after a coolant drop: 60@5450, 65 in Table 3); never (a). A (b)/(c) switch on the sign of T_c(key-on) − T_c(key-off) is suggested by §2 but untested (pre-register before use).
3. **Δ_max (real events): cumulative rule 119.8 min for (c) and 119.8 min for (b)**, the longest scorable off-time (a data bound, not a crossover). Read strictly (≥ 90 % at every threshold, the sweep rule) it is 15.0 min for (c), because of the two coolant-rise events at 15 min, and 119.8 min for (b). Sweep B: 45 min (c), 120 min (b), on two to four standstills beyond 45 min. Beyond the data the held state tends to the cold state plus the idle loss residue: no support for a hard switch to cold at a fixed off-time.
4. **Checksum policy: one check over the whole state; any failure → cold start.** Partial restores are not worth keeping (s ← 0: 62.5 %, b reset: 79.2 % beat cold). A record older than key-off is invalid (stale 10 min: 82.4 %; on average still 8.0 ± 0.0 vs 20.1 ± 0.1 K for cold). No trusted off-time → cold (×2 error: 89.8 %). ±20 % errors in s need no fallback.

## 8. What the public data cannot tell

- **A bench standstill with the coolant loop running is not a vehicle key-off**: forced convection continues, there is no soak-back into a rotor whose cooling has stopped, no natural-convection regime, no ambient drift over hours; the hold inherits poles learned with flow, so the off-time dependence and Δ_max are the bench's.
- Boundary swings inside standstills are operator setpoint changes; a vehicle's path is slow and monotone.
- Off-times span 10.7–153 min (scorable up to 120 min, two events above 60 min); overnight and multi-day off-times are **pending** (no data).
- No real NVM write, power cycle, clock or checksum is involved (corruptions are synthetic); only 7 events are held out from the scoring model.

