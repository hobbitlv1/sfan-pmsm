# Step 15, track T3 — saved-state recovery at key-off / key-on (bench standstills)

Generated from `reports/step15_saved_state.json` (every number is read from it) by `scripts/15_saved_state.py`; 504 s on 4 CPU threads.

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
| continuous (reference) | 1.01 ± 0.04 | 1.49 ± 0.08 | 1.66 ± 0.05 | 1.82 ± 0.07 | 2.61 ± 0.02 | 0.73 ± 0.04 | 1.85 ± 0.07 | -0.29 ± 0.07 | 2.10 ± 0.06 | 1.1–5.4 |
| saved, boundary at key-off (a) | 4.76 ± 0.05 | 5.97 ± 0.09 | 6.23 ± 0.03 | 5.55 ± 0.04 | 3.33 ± 0.01 | 3.87 ± 0.02 | 1.77 ± 0.10 | 0.96 ± 0.08 | 6.61 ± 0.05 | 1.0–19.5 |
| saved, boundary at key-on (b) | 2.97 ± 0.06 | 4.20 ± 0.00 | 4.32 ± 0.04 | 3.81 ± 0.03 | 3.08 ± 0.01 | 2.37 ± 0.02 | 3.48 ± 0.07 | -1.06 ± 0.09 | 4.79 ± 0.00 | 1.0–30.1 |
| **saved, interpolated (c)** | 3.08 ± 0.06 | 3.93 ± 0.04 | 4.05 ± 0.08 | 3.81 ± 0.07 | 2.95 ± 0.03 | 2.40 ± 0.03 | 2.44 ± 0.10 | -0.30 ± 0.07 | 4.50 ± 0.07 | 1.0–25.1 |
| saved (c), off-time x0.5 | 6.94 ± 0.07 | 6.83 ± 0.12 | 6.38 ± 0.12 | 5.29 ± 0.04 | 3.17 ± 0.03 | 3.83 ± 0.05 | 0.16 ± 0.04 | 2.40 ± 0.06 | 7.11 ± 0.10 | 1.7–17.3 |
| saved (c), off-time x2 | 7.72 ± 0.04 | 8.26 ± 0.05 | 7.62 ± 0.13 | 5.48 ± 0.08 | 3.41 ± 0.02 | 4.00 ± 0.08 | 7.54 ± 0.05 | -3.21 ± 0.10 | 8.31 ± 0.05 | 2.3–32.0 |
| corrupt: s <- 0 | 14.91 ± 0.17 | 16.85 ± 0.05 | 15.84 ± 0.06 | 11.43 ± 0.07 | 5.18 ± 0.08 | 8.94 ± 0.08 | 16.36 ± 0.04 | -8.41 ± 0.09 | 16.85 ± 0.05 | 6.0–34.2 |
| corrupt: b <- T_b(key-on) | 9.05 ± 0.11 | 12.43 ± 0.06 | 12.06 ± 0.02 | 9.43 ± 0.03 | 4.78 ± 0.03 | 7.40 ± 0.02 | 6.16 ± 0.05 | -1.38 ± 0.08 | 12.72 ± 0.04 | 2.1–34.5 |
| corrupt: s x U(0.8,1.2), mean of 5 | 3.08 ± 0.05 | 3.98 ± 0.04 | 4.08 ± 0.07 | 3.84 ± 0.06 | 2.95 ± 0.02 | 2.42 ± 0.03 | 2.46 ± 0.11 | -0.29 ± 0.08 | 4.53 ± 0.06 | 1.1–25.3 |
| corrupt: s x U(0.8,1.2), worst of 5 | 3.52 ± 0.05 | 4.44 ± 0.00 | 4.50 ± 0.08 | 4.15 ± 0.07 | 2.98 ± 0.03 | 2.67 ± 0.04 | 2.64 ± 0.08 | -0.37 ± 0.08 | 4.97 ± 0.06 | 1.3–25.6 |
| stale: saved 10 min early | 6.95 ± 0.08 | 7.89 ± 0.06 | 7.32 ± 0.10 | 5.44 ± 0.08 | 3.44 ± 0.02 | 3.96 ± 0.07 | 7.24 ± 0.05 | -3.09 ± 0.09 | 7.98 ± 0.05 | 1.2–27.8 |
| cold restart | 19.33 ± 0.02 | 20.17 ± 0.08 | 17.99 ± 0.10 | 13.10 ± 0.09 | 6.21 ± 0.07 | 10.27 ± 0.08 | 18.89 ± 0.07 | -9.46 ± 0.10 | 20.17 ± 0.08 | 2.8–53.1 |
| oracle-lsq at key-on (scale only) | 0.53 ± 0.10 | 2.93 ± 0.26 | 3.17 ± 0.26 | 2.65 ± 0.21 | 2.78 ± 0.03 | 1.27 ± 0.12 | 2.42 ± 0.03 | 0.11 ± 0.11 | 3.61 ± 0.29 | 1.9–6.3 |

**Table 2 — test events** (K; windows: 7 pairs per seed; key-on |e|: 9).

| policy | key-on |e| | [0,1] max | [1,5] max | [5,20] max | [20,end] max | [0,20] MAE | [0,20] max under | [0,20] bias | **[0,20] max** | [0,20] max range |
|---|---|---|---|---|---|---|---|---|---|---|
| continuous (reference) | 1.01 ± 0.01 | 1.56 ± 0.07 | 1.65 ± 0.24 | 2.28 ± 0.02 | 2.85 ± 0.07 | 0.77 ± 0.07 | 1.55 ± 0.06 | -0.22 ± 0.02 | 2.37 ± 0.03 | 1.3–5.5 |
| saved, boundary at key-off (a) | 7.03 ± 0.01 | 7.18 ± 0.14 | 7.80 ± 0.05 | 7.21 ± 0.03 | 3.42 ± 0.05 | 4.75 ± 0.03 | 0.97 ± 0.20 | 2.08 ± 0.07 | 8.43 ± 0.10 | 1.5–13.8 |
| saved, boundary at key-on (b) | 3.45 ± 0.03 | 4.68 ± 0.13 | 4.79 ± 0.35 | 4.38 ± 0.22 | 3.13 ± 0.04 | 2.43 ± 0.17 | 4.42 ± 0.10 | -1.62 ± 0.01 | 5.55 ± 0.14 | 2.2–9.3 |
| **saved, interpolated (c)** | 2.64 ± 0.04 | 2.90 ± 0.04 | 3.14 ± 0.29 | 3.25 ± 0.15 | 2.79 ± 0.08 | 1.58 ± 0.13 | 2.09 ± 0.15 | -0.31 ± 0.01 | 3.69 ± 0.15 | 1.7–7.0 |
| saved (c), off-time x0.5 | 6.48 ± 0.02 | 6.36 ± 0.15 | 6.11 ± 0.15 | 5.50 ± 0.05 | 3.19 ± 0.08 | 3.54 ± 0.01 | -0.18 ± 0.11 | 2.71 ± 0.04 | 7.08 ± 0.18 | 4.3–8.3 |
| saved (c), off-time x2 | 7.28 ± 0.09 | 7.73 ± 0.07 | 7.33 ± 0.14 | 5.24 ± 0.02 | 3.29 ± 0.09 | 3.73 ± 0.02 | 7.67 ± 0.12 | -3.41 ± 0.02 | 7.97 ± 0.08 | 2.7–12.1 |
| corrupt: s <- 0 | 14.76 ± 0.15 | 16.00 ± 0.07 | 15.20 ± 0.11 | 10.69 ± 0.03 | 4.91 ± 0.05 | 8.37 ± 0.05 | 16.00 ± 0.07 | -8.37 ± 0.05 | 16.00 ± 0.07 | 6.1–26.9 |
| corrupt: b <- T_b(key-on) | 8.45 ± 0.10 | 12.14 ± 0.22 | 11.86 ± 0.36 | 9.64 ± 0.24 | 4.74 ± 0.04 | 6.80 ± 0.15 | 6.54 ± 0.09 | -1.41 ± 0.01 | 12.95 ± 0.29 | 5.3–21.8 |
| corrupt: s x U(0.8,1.2), mean of 5 | 2.67 ± 0.06 | 2.93 ± 0.03 | 3.19 ± 0.26 | 3.26 ± 0.13 | 2.80 ± 0.08 | 1.60 ± 0.12 | 2.14 ± 0.18 | -0.33 ± 0.03 | 3.73 ± 0.13 | 1.7–7.1 |
| corrupt: s x U(0.8,1.2), worst of 5 | 3.02 ± 0.07 | 3.43 ± 0.12 | 3.61 ± 0.37 | 3.63 ± 0.17 | 2.81 ± 0.08 | 1.85 ± 0.16 | 2.16 ± 0.15 | -0.20 ± 0.07 | 4.22 ± 0.17 | 2.0–7.6 |
| stale: saved 10 min early | 7.23 ± 0.18 | 6.10 ± 0.15 | 5.75 ± 0.18 | 4.29 ± 0.22 | 3.14 ± 0.01 | 2.96 ± 0.10 | 6.05 ± 0.13 | -2.64 ± 0.01 | 6.32 ± 0.02 | 1.6–10.8 |
| cold restart | 17.87 ± 0.02 | 19.26 ± 0.11 | 17.61 ± 0.21 | 12.55 ± 0.07 | 6.27 ± 0.09 | 9.67 ± 0.08 | 18.64 ± 0.08 | -9.44 ± 0.09 | 19.27 ± 0.11 | 5.0–35.7 |
| oracle-lsq at key-on (scale only) | 0.51 ± 0.11 | 3.10 ± 0.82 | 3.51 ± 0.60 | 3.53 ± 0.47 | 2.94 ± 0.10 | 1.42 ± 0.22 | 2.11 ± 0.37 | 0.40 ± 0.21 | 4.22 ± 0.61 | 1.6–6.4 |

**Table 3 — test events one by one**, [0, 20] min max |e| (K, mean ± sd over seeds).

| fold | event | off-time (min) | continuous (reference) | saved, interpolated (c) | saved, boundary at key-on (b) | saved, boundary at key-off (a) | cold restart | oracle-lsq at key-on (scale only) |
|---|---|---|---|---|---|---|---|---|
| C | 20@25391 | 24.3 | 1.56 ± 0.80 | 2.41 ± 0.79 | 3.16 ± 0.82 | 1.53 ± 0.80 | 13.16 ± 0.13 | 5.58 ± 2.23 |
| C | 60@5450 | 29.2 | 1.33 ± 0.24 | 1.70 ± 0.28 | 9.05 ± 0.13 | 8.37 ± 0.40 | 35.68 ± 0.15 | 6.36 ± 1.34 |
| A' | 60@5450 | 29.2 | 1.30 ± 0.10 | 1.79 ± 0.12 | 9.34 ± 0.05 | 8.13 ± 0.08 | 35.58 ± 0.03 | 3.84 ± 2.10 |
| A' | 74@5771 | 17.4 | 1.77 ± 0.05 | 5.43 ± 0.64 | 2.24 ± 0.38 | 8.73 ± 0.28 | 13.87 ± 0.39 | 2.94 ± 0.54 |
| A' | 74@12435 | 15.0 | 3.31 ± 0.31 | 6.98 ± 0.76 | 2.18 ± 0.32 | 12.87 ± 1.11 | 5.00 ± 0.20 | 3.27 ± 0.15 |
| A' | 74@17339 | 17.4 | 5.50 ± 0.19 | 5.54 ± 0.19 | 5.49 ± 0.19 | 5.60 ± 0.19 | 17.90 ± 0.17 | 5.89 ± 0.45 |
| B' | 65@14415 | 119.8 | 1.80 ± 0.23 | 1.96 ± 0.33 | 7.36 ± 0.33 | 13.82 ± 1.27 | 13.67 ± 0.15 | 1.62 ± 0.47 |

At key-on the rotor is still far above the boundary temperature, so the cold restart starts 19.3 ± 0.0 K off (up to 53 K) and its [0, 20] min max is 20.2 ± 0.1 K (test 19.3 ± 0.1). The saved state (c) gives 4.50 ± 0.07 K (test 3.69 ± 0.15), the continuous run 2.10 ± 0.06 K (test 2.37 ± 0.03). The median event gap saved − continuous is 0.28 K; the mean is driven by the events where (c) exceeds the continuous run by > 3 K — 63@5429 (25.1 vs 2.6 K), 66@5416 (11.6 vs 1.6 K), 79@19954 (7.1 vs 2.1 K), 75@9518 (6.4 vs 2.3 K), 74@5771 (5.5 vs 1.7 K), 74@12435 (6.4 vs 3.1 K) — all with bench coolant-loop moves of 55–76 K. The lsq oracle at key-on has the smallest key-on error (0.53 ± 0.10 K) but a 3.61 ± 0.29 K [0, 20] min max: it empties the loss states.

![off-time](figures\step25_headline_restart\offtime.png)

## 2. Boundary temperature during the hold

**Table 4 — paired differences between the boundary variants** (K, mean ± sd over seeds; negative = first variant better) and the share of pairs beating the cold restart ([0, 20] min max).

| comparison | train/val key-on |e| | train/val [0,20] MAE | train/val [0,20] max | test key-on |e| | test [0,20] MAE | test [0,20] max |
|---|---|---|---|---|---|---|
| keyoff − interp | 1.68 ± 0.01 | 1.46 ± 0.03 | 2.11 ± 0.11 | 4.39 ± 0.05 | 3.17 ± 0.11 | 4.75 ± 0.25 |
| keyon − interp | -0.11 ± 0.03 | -0.04 ± 0.02 | 0.30 ± 0.07 | 0.82 ± 0.05 | 0.85 ± 0.05 | 1.86 ± 0.04 |
| keyoff − keyon | 1.79 ± 0.02 | 1.50 ± 0.01 | 1.81 ± 0.05 | 3.58 ± 0.05 | 2.32 ± 0.14 | 2.89 ± 0.22 |

| variant | beats cold, all pairs | beats cold, test pairs | events lost by majority of models |
|---|---|---|---|
| saved, boundary at key-off (a) | 86.1 % of 216 | 81.0 % of 21 | 74@12435, 79@24470, 66@5416 |
| saved, boundary at key-on (b) | 100.0 % of 216 | 100.0 % of 21 | none |
| saved, interpolated (c) | 92.6 % of 216 | 85.7 % of 21 | 74@12435, 79@24470 |
| continuous (reference) | 100.0 % of 216 | 100.0 % of 21 | none |

(a) is clearly worst (2.11 ± 0.11 K above (c), train/val [0, 20] max). (b) and (c) are close on train/val (b − c: key-on |e| -0.11 ± 0.03, [0, 20] max 0.30 ± 0.07 K); on the test events (c) is better on every metric (b − c = 1.86 ± 0.04 K on the [0, 20] max), and (b) leans to under-prediction, the unsafe side for derating (max under-prediction 3.48 ± 0.07 vs 2.44 ± 0.10 K train/val, 4.42 ± 0.10 vs 2.09 ± 0.15 K test). Against cold, however, (b) never lost (100.0 %), while (c) (92.6 %) loses on 74@12435 (coolant 20 → 80 °C) and 79@24470 (coolant 16 → 70 °C): the bench heated the loop during the stop, (c) lags the rise, and a state held at the key-on boundary cannot drift far from the cold-restart state. No endpoint rule follows a non-monotone excursion (66@5416: 91 → 16 → 80 °C; 63@5429: 44 → 93 → 18 °C). Ambient barely matters: its weight σ(η) in T_b is 0.18–0.21.

![example](figures\step25_headline_restart\example.png)

## 3. Off-time

**Table 5 — real key-on events by off-time** (share of pairs beating cold and median saved − cold, [0, 20] min max, K).

| off-time (min) | standstills | pairs | (c) beats cold | (c) median saved − cold | (b) beats cold | (b) median saved − cold |
|---|---|---|---|---|---|---|
| 10–15 | 2 | 18 | 61.1 % | -0.56 | 100.0 % | -2.43 |
| 15–20 | 14 | 126 | 92.9 % | -16.35 | 100.0 % | -16.10 |
| 20–35 | 5 | 45 | 100.0 % | -22.13 | 100.0 % | -21.09 |
| 35–60 | 1 | 9 | 100.0 % | -19.92 | 100.0 % | -14.91 |
| 60–160 | 2 | 18 | 100.0 % | -6.46 | 100.0 % | -4.86 |

**Table 6 — off-time sweeps** (mean [0, 20] min max |e| over pairs, K; share = pairs beating cold). Sweep A: real key-on, state saved Δ before it inside the standstill (already partly relaxed). Sweep B: real key-off state, artificial key-on at key-off + Δ (the window then covers mostly the rest of the standstill).

| Δ (min) | A: standstills | A: (c) / (b) / cold / continuous | A: share (c) / (b) | B: standstills | B: (c) / (b) / cold / continuous | B: share (c) / (b) |
|---|---|---|---|---|---|---|
| 1 | 24 | 2.12 / 2.12 / 20.08 / 2.13 | 100.0 % / 100.0 % | 37 | 1.64 / 1.65 / 32.92 / 1.64 | 100.0 % / 100.0 % |
| 2 | 24 | 2.12 / 2.12 / 20.08 / 2.13 | 100.0 % / 100.0 % | 37 | 1.62 / 1.62 / 33.46 / 1.63 | 100.0 % / 100.0 % |
| 5 | 24 | 2.20 / 2.15 / 20.08 / 2.13 | 100.0 % / 100.0 % | 37 | 1.66 / 1.62 / 30.90 / 1.63 | 100.0 % / 100.0 % |
| 10 | 24 | 2.24 / 2.50 / 20.08 / 2.13 | 99.5 % / 100.0 % | 37 | 1.98 / 1.72 / 26.84 / 1.62 | 98.8 % / 100.0 % |
| 15 | 22 | 2.83 / 3.06 / 21.50 / 2.11 | 95.5 % / 100.0 % | 31 | 2.58 / 2.25 / 24.62 / 1.72 | 97.5 % / 100.0 % |
| 20 | 8 | 2.64 / 4.43 / 22.85 / 1.81 | 100.0 % / 100.0 % | 13 | 2.91 / 2.63 / 26.53 / 1.37 | 100.0 % / 100.0 % |
| 30 | 6 | 3.73 / 6.17 / 22.34 / 1.96 | 100.0 % / 100.0 % | 11 | 3.16 / 2.26 / 20.40 / 1.49 | 100.0 % / 100.0 % |
| 45 | 2 | 2.13 / 4.09 / 13.21 / 1.71 | 100.0 % / 100.0 % | 4 | 3.53 / 2.55 / 15.69 / 1.53 | 100.0 % / 100.0 % |
| 60 | 2 | 1.63 / 5.37 / 13.21 / 1.71 | 100.0 % / 100.0 % | 4 | 7.00 / 8.40 / 16.36 / 1.38 | 75.0 % / 100.0 % |
| 90 | 2 | 2.09 / 7.31 / 13.21 / 1.71 | 100.0 % / 100.0 % | 3 | 3.99 / 3.52 / 9.79 / 0.72 | 66.7 % / 100.0 % |
| 120 | 0 | — | — | 1 | 4.87 / 1.57 / 7.26 / 0.81 | 100.0 % / 100.0 % |

No off-time in the data makes the cold restart better: on the real events the cumulative rule gives Δ_max = 119.8 min for (c) and 119.8 min for (b), the longest scorable off-time. The losses of (c) sit at 15 min (the coolant-rise events), so its cumulative share dips below 90 % between 15.0 and 24.3 min and recovers from 29.2 min. Sweep A stays ≥ 90 % up to the largest Δ with data (90 min) for both, but (b) degrades with Δ (2.1 → 7.3 K) while (c) does not (2.1 K at 90 min). Sweep B, the hot-state stress test, gives Δ_max 45 min for (c) and 120 min for (b); from 60 min on it rests on 4 standstills (62@7271, 65@14415, 66@5416, 81@7249), all with coolant ranges of 32–75 K.

![sweeps](figures\step25_headline_restart\sweeps.png)

## 4. Corruption, stale state, wrong off-time

**Table 7 — effect on the [0, 20] min max** (K; train/val; paired differences mean ± sd over seeds; share = pairs still beating cold).

| case | key-on |e| | [0,20] max | − saved (c) | − cold | beats cold (all) | beats cold (test) |
|---|---|---|---|---|---|---|
| saved, interpolated (c) | 3.08 ± 0.06 | 4.50 ± 0.07 | n/a | -15.67 ± 0.07 | 92.6 % | 85.7 % |
| saved (c), off-time x0.5 | 6.94 ± 0.07 | 7.11 ± 0.10 | 2.61 ± 0.16 | -13.06 ± 0.14 | 95.4 % | 100.0 % |
| saved (c), off-time x2 | 7.72 ± 0.04 | 8.31 ± 0.05 | 3.81 ± 0.06 | -11.86 ± 0.11 | 89.8 % | 85.7 % |
| corrupt: s x U(0.8,1.2), mean of 5 | 3.08 ± 0.05 | 4.53 ± 0.06 | 0.04 ± 0.01 | -15.64 ± 0.07 | 92.6 % | 85.7 % |
| corrupt: s x U(0.8,1.2), worst of 5 | 3.52 ± 0.05 | 4.97 ± 0.06 | 0.48 ± 0.01 | -15.20 ± 0.07 | 91.2 % | 85.7 % |
| stale: saved 10 min early | 6.95 ± 0.08 | 7.98 ± 0.05 | 3.48 ± 0.07 | -12.19 ± 0.11 | 82.4 % | 90.5 % |
| corrupt: b <- T_b(key-on) | 9.05 ± 0.11 | 12.72 ± 0.04 | 8.22 ± 0.10 | -7.45 ± 0.12 | 79.2 % | 85.7 % |
| corrupt: s <- 0 | 14.91 ± 0.17 | 16.85 ± 0.05 | 12.35 ± 0.09 | -3.32 ± 0.13 | 62.5 % | 42.9 % |
| cold restart | 19.33 ± 0.02 | 20.17 ± 0.08 | 15.67 ± 0.07 | n/a | — | — |

The heat history lives in the loss states: s ← 0 is almost a cold restart (16.8 ± 0.1 K, 62.5 % beat cold); resetting b costs 8.2 ± 0.1 K; ±20 % noise on s is harmless (0.04 ± 0.01 K, worst draw 0.48 ± 0.01 K). A save 10 min before key-off adds 3.5 ± 0.1 K; a factor-2 off-time error 2.6 ± 0.2 K (×0.5, over-prediction) or 3.8 ± 0.1 K (×2, under-prediction). Below the 90 % rule: corrupt: s <- 0, corrupt: b <- T_b(key-on), stale: saved 10 min early, saved (c), off-time x2.

## 5. Cold session start instead of lsq

**Table 8 — [0, 20] min max |e|** (K) with the continuous run started cold at the session start.

| policy | lsq start, train/val | cold start, train/val | lsq start, test | cold start, test |
|---|---|---|---|---|
| continuous (reference) | 2.10 ± 0.06 | 2.14 ± 0.07 | 2.37 ± 0.03 | 2.35 ± 0.04 |
| saved, boundary at key-off (a) | 6.61 ± 0.05 | 6.64 ± 0.04 | 8.43 ± 0.10 | 8.47 ± 0.11 |
| saved, boundary at key-on (b) | 4.79 ± 0.00 | 4.75 ± 0.01 | 5.55 ± 0.14 | 5.48 ± 0.12 |
| saved, interpolated (c) | 4.50 ± 0.07 | 4.52 ± 0.08 | 3.69 ± 0.15 | 3.62 ± 0.14 |
| stale: saved 10 min early | 7.98 ± 0.05 | 8.01 ± 0.04 | 6.32 ± 0.02 | 6.24 ± 0.07 |
| corrupt: s <- 0 | 16.85 ± 0.05 | 16.86 ± 0.04 | 16.00 ± 0.07 | 15.93 ± 0.09 |
| cold restart | 20.17 ± 0.08 | 20.17 ± 0.08 | 19.27 ± 0.11 | 19.27 ± 0.11 |

Every key-off is ≥ 25 min into its session, so the start rule is forgotten (≤ 0.07 K change; (c) beats cold in 92.6 %, (b) in 100.0 %).

## 6. Sensitivity: corrections during the hold (one checkpoint)

`runs/sfan__v3d-rpos__C__oracle__dg-slew1__s0`, lsq start; key-on |e| over its 37 events, maxima over the 24 with data after key-on (K).

| corrections | (a) key-on |e| | (a) [0,1] max | (a) [0,20] max | (b) key-on |e| | (b) [0,1] max | (b) [0,20] max | (c) key-on |e| | (c) [0,1] max | (c) [0,20] max |
|---|---|---|---|---|---|---|---|---|---|
| 'frozen', re-frozen every 30 s (main) | 5.00 | 5.91 | 6.75 | 3.08 | 4.29 | 4.85 | 3.04 | 3.76 | 4.34 |
| 'frozen', one freeze per hold | 5.53 | 6.40 | 6.95 | 5.12 | 6.62 | 6.96 | 3.06 | 4.10 | 4.66 |
| 'current' (key-off value held) | 5.52 | 6.37 | 6.91 | 5.84 | 7.41 | 7.67 | 3.73 | 4.83 | 5.20 |
| 'none' (0) | 7.18 | 8.23 | 8.53 | 5.77 | 6.69 | 7.03 | 4.17 | 5.13 | 5.45 |

The main setting has the lowest [0, 20] min max for every boundary variant ((c): 4.34 K vs 4.66 single freeze, 5.20 'current', 5.45 'none').

## 7. Recommendation

1. **Store the full state at key-off; at key-on advance it with the chained 30-s closed-form hold.** It lowers the [0, 20] min max by 15.7 ± 0.1 K against the cold restart (test 15.6 ± 0.1 K).
2. **Boundary: interpolate between the stored key-off and the measured key-on temperatures (c)** — 92.6 % of all pairs beat cold but only 85.7 % of the 21 test pairs ((b): 100.0 %); lowest [0, 20] max on train/val and test, less under-prediction than (b); its losses need the coolant to be heated during the stop, which a parked vehicle is not expected to do. Key-on values (b) are the conservative fallback (never worse than cold here, but biased low after a coolant drop: 60@5450, 65 in Table 3); never (a). A (b)/(c) switch on the sign of T_c(key-on) − T_c(key-off) is suggested by §2 but untested (pre-register before use).
3. **Δ_max (real events): cumulative rule 119.8 min for (c) and 119.8 min for (b)**, the longest scorable off-time (a data bound, not a crossover). Read strictly (≥ 90 % at every threshold, the sweep rule) it is 15.0 min for (c), because of the two coolant-rise events at 15 min, and 119.8 min for (b). Sweep B: 45 min (c), 120 min (b), on two to four standstills beyond 45 min. Beyond the data the held state tends to the cold state plus the idle loss residue: no support for a hard switch to cold at a fixed off-time.
4. **Checksum policy: one check over the whole state; any failure → cold start.** Partial restores are not worth keeping (s ← 0: 62.5 %, b reset: 79.2 % beat cold). A record older than key-off is invalid (stale 10 min: 82.4 %; on average still 8.0 ± 0.0 vs 20.2 ± 0.1 K for cold). No trusted off-time → cold (×2 error: 89.8 %). ±20 % errors in s need no fallback.

## 8. What the public data cannot tell

- **A bench standstill with the coolant loop running is not a vehicle key-off**: forced convection continues, there is no soak-back into a rotor whose cooling has stopped, no natural-convection regime, no ambient drift over hours; the hold inherits poles learned with flow, so the off-time dependence and Δ_max are the bench's.
- Boundary swings inside standstills are operator setpoint changes; a vehicle's path is slow and monotone.
- Off-times span 10.7–153 min (scorable up to 120 min, two events above 60 min); overnight and multi-day off-times are **pending** (no data).
- No real NVM write, power cycle, clock or checksum is involved (corruptions are synthetic); only 7 events are held out from the scoring model.

