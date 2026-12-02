# Step 25: the restart study, submitted record beside the headline-form record

Written by `scripts/25_headline_restart.py compare` from the `summary` and `meta` blocks of two records; difference = new minus submitted, computed from the stored values. Values printed with the digits of the paper (kelvin two decimals, percent and minutes one decimal); the full stored values are in `reports/step25_headline_restart_compare.json`.

- submitted record `reports/step15_saved_state.json` (sha256 9c2b8f2c9c5e568941487702388e813f405b490c3cddd9566d3e7fe4e4145fde): machine `arm64`, torch 2.10.0, python 3.11.9, 4 threads.
- new record `reports/step25_headline_restart.json` (sha256 61707461d4e7a7189586579a5e652382a22ca937cd9d1c8ba6a6e6e99dff605e): machine `AMD64`, torch 2.10.0+cu128, python 3.11.9, 4 threads.

Machines named by the records: submitted `arm64` (torch 2.10.0), new `AMD64` (torch 2.10.0+cu128). A difference in the last printed digit can come from the machine (the two records name their machines above) and not from the model form.

Checkpoints named by the records (`meta.checkpoints`):

- submitted: C: `sfan__v3-dense__C__oracle__dg-slew1__s0`, `sfan__v3-dense__C__oracle__dg-slew1__s1`, `sfan__v3-dense__C__oracle__dg-slew1__s2`; A_prime: `sfan__v3d-v1__A_prime__oracle__dg-slew1__s0`, `sfan__v3d-v1__A_prime__oracle__dg-slew1__s1`, `sfan__v3d-v1__A_prime__oracle__dg-slew1__s2`; B_prime: `sfan__v3d-v1__B_prime__oracle__dg-slew1__s0`, `sfan__v3d-v1__B_prime__oracle__dg-slew1__s1`, `sfan__v3d-v1__B_prime__oracle__dg-slew1__s2`
- new: C: `runs/sfan__v3d-rpos__C__oracle__dg-slew1__s0`, `runs/sfan__v3d-rpos__C__oracle__dg-slew1__s1`, `runs/sfan__v3d-rpos__C__oracle__dg-slew1__s2`; A_prime: `runs_minep800/sfan__v3d-rpos__A_prime__oracle__dg-slew1__s0`, `runs_minep800/sfan__v3d-rpos__A_prime__oracle__dg-slew1__s1`, `runs_minep800/sfan__v3d-rpos__A_prime__oracle__dg-slew1__s2`; B_prime: `runs_minep800/sfan__v3d-rpos__B_prime__oracle__dg-slew1__s0`, `runs_minep800/sfan__v3d-rpos__B_prime__oracle__dg-slew1__s1`, `runs_minep800/sfan__v3d-rpos__B_prime__oracle__dg-slew1__s2`

## 1. The table of the restart policies (lsq session start; mean +- sd over seeds, K)

### train/val, key-on |e|

| policy | submitted | new | difference of the means | events submitted (n_events / n_seg) | events new (n_events / n_seg) |
|---|---|---|---|---|---|
| continuous | 1.00 +- 0.04 | 1.01 +- 0.04 | +0.01 | 102 / 37 | 102 / 37 |
| saved_interp | 3.06 +- 0.06 | 3.08 +- 0.06 | +0.01 | 102 / 37 | 102 / 37 |
| saved_keyon | 2.97 +- 0.06 | 2.97 +- 0.06 | +0.00 | 102 / 37 | 102 / 37 |
| saved_keyoff | 4.76 +- 0.05 | 4.76 +- 0.05 | +0.00 | 102 / 37 | 102 / 37 |
| saved_interp_x0.5 | 6.94 +- 0.07 | 6.94 +- 0.07 | +0.00 | 102 / 37 | 102 / 37 |
| saved_interp_x2 | 7.70 +- 0.05 | 7.72 +- 0.04 | +0.03 | 102 / 37 | 102 / 37 |
| corrupt_noise_s | 3.06 +- 0.05 | 3.08 +- 0.05 | +0.01 | 102 / 37 | 102 / 37 |
| stale10 | 6.92 +- 0.09 | 6.95 +- 0.08 | +0.03 | 102 / 37 | 102 / 37 |
| corrupt_reset_b | 9.07 +- 0.08 | 9.05 +- 0.11 | -0.02 | 102 / 37 | 102 / 37 |
| corrupt_zero_s | 14.86 +- 0.23 | 14.91 +- 0.17 | +0.06 | 102 / 37 | 102 / 37 |
| cold | 19.33 +- 0.02 | 19.33 +- 0.02 | +0.00 | 102 / 37 | 102 / 37 |

### train/val, [0, 20] min max |e|

| policy | submitted | new | difference of the means | events submitted (n_events / n_seg) | events new (n_events / n_seg) |
|---|---|---|---|---|---|
| continuous | 2.10 +- 0.05 | 2.10 +- 0.06 | +0.00 | 65 / 24 | 65 / 24 |
| saved_interp | 4.50 +- 0.08 | 4.50 +- 0.07 | -0.01 | 65 / 24 | 65 / 24 |
| saved_keyon | 4.81 +- 0.02 | 4.79 +- 0.00 | -0.02 | 65 / 24 | 65 / 24 |
| saved_keyoff | 6.63 +- 0.06 | 6.61 +- 0.05 | -0.02 | 65 / 24 | 65 / 24 |
| saved_interp_x0.5 | 7.11 +- 0.09 | 7.11 +- 0.10 | -0.01 | 65 / 24 | 65 / 24 |
| saved_interp_x2 | 8.28 +- 0.06 | 8.31 +- 0.05 | +0.02 | 65 / 24 | 65 / 24 |
| corrupt_noise_s | 4.55 +- 0.07 | 4.53 +- 0.06 | -0.01 | 65 / 24 | 65 / 24 |
| stale10 | 7.96 +- 0.05 | 7.98 +- 0.05 | +0.02 | 65 / 24 | 65 / 24 |
| corrupt_reset_b | 12.78 +- 0.02 | 12.72 +- 0.04 | -0.06 | 65 / 24 | 65 / 24 |
| corrupt_zero_s | 16.81 +- 0.08 | 16.85 +- 0.05 | +0.04 | 65 / 24 | 65 / 24 |
| cold | 20.14 +- 0.06 | 20.17 +- 0.08 | +0.03 | 65 / 24 | 65 / 24 |

### test, [0, 20] min max |e|

| policy | submitted | new | difference of the means | events submitted (n_events / n_seg) | events new (n_events / n_seg) |
|---|---|---|---|---|---|
| continuous | 2.41 +- 0.06 | 2.37 +- 0.03 | -0.04 | 7 / 7 | 7 / 7 |
| saved_interp | 3.73 +- 0.15 | 3.69 +- 0.15 | -0.05 | 7 / 7 | 7 / 7 |
| saved_keyon | 5.57 +- 0.14 | 5.55 +- 0.14 | -0.02 | 7 / 7 | 7 / 7 |
| saved_keyoff | 8.53 +- 0.17 | 8.43 +- 0.10 | -0.10 | 7 / 7 | 7 / 7 |
| saved_interp_x0.5 | 7.09 +- 0.18 | 7.08 +- 0.18 | -0.01 | 7 / 7 | 7 / 7 |
| saved_interp_x2 | 7.93 +- 0.09 | 7.97 +- 0.08 | +0.04 | 7 / 7 | 7 / 7 |
| corrupt_noise_s | 3.78 +- 0.13 | 3.73 +- 0.13 | -0.06 | 7 / 7 | 7 / 7 |
| stale10 | 6.27 +- 0.02 | 6.32 +- 0.02 | +0.05 | 7 / 7 | 7 / 7 |
| corrupt_reset_b | 13.05 +- 0.29 | 12.95 +- 0.29 | -0.10 | 7 / 7 | 7 / 7 |
| corrupt_zero_s | 15.99 +- 0.11 | 16.00 +- 0.07 | +0.01 | 7 / 7 | 7 / 7 |
| cold | 19.26 +- 0.09 | 19.27 +- 0.11 | +0.01 | 7 / 7 | 7 / 7 |

## 2. Counts

| count | submitted | new | difference |
|---|---|---|---|
| standstills | 37 | 37 | +0 |
| sessions with a standstill | 24 | 24 | +0 |
| standstills with data after key-on | 24 | 24 | +0 |
| test events scored in the windows, per seed (the record's 'scorable test events') | 7 | 7 | +0 |
| test events scored at key-on, per seed | 9 | 9 | +0 |

## 3. Numbers quoted in the text

| number | unit | submitted | new | difference |
|---|---|---|---|---|
| cold restart, train/val key-on |e|, mean over seeds | K | 19.33 | 19.33 | +0.00 |
| cold restart, train/val key-on |e|, largest event (seg_max) | K | 53.05 | 53.05 | +0.00 |
| off-time x0.5 minus saved (c), train/val [0, 20] min max, difference of the table means | K | 2.61 | 2.61 | +0.00 |
| off-time x2 minus saved (c), train/val [0, 20] min max, difference of the table means | K | 3.78 | 3.81 | +0.03 |
| s x U(0.8, 1.2) (mean of 5) minus saved (c), train/val [0, 20] min max, difference of the table means | K | 0.04 | 0.04 | +0.00 |
| saved (c) beats cold, share of all (model, event) pairs ([0, 20] min max) | % (difference in points) | 92.1 | 92.6 | +0.5 |
| saved (c), number of (model, event) pairs | count | 216 | 216 | +0 |
| saved (c), Delta_max (cumulative rule) | min | 119.8 | 119.8 | +0.0 |
| saved (b) key-on values beats cold, share of all (model, event) pairs | % (difference in points) | 100.0 | 100.0 | +0.0 |
| saved (b), train/val [0, 20] min max under-prediction, mean over seeds | K | 3.47 | 3.48 | +0.01 |
| saved (c), train/val [0, 20] min max under-prediction, mean over seeds | K | 2.43 | 2.44 | +0.02 |
