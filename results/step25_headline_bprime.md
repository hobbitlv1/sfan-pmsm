# Step 25: fold B' of the headline form under the declared start (f0-rest)

Read once on host `windows-pc`, by `scripts/25_headline_bprime_read.py read`; the read marker `reports/step25_headline_bprime.read.json` was written before the first metric file was opened. Runs `sfan__v3d-rpos__B_prime__oracle__dg-slew1__s{0,1,2}` in `reports/runs_minep800`, initializers `<run>__dense5-sp-rest` in `reports/runs_minep800/_step11_f0`, evaluation folders `sfan__v3d-rpos__B_prime__oracle-f0rest__dg-slew1__s{0,1,2}`. Test sessions 65 and 72. Mean +- sd over the three seeds, population form (ddof 0).

## 1. The numbers

| number | seed 0 | seed 1 | seed 2 | mean +- sd |
| --- | ---: | ---: | ---: | ---: |
| four-target MSE at 0.25 Hz [K^2] (the published metric) | 0.792 | 0.808 | 0.824 | 0.808 +- 0.013 |
| four-target worst case at 0.25 Hz [K] | 4.61 | 4.71 | 5.08 | 4.80 +- 0.20 |
| rotor MSE at 2 Hz [K^2] | 0.66 | 0.74 | 0.89 | 0.76 +- 0.09 |
| rotor worst case at 2 Hz [K] | 4.47 | 4.44 | 4.27 | 4.40 +- 0.09 |
| four-target MSE at 2 Hz [K^2] | 0.800 | 0.816 | 0.832 | 0.816 +- 0.013 |
| four-target worst case at 2 Hz [K] | 4.69 | 4.99 | 5.37 | 5.02 +- 0.28 |
| window protocol, re-initialized in every window by f0-rest: four-target MSE [K^2] | 0.714 | 0.893 | 0.881 | 0.829 +- 0.082 |
| window protocol, re-initialized in every window by f0-rest: four-target worst case [K] | 6.57 | 6.44 | 7.70 | 6.90 +- 0.57 |
| window protocol, free run from the lsq start at t = 0 scored on the same windows: four-target MSE [K^2] | 0.751 | 0.760 | 0.771 | 0.761 +- 0.008 |
| window protocol, free run from the lsq start at t = 0 scored on the same windows: four-target worst case [K] | 4.61 | 4.71 | 5.08 | 4.80 +- 0.20 |

## 2. Verdicts against the published models

| cell | this work, m +- s | published P (spread p) | margin P - m | verdict |
| --- | --- | --- | --- | ---: |
| MSE (four targets, 0.25 Hz) | 0.808 +- 0.013 | pfNDM 0.903 (+- 0.13) | 0.0953 | **point** |
| worst case (four targets, 0.25 Hz) | 4.80 +- 0.20 | complexNDM 5.63 (+- 0.63) | 0.829 | **lower** |
| window protocol | 0.829 +- 0.082 / 6.90 +- 0.57 | pfNDM (its own window protocol) 0.903 / 6.59 | - | **none** |

Rule, on the unrounded m and s and P as printed, margin = P - m: the window protocol is "none" before any margin is computed; |margin| <= s is "tie" (precedence over the rules below); margin > s is "point" if margin <= p, else "lower"; margin < -s is "higher".

## 3. Cross-check: seeds 1 and 2 against the size ladder's reference rung (2 Hz)

Status: **MATCH** (source: reports/step17_size_ladder.json). A value matches when it lies within half a unit of the last decimal the ladder prints for it.

| seed | number | ladder | this read | abs diff | tolerance | result |
| ---: | --- | --- | ---: | ---: | ---: | --- |
| 1 | rotor MSE at 2 Hz [K^2] | 0.74 | 0.74 | 1.97e-06 | 0.005 | MATCH |
| 1 | rotor worst case at 2 Hz [K] | 4.44 | 4.44 | 7.63e-06 | 0.005 | MATCH |
| 1 | four-target MSE at 2 Hz [K^2] | 0.816 | 0.816 | 1.07e-07 | 0.0005 | MATCH |
| 1 | four-target worst case at 2 Hz [K] | 4.99 | 4.99 | 0.00e+00 | 0.005 | MATCH |
| 2 | rotor MSE at 2 Hz [K^2] | 0.89 | 0.89 | 1.00e-06 | 0.005 | MATCH |
| 2 | rotor worst case at 2 Hz [K] | 4.27 | 4.27 | 3.81e-06 | 0.005 | MATCH |
| 2 | four-target MSE at 2 Hz [K^2] | 0.832 | 0.832 | 3.26e-07 | 0.0005 | MATCH |
| 2 | four-target worst case at 2 Hz [K] | 5.37 | 5.37 | 0.00e+00 | 0.005 | MATCH |

## 4. Definitions and provenance

* Numbers from the evaluation folders: `thermal.eval.ensemble.headline_row(metrics.json['splits'], split)` with split `test` (2 Hz) and `test@0.25Hz` (non-overlapping 8-sample block means of label and prediction, `thermal.eval.metrics.decimate_mean`); MSE pooled over the sessions (sample-weighted), four-target MSE pooled over the four targets, worst case = the raw L-inf (max over sessions, and over targets for four targets). Seed statistics: `11_start_rule.ms` (numpy, ddof 0).
* Window protocol: `11_start_rule.window_session` with the machinery of `scripts/09_pfndm_protocol.py`, stride 1 block, 16 context blocks, 128 scored blocks, f0-rest evaluated inside every window from the block mean of the block before the window and the inputs at its first step; the free run is one run from the lsq start at t = 0 scored on the same windows; `09_pfndm_protocol.pooled_metrics` per seed over both sessions, `09_pfndm_protocol.mean_std` over the seeds (ddof 0). Windows per session: 65: 4868, 72: 1769.

| seed | model.pt MD5 | f0.pt SHA-256 |
| ---: | --- | --- |
| 0 | 52c8b798a1af79abf9208f4cb13a0947 | c06a5dc4763747f32042810f667162afcd3542353d8cc5d0f559fb921a20a737 |
| 1 | faf990960bdf84c4b12fe9edca1d3789 | 497ab8b55193567a9d4611bc007490651cb10fbbd9d5a1dafb9a0bb5c59e7a04 |
| 2 | 38bd5fead5587776bca0643ec3db07ea | b39d4440bdc7cab333ef1d8a0d439d6ef1329ea2f5f2fe00755516477fc32cc5 |

