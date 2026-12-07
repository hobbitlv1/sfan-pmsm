# SFAN v3d — Scheduled Foster Networks for Sensorless Magnet Temperature Estimation in PMSM Drives

Official code, pretrained checkpoints, and portable C99 microcontroller implementation for:

> **Scheduled Foster Networks for Sensorless Magnet Temperature Estimation in PMSM Drives**  
> Niks Kordjukovs ([ORCID 0009-0001-4603-8739](https://orcid.org/0009-0001-4603-8739)) and Danilo Pietro Pau ([ORCID 0000-0003-1585-2313](https://orcid.org/0000-0003-1585-2313))  
> *Symmetry* **2026**, *18*(12), 2063 · [Article (MDPI)](https://www.mdpi.com/2073-8994/18/12/2063) · [DOI: 10.3390/sym18122063](https://doi.org/10.3390/sym18122063)

SFAN v3d is a **1,355-parameter** physics-structured thermal network for sensorless permanent-magnet synchronous motor (PMSM) rotor and stator temperature estimation from standard traction-inverter control signals at $`T_s = 0.5\text{ s}`$ (2 Hz). It combines a Hammerstein loss stage (parameter-free $`i_s^2`$ copper anchor + 5 bounded core-loss channels), an 8-mode exact zero-order-hold (ZOH) Foster lag bank with bounded factor-2 speed/coolant pole scheduling, a unit-DC-gain coolant/ambient sink readout, and a low-pass-filtered ±10 K bounded residual head. On a **NUCLEO-N657X0-Q** (STM32N6 Cortex-M55 at 600 MHz), the complete portable C99 estimator runs in **0.066 ms per step** using **13,458 bytes** of code + constants and **608 bytes** of state RAM.


The result records and tables of the article are in [`results/`](results/README.md). The pre-registration record of its fifteen pre-registered questions is [`PREREGISTRATION.md`](PREREGISTRATION.md).

---

## Quick Start: Two Ways to Reproduce

This repository works **both** through a single automatic launcher **and** as copy-and-paste manual commands on macOS, Linux, and Windows (Python >= 3.11).

### Option A — One-Command Automatic Launcher (Recommended)

The launcher creates an isolated `.sfan-therm` virtual environment, installs the pinned environment of the article (`requirements.txt`) and the editable `thermal` package, and runs the requested workflow automatically.

**macOS / Linux:**
```bash
git clone https://github.com/hobbitlv1/sfan-pmsm.git
cd sfan-pmsm

# 1. Zero-dataset verification (~20 s): checkpoint SHA-256 hashes, unit tests,
#    and portable C99 firmware compile + ONNX weight check
./launch.sh verify

# 2. Download public transfer datasets (RWTH Zenodo + HUST GitHub)
#    and ingest Kaggle Paderborn measures_v2.csv (see Dataset Setup below)
./launch.sh download --datasets paderborn --paderborn-csv /path/to/measures_v2.csv
./launch.sh download --datasets rwth hust

# 3. Score the bundled SFAN v3d checkpoints and check them against the article's headline table
#    (~10 s on CPU; exits non-zero if a value does not agree to the article's printed digits)
./launch.sh eval

# 4. Run everything automatically (doctor -> verify -> eval)
./launch.sh all
```

**Windows (PowerShell / cmd):**
```bat
git clone https://github.com/hobbitlv1/sfan-pmsm.git
cd sfan-pmsm

launch.bat verify
launch.bat download --datasets paderborn --paderborn-csv C:\path\to\measures_v2.csv
launch.bat download --datasets rwth hust
launch.bat eval
launch.bat all
```

### Option B — Copy-As-Is Manual Commands

```bash
# 1. Create virtual environment and install dependencies
python3 -m venv --prompt sfan-therm .sfan-therm
source .sfan-therm/bin/activate            # Windows: .sfan-therm\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .

# 2. Check environment, PyTorch device, C99 compiler, checkpoints, and datasets
python reproduce.py doctor

# 3. Zero-dataset verification (works immediately after clone — no external data needed)
python reproduce.py verify

# 4. Live evaluation of bundled checkpoints, checked against the article (requires Paderborn measures_v2.csv)
python reproduce.py eval

# 5. Retrain from scratch (quick 1-seed check or full headline 3-fold x 3-seed matrix);
#    run folders go to reports/runs_retrained/, never over the bundled models
python reproduce.py train --mode quick
python reproduce.py train --mode headline
```

---

## Headline Results Summary

Headline Paderborn checkpoint metrics below can be verified live on CPU in ~10 seconds using `python reproduce.py eval` (with bundled trained weights in `checkpoints/`).

### 1. Paderborn Public Benchmark (Headline Form `v3d-rpos`, 1,355 Parameters, 3 Seeds)

| Protocol / Fold | Metric | Best Published Comparator | SFAN v3d (`f0-rest` start) | SFAN v3d (`lsq` start, 95% seed CI) | SFAN v3d (`cold` start) |
|---|---|---:|---:|---:|---:|
| **Fold C** (2 Hz, 5 test sessions) | Rotor MSE [K²] | 2.2 (GRU & TNN, 2024) | **0.49 ± 0.05** | 0.81 [0.64, 0.98] | 7.88 ± 0.20 |
| **Fold C** | Rotor Max \|e\| [K] | 4.1 (GRU, 2024) | **3.25 ± 0.23** | 7.02 [3.10, 10.94] | 30.53 ± 0.06 |
| **Fold C** | 4-Target MSE [K²] | 1.15 (GRU, 2024) | **0.58 ± 0.05** | 0.69 [0.53, 0.85] | 2.64 ± 0.08 |
| **Fold C** | 4-Target Max \|e\| [K] | 5.46 (GRU, 2024) | 5.05 ± 0.42 | 7.47 [5.41, 9.53] | 30.53 ± 0.06 |
| **Fold A'** (2 Hz, 3 test sessions) | Rotor MSE [K²] | 3.77 (OLTEM, 2025) | **1.07 ± 0.05** | 1.03 [0.86, 1.20] | 1.60 ± 0.08 |
| **Fold A'** | Rotor Max \|e\| [K] | 5.7 (OLTEM, 2025) | **5.52 ± 0.15** | 5.51 [5.04, 5.97] | 9.67 ± 0.41 |
| **Fold A'** | 4-Target MSE [K²] | 2.68 (OLS loss features) | **0.95 ± 0.04** | 0.96 [0.85, 1.07] | 1.22 ± 0.02 |
| **Fold A'** | 4-Target Max \|e\| [K] | 5.84 (TNN small) | **5.55 ± 0.19** | 5.56 [4.89, 6.22] | 12.16 ± 0.15 |
| **Fold B'** (0.25 Hz block, 2 test sessions) | 4-Target MSE [K²] | 0.903 ± 0.13 (pfNDM) | 0.808 ± 0.013 | 0.776 [0.758, 0.795] | 1.47 ± 0.01 |
| **Fold B'** | 4-Target Max \|e\| [K] | 5.63 ± 0.63 (complexNDM) | **4.80 ± 0.20** | 4.80 [4.18, 5.42] | 10.27 ± 0.17 |

*Note on protocol transparency (as disclosed in the article):*
- **Fold C** is the development fold: the architecture and the training recipe were designed with its test set visible.
- **Folds A' and B'** are comparison folds whose configuration was fixed before their runs. **Fold D** is the least-touched confirmation fold, read once per pre-registered question.
- **The headline form shown here** (`v3d-rpos`, non-negative copper residues) was fixed with test numbers of both forms known: it had already been read on folds C, A', B' and D under the `lsq` and `cold` starts, on fold D under the declared start, and on C, A' and B' under the declared start as a rung of the size ladder. It was chosen on the sign condition of the architecture, not on a number, and the one result not known at that point (fold B' under the declared start) was read once.
- The `lsq` brackets are 95% intervals over the three seeds.
- On Fold B', the 0.808 K² point margin lies inside pfNDM's published ±0.13 K² seed spread.

### 2. Warm-Restart Cooldown Without a Key-On Sensor

Using SFAN's diagonal linear Foster structure, saving the 73 state floats at key-off allows closed-form single-step advance across any parked duration of $`N`$ steps ($`s_{k,j,t_0+N} = a_{k,\text{off}}^N s_{k,j,t_0}`$).

The numbers are for the bench standstills inside the sessions (coolant loop running, which is not a vehicle key-off), for the headline models of folds C, A' and B', as mean ± sd over three seeds. The unit is a pair of a model and a standstill. Most pairs lie in training or validation sessions of the scoring model; only 7 pairs scored in windows (9 at key-on) are test pairs.

| Restart policy | Key-on \|e\| [K], train/val (102 pairs, 37 standstills) | First-20-min max \|e\| [K], train/val (65 pairs, 24 standstills) | First-20-min max \|e\| [K], test (7 pairs) |
|---|---:|---:|---:|
| Continuous run through the standstill (reference) | 1.01 ± 0.04 | 2.10 ± 0.06 | 2.37 ± 0.03 |
| **Stored state, boundary interpolated** (`saved_interp`, the declared variant) | **3.08 ± 0.06** | **4.50 ± 0.07** | **3.69 ± 0.15** |
| Cold restart | 19.33 ± 0.02 | 20.17 ± 0.08 | 19.27 ± 0.11 |

### 3. Embedded Microcontroller Footprint

| Target & Measurement | Scope | Step Time | Cycles | Code + Constants / Flash | RAM / State | Max Diff vs. Python Ref |
|---|---|---:|---:|---:|---:|---:|
| **NUCLEO-N657X0-Q** (Cortex-M55 @ 600 MHz, internal RAM) | Complete portable C99 estimator (`firmware/sfan`) | **0.066 ms** (median) | 39,370 | **13,458 B** | **608 B** state (+ 488 B stack) | **1.9e-6 K** (363,244 steps) |
| **STM32N6570-DK** (Cortex-M55 @ 800 MHz, ST Edge AI Core 4.1.0) | Exported float32 ONNX cell (CPU path) | **0.060 ms** | 47,602 | **12,206 B** | **652 B** | 6.7e-6 K |
| **15 MCU Boards** (Cortex-M4 / M33 / M7 / M55 / Stellar E, 84–800 MHz) | Exported float32 ONNX cell (CPU path) | 0.035–0.27 ms | 19,428–47,602 | 12.1–12.3 kB | 652 B | Float32 exact |

---

## Dataset Setup & Provenance

Raw third-party datasets are **not** re-hosted in this repository; each comes from its official public archive, and the SHA-256 of every source file is recorded when it is read (the `columns.json` of each processed dataset under `data/processed/`). The recorded hash is for your own comparison; the loaders do not compare it with a stored value.

| Dataset | Role in Paper | Public Source & License | Exact Local Placement | Automatic Support |
|---|---|---|---|---|
| **Paderborn PMSM** (`measures_v2.csv`, v3, 69 sessions, 185 h @ 2 Hz) | Primary benchmark (Folds `C`, `A'`, `B'`, `D`, restarts, ablations) | [Kaggle `wkirgsn/electric-motor-temperature` v3](https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature) (Kirchgässner et al., CC BY-SA 4.0) | `data/raw/measures_v2.csv` | `reproduce.py download --datasets paderborn --paderborn-csv /path/to/measures_v2.csv` (or via configured `kaggle` CLI) |
| **RWTH Aachen 48 V PMSM** (38 cycles @ 1 Hz) | Cross-motor transfer (Section 4) | [Zenodo `10.5281/zenodo.15599966`](https://doi.org/10.5281/zenodo.15599966) (Ramones et al., 2025, CC BY 4.0) | `data/raw/ramones2025_drivecycles/*.csv` | Fully automatic via `reproduce.py download --datasets rwth` |
| **HUST 48-slot IPMSM** (16 sessions, 13 temps @ 1 Hz) | Cross-motor transfer (Section 4) | [GitHub `Zirui24/lptn_informed_LSTM`](https://github.com/Zirui24/lptn_informed_LSTM) (Liu et al., IEEE TPEL 2024, MIT) | `data/raw/liu2024_lptn_lstm/*.csv` | Fully automatic via `reproduce.py download --datasets hust` |

### Processed Cache Contract (`data/processed/`)

Running `scripts/00_audit_data.py` (invoked automatically by `reproduce.py download`) parses `measures_v2.csv` with explicit numeric dtypes and builds:
- `data/processed/profiles.npz` — 69 contiguous `float32` arrays (`p002` … `p081`), fixed 12-column contract: `[u_d, u_q, i_d, i_q, motor_speed, coolant, ambient, torque, pm, stator_winding, stator_tooth, stator_yoke]`. Bench `torque` is **never** passed as a model input.
- `data/processed/columns.json` — source CSV size, `mtime_ns`, and SHA-256 provenance.
- `data/processed/splits.json` — exact session splits and 5-fold hour-balanced CV groups.
- `data/processed/stats_<fold>.json` — training-only max-abs scaling constants per fold.
- `data/processed/peaks.json` — ±5 min rotor peak masks (prominence ≥ 5 K).

---

## Minute-Detail Technical Specification

### 1. Input Features (14 Channels) & Causal De-Glitch

Raw ECU inputs are the 7 signals $`[u_d, u_q, i_d, i_q, n, T_c, T_a]`$. Before feature extraction, coolant $`T_c`$ and ambient $`T_a`$ pass through a causal slew-rate de-glitch filter capped at **1.0 K per 0.5 s step** (`DeglitchSpec(mode="slew", max_step_k=1.0)`, `thermal/data/features.py`). Targets are never modified.

From the 7 raw inputs, SFAN builds 14 max-abs normalized features $`\phi_t`$:
1. $`i_d`$, $`i_q`$, $`u_d`$, $`u_q`$, $`n`$ (signed currents, voltages, speed)
2. $`i_s^2 = i_d^2 + i_q^2`$, $`u_s^2 = u_d^2 + u_q^2`$, $`n^2`$, $`\lvert n \rvert\,u_s`$
3. $`p_{\text{el}} = \frac{3}{2}(u_d i_d + u_q i_q)`$
4. Flux proxies $`\psi_q = \frac{u_d \omega}{\omega^2 + \omega_0^2}`$ and $`\psi_d = \frac{u_q \omega}{\omega^2 + \omega_0^2}`$ with $`\omega = 2\pi n / 60`$ and $`\omega_0 = \omega(300\text{ rpm})`$
5. $`T_c`$, $`T_a`$

### 2. SFAN v3d Architecture (1,355 Parameters, 73 State Floats)

Implemented in `src/thermal/models/sfan.py` (Python/PyTorch) and `firmware/sfan/` (portable C99):

| Block | Mathematical Form | Params | State Floats |
|---|---|---:|---:|
| **Loss Stage (Hammerstein)** | $`P_{1,t} = i_{s,t}^2`$ (copper anchor, 0 params); $`P_{2:6,t} = \sigma(W_2\tanh(W_1\phi_t + b_1) + b_2) \in (0,1)^5`$ (`14 -> 16 -> 5`) | 325 | — |
| **Ordered Nominal Poles** | $`\ln\tau_{0,k} = \ln\tau_{\text{floor}} + \sum_{i=1}^k \mathrm{softplus}(\delta_i)`$, $`K = 8`$, $`\tau_{\text{floor}} = 10\text{ s}`$ | 8 | — |
| **Bounded Factor-2 Schedule** | $`g_{k,t} = \tanh(V[\lvert n_t \rvert, n_t^2, T_{c,t}]^\top + d)_k \in (-1,1)`$, $`\tau_{k,t} = \tau_{0,k}\cdot 2^{g_{k,t}}`$, $`a_{k,t} = e^{-T_s/\tau_{k,t}}`$ | 32 | — |
| **Effective Boundary Sink** | $`T_{b,t} = T_{c,t} + \sigma(\eta)(T_{a,t} - T_{c,t})`$ (learns ≈81% coolant / 19% ambient) | 1 | — |
| **Strictly Proper Foster Bank** | Delayed injection ($`z^{-1}`$): $`s_{k,j,t} = a_{k,t} s_{k,j,t-1} + (1 - a_{k,t}) P_{j,t-1}`$; $`b_{k,t} = a_{k,t} b_{k,t-1} + (1 - a_{k,t}) T_{b,t-1}`$ | 0 | 48 (`s`) + 8 (`b`) + 7 (pending inputs) |
| **Unit-DC-Gain Readout** | $`\pi_{o,k} = \mathrm{softmax}(\mathrm{logits}_o)_k`$; $`R_{o,k,1} = \mathrm{softplus}(\cdot) \ge 0`$ in headline `v3d-rpos` (unconstrained in signed `v3d`) | 224 (32 π + 192 R) | — |
| **Bounded ±10 K Head** | $`r_t = 10\tanh(\mathrm{MLP}([\phi_t, \mathrm{tokens}_{t-1}]))`$ (`70 -> 10 -> 5`), smoothed with $`\tau_c = 10\text{ s}`$ into $`\bar{c}_{o,t}`$ | 765 | 5 (`c̄`) + 5 (pending `r`) |
| **Total** | $`\hat{T}_{o,t} = \sum_k \pi_{o,k} b_{k,t} + \sum_{k,j} R_{o,k,j} s_{k,j,t} + \bar{c}_{o,t}`$ | **1,355** | **73 floats** |

### 3. Exact Fold Definitions (`configs/data.yaml`)

| Fold | Benchmark Protocol | Test Sessions | Validation Sessions | HPO Session | Training Sessions |
|---|---|---|---|---|---|
| **`C`** | Kirchgässner 2024 Dissertation | `[16, 20, 48, 53, 60]` | `[71]` | `[58]` | Remaining 62 sessions |
| **`A'`** | TNN / OLTEM Protocol | `[60, 62, 74]` | `[58, 65, 72]` | `[]` | Remaining 63 sessions |
| **`B'`** | pfNDM / complexNDM Protocol (0.25 Hz block) | `[65, 72]` | `[58]` | `[]` | Remaining 66 sessions |
| **`D`** | Confirmation fold | `[11, 18, 32, 41, 46, 47, 64, 73]` | `[71]` | `[58]` | Remaining 59 sessions |

### 4. Training Loss (`configs/loss/v1.yaml`) & Start Rules

- **Peak-aware loss `V1` (`configs/loss/v1.yaml`):** Multi-target MSE (target weights `[1.0, 0.3, 0.3, 0.3]` for `[pm, stator_winding, stator_tooth, stator_yoke]`) plus a top-2% peak-error term (`lambda2 = 0.1`, `topk_frac = 0.02`, excluding 2 K label spikes) and physical-limit feature scaling (`features.PHYSICAL_LIMITS`: $`U = 135\text{ V}`$, $`I_{dq} = 320\text{ A}`$, $`I_s = 370\text{ A}`$, $`n = 6{,}500\text{ rpm}`$, $`T_c = 120^\circ\text{C}`$, $`T_a = 50^\circ\text{C}`$).
- **Start rules evaluated without retraining:**
  - `f0-rest` (declared headline start): 443-parameter initializer evaluated once at $`t = 0`$ from measured initial temperatures + operating point (`src/thermal/models/sfan_init.py`).
  - `lsq` (`oracle-lsq`): closed-form least-squares fit of the 8 boundary states $`b_k`$ to the initial measured temperatures (loss states initialized at zero).
  - `cold`: all boundary states set to $`T_b(0)`$, all loss states zero (no key-on temperature measurements).
  - `saved_interp` (warm restart): exact closed-form $`a_{k,\text{off}}^N`$ advance of stored key-off states across parked standstill intervals.

---

## Experiment Reproduction Map

| Experiment | Description | Command | Output |
|---|---|---|---|
| **Data Audit & Splits** | Session splits, scaling stats, peak masks | `python scripts/00_audit_data.py` | `data/processed/` |
| **Headline Benchmark** | Multi-fold comparison (`C`, `A'`, `B'`) | `python reproduce.py eval` | `reproduced_headline.json` |
| **Start Rules** | Start-rule comparison (`f0-rest`, `lsq`, `cold`, `saved`) | `python scripts/11_start_rule.py <stage>` / `python scripts/15_f0_rest.py <stage>` | `reports/` (generated) |
| **Ablations** | Pole schedule, ZOH, Hammerstein vs. Wiener, $`K`$, $`J`$, `nocorr`, `rpos` | `bash scripts/02b_run_matrix.sh` & `python scripts/02b_collect_results.py` | `reports/` (generated) |
| **Baselines (GRU / LSTM / TCN / TNN / LPTN-EKF)** | Retrained comparators & size ladder | `python scripts/16_gru_baseline.py`, `scripts/24_lptn_ekf.py`, `scripts/17_size_ladder.py` | `reports/` (generated) |
| **Warm Restarts (headline form, the table above)** | Parked cooldown & corrupted-state stress tests on the nine headline checkpoints | `python scripts/25_headline_restart.py check` then `run` | `reports/step25_headline_restart.*` (generated) |
| **Warm Restarts (signed form)** | The same study on the signed-residue models | `python scripts/15_saved_state.py run` | `reports/` (generated) |
| **Conformal & Margin Bounds** | Coverage & predictive derating intervals | `python scripts/05_version_q.py` | `reports/` (generated) |
| **Transfer (RWTH & HUST)** | Retraining & anchoring on two external motors | `python scripts/12_transfer.py` / `scripts/18_rwth_anchoring.py` / `scripts/20_rwth_oof.py` | `reports/` (generated) |
| **ONNX Export & Quantization Ladder** | FP32 / INT8 / W8A16 / dithered exports | `python scripts/07_export_sfan.py` / `scripts/17_quant_ladder.py` | `reports/export/` |
| **Portable C99 & NUCLEO-N657X0-Q** | On-target cycle counts & bit-level replay (`< 1.9e-6 K`) | `make -C firmware/sfan host MODEL=v3d_rpos_s0` & `python scripts/23_board_replay.py` | `firmware/sfan/` |

---

## Where the Scripts Find the Models

The trained models are tracked under `checkpoints/`, but the scripts under `scripts/` read run folders under `reports/runs` and `reports/runs_minep800`, the folders in which the runs were made. The first time the `thermal` package is imported (by any script, by `reproduce.py`, or by the tests), every bundled run folder is copied to that place:

| Bundled group | Folds | Copied to |
|---|---|---|
| `headline_v3d_rpos` | C, D | `reports/runs/<run>` |
| `headline_v3d_rpos` | A', B' (trained with `--min-epochs 800`) | `reports/runs_minep800/<run>` |
| `signed_v3d` | C, A', B' | `reports/runs/<run>` |
| `crossval_v3d_rpos` | C (cross-validation groups 0 to 4) | `reports/runs/<run>` |
| `f0_start_rules` | C, D | `reports/runs/_step11_f0/<run>` |
| `f0_start_rules` | A', B' | `reports/runs_minep800/_step11_f0/<run>` |

A folder that already exists is never written to, every copied file is checked against `checkpoints/manifest.json`, and `reports/` is git-ignored. `python reproduce.py stage` does the same step by hand and prints what it did; `SFAN_NO_AUTOSTAGE=1` switches the automatic copy off (the rule is in `src/thermal/release.py`).

Only what is bundled can be found this way. On a fresh clone with the Paderborn data prepared:

| Runs from the bundled models | Additional inputs required |
|---|---|
| `reproduce.py eval` (the headline table) | `scripts/25_headline_tables.py plan`, `25_headline_retrained.py selfcheck`, `25_headline_tallies.py selfcheck`, `25_headline_bound.py selfcheck`: stored result records under `reports/`, staged via `python reproduce.py records` |
| `scripts/25_headline_restart.py check`, `run`, `report` (the restart table above; about 2.5 min on a laptop CPU) | `scripts/25_headline_bprime_read.py` and the `collect` stages of the table collectors: per-session prediction archives (`preds.npz`) and full run directories generated by training |
| `scripts/25_headline_residuals.py check`, `run` (restart windows and residual analysis on the fourteen headline checkpoints; about 1.5 min) | `scripts/26_standstill_constants.py`: ONNX exports of seeds 1 and 2 (producible via `scripts/23_export_checkpoint.py`) |
| `scripts/25_headline_bound.py check`, `heads`, `read` (fits the fourteen 11-parameter margin heads first, about 10 s each, then reads the upper bound) | `scripts/25_headline_identity_check.py`: a second local run directory for cross-run comparison |
| The `compare` stage of the residual and bound scripts against `results/`: `25_headline_residuals.py compare --report results/step15_residuals.md` and `25_headline_bound.py compare --submitted results/step5b_q.json --submitted-transfer results/step9a_tables.json` | Every baseline, size-ladder and transfer script: its own training runs |
| `scripts/15_saved_state.py run` (the restart study on the signed form), `scripts/23_export_checkpoint.py` (ONNX cell, constants header and C test vectors, byte-identical to `reports/export/`), the host replay of `scripts/23_board_replay.py`, and the whole test suite | |

`scripts/25_headline_restart.py run` and the other `read` stages are made once: they refuse to run again while their marker and record files lie under `reports/`. `python reproduce.py records` puts the markers of the article's reads there, so make your own reads in a fresh clone, before that command (see `results/README.md`). `scripts/25_headline_quant.py` runs only in a second copy of the repository marked for it, by design (see its docstring).

A script that misses something stops and names the run folder or record it misses. Train the missing runs first (`scripts/02b_train_sfan.py`, `scripts/16_gru_baseline.py`, `scripts/12_transfer.py` and the matrix files beside them), or pass your own run folders with the script's `--runs-root` option.

---

## Portable C99 & Microcontroller Reproduction (`firmware/sfan/`)

The entire SFAN v3d estimator (front-end scaling, causal de-glitch, state tokens, 1,220-weight float32 neural cell, scheduled poles, delayed-injection double-precision state update, and Foster readout) is implemented in standalone ANSI/C99 with zero dynamic allocation and zero vendor dependencies.

### Compile & Verify on Any POSIX Host (macOS / Linux, ~5 seconds)

```bash
# Build host replay servers for both signed (v3d_s0) and headline (v3d_rpos_s0) models
make -C firmware/sfan host MODEL=v3d_s0
make -C firmware/sfan host MODEL=v3d_rpos_s0

# Verify generated C weight headers match the exported ONNX cells byte-for-byte
python scripts/23_firmware_gen.py --model v3d_s0 --check
python scripts/23_firmware_gen.py --model v3d_rpos_s0 --check

# Run full host-C vs. Python numerical equivalence tests (< 2e-6 K)
pytest -q tests/test_firmware_host.py
```

For flashing and cycling on an **STM32N6570-DK** or **NUCLEO-N657X0-Q** board (Arm GNU Toolchain 13.3 + STM32CubeN6 HAL downloaded from ST), see the step-by-step hardware instructions in [`firmware/README.md`](firmware/README.md) and [`firmware/n6570dk/BOARD_SESSION.md`](firmware/n6570dk/BOARD_SESSION.md).

---

## Repository Structure

```text
.
├── launch.sh / launch.bat       # Automatic one-command setup & reproduction launchers (.sfan-therm venv)
├── reproduce.py                 # Unified CLI: doctor | stage | records | download | verify | eval | train | all
├── pyproject.toml               # Cross-platform package metadata (installable via pip install -e .)
├── requirements.txt             # The pinned environment of the article (Python 3.11, PyTorch 2.10.0, NumPy 2.4.2)
├── LICENSE                      # CC BY-NC-SA 4.0 License (STMicroelectronics SRL)
├── CITATION.cff                 # GitHub citation metadata (Symmetry 2026, 18(12), 2063)
├── PREREGISTRATION.md           # The fifteen pre-registered questions, their rules, gates, and result files
├── results/                     # Stored result records and tables of the article (~28 MB) + MANIFEST.json
├── checkpoints/                 # Pretrained SFAN v3d weights (~6 MB total) + SHA-256 manifest.json
│   ├── headline_v3d_rpos/       #   Headline non-negative copper models (Folds C, A', B', D; seeds 0..2)
│   ├── f0_start_rules/          #   443-param f0-rest initializers (20 KB each)
│   ├── crossval_v3d_rpos/       #   Five cross-validation models of the headline form (the fold-C pool, each session held out once)
│   └── signed_v3d/              #   Signed-residue 5-seed models (Folds C, A', B')
├── src/thermal/                 # Core Python library
│   ├── data/                    #   Paderborn, RWTH, HUST loaders, features, splits, peak masks
│   ├── models/                  #   SFAN v3d, exact ZOH scan, f0 initializer, LPTN-EKF, GRU/LSTM/TCN/TNN
│   ├── losses/                  #   Peak-aware V1 loss, asymmetric/DRO/pinball losses
│   ├── train/                   #   Training loops, start rules, transfer runners, deterministic seeding
│   ├── eval/                    #   Metrics, bootstrap CIs, saved-state restarts, conformal calibration
│   └── export/                  #   ONNX export, C header generation, quantization & ORT verification
├── configs/                     # Exact YAML configs for data, models, losses, and exports
├── scripts/                     # Numbered experiment & reproduction scripts (00_audit_data.py .. 26_standstill_*)
│                                #   they read run folders under reports/runs*; see "Where the scripts find the models"
├── tests/                       # Comprehensive pytest suite (architecture, scan, LPTN, export, C99 host)
├── firmware/                    # Portable C99 estimator (sfan/) + STM32N6 / NUCLEO-N657X0-Q replay harness
└── reports/export/              # Reference FP32 ONNX cells, C constants headers, and 10-min test vectors
```

---

## Reproducibility & Determinism Notes

1. **Pretrained checkpoint evaluation (`python reproduce.py eval`)** is deterministic. It fails (non-zero exit) if a three-seed mean does not agree with the article to the article's printed digits. With the pinned environment on macOS arm64 (CPU) the per-seed values equal those of the article's records, which were made on Windows x86_64.
2. **Portable C99 vs. Python equivalence** matches within 1.9e-6 K across all 363,244 replayed steps of the 7-session equivalence gate.
3. **Fresh from-scratch retraining (`python reproduce.py train`)** fixes Python, NumPy, and PyTorch random seeds (`thermal/train/seed.py`) and writes to `reports/runs_retrained/`. On another operating system, processor, or CUDA/PyTorch version a retrained model can differ from the bundled one in its last digits; how large that difference is has not been measured across platforms.
4. **Environment.** `requirements.txt` pins the versions the article used. Other versions may work (floors in `pyproject.toml`) but are untested: the golden-file tests then compare within a tolerance instead of bit for bit.

---

## Citation

If you use this code, pretrained checkpoints, or result records, please cite:

> Kordjukovs, N.; Pau, D.P. Scheduled Foster Networks for Sensorless Magnet Temperature Estimation in PMSM Drives. *Symmetry* **2026**, *18*(12), 2063. https://doi.org/10.3390/sym18122063 ([MDPI link](https://www.mdpi.com/2073-8994/18/12/2063))

```bibtex
@article{kordjukovs2026sfan,
  author         = {Kordjukovs, Niks and Pau, Danilo Pietro},
  title          = {Scheduled Foster Networks for Sensorless Magnet Temperature Estimation in {PMSM} Drives},
  journal        = {Symmetry},
  volume         = {18},
  year           = {2026},
  number         = {12},
  article-number = {2063},
  pages          = {2063},
  url            = {https://www.mdpi.com/2073-8994/18/12/2063},
  issn           = {2073-8994},
  doi            = {10.3390/sym18122063}
}
```
