# Pre-registration record

This file maps the fifteen pre-registered questions of the article
*Scheduled Foster Networks for Sensorless Magnet Temperature Estimation in PMSM Drives*
([*Symmetry* **2026**, *18*(12), 2063](https://www.mdpi.com/2073-8994/18/12/2063), DOI: [`10.3390/sym18122063`](https://doi.org/10.3390/sym18122063); Appendix A, Table A1)
to the configurations, scripts, gates, and recorded result files in this repository.

## Scope of this record

- Each question that touched a test set had its candidate, selection signals, and decision gates fixed in configuration
  and code before the single test read it governs. No candidate was adopted on a test number outside its declared rule.
- This is an authors' pre-registration enforced by once-only read scripts and marker files inside the study workflow,
  not a third-party public registry, as stated in the article.
- The columns "Fixed before the read" and "Read and outcome" reproduce the fifteen rows of Appendix A (Table A1) of the
  article, alongside the code/configuration files and the recorded outputs in [`results/`](results/) (see
  [`results/README.md`](results/README.md)).

## The fifteen questions

| # | Fixed before the read | Code & configuration in this repository | Read and outcome | Result files in `results/` |
|---|---|---|---|---|
| 1 | the lsq start as a comparable rule | `configs/data.yaml`, `configs/model/sfan_v3d.yaml`, `configs/model/sfan_v3d_rpos.yaml`, `configs/loss/v1.yaml`, `src/thermal/models/sfan_init.py`, `scripts/02b_train_sfan.py` | the runs of both variants on C, A', B'. The fold-C design choices were made with its test set visible. | `step2b_tables.md`, `step3_tables.md`, `step9a_tables.md`, `step15_rpos_round2.json`, `step25_headline_tables.md` |
| 2 | a fixed running-start rule and a learned initializer, selected on 876 non-test restarts | `configs/init/f0.yaml`, `scripts/11_start_rule.py` (selection stage writes section 0 of `step11_start_rule.md` without opening test sessions) | one test read, neither adopted | `step11_start_rule.md`, `step11_tables.md`, `step11_tables.json`, `step11_eval.json` |
| 3 | the ablation arms with their selection signals and gates, the ranking of the arms from non-test residuals | `configs/loss/v1-*.yaml`, `src/thermal/train/sfan_runner.py`, `scripts/15_pilot_collect.py`, `scripts/15_test_read.py` | two stages on fold C, one seed for every arm and three seeds for the arms that passed the elimination rule of the one-seed stage, selection on non-test signals (the table of the pre-registered arms in the article) | `step15_pilot_tables.md`, `step15_pilot_tables.json`, `step15_pilot_tables_gpu.md`, `step15_pilot_tables_gpu_ctrl.md`, `step15_test_read_*.json` |
| 4 | fold D, drawn by a seeded rule before any model was scored on it | `configs/data.yaml` (`folds.D`), `src/thermal/data/splits.py` | (no read of its own; read in row 7) | `configs/data.yaml` |
| 5 | the out-of-fold estimate as the primary generalization metric, the larger-sd rule | `configs/data.yaml` (`cv_groups`), `src/thermal/eval/metrics.py`, `scripts/15_confirm_collect.py` | one read at one seed per arm (section "Out-of-Fold Estimate" of the article), nothing adopted on accuracy, its one-seed verdicts superseded by the three-seed reads of rows 9 and 10 | `step15_confirm_oof_rpos.md`, `step15_confirm_oof_rpos.json` |
| 6 | the rest-trained initializer f0-rest as a candidate start rule, with no f0-rest model trained, gates G1-G4 against lsq | `configs/init/f0.yaml` (`dense5-sp-rest`), `scripts/15_f0_rest.py` | single read on C, A', B' of the signed-residue variant: G1 and G2 met, G3 and G4 failed | `step15_f0_rest.md`, `step15_f0_rest_test.json` |
| 7 | the fold-D selection rule D1-D4 on both model variants, with no fold-D run finished | `src/thermal/eval/f0_fold_d.py`, `scripts/15_f0_rest.py`, `scripts/25_headline_bprime_read.py` | two fold-D reads (both variants under lsq, f0-rest against lsq on both variants), D1-D4 met on both variants, so f0-rest is the declared start. The C and A' numbers are those of the reference rung of the size ladder (row 12), the B' numbers those of one read of the three headline runs of that fold under f0-rest. | `step15_confirm_D_v1_rpos.md`, `step15_confirm_D_v1_rpos.json`, `step15_f0_rest_foldD.md`, `step15_f0_rest_foldD.json`, `step17_size_ladder.md`, `step25_headline_bprime.md`, `step25_headline_bprime.json`, `step25_headline_bprime.read.json` |
| 8 | the GRU retrain under this protocol (section "Ablations" of the article) | `configs/model/gru_ref.yaml`, `src/thermal/train/gru_runner.py`, `scripts/16_gru_baseline.py` | single read, nothing to adopt | `step16_gru_baseline.md`, `step16_gru_baseline.json` |
| 9 | the GRU validation search (22 configurations, 18 confirmation runs), the out-of-fold read at three seeds per arm | `configs/model/gru_hpo/`, `configs/model/gru_hpo_best.yaml`, `scripts/16_gru_hpo_select.py`, `scripts/16_gru_collect.py`, `scripts/15_confirm_collect.py` | single reads, nothing to adopt | `step16_gru_hpobest.md`, `step16_gru_hpobest.json`, `step15_confirm_tables.md` |
| 10 | the out-of-fold read with the baseline's three seeds from one recipe (seeds 1-3), verdicts accepted whatever they were | `scripts/15_confirm_collect.py` | single read (section "Out-of-Fold Estimate" of the article), nothing adopted on accuracy | `step15_confirm_tables.md` |
| 11 | the jointly trained initializer: design, four fold-C gates, the fold-D rule | `src/thermal/train/sfan_runner.py`, `scripts/16_f0_joint.py` | single fold-C read, every gate failed, no fold-D run | `step16_f0_joint_pilot.md`, `step16_f0_joint_pilot.json` |
| 12 | the 16-bit quantization ladder, six retrained baseline classes and the size ladder | `configs/model/lstm_ref.yaml`, `configs/model/lstm_hpo/`, `configs/model/tcn_oracle.yaml`, `configs/model/tcn_cold.yaml`, `configs/model/tnn_ref.yaml`, `configs/model/ewma_ols.yaml`, `scripts/17_quant_ladder.py`, `scripts/17_baselines_collect.py`, `scripts/17_static_baselines.py`, `scripts/17_size_ladder.py`, `scripts/17_samples_per_param.py` | one read per rung, class and fold. Nothing adopted (sections "Ablations" and "Deployment and the Protective Bound" of the article and its appendices on the model size and on the deployment). | `step17_quant_ladder.md`, `step17_quant_ladder.json`, `step17_baselines.md`, `step17_baselines.json`, `step17_transfer_baselines.md`, `step17_transfer_baselines.json`, `step17_size_ladder.md`, `step17_size_ladder.json`, `step17_size_knee.md`, `step17_samples_per_param.md` |
| 13 | two RWTH level-anchoring arms, designed with the errors on the test cycles known (disclosed) | `configs/model/sfan_v3d_rwth_a2.yaml`, `configs/model/sfan_v3d_rwth_s1.yaml`, `scripts/18_rwth_anchoring.py` | selection on the cross-validation folds, one arm read once on test (appendix "Level Anchoring with the Winding Sensor" of the article) | `step18_rwth_anchoring_dev.md`, `step18_rwth_anchoring_dev.json`, `step18_rwth_anchoring.md`, `step18_rwth_anchoring.json`, `step18_rwth_anchoring.read.json` |
| 14 | the dithered int8 build: a development set of seven training sessions drawn with a fixed seed, a promotion rule twice as strict as the gate, the same gate as for the other builds | `src/thermal/export/dither.py`, `scripts/19_int8_dither.py`, `scripts/19b_int8_dither_build.py` | one gate read of one build (section "Deployment and the Protective Bound" of the article). The deployment build is float32. | `step19_int8_dither_dev.md`, `step19_int8_dither_build_dev.md`, `step19_int8_dither.md`, `step19_int8_dither.json`, `step19_int8_dither.read.json` |
| 15 | an out-of-fold comparison of the retrained GRU with SFAN v3d on the RWTH cycles outside the test set: the runs, the signals, the verdict rule and the meaning of each outcome. The cross-validation numbers of SFAN v3d were known (disclosed). | `scripts/20_rwth_oof.py` | one read (the table of the out-of-fold comparison on the RWTH cycles in the article), the GRU's lead on the test cycles not confirmed out of fold, no test cycle read, nothing adopted | `step20_rwth_oof.md`, `step20_rwth_oof.json` |

## Gates and disclosures

**The gates, as stated in the article.**
- **G1:** fold-C rotor worst case of at most 3.47 K (the 3.31 K of the all-states-steady rule plus two of its seed standard deviations).
- **G2:** fold C not worse after the burn-in (the robust worst case and the pooled MSE within the seed noise of lsq).
- **G3:** A' and B' not worse than lsq beyond the seed noise on the rotor and four-target MSE and worst case (B' at 0.25 Hz).
- **G4:** four-target MSE of at most 0.774 K^2 in pfNDM's window protocol on B' (the free run's 0.756 K^2 plus its seed standard deviation).
- **D1:** pooled rotor worst case on fold D better than under lsq (indistinguishable would pass only if lsq had left nothing to fix).
- **D2:** rotor MAE of the first 20 min better or indistinguishable.
- **D3:** rotor and four-target pooled MSE not worse, at 2 Hz and at 0.25 Hz.
- **D4:** four-target worst case not worse.

D1 to D4 are judged by the larger-sd rule (`src/thermal/eval/f0_fold_d.py`), on both model variants.

**What was defined with test numbers known.** The article marks these where they occur, and they are repeated here so that this record is not read as covering them:

- The architecture and the training recipe were designed with the fold-C test set visible (row 1).
- The headline form, with non-negative copper residues (`v3d-rpos`), was fixed with the test numbers of both forms known. It had been read on folds C, A', B' and D and out of fold under the lsq and the cold start, on fold D under the declared start, and on C, A' and B' under the declared start as the reference rung of the size ladder (whose B' read carried one run stopped early at epoch 330). It was chosen on the sign condition of the architecture, not on a number, and the one result not known at that point (fold B' of its runs under the declared start) was read once (row 7).
- The post hoc start rules and the f0-rest candidate (rows 2 and 6) were defined with test numbers known: the fold-C start transient had been seen.
- The level-anchoring arms of row 13 were designed with the errors on the test cycles known, and the cross-validation numbers of row 15 were known before its comparison was fixed.

**Reads made once.** A read that was made once writes a marker file beside its record (`*.read.json`, or `*.done.json` in later steps). The scripts refuse to execute such a read again while the marker lies under `reports/`. The markers of the article's reads are included in `results/`.
