# Result records and tables of the article

This folder contains the stored result records and rendered tables behind the numbers reported in the article
(140 files, ~28 MB). `MANIFEST.json` lists every file with its byte size and SHA-256 checksum.

The mapping of the fifteen pre-registered questions of Appendix A (Table A1) to the files in this folder is given in
[`../PREREGISTRATION.md`](../PREREGISTRATION.md).

## Contents

Each `.json` file is the structured output written by an experiment or evaluation script, and the matching `.md` file is
the rendered summary table:

- **Headline form evaluations (`step25_*`, `step26_*`):** multi-fold headline tables, fold-B' declared-start read,
  stored-state restart study, out-of-fold residual analysis, calibrated protective upper bound, quantization study,
  retrained comparator tables, cross-motor transfer reads, and standstill sensitivity analysis.
- **Step summary tables (`*_tables.md`, `*_tables.json`):** ablations, start-rule evaluations, baselines, size ladder,
  and confirmation reads.
- **Pre-registered read records & markers (`*.read.json`, `*.done.json`):** records of once-only reads together with the
  input-file checksums recorded at execution time. (Local path prefixes and run timestamps in stored files were
  normalized for release, so provenance hashes inside marker files reflect the files as written at run time.)
- **Embedded hardware measurements (`firmware/`, `export/devcloud/`):** NUCLEO-N657X0-Q, STM32N6570-DK, Neural-ART NPU,
  and multi-board footprint/timing summaries.

Large intermediate per-row arrays (`step25_headline_restart.json`, `step25_headline_residuals.json`,
`step15_saved_state.json`) are omitted to keep the repository compact and are regenerated directly from the bundled
checkpoints by running `scripts/25_headline_restart.py run`, `scripts/25_headline_residuals.py run`, and
`scripts/15_saved_state.py run`.

## Using these records with the scripts

The analysis and self-check scripts read from `reports/` (git-ignored) rather than `results/`. Run:

```bash
python reproduce.py records
```

to verify every file in `results/` against `MANIFEST.json` and copy it to the matching path under `reports/` (existing
files under `reports/` are never overwritten). With `reports/` populated, the following checks run directly on a fresh
clone:

- `python scripts/25_headline_tables.py plan`
- `python scripts/25_headline_retrained.py selfcheck`
- `python scripts/25_headline_tallies.py selfcheck`
- `python scripts/25_headline_bound.py selfcheck`
- record-comparison unit tests in `tests/` (which skip automatically when `reports/` has not been populated)

Because `python reproduce.py records` also copies the `*.read.json` and `*.done.json` markers into `reports/`,
once-only read stages (`25_headline_restart.py run`, `25_headline_bound.py read`) will refuse to overwrite an existing
read after `reproduce.py records` has been run. To run those read stages fresh from the bundled checkpoints, run them
before invoking `python reproduce.py records` (or in a clean checkout).
