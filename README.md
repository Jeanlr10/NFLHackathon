# Combine-to-NFL Movement Signals (NFL Big Data Bowl 2027)

Does 10 Hz Combine drill tracking predict in-game NFL movement beyond draft pick, body size, and stopwatch times?

**Answer:** no, in two pre-registered studies (defensive line, defensive backs).
Exploratory follow-ups explain why, for the drills that could be checked. Tracking reproduces the stopwatch closely
(pooled R² 0.96 for the 40). Its extra information does not repeat between a prospect's attempts, once year-to-year
differences are removed. Only 3 of the 14 drills in the two studies have repeat attempts, and none feeds the change-of-direction features.
A split-half check covers 6 of the other 11 drills; its split is not valid for four-bag, hoop and one wave feature.

| Document | Content |
| --- | --- |
| [`PREREG.md`](PREREG.md), [`PREREG_DB.md`](PREREG_DB.md) | Pre-registrations of Study 1 (DL) and Study 2 (DB) |
| [`DECISIONS.md`](DECISIONS.md) | Every choice made after pre-registration, with dates and results |
| [`reports/phase8report.md`](reports/phase8report.md) | All results in one place (working report) |
| [`docs/recipe.md`](docs/recipe.md) | Project plan |

## Setup

```bash
uv sync
# Competition data (needs Kaggle credentials and the competition rules accepted):
uv run python -c "import kagglehub; print(kagglehub.competition_download('nfl-big-data-bowl-2027'))"
# Copy the CSVs into data/raw/. data/ is gitignored and never committed (data license: CC BY-NC 4.0).
uv run pytest
```

Settings (seed 2027, paths) are in `config.yaml`. Every script reads them.

## Reproduce every number

Run from the repository root, in this order. Each step writes the file named in its comment.
Per-player tables go to `data/interim/` (gitignored); aggregate results go to `results/`.

To cap CPU use on a shared machine, prefix the heavy steps (models, conformal, evaluate, explore) with
`LOKY_MAX_CPU_COUNT=14 OMP_NUM_THREADS=1`.

```bash
# Phase 1-2: audit and position-group trial (descriptive; no Combine-to-NFL association)
uv run python -m src.audit             # results/audit.md, audit.json
uv run python -m src.trial_groups      # results/group_trial.md, group_trial.json

# Study 1 (DL). STUDY defaults to dl.
uv run python -m src.prepare           # results/phase2_summary.json; sealed 70/18 split
uv run python -m src.features          # results/features_summary.json, features_*.csv
uv run python -m src.qa_plots          # figures/qa/ (gitignored: raw traces)
uv run python -m src.encoder           # results/encoder_summary.json (CPU, 4 threads)
uv run python -m src.models            # results/models_val.json (nested CV, train only)
uv run python -m src.conformal         # results/conformal_val.json, conformal_normalized_val.json
uv run python -m src.evaluate          # results/final.json (the one test run)

# Study 2 (DB)
uv run python -m src.db_outcomes       # data/interim/db/db_plays.parquet
uv run python -m src.db_prepare        # results/db/phase2_summary.json; sealed 57/15 split
uv run python -m src.db_features       # results/db/features_*; QA plots in figures/qa_db/ (gitignored)
STUDY=db uv run python -m src.encoder  # results/db/encoder_summary.json (excludes both test sets)
STUDY=db uv run python -m src.models   # results/db/models_val.json
STUDY=db uv run python -m src.conformal
STUDY=db uv run python -m src.evaluate # results/db/final.json

# Exploratory Studies 3, 3b, 3c, 3d (all positions; exclude both studies' 33 test prospects)
uv run python -m src.explore           # results/explore/explore.json
uv run python -m src.explore_rr        # results/explore/reliability_overlap.json
uv run python -m src.explore_leads     # results/explore/leads.json
uv run python -m src.explore_split     # Study 3d: results/explore/split_half.json
uv run python -m src.explore_split --cut-index   # post hoc profile: results/explore/split_half_cutindex.json
# Exploratory Study 4 (proposal feedback checks; after both studies' pipelines; both lines write results/explore/feedback.json)
STUDY=dl uv run python -m src.explore_feedback
STUDY=db uv run python -m src.explore_feedback

# Figures (needs both studies and Studies 3b-3c)
uv run python -m src.figures           # figures/fig1-5*.png, figures/alt_text.json, results/figures_summary.json

# Course report and supplement (reports/course/)
uv run python -m src.report_tables     # reports/course/tables/*.tex, generated from results/
cd reports/course && latexmk -pdf report.tex && latexmk -pdf supplement.tex
```

Notes:

- `src.evaluate` scores the sealed test sets. Each study's test set was used once (Study 1: commit 50f7ff2;
  Study 2: commit bc5d55f). Re-running it reproduces those numbers; it is not a new test.
- The DB encoder reads both studies' split files, so run Study 1's `src.prepare` before `STUDY=db src.encoder`.
- The exploratory scripts read both split files to exclude the test prospects.
- The test-ID hashes in `results/phase2_summary.json` and `results/db/phase2_summary.json` confirm the splits
  (Study 1 `eadebe5ceaee6b98`, Study 2 `fadbe0d1e41ca67b`).

## Layout

| Path | Content |
| --- | --- |
| `src/` | One module per step; `src/study.py` switches between studies |
| `tests/` | Unit tests (`uv run pytest`) |
| `results/` | Aggregate results only; every number in the reports comes from here |
| `figures/` | Figures 1-5 and alt text; QA trace plots stay local |
| `reports/` | Proposal, working report, and course report with supplement |
