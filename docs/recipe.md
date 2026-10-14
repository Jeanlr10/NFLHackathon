# Build Recipe: Combine-to-NFL Movement Signals (NFL Big Data Bowl 2027)

Give this file to Claude Code at the root of an empty repo. Tell it: "Read RECIPE.md. Do Phase 0 and Phase 1. Then stop and report."

## Goal

Test whether 10 Hz Combine drill tracking predicts regular-season NFL performance beyond draft position, player position, and standard drill times. Add conformal prediction intervals so the model can say when it does not know. One position group, one or two drills.

Outputs:
1. A public Kaggle notebook and writeup for NFL Big Data Bowl 2027 (max 2,000 words, fewer than 10 tables and figures). Deadline: Jan 6, 2027, 11:59 PM UTC.
2. A course report (workshop paper format, 5 to 8 pages), slides, and a public GitHub repo with replication steps.

## Ground rules (do not break)

1. **Never invent data, numbers, or results.** Every number in a report comes from a file in `results/` written by code. If a result does not exist, write "not yet run".
2. **Raw data stays private.** Put competition data in `data/raw/`. Add it to `.gitignore`. Never commit it, upload it, or print large parts of it. Check the competition rules before sharing any derived data.
3. **Fix the design before modeling.** Write `PREREG.md` (Phase 2) and commit it before you fit any model on outcomes. After that, changes need an entry in `DECISIONS.md` with a reason.
4. **No leakage.** Split by draft year. Never let one player appear in both train and test. Never fit scalers, shrinkage, or thresholds on test data. Do not touch the latest class until the final run in Phase 6.
5. **Seeds and determinism.** Set one global seed in `config.yaml`. Every script must run from a clean checkout with one command.
6. **Keep it simple.** Prefer regularized linear models and gradient boosting. Add a neural embedding only if the simple physics features show signal.
7. **Report nulls.** A small or zero gain is a valid result. Do not search for a better-looking result after the plan is fixed.
8. **Small steps.** Commit after each phase with a clear message. Tests for any function that links, filters, or splits data.

## Environment

- Python 3.11, `uv` for environments.
- Packages: `polars` or `pandas`, `numpy`, `scipy`, `scikit-learn`, `lightgbm`, `mapie` (or your own split-conformal and jackknife+ code), `matplotlib`, `shap`, `pytest`, `pyyaml`.
- Check which of these are installed in the Kaggle notebook image. The final notebook must run there.

## Repo layout

```
data/raw/            private, gitignored
data/interim/        derived tables, gitignored unless rules allow
src/
  io.py              load raw files
  link.py            link Combine prospects to NFL players
  outcomes.py        build the in-game outcome
  features.py        physics features from traces
  models.py          baseline and full models
  conformal.py       intervals and abstention
  evaluate.py        metrics, bootstrap, permutation tests
  figures.py         one function per figure
tests/
results/             JSON and CSV written by code
figures/
PREREG.md
DECISIONS.md
config.yaml
README.md
```

## Phase 0: Setup

- Create the repo, environment, layout, `.gitignore`, and an empty `config.yaml`.
- **Done when:** `pytest` runs (even with zero tests) and the layout exists.

## Phase 1: Data audit (then STOP)

The user has joined the competition and put the files in `data/raw/`.

- List every file. For each: columns, types, row count, frame rate, units, coordinate system, missing values.
- Report: number of prospects per position and per draft year; which drills exist per position; how many prospects have both Combine tracking and NFL tracking; what identifiers could link them; whether draft pick and standard drill times are present.
- Read the competition rules and data page. Note what may be shared, and any limits on external data (for example public draft records).
- Write `results/audit.md`. Use real counts only.
- **STOP.** Show the user the audit. The user chooses the position group using this rule: the group with the largest number of linkable prospects. Do not continue until the user confirms.

## Phase 2: Linkage, outcome, and pre-registration

- Implement `link.py`. Report the link rate. List every unmatched prospect and the reason. Test it.
- Propose one position-specific in-game outcome from NFL tracking for the chosen group (for example, separation at the target point for receivers). Show the user two or three candidates with pros and cons. The user picks one.
- Apply a minimum snap count and empirical-Bayes shrinkage to reduce noise. Choose the threshold from the snap distribution, not from model results.
- Write `PREREG.md`: chosen group and drills, outcome, snap threshold, feature families, models, split, metrics, correction method. Commit it.
- **Done when:** a clean table exists with one row per prospect: ids, draft year, draft pick, position, drill times, outcome, snap count.

## Phase 3: Features

- `features.py`: from each drill trace compute peak speed, peak acceleration and deceleration, speed into and out of each cut, braking distance, and path length against the ideal path. Use only the features listed in `PREREG.md`.
- Check every feature by plotting five random traces with the computed values drawn on them. Save the plots in `figures/qa/`.
- Handle missing or short traces explicitly. Count them.
- **Done when:** a feature table exists, tests pass, and QA plots look right to the user.

## Phase 4: Models

- Baseline: draft pick, position (if more than one), standard drill times.
- Full: baseline plus physics features.
- Use ridge or elastic net first, then LightGBM with small trees. Tune only inside the training years, with forward-chaining validation.
- Optional: a small 1D CNN autoencoder for trace embeddings, only if physics features show a gain. Log that decision in `DECISIONS.md`.
- Output: out-of-sample R squared and Spearman for each model on validation years. Do not run the final test class yet.
- **Done when:** `results/models_val.json` exists and the baseline is reproducible.

## Phase 5: Uncertainty

- `conformal.py`: split conformal and jackknife+ intervals at 80% and 90%.
- Abstention rule: abstain when the interval is wider than a threshold chosen on validation data. Report error on kept versus abstained prospects.
- Bust label: "bottom third of the position". Report AUC and Brier.
- Check coverage on validation years. If coverage is far below target, say so and investigate. Do not hide it.

## Phase 6: Final run and evaluation

- Run once on the latest class. Do not tune after seeing it.
- Compute: gain over baseline with bootstrap 95% intervals (resample prospects), permutation test per feature family with Holm correction, coverage, width, abstention curve.
- Write all numbers to `results/final.json`.

## Phase 7: Figures

Keep the total under 10 tables and figures. Plan:
1. Headline: error against abstention rate.
2. Gain over baseline per feature family, with intervals.
3. Average drill trace with bands for high and low outcome groups.
4. Partial dependence for the top movement feature.

Make each figure readable in grayscale, with labeled axes and units. Add alt text in the notebook.

## Phase 8: Writeups

- Kaggle writeup: 2,000 words or fewer. Open with the question and the answer. State the football use. State the limits (small sample, one position group, one outcome). Link the public notebook.
- Course report: workshop format with Introduction, Related Work, Data, Methods, Experiments (largest part), Conclusion, and a contribution statement. Supplementary material in a separate file.
- Slides: 12 to 15, for a 10-minute talk.
- `README.md`: exact commands to reproduce every number from the raw data.

## Checks before finishing

- Run everything from a clean clone. Every number in the writeups matches `results/`.
- Word count and figure count within limits.
- No raw competition data in the repo history. Run `git log --stat` and check.
- The notebook runs in the Kaggle image without internet.

## Stop and ask the user when

- The audit is done (Phase 1).
- You need to pick the position group, outcome, or snap threshold.
- A link rate is below about 70%, or a position has fewer than about 60 linkable prospects.
- You want to change anything in `PREREG.md`.
- The rules are unclear about sharing data, using external data, or notebook format.
- You are about to run the final test.

## Fallback if linkage or sample size fails

Switch to a descriptive "drill translation" study: compare sensor-based movement metrics with stopwatch times and show where tracking adds information. Log the switch in `DECISIONS.md` and tell the user first.
