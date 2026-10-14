# Pre-registration: Combine movement and the NFL first step (DL)

Committed before any model is fit on outcomes. Changes after this commit go in `DECISIONS.md` with a reason.
Numbers below come from `results/audit.md`, `results/group_trial.md`, and `results/phase2_summary.json`.

## Question

For defensive linemen, do physics features from 10 Hz Combine drill tracking predict regular-season first-step
quickness beyond draft position, body size, and standard drill times? Can a conformal model say when it does not know?

**H1 (primary):** baseline + the three tracking-family composites (`B+C`) has higher held-out R² than the baseline (`B`). A gain
near zero is a valid result and will be reported as such.

## Population and linkage

- Group: Combine position `DL` (118 prospects, draft classes 2023-2025). Chosen from a trial that compared DL and DB
  on outcome reliability and drill-feature repeatability only (`DECISIONS.md`, 2026-10-14).
- Linkage: join on `nfl_id` (`src/link.py`). 98 of 118 linked (≥1 regular-season play). The 20 unmatched have no
  regular-season plays (12 undrafted, 8 drafted).
- Plays: regular season only, plays nullified by penalty excluded.
- **Eligibility:** ≥ 50 plays with a valid primary outcome. Set from the play-count distribution only
  (about its 10th percentile among linked players), not from any model. Eligible: 88 (2023/2024/2025 = 31/25/32).

## Outcomes (`src/outcomes.py`)

- **Primary: first-step acceleration.** On each play, the player's peak `a` (yd/s²) in the frames 0 < t ≤ 1.0 s
  after his `ball_snap` frame. Plays with fewer than 10 frames in the window are dropped.
- **Secondary: get-off time** (`player_get_off`, Next Gen Stats, seconds; lower is quicker). Reported separately,
  not used to choose models.
- **Player score:** play values minus the mean for that play's `lined_up_position` (alignment adjustment), averaged
  per player, then normal-normal empirical-Bayes shrinkage toward the mean using a pooled within-player variance.
  Role means, prior mean, and between-player variance are estimated **on training players only**.
- Exposure differs by class (2023 up to 3 seasons, 2025 one). Draft year is in the baseline to absorb this.
- Pre-model reliability (split-half, alignment-adjusted): primary 0.95 [0.92, 0.97], secondary 0.84 [0.77, 0.90].

## Split (`src/split.py`)

- One row per prospect. Stratified by draft year × round tier (early 1-2, mid 3-5, late 6-7 or undrafted).
- **80/20:** 70 train, 18 test (test by class 6/5/7). Seed from `config.yaml` (2027).
  Test-ID hash `eadebe5ceaee6b98`, train-ID hash `fe102f724cb802c7`.
- Tuning and model selection: repeated stratified 5-fold CV (10 repeats) inside train only. Some strata have
  fewer than 5 training players; scikit-learn's warning is accepted.
- **The test set is used once, in Phase 6.** No tuning after it is seen.

## Features

**Baseline** (`src/link.py` columns): log draft pick (undrafted = 260) and undrafted flag, draft year, height,
weight, arm length, 40, 10-yd split, vertical, broad jump, bench. 3-cone and shuttle are **excluded** from the
baseline (missing for 57 and 56 of 88). Missing values: training-set median plus a missing indicator.

**Tracking** (`src/features.py`, Phase 3). Player rows only (BALL rows dropped). Drills with ≥ 100 DL prospects:
`FORTY_YARD_DASH`, `FRONT_START_WAVE_DRILL_AND_LATERAL_REACTION`, `FOUR_BAG_AGILITY_DRILL`, `PASS_RUSH_DRILL`,
`RUN_AND_CLUB_DRILL`, `RUN_THE_HOOP_DRILL`, `BODY_CONTROL_DRILL`. Per attempt, then averaged over a player's attempts
(40: best attempt). Three families:

1. **Start** (forty, wave drill, pass-rush drill): peak acceleration in the first 1.0 s after movement onset
   (first frame with s > 0.3 yd/s); time from onset to 2 yd and to 5 yd of displacement.
2. **Change of direction** (wave, four-bag, run-the-hoop, body control, run-and-club): a *cut* is a local maximum,
   above 45°, of the angle between the player's displacement over the previous 0.5 s and over the next 0.5 s
   (each displacement ≥ 0.25 yd, so standing jitter is ignored). Per cut: entry speed (max s in the 0.5 s before),
   speed kept (min s within ±0.5 s / entry speed), exit acceleration (max ds/dt in the 0.5 s after).
   Per trace: peak deceleration (most negative ds/dt), and the three cut measures averaged over cuts.
   The number of cuts is a QA count, not a feature.
3. **Efficiency** (all listed drills): path efficiency = straight-line start-to-end distance / path length;
   peak speed; total duration.

Thresholds (0.3 yd/s, 45°, 0.5 s, 0.25 yd) get a sensitivity check (±50%) in Phase 3, reported, not used to pick values.
Missing drills: training median plus a per-drill missing indicator. Features that can't be computed are counted.

## Models (`src/models.py`)

All learners are fit inside train; every transform (imputation, scaling, PCA, encoder) is fit on the training fold only.

- **Linear (primary learner):** elastic net on standardized features; α and l1_ratio ∈ {0.01, 0.1, 0.5, 0.9}
  by CV in train (0.01 ≈ ridge).
- **Feature sets** (each with the linear learner):
  - `B` baseline only.
  - `B+F` baseline + all tracking features.
  - **`B+C` baseline + 3 family composites (primary):** the first principal component of each family's
    standardized features, fit on training players; sign set so higher = faster/sharper.
  - `B+E` baseline + learned trace embeddings (below).
- **Primary comparison: `B+C` vs `B`.** `B+F` and `B+E` are secondary and reported regardless of result.
- **LightGBM** (num_leaves ≤ 7, min_data_in_leaf ≥ 8, learning rate 0.05, trees by CV up to 300) on `B` and `B+F`:
  robustness check for nonlinearity only.
- **Self-supervised trace encoder (`B+E`):** a small 1D-CNN autoencoder trained on Combine traces (x, y, s, a, dir
  as sin/cos; resampled to a fixed length; translated and rotated to a common start and heading) from **all
  positions except test-set DL prospects**, with no outcomes. Player embedding = mean over that player's DL drill
  traces, reduced to 8 dimensions by PCA fit on training players. Not gated on other results.

## Metrics and tests

- **Primary:** held-out test ΔR² (`B+C` − `B`, elastic net, primary outcome), 95% bootstrap CI resampling
  test prospects (10,000 draws).
- **Secondary:** out-of-fold ΔR² and Spearman across the CV repeats in train; LightGBM; the secondary outcome.
- **Family tests:** for each of the 3 family composites in `B+C`, permutation test of its CV gain (permute that
  composite across players, 1,000 permutations). Holm correction across the 3 families, primary outcome only.
- **Uncertainty (`src/conformal.py`):** CV+ (jackknife+-style using CV folds) and split-conformal intervals at 80%
  and 90%. Abstention: abstain when interval width exceeds a threshold chosen on train CV to keep 70% of prospects.
  Report coverage, mean width, and error on kept vs abstained prospects. Coverage below target is reported, not hidden.
- **Bust label:** bottom third of the training score distribution (cutoff from train only). AUC and Brier.

## What would count as a result

- Positive: test ΔR² CI above 0, and a CV gain in the same direction.
- Null: CI includes 0. Reported with the CV estimate and the per-family results.
- With 18 test prospects the test CI will be wide; the CV estimate (70 prospects) carries most of the evidence,
  and the writeup will say so.
