# Decisions log

Changes to the plan after `PREREG.md` is committed, with reasons.

## 2026-10-14: Position-group trial (before PREREG)

The user asked to compare DL and DB before choosing. To avoid choosing by model results (ground rules 3 and 7),
the trial (`src/trial_groups.py`, `results/group_trial.md`) used only NFL-side outcome reliability and
Combine-side feature repeatability and overlap with stopwatch times. No Combine -> NFL association was computed.

## 2026-10-14: Model plan revised (before any model was fit)

No outcome model had been fit. Changes to PREREG "Models" and "Metrics":
- Primary comparison is now baseline + one PCA composite per tracking family (`B+C`) vs baseline (`B`).
  Reason: n = 70 training prospects; three composites cut variance, make the family tests one number each,
  and are easier for scouts to read.
- Elastic net grid includes l1_ratio = 0.01 (near ridge), since features within a drill are strongly correlated.
- LightGBM demoted to a nonlinearity robustness check.
- The 1D-CNN encoder is no longer gated on the hand-built features showing a gain. It is pre-registered as a
  self-supervised encoder trained on all positions' traces (excluding test-set DL prospects) and reported
  regardless. Reason: a gate that depends on results is a forking path; the encoder can use unlabeled traces.

## 2026-10-14: Cut definition and n_cuts (Phase 3, before any model was fit)

- The first implementation required a speed dip at each cut, which PREREG did not say. QA plots showed it missed
  sharp turns made at speed (body-control drill: 20 cut-drill traces with no cut). Changed to match PREREG's
  definition: local maximum (> 45°) of the change in travel direction between the 0.5 s before and after, with a
  0.25 yd minimum displacement in each half-window. Traces without cuts in cut drills: 20 -> 12.
- `n_cuts` removed from the features. In fixed-layout drills it measures the drill and the threshold more than
  the athlete (sensitivity Spearman near 0 when the window is halved; `results/features_sensitivity.csv`).
  Decided from the Combine data only; no outcome was looked at.

## 2026-10-16: Phase 4 implementation details (before any validation metric was read)

Choices PREREG did not fix, made from tuning diagnostics only (chosen hyperparameters, grid edges), not from R² or
Spearman:
- **Nested validation.** Outer: PREREG's 10× repeated stratified 5-fold CV over the 70 training prospects.
  Inside each outer fold, the outcome scores are rebuilt with `outcomes.player_scores(fit_ids=fold train)`, so role
  means and the empirical-Bayes prior never use the validation players. Hyperparameters come from an inner 5-fold
  grid search over the whole pipeline (imputation, scaling, composites, model), so tuning refits the transforms too.
  The inner folds reuse the outer fold's outcome scores (a small leak into tuning only, not into the outer estimate).
- **Out-of-sample R²** is pooled within each repeat against each fold's training mean; Spearman is pooled OOF per
  repeat. Gains are paired by repeat (same folds for every model).
- **Draft year** enters as two dummies (2024, 2025), since exposure differs by class.
- **All columns standardized**, including 0/1 columns (undrafted, year dummies, missing flags). A first version
  passed 0/1 columns through unscaled, so the elastic net penalized them far more than the other features;
  PREREG says "elastic net on standardized features".
- **Grids.** Elastic-net α: 26 log-spaced values in [0.001, 100] on standardized y (first draft [0.001, 10] hit the
  top edge). LightGBM trees: {5, 10, 25, 50, 100, 150, 200, 300} (first draft started at 25 and hit that edge in
  most folds). At learning rate 0.05, 5 trees is close to predicting the mean, so it is a natural floor.
- **Diagnostic set `B+C_noflags`.** B+C includes the 7 per-drill missing flags (PREREG "Missing drills"). Because a
  missing drill could itself carry signal (for example, injury), B+C without the flags is also reported. It is a
  diagnostic, not a new primary comparison.

## 2026-10-16: Trace encoder implementation details (set before training, not tuned)

PREREG fixed the encoder's inputs, training set, pooling, and PCA to 8. Choices it left open, all fixed in the
code before the first training run and not changed after:
- Resampled length 64 frames; embedding size 16 per trace; 3 strided Conv1d layers and a mirrored decoder;
  Adam, learning rate 0.001, batch 64, 80 epochs; MSE on channel-standardized inputs; seed 2027, deterministic.
- Travel direction comes from the rotated path (velocity of the rotated x, y), not the raw `dir` column, so the
  sin/cos channels share the rotated frame. The initial heading is the direction to the first point 0.5 yd
  from the start.
- A 7th channel holds log duration, because resampling to a fixed length removes the trace's duration.
- 10% of encoder-training traces are held out only to monitor reconstruction loss. No early stopping.
- Encoder training: 6,106 traces from all positions; the 201 traces of the 18 test-set DL prospects are excluded
  (`results/encoder_summary.json`). The PCA to 8 dimensions is fit inside each CV training fold.

## 2026-10-17: Phase 5 implementation details (set in code before the first run)

- **Validation.** Same outer CV as Phase 4 (10 × 5 folds over the 70 training prospects, outcome scores rebuilt
  per fold). Intervals use only the outer training fold and are scored on the outer validation fold.
- **Hyperparameters.** Tuned once per outer fold by the Phase 4 grid search, then held fixed for the CV+ fold
  models and the split-conformal model (a full re-tune inside every CV+ fold would cost about 5× more).
- **CV+** with 5 folds; my implementation matches MAPIE 1.5.0 `CrossConformalRegressor(method="plus")` exactly
  (`tests/test_conformal.py`).
- **Split conformal.** One third of the outer training fold (19 prospects) is the calibration set.
- **Abstention.** Uses the CV+ 80% interval width, because split-conformal width is the same for every prospect
  in a fold. Threshold = 70th percentile of the pooled validation widths (keeps 70%).
- **Bust probability.** The share of the CV+ predictive set {fold-model prediction + signed residual} below the
  bust cutoff (bottom third of the outer training fold's scores). AUC and Brier per repeat; reference Brier is a
  constant 1/3.
- **Models.** Elastic net B and B+C (primary pair) and LightGBM B+F (robustness check), for both outcomes.

## 2026-10-17: Exploratory abstention variant (post hoc, after Phase 5 results)

Added at the owner's request after the PREREG abstention rule failed in train CV (abstained prospects had smaller
errors than kept ones). **Exploratory and labeled post hoc.** It does not replace the PREREG rule, which is still
the one reported as pre-registered. Exactly one variant is specified here, before it is run:

- **Normalized split conformal.** Inside each outer training fold, split as in Phase 5 (calibration = 1/3).
  On the proper-training part: fit the point model, plus a difficulty model σ̂(x) fit on the point model's
  out-of-fold absolute residuals (inner 5-fold) within the proper-training part.
- **Difficulty model.** Ridge (α = 1) on standardized covariates predicting log(|residual| + 0.01·sd(y)):
  log valid-play count for the outcome, draft-year dummies, undrafted flag, log pick, and number of missing drills.
  σ̂(x) = exp(prediction). Chosen because exposure (plays, class) and data completeness (missing drills) are the
  plausible sources of noise, and they are not tracking features.
- **Interval.** Calibration scores |r| / σ̂(x). Interval: ŷ(x) ± q · σ̂(x), where q is the
  ceil((n+1)·level)-th smallest score.
- **Abstention.** Keep the 70% with the smallest σ̂(x) (threshold = 70th percentile of pooled validation widths,
  as in Phase 5).
- **Same models and outcomes as Phase 5. Success criterion, fixed now:** abstained prospects have a larger mean
  absolute error than kept ones on the primary outcome for the B+C elastic net, with Spearman(width, |error|) > 0.
  If it fails, the result is reported as a second null and Phase 6 proceeds with the PREREG rule only.
- **Result (train CV, `results/conformal_normalized_val.json`).** Meets the pre-set criterion narrowly for the
  primary pair: B+C elastic net, primary outcome, MAE abstained 0.341 vs kept 0.296, Spearman(width, |error|) 0.063
  (per repeat 0.066 ± 0.068). Coverage 0.80 / 0.91; mean 80% width 1.30 vs 1.02 for CV+. It does not hold for
  LightGBM or the secondary outcome. It is carried into Phase 6 as an exploratory secondary analysis, unchanged.

## 2026-10-17: Phase 6 implementation details (set in code before the one test run)

- **Fit.** Each model is tuned by the Phase 4 grid search on all 70 training prospects, then predicts the 18 test
  prospects. Test outcome scores are the ones in `prospects.parquet`, whose parameters were fit on train only.
  R² on test is against the training mean.
- **Bootstrap.** 10,000 percentile-bootstrap draws over test prospects, paired across models (seed 2027).
- **Family permutation tests (train CV only).** Hyperparameters of the B+C elastic net are fixed at the full-train
  tuning (re-tuning per permutation would cost ~25× more). Statistic: mean over the 10 repeats of pooled CV R² of
  B+C (same 10 × 5 folds, outcome scores rebuilt per fold). Null: the same statistic with that family's raw features
  permuted jointly across training prospects (equivalent to permuting the composite, which is built from them inside
  each fold; missing flags stay in place). p = (1 + #null ≥ observed) / 1001; Holm across the 3 families.
- **Conformal on test.** CV+ and split intervals fit on the 70 training prospects. Abstention thresholds are the
  train-CV widths in `results/conformal_val.json` (PREREG rule) and `results/conformal_normalized_val.json`
  (exploratory variant), applied unchanged. Bust cutoff = bottom third of the 70 training scores. Abstention curve
  (MAE of kept prospects as the widest CV+ intervals are dropped) is descriptive only.
- **Models on test.** Every Phase 4 model (enet B, B+F, B+C, B+C_noflags, B+E; LightGBM B, B+F) for both outcomes.
  Only enet B+C vs B on the primary outcome is confirmatory.
- **Result (run once, `results/final.json`; no changes after).** Primary: test ΔR² (enet B+C − B) = −0.185,
  95% CI [−0.451, −0.021]; R² B 0.067, B+C −0.118. Tracking composites hurt on the 18 test prospects. B+C without
  the missing-drill flags: ΔR² −0.010 [−0.046, 0.043], so most of the loss comes from the flags (observation only;
  not acted on). Family permutation tests: no family significant (Holm p 0.72 for all three). The PREREG CV+
  abstention threshold from train CV abstained on 0 of 18 test prospects for the enet models (full-train intervals
  are narrower than fold intervals). Exploratory normalized variant (B+C, primary): MAE abstained 0.40 (n = 4) vs
  kept 0.31 (n = 14), same direction as train CV, too few prospects to read much into.

## 2026-10-17: Phase 7 figure definitions (descriptive; after the test run, no numbers change)

The recipe lists four figures. Where it leaves a choice open, these are the definitions used:

1. **Abstention curve.** MAE of the kept prospects as the widest 80% intervals are dropped, for the primary
   outcome and the B+C elastic net. Train CV (pooled out-of-fold rows, all 10 repeats) and test (18 prospects),
   for the PREREG rule (CV+ width) and the exploratory normalized variant (labeled exploratory). The 30%
   abstention rate (the PREREG target) is marked.
2. **Gain over baseline.** (a) ΔR² vs the matching baseline on the primary outcome for every feature set:
   train-CV mean ± 1 sd over repeats and test value with its 95% bootstrap CI. (b) Family permutation tests:
   observed CV R² of B+C vs each family's null mean and 95th percentile.
3. **Average drill trace.** Speed vs time since movement onset (speed > 0.3 yd/s), first 2.5 s, for the 40-yard
   dash and the pass-rush drill. Training prospects only, split into the top and bottom thirds of the training
   primary scores. Per player: mean over attempts. Bands: group mean ± 1.96 SE across players.
4. **Partial dependence.** LightGBM B+F (the only model with a CV gain), refit on the 70 training prospects with
   the Phase 6 tuning. Top movement feature = largest total split gain among tracking features. Partial
   dependence over the 5th to 95th percentile of that feature, with ICE lines and the training points.

All figures use grayscale styling (line style and marker, not color, carry meaning). Alt text in
`figures/alt_text.json`.

## 2026-10-17: Study 2 (DB) Phase 3 QA: backpedal drills leave the change-of-direction family

Owner approved the DB QA plots (`figures/qa_db/`, gitignored) and this reassignment, before any DB model was fit.
Allowed by PREREG_DB Section 6 (a drill leaves a family when its traces show the movement is absent).

- **What:** `BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION` and `BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL` leave the
  change-of-direction family. They stay in start and efficiency. Tracking features: 57 → 49.
- **Why:** the cut detector found no cut in 66% (45°) and 81% (90°) of their traces. The QA plots show rounded turns
  spread over about 1 s, and the drills' key event is a hip turn (body orientation), which the path does not
  show. Their cut features would be mostly imputed. Box, W, and both Teryl Austin drills show clean cuts.
- **Not changed:** feature code, thresholds, other drills, and the other families.

## 2026-10-17: Study 2 (DB) implementation details (set before the DB test run)

- **One pipeline, two studies.** `src/study.py` picks the study from the `STUDY` environment variable (default
  `dl`). Study 1 keeps its file locations. After the refactor, one CV repeat of Study 1 reproduced the saved
  out-of-fold predictions and CV+ bounds to within 3e-15.
- **Encoder.** Retrained with the Study 1 settings, without the 33 test prospects of both studies (18 DL + 15 DB).
  Study 1 keeps its original embeddings.
- **Phases 4 and 5** run unchanged for the three DB outcomes, each with its own play minimum (50, 50, 1).
- **Test run (`STUDY=db python -m src.evaluate`).** As Study 1, plus PREREG_DB Section 8:
  - one-sided bootstrap p per outcome, Holm across the 3 outcomes, and verdict "positive" only if Holm p < 0.05
    with a positive mean CV gain;
  - family permutation tests for all 3 outcomes, Holm across the 9;
  - primary abstention keeps the 70% of test prospects with the narrowest CV+ 80% widths. Also reported: the
    train-CV threshold, and normalized split conformal under both thresholds.
- **Result (run once, `results/db/final.json`; no changes after).** All three co-primary outcomes are null
  (Holm p = 1.00 each); Study 2 replicates Study 1's null.
  - `break_speed`: the full-train tuning (α 0.40, l1_ratio 0.9) zeroes every coefficient, so all elastic-net
    models predict the training mean. ΔR² = 0 exactly; the model found nothing to fit.
  - `break_accel`: ΔR² −0.002 [−0.073, 0.064]. `tackle_any`: ΔR² −0.013 [−0.064, 0.051].
  - Family permutation tests: none significant (Holm-adjusted p = 1.00 for all 9).
  - Secondary, unadjusted: `B+E` on `break_accel` ΔR² +0.106 [0.013, 0.236], one-sided p 0.012. Its CV gain was
    −0.014, and it is one of about 15 secondary comparisons. Reported, not treated as a finding.
  - Abstention (primary rule, B+C): fails for `break_accel` (MAE kept 0.122 vs abstained 0.114) and `tackle_any`
    (0.0138 vs 0.0086); no abstention for `break_speed` (all intervals the same width). CV+ 80% coverage on test
    0.87 to 0.93.

## 2026-10-17: Exploratory Study 3 "What Combine tracking does tell you" (pre-specified before running)

Requested by the owner after Studies 1 and 2 were null. **Exploratory**: no sealed test set; evidence is
repeated CV plus a permutation test. Written before any of these analyses runs. Results go in
`reports/phase8report.md` Section 8 and `results/explore/`.

- **Population:** every Combine prospect (all positions) with a tracked `FORTY_YARD_DASH`, **excluding the 33 test
  prospects of Studies 1 and 2**, so no sealed prospect is reused.
- **Tracked-40 features (T40):** start_accel, t_2yd, t_5yd, peak_speed, duration, path_eff, from the attempt with
  the highest peak speed (Study 1 code and rule).
- **E1 Validity:** CV R² of the stopwatch 40 and 10-yd split predicted from T40 alone (elastic net).
- **E2 Reliability and overlap (descriptive):** per T40 feature, test-retest Spearman between a prospect's first two
  attempts, and the largest |Spearman| with any stopwatch time.
- **E3 Draft value:** outcome log draft pick (undrafted = 260). Baseline: position and draft-year dummies, height,
  weight, arm length, 40, 10-yd split, vertical, broad jump (median + missing indicator). Compare baseline + T40.
- **E4 Career starts:** outcome career games started per available season (2023 class 3, 2024 class 2, 2025 class
  1). Baseline: the E3 baseline plus log pick and undrafted. Compare baseline + T40.
- **Method for E3 and E4:** elastic net (Study 1 grids), nested repeated stratified CV (10 × 5 outer, stratified by
  position × draft year; 5-fold inner). Paired ΔR² per repeat. Permutation test: T40 rows permuted jointly, 200
  permutations, hyperparameters fixed at the full-sample tuning.
- **Criterion, fixed now:** "positive" for E3 or E4 if mean ΔR² > 0, the gain is positive in at least 9 of 10
  repeats, and the Holm-adjusted (across E3 and E4) permutation p < 0.05. Anything else is reported as null.
- **Result (`results/explore/explore.json`, 392 prospects, all five positions).**
  - E1 validity: T40 alone predicts the stopwatch 40 with CV R² 0.964 and the 10-yd split with 0.859
    (0.899 with position). **Positive.**
  - E2: the reliable T40 features repeat the stopwatch (peak speed: retest 0.98, overlap with the 40 0.97;
    duration: 0.81 and 0.80). The new ones are noisy (path efficiency: retest 0.43, overlap 0.06;
    time to 2 yd: 0.31 and 0.20). Overlaps with 3-cone use only prospects who ran it.
  - E3 draft value: ΔR² −0.005 (sd 0.011), gain in 3 of 10 repeats, Holm p 0.20. **Null.**
  - E4 career starts: ΔR² −0.001 (sd 0.007), gain in 6 of 10 repeats, Holm p 0.22. **Null.**
  - Not pursued: recovering missing 3-cone or shuttle times from tracking. Only 10 prospects have a tracked
    3-cone or shuttle without a stopwatch time.

## 2026-10-17: Exploratory Study 3b "Reliability vs overlap, every drill and position" (pre-specified before running)

Requested by the owner after Study 3 E2. **Exploratory and descriptive**: no outcome is used, so no test set is
involved. Question: does the E2 pattern hold for every tracked drill? (Tracking features that repeat reliably
duplicate stopwatch times; the features that add new information are unreliable.) Written after counting drills and
attempts per position, and before computing any feature correlation. Code `src/explore_rr.py`; output
`results/explore/reliability_overlap.json`.

- **Population:** as Study 3, all positions, excluding the 33 sealed test prospects of Studies 1 and 2.
- **Cells:** every (Combine position, drill name) pair with at least 30 tracked prospects. Ten features per trace,
  from the Study 1 code (`src/features.py`): start_accel, t_2yd, t_5yd, peak_decel, cut_entry_speed, cut_speed_kept,
  cut_exit_accel, path_eff, peak_speed, duration. A feature is used in a cell if at least 30 prospects have it.
- **Reliability:** Spearman ρ between a prospect's first two attempts (by attempt number) in the same drill.
  Estimated only where at least 30 prospects have two attempts with the feature. 95% CI from 1,000 bootstrap
  draws of prospects. Most drills have only one attempt, so most cells have no reliability estimate. This is reported,
  not worked around.
- **Overlap:** player value = mean over attempts (40: best attempt by peak speed, as Study 3). Largest |Spearman|
  with any of the 40, 10-yd split, 3-cone, shuttle, vertical, broad jump, bench, height, and weight, within the cell.
  A measure is used only if at least 20 prospects in the cell have it.
- **Classes, fixed now:** *reliable* = retest ρ ≥ 0.70; *new* = overlap < 0.50.
  A feature is "reliable and new" if both hold, and the lower bound of the retest CI is ≥ 0.50.
- **Reading, fixed now:** the E2 pattern generalizes if no reliable-and-new feature appears in any cell with a
  retest estimate. Each reliable-and-new feature is listed as a lead for future work, not as a finding.
  The Spearman ρ between retest and overlap across all estimable (cell, feature) pairs is reported as a summary.
- **Result (`results/explore/reliability_overlap.json`).** 56 cells. Only 12 have retest estimates, because most
  drills are run once per prospect.
  - **Classes:** of 96 (cell, feature) pairs, 79 are unreliable and new, 8 reliable and redundant,
    5 unreliable and redundant, 4 reliable and new.
  - Spearman of retest vs overlap is 0.31: the more reliable a feature, the more it repeats the stopwatch.
  - **Pattern does not fully generalize (pre-set reading).** Reliable and new: DB backpedal-45 path efficiency
    (retest 0.86, overlap 0.48), duration (0.87, 0.50), peak deceleration (0.73, 0.33); TE gauntlet duration
    (0.86, 0.34; 40 prospects).
  - Study 2 used the backpedal-45 path efficiency and duration (efficiency family) and was still null. For DBs, the
    null is therefore not explained by feature unreliability alone.
  - Caveat, not checked: backpedal-45 duration and path efficiency may be set partly by the drill protocol, such as
    the coach's cue timing and break direction per attempt, rather than by the athlete. Some retests are negative
    (e.g. DB line-drill duration −0.28), which fits attempts that differ by direction.

## 2026-10-17: Date correction (no design or result change)

Four entries above, `PREREG_DB.md`, and `reports/phase8report.md` were dated 2026-10-18 in error. The 18th is the
course proposal due date. Git shows that all of this work was committed on 2026-10-17, so the dates were changed to
match. No text other than the dates changed.

## 2026-10-17: Exploratory Study 3c "Are the four leads athlete or setup?" (pre-specified before running)

Owner's choice after Study 3b. **Exploratory and descriptive**: no outcome is used. It checks the four
reliable-and-new features from 3b: DB backpedal-45 duration, path efficiency, and peak deceleration; TE gauntlet
duration. Written after looking only at the data structure: no break-direction field exists, session IDs hold
about one player each, and 2023 uses a different ID format. Code `src/explore_leads.py`; output
`results/explore/leads.json`. Same population as 3b (33 sealed test prospects excluded); same feature code.

- **C1, setup by day.** Day = calendar date of the trace's first frame.
  - Report η²: the share of each feature's variance explained by day, then by draft year.
  - Retest after subtracting each day's mean from that day's attempts (first two attempts, as 3b).
- **C2, what makes up duration (duration leads only).** Split each trace into three parts:
  - pre-onset: frames before the first frame with s > 0.3 yd/s (onset, the Study 1 rule);
  - active: from onset to the last frame with s > 0.3 yd/s;
  - post-stop: the frames after that.
  Report the retest of each part and its share of the mean duration.
- **C3, break direction (backpedal-45 only, descriptive).**
  - Direction per attempt = sign of the cross product of the first-1 s movement vector after onset with the net
    displacement from onset to the end.
  - Report the share of pairs with opposite directions and the retest within same-direction and opposite-direction
    pairs, where each has at least 15 pairs.
- **C4, overlap from all measures at once.** CV R² (elastic net, Study 1 grids, 10 × 5 repeated KFold, median
  imputation plus missing indicators) of the feature's player value from all nine 3b measures together.
- **Verdict, fixed now.** A lead is *athlete-driven and new* if all of these hold:
  - the day-demeaned retest is ≥ 0.70;
  - for duration leads, the active-part retest is ≥ 0.70;
  - the C4 R² is < 0.25.
  Otherwise it is *not confirmed*, naming the check that failed. C3 is descriptive only. A different direction
  between attempts would lower the retest, not inflate it.
- **Result (`results/explore/leads.json`). All four leads: not confirmed (C1 fails).**
  - The raw retests reproduce Study 3b: 0.87, 0.87, 0.73, 0.86.
  - Day explains most of each feature's variance (η²): 0.89 / 0.96 / 0.78 / 0.85 for backpedal-45 duration, path
    efficiency, peak deceleration, and TE gauntlet duration.
  - The η² for draft year is the same, so the drill differed between years. Within a day, the retest drops to
    0.16 / 0.15 / −0.02 / 0.36.
  - C2: backpedal-45 duration is almost all active time. TE gauntlet active time has a retest of 0.54; its
    pre-onset time has 0.75, which is setup.
  - C3: 98% of backpedal-45 pairs break in opposite directions. The retest within those pairs is unchanged.
  - C4: R² from all nine measures is 0.04 to 0.12 (TE −0.07), so the leads were "new", but only as year-to-year
    setup differences.
  - **Consequence for 3b:** its retests did not remove the year effects. A drill set up differently each year can
    look reliable. No reliable-and-new athlete feature remains.

## 2026-10-17: Figure changes for the writeups (descriptive; no numbers change)

- **Figure 2** gains panel (b), Study 2 (DB). For each outcome: ΔR² for elastic net B+C (primary) and B+E, train-CV
  mean ± 1 sd and test value with its 95% bootstrap CI. The Study 1 family panel becomes (c).
- **Figure 4a** shows binned means instead of one point per prospect, so no individual prospect can be read off
  the figure before it goes public. Bins are 7 quantile bins of the feature (10 prospects each), with mean ± 1.96 SE
  of the outcome. Panel b (model ICE lines) is unchanged.
- **Figure 5 (new): reliability vs overlap.** It plots every (position, drill, feature) pair with both measures
  from Study 3b: retest ρ against the largest overlap with a stopwatch or size measure. The marker shows the feature
  family. Lines mark the 3b classes (retest 0.70, overlap 0.50). For the four 3b leads, an arrow runs from the raw
  retest down to the within-day retest from Study 3c.

## 2026-10-26: Wording corrections after advisor review (no new analysis)

- **Scope of the explanation.** Study 3b could estimate retest for only 3 of the 14 drills used in Studies 1 and 2
  (40-yard dash, DL pass-rush, DB backpedal-45; `n_two_attempts` in `results/explore/reliability_overlap.json`).
  The other 11 have 0 to 8 prospects with two attempts, including the four-bag drill behind LightGBM's top feature.
  The README, course report, and Phase 8 report now say the explanation holds for the drills that could be checked.
  The course report lists this under Limits.
- **"Setup or recording."** Study 3c shows the four leads vary by year. The 2023 event IDs use a different format,
  so a recording change fits as well as a setup change. The docs now say "setup or recording". "Not the athlete" holds.
- **Count fix.** Phase 8 report Section 9 said the extra information is noise in "92 of 96" pairs. Correct split:
  84 unreliable, 8 reliable but redundant, 4 reliable only because of year effects.
- **E1 wording.** "Almost exactly" (pooled R² 0.964 over five positions) became "closely", with the within-position
  overlap of peak speed with the 40 (|ρ| 0.78 to 0.97, Study 3b). No within-position R² was computed.

## 2026-10-29: Exploratory Study 4 "Proposal feedback checks" (pre-specified before running)

The instructor's proposal feedback arrived after both studies had run and both test sets were spent.
Study 4 answers it with exploratory checks. **Nothing here is pre-registered or confirmatory.**
The owner chose the checks on 2026-10-29 (A to D below). The owner rejected the first spec of check C because it
was redundant with the baseline, and approved the spec below.

**Common rules (A, C, D).**
- Training prospects only (70 DL, 57 DB). The code asserts that no test prospect is read.
- Use the same 10 × 5 `cv_folds` (seed 2027). Outcome scores are rebuilt per fold with `player_scores(fit_ids=…)`.
  Run the elastic net on the Phase 4 grid with an inner 5-fold search. Every transform is fit on the training fold.
- Metric: pooled out-of-fold R² per repeat against the fold training mean. ΔR² is paired within a repeat.
  Report the mean, sd, min, max, and the number of repeats with ΔR² > 0.
- Repeat SDs are not CIs, because the repeats share the same prospects. There is no multiplicity correction.
- **Reading rule:** a gain counts as "consistent" if its mean is > 0 and it is > 0 in at least 8 of 10 repeats.
  Otherwise it is a null.

**A. Baseline without draft position.** `B_nd` = `B` minus `log_pick` and `undrafted`; the year dummies stay.
Sets: `B`, `B_nd`, `B_nd+C` (with missing flags, like the primary `B+C`). Report R²(B) − R²(B_nd), the value of draft
position, and the tracking gain R²(B_nd+C) − R²(B_nd). All outcomes, both studies.

**B. Gain by draft class (descriptive).** Use the saved Phase 4 out-of-fold predictions (`oof_val.parquet`) for both
studies, with elastic net `B+C` vs `B` and all outcomes. For each repeat and draft class, compute R² within the class,
pooled over folds, against the fold training mean. Then compute ΔR². Report n per class, the mean ΔR², and the
repeats > 0. With about 20 prospects per class, this is descriptive.
**Consistent across classes** means ΔR² > 0 in at least 8 of 10 repeats in all three classes.

**C. Raw vs time- and distance-scaled change-of-direction (CoD) features.**
- Per trace, let T = trace duration (frames × 0.1 s, as for `duration`) and L = path length (sum of step distances).
- Scale the features: `peak_decel` × T²/L, `cut_entry_speed` × T/L, `cut_exit_accel` × T²/L. `cut_speed_kept`
  is already a ratio and is not changed. The scaled features are dimensionless, so they remove overall drill speed and size.
- Scale per trace, then average over attempts as in `per_player`. Nothing is fit, so nothing can leak.
- CoD drills are the pre-registered family: DL wave, four-bag, hoop, body control, club. DB uses W, box, TA1, TA2,
  after the Phase 3 QA reassignment.
- Arms: `B+CoD_raw` and `B+CoD_scaled`. Each is the baseline plus the first PC of that CoD feature set, built with the
  `FamilyComposite` code and fit in the fold. There are no missing flags.
- **Contrast:** R²(B+CoD_scaled) − R²(B+CoD_raw), paired. Each arm's gain over `B` is also reported.
- Outcomes: DL `first_step_accel` (primary for this check) and DB `break_accel`.
- Descriptive extra: Spearman between the raw and scaled composites, fit on all training prospects.

**D. Rookie-season outcome window (sensitivity).**
- Keep only plays with `season == draft_year`. Every other outcome rule is unchanged, including `min_plays`
  (50 for the tracking outcomes, 1 for get-off and tackles).
- Prospects without enough rookie plays drop out of that outcome only. The folds are not redrawn.
- The 2025 class's rookie window is all of its data, so its scores change only through the role means and prior.
- Sets: `B`, `B+C` (elastic net). All outcomes, both studies.
- Report:
  - n eligible by class;
  - split-half reliability of the rookie score on training prospects: odd vs even `game_id`, role-adjusted on training
    plays, at least 15 plays per half, Spearman-Brown, bootstrap 95% CI;
  - Spearman between rookie and full-window scores, both fit on all training prospects.

**E. Interval widths (no new run).** Describe, from `results/*/conformal_val.json`, the across-prospect SD of CV+
width over its mean, and Spearman(width, |error|). Split-conformal width is constant within a fold, so its reported
SD is fold-to-fold, not per-prospect. It is not used as evidence of varying width.

Output: `results/explore/feedback.json` (aggregates only). Code: `src/explore_feedback.py`.
- **Result (`results/explore/feedback.json`; run once; baseline CV R² matches Phase 4 exactly).**
  - **A.** Draft position added nothing in CV. R²(B) − R²(B_nd) ranged from −0.021 to +0.005; it was > 0 in 8 of 10
    repeats only for DB break speed. Without draft position, the DL first-step tracking gain is +0.017 (sd 0.026),
    > 0 in 9 of 10 repeats. This meets the reading rule. But R²(B_nd+C) is −0.010, so the model still does worse than
    predicting the mean. No other outcome meets the rule.
  - **B.** No outcome is consistent across classes. DL first-step ΔR² is positive in every class, at +0.018 / +0.003 /
    +0.013 (2023 / 2024 / 2025, n 25 / 20 / 25), but only 7 / 7 / 6 repeats are > 0.
  - **C.** Scaled minus raw: DL +0.003 (5 of 10 repeats > 0) and DB break acceleration +0.001 (6 of 10). Neither CoD
    arm gains consistently over B. Raw and scaled composites correlate at ρ 0.71 (DL) and 0.78 (DB), so the
    scaling changed the composite; it found no shape information.
  - **D.** The rookie window keeps 58 of 70 DL prospects for first-step acceleration and 51 of 57 DB prospects for
    the break outcomes. Rookie reliability: DL first step 0.952 [0.925, 0.975] (full window 0.961); DB tackles fall to
    0.37 [−0.17, 0.66]. Rookie and full-window scores correlate at ρ 0.81 to 0.92. No gain is consistent: DL
    first step −0.026 (3 of 10); DB break acceleration +0.0355 (7 of 10).
  - **E.** CV+ 80% width SD across prospects is 5% to 9% of the mean in all 15 cells. Spearman(width, |error|)
    ranges from −0.15 to −0.05, so it is negative in every cell.
  - **Count (added 2026-10-29, from `feedback.json`, no new run).** Study 4 has 31 tracking contrasts: A tracking
    gains 5, B class cells 15, C raw / scaled / difference 6, and D 5. The 5 draft-value contrasts are not counted.
    Two meet the per-contrast rule: A, DL first step without draft position (+0.017, 9/10); and a B cell, DL get-off
    in the 2025 class (+0.039, 9/10). The 2023 and 2024 get-off cells are negative, so B's across-class rule still fails.

## 2026-10-29: Exploratory Study 3d "Split-half consistency in single-attempt drills" (pre-specified before running)

Owner's request after Study 4. **Exploratory and descriptive**: no outcome is used.
Study 3b could measure test-retest reliability for only 3 of the 14 study drills, because the others were run
once per prospect. Study 3d asks whether the per-cut features are consistent *within* one attempt.
Code `src/explore_split.py`; output `results/explore/split_half.json`. Same population as 3b: non-sealed
prospects of each position, with the 33 sealed test prospects excluded. Same trace and cut code (`src/features.py`).
Thresholds reuse Study 3b's (0.70, 0.50, 30 prospects); no new threshold is chosen.

- **Cells.**
  - Primary: the 11 single-attempt study drills, DL wave, four-bag, hoop, body control, club;
    DB backpedal-90, W, box, gauntlet, TA1, TA2.
  - Calibration: the 4 Study 3b cells with a cut-feature retest: DB backpedal-45, DL pass-rush,
    DL short-zone breaks, OL pass-rush drop.
- **Features.** The three per-cut features, with the `features.py` definitions per cut: `cut_entry_speed`,
  `cut_speed_kept`, `cut_exit_accel`. The other seven features are one value per trace and cannot be split;
  Study 3d does not cover them.
- **Data per prospect.** The first attempt (lowest attempt number) with at least 2 cuts. Cuts in time order are
  split odd (1st, 3rd, …) vs even (2nd, 4th, …). Each half's value is the mean over its cuts.
  A sanity check asserts that the per-cut mean equals the trace feature.
- **Statistic.** Spearman ρ between halves across prospects, Spearman–Brown corrected (2ρ / (1 + ρ)).
  Bootstrap 95% CI from 1,000 draws of prospects. A cell-feature needs at least 30 prospects; fewer is "not testable".
  - **Primary: day-demeaned.** Subtract each combine day's mean from each half, within the cell. Day = date of
    the trace's first frame (Study 3c).
  - Also reported: raw (not demeaned).
- **Overlap.** Reused from Study 3b for the same cell and feature (`reliability_overlap.json`).
- **Classes.** Consistent: day-demeaned corrected value ≥ 0.70 and CI lower bound ≥ 0.50. New: overlap < 0.50.
- **Calibration.** In the 4 calibration cells, report split-half (day-demeaned) next to the 3b retest and the
  day-demeaned retest. Split-half shares the attempt's conditions, so it is expected to be an upper bound on retest.
- **Reading rule, fixed now.**
  - The explanation of the nulls extends to a single-attempt cell if no feature there is consistent and new.
  - A consistent-and-new feature is a lead. It is reported as such, not as evidence the studies missed a signal.
  - If split-half exceeds retest by more than 0.30 in most calibration cell-features, then "consistent" in a
    single-attempt drill is weak evidence of reliability across attempts. The writeup will say so.
- **Result (`results/explore/split_half.json`; run once, no code or threshold changes after seeing it; descriptive).**
  - **Coverage: 6 of the 11 single-attempt drills were testable.** DL wave, four-bag, hoop, body control; DB W, box.
    The other 5 had too few traces with at least 2 cuts (30 needed): DL run-and-club 13, DB backpedal-90 2,
    gauntlet 0, TA1 4, TA2 12. In the calibration set, only OL pass-rush drop was testable (75 prospects).
  - **Consistent and new: one cell-feature of 18 testable.** DB W-drill `cut_entry_speed`: day-demeaned
    Spearman–Brown 0.72 [0.57, 0.82], overlap 0.11. Three more reach 0.5 to 0.6 and fail: W exit
    acceleration (0.53), body-control entry speed (0.58) and speed kept (0.55). The other 14 are below 0.50.
  - **Invalid split in three drills.** Odd-vs-even Spearman ρ is negative in DL four-bag (entry speed −0.71, speed
    kept −0.37), hoop (−0.42, −0.65) and wave (speed kept −0.57). Cut position matters in these drills (see the post hoc cut-index
    profile below), so the halves differ systematically; the Spearman–Brown correction is not meaningful for ρ < 0 (values to −4.9). These
    cells are "split not valid", not "inconsistent". By the pre-set rule they do not contain a consistent-and-new
    feature, but this check cannot support the explanation for them.
  - **Calibration (one cell, three features).** Split-half minus retest, day-demeaned: +0.53, +0.43, −0.14; the
    pre-set trigger (most gaps > 0.30) is met. Within-attempt consistency can overstate consistency across attempts:
    OL pass-rush drop `cut_entry_speed` is 0.63 split-half but 0.11 retest.
  - **Reading.** The explanation is not extended to the 11 drills. It extends, weakly, to DB box and DL body control
    (no consistent-and-new feature). Four-bag, hoop, wave and five others remain unchecked. The one lead (W-drill
    entry speed) cannot be retested (3 prospects with two attempts) and is likely an upper bound.

- **Post hoc: cut-index profile (`results/explore/split_half_cutindex.json`; aggregates only; added after seeing the
  negative correlations; not a new test).** Mean feature value by cut index differs strongly within a drill. In the
  four-bag drill, speed kept rises from 0.20 (cut 1) to 0.67 (cut 3) and entry speed from 1.6 to 2.6 yd/s over cuts
  1 to 4. Cut counts also vary in wave (2 to 6 cuts, 35% odd), four-bag (2 to 7, 47% odd) and hoop (2 to 5, 34% odd),
  so one extra detected cut moves cuts between halves. Both mechanisms make odd-vs-even a poor split there. In W and
  box, 96 to 98% of prospects have 3 cuts, so the halves are cuts 1 and 3 against cut 2; body control always has 2
  cuts, so the halves are cut 1 against cut 2. There the correlation measures consistency across different cuts.
- **Marking rule (post hoc; revised before write-up).** First wording: mark ρ < 0 as "split not valid". That
  mislabels near-zero values (body-control exit acceleration −0.05, wave exit acceleration −0.08), whose corrected CIs
  span 0 and give no evidence of a systematic odd/even difference. Final rule: a cell-feature is marked
  "split not valid" when the upper bound of its day-demeaned corrected 95% CI is below 0; its Spearman–Brown value is
  then not shown. Five features qualify: four-bag entry speed and speed kept, hoop entry speed and speed kept, wave
  speed kept. The four-bag drill, behind LightGBM's top feature, is one of them.

## 2026-10-29: Correction to Study 3b (code bug; results change)

- **Bug.** `explore_rr.cell()` built the retest pairs from per-trace features without turning NaN into null.
  Traces with no cuts have NaN cut features, and Polars `drop_nulls` keeps NaN, so those attempts entered the retest
  as tied extreme ranks. Found when Study 3d recomputed the OL pass-rush-drop retest (3b: 0.278, 0.024, −0.140 on 118
  pairs; 3d: 0.115, −0.128, 0.033 on 65 pairs). Only the three cut features can be NaN in the 40 and the cells
  checked; the 40 traces have no NaN, so Study 3 (E2) is unchanged.
- **Fix.** `cell()` now converts NaN to null before building pairs. No threshold or definition changed. Study 3b was
  rerun once (`results/explore/reliability_overlap.json`).
- **Effect.**
  - Cut-feature retests need 30 pairs with at least one cut in both attempts. DB backpedal-45 and DL pass-rush no
    longer meet it, nor does DL short-zone breaks. Only OL pass-rush drop keeps its three (now 0.115, −0.128, 0.033).
  - Feature pairs with both measures: 96 to 87. Classes: unreliable-and-new 79 to 71, unreliable-and-redundant 5 to 4;
    reliable-and-redundant 8 and reliable-and-new 4 are unchanged. Retest-vs-overlap Spearman 0.313 to 0.401.
  - The four 3c leads (backpedal-45 duration, path efficiency, peak deceleration; TE gauntlet duration) and their
    retests are unchanged, as are 3c's results.
  - No study drill has a cut-feature retest. Retest exists for the non-cut features of the 40, DL pass-rush and DB
    backpedal-45 only.
- **Documents corrected:** figure 5 and its alt text, the course report and supplement, the Phase 8 report, README.
- **Sweep for the same NaN pattern (2026-10-29, after the fix).**
  - `explore_leads.pairs()` and `explore.reliability()`: no NaN in the columns they use (leads) or in the 40 traces
    (Study 3). Study 3c was rerun and is identical to the saved `leads.json`.
  - `trial_groups.py` (the group trial that chose DL): uses its own five simple per-trace features, which cannot be
    NaN, and `nan_policy="omit"`. Not affected; `group_trial.md` stands.
  - `features.per_player` averages attempts with a mean that propagates NaN. In the frozen studies, a prospect with a
    zero-cut attempt and a valid attempt in the same change-of-direction drill would lose that feature. Count: 0
    prospects in Study 1 and 0 in Study 2 (the 36 and 39 such cases are in drills outside the studies' cut features).
    Nothing in Studies 1 and 2 changed.
  - Study 3d's rerun differed from its first run only in the third decimal of some bootstrap CIs, because its pairs
    were built in unordered group-by order. The pairs are now sorted by prospect, the final run is reproducible
    (two runs identical), and every 3d number in the documents is from it. Point estimates did not change.
  - Test added: `tests/test_explore_rr.py`.
