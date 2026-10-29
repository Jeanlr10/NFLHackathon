# Phase 8 Working Report: Combine Drill Tracking and NFL Movement

Document: BDB-DOC-005  
Revision: 0.8  
Date: 2026-10-29  
Status: Draft (working notes for the course report and Kaggle writeup)  
Owner role: Author (Jean-Luc Robitaille)  
Applies to: Studies 1 and 2 (commit bc5d55f) and exploratory Studies 3, 3b, 3c, 3d, and 4

## 1. Purpose

This report collects the results of both confirmatory studies in one place.
It is the source for the CSCE 883 course report and the Kaggle writeup.
Every number comes from a file in `results/`; the file is named next to each table.
Section 8 is reserved for the exploratory search for positive results.

## 2. Question

Do physics features from 10 Hz NFL Scouting Combine drill tracking predict in-game NFL movement?
The comparison is against a baseline of draft position, body size, and standard stopwatch drills.
Each study was pre-registered before any model saw an outcome, and each sealed its own test set.

| | Study 1 | Study 2 |
| --- | --- | --- |
| Position group | Defensive line (DL) | Defensive backs (DB) |
| Pre-registration | `PREREG.md` | `PREREG_DB.md` |
| Prospects / linked / eligible | 118 / 98 / 88 | 122 / 96 / 72 |
| Train / test | 70 / 18 | 57 / 15 |
| Outcomes | First-step acceleration (primary), get-off (secondary) | Break speed, break acceleration, tackle rate (co-primary, Holm) |
| Tracking features | 50 | 49 |

Sources: `results/phase2_summary.json`, `results/db/phase2_summary.json`, `results/features_summary.json`,
`results/db/features_summary.json`.

## 3. Data and outcomes

- **Combine tracking:** 10 Hz player traces from the drills. Study 1 used 7 DL drills; Study 2 used 8 DB drills.
- **NFL tracking:** regular-season 2023 to 2025. Plays nullified by penalty are excluded.
- **DL first step:** peak acceleration (yd/s²) in the 1.0 s after the snap.
- **DB break on the ball:** speed at 1.0 s and peak acceleration within 1.0 s after the pass is thrown;
  only non-blitzing plays. **DB tackle rate:** share of plays with a tackle or assist.
- **Player score:** play values minus the mean for the player's alignment, averaged, then empirical-Bayes shrinkage.
  All parameters are fit on training prospects only.
- **Eligibility:** at least 50 valid plays for the primary outcome(s), set from the play-count distribution.

## 4. Methods

- **Baseline (B):** log draft pick, undrafted flag, draft-year dummies, height, weight, arm length, 40, 10-yd split,
  vertical, broad jump; bench for DL only. Measurements missing for most prospects are excluded.
- **Tracking features:** three families per drill. Start: acceleration, time to 2 and 5 yd. Change of direction:
  cuts, entry speed, speed kept, exit acceleration, peak deceleration. Efficiency: path efficiency, peak speed, duration.
- **Feature sets:** B; B+C (primary: one principal-component composite per family, plus per-drill missing flags);
  B+C without flags; B+F (all features); B+E (embeddings from a self-supervised 1D-CNN trace autoencoder).
- **Learners:** elastic net (primary) and LightGBM (robustness check).
- **Validation:** nested repeated stratified CV (10 × 5 outer, 5-fold inner) inside train. Outcome scores are
  rebuilt inside every outer fold.
- **Test:** one run per study. Paired bootstrap (10,000 draws) for ΔR²; family permutation tests (1,000), Holm.
- **Uncertainty:** CV+ and split conformal intervals at 80% and 90%; abstention on interval width; a bust label
  (bottom third of training scores) scored by AUC and Brier.

## 5. Results: Study 1 (DL)

**Train CV** (`results/models_val.json`; mean over 10 repeats, ΔR² vs the same learner's B):

| Model | Primary R² | ΔR² (sd) | Repeats with gain |
| --- | --- | --- | --- |
| Elastic net B | −0.036 | — | — |
| Elastic net B+C | −0.025 | +0.011 (0.021) | 7 / 10 |
| Elastic net B+C, no flags | −0.035 | +0.001 (0.011) | 5 / 10 |
| Elastic net B+F | −0.066 | −0.030 (0.066) | 4 / 10 |
| Elastic net B+E | −0.032 | +0.005 (0.029) | 6 / 10 |
| LightGBM B+F | +0.062 | +0.079 (0.069) | 9 / 10 |

**Test, 18 prospects** (`results/final.json`):

| Model | Test ΔR² | 95% bootstrap CI |
| --- | --- | --- |
| Elastic net B+C (primary) | −0.185 | [−0.451, −0.021] |
| Elastic net B+C, no flags | −0.010 | [−0.046, 0.043] |
| Elastic net B+F | −0.216 | [−0.496, −0.022] |
| Elastic net B+E | +0.026 | [−0.069, 0.100] |
| LightGBM B+F | −0.078 | [−0.176, 0.006] |

- **Primary verdict: negative.** The CI lies below 0. Most of the loss comes from the missing-drill flags.
- **Family tests:** start, change of direction, and efficiency all null (Holm p = 0.72 each).
- **The LightGBM CV gain did not hold on test.** It is the clearest case of CV optimism in the project.
- **Secondary outcome (get-off):** baseline CV R² 0.184; tracking gains about 0 in CV and on test.

## 6. Results: Study 2 (DB)

**Train CV** (`results/db/models_val.json`): ΔR² for elastic net B+C vs B is +0.005 (break speed),
−0.003 (break acceleration), and −0.005 (tackle rate). The baseline itself has CV R² between −0.033 and −0.008.

**Test, 15 prospects** (`results/db/final.json`; Holm across the 3 outcomes):

| Outcome | Test ΔR² (B+C − B) | 95% CI | Holm p | Verdict |
| --- | --- | --- | --- | --- |
| Break speed | 0.000 | [0.000, 0.000] | 1.00 | null |
| Break acceleration | −0.002 | [−0.073, 0.064] | 1.00 | null |
| Tackle rate | −0.013 | [−0.064, 0.051] | 1.00 | null |

- For break speed, the full-train tuning zeroed every coefficient: each elastic net predicts the training mean.
- **Family tests:** none of the 9 significant (Holm p = 1.00).
- **One secondary signal:** B+E on break acceleration, test ΔR² +0.106 [0.013, 0.236], uncorrected p 0.012.
  Its CV gain was −0.014, and it is one of about 15 secondary comparisons. It is treated as likely chance.
- **Study 2 replicates Study 1's null.**

## 7. Results: uncertainty and abstention (both studies)

| | Study 1 (DL, B+C) | Study 2 (DB, B+C) |
| --- | --- | --- |
| CV+ 80% coverage, train CV | 0.76 | 0.78 to 0.81 |
| CV+ 90% coverage, train CV | 0.89 | 0.89 to 0.92 |
| CV+ 80% coverage, test | 0.78 | 0.87 to 0.93 |
| Width vs error (Spearman), train CV | −0.11 | −0.14 to −0.06 |
| Bust AUC, train CV | 0.48 | 0.45 to 0.46 |

Sources: `results/conformal_val.json`, `results/db/conformal_val.json`, `results/final.json`, `results/db/final.json`.

- **Intervals are close to calibrated** in both studies.
- **Width-based abstention fails in both studies.** Prospects with the widest intervals have *smaller* errors.
  Abstaining raises the error of the kept prospects. This holds for the pre-registered rule, for the test-width
  rule of Study 2, and mostly for normalized split conformal.
- **The bust label is not predictable** from these models (AUC near 0.5).

## 8. What Combine tracking does tell us (exploratory Study 3)

Pre-specified in `DECISIONS.md` (2026-10-17) before it ran; **exploratory**, with no sealed test set.
It pools all five positions through the tracked 40-yard dash: 392 prospects, excluding both studies' 33 test
prospects. Source: `results/explore/explore.json`.

**E1, validity: positive.** Six tracked-40 features predict the stopwatch times closely (CV R², pooled over five positions;
within position, peak speed overlaps the 40 at |ρ| 0.78 to 0.97, Study 3b):

| Stopwatch time | Tracked 40 only | Tracked 40 + position |
| --- | --- | --- |
| 40-yard dash | 0.964 | 0.967 |
| 10-yard split | 0.859 | 0.899 |

The tracking measures what the stopwatch measures, and does so accurately.

**E2, reliability vs new information: explains the nulls.**

| Tracked-40 feature | Test-retest ρ | Largest overlap with a stopwatch time |
| --- | --- | --- |
| Peak speed | 0.98 | 0.97 (40) |
| Duration | 0.81 | 0.80 (3-cone) |
| Start acceleration | 0.57 | 0.65 (3-cone) |
| Path efficiency | 0.43 | 0.06 (vertical) |
| Time to 5 yd | 0.42 | 0.39 (3-cone) |
| Time to 2 yd | 0.31 | 0.20 (3-cone) |

Retest uses 352 prospects with two attempts. Overlaps with the 3-cone use only prospects who ran it.
The features that repeat reliably duplicate the stopwatch. The features that add new information barely
repeat from one attempt to the next. Little reliable, non-redundant signal is left to predict anything with.
The group trial showed the same pattern in the DL and DB drills (`results/group_trial.md`).

**E3 and E4, draft position and career starts: null.**

| Outcome | Baseline CV R² | + tracked 40 | ΔR² (sd) | Repeats with gain | Holm p |
| --- | --- | --- | --- | --- | --- |
| Log draft pick | 0.126 | 0.120 | −0.005 (0.011) | 3 / 10 | 0.20 |
| Career starts per season | 0.494 | 0.493 | −0.001 (0.007) | 6 / 10 | 0.22 |

The tracked 40 adds nothing to the timed 40 for predicting where a player is drafted or how often he starts.

**Study 3b, every drill and position (exploratory, descriptive).** Pre-specified in `DECISIONS.md` (2026-10-17).
The E2 analysis was repeated for all 56 (position, drill) cells with at least 30 prospects and all ten trace features.
Source: `results/explore/reliability_overlap.json`.

- **Retest is measurable in only 12 cells.** Most drills are run once per prospect.
- Of the 87 (cell, feature) pairs with both measures: 71 unreliable and new, 8 reliable and redundant,
  4 unreliable and redundant, **4 reliable and new**. (Corrected 2026-10-29 after a NaN bug fix; the first run
  reported 96 pairs, 79 and 5. See DECISIONS.) "Reliable" means retest ρ ≥ 0.70; "new" means overlap < 0.50.
- Across pairs, retest and overlap correlate at ρ = 0.40: the reliable features tend to repeat the stopwatch.

| Reliable and new feature | Retest ρ [95% CI] | Overlap (measure) | Prospects with 2 attempts |
| --- | --- | --- | --- |
| DB backpedal-45 duration | 0.87 [0.81, 0.90] | 0.50 (shuttle) | 104 |
| DB backpedal-45 path efficiency | 0.86 [0.81, 0.90] | 0.48 (shuttle) | 104 |
| DB backpedal-45 peak deceleration | 0.73 [0.63, 0.79] | 0.33 (shuttle) | 104 |
| TE gauntlet duration | 0.86 [0.73, 0.93] | 0.34 (40) | 40 |

**Reading (revised by Study 3c below).** The tradeoff from E2 holds for almost every drill, but not all.
Study 2 used the backpedal-45 duration and path efficiency (efficiency family) and was still null.
So for DBs, the null comes from the outcomes and the small sample, not from unreliable features alone.
These four features are leads for future work, not findings.
They may partly reflect the drill protocol (cue timing, break direction per attempt), which was not checked.

**Study 3c, are the four leads athlete or setup? (exploratory, descriptive).** Pre-specified in `DECISIONS.md`
(2026-10-17). Source: `results/explore/leads.json`.

| Lead | Raw retest | Share of variance from combine day (η²) | Retest within day | Verdict |
| --- | --- | --- | --- | --- |
| DB backpedal-45 duration | 0.87 | 0.89 | 0.16 | not confirmed |
| DB backpedal-45 path efficiency | 0.87 | 0.96 | 0.15 | not confirmed |
| DB backpedal-45 peak deceleration | 0.73 | 0.78 | −0.02 | not confirmed |
| TE gauntlet duration | 0.86 | 0.85 | 0.36 | not confirmed |

- Day and draft year explain the same share, so **the differences are between years**: drill setup or recording.
  The 2023 event IDs use a different format, so a recording change fits as well as a setup change.
  The features repeat because both attempts share the same year's conditions, not because of the athlete.
- Other checks: break direction does not explain it (98% of pairs break in opposite directions, retest unchanged).
  TE gauntlet duration is partly pre-movement time (retest 0.75), which is also setup.
- **Revised reading of 3b:** no reliable, athlete-driven feature that is new relative to the stopwatch remains.
  The reliability–redundancy tradeoff holds for every drill checked. Retests that do not remove year effects
  can overstate reliability.

**Study 3d, split-half consistency of cut features in single-attempt drills (exploratory, descriptive).**
Pre-specified in `DECISIONS.md` (2026-10-29). Source: `results/explore/split_half.json`, `split_half_cutindex.json`.

- **Coverage:** 6 of the 11 single-attempt drills have 30 or more prospects with 2+ cuts (wave, four-bag, hoop, body
  control, W, box). Run-and-club (13), backpedal-90 (2), gauntlet (0), TA1 (4) and TA2 (12) are not testable.
- **Invalid splits (5 features, corrected CI upper bound below 0):** four-bag entry speed (ρ −0.71) and speed kept
  (−0.36), hoop entry speed (−0.42) and speed kept (−0.65), wave speed kept (−0.57). Post hoc profile: feature values differ strongly by cut index, and cut counts vary (34% to 47% odd).
  Marked "split not valid"; four-bag is the drill behind LightGBM's top feature.
- **One lead:** DB W-drill entry speed, day-demeaned corrected 0.72 [0.57, 0.82], overlap 0.11. Only 3 W-drill
  prospects have two attempts, so it cannot be retested.
- **Calibration (OL pass-rush drop, the only testable cell):** split-half exceeds retest by +0.53 and +0.43 for two of
  three features. Within-attempt consistency can overstate consistency across attempts.
- **Reading:** the explanation is not extended to the single-attempt drills. Box and body control show no
  consistent-and-new feature (weak support). No change-of-direction drill in Studies 1 and 2 has enough repeat
  attempts for a retest (at most 8 prospects), so the "does not repeat" finding never reached those features.

## 8b. Proposal feedback checks (exploratory Study 4)

The instructor's proposal feedback came after both test sets were spent.
Study 4 answers it in training CV only (`results/explore/feedback.json`; DECISIONS 2026-10-29).
A gain counts as consistent if its mean is above 0 and it is above 0 in at least 8 of 10 repeats.
Repeat SDs are not CIs, and there is no multiplicity correction.

| Check | DL first-step acceleration | DB break acceleration |
| --- | --- | --- |
| Draft position, R²(B) − R²(B_nd) | −0.009 (2/10) | −0.007 (4/10) |
| Tracking without draft, B_nd+C vs B_nd | **+0.017 (9/10)** | −0.006 (2/10) |
| Rookie season only, B+C vs B | −0.026 (3/10) | +0.0355 (7/10) |
| By class 2023 / 2024 / 2025, B+C vs B | +0.018 (7) / +0.003 (7) / +0.013 (6) | −0.009 (3) / −0.005 (3) / +0.012 (5) |
| Raw CoD composite, B+CoD vs B | +0.002 (4/10) | +0.0025 (5/10) |
| Scaled CoD composite vs B | +0.0047 (6/10) | +0.0034 (7/10) |
| Scaled minus raw CoD composite | +0.003 (5/10) | +0.001 (6/10) |

- **Draft position** added nothing in CV for any outcome (R² change −0.021 to +0.005).
- **Movement transfer (the feedback's hypothesis):** the CoD composite over B (which holds the 40 and 10-yd split)
  gains +0.002 (DL) and +0.0025 (DB); scaled, +0.0047 and +0.0034. None is consistent. This matches the Study 1
  CoD family permutation test (Holm p 0.72).
- **2 of 31 tracking contrasts meet the rule.** (1) DL first step without draft position, +0.017 (9/10). That set
  includes the missing-drill flags, which drove the Study 1 test loss; its R² is still −0.010. (2) DL get-off in the
  2025 class only (+0.039, 9/10); 2023 and 2024 are negative. Neither has a test, because Study 4 came after the test runs.
- **Shape caveat:** T is the whole trace, including pre-onset standing time, which Study 3c tied to setup.
- **Shape:** time- and distance-scaled CoD features (speed × T/L, acceleration × T²/L) correlate with the raw
  composite at ρ 0.71 (DL) and 0.78 (DB), and add nothing over it.
- **Rookie window:** keeps 58 of 70 DL and 51 of 57 DB prospects for the tracking outcomes. DL first-step
  reliability holds (0.952 vs 0.961); DB tackle reliability falls to 0.37 [−0.17, 0.66]. No consistent gain.
- **Interval widths:** CV+ 80% width varies by 5% to 9% of its mean across prospects, in all 15 cells, and
  Spearman(width, |error|) is negative in all 15 (−0.15 to −0.05). Split-conformal width is constant within a fold.

## 9. Lessons for the writeups

1. **What tracking does tell you:** the same thing as the stopwatch, closely (pooled R² 0.96 for the 40). Of 87
   drill-feature pairs with repeat attempts, 75 are unreliable, 8 are reliable but repeat the stopwatch, and 4
   looked reliable only because of year-to-year differences (Study 3c). This explains the nulls for the drills
   that could be checked: only 3 of the 14 drills in Studies 1 and 2 have repeat attempts.
2. **Check reliability within setup.** A drill run or recorded differently each year looks reliable across prospects.
3. **Replicated null.** Two groups, different drills and outcomes, one pre-registered design: tracking adds nothing
   over the baseline for these outcomes.
4. **The baseline is weak too.** For DBs, Combine information as a whole explains about none of the NFL movement.
5. **CV optimism.** LightGBM gained +0.079 in DL CV and lost on test.
6. **Missing-drill flags are a trap.** They looked harmless in CV and drove the DL test loss.
7. **Width-based abstention can invert.** Calibrated intervals still flagged the easiest prospects as uncertain.
   CV+ widths varied by only 5% to 9%, so there was little signal to abstain on.
8. **Feedback checks (Study 4).** Draft position, draft class, movement shape, and the rookie window do not change
   the reading. The one positive check (DL without draft position) is exploratory and untested.

## 10. Limits

- Small samples: 70 and 57 training prospects; 18 and 15 test prospects. Test CIs are wide.
- Three draft classes; 2025 prospects have one season of NFL play.
- Outcomes are movement proxies, not measures of player value.
- Single seed (2027) by design.
- Study 4 was added after the test runs; it has training CV only.

## Revision history

| Revision | Date | Change |
| --- | --- | --- |
| 0.1 | 2026-10-17 | First draft: Studies 1 and 2 |
| 0.2 | 2026-10-17 | Section 8: exploratory Study 3 results |
| 0.3 | 2026-10-17 | Section 8: Study 3b, reliability vs overlap for every drill and position |
| 0.4 | 2026-10-17 | Date correction: 2026-10-18 changed to 2026-10-17 to match the git history |
| 0.5 | 2026-10-17 | Section 8: Study 3c; the four 3b leads are year-to-year setup differences |
| 0.6 | 2026-10-26 | Scope the explanation to drills with repeat attempts; 'setup or recording'; fix the 92-of-96 count in Section 9 |
| 0.7 | 2026-10-29 | Section 8b: exploratory Study 4 (proposal feedback checks); lessons 7 and 8; limit on Study 4 |
| 0.8 | 2026-10-29 | Correct Study 3b counts (96 to 87 pairs) after a NaN bug fix; add Study 3d |
