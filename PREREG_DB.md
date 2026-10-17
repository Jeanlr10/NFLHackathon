# Pre-registration, Study 2: Combine movement and the NFL break on the ball (DB)

Document: BDB-DOC-004  
Revision: 0.3  
Date: 2026-10-17  
Status: Approved (owner, 2026-10-17)  
Owner role: Author (Jean-Luc Robitaille)  
Applies to: Study 2 (Combine position `DB`); analysis code from the commit that adds this file

## 1. Purpose and status

This document fixes the design of Study 2 before any model sees a DB outcome.
Study 1 (`PREREG.md`, DL) is finished, and its test set is spent.
Study 2 asks the same question in a new position group, with its own sealed test set.
Changes after this file is committed go in `DECISIONS.md` with a reason.

Study 2 copies Study 1's methods unless this document says otherwise.
Section 9 lists every planned difference and the Study 1 result that motivated it.
Numbers come from `results/group_trial.md` and `results/db/phase2_summary.json`.

## 2. Question and hypotheses

For defensive backs, do physics features from 10 Hz Combine drill tracking predict in-game movement beyond draft
position, body size, and standard drill times?

- **H1 (co-primary, one per outcome):** `B+C` has higher held-out R² than `B` (elastic net).
- A gain near zero is a valid result and will be reported as such.

## 3. Population and linkage

- **Group:** Combine position `DB`, 122 prospects, draft classes 2023 to 2025. Chosen by the owner on 2026-10-17.
  No Combine-to-NFL association for DBs had been computed at that time.
- **Linkage:** join on `nfl_id` (`src/link.py`). 96 of 122 linked (78.7%). The 26 unmatched have no
  regular-season plays (15 undrafted, 11 drafted).
- **Plays:** regular season only. Plays nullified by penalty are excluded.
- **Eligibility:** at least 50 valid break plays (Section 4). The owner chose 50 from the play-count
  distribution only. It matches Study 1 and falls in a gap of that distribution. Eligible: 72 (23/29/20 by class).

## 4. Outcomes (`src/db_outcomes.py`)

All three outcomes are co-primary. They are the three DB candidates from the group trial.

| Outcome | Play-level value | Plays used | Trial reliability (role-adjusted) |
| --- | --- | --- | --- |
| `break_speed` | Speed (yd/s) at the end of the 1.0 s window after `pass_forward` | Break plays | 0.69 [0.45, 0.82] |
| `break_accel` | Peak acceleration (yd/s²) within 1.0 s after `pass_forward` | Break plays | 0.64 [0.36, 0.83] |
| `tackle_any` | 1 if the player made or assisted a tackle, else 0 | All plays | 0.68 [0.41, 0.83] |

- **Break play:** the player's own tracking has a `pass_forward` frame, he was not blitzing, and all 10 frames
  of the window 0 < t ≤ 1.0 s exist. This uses the same window rule as Study 1.
- **Player score:** the Study 1 method (`src/outcomes.py`). Subtract the `lined_up_position` mean, average per player,
  then apply normal-normal empirical-Bayes shrinkage. All parameters are fit on training prospects only.
- `tackle_any` is binary. The normal-normal shrinkage is an approximation for it, and it is accepted.

## 5. Split (`src/split.py`, unchanged)

- One row per prospect, stratified by draft year × round tier. Seed 2027.
- **80/20:** 57 train, 15 test (test by class 4/6/5).
- Test-ID hash `fadbe0d1e41ca67b`. Train-ID hash `0a15f058f41bface`.
- Tuning and selection use repeated stratified 5-fold CV (10 repeats) inside train only.
- **The test set is used once, in the Study 2 final run.** No tuning after it is seen.

## 6. Features

**Baseline `B`:** log draft pick (undrafted = 260), undrafted flag, draft-year dummies, height, weight, arm length,
40, 10-yd split, vertical, broad jump.
Rule from Study 1: exclude a measurement missing for more than half of the eligible prospects.
For DBs this excludes 3-cone (55 of 72 missing), shuttle (50), and bench (43).
Missing values use the training median plus a missing indicator.

**Tracking (`src/features.py`, same feature code and thresholds as Study 1).**
Drills with at least 100 DB prospects (the Study 1 rule):
`FORTY_YARD_DASH`, `BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION`, `BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL`,
`W_DRILL`, `BOX_DRILL`, `GAUNTLET_DRILL`, `TERYL_AUSTIN_DRILL_1`, `TERYL_AUSTIN_DRILL_2`.
Features are computed per attempt and averaged over a player's attempts (40: best attempt).

1. **Start** (40, both backpedal drills): peak acceleration in the first 1.0 s after movement onset; time to 2 yd
   and to 5 yd of displacement.
2. **Change of direction** (both backpedal drills, W, box, Teryl Austin 1 and 2): peak deceleration; per cut,
   entry speed, speed kept, and exit acceleration, averaged over cuts.
3. **Efficiency** (all eight drills): path efficiency, peak speed, total duration.

This gives 57 tracking features and 8 per-drill missing flags.
Phase 3 QA plots must be approved by the owner before any model is fit.
The QA can reassign a drill between families only if its traces show the family's movement is absent.
For example, a drill with no cuts leaves the change-of-direction family. Any reassignment is logged before modeling.

## 7. Models (as Study 1, `src/models.py`)

- Elastic net (primary learner), with the Study 1 grids. LightGBM on `B` and `B+F` as a robustness check.
- Feature sets: `B`, `B+F`, `B+C` (primary), `B+C_noflags`, `B+E`.
- **Trace encoder (`B+E`):** retrained with the Study 1 architecture and settings. The training traces exclude
  **both** studies' test prospects. The player embedding is the mean over that player's DB drill traces from Section 6.
  Study 1's numbers keep its original encoder.
- Every transform is fit on the training fold only.

## 8. Metrics and tests

- **Primary, per outcome:** test ΔR² (`B+C` − `B`, elastic net), against the training mean.
  The 95% bootstrap CI resamples test prospects (10,000 draws, paired).
  One-sided bootstrap p = (1 + #draws with ΔR² ≤ 0) / 10,001.
  **Holm correction across the 3 outcomes.**
- **Secondary:** CV ΔR² and Spearman in train; `B+F`, `B+E`, `B+C_noflags`; LightGBM.
- **Family tests:** for each family and outcome, the Study 1 permutation test (1,000 permutations, fixed full-train
  hyperparameters). **Holm across all 9 tests.**
- **Uncertainty:** CV+ and split conformal at 80% and 90%, coverage and width, as in Study 1.
- **Abstention (primary rule):** keep the 70% of test prospects with the narrowest CV+ 80% intervals.
  The threshold uses only the test prospects' interval widths, which never involve test outcomes.
  Report MAE and coverage for kept vs abstained prospects, plus the abstention curve.
- **Abstention (secondary rules):** (a) the Study 1 rule, with the threshold taken from train CV;
  (b) normalized split conformal, with the Study 1 difficulty model, now pre-registered.
- **Bust label:** bottom third of the training scores, per outcome. AUC and Brier.

## 9. Planned differences from Study 1

| Change | Reason (Study 1 evidence) |
| --- | --- |
| Three co-primary outcomes with Holm | The owner asked to test all three candidates. Holm keeps the family-wise error at 5%. |
| One-sided bootstrap p for the primary | Holm needs p-values. Study 1 reported only a CI. |
| Abstention threshold from the test widths | In Study 1 the train-CV threshold abstained on 0 of 18 test prospects. Full-train intervals are narrower than fold intervals. |
| Normalized conformal pre-registered | It met its criterion in Study 1 train CV and held its direction on test (exploratory). |
| Encoder retrained without both test sets | DB test traces must stay out of encoder training. |
| `B+C_noflags` reported next to `B+C` | In Study 1 the missing flags drove most of the test loss. `B+C` stays primary for comparability. |

## 10. What counts as a result

- **Positive for an outcome:** Holm-adjusted p < 0.05 and a CV gain in the same direction.
- **Null:** otherwise. Each null is reported with its CI, CV estimate, and family results.
- **Replication reading:** Study 2 replicates Study 1's null if no outcome is positive.
- With 15 test prospects the CIs will be wide. The CV estimate (57 prospects) carries most of the evidence.

## Revision history

| Revision | Date | Change |
| --- | --- | --- |
| 0.1 | 2026-10-17 | First draft for owner review |
| 0.2 | 2026-10-17 | Approved by the owner; committed before any DB feature or model |
| 0.3 | 2026-10-17 | Date correction only: 2026-10-18 changed to 2026-10-17 to match the git history. No design change |
