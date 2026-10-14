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
