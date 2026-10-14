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
