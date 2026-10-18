# Project Glossary

Document: BDB-DOC-003  
Revision: 0.2  
Date: 2026-10-17  
Status: Draft  
Owner role: Author (Jean-Luc Robitaille)  
Applies to: NFL Big Data Bowl 2027 / CSCE 883 project documents; analysis code at commit 6f8556c

## 1. Purpose

This glossary defines the terms that this project uses.
It follows Section 7 of the Atladyne Documentation Standard (ATL-DOC-001).
Use these terms with these meanings in all project documents.
Add a new term here before you use another name for it.

## 2. Terms

| Term | Meaning |
| --- | --- |
| abstention rule | A rule that declines a prediction when its conformal interval is wider than a threshold (Study 1: set in training CV; Study 2: set from the test prospects' widths) |
| alignment adjustment | Subtraction of the mean for the player's lined-up position (`lined_up_position`) on each play |
| analysis plan | The pre-registered plan in `PREREG.md`, committed before any model was fit |
| baseline | Log draft pick, undrafted flag, draft year, height, weight, arm length, 40, 10-yard split, vertical, and broad jump (feature set `B`); Study 1 also includes bench; 3-cone and shuttle are excluded |
| break acceleration | Peak `a` (yd/s²) within 0 < t ≤ 1.0 s after the player's `pass_forward` frame, on non-blitz plays (Study 2) |
| break speed | Speed `s` (yd/s) at the end of the 1.0 s window after `pass_forward`, on non-blitz plays (Study 2) |
| bust | A prospect in the bottom third of the training outcome scores |
| combine day | The calendar date of a drill trace's first frame; in the drills checked by Study 3c, each draft year spans one or two days |
| conformal interval | A prediction interval that aims to contain the true value with a stated probability, such as 80% or 90% |
| cut | A local maximum, above 45°, of the turn angle between displacement over the previous 0.5 s and the next 0.5 s |
| CV | Repeated stratified 5-fold cross-validation inside the training prospects (10 repeats) |
| CV+ | The jackknife+ method with CV folds in place of leave-one-out fits [barber2021] |
| DB | Defensive back (Combine position `DB`) |
| DL | Defensive lineman (Combine position `DL`) |
| drill trace | The 10 Hz tracking record of one attempt at one Combine drill |
| eligible prospect | A linked prospect with at least 50 plays that have a valid primary outcome (Study 1: 88 DL; Study 2: 72 DB) |
| empirical-Bayes shrinkage | A normal-normal adjustment that pulls each player average toward the group mean, more for players with few plays |
| exploratory study | An analysis pre-specified in `DECISIONS.md` but run without a sealed test set (Studies 3, 3b, 3c) |
| family composite | The first principal component of one family's standardized features, fit on training prospects |
| family | A group of tracking features: start, change of direction, or efficiency |
| first-step acceleration | Peak `a` (yd/s²) in the frames 0 < t ≤ 1.0 s after the player's `ball_snap` frame; the Study 1 primary outcome |
| get-off time | `player_get_off` (Next Gen Stats), in seconds from the snap to first movement; the Study 1 secondary outcome |
| new (feature) | A tracking feature whose overlap is below 0.50 |
| NGS | Next Gen Stats, the NFL tracking statistics in the player-play records |
| overlap | The largest absolute Spearman ρ between a tracking feature and any stopwatch or size measure, within one position |
| prospect | A player in the Combine data (draft classes 2023–2025) |
| reliable (feature) | A tracking feature whose test-retest reliability is at least 0.70 |
| split-half reliability | The correlation between a player's averages in odd and even games, with the Spearman–Brown correction |
| stopwatch times | The official 40-yard dash, 10-yard split, 3-cone, and shuttle times |
| Study 1 | The pre-registered DL study (`PREREG.md`) |
| Study 2 | The pre-registered DB study (`PREREG_DB.md`) |
| tackle rate | The share of a player's plays with a tackle or an assist (`tackle_any`, Study 2) |
| test prospects | The sealed 20% test split of a study (Study 1: 18; Study 2: 15); each used once |
| test-retest reliability | The Spearman ρ between a prospect's first two attempts at the same drill |
| trace encoder | The self-supervised 1D-CNN autoencoder that learns embeddings from unlabeled drill traces |
| training prospects | The 80% training split of a study (Study 1: 70; Study 2: 57) |

## Revision history

| Revision | Date | Change |
| --- | --- | --- |
| 0.1 | 2026-10-16 | First version, with the terms in the proposal (BDB-DOC-001 revision 0.6). Draft |
| 0.2 | 2026-10-17 | Added Study 2 and exploratory-study terms for the course report (BDB-DOC-006); generalized study-specific terms. Draft |
