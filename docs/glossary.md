# Project Glossary

Document: BDB-DOC-003  
Revision: 0.1  
Date: 2026-10-16  
Status: Draft  
Owner role: Author (Jean-Luc Robitaille)  
Applies to: NFL Big Data Bowl 2027 / CSCE 883 project documents; analysis code at commit 5117afc

## 1. Purpose

This glossary defines the terms that this project uses.
It follows Section 7 of the Atladyne Documentation Standard (ATL-DOC-001).
Use these terms with these meanings in all project documents.
Add a new term here before you use another name for it.

## 2. Terms

| Term | Meaning |
| --- | --- |
| abstention rule | A rule that declines a prediction when its conformal interval is wider than a threshold set in training CV |
| alignment adjustment | Subtraction of the mean for the player's lined-up position (`lined_up_position`) on each play |
| analysis plan | The pre-registered plan in `PREREG.md`, committed before any model was fit |
| baseline | Log draft pick, undrafted flag, draft year, height, weight, arm length, 40, 10-yard split, vertical, broad jump, and bench (feature set `B`); 3-cone and shuttle are excluded |
| conformal interval | A prediction interval that aims to contain the true value with a stated probability, such as 80% or 90% |
| CV | Repeated stratified 5-fold cross-validation inside the training prospects (10 repeats) |
| CV+ | The jackknife+ method with CV folds in place of leave-one-out fits [barber2021] |
| cut | A local maximum, above 45°, of the turn angle between displacement over the previous 0.5 s and the next 0.5 s |
| DB | Defensive back (Combine position `DB`) |
| DL | Defensive lineman (Combine position `DL`) |
| drill trace | The 10 Hz tracking record of one attempt at one Combine drill |
| eligible prospect | A linked DL prospect with at least 50 plays that have a valid primary outcome |
| empirical-Bayes shrinkage | A normal-normal adjustment that pulls each player average toward the group mean, more for players with few plays |
| family | A group of tracking features: start, change of direction, or efficiency |
| family composite | The first principal component of one family's standardized features, fit on training prospects |
| first-step acceleration | Peak `a` (yd/s²) in the frames 0 < t ≤ 1.0 s after the player's `ball_snap` frame; the primary outcome |
| get-off time | `player_get_off` (Next Gen Stats), in seconds from the snap to first movement; the secondary outcome |
| NGS | Next Gen Stats, the NFL tracking statistics in the player-play records |
| prospect | A player in the Combine data (draft classes 2023–2025) |
| split-half reliability | The correlation between a player's averages in odd and even games, with the Spearman–Brown correction |
| stopwatch times | The official 40-yard dash, 10-yard split, 3-cone, and shuttle times |
| test prospects | The 18 sealed prospects in the 20% test split; used once, in Phase 6 |
| trace encoder | The self-supervised 1D-CNN autoencoder that learns embeddings from unlabeled drill traces |
| training prospects | The 70 prospects in the 80% training split |

## Revision history

| Revision | Date | Change |
| --- | --- | --- |
| 0.1 | 2026-10-16 | First version, with the terms in the proposal (BDB-DOC-001 revision 0.6). Draft |
