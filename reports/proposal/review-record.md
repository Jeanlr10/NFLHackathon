# Proposal Review Record

Document: BDB-DOC-002  
Revision: 0.2  
Date: 2026-10-16  
Status: Approved  
Owner role: Author (Jean-Luc Robitaille)  
Applies to: BDB-DOC-001 (`proposal.tex`) revision 0.6; analysis code at commit 5117afc

## 1. Scope

This record covers the review of the course proposal against the Atladyne Documentation Standard (ATL-DOC-001, revision 0.1).
The proposal keeps IEEE style for its reference list, as the owner requested.
Claude (an AI assistant) did the review.
The owner approved the proposal and all exceptions on 2026-10-16.

## 2. Results

| ADS step (Section 8) | Result |
| --- | --- |
| 1. Status and target | Approved. Target: CSCE 883 proposal, due 2026-10-18 11:59 PM EDT |
| 2. Technical statements | Pass. Each number matches `results/audit.json`, `results/audit.md`, `results/group_trial.json`, `results/phase2_summary.json`, or a direct count from the data (98 linked DL by class 32/29/37; 127 undrafted) |
| 3. Outside facts cited | Pass. Competition, prior work, conformal methods, and libraries each have a citation |
| 4. Keys in `refs.bib` | Pass. All 9 keys exist in `/refs.bib` and match `[a-z0-9.-]+` |
| 5. Requirements vs. claims | Pass. The text states only Phases 1-3 and the analysis plan as done; models, intervals, and results are plans or expectations |
| 6. Sentence and paragraph length | Pass. No sentence has more than 25 words; no paragraph has more than 6 sentences (bold item labels not counted) |
| 7. Glossary terms | Pass. Terms match `docs/glossary.md` (BDB-DOC-003) |
| 8. Interface instructions | Not applicable (no instructions) |
| 9. Data-loss cautions | Not applicable (no destructive steps) |

A defect was found and corrected during the review.
Revision 0.5 described the baseline as "draft pick, body size, and stopwatch times."
`PREREG.md` excludes the 3-cone and shuttle and includes the jumps and bench, so revision 0.6 now says so.

## 3. Exceptions

| Affected text | Reason | Approver | Review date |
| --- | --- | --- | --- |
| Drill names, such as `FRONT_START_WAVE_DRILL_AND_LATERAL_REACTION` | Exact identifiers from the data (ADS Section 7) | Owner, 2026-10-16 | 2026-10-16 |
| Reference list format | IEEE style for a formal paper (ADS Section 6.5) instead of key labels | Owner request, 2026-10-16 | 2026-10-16 |
| Library citations use papers, not `@software` entries | PyTorch and MAPIE are not installed yet, so no version is known; papers give a stable source | Owner, 2026-10-16 | 2026-10-16 |
| Document control is in the `.tex` source comments, not the printed PDF | The course format is a 2-page proposal | Owner, 2026-10-16 | 2026-10-16 |
| `refs.bib` is a project master list, separate from the Atladyne `refs.bib` | Separate project; no entries were copied from the Atladyne list | Owner, 2026-10-16 | 2026-10-16 |

## 4. Build

Build the proposal with `latexmk -pdf proposal.tex` in `reports/proposal/`.
The build needs `biber` and the `biblatex-ieee` style.
On this machine, `biblatex-ieee` (Fedora package svn75952) is in `~/texmf/tex/latex/biblatex-ieee/`.
A system install (`sudo dnf install texlive-biblatex-ieee`) also works.

Automated checks cannot prove technical accuracy or full ASD-STE100 compliance.

## Revision history

| Revision | Date | Change |
| --- | --- | --- |
| 0.1 | 2026-10-16 | First review of BDB-DOC-001 revision 0.6. Draft |
| 0.2 | 2026-10-16 | Recorded owner approval of the proposal and the exceptions. Approved |
