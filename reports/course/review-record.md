# Course Report Review Record

Document: BDB-DOC-008  
Revision: 0.2  
Date: 2026-10-26  
Status: Draft  
Owner role: Author (Jean-Luc Robitaille)  
Applies to: BDB-DOC-006 (`report.tex`) revision 0.2 and BDB-DOC-007 (`supplement.tex`) revision 0.1; analysis code at commit 6f8556c

## 1. Scope

This record covers the first review of the course report and its supplement.
It applies the Atladyne Documentation Standard (ATL-DOC-001, Section 8).
Claude (an AI assistant) did the review.
The owner has not yet reviewed or approved either document.

## 2. Results

| ADS step (Section 8) | Result |
| --- | --- |
| 1. Status and target | Draft. Target: CSCE 883 final report, due mid-December 2026; workshop format, 5 to 8 pages. The report is 7 pages including references; the supplement is a separate 6-page file |
| 2. Technical statements | Pass, with the note below. Report numbers were checked against `results/final.json`, `results/models_val.json`, `results/db/final.json`, `results/db/models_val.json`, `results/explore/*.json`, `results/audit.md`, and `reports/phase8report.md`. Supplement tables are generated from `results/` by `src/report_tables.py`, so they are not typed by hand |
| 3. Outside facts cited | Pass. Prior work, methods, and libraries each have a citation. Bibliographic details of the 8 sources added on 2026-10-17 were checked by web search (journal, volume, pages) |
| 4. Keys in `refs.bib` | Pass. All 17 keys used in the two files exist in `/refs.bib` |
| 5. Requirements vs. claims | Pass. Exploratory results (Studies 3, 3b, 3c) are labeled exploratory; the one positive secondary comparison is labeled likely chance |
| 6. Sentence and paragraph length | Pass, with one exception (Section 3). A script found 5 sentences over 25 words and 5 paragraphs over 6 sentences; all were split |
| 7. Glossary terms | Pass. New terms were added to `docs/glossary.md` (BDB-DOC-003 revision 0.2) |
| 8. Interface instructions | Not applicable |
| 9. Data-loss cautions | Not applicable |

**Note on step 2.** Study 3 reports R² 0.964 for the stopwatch 40 from the tracked 40, pooled over five positions.
Part of that agreement reflects speed differences between positions.
The report says so and gives the within-position overlap of peak speed with the 40 (0.78 to 0.97, Study 3b).
No within-position R² was computed. Revision 0.2 cites the within-position range in the abstract too.

**Note on step 5 (revision 0.2).** A second review found the explanation of the nulls was stated for all drills.
Only 3 of the 14 drills in Studies 1 and 2 have repeat attempts. Revision 0.2 scopes the claim and adds it to Limits.

## 3. Exceptions

| Affected text | Reason | Approver | Review date |
| --- | --- | --- | --- |
| Abstract: one paragraph of 10 sentences | Workshop papers use a single-paragraph abstract | Pending owner | 2026-10-17 |
| Reference list format | IEEE style for a formal paper (ADS Section 6.5) | Owner request, 2026-10-16 | 2026-10-17 |
| Document control in the `.tex` source comments, not the printed PDF | Course paper format | Pending owner | 2026-10-17 |
| Contribution statement discloses AI assistance | Accuracy of authorship; the owner should check it against the course policy on AI tools | Pending owner | 2026-10-17 |

## 4. Build

Run `latexmk -pdf report.tex` and `latexmk -pdf supplement.tex` in `reports/course/`.
Run `uv run python -m src.report_tables` first if any file in `results/` changed.
The build needs `biber` and `biblatex-ieee` (see `reports/proposal/review-record.md`, Section 4).

## Revision history

| Revision | Date | Change |
| --- | --- | --- |
| 0.1 | 2026-10-17 | First review of BDB-DOC-006 and BDB-DOC-007 revision 0.1. Draft |
| 0.2 | 2026-10-26 | Review of BDB-DOC-006 revision 0.2 (claim scope, setup-or-recording wording). Draft |
