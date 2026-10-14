# Big Data Bowl research notes (collected Oct 14, 2026)

## Files
- `entries_2024_2026.md`: winners and finalists, with source quality tags.
- `paper_fractional_tackles.md` and `fractional_tackles_2403.14769.pdf`: paper read in full.
- `paper_strain.md` and `strain_2305.10262.pdf`: paper read in full.
- `pep_tackle_value_2407.08508.pdf`: a tackle-value paper inspired by the 2024 contest. Not summarized.
- `Ghostbusters2026.txt`: full text of the 2026 Grand Prize writeup (summarized in `entries_2024_2026.md`).

## What I could not read
The Kaggle notebooks and writeups for 2025 and 2026 finalists (except Ghostbusters, whose writeup text was saved by hand). Kaggle loads their content with JavaScript, and my tools returned only the title and a generic description. So `entries_2024_2026.md` rests on press articles, NFL pages, and papers, not on the notebooks. To get real notebook summaries, download each notebook as `.ipynb` or save the page as HTML and upload it.

## Patterns across winners and finalists (from the sources above)
1. One narrow football question that a coach or fan already asks.
2. A new metric or framework, defined by a short rule.
3. A simple model or no model: trees over neural nets (2024 winners), model-free metrics (STRAIN, fractional tackles).
4. A check against reality: video review, coaches, or comparison to the traditional stat.
5. Stability and prediction tests with intervals (both CMU papers).
6. A plain limits section.
7. A strong visual or interactive piece (whiteboard, animation).
8. Public code.
9. Small teams. A solo undergraduate won in 2026.

## What this means for the NFL 2027 project
- The CMU papers show a template for the "does it work" section: agreement with baseline, prediction of later results, and stability over time.
- Define each movement feature with a plain rule and a sensitivity check on thresholds.
- A blogger notes that many 2025 entries skipped base rates, simple baselines, and uncertainty. The project already plans all three.
- Look for a mentorship program for 2027 on the Kaggle page.
