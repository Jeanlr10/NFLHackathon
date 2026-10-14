# Paper summary: STRAIN (arXiv 2305.10262)

**Source quality:** Paper read (the abstract, results, and discussion). File: `strain_2305.10262.pdf`.
**Authors:** Quang Nguyen, Ronald Yurko (Carnegie Mellon), Gregory Matthews (Loyola Chicago). Built on the Big Data Bowl 2023 data. The press I found calls Nguyen a back-to-back finalist, but I did not verify which entry matches this paper.

## Question
Pass-rush metrics are discrete (sacks, hits, hurries) or based on judgment. Can tracking data measure pass rush continuously within a play?

## Metric
STRAIN is borrowed from strain rate in materials science. It depends on two things: the distance between the rusher and the quarterback, and how fast that distance shrinks. It is model-free and easy to explain.

## Analysis
- Results for the first eight weeks of the 2021 season.
- Comparisons across positions and play outcomes, and a ranking of rushers.
- A multilevel model splits variation among the rusher, the blocker, and the two teams.

## Evidence that the metric works
- **Predicts pressure:** r = 0.63 between average STRAIN and pressure rate.
- **Beats past outcomes:** STRAIN from the first four weeks predicted the last four weeks' pressure rate better (r = 0.32) than the first four weeks' pressure rate did (r = 0.10).
- **Stable:** r = 0.85 between early and late weeks, for rushers with enough plays (at least 100).
- The authors compare the idea to exit velocity in baseball: a measure that is less noisy than outcomes.

## Limits the authors state
- The model counts only the rusher and nearest blocker, plus team effects.
- A rusher can look good because a teammate draws the blocks. They point to one surprising name in the ranking.
- Future work: regularized adjusted plus-minus, stress (force over area), and applying it to blockers.

## What to borrow
- Tie the metric to a physical idea with a short definition.
- Test three things: agreement with the outcome, prediction of the future, and stability over time.
- Share code on GitHub and name the data source.
- Say plainly where the ranking looks wrong and why.
