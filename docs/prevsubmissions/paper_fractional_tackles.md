# Paper summary: Fractional Tackles (arXiv 2403.14769)

**Source quality:** Paper read (23 pages). File: `fractional_tackles_2403.14769.pdf`.
**Authors:** Quang Nguyen, Ruitong Jiang, Meg Ellingwood, Ronald Yurko (Carnegie Mellon). Built on the Big Data Bowl 2024 data. The paper does not say it was a competition entry.

## Question
Tackle and assist counts are recorded by hand and are discrete and subjective. They give no credit to defenders who slow a runner without a recorded tackle. Can tracking data measure each defender's tackling contribution continuously?

## Data
Run plays by running backs from the first nine weeks of the 2022 season, from Next Gen Stats tracking at 10 frames per second.

## Method (model-free, three steps)
1. **Contact windows.** Consecutive frames in which a defender is within 1.5 yards of the ball-carrier. The cutoff came from the annotated first-contact event.
2. **Window value.** The drop in the runner's forward velocity (toward the end zone) during the window, compared with his earlier peak.
3. **Credit.** The value is split evenly across frames and across defenders in contact. Totals per player are "fractional tackles."

## Structure of the paper
Introduction (with a review of existing tackle metrics), Methods (data, then three framework steps), Results (an illustrated play, leaderboard by position, relationship to traditional stats, stability), Discussion (limits and future work).

## Evidence that the metric works
- **Agreement with standard stats:** r = 0.93 with combined tackles (tackles plus half of assists), but values are lower, so counts overstate contribution.
- **Coverage:** It credits 19,691 players against 7,720 with a recorded tackle or assist, and gives defensive linemen real values.
- **Stability:** Compared the first four weeks with the last five. r = 0.69 overall (95% CI 0.65 to 0.73), against 0.59 for combined tackles. Higher within every position group.
- Correlations were reported with confidence intervals, overall and within position.

## Limits the authors state
- Tracking shows distance, not contact.
- The 1.5-yard cutoff comes from nine weeks of data.
- Equal credit across frames and across defenders is a simplification.
- Selection bias in who ends up in a contact window.
- Credit does not sum to one per play.
- Velocity ignores the runner's size, so they suggest momentum.

## What to borrow
- A plain, rule-based definition that others can reproduce.
- A split-sample stability test, with intervals, against the traditional stat.
- A frank limits section that names bias and assumptions.
- Code and data links in a supplement.
