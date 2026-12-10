# Combine Drill Tracking Measures What the Stopwatch Measures: Two Pre-Registered Null Results and a Combine Protocol Audit

**Question:** Do 10 Hz Combine drill tracking sensors predict regular-season NFL movement better than draft position, body size, and traditional stopwatch times?

**Answer:** **No.** Across two pre-registered studies with sealed test sets—defensive linemen (DL) and defensive backs (DB)—adding Combine drill-tracking features added zero predictive value to a standard stopwatch baseline. Exploratory audits across all 510 prospects explain why: the sensors are accurate, but the reliable signal already duplicates the stopwatch ($R^2 = 0.964$ for the 40-yard dash), while new movement features fail to repeat between attempts once year-to-year setup drift is removed. Where position-drill sensors *do* add modest value is **imputing missing short-shuttle times** for the 61% of prospects who opt out ($R^2$ $0.70 \to 0.72$).

---

## 1. Football Motivation: Why a Null Result Matters to Teams and the League

Every spring, NFL clubs weigh whether to trust traditional stopwatch times (40-yard dash, 10-yard split, 3-cone, short shuttle) or invest in richer 10 Hz optical tracking from position drills. If drill tracking captures burst, braking, or change-of-direction mechanics that stopwatches miss, scouts can separate prospects with identical 40 times. Conversely, if the extra detail is mostly noise—or depends on which day or year a drill was set up—teams risk drafting on artifacts, and the league office needs to know what must change in Combine data collection.

Our work delivers two practical tools for NFL analytics staff:
1. **A reality check on Combine sensor models:** Stopwatches already capture the reliable, athlete-driven part of the tracking.
2. **A concrete protocol fix for the League Office:** Require at least two standardized attempts per position drill with fixed cone layouts across draft classes.

---

## 2. Turning 10 Hz Drill Traces Into Football Physics

From `combine_tracking.csv` (6,310 traces across 510 prospects from the 2023–2025 draft classes), we engineered ten interpretable physics features per drill trace across three families:
- **Start:** peak acceleration in the first 1.0 s after movement onset, and time to cover 2 and 5 yards.
- **Change of Direction (CoD):** peak deceleration and, at every cut ($>45^\circ$ turn while moving $>1.5\text{ yd/s}$), entry speed, share of speed kept, and exit acceleration.
- **Efficiency:** path efficiency (straight-line distance / path length), peak speed, and duration.

![What 10 Hz Combine Sensors Capture (Real-Time Replay)](../../figures/fig_k1_drill_replay.gif)

Every threshold was verified visually on plotted traces and checked with a $\pm 50\%$ sensitivity sweep before any outcome model was fit.

### Pre-Modeling Outcome Reliability & Alignment Adjustment

Raw NFL game-tracking metrics confound player ability with defensive alignment (for example, an outside edge rusher vs. a nose tackle) and snap count. Before fitting any Combine-to-NFL model, we subtracted each play's alignment-position mean, applied empirical-Bayes shrinkage toward the group mean (fit strictly on training prospects), and required at least 50 valid regular-season plays.

A pre-modeling split-half trial (odd vs. even games, Spearman–Brown corrected) showed **DL first-step acceleration** (peak acceleration in the first 1.0 s after the snap) was the most reliable target at **0.95**, so we chose DL for Study 1 (`PREREG.md`). After Study 1's null, we replicated the exact pipeline on **DB** (`PREREG_DB.md`) using three co-primary outcomes: break speed (0.69), break acceleration (0.64), and tackle rate (0.68).

---

## 3. Confirmatory Results: Two Pre-Registered Studies, Both Null

Each study used an 80/20 stratified split (seed `2027`), 10×5 nested cross-validation inside training (all outcome adjustments, scalers, and PCA composites refit inside every fold), and a **single sealed test run**. Our primary model (`B+C`) added three PCA family composites plus per-drill missingness flags to a baseline (`B`) of log draft pick, undrafted flag, draft year, body size, 40, 10-yard split, vertical, broad jump (and bench press for DL).

| Study | Group | Train / Test | Outcome | CV $\Delta R^2$ | Test $\Delta R^2$ [95% CI] | Verdict |
| --- | --- | --- | --- | ---: | ---: | --- |
| 1 | DL | 70 / 18 | First-step acceleration | $+0.011$ | $-0.185$ $[-0.451, -0.021]$ | Negative |
| 2 | DB | 57 / 15 | Break speed | $+0.005$ | $0.000$ $[0.000, 0.000]$ | Null (Holm $p=1.00$) |
| 2 | DB | 57 / 15 | Break acceleration | $-0.003$ | $-0.002$ $[-0.073, 0.064]$ | Null (Holm $p=1.00$) |
| 2 | DB | 57 / 15 | Tackle rate | $-0.005$ | $-0.013$ $[-0.064, 0.051]$ | Null (Holm $p=1.00$) |

![Gain Over Baseline Across Both Studies](../../figures/fig2_gain.png)

Three small-sample traps stood out immediately:
1. **Missing-drill flags drove the DL test loss:** Dropping the binary missingness flags moved DL test $\Delta R^2$ from $-0.185$ to $-0.010$ $[-0.046, 0.043]$.
2. **Cross-validation optimism:** LightGBM on all tracking features (`B+F`) gained $+0.079$ in DL CV (positive in 9/10 repeats) and *lost* $-0.078$ on the sealed test set.
3. **One secondary DB hit:** Exploratory 1D-CNN autoencoder embeddings (`B+E`) gained $+0.106$ on DB break acceleration on test, but its CV gain was $-0.014$ and it was one of ~15 uncorrected secondary comparisons—consistent with chance.

---

## 4. Why Did Both Studies Fail? The Reliability Audit

If the sensors are working, why couldn't linear models, LightGBM, or a 1D-CNN autoencoder extract NFL signal? Across all 510 prospects (excluding the 33 sealed test players), we audited **validity**, **test-retest reliability**, and **stopwatch overlap**:

![Test-Retest Reliability vs. Stopwatch Overlap](../../figures/fig5_reliability_overlap.png)

- **The sensors are accurate (Study 3):** Six tracking features from the 40-yard dash predict the official stopwatch 40 at **$R^2 = 0.964$** ($n=392$; 10-yard split $R^2 = 0.859$), with within-position peak-speed correlations of $|\rho| = 0.78$ (DB) to $0.97$ (DL).
- **New features do not repeat (Study 3b):** Across 87 drill–feature pairs from the 12 position–drill combinations with two attempts, **71 (82%) were unreliable and new** (retest $\rho < 0.70$, stopwatch overlap $< 0.50$). Only 8 were reliable—and all 8 duplicated the stopwatch.
- **Setup drift masquerades as reliability (Study 3c):** Four features initially looked both reliable and new (three in DB backpedal-45, one in TE gauntlet). Removing the combine day's mean revealed that **78–96% of their variance came from which day/year the drill ran** (2023 also used a different event-ID format). Within a day, their retest $\rho$ collapsed to $-0.02$ to $0.36$.
- **Single-attempt drills (Study 3d):** Eleven of 14 study drills were run only once per prospect. Splitting cuts odd-vs-even within a single run was invalid for five features (four-bag, hoop, wave) because cut index matters; the one lead (DB W-drill entry speed, split-half $0.72$) added nothing when tested on DB outcomes ($\Delta R^2 \in [-0.005, +0.001]$).

---

## 5. Broad Exploratory Sweep: Other Models, Groups, and One Positive Use Case

To verify the bottleneck wasn't our choice of model or position group, we ran an exploratory sweep on non-test data across **alternative architectures** (Random Forest, Extra Trees, SVR, Kernel Ridge, PLS, MLP, MiniRocket 1D convolutions, and a 2-layer PyTorch Transformer), **other positions** (WR and OL), **movement-shape scaling** ($sT/L$, $aT^2/L$), and **larger-$n$ Combine targets**:

| Exploratory Check | Sample ($n$) | Baseline $R^2$ | Tracking Added ($\Delta R^2$) | Takeaway |
| --- | ---: | ---: | ---: | --- |
| 2-Layer Transformer on raw 10 Hz traces (DL / DB) | 70 / 57 | — | CV $-0.092$ / $-0.836$ | Train $R^2$ $0.88$–$0.94$; memorizes noise |
| OL `PASS_RUSH_DROP` $\to$ pressure prob. allowed | 103 | $0.343$ | $-0.036$ (Ridge) | Baseline strong; tracking hurts |
| WR `separation_at_pass_forward` | 100 | $0.161$ | $-0.205$ (Ridge) | Baseline works; tracking hurts |
| **Combine `short_shuttle` imputation (Ridge / ET)** | **189** | **$0.694$ / $0.704$** | **$+0.025$ / $+0.020$** | **Consistent Combine-to-Combine gain** |

![Reliability Breakdown and Short Shuttle Imputation](../../figures/fig_k2_scorecard.png)

While no architecture extracted new NFL-game signal for DL, DB, WR, or OL, position-drill tracking consistently improved **imputing missing `short_shuttle` times**—useful in practice because 61% of Combine prospects now skip the shuttle and 3-cone drills.

---

## 6. Conformal Uncertainty: Calibrated Intervals Can Still Misrank Difficulty

Can a model at least know *when* it does not know? We built CV+ and normalized split-conformal prediction intervals at 80% and 90% coverage and tested an abstention rule that drops the widest 30% of predictions.

![Conformal Abstention Curve on Study 1](../../figures/fig1_abstention.png)

Nominal coverage held (80% CV+ achieved 0.78 on DL test and 0.87–0.93 on DB test), yet **width-based abstention failed in both studies**. Interval widths varied by only 5–9% across prospects and correlated *negatively* with absolute error in all 15 training CV cells ($\rho = -0.14$ to $-0.06$). Dropping the widest third of intervals *raised* DL test error from 0.33 to 0.46.

---

## 7. Limits & Recommendations

**Limits:** Sealed test sets are small ($n=18$ DL, $n=15$ DB), 11 of 14 study drills had only one attempt, the 2025 class has one NFL season, and `game_tracking` tracks only the 510 prospects (no opponent coordinates).

**Recommendations:**
- **For NFL teams:** Treat 10 Hz Combine tracking as a stopwatch check rather than a new scouting edge, except to impute missing short-shuttle agility times.
- **For the NFL / Combine:** Standardize cone layouts and sensor start-frame trimming across years, and record at least two attempts per position drill.

*Full reproducible code, unit tests, and figures are in the attached Public Kaggle Notebook (`bdb2027_combine_tracking.ipynb`) and at `https://github.com/Jeanlr10/NFLHackathon`.*
