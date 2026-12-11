# Report notes

Working notes for the course report, in the rubric's section order. Numbers come from `README.md`,
`DECISIONS.md` and `results/`. Splits: train 2010-2019, validation 2020-2021, test 2022-2025 (scored once).

## Story in one paragraph

We asked whether information from related stocks improves next-day volatility forecasts beyond the stock's
own history and the market level. It improves on own history alone, by 2.4% to 2.9% QLIKE on the test years
for linear HAR, trees and GNNHAR. But a plain market average does as well or better, and real graphs do no
better than random stocks. The gain is a market-wide volatility level, not link-specific. The most interesting
parts are the caveats: what looked like a large gain shrinks, or disappears, under each careful check.

## Project Overview (about half a page)

- One paragraph: topic and goal as above.
- Highlights: the neighbor gain; the market-average and random-graph controls that the reference papers lack;
  the exceptions (direct rivals on shock days, brand-new stocks). Say plainly this is mostly a careful negative result.

## Input Data

- 499 current S&P 500 stocks, daily prices 2010-2025 (Yahoo Finance, frozen snapshot), VIX, GICS sectors.
- A few records: see [sample_records.md](sample_records.md).
- Limits: survivorship bias (today's index list), daily not intraday data, cleaning decisions in README.

## Problem

- Predict next-day log Garman-Klass volatility per stock.
- Sub-question: do sector peers or correlated stocks add information beyond own history plus the market?
- Second problem: cluster stocks by co-movement beyond the market.

## Evidence of Success

- Metric: QLIKE (penalizes under-predicting risk), with Diebold-Mariano tests; MSE also reported.
- Baselines: naive; plain HAR (the field's standard, hard to beat); HAR plus market (the fair control).
- Test-year table, with vs without neighbors: HAR -2.72% / -2.38%, trees -1.54% / -1.06%,
  GNNHAR -2.89% / -2.51% (sector / correlation graph; all p <= 0.002).
- Tuning: LightGBM 12-config grid with early stopping, or GNNHAR early stopping and the seed check
  (3 seeds gave a "mixed" verdict that disappeared with 10).
- Validation vs test: 6-7% on validation, 2-3% on test; COVID inflates validation.

## Evidence of Meaningfulness

- Placebos: a market average beats the real graphs (sector +0.50% worse, p=0.01; correlation +0.89%, p=0.004);
  real graphs equal their random twins.
- Individual cases: April 2025 days with the largest disagreements; March 2023 banks (peer model closer on only
  28-29%); cluster pairs (DVN/COP/FCX, PHM/LEN/DHI).
- Where the gain comes from: about a fifth of stock-days, mostly market-wide events.

## Caveats (the core of the report)

1. **Baseline.** Headline tables use plain HAR; against HAR plus a market term the graphs gain about nothing.
2. **Validation vs test.** The test gain is about 40% of the validation gain.
3. **Clusters exist but are redundant.** Same-day sector clustering is real (+4.5 points of explained variation
   overall; +10 to +18 in Utilities, Energy, Real Estate) and persistent (autocorrelation 0.46 at 1 day). Data-driven
   clusters are sensible (oil producers with copper, homebuilders with Masco). Yet with the stock's own history, the
   sector adds about 0 (gain -2% to -6% without own history). Likely explanation: persistence means a stock's own
   recent volatility has already absorbed its sector's effect. Persistence and the own-history test support this;
   we did not test the mechanism directly. Cluster silhouettes are weak (0.04-0.06, same as GICS sectors), and
   clusters were named after looking, so they are descriptive.
4. **Cold start.** For a stock with no history the sector improves forecasts by about 5-8% over the market alone, but a
   fixed sector label gets nearly all of it: what helps is the sector's usual level, not its daily news. Gone after
   about 5 days of own history.
5. **Rival shocks.** A direct rival's or industry leader's shock moves a stock about five times more on the same day
   than a sector peer's. The next-day effect (+1.5% to +4.2%) is borderline after multiple-testing correction.
6. **Small extra beyond the market.** On test, graph on top of market adds -0.23% (sector) and -0.38% (correlation),
   statistically clear but below the pre-set 0.5% line; larger for quiet stocks.

## Conclusions

- Main achievement: a controlled test, with pre-registered rules and honest reporting of failures, showing that graph
  gains are mostly the market.
- Practical takeaway: HAR plus a market term; a sector level as a default for new listings.
- Next steps (pick one or two): intraday data and the 5-day horizon; test rival-shock signals with trading costs.
- Limitations: survivorship bias, daily data, no GARCH or implied-volatility baseline, no trading strategy tested.

## Practical use (if pitching)

- Don't pay for a complex model when the market average does the job.
- Use market plus sector level as the default forecast for a new listing.
- Treat rival shocks as a lead, not a result.
