# A-share ranking results · 23 December 2026

**225 stocks · 61 daily returns · 22 September to 23 December 2026**

## Test a use for the ranking

Suppose the goal is to narrow a watchlist. Each evening, remove the lowest-scored fifth and equally weight the remaining 180. The control holds all 225 at equal weights. Both rebalance daily, pay 10 basis points in fees plus 5 in slippage per traded side, and start from cash. The test uses the same closing prices and dates as the ten-stock study below.

![Daily net returns compounded for SVD screening and the full pool, and the final gap for every model](exclusion.svg)

| Daily exclusion rule | Net return, 180 retained | Gap vs. all 225 net | Days ahead |
|---|---:|---:|---:|
| Rank-one SVD | −13.99% | +2.32 pp | 34 / 61 |
| HOSVD | −14.30% | +2.00 pp | 34 / 61 |
| PCA ridge | −15.15% | +1.15 pp | 30 / 61 |
| Full-window ridge | −16.88% | −0.58 pp | 27 / 61 |

The full pool lost **16.30% after costs**. The SVD screen reduced that loss, while the full-window ridge screen increased it. We chose this diagnostic after seeing the rank groups. The results motivate testing exclusions on new dates. This short, fixed-roster replay cannot establish a reliable trading advantage.

Each gap is the difference between two compounded returns, computed before rounding. A day counts as ahead only when the screened portfolio’s daily net return strictly exceeds the full pool’s. We allow fractional holdings and assume the closing trade fills. Turnover includes the initial purchase and uses drifted weights thereafter. There is no exit trade at the final mark.

[Daily screen returns and turnover](screen_net.csv) · [All screening and portfolio summaries](utility.csv)

## What the scores separated

Group 1 contains the 45 highest scores each day. Group 5 contains the lowest 45. Ties use ascending stock code. Each cell is the arithmetic mean of 61 next-session, equal-weight **gross** group returns in basis points. The last column subtracts group 5 from group 1. This spread measures separation and assumes no portfolio trades.

| Ranking | 1 · high | 2 | 3 | 4 | 5 · low | 1 minus 5 |
|---|---:|---:|---:|---:|---:|---:|
| Rank-one SVD | −18.85 | −13.43 | −15.67 | −34.39 | −48.57 | +29.72 |
| HOSVD | −21.30 | −11.30 | −20.88 | −32.44 | −44.98 | +23.68 |
| PCA ridge | −31.21 | −18.71 | −15.38 | −22.83 | −42.78 | +11.57 |
| Full-window ridge | −39.90 | −17.78 | −21.45 | −17.66 | −34.13 | −5.77 |

SVD’s lowest group lagged the other four. Its second group did best, so a higher score did not consistently mean a better average outcome. [Daily group returns](rank_buckets.csv) pair each ranking date with the next close.

## What changed with ten holdings

![SVD sorted into five groups and a cost breakdown for the separate ten-stock simulation](screening.svg)

The right panel follows a separate portfolio of ten stocks with a holding buffer. For this study the reference is **gross**, with a return of −16.02%. Repricing the [same holdings without fees](gross_returns.csv) gives SVD a gross return of −9.38%, or 6.65 percentage points above that reference. Trading costs and slippage reduced the gap by 3.17 points to **+3.48 points**. Even the gross result was negative.

Rank-one SVD had the highest average rank correlation and the smallest loss among the four models. It returned **−12.55%** after costs, with a **25.64%** drawdown. The equal-weight portfolio lost **16.02%** before costs and had a smaller drawdown of **23.16%**. All four models lost money.

![Cumulative returns with a dashed gross equal-weight reference](returns.svg)

| Model and daily files | Return | Max drawdown | Mean rank IC |
|---|---:|---:|---:|
| [Rank-one matrix SVD](svd/) | −12.55% | 25.64% | 0.0773 |
| [Three-axis HOSVD](hosvd/) | −27.12% | 36.72% | 0.0639 |
| [PCA ridge](pca/) | −32.08% | 41.65% | 0.0296 |
| [Full-window ridge](full/) | −32.21% | 38.84% | −0.0039 |
| [Equal weight, gross](equal_gross.csv) | −16.02% | 23.16% | — |

[Summary CSV](metrics.csv) · [Daily cumulative returns](cumulative_pct.csv) · [Monthly returns](monthly_pct.csv) · [Paired estimates](intervals.csv)

## Where the losses occurred

![Ten-stock net returns minus gross equal weight, in percentage points](relative.svg)

October was the weakest calendar slice for rank-one SVD. Its **−15.97%** return trailed the gross reference at **−13.33%**. The model gained **7.59%** in November and **1.09%** in the first 23 days of December. Monthly returns retain the portfolio held at the end of the prior month. September and December cover partial months.

![Monthly returns, maximum drawdown and mean rank IC](monthly.svg)

## How much confidence to place in the ranking

The primary comparison was HOSVD against full-window ridge. Its average daily rank IC difference was **+0.0678**, with a 95% block-bootstrap interval of **[0.0291, 0.1107]**. The daily net-return difference was **+12.00 basis points**, with an interval of **[−15.05, 31.83]**. All three net-return intervals include zero. This window provides limited evidence of a persistent gain after costs.

![Paired mean differences and percentile intervals for rank IC and daily net returns](intervals.svg)

Each row subtracts the second model from the first on matching dates. The intervals use 2,000 circular block resamples of ten consecutive sessions with seed 42. They describe observed daily differences. Resampling does not repeat training or simulate a new sequence of orders. The SVD contrasts are exploratory, with no multiple-testing correction.

## Run settings

- The four fits used the same rows from a fixed 225-stock roster. Training ended on 2 April 2026. Validation ran from 13 April through 11 September, with five sessions withheld at each boundary. Eligible stocks needed 180 earlier closing observations. Input windows contain 30 prior sessions of 51 features.
- The PCA model uses summary statistics of the window. Full-window ridge uses lagged inputs. Matrix SVD compresses the one-session coefficients. HOSVD compresses lag, feature and horizon jointly. Daily validation rank IC selected matrix rank 1 and Tucker ranks 3 × 6 × 2. [Model details](../../docs/lag_ridge.md) · [Settings](settings.json) · [Validation results](selection.json)
- Each portfolio uses the one-session output, up to ten holdings, a 10% target cap and a 20-place holding buffer. Costs are 10 basis points plus five for slippage per traded side, including entry. The final mark has no forced sale. The reference averages the same stocks’ daily gross returns.
- Mean rank IC averages the daily cross-sectional Spearman correlations on labeled signals from 21 September to 22 December. Realized returns use the following trading date. Drawdown is the largest decline from a running peak including initial capital, reported as a positive magnitude.
- This is a retrospective simulation on BaoStock forward-adjusted closes retrieved on 23 December. The fixed roster, adjusted price vintage and closing-price execution limit what can be inferred about live performance. See [execution assumptions](../../docs/EXECUTION.md).

## Inspect the data and reproduce the figures

Each model folder contains daily returns, rank IC, target positions and simulated trades. Daily returns, portfolio weights, turnover and costs are decimal fractions. The summary, monthly and cumulative return tables use percentage units. [Run checks](checks.json) record numerical replay and held-out label masking checks.

From the repository root, run the following with Python 3.11 or later. The first command verifies dates, figures and return arithmetic in a temporary directory. It checks that all five groups average to the gross pool, the first four reproduce the screen before costs, and the reported turnover explains net results. The second command regenerates the charts, cumulative returns and utility table in place. Both use the standard library. The [dashboard](../../docs/DEMO.md) adds interactive charts and a daily holdings view.

```bash
python -m research.report_check
python plot_results.py
```

To replay the 180-stock screens from local inputs, install the [research dependencies](../../docs/RUNS.md). Supply the study directory containing the four model score files and `data/daily_raw.parquet` with adjusted closes. The public tables contain aggregates. Rebuilding the original ordering and turnover from scratch requires those local files.

```bash
python -m research.screen_replay --study runs/later --out screen_net.csv --groups rank_buckets.csv
```
