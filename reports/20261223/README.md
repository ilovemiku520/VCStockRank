# A-share ranking results · 23 December 2026

**225 stocks · 61 daily returns · 22 September to 23 December 2026**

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

From the repository root, run the following with Python 3.11 or later. The first command verifies the report in a temporary directory. The second regenerates the cumulative return CSV and all three figures in place. Both use the standard library. The [dashboard](../../docs/DEMO.md) adds interactive charts and a daily holdings view.

```bash
python -m research.report_check
python plot_results.py
```
