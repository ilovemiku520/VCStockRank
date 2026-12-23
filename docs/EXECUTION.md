# Replay saved scores with trading restrictions

Use this command after training. It compares the existing v4 portfolio logic with a second simulation that checks each stock’s available price history and whether a requested trade could go through. Both passes use the same rankings, date range, closing prices, transaction costs, slippage, rebalance frequency and holding buffer. Your original run remains unchanged.

## Local run and local data

Activate the same Python environment used for VCStockRank. From the repository root run

```bash
python guarded_replay.py runs/my-run --raw /path/to/raw --out runs/my-run-checked --policy freeze --require-match
```

The local v4 experiment must include `predictions.csv`, `backtest_returns.csv` and `summary.json`. Public report folders lack full predictions. The CLI rejects a missing or truncated test interval. Choose a new output directory for each run.

`--raw` reads offline only. Supply a file such as `sz.000008.json` for every downloaded security. Each file contains `code`, `start`, `end`, `adjustflag` set to `"2"`, and `rows` in the following order.

```text
date,open,high,low,close,volume,amount,pctChg,turn,tradestatus,isST
```

Dates must be ISO trading dates in ascending order without duplicates. The snapshot may extend beyond the evaluation period. The CLI discards out-of-period rows before calculating masks. During a halt BaoStock may supply a blank volume and a carried closing price. The portfolio can retain this valuation while the execution check prohibits a trade. Missing status, missing volume on a trading day, invalid prices and incomplete coverage cause a failure.

## Fetch missing files explicitly

If you have no local execution snapshot and want to contact BaoStock, use

```bash
python guarded_replay.py runs/my-run --download-cache cache/execution --out runs/my-run-refreshed --policy freeze
```

Only this option permits network access. Requests run sequentially. Validated responses use the `qfq_execution_v1` cache schema, separate from older price-only downloads. The client checks the status after iteration and requires the final signal session to be present, including when a later page stops without an error code. Stock histories must match the source run’s recorded first and last dates and row counts. A malformed cached file causes an error. To rebuild with a fresh download, use a new cache directory.

Later price revisions can affect returns. Inspect `control_matches_saved` and `control_max_abs_error` in `execution.json`. Add `--require-match` to reject a control mismatch before writing output. A mismatch warrants checking source data, portfolio settings and scores before interpreting the comparison.

## Custom model scores

To test a different model without changing the training code, supply daily `date,stock,score,vol` rows, a history start, and a settings file.

```bash
python guarded_replay.py --scores model_scores.csv --settings settings.json --history-start 2023-09-18 --raw /path/to/raw --out runs/model-checked
```

For example, save this as `settings.json`.

```json
{
  "LABEL_HORIZON": 1,
  "PORTFOLIO_SETTINGS": {
    "TOP_K": 10, "HOLD_BUFFER": 0, "MAX_WEIGHT": 0.1,
    "RISK_AVERSION": 0.5, "TRANSACTION_COST": 0.001, "SLIPPAGE": 0.0005
  }
}
```

Use the intended history start for the score model. Supply a score with positive risk for each participating stock and session, including the final valuation date. The final date closes the return series without creating an extra rebalance. The custom-score route has no source manifest or original return series to compare, so independently check the calendar, universe and file completeness.

## Read the comparison

* `--min-prior 180` is the default. Eligibility counts strictly earlier valid positive closes, including carried closes on suspended days. A newly listed stock becomes eligible only after meeting the threshold. The signal date contributes no history to its own decision.
* The simulator filters history before ranking. It checks tradability after forming target positions. Any changed holding requires status 1 and positive finite volume. An unfillable high-ranked name is never replaced using hindsight.
* `--policy freeze` is the default. It keeps the drifted weight of a blocked holding, prevents blocked entries and scales liquid targets down if necessary. Remaining cash stays uninvested. `--policy basket` skips the entire blocked rebalance until the next scheduled date.
* `comparison.csv` pairs daily control and guarded returns. For a saved v4 run it also includes the original returns. `backtest_returns.csv`, `positions.csv` and `trades.csv` record the guarded simulation. Costs are charged on the return after each rebalance.
* `blocked.csv` identifies attempted changes prevented by the execution rule. `scored_masks.csv` lists the eligibility and execution fields for scored rows. `execution.json` records settings, input hashes and summary diagnostics. `sources.json` records each raw file hash, vintage where available and coverage.
* These runs hold scores fixed. The experiment cannot remove retrospective stock selection, already-adjusted training data or previous test-period inspection. A valid close and positive volume cannot establish that a market order would fill. Price limits, partial fills, lot sizes, taxes, auction timing and cash accounting around frozen positions remain simplified.

Run the offline tests with

```bash
python -m pytest -q tests/test_execution_guards.py tests/test_guarded_replay.py
```
