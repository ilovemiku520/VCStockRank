# Replay the lag-by-feature ridge study

Run the commands from the repository root with the core dependencies installed. Replace
`runs/later` with the directory containing the frozen study. The lightweight reports
alone do not include the feature histories and checkpoint.

```bash
python -m research.lag_ridge runs/later --verify
python -m research.lag_ridge runs/later --output replayed_scores.csv
python -m pytest -q tests/test_lag_ridge.py
```

The first command checks the date and ticker keys, all three score series and the
saved risk values. It exits with an error on a mismatch. The second creates a new
CSV with columns `date,stock,full,svd,hosvd` and refuses to overwrite a file.
Set the environment variable `VCSTOCKRANK_LAG_RUN` to the study directory to
include the historical replay in the test suite. Synthetic tests run without it.

## Inputs

| File | Use |
| --- | --- |
| `window_models.npz` | Training scales, full and compressed coefficients, HOSVD core and factors |
| `lag_tail.parquet` | Historical feature panel, including sufficient history before the first signal |
| `holdout_design.parquet` | Signal keys and historical risk. Replay reads only the index and the risk column |
| `selection.json` | Ordered feature list in `features`. If absent, preserve the exact training column order in the tail |
| `full_scores.csv`, `svd_scores.csv`, `hosvd_scores.csv` | Used only by `--verify` |

The Parquet files use unique `(date, stock)` keys. Use timezone-naive trading dates
and exchange-prefixed stock codes. The loader normalizes timestamp precision before
comparing the saved CSV keys. A history contains the previous observations for that
security in chronological order, through the row before the signal date. Missing
market sessions are not synthesized. Resolve suspensions and eligibility upstream.

## Model comparison

- **Full** fits a ridge predictor on each lag and feature. Training labels are
  one-, three- and five-day excess returns. Only one-day scores drive this comparison.
- **SVD** compresses the fitted one-day lag-by-feature coefficient matrix.
- **HOSVD** compresses the joint lag-by-feature-by-horizon coefficient tensor.
  Each mode uses an SVD of the original tensor's unfolding. Replay also checks
  scores computed directly from the core and factor matrices against the stored
  reconstructed coefficients. See [Tensor Toolbox's HOSVD guide](https://www.tensortoolbox.org/hosvd_doc.html).

This is post-fit compression. It tests whether sharing patterns across horizons
helps stock ranking. [Arithmetic tensor geometry](https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/README.md)
studies a separate question about the cost of reproducing shared indices.

## Training interface

With a prepared factor panel, use the same predeclared eligible date-stock rows and
feature order for every arm. Split by trading date and purge labels crossing each
boundary before calling the fitter. The following example assumes `train` and
`valid` are aligned, labeled DataFrames and `cfg` contains the frozen protocol.

```python
from pathlib import Path
import json
from research.lag_ridge import lag_design, models, predict

out = Path("runs/window_trial")
out.mkdir(parents=True, exist_ok=False)
x = lag_design(factors, features, train.index, cfg["window"])
v = lag_design(factors, features, valid.index, cfg["window"])
y = train[["target_excess", "aux3", "aux5"]].to_numpy()
selection = models(x, y, v, valid["target_excess"].to_numpy(), valid.index, cfg, out)
(out / "selection.json").write_text(
    json.dumps({"features": list(features), "window": selection}, indent=2), encoding="utf-8"
)
scores = predict(lag_design(factors, features, signal_keys, cfg["window"]), out / "window_models.npz")
```

The fitter consumes `alphas`, `matrix_ranks` and `tucker_ranks` in their declared
order. It estimates scales on training data alone, selects the full ridge penalty
by mean daily validation Spearman IC, then reuses that penalty to choose each
compression rank independently. Ties use the first candidate. It saves the NPZ
only. Keep the ordered feature list, input panels and score CSVs alongside it for
future replay. Construct signal keys without looking at future returns.

Matching saved scores checks inference reproducibility. Evaluating a trading rule
also requires the original prices, costs, holdings and execution constraints.
