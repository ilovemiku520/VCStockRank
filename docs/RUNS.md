# Run and verify an experiment

[Project overview](../README.en.md) · [December study](../reports/20261223/) · [Execution rules](EXECUTION.md) · [Lag models](lag_ridge.md)

Run commands from the repository root with Python 3.11 or 3.12. Use a fresh output name for each experiment. Keep local data, caches and model weights out of commits.

## Inspect the included study offline

The [study directory](../reports/20261223/) contains daily records, settings and validation choices. Training ended on 2 April 2026. Validation covered 13 April through 11 September. Signals began on 21 September, and the daily returns cover 22 September through 23 December.

The first command checks the recorded results and rebuilds the figures in a temporary directory. The second updates the figures, cumulative returns and ranking analysis in the report directory. Both use the Python standard library.

```bash
python -m research.report_check
python plot_results.py
```

## Set up a local environment

```bash
python -m venv .venv
```

Activate with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS and Linux. For the dashboard alone, install `requirements-ui.txt` and start Streamlit.

```bash
python -m pip install -r requirements-ui.txt
python -m streamlit run app.py
```

For training, install the core dependencies in the activated environment. CPU training is supported. For CUDA, install a compatible PyTorch build first. The dashboard is optional for all commands below.

```bash
python -m pip install -r requirements.txt
```

## Train a local neural model

This example starts a new protocol-v4 run. Its automatic splits and stock draw are independent of the fixed December study. The downloader reads the repository’s `stock_pool.csv` and uses BaoStock for missing data in `cache/market/`.

```bash
python run_experiment.py --start 2023-09-18 --end 2026-12-23 --horizon 1 --stocks 227 --epochs 20 --seed 42
```

- Set `--horizon` to 1, 3 or 5 trading sessions. The default is 5. The one-session target uses consecutive closes.
- `--stocks` sets a capacity budget. The random draw is capped by the sampling plan, and unavailable histories can reduce the final count. Omit the flag for a memory-based estimate. `--sampling legacy` selects the first names in the input list.
- The command prints a directory under `runs/`. Check `status.json` for the stage and wait for `state` to become `complete`. Inspect `summary.json` for the actual stock count, split dates and data sources.

## Verify the checkpoint and fit PCA ridge

Replace `RUN_ID` below with the printed directory name. Only load trusted checkpoints. Keep the original run and its sibling baseline directories together.

```bash
python verify_experiment.py runs/RUN_ID
python compare_models.py runs/RUN_ID
python compare_models.py runs/statistical-RUN_ID --verify
python compare_models.py runs/RUN_ID --turnover-control
python compare_models.py runs/statistical-buffered-RUN_ID --verify
```

The neural verifier replays predictions and daily returns. PCA ridge reuses the source factors, prices and split dates. The buffered variant chooses its retention buffer on validation returns. Each fitter runs its own verification. Inspect `replay_validation.json` for the checks and `analysis.json`, `positions.csv` and `trades.csv` for the simulation. Keep the complete source directory, including `data/`, `logs/best_model.pt`, `settings.json`, `summary.json` and `predictions.csv`. Adjusted prices can change on a fresh download.

For separate one-, three- and five-session neural runs, use a new name. The command trains and verifies all three, then records the comparison in `runs/session-study.json`.

```bash
python compare_horizons.py --start 2023-09-18 --end 2026-12-23 --stocks 25 --epochs 20 --seed 42 --name session-study
```

## Replay execution rules or saved lag models

For a completed run, point `--raw` at an offline directory of per-stock JSON files with closing prices, volume and trading status. The training run’s close-only Parquet file lacks these fields. The [execution guide](EXECUTION.md) gives the schema and the optional download command.

```bash
python guarded_replay.py runs/RUN_ID --raw /path/to/raw --out runs/checked-freeze --policy freeze --require-match
python guarded_replay.py runs/RUN_ID --raw /path/to/raw --out runs/checked-basket --policy basket --require-match
```

Both runs check the unguarded control against the saved returns before writing results. The first holds blocked positions at their drifted weights. The second skips the affected rebalance. Inspect `execution.json`, `blocked.csv` and `comparison.csv`.

For a separately saved lag study, use `python -m research.lag_ridge runs/later --verify` with its actual directory. The [required files](lag_ridge.md) include the coefficient archive and historical feature panels. The public report omits these inputs.

## Check the installation

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The historical lag replay test requires `VCSTOCKRANK_LAG_RUN` to point to the full study directory. The CUDA test requires a CUDA device. Both checks skip when their inputs are unavailable.
