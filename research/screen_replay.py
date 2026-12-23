"""Replay an exploratory bottom-quintile exclusion with identical costs on both sides."""
import argparse
from decimal import Decimal, localcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from portfolio.simulation import simulate


class EqualWeight:
    def optimize(self, scores, vols):
        return [1 / len(scores)] * len(scores)


def replay(scores, closes, keep):
    """Use the existing simulator, with daily equal weights and no holding buffer."""
    if (scores.empty or scores.shape[0] < 2 or not 0 < keep <= scores.shape[1]
            or list(scores.index) != list(closes.index) or not scores.columns.equals(closes.columns)
            or not scores.index.is_monotonic_increasing or scores.index.has_duplicates
            or scores.columns.has_duplicates or not np.isfinite(scores).all().all()
            or not np.isfinite(closes).all().all() or (closes <= 0).any().any()):
        raise ValueError('Expected aligned complete scores and positive closing prices')
    signals = {day: {code: {'score': value, 'vol': 1.0} for code, value in row.items()}
               for day, row in scores.iterrows()}
    cfg = SimpleNamespace(TOP_K=keep, REBALANCE_FREQ=1, HOLD_BUFFER=0,
                          TRANSACTION_COST=0.001, SLIPPAGE=0.0005)
    panel = closes.rename_axis(index='date', columns='stock').stack().to_frame('close')
    result = simulate(cfg, EqualWeight(), signals, panel)
    trades = pd.DataFrame(result.trades)
    if (list(trades.date) != list(scores.index[:-1])
            or list(result.returns.index) != list(scores.index[1:])):
        raise ValueError('Unexpected rebalance or return calendar')
    return pd.DataFrame({'signal_date': trades.date, 'return_date': result.returns.index,
                         'turnover': trades.turnover, 'net_return': result.returns.to_numpy()})


def rank_groups(scores, closes):
    """Split each validated score row into five equal groups, highest scores first."""
    size, remainder = divmod(len(scores.columns), 5)
    if not size or remainder:
        raise ValueError('The number of stocks must be a positive multiple of five')
    records = []
    with localcontext() as context:
        context.prec = 50
        for i, day in enumerate(scores.index[:-1]):
            ranked = scores.loc[day].sort_index().sort_values(ascending=False, kind='stable').index
            current = closes.iloc[i].reindex(ranked)
            following = closes.iloc[i + 1].reindex(ranked)
            moves = [Decimal(str(b)) / Decimal(str(a)) - 1 for a, b in zip(current, following, strict=True)]
            record = {'signal_date': day, 'return_date': scores.index[i + 1]}
            for j in range(5):
                mean = sum(moves[j * size:(j + 1) * size]) / size
                record[f'q{j + 1}'] = f'{mean:.16f}'
            records.append(record)
    return pd.DataFrame(records)


def study_replay(study):
    prices = pd.read_parquet(study / 'data' / 'daily_raw.parquet')['close'].unstack('stock')
    prices.index = pd.to_datetime(prices.index)
    frames, groups = [], []
    for model in ('svd', 'hosvd', 'pca', 'full'):
        raw = pd.read_csv(study / f'{model}_scores.csv', parse_dates=['date'], float_precision='round_trip')
        scores = raw.pivot(index='date', columns='stock', values='score').sort_index()
        closes = prices.loc[scores.index[0]:scores.index[-1]]
        if scores.shape != (62, 225) or not scores.columns.equals(closes.columns):
            raise ValueError('Expected the December study with 225 stocks and 62 closes')
        frames.append(replay(scores, closes, 180).assign(model=model))
        ranked = rank_groups(scores, closes)
        ranked.insert(2, 'model', model)
        groups.append(ranked)
        if model == 'svd':
            frames.append(replay(scores, closes, 225).assign(model='pool'))
    return pd.concat(frames, ignore_index=True), pd.concat(groups, ignore_index=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--groups', type=Path, help='Also export the five gross group returns')
    args = parser.parse_args()
    if args.out.exists() or (args.groups and (args.groups.exists() or args.out.resolve() == args.groups.resolve())):
        parser.error('Choose distinct, unused output paths')
    screen, groups = study_replay(args.study)
    screen.to_csv(args.out, index=False, mode='x', lineterminator='\n')
    if args.groups:
        groups.to_csv(args.groups, index=False, mode='x', lineterminator='\n')
