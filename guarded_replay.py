"""Replay saved rankings using actual daily execution flags and past-only history."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from data.execution import execution_panel
from portfolio.backtest import Backtester
from portfolio.simulation import guarded_panel
from research.horizons import LEGACY_PORTFOLIO, validate_horizon


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def portfolio(settings, policy):
    params = {**LEGACY_PORTFOLIO, **settings.get('PORTFOLIO_SETTINGS', {})}
    if params.keys() != LEGACY_PORTFOLIO.keys():
        raise ValueError('Unknown portfolio settings.')
    for key in ['TOP_K','HOLD_BUFFER']:
        if type(params[key]) is not int or params[key] < int(key == 'TOP_K'):
            raise ValueError(f'Invalid {key}.')
    for key in ['MAX_WEIGHT','RISK_AVERSION','TRANSACTION_COST','SLIPPAGE']:
        value = params[key]
        if type(value) not in (float,int) or not math.isfinite(value) or value < 0:
            raise ValueError(f'Invalid {key}.')
    if not 0 < params['MAX_WEIGHT'] <= 1:
        raise ValueError('Invalid MAX_WEIGHT.')
    return SimpleNamespace(**params, REBALANCE_FREQ=validate_horizon(settings['LABEL_HORIZON']),
                           HALT_POLICY=policy)


def replay(args):
    if args.out.exists():
        raise FileExistsError(f'Refusing to overwrite {args.out}. Use a new output directory.')
    expected = None
    original = None
    if args.run:
        if args.settings or args.history_start:
            raise ValueError('A v4 run supplies its own settings and history start.')
        settings_path = args.run/'summary.json'
        src = json.loads(settings_path.read_text(encoding='utf-8-sig'))
        if src.get('protocol_version') != 4 or str(src['data_source']['adjustflag']) != '2':
            raise ValueError('Requires a v4 BaoStock forward-adjusted run.')
        settings = src['settings']
        expected = {s['code']:s for s in src['data_source']['stocks']}
        if len(expected) != int(src['stock_count']):
            raise ValueError('Invalid source stock inventory.')
        score_path = args.run/'predictions.csv'
        if not score_path.is_file():
            raise ValueError('Missing predictions.csv. Public summaries alone cannot reproduce rankings.')
        original = pd.read_csv(args.run/'backtest_returns.csv', parse_dates=['date']).set_index('date')['return']
        if original.empty or original.index.has_duplicates or not np.isfinite(original).all():
            raise ValueError('Invalid source returns.')
        start = settings['DATA_START']
    else:
        if not args.settings or not args.history_start:
            raise ValueError('Custom --scores requires --settings and --history-start.')
        score_path, settings_path = args.scores, args.settings
        settings = json.loads(settings_path.read_text(encoding='utf-8-sig'))
        start = args.history_start
    cfg = portfolio(settings, args.policy)
    frame = pd.read_csv(score_path, dtype={'stock':str}, usecols=['date','stock','score','vol'])
    frame['date'] = pd.to_datetime(frame.date)
    if (frame.empty or frame.isna().any().any() or frame.duplicated(['date','stock']).any()
            or not frame.date.eq(frame.date.dt.normalize()).all() or frame.date.dt.tz is not None):
        raise ValueError('Require unique, complete daily (date, stock) scores.')
    if not np.isfinite(frame[['score','vol']].to_numpy(float)).all() or (frame.vol <= 0).any():
        raise ValueError('Require finite scores and positive risk.')
    frame = frame.sort_values(['date','stock'])
    sessions = pd.DatetimeIndex(frame.date.unique())
    if len(sessions) < 2 or pd.Timestamp(start) > sessions[0]:
        raise ValueError('Invalid test interval or history start.')
    codes = set(expected) if expected else set(frame.stock)
    if not set(frame.stock) <= codes:
        raise ValueError('Prediction outside source universe.')
    if original is not None:
        if sessions[0] != pd.Timestamp(src['split']['test_start']) or not sessions[1:].equals(original.index):
            raise ValueError('Prediction dates do not cover the source return dates.')
        if sessions[-1] != pd.Timestamp(src['test_last_return']):
            raise ValueError('Truncated predictions and returns.')
    end = sessions[-1].date().isoformat()
    raw, manifest = execution_panel(codes, start, end, raw=args.raw,
                                    cache=args.download_cache, expected=expected)
    actual = raw.index.get_level_values('date').unique()
    if not sessions.equals(actual[actual >= sessions[0]]):
        raise ValueError('Missing signal or price date in test calendar.')
    keys = pd.MultiIndex.from_frame(frame[['date','stock']])
    if not keys.isin(raw.index).all():
        raise ValueError('Missing execution data for a scored stock.')
    masks = guarded_panel(raw, args.min_prior)
    signals = {}
    for row in frame.itertuples(index=False):
        signals.setdefault(row.date,{})[row.stock] = {'score':float(row.score), 'vol':float(row.vol)}
    # Same signals, costs, prices and initial cash in both passes.
    base = Backtester(portfolio(settings,'basket'), verbose=False).run(signals,masks[['close']])
    guarded = Backtester(cfg,verbose=False).run(signals,masks)
    comparison = pd.DataFrame({'control':base.returns,'guarded':guarded.returns})
    stats = dict(schema='guarded-replay-v1', history_start=start, first_signal=str(sessions[0].date()),
                 final_session=end, minimum_prior=args.min_prior, settings=vars(cfg),
                 scores_sha256=file_hash(score_path), settings_sha256=file_hash(settings_path),
                 stocks=len(codes), score_rows=len(frame), return_days=len(comparison),
                 ineligible_scores=int((~masks.loc[keys,'eligible']).sum()),
                 blocked_rebalances=len(guarded.blocked_rebalances),
                 control_return=base.metrics['total_return'], guarded_return=guarded.metrics['total_return'],
                 guarded_max_drawdown=guarded.metrics['max_drawdown'],
                 scope='Frozen scores. Availability and execution sensitivity only. No training or price-limit correction.')
    if original is not None:
        comparison['saved'] = original
        stats['saved_returns_sha256'] = file_hash(args.run/'backtest_returns.csv')
        stats['control_max_abs_error'] = float((base.returns-original).abs().max())
        stats['control_matches_saved'] = bool(np.allclose(base.returns,original,rtol=1e-10,atol=1e-12))
        if args.require_match and not stats['control_matches_saved']:
            raise ValueError('Control differs from original returns. Verify price vintage and portfolio settings.')
    elif args.require_match:
        raise ValueError('--require-match requires an existing v4 run.')
    blocked = [dict(date=item['date'],stock=s) for item in guarded.blocked_rebalances for s in item['stocks']]
    out = args.out
    out.mkdir(parents=True,exist_ok=False)
    comparison.rename_axis('date').to_csv(out/'comparison.csv')
    guarded.returns.rename_axis('date').rename('return').to_csv(out/'backtest_returns.csv')
    pd.DataFrame(guarded.positions or [],columns=None if guarded.positions else ['date']).to_csv(out/'positions.csv',index=False)
    pd.DataFrame(guarded.trades,columns=['date','turnover','cost','cash_weight']).to_csv(out/'trades.csv',index=False)
    pd.DataFrame(blocked,columns=['date','stock']).to_csv(out/'blocked.csv',index=False)
    masks.loc[keys].to_csv(out/'scored_masks.csv')
    (out/'sources.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    (out/'execution.json').write_text(json.dumps(stats,indent=2,allow_nan=False),encoding='utf8')
    return stats


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',nargs='?',type=Path,help='Local v4 run containing predictions and returns.')
    p.add_argument('--scores',type=Path,help='Alternative daily date,stock,score,vol CSV including the final mark date.')
    p.add_argument('--settings',type=Path,help='Custom score portfolio settings JSON.')
    p.add_argument('--history-start',help='Start of historical coverage for custom scores, YYYY-MM-DD.')
    feed = p.add_mutually_exclusive_group(required=True)
    feed.add_argument('--raw',type=Path,help='Offline per-stock BaoStock JSON directory.')
    feed.add_argument('--download-cache',type=Path,help='Explicitly fetch missing execution bars into this cache.')
    p.add_argument('--out',type=Path,required=True,help='New result directory.')
    p.add_argument('--policy',choices=['basket','freeze'],default='freeze')
    p.add_argument('--min-prior',type=int,default=180)
    p.add_argument('--require-match',action='store_true',help='Stop if unguarded control differs from the v4 run.')
    args = p.parse_args(argv)
    if bool(args.run) == bool(args.scores):
        p.error('Choose either a v4 run directory or --scores.')
    if args.min_prior < 0 or (args.require_match and args.scores):
        p.error('Require nonnegative --min-prior and reserve --require-match for a v4 run.')
    return args


if __name__ == '__main__':
    print(json.dumps(replay(parse()),indent=2,allow_nan=False))
