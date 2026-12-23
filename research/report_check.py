"""Check the 2026-12-23 report without rewriting the published outputs."""
import csv
import json
import shutil
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path


REPORT = Path(__file__).resolve().parents[1] / 'reports' / '20261223'
MODELS = ('svd', 'hosvd', 'pca', 'full', 'equal_gross')
# Frozen study calendar, including the first signal and the final price mark.
SESSIONS = [f'2026-{month}-{day}' for month, days in {
    '09': '21 22 23 24 28 29 30',
    '10': '08 09 12 13 14 15 16 19 20 21 22 23 26 27 28 29 30',
    '11': '02 03 04 05 06 09 10 11 12 13 16 17 18 19 20 23 24 25 26 27 30',
    '12': '01 02 03 04 07 08 09 10 11 14 15 16 17 18 21 22 23',
}.items() for day in days.split()]
SIGNALS, RETURNS = SESSIONS[:-1], SESSIONS[1:]


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _rows(path, field, expected):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        data = list(csv.DictReader(stream))
    _check([r[field] for r in data] == list(expected), f'{path}: unexpected {field} sequence')
    return data


def _rounded(value, digits=2):
    """Exact decimals, rounding half away from zero in the report's display units."""
    scale = 10 ** digits
    n = int(abs(value) * scale + Fraction(1, 2))
    sign = '-' if value < 0 and n else ''
    return f'{sign}{n // scale}.{n % scale:0{digits}d}'


def _selection(root):
    cfg = json.loads((root / 'settings.json').read_text(encoding='utf-8-sig'))
    fit = json.loads((root / 'selection.json').read_text(encoding='utf-8-sig'))
    for key, expected in [('first_signal', SESSIONS[0]), ('last_signal', SESSIONS[-1]),
                          ('validation_start', '2026-04-13')]:
        recorded = 'val_start' if key == 'validation_start' else key
        _check(cfg[key] == fit[recorded][:10] == expected, f'Inconsistent {key}')
    _check(fit['train_end'][:10] == '2026-04-02' and fit['val_end'][:10] == '2026-09-11',
           'Unexpected training or validation boundary')
    pca, window = fit['pca'], fit['window']
    trials = pca['validation_trials']
    _check([t['alpha'] for t in trials] == cfg['alphas'] and
           all(abs(t['validation_ic']) <= 1 and 0 <= t['validation_mse'] < float('inf') for t in trials),
           'Invalid PCA validation trials')
    best = max(trials, key=lambda t: (t['validation_ic'], -t['validation_mse']))
    _check(best['alpha'] == pca['selected_alpha'], 'Invalid PCA selection')
    for key, grid, field in [('alpha', 'alphas', 'alpha_val_ic'), ('svd_rank', 'matrix_ranks', 'svd_val_ic'),
                             ('hosvd_ranks', 'tucker_ranks', 'hosvd_val_ic')]:
        values = window[field]
        _check(values and len(values) == len(cfg[grid]) and all(abs(v) <= 1 for v in values)
               and cfg[grid][values.index(max(values))] == window[key], f'Invalid validation choice for {key}')


def _series(root, summary, monthly, curve):
    name = summary['model']
    gross = name == 'equal_gross'
    path = root / 'equal_gross.csv' if gross else root / name / 'backtest_returns.csv'
    rows = _rows(path, 'date', RETURNS)
    _check((summary['first_return'], summary['last_return'], summary['days'], summary['costs']) ==
           (RETURNS[0], RETURNS[-1], str(len(RETURNS)), 'gross' if gross else 'net'), f'{name}: metadata')
    wealth = peak = Fraction(1)
    drawdown = Fraction(0)
    months = {}
    rs = [Fraction(row['return']) for row in rows]
    for day, r, point in zip(RETURNS, rs, curve, strict=True):
        _check(r >= -1, f'{name}: invalid daily return on {day}')
        wealth *= 1 + r
        peak = max(peak, wealth)
        drawdown = max(drawdown, 1 - wealth / peak)
        months[day[:7]] = months.get(day[:7], 1) * (1 + r)
        _check(point[name] == _rounded((wealth - 1) * 100), f'{name}: cumulative return on {day}')
    _check(summary['return_pct'] == _rounded((wealth - 1) * 100) and
           summary['max_drawdown_pct'] == _rounded(drawdown * 100), f'{name}: return or drawdown')
    _check(monthly == {'model': name, **{m: _rounded((v - 1) * 100) for m, v in months.items()}},
           f'{name}: monthly returns')
    if gross:
        _check(not summary['mean_rank_ic'], 'Unexpected reference IC')
        return {}
    for filename in ('trades.csv', 'positions.csv'):
        _rows(root / name / filename, 'date', SIGNALS)
    ic = [Fraction(row['ic']) for row in _rows(root / name / 'daily_ic.csv', 'date', SIGNALS)]
    _check(all(abs(v) <= 1 for v in ic) and summary['mean_rank_ic'] == _rounded(sum(ic) / len(ic), 4),
           f'{name}: rank IC')
    return {'ic': sum(ic) / len(ic), 'return': sum(rs) / len(rs)}


def _intervals(root, means):
    # Check observed differences and bounds. The report does not ship bootstrap draws.
    pairs = [('svd', 'hosvd'), ('hosvd', 'full'), ('svd', 'pca')]
    rows = _rows(root / 'intervals.csv', 'first', [a for a, _ in pairs for _ in range(2)])
    for row, (a, b, field) in zip(rows, [(a, b, f) for a, b in pairs for f in ('ic', 'return')], strict=True):
        dates, unit, multiplier, digits = ((SIGNALS, 'rank IC', 1, 4) if field == 'ic'
                                           else (RETURNS, 'basis points/day', 10000, 2))
        diff = (means[a][field] - means[b][field]) * multiplier
        _check((row['second'], row['field'], row['unit'], row['start'], row['end'], row['days']) ==
               (b, field, unit, dates[0], dates[-1], str(len(dates))) and
               row['mean_difference'] == _rounded(diff, digits) and Fraction(row['p025']) <= Fraction(row['p975']),
               f'Invalid interval for {a}, {b}, {field}')


def check_report(root=REPORT):
    root = Path(root)
    _selection(root)
    metrics = _rows(root / 'metrics.csv', 'model', MODELS)
    monthly = _rows(root / 'monthly_pct.csv', 'model', MODELS)
    curve = _rows(root / 'cumulative_pct.csv', 'date', RETURNS)
    means = {m['model']: _series(root, m, month, curve) for m, month in zip(metrics, monthly, strict=True)}
    _intervals(root, means)
    with tempfile.TemporaryDirectory() as tmp:
        # Omit generated files so a missing render step cannot pass by reusing an old chart.
        work = shutil.copytree(root, Path(tmp) / 'report',
                               ignore=shutil.ignore_patterns('*.svg', 'cumulative_pct.csv', 'utility.csv', 'render.py'))
        shutil.copyfile(REPORT / 'render.py', work / 'render.py')
        built = subprocess.run([sys.executable, '-I', '-B', 'render.py'], cwd=work,
                               capture_output=True, text=True, errors='replace')
        if built.returncode:
            raise ValueError('Render failed. ' + built.stderr.strip().splitlines()[-1])
        for name in ('cumulative_pct.csv', 'utility.csv', 'returns.svg', 'monthly.svg', 'intervals.svg',
                     'screening.svg', 'screening-zh.svg', 'relative.svg', 'exclusion.svg', 'exclusion-zh.svg'):
            _check((work / name).read_text(encoding='utf-8') == (root / name).read_text(encoding='utf-8'),
                   f'Stale {name}. Run python reports/20261223/render.py to regenerate.')


if __name__ == '__main__':
    try:
        check_report()
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f'Report check failed: {exc}') from exc
    print('Verified 20261223 report: 61 daily returns, four models, rank groups, costs and figures.')
