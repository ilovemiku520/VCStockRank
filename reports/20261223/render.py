"""Rebuild the December charts from the checked-in daily outputs. Standard library only."""
import csv
from datetime import date
from fractions import Fraction
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INK, MUTE, RULE = '#132c42', '#50677b', '#d5e0e7'
TEAL, BLUE, PLUM, RUST = '#007565', '#2764b3', '#8653a4', '#b54b25'
STYLES = {
    'svd': ('Rank-one SVD', TEAL),
    'hosvd': ('HOSVD', BLUE),
    'pca': ('PCA ridge', PLUM),
    'full': ('Full ridge', RUST),
    'equal_gross': ('Equal weight', MUTE),
}


def rows(path):
    with (ROOT / path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def pct(v):
    return f'{float(v):+.2f}%'.replace('-', '−')


def rounded(v):
    """Round an exact fraction to hundredths of a percentage point."""
    a = abs(v) * 10000
    n = (2 * a.numerator + a.denominator) // (2 * a.denominator)
    return ('-' if v < 0 and n else '') + f'{n // 100}.{n % 100:02d}'


def cumulative():
    table = {r['model']: r for r in rows('metrics.csv')}
    monthly = {r['model']: r for r in rows('monthly_pct.csv')}
    result = {}
    for model in STYLES:
        filename = 'equal_gross.csv' if model == 'equal_gross' else model + '/backtest_returns.csv'
        records = rows(filename)
        dates = [r['date'] for r in records]
        assert dates == sorted(set(dates)) and len(dates) == 61
        if result:
            assert list(result) == dates
        wealth = high = Fraction(1)
        loss = Fraction(0)
        periods = {}
        for row in records:
            key, factor = row['date'], 1 + Fraction(row['return'])
            period = key[:7]
            periods[period] = periods.get(period, 1) * factor
            wealth *= factor
            high = max(high, wealth)
            loss = max(loss, 1 - wealth / high)
            result.setdefault(key, {'date': key})[model] = rounded(wealth - 1)
        assert table[model]['return_pct'] == rounded(wealth - 1)
        assert table[model]['max_drawdown_pct'] == rounded(loss)
        assert all(monthly[model][m] == rounded(v - 1) for m, v in periods.items())
    with (ROOT / 'cumulative_pct.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, ['date', *STYLES], lineterminator='\n')
        writer.writeheader()
        writer.writerows(result.values())
    return list(result.values())


class Figure:
    def __init__(self, title, subtitle, height):
        self.h = height
        self.s = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 {height}" '
            f'width="1080" height="{height}" role="img" aria-labelledby="t d">',
            f'<title id="t">{escape(title)}</title><desc id="d">{escape(subtitle)}</desc>',
            '<rect width="100%" height="100%" fill="#fbfcfe"/>',
            '<g font-family="Arial, Helvetica, sans-serif">',
        ]
        self.text(35, 36, 'VCSTOCKRANK    /    A-SHARES', 14, TEAL, 700)
        self.text(1045, 36, '22 SEP – 23 DEC 2026', 14, MUTE, 700, 'end')
        self.text(34, 79, title, 32, INK, 700)
        self.text(35, 109, subtitle, 17, MUTE)

    def text(self, x, y, value, size=16, fill=INK, weight=400, align='start'):
        self.s.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" font-weight="{weight}" '
                      f'text-anchor="{align}" fill="{fill}">{escape(str(value))}</text>')

    def line(self, x, y, x2, y2, color=RULE, width=1, dash='none'):
        self.s.append(f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
                      f'stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"/>')

    def dot(self, x, y, color):
        self.s.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5.5" fill="{color}" '
                      'stroke="#fff" stroke-width="1.5"/>')

    def save(self, filename, note):
        self.line(35, self.h - 50, 1045, self.h - 50)
        self.text(35, self.h - 20, note, 15, MUTE)
        self.s.append('</g></svg>')
        (ROOT / filename).write_bytes(('\n'.join(self.s) + '\n').encode('utf-8'))


def lines(data):
    fig = Figure('Cumulative return', '225 stocks   /   61 returns   /   Four models after costs and a gross equal-weight reference', 575)

    def x(i):
        return 82 + 700 * i / len(data)

    def y(v):
        return 166 - float(v) * 7.35

    for v in [0, -10, -20, -30, -40]:
        fig.line(81, y(v), 782, y(v), RULE if v else '#8699ac', 1.3)
        fig.text(70, y(v) + 5, f'{v}%'.replace('-', '−'), 15, MUTE, align='end')
    for i in range(0, len(data), 10):
        label = date.fromisoformat(data[i]['date']).strftime('%b %d')
        fig.text(x(i+1), 500, label, 15, MUTE, align='middle')
    # Order labels by final value, leaving space for nearly coincident returns.
    order = sorted(STYLES, key=lambda k: float(data[-1][k]), reverse=True)
    label_y = 165
    for k in order:
        title, col = STYLES[k]
        end = data[-1][k]
        label_y = max(y(end), label_y + 35)
        fig.line(784, y(end), 816, label_y, col, 1.4)
        fig.text(824, label_y + 5, title, 16, col, 700)
        fig.text(1045, label_y + 5, pct(end), 17, col, 700, 'end')
    for k in reversed(order):
        col = STYLES[k][1]
        points = ' '.join(f'{x(i):.2f},{y(v):.2f}' for i, v in enumerate([0] + [r[k] for r in data]))
        dash = '7 5' if k == 'equal_gross' else 'none'
        width = 3.7 if k == 'svd' else 2.5
        fig.s.append(f'<polyline points="{points}" fill="none" stroke="{col}" stroke-width="{width}" '
                     f'stroke-linejoin="round" stroke-dasharray="{dash}"/>')
        fig.dot(x(len(data)), y(data[-1][k]), col)
    fig.save('returns.svg', 'Each step is one trading session. The dashed line excludes trading costs. All models use a 20-place holding buffer.')


def heatmap():
    fig = Figure('Monthly returns and risk', 'Net model returns by calendar month, with full-period drawdown and mean daily rank IC', 495)
    summary = {r['model']: r for r in rows('metrics.csv')}
    for j, label in enumerate(['Sep 22–30', 'October', 'November', 'Dec 1–23', 'Max DD', 'Rank IC']):
        fig.text(281 + 136*j, 154, label, 16, MUTE, 700, 'middle')
    for i, row in enumerate(rows('monthly_pct.csv')):
        model = row['model']
        title, col = STYLES[model]
        y = 190 + 53*i
        fig.dot(42, y, col)
        fig.text(58, y + 6, title, 18, INK, 700)
        for j, m in enumerate(['09', '10', '11', '12']):
            v = float(row['2026-' + m])
            x = 281 + 136*j
            hue = '#c85c34' if v < 0 else '#078979'
            opacity = 0.05 + 0.52 * min(abs(v) / 28, 1)
            fig.s.append(f'<rect x="{x-65}" y="{y-24}" width="130" height="47" rx="4" '
                         f'fill="{hue}" fill-opacity="{opacity:.3f}"/>')
            fig.text(x, y + 6, pct(v), 18, INK, 700, 'middle')
        metrics = summary[model]
        fig.text(825, y + 6, metrics['max_drawdown_pct'] + '%', 18, INK, 400, 'middle')
        fig.text(961, y + 6, metrics['mean_rank_ic'].replace('-', '−') or '—', 18, INK, 400, 'middle')
    fig.save('monthly.svg', 'September and December are partial months. Drawdown is a positive loss magnitude. Equal weight is gross of costs.')


def intervals():
    fig = Figure('Paired differences across 61 sessions', 'Dots show daily mean differences. Bars show the 2.5th and 97.5th percentiles of paired block resamples.', 475)
    pairs = [('hosvd', 'full', 'HOSVD − Full ridge'), ('svd', 'hosvd', 'SVD − HOSVD'), ('svd', 'pca', 'SVD − PCA ridge')]
    values = {(r['first'], r['second'], r['field']): r for r in rows('intervals.csv')}
    for i, (_, _, label) in enumerate(pairs):
        fig.text(35, 218 + 79*i, label, 17, INK, 700)
    for k, title, x0, lo, hi, ticks in [
        ('ic', 'Rank IC', 267, -.04, .14, [-.04, 0, .04, .08, .12]),
        ('return', 'Net return · basis points per day', 690, -20, 90, [-20, 0, 20, 40, 60, 80]),
    ]:
        def x(z):
            return x0 + 345 * (z-lo) / (hi-lo)
        fig.text(x0, 155, title, 18, INK, 700)
        for v in ticks:
            fig.line(x(v), 188, x(v), 387, MUTE if v == 0 else RULE, 1.5 if v == 0 else 1)
            fig.text(x(v), 181, str(v).replace('-', '−'), 13, MUTE, align='middle')
        for i, (a, b, _) in enumerate(pairs):
            r = values[a, b, k]
            left, middle, right = [x(float(r[f])) for f in ('p025','mean_difference','p975')]
            col = TEAL if k == 'ic' else BLUE
            y = 211 + i*79
            fig.line(left, y, right, y, col, 3.5)
            for endpoint in (left, right):
                fig.line(endpoint, y-6, endpoint, y+6, col, 2)
            fig.dot(middle, y, col)
            s = f"{r['mean_difference']}   [{r['p025']}, {r['p975']}]".replace('-', '−')
            fig.text(x0 + 172, y+28, s, 15, INK, 400, 'middle')
    fig.save('intervals.svg', '2,000 circular block resamples   /   10-session blocks   /   seed 42   /   no multiple-testing adjustment')


if __name__ == '__main__':
    lines(cumulative())
    heatmap()
    intervals()
