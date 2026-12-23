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


def utility():
    """Separate forecast sorting from the existing portfolio with its actual turnover."""
    reference = rows('equal_gross.csv')
    buckets = rows('rank_buckets.csv')
    repriced = rows('gross_returns.csv')
    screens = rows('screen_net.csv')
    keys = [m for m in STYLES if m != 'equal_gross']
    if len(screens) != len(reference) * (len(keys) + 1):
        raise ValueError('Unexpected number of screen returns')
    if any(len(data) != len(reference) * len(keys) or {r['model'] for r in data} != set(keys)
           for data in (buckets, repriced)):
        raise ValueError('Unexpected model set or record count in the ranking or holding data')

    def display(x):
        return rounded(x / 100)

    def wealth(path):
        v = Fraction(1)
        for ret in path:
            v *= 1 + ret
        return v

    dates = [r['date'] for r in reference]
    market = [Fraction(r['return']) for r in reference]
    ref = wealth(market)

    def screened(model, returns):
        daily = [r for r in screens if r['model'] == model]
        if ([r['signal_date'] for r in daily] != ['2026-09-21'] + dates[:-1]
                or [r['return_date'] for r in daily] != dates):
            raise ValueError(f'{model} screen dates differ from the study')
        values = []
        for row, gross in zip(daily, returns, strict=True):
            turnover = Fraction(row['turnover'])
            actual = Fraction(row['net_return'])
            expected = (1 + gross) * (1 - turnover * Fraction(15, 10000)) - 1
            if not 0 <= turnover <= 2 or abs(expected - actual) > Fraction(1, 10**12):
                raise ValueError(f'{model} screen cost mismatch on {row["return_date"]}')
            values.append(actual)
        return values

    pool = screened('pool', market)
    paths = {'pool': pool}
    output = []
    for model in keys:
        ranked = [r for r in buckets if r['model'] == model]
        gross = [r for r in repriced if r['model'] == model]
        net = rows(model + '/backtest_returns.csv')
        trades = rows(model + '/trades.csv')
        signals = [t['date'] for t in trades]
        if ([r['signal_date'] for r in ranked] != signals or signals != ['2026-09-21'] + dates[:-1]
                or [r['return_date'] for r in ranked] != dates or [r['date'] for r in gross] != dates
                or [r['date'] for r in net] != dates):
            raise ValueError(f'{model} has misaligned signal or return dates')
        by_day = [[Fraction(r['q' + str(j)]) for j in range(1, 6)] for r in ranked]
        after = [Fraction(r['return']) for r in net]
        before = [Fraction(r['gross_return']) for r in gross]
        for i, day in enumerate(dates):
            if abs(sum(by_day[i]) / 5 - market[i]) > Fraction(1, 10**12):
                raise ValueError(f'{model} rank groups do not match the pool on {day}')
            charge = Fraction(trades[i]['cost'])
            if not 0 <= charge < 1 or abs((1 + before[i]) * (1 - charge) - (1 + after[i])) > Fraction(1, 10**12):
                raise ValueError(f'{model} cost replay mismatch on {day}')
        means = [sum(q) * 10000 / len(dates) for q in zip(*by_day)]
        kept = screened(model, [sum(day[:4]) / 4 for day in by_day])
        paths[model] = kept
        result = {'model': model, **{f'q{i}_bp': display(x) for i, x in enumerate(means, 1)}}
        result.update(spread_bp=display(means[0] - means[-1]),
                      top_beats_bottom_days=sum(r[0] > r[-1] for r in by_day),
                      sessions=len(dates), gross_pct=rounded(wealth(before) - 1),
                      net_pct=rounded(wealth(after) - 1), pool_pct=rounded(ref - 1),
                      gross_gap_pp=rounded(wealth(before) - ref),
                      cost_drag_pp=rounded(wealth(before) - wealth(after)),
                      net_gap_pp=rounded(wealth(after) - ref))
        result.update(kept_net_pct=rounded(wealth(kept) - 1), pool_net_pct=rounded(wealth(pool) - 1),
                      screen_gap_pp=rounded(wealth(kept) - wealth(pool)),
                      screen_wins=sum(x > y for x, y in zip(kept, pool, strict=True)))
        for month in ('09', '10', '11', '12'):
            indices = [i for i, day in enumerate(dates) if day[5:7] == month]
            result[f'gap_{month}_pp'] = rounded(wealth(after[i] for i in indices) -
                                               wealth(market[i] for i in indices))
        output.append(result)
    with (ROOT / 'utility.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(output)
    return output, paths


def signed(number):
    return f'{float(number):+.2f}'.replace('-', '−')


def block(fig, x, y, width, height, color, radius=4):
    fig.s.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{width:.2f}" height="{height:.2f}" '
                 f'rx="{radius}" fill="{color}"/>')


def exclusion_chart(data, paths, zh=False):
    """Contrast two net paths on the left with all four terminal gaps on the right."""
    def word(english, chinese):
        return chinese if zh else english

    fig = Figure(word('Did screening out the lowest 45 help?', '每天剔除评分最低的 45 只股票，结果如何？'),
                 word('Keep 180 vs. all 225   /   Daily equal weights   /   Both sides pay fees and slippage',
                      '保留 180 只与全部 225 只对照   /   每日等权调仓   /   两边均扣除交易费和滑点'), 556)
    fig.line(35, 133, 1045, 133)
    fig.line(555, 155, 555, 418)
    fig.text(35, 173, word('SVD · Cumulative net return', '秩一 SVD · 累计净收益'), 21, INK, 700)
    fig.text(583, 173, word('Net gap vs. all 225 · percentage points', '相对全部 225 只的净收益差 · 百分点'), 21, INK, 700)

    def y(value):
        return 213 - float(value) * 6.65

    for v in [0, -10, -20]:
        fig.line(85, y(v), 523, y(v), RULE if v else '#8699ac')
        fig.text(76, y(v) + 5, f'{v}%'.replace('-', '−'), 15, MUTE, align='end')
    for key, color, dash in [('pool', MUTE, '6 4'), ('svd', TEAL, 'none')]:
        wealth = Fraction(1)
        points = [f'85,{y(0):.2f}']
        for i, value in enumerate(paths[key], 1):
            wealth *= 1 + value
            points.append(f'{85 + 438 * i / len(paths[key]):.2f},{y(100 * (wealth - 1)):.2f}')
        fig.s.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="3" '
                     f'stroke-linejoin="round" stroke-dasharray="{dash}"/>')
        fig.dot(523, y(100 * (wealth - 1)), color)
    fig.text(85, 395, word('Sep 21 · start', '9 月 21 日起点'), 15, MUTE)
    fig.text(523, 395, word('Dec 23', '12 月 23 日'), 15, MUTE, align='end')
    fig.line(819, 201, 819, 396, '#91a6b4')
    fig.text(819, 195, '0', 14, MUTE, align='middle')
    for i, row in enumerate(data):
        v = float(row['screen_gap_pp'])
        yy = 224 + i * 51
        col = TEAL if v >= 0 else RUST
        label = word(STYLES[row['model']][0], ['秩一 SVD', '三轴 HOSVD', 'PCA 岭回归', '全窗口岭回归'][i])
        fig.text(583, yy + 6, label, 17, INK, 700)
        block(fig, 819 + min(v, 0) * 63, yy - 11, abs(v) * 63, 22, col)
        fig.text(1043, yy + 6, signed(v), 19, col, 700, 'end')
    study = next(r for r in data if r['model'] == 'svd')
    block(fig, 34, 424, 1012, 67, '#e7f1f2', 8)
    for x, key, col, label in [
            (53, 'kept_net_pct', TEAL, word('SVD · 180 kept', 'SVD 保留 180 只')),
            (309, 'pool_net_pct', MUTE, word('All 225 · dashed', '全部 225 只 · 虚线'))]:
        fig.line(x, 446, x + 30, 446, col, 3, '6 4' if col == MUTE else 'none')
        fig.text(x + 40, 451, label, 15, INK, 700)
        fig.text(x + 40, 478, pct(study[key]), 21, col, 700)
    fig.text(588, 451, word('SVD net gap', 'SVD 净收益差'), 15, INK, 700)
    fig.text(588, 478, signed(study['screen_gap_pp']) + word(' pp', ' 个百分点'), 21, TEAL, 700)
    fig.text(830, 451, word('SVD ahead on', 'SVD 单日跑赢'), 15, INK, 700)
    fig.text(830, 478, f"{study['screen_wins']} / {study['sessions']}" + word(' days', ' 天'), 21, INK, 700)
    fig.save('exclusion-zh.svg' if zh else 'exclusion.svg',
             word('Exploratory replay. Both portfolios lost money. Differences use unrounded returns. Each traded side costs 15 bp.',
                  '探索性回放。两组均亏损，差值按未舍入收益计算。单边交易成本为 15 个基点。'))


def signal_chart(data, zh=False):
    """Five independent gross baskets beside a cost bridge for the traded portfolio."""
    def word(english, chinese):
        return chinese if zh else english

    study = next(r for r in data if r['model'] == 'svd')
    fig = Figure(word('Where did the SVD ranking help?', 'SVD 排名能区分强弱吗？'),
                 word('Rank-one SVD   /   225 stocks   /   61 next-day observations',
                      '秩一 SVD   /   225 只股票   /   61 个交易日'), 622)
    fig.line(35, 133, 1045, 133)
    fig.line(547, 155, 547, 468)
    fig.text(35, 173, word('Screen for weak candidates', '筛查表现较弱的股票'), 22, INK, 700)
    fig.text(35, 201, word('Mean next-day return, before costs · bp', '次日平均毛收益 · 基点'), 16, MUTE)
    labels = [word('Highest', '最高分'), '2', '3', '4', word('Lowest', '最低分')]
    values = [float(study[f'q{i}_bp']) for i in range(1, 6)]
    if not all(-50 <= v < 0 for v in values):
        raise ValueError('Check the scale and caption of the December rank chart')
    fig.line(420, 221, 420, 432, '#98adb9')
    fig.text(420, 213, '0', 14, MUTE, 400, 'middle')
    for i, (label, v) in enumerate(zip(labels, values)):
        y = 235 + 45 * i
        fig.text(35, y + 6, label, 17, INK, 700 if i in (0, 4) else 400)
        col = [TEAL, '#54958f', '#54958f', '#af7965', RUST][i]
        block(fig, 419 - abs(v) * 5.55, y - 11, abs(v) * 5.55, 22, col)
        fig.text(513, y + 6, signed(v), 18, col if i in (0, 4) else INK, 700, 'end')
    fig.text(35, 461, word('45 names per group. All five means were negative.',
                           '每组 45 只。五组的平均收益均为负。'), 15, MUTE)
    fig.text(577, 173, word('Check the result after costs', '扣费后还剩多少优势？'), 22, INK, 700)
    fig.text(577, 201, word('10 holdings vs. gross equal weight · percentage points',
                            '10 只持仓相对等权毛收益的差值 · 百分点'), 16, MUTE)
    top = float(study['gross_gap_pp'])
    end = float(study['net_gap_pp'])
    if not 0 < end < top < 7:
        raise ValueError('Check the scale and direction of the December cost chart')

    def y(v):
        return 401 - v * 22

    fig.line(580, 401, 1041, 401, '#90a3af')
    fig.line(695, y(top), 766, y(top), MUTE, 1.2, '4 4')
    fig.line(860, y(end), 920, y(end), MUTE, 1.2, '4 4')
    for x, a, b, label, v, col in [
        (650, 0, top, word('Gross gap', '扣费前差值'), top, '#397a96'),
        (811, end, top, word('Costs', '交易费及滑点'), -float(study['cost_drag_pp']), RUST),
        (973, 0, end, word('Net gap', '扣费后差值'), end, TEAL),
    ]:
        block(fig, x - 49, y(b), 98, y(a) - y(b), col)
        fig.text(x, y(b) - 10, signed(v), 21, col, 700, 'middle')
        fig.text(x, 428, label, 16, INK, 700, 'middle')
    fig.text(577, 461, word('Net result {}    /    Gross reference {}', '组合净收益 {}    /    等权毛收益 {}').format(
        pct(study['net_pct']), pct(study['pool_pct'])), 15, MUTE)
    block(fig, 34, 482, 1012, 73, '#e7f1f2', 8)
    fig.text(51, 512, word('Highest minus lowest', '最高分组减最低分组'), 15, MUTE, 700)
    fig.text(51, 539, signed(study['spread_bp']) + word(' bp per day', ' 基点 / 日'), 21, TEAL, 700)
    fig.text(385, 512, word('Highest group ahead', '最高分组跑赢最低分组'), 15, MUTE, 700)
    fig.text(385, 539, f"{study['top_beats_bottom_days']} / {study['sessions']}" + word(' days', ' 个交易日'), 21, INK, 700)
    fig.text(744, 512, word('Best average return', '平均收益最高的组别'), 15, MUTE, 700)
    best = values.index(max(values)) + 1
    fig.text(744, 539, word(f'Group {best}', f'第 {best} 组'), 21, INK, 700)
    fig.save('screening-zh.svg' if zh else 'screening.svg',
             word('The five baskets measure ranking quality. The separate ten-stock portfolio includes a holding buffer. Gaps use unrounded returns.',
                  '五组用于检验排名。右图为单独的十股组合，使用持仓排名缓冲。差值按未舍入收益计算。'))


def gaps_chart(data):
    fig = Figure('When did stock selection help?', 'Net model return minus gross equal weight · percentage points · positive means ahead of the pool', 483)
    headers = ['Sep 22–30', 'October', 'November', 'Dec 1–23', 'Full period']
    for j, h in enumerate(headers):
        fig.text(295 + 161 * j, 164, h, 16, INK, 700, 'middle')
    for i, r in enumerate(data):
        y = 208 + 62*i
        name = STYLES[r['model']][0]
        fig.text(35, y+6, name, 18, INK, 700)
        for j, k in enumerate(['gap_09_pp', 'gap_10_pp', 'gap_11_pp', 'gap_12_pp', 'net_gap_pp']):
            v = float(r[k])
            x = 295+161*j
            col = TEAL if v > 0 else RUST
            bg = '#dcf1eb' if v > 0 else '#f9e9e2'
            block(fig, x-73, y-26, 146, 51, col if j==4 else bg)
            fig.text(x, y+6, signed(v), 19, '#ffffff' if j==4 else col, 700, 'middle')
    fig.save('relative.svg', 'The full period compounds daily returns before subtraction. Monthly gaps do not add to the full-period gap.')


if __name__ == '__main__':
    lines(cumulative())
    heatmap()
    intervals()
    study, paths = utility()
    exclusion_chart(study, paths)
    exclusion_chart(study, paths, zh=True)
    signal_chart(study)
    signal_chart(study, zh=True)
    gaps_chart(study)
