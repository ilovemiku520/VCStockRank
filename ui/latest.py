"""Offline dashboard for the latest published multi-model study."""
from html import escape
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from research.experiments import ROOT
from ui.i18n import tr

REPORT = ROOT / 'reports' / '20261223'
COLORS = {'svd': '#007565', 'hosvd': '#2764b3', 'pca': '#8653a4',
          'full': '#b54b25', 'equal_gross': '#50677b'}


def names():
    return {
        'svd': tr('秩一 SVD', 'Rank-one SVD'),
        'hosvd': tr('三轴 HOSVD', 'HOSVD'),
        'pca': tr('PCA 岭回归', 'PCA ridge'),
        'full': tr('全窗口岭回归', 'Full ridge'),
        'equal_gross': tr('等权参考（毛）', 'Equal weight (gross)'),
    }


def read_frame(path: Path):
    frame = pd.read_csv(path, index_col='date')
    if frame.empty or frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError(tr('日期缺失、重复或未排序', 'Missing, duplicate or unordered dates'))
    return frame


def chart_data(mode):
    if mode == 'cumulative':
        return read_frame(REPORT / 'cumulative_pct.csv')
    if mode == 'ic':
        return pd.concat([read_frame(REPORT / model / 'daily_ic.csv')['ic'].rename(model)
                          for model in COLORS if model != 'equal_gross'], axis=1)
    return pd.read_csv(REPORT / 'monthly_pct.csv', index_col='model').T


def plot(mode):
    frame = chart_data(mode)
    keys = [k for k in COLORS if k in frame]
    labels = names()
    unit = tr('收益率 (%)', 'Return (%)') if mode != 'ic' else tr('排名 IC', 'Rank IC')
    period = tr('月份', 'Month') if mode == 'months' else tr('日期', 'Date')
    tidy = frame[keys].rename_axis('period').reset_index().melt(
        'period', var_name='model', value_name='value')
    tidy['label'] = tidy['model'].map(labels)
    palette = alt.Scale(domain=[labels[k] for k in keys], range=[COLORS[k] for k in keys])
    ticks = list(frame.index[::10]) if mode != 'months' else list(frame.index)
    axis = alt.Axis(values=ticks, labelExpr='slice(datum.label, 5)' if mode != 'months'
                    else 'datum.label', labelAngle=0, labelOverlap=True, labelPadding=9)
    base = alt.Chart(tidy).encode(
        x=alt.X('period:O', title=None, sort=None, axis=axis),
        y=alt.Y('value:Q', title=unit, scale=alt.Scale(zero=True)),
        color=alt.Color('label:N', scale=palette, legend=None),
        tooltip=[alt.Tooltip('period:O', title=period),
                 alt.Tooltip('label:N', title=tr('模型', 'Model')),
                 alt.Tooltip('value:Q', title=unit, format='.4f' if mode == 'ic' else '.2f')])
    if mode == 'months':
        chart = base.mark_bar(cornerRadius=2).encode(xOffset=alt.XOffset('label:N', sort=palette.domain))
    else:
        line = base.mark_line(strokeWidth=2.3, interpolate='linear', clip=True).encode(
            strokeDash=alt.condition(alt.datum.model == 'equal_gross',
                                     alt.value([6, 4]), alt.value([1, 0])),
            detail='model:N')
        wide = frame[keys].rename_axis('period').reset_index()
        hover = alt.selection_point(fields=['period'], nearest=True, on='pointerover',
                                    clear='pointerout', empty=False)
        rule = alt.Chart(wide).mark_rule(color='#466978').encode(
            x=alt.X('period:O', sort=None),
            opacity=alt.condition(hover, alt.value(.45), alt.value(0)),
            tooltip=[alt.Tooltip('period:O', title=period)] + [
                alt.Tooltip(k + ':Q', title=labels[k], format='.4f' if mode == 'ic' else '.2f')
                for k in keys]).add_params(hover)
        chart = line + rule
    chart = (chart.properties(height=295).configure_view(stroke=None)
             .configure_axis(labelColor='#415970', labelFontSize=12, titleFontSize=12,
                             gridColor='#e4ecef', domain=False, ticks=False))
    st.altair_chart(chart, theme=None, width='stretch')


def scorecard(metrics):
    labels = names()
    header = tr('模型', 'Model'), tr('收益', 'Return'), tr('回撤', 'Max DD'), tr('排名 IC', 'IC')
    parts = ['<div class="rank-table"><table><thead><tr>']
    parts.extend(f'<th>{col}</th>' for col in header)
    parts.append('</tr></thead><tbody>')
    for key, label in labels.items():
        row = metrics.loc[key]
        value = '—' if pd.isna(row.mean_rank_ic) else f'{row.mean_rank_ic:.4f}'
        parts.append(f'<tr><td><span style="background:{COLORS[key]}"></span>{escape(label)}</td>'
                     f'<td>{row.return_pct:.2f}%</td><td>{row.max_drawdown_pct:.2f}%</td>'
                     f'<td>{value}</td></tr>')
    parts.append('</tbody></table></div>')
    st.markdown(''.join(parts), unsafe_allow_html=True)


def ledger():
    names_map = names()
    models = [k for k in names_map if k != 'equal_gross']
    left, right = st.columns(2)
    model = left.selectbox(tr('模型', 'Model'), models, format_func=names_map.__getitem__, key='ledger_model')
    path = REPORT / model
    trades = read_frame(path / 'trades.csv')
    holdings = read_frame(path / 'positions.csv')
    if not trades.index.equals(holdings.index):
        raise ValueError(tr('交易和持仓日期不一致', 'Trade and position dates do not match'))
    selected = right.selectbox(tr('调仓日', 'Rebalance date'), list(reversed(trades.index)), key='trade_date')
    row = trades.loc[selected]
    st.caption(tr('双向换手率 {:.2%}　交易成本 {:.4%}　现金 {:.2%}',
                  'Two-way turnover {:.2%}   ·   Trading cost {:.4%}   ·   Cash {:.2%}').format(
                      row.turnover, row.cost, row.cash_weight))
    weights = holdings.loc[selected].dropna()
    st.dataframe(pd.DataFrame({tr('股票代码', 'Ticker'): weights.index,
                               tr('目标权重', 'Target weight'): weights.map('{:.2%}'.format)}),
                 width='stretch', hide_index=True, height=245)
    columns = st.columns(4)
    files = [('backtest_returns', tr('每日收益', 'Returns')), ('daily_ic', tr('每日 IC', 'Daily IC')),
             ('positions', tr('持仓', 'Positions')), ('trades', tr('交易', 'Trades'))]
    for column, (stem, label) in zip(columns, files):
        column.download_button(label + ' CSV', (path / (stem + '.csv')).read_bytes(),
                               f'{model}_{stem}.csv', 'text/csv', width='stretch')


def latest_page():
    st.title(tr('A 股横截面排名', 'A-share stock ranking'))
    st.caption(tr('2026 年 9 月 22 日至 12 月 23 日　·　225 只股票　·　61 个交易日',
                  '22 September – 23 December 2026   ·   225 stocks   ·   61 daily returns'))
    try:
        metrics = pd.read_csv(REPORT / 'metrics.csv', index_col='model')
        with st.container(border=True):
            main, stats = st.columns([1.55, 1], gap='medium')
            with main:
                options = {'cumulative': tr('累计收益', 'Cumulative'),
                           'months': tr('月度收益', 'Monthly'), 'ic': tr('每日 IC', 'Daily IC')}
                mode = st.segmented_control(tr('图表', 'Chart'), list(options),
                                            format_func=options.__getitem__, default='cumulative',
                                            key='chart_mode', label_visibility='collapsed')
                plot(mode or 'cumulative')
            with stats:
                st.subheader(tr('全期表现', 'Full period'))
                scorecard(metrics)
                st.caption(tr('四个模型均已扣费。等权参考未扣费。回撤以最大跌幅表示。',
                              'Model returns include costs. Equal weight is gross. Drawdown measures the largest fall from a peak.'))
            if mode == 'ic':
                st.caption(tr('IC 按信号日标记，最后一个可评价信号为 12 月 22 日。',
                              'Rank IC uses signal dates. The last labeled signal is 22 December.'))
            elif mode == 'months':
                st.caption(tr('9 月和 12 月仅包括区间内的交易日。', 'September and December are partial months.'))
            else:
                st.caption(tr('悬停查看当日数据。虚线为等权参考。', 'Hover for daily values. The dashed line is the equal-weight reference.'))
        st.write(tr('秩一 SVD 在四种模型中亏损最小，但最大回撤高于等权参考。本期所有模型均亏损。',
                    'Rank-one SVD lost the least of the four models. Its drawdown exceeded the equal-weight reference. All four models lost money.'))
        tabs = st.tabs([tr('持仓与交易', 'Holdings & trades'), tr('不确定性', 'Uncertainty'),
                        tr('数据与方法', 'Data & methods')])
        with tabs[0]:
            ledger()
        with tabs[1]:
            st.write(tr('下表给出配对日均差与区间端点。三个日净收益差区间均包含零。',
                        'Each estimate uses paired daily differences. All three daily net-return intervals include zero.'))
            st.dataframe(pd.read_csv(REPORT / 'intervals.csv'), hide_index=True, width='stretch')
            st.caption(tr('循环区块自助法，区块为 10 个交易日，共 2,000 次重采样，种子 42。未做多重检验修正。',
                          '2,000 circular block resamples of ten sessions, seed 42. No multiple-testing adjustment.'))
        with tabs[2]:
            st.write(tr('固定股票池，按收盘价模拟交易。单边交易费率 0.10%，滑点 0.05%。复权价格和模拟成交限制了实盘解释。',
                        'Fixed stock universe with simulated closing prices. Each traded side incurs 0.10% cost and 0.05% slippage. Adjusted prices and simulated fills limit real-world interpretation.'))
            for col, file, label in zip(st.columns(3), ['metrics', 'cumulative_pct', 'intervals'],
                                         [tr('指标', 'Metrics'), tr('累计收益', 'Returns'), tr('区间', 'Intervals')]):
                col.download_button(label + ' CSV', (REPORT / (file + '.csv')).read_bytes(),
                                    file + '.csv', 'text/csv', key='export_' + file, width='stretch')
            st.json((REPORT / 'settings.json').read_text(encoding='utf8'), expanded=False)
    except (OSError, ValueError, KeyError, pd.errors.ParserError) as exc:
        st.error(tr('无法读取最新报告，请检查 reports/20261223 中的文件。', 'Check the published files in reports/20261223.'))
        st.caption(str(exc))
