"""Check the offline study page using the real published files."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / 'app.py')


def test_default_report_and_trades():
    app = AppTest.from_file(APP, default_timeout=15).run()
    assert not app.exception and not app.error
    assert app.sidebar.radio[0].value == 'latest'
    assert app.title[0].value == 'A 股横截面排名'
    assert app.selectbox(key='trade_date').value == '2026-12-22'
    assert app.selectbox(key='ledger_model').value == 'svd'
    assert 'sh.601298' in set(app.dataframe[0].value['股票代码'])
    app.selectbox(key='ledger_model').set_value('pca').run()
    app.selectbox(key='trade_date').set_value('2026-09-21').run()
    assert not app.exception and not app.error
    assert app.selectbox(key='ledger_model').value == 'pca'
    assert not app.dataframe[0].value.empty
    app.sidebar.selectbox[0].set_value('English').run()
    assert not app.exception and not app.error
    assert 'Ticker' in app.dataframe[0].value.columns


def test_chart_periods_and_missing_study(tmp_path, monkeypatch):
    from ui import latest

    assert latest.chart_data('cumulative').index[-1] == '2026-12-23'
    assert latest.chart_data('ic').index[-1] == '2026-12-22'
    assert latest.chart_data('months').index.tolist() == ['2026-09', '2026-10', '2026-11', '2026-12']
    monkeypatch.setattr(latest, 'REPORT', tmp_path)
    app = AppTest.from_file(APP, default_timeout=15).run()
    assert not app.exception
    assert 'reports/20261223' in app.error[0].value
    app.sidebar.radio[0].set_value('stocks').run()
    assert not app.exception and not app.error
