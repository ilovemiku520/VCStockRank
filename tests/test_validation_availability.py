"""A missing future outcome must not remove a candidate from buffer trials."""
from types import SimpleNamespace

import pandas as pd
import pytest

import compare_models as comparison


def test_turnover_trials_keep_candidates_with_missing_future_targets(monkeypatch, tmp_path):
    dates = pd.bdate_range('2025-01-02', periods=5)
    index = pd.MultiIndex.from_product([dates, list('ABC')], names=['date', 'stock'])
    design = pd.DataFrame({'feature': [1., 2., 3.] * len(dates), 'risk': .02,
                           'target': [.1, .2, .3] * len(dates)}, index=index)
    validation = design.loc[dates[1]:dates[3]].index
    design.loc[(dates[2], 'C'), 'target'] = float('nan')
    design.loc[dates[3], 'target'] = float('nan')
    source = dict(protocol_version=4, settings={'LABEL_HORIZON': 1},
                  split=dict(train_end=dates[0], validation_start=dates[1],
                             validation_end=dates[3], test_start=dates[4]))
    monkeypatch.setattr(comparison, 'ROOT', tmp_path)
    monkeypatch.setattr(comparison, 'read_json', lambda _: source)
    monkeypatch.setattr(comparison, 'read_source', lambda *_: ((design, ['feature']), None))
    monkeypatch.setattr(comparison, 'capture_source', lambda _: {})
    monkeypatch.setattr(comparison, 'write_json', lambda *_: None)
    monkeypatch.setattr(comparison, 'update_status', lambda *_: None)

    class TrialsComplete(Exception):
        pass

    class FrozenModel:
        def fit(self, train, val, columns):
            self.diagnostics = {}
            pd.testing.assert_index_equal(val.index, design.loc[validation].dropna(subset=['target']).index)
            return self

        def predict(self, frame):
            return frame['feature']

        def save(self, path):
            raise TrialsComplete

    buffers = []

    def trial(predictions, prices, horizon, settings):
        pd.testing.assert_index_equal(predictions.index, validation)
        assert predictions.loc[(dates[2], 'C'), 'score'] == 3.
        buffers.append(settings['HOLD_BUFFER'])
        return SimpleNamespace(metrics={'total_return': 0., 'max_drawdown': 0.}, trades=[])

    monkeypatch.setattr(comparison, 'PCARidge', FrozenModel)
    monkeypatch.setattr(comparison, 'backtest_predictions', trial)
    with pytest.raises(TrialsComplete):
        comparison.run_baseline(tmp_path / 'source', turnover_control=True)
    assert buffers == [0, 5, 10, 20]
