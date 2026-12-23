"""Deterministic fit, lag ordering and frozen score replay checks."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from research.lag_ridge import compress, lag_design, models, predict, replay


def _panel(days=12):
    return pd.MultiIndex.from_product(
        [pd.bdate_range('2021-01-01', periods=days), list('ABCDE')], names=['date', 'stock']
    )


def test_causal_lags_and_panel_alignment():
    idx = _panel()
    dates = idx.levels[0]
    f = pd.DataFrame({'one': np.arange(len(idx), dtype=float), 'two': -np.arange(len(idx))}, index=idx)
    f = f.drop((dates[3], 'B'))
    target = f.index[f.index.get_level_values('date') >= dates[7]][::-1]
    x = lag_design(f.sample(frac=1, random_state=10), ['one', 'two'], target, 5)
    for i, (date, stock) in enumerate(target):
        past = f.xs(stock, level='stock')
        np.testing.assert_array_equal(x[i], past.loc[past.index < date].tail(5).values)
    changed = f.copy()
    changed.loc[changed.index.get_level_values('date') >= dates[7]] = 10**6
    np.testing.assert_array_equal(lag_design(changed, ['one', 'two'], target[-5:], 5), x[-5:])
    with pytest.raises(ValueError, match='Duplicate'):
        lag_design(f, ['one'], target[[0, 0]], 5)
    with pytest.raises(ValueError, match='insufficient'):
        lag_design(f, ['one'], f.index[:1], 5)
    f.loc[(dates[6], 'B'), 'one'] = np.inf
    with pytest.raises(ValueError, match='Nonfinite'):
        lag_design(f, ['one'], target, 5)


def test_tensor_reconstructions():
    rng = np.random.default_rng(200)
    b = rng.normal(size=(6, 9, 3))
    np.testing.assert_allclose(compress(b, b.shape)[0], b, atol=1e-12)
    outer = np.einsum('a,b,c->abc', rng.normal(size=6), rng.normal(size=9), rng.normal(size=3))
    np.testing.assert_allclose(compress(outer, [1, 1, 1])[0], outer, atol=1e-12)
    with pytest.raises(ValueError):
        compress(b, [0, 1, 1])


@pytest.fixture
def fitted(tmp_path):
    rng = np.random.default_rng(200)
    x = rng.normal(size=(120, 6, 9))
    y = rng.normal(size=(120, 3))
    v = rng.normal(size=(50, 6, 9))
    cfg = dict(alphas=[.1, 1.], matrix_ranks=[1, 3], tucker_ranks=[[1, 2, 1], [3, 6, 2]])
    original = x.copy()
    diag = models(x, y, v, rng.normal(size=50), _panel(10), cfg, tmp_path)
    np.testing.assert_array_equal(x, original)
    return x, y, v, diag, tmp_path / 'window_models.npz'


def test_ridge_reference_and_compressed_weights(fitted):
    x, y, v, diag, path = fitted
    scores = predict(v, path)
    flat = x.reshape(len(x), -1)
    mu, sd = flat.mean(0), flat.std(0)
    ref = Ridge(alpha=diag['alpha'] * len(x)).fit((flat - mu) / sd, y[:, 0])
    expected = ref.predict((v.reshape(len(v), -1) - mu) / sd)
    np.testing.assert_allclose(expected, scores['full'], rtol=0, atol=1e-12)
    with np.load(path, allow_pickle=False) as p:
        assert np.linalg.matrix_rank(p['svd']) <= diag['svd_rank']
        for axis, k in enumerate(diag['hosvd_ranks']):
            m = np.moveaxis(p['hosvd'], axis, 0).reshape(p['hosvd'].shape[axis], -1)
            assert np.linalg.matrix_rank(m) <= k
    with pytest.raises(ValueError, match='checkpoint'):
        predict(v.transpose(0, 2, 1), path)


def test_label_free_replay_and_score_tampering(fitted, tmp_path):
    *_, path = fitted
    idx = _panel()
    cols = [f'f{i}' for i in range(9)]
    tail = pd.DataFrame(np.random.default_rng(99).normal(size=(len(idx), 9)), index=idx, columns=cols)
    selected = idx[30:]
    tail[cols[::-1]].to_parquet(tmp_path / 'lag_tail.parquet')
    (tmp_path / 'selection.json').write_text(json.dumps({'features': cols}), encoding='utf-8')
    design = pd.DataFrame({'risk': .02, 'target': np.nan}, index=selected)
    design.index = design.index.set_levels(design.index.levels[0].as_unit('us'), level='date')
    design.to_parquet(tmp_path / 'holdout_design.parquet')
    expected = predict(lag_design(tail, cols, selected, 6), path)
    for name, values in expected.items():
        pd.DataFrame({'score': values, 'vol': .02}, index=selected).to_csv(tmp_path / f'{name}_scores.csv')
    actual = replay(tmp_path, verify=True)
    for name, values in expected.items():
        np.testing.assert_allclose(actual[name], values, atol=1e-12)
    scores = tmp_path / 'hosvd_scores.csv'
    bad = pd.read_csv(scores)
    bad.loc[0, 'score'] += .1
    bad.to_csv(scores, index=False)
    with pytest.raises(AssertionError):
        replay(tmp_path, verify=True)


@pytest.mark.skipif(not os.environ.get('VCSTOCKRANK_LAG_RUN'), reason='External study files optional')
def test_frozen_study():
    scores = replay(Path(os.environ['VCSTOCKRANK_LAG_RUN']), verify=True)
    assert list(scores) == ['full', 'svd', 'hosvd']
    assert not scores.empty
