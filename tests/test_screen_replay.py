"""Small checks for the ranking screen, including ties, drift and the final mark."""
import pandas as pd
import pytest

from research.screen_replay import rank_groups, replay


def panel(values):
    return pd.DataFrame(values, index=pd.date_range('2026-01-01', periods=len(values)),
                        columns=list('bacde'), dtype=float)


def test_buckets_tie_breaks_and_next_session():
    scores = panel([[1, 1, 0, -1, -2], [1, 1, 1, 1, 1]])
    closes = panel([[10] * 5, [11, 12, 13, 14, 15]])
    groups = rank_groups(scores, closes)
    assert list(groups.signal_date) == [scores.index[0]]
    assert list(groups.return_date) == [scores.index[1]]
    assert groups.iloc[0, 2:].astype(float).tolist() == pytest.approx([.2, .1, .3, .4, .5])
    with pytest.raises(ValueError, match='multiple'):
        rank_groups(scores.iloc[:, :4], closes.iloc[:, :4])


def test_replay_enters_once_then_restores_equal_weights_after_drift():
    scores = panel([[1, 1, 0, -1, -2]] * 3)
    closes = panel([[10] * 5, [10, 30, 1, 2, 3], [10, 30, 1, 2, 3]])
    result = replay(scores, closes, 2)
    assert result.turnover.tolist() == pytest.approx([1, .5])
    assert result.net_return.tolist() == pytest.approx([.997, -.00075])
    assert result.return_date.tolist() == list(scores.index[1:])
    with pytest.raises(ValueError, match='aligned'):
        replay(scores, closes.iloc[::-1], 2)
    closes.iloc[1, 0] = 0
    with pytest.raises(ValueError, match='positive'):
        replay(scores, closes, 2)
