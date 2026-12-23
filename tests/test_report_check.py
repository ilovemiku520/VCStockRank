"""Regression checks for the tracked study files and the renderer."""
import json
import shutil

import pytest

from research.report_check import REPORT, check_report


@pytest.fixture
def study(tmp_path):
    return shutil.copytree(REPORT, tmp_path / 'study')


def test_report_rebuild_tolerates_crlf_and_preserves_inputs(study):
    svg = study / 'returns.svg'
    before = svg.read_bytes().replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')
    svg.write_bytes(before)
    check_report(study)
    assert svg.read_bytes() == before


@pytest.mark.parametrize('filename,old,new,reason', [
    ('svd/daily_ic.csv', '2026-09-21', '2026-09-22', 'date sequence'),
    ('metrics.csv', 'svd,', 'pca,', 'model sequence'),
    ('metrics.csv', '0.0773', '0.0973', 'rank IC'),
    ('metrics.csv', '25.64', '25.46', 'drawdown'),
    ('cumulative_pct.csv', '-1.28', '-0.28', 'cumulative return'),
    ('intervals.csv', '0.0678', '0.1178', 'Invalid interval'),
    ('monthly.svg', 'Monthly returns', 'Wrong period', 'Stale monthly.svg'),
    ('rank_buckets.csv', '2026-09-21', '2026-09-22', 'misaligned'),
    ('rank_buckets.csv', '-0.00347563', '-0.00357563', 'rank groups'),
    ('gross_returns.csv', '-0.01134148', '-0.01234148', 'cost replay mismatch'),
    ('utility.csv', '29.72', '29.73', 'Stale utility.csv'),
    ('screening.svg', 'Group 2', 'Group 1', 'Stale screening.svg'),
    ('screening-zh.svg', '基点', '百分点', 'Stale screening-zh.svg'),
    ('relative.svg', 'October', 'February', 'Stale relative.svg'),
    ('screen_net.csv', '0.00388673', '0.00378673', 'screen cost mismatch'),
    ('exclusion.svg', '180 kept', '200 kept', 'Stale exclusion.svg'),
])
def test_report_rejects_drift(study, filename, old, new, reason):
    path = study / filename
    text = path.read_text(encoding='utf-8')
    assert old in text
    path.write_text(text.replace(old, new, 1), encoding='utf-8')
    with pytest.raises(ValueError, match=reason):
        check_report(study)


def test_rank_selection_must_follow_recorded_trials(study):
    path = study / 'selection.json'
    data = json.loads(path.read_text(encoding='utf-8'))
    data['window']['svd_rank'] = 3
    path.write_text(json.dumps(data), encoding='utf-8')
    with pytest.raises(ValueError, match='svd_rank'):
        check_report(study)
