"""Offline execution replay and downloader contract tests. No network access."""
import json
from types import SimpleNamespace

import pandas as pd
import pytest

import data.execution as feed
from guarded_replay import replay, parse


def fixture(tmp_path):
    ds = ['2026-07-06','2026-07-07','2026-07-08','2026-07-09']
    stock = 'sz.000008'
    payload = dict(code=stock, start=ds[0],end=ds[-1],adjustflag='2',
        rows=[[d,10,10,10,10,('' if i == 1 else '10'),0,0,0,('0' if i == 1 else '1'),'0']
              for i,d in enumerate(ds)])
    (tmp_path/f'{stock}.json').write_text(json.dumps(payload))
    scores = tmp_path/'scores.csv'
    pd.DataFrame(dict(date=ds[1:],stock=stock,score=1.,vol=.2)).to_csv(scores,index=False)
    settings = tmp_path/'settings.json'
    settings.write_text(json.dumps(dict(LABEL_HORIZON=1,PORTFOLIO_SETTINGS={'TOP_K':1,'MAX_WEIGHT':1.})))
    args = parse(['--scores',str(scores),'--settings',str(settings),'--history-start',ds[0],
                  '--out',str(tmp_path/'result'),'--raw',str(tmp_path),'--min-prior','1'])
    return args, payload


def test_offline_replay_and_masks(tmp_path, monkeypatch):
    args, payload = fixture(tmp_path)
    monkeypatch.setattr(feed,'fetch',lambda *_: pytest.fail('Unexpected network access'))
    stats = replay(args)
    masks = pd.read_csv(args.out/'scored_masks.csv')
    assert masks.eligible.tolist() == [True, True, True]
    assert masks.executable.tolist() == [False, True, True]
    assert stats['blocked_rebalances'] == 1
    assert pd.read_csv(args.out/'blocked.csv').stock.tolist() == [payload['code']]
    assert pd.read_csv(args.out/'backtest_returns.csv')['return'].iloc[0] == 0
    with pytest.raises(FileExistsError):
        replay(args)


@pytest.mark.parametrize('case',['status','volume','tail','duplicate','schema','price','ticker'])
def test_invalid_data_rejected_before_output(tmp_path, case):
    args, payload = fixture(tmp_path)
    row = payload['rows'][2]
    if case == 'status': row[9] = ''
    if case == 'volume': row[5] = ''
    if case == 'tail': payload['rows'].pop()
    if case == 'duplicate': payload['rows'].append(payload['rows'][-1])
    if case == 'schema': del row[9:]
    if case == 'price': row[4] = 'nan'
    if case == 'ticker': payload['code'] = 'sz.000009'
    (tmp_path/'sz.000008.json').write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        replay(args)
    assert not args.out.exists()


def test_missing_day_does_not_shorten_calendar(tmp_path):
    args, _ = fixture(tmp_path)
    df = pd.read_csv(args.scores)
    df.drop(index=1).to_csv(args.scores,index=False)
    with pytest.raises(ValueError,match='calendar'):
        replay(args)


def test_new_cache_never_reuses_legacy_file(tmp_path,monkeypatch):
    args,payload = fixture(tmp_path)
    old = tmp_path/'sz.000008_2026-07-06_2026-07-09_qfq.json'
    old.write_text('{"rows":[]}')
    calls = []
    def fake_fetch(*values):
        calls.append(values)
        return {**payload,'fields':feed.FIELDS, 'schema':feed.SCHEMA}
    monkeypatch.setattr(feed,'fetch',fake_fetch)
    args.download_cache, args.raw = tmp_path, None
    replay(args)
    args.out = tmp_path/'second'
    replay(args)
    assert calls == [('sz.000008','2026-07-06','2026-07-09')]
    assert old.read_text() == '{"rows":[]}'


@pytest.mark.parametrize('late_error',[False,True])
def test_partial_page_cannot_be_cached(tmp_path, monkeypatch, late_error):
    import baostock as bs
    args,payload = fixture(tmp_path)
    class Partial:
        fields=feed.FIELDS.split(',')
        error_code='0'
        def next(self):
            if not getattr(self,'seen',False):
                self.seen=True
                return True
            if late_error: self.error_code='failure'
            return False
        def get_row_data(self):
            return payload['rows'][0]
    monkeypatch.setattr(bs,'login',lambda:SimpleNamespace(error_code='0'))
    monkeypatch.setattr(bs,'logout',lambda:None)
    monkeypatch.setattr(bs,'query_history_k_data_plus',lambda **kw:Partial())
    monkeypatch.setattr(feed.time,'sleep',lambda *_:None)
    args.raw=None
    args.download_cache=tmp_path/'cache'
    with pytest.raises(RuntimeError,match='pagination|missing last'):
        replay(args)
    assert not args.download_cache.exists()
    assert not args.out.exists()
