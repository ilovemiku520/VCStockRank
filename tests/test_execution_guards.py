"""Regression tests for optional eligibility and execution masks."""
import pandas as pd
import numpy as np
import pytest
from types import SimpleNamespace
from portfolio.simulation import guarded_panel
from portfolio.backtest import Backtester

def fixture():
    ds=pd.bdate_range('2026-01-01',periods=6)
    i=pd.MultiIndex.from_product([ds,['x','y']],names=['date','stock'])
    bars=pd.DataFrame({'close':10.,'tradestatus':1,'volume':100.},index=i)
    sig={d:{k:{'score':float((k=='x')==(j==0)),'vol':.2} for k in ['x','y']} for j,d in enumerate(ds)}
    c=SimpleNamespace(TOP_K=1,HOLD_BUFFER=0,MAX_WEIGHT=1.,RISK_AVERSION=.5,
                      TRANSACTION_COST=.001,SLIPPAGE=.0005,REBALANCE_FREQ=1)
    return ds,bars,sig,Backtester(c,verbose=False)

def test_history_is_past_only():
    d,b,_,_=fixture()
    b.loc[(d[0],'x'),'close']=np.nan
    f=guarded_panel(b,2)
    assert not f.loc[(d[2],'x'),'eligible'] and f.loc[(d[2],'y'),'eligible']
    assert f.loc[(d[3],'x'),'eligible']
    pd.testing.assert_frame_equal(f.loc[:d[3]],guarded_panel(b.loc[:d[3]],2))
    with pytest.raises(ValueError):guarded_panel(pd.concat([b,b]),2)

def test_halt_blocks_entry_and_exit():
    ds,b,sig,bt=fixture()
    b.loc[(ds[1],'x'),'tradestatus']=0
    b.loc[(ds[2],'y'),'volume']=0
    b.loc[(ds[3],'y'),'volume']=np.nan
    r=bt.run(sig,guarded_panel(b,0))
    assert [x['date'] for x in r.blocked_rebalances]==list(ds[1:4])
    assert [x['date'] for x in r.trades]==[ds[0],ds[4]]
    assert r.positions[0]['x']==1 and r.positions[1]['y']==1
    assert r.returns.loc[ds[2]]==pytest.approx(0)
    b.loc[(ds[0],'x'),'tradestatus']=0
    assert bt.run(sig,guarded_panel(b,0)).returns.iloc[0]==0

def test_no_flags_and_final_day_are_compatible():
    ds,b,sig,bt=fixture()
    r=bt.run(sig,b[['close']]); b.loc[(ds[-1],'y'),'tradestatus']=0
    alt=bt.run(sig,guarded_panel(b,0))
    pd.testing.assert_series_equal(alt.returns,r.returns)
    assert alt.trades==r.trades and alt.blocked_rebalances==[]
    bad=guarded_panel(b,0);bad['executable']='0'
    with pytest.raises(ValueError):bt.run(sig,bad)

def test_freeze_trades_the_liquid_names_only():
    ds,b,sig,bt=fixture()
    bt.config.HALT_POLICY='freeze'
    # With a blocked entrant the old name may be sold and proceeds stay in cash.
    b.loc[(ds[1],'y'),'tradestatus']=0
    r=bt.run(sig,guarded_panel(b,0))
    assert r.positions[1]=={'date':ds[1]}
    assert r.trades[1]['cash_weight']==pytest.approx(1)
    assert r.positions[2]['y']==pytest.approx(1)
    # With a halted incumbent there is no budget for the replacement.
    b.loc[(ds[1],'y'),'tradestatus']=1
    b.loc[(ds[1],'x'),'tradestatus']=0
    r=bt.run(sig,guarded_panel(b,0))
    assert r.positions[1]['x']==pytest.approx(1)
    assert 'y' not in r.positions[1]
    assert r.trades[1]['turnover']==0
    with pytest.raises(ValueError):bt.run(sig,b[['close']])
    bt.config.HALT_POLICY='invalid'
    with pytest.raises(ValueError):bt.run(sig,guarded_panel(b,0))


def test_freeze_reduces_liquid_orders_after_drift():
    ds,b,sig,bt=fixture()
    bt.config.TOP_K=2
    bt.config.HALT_POLICY='freeze'
    bt.optimizer.max_weight=.5
    b.loc[(ds[1],'x'),'close']=20.
    b.loc[(ds[1],'x'),'tradestatus']=0
    got=bt.run(sig,guarded_panel(b,0)).positions[1]
    assert got['x']==pytest.approx(2/3)
    assert got['y']==pytest.approx(1/3)
    assert got['x']+got['y']==pytest.approx(1)
