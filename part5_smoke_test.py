"""Run from project root with python part5_smoke_test.py [--market]."""
import argparse
import numpy as np
import pandas as pd
from bond_data import COUNTRIES
from correlation_regime_analysis import load_inputs
from sovereign_rv_backtest import local_inputs, MODELS, metrics
from dashboard_analytics import run_pair, stress_pnl, spread_stats


def main(market=False):
    levels, changes=load_inputs(not market)
    common=levels.dropna(); a='2025-01-01'; b=common.index[-1]
    nav=1_000_000; budget=10_000; duration={c:8. for c in COUNTRIES}
    fx, policy=local_inputs(levels,not market)
    joint=common.loc[common.index.intersection(fx.dropna().index).intersection(policy.dropna().index)]
    rows=[]
    for model in MODELS:
        cal=common if model=='rates_only' else joint
        for short in COUNTRIES[:3]:
            pair=[]
            for long in ['Germany','Switzerland']:
                for scaled in [False,True]:
                    r=run_pair(cal,changes,short,long,a,b,nav,budget,100,scaled,duration,2,25,25,model,
                        None if model=='rates_only' else fx,None if model=='rates_only' else policy)
                    m=r['metrics']; p=r['path']; v=r['sizing']['dv01_per_leg']; net=m['net']
                    expected=v*100*((cal.loc[a:b,short].iloc[-1]-cal.loc[a:b,short].iloc[0])-(cal.loc[a:b,long].iloc[-1]-cal.loc[a:b,long].iloc[0]))
                    assert np.isclose(expected,p.rates.sum())
                    assert np.isclose(net,r['weekly'].sum())
                    core=metrics(p,model,r['sizing'],nav,budget)
                    assert np.isclose(m['sharpe'],core['annualized_weekly_sharpe'],equal_nan=True)
                    assert np.isclose(net,p.rates.sum()+p.execution.sum()+(p.carry.sum() if model!='rates_only' else 0)+(p.spot_overlay.sum() if model==MODELS[2] else 0))
                    assert not np.isfinite(m['sharpe']) or np.sign(m['sharpe'])==np.sign(net) or np.isclose(net,0)
                    assert m['drawdown']>=m['worst_loss']-1e-8
                    if not scaled:
                        pair.append(net)
                        rows.append({'short':short,'long':long,'model':model,'net':net,'sharpe':m['sharpe']})
            if model=='rates_only':
                q=cal.loc[a:b]; expected=100*100*((q.Germany.iloc[-1]-q.Germany.iloc[0])-(q.Switzerland.iloc[-1]-q.Switzerland.iloc[0]))
                assert np.isclose(pair[1]-pair[0],expected)
    assert stress_pnl(100,25,-10)==3500
    spread=(common.France-common.Switzerland)*100
    r=spread_stats(spread); prev=spread.iloc[-253:-1]; assert np.isclose(r.z_252.iloc[-1],(spread.iloc[-1]-prev.mean())/prev.std())
    table=pd.DataFrame(rows)
    if market:
        from pathlib import Path
        saved=Path(__file__).resolve().parent/'outputs/market/part4b/trade_performance.csv'
        if saved.exists():
            ref=pd.read_csv(saved).query("regime == '2025 onward' and sample == 'yield_calendar' and sizing_method == 'fixed_dv01' and model == 'rates_only'")
            codes=dict(zip(COUNTRIES,['FR','IT','BE','DE','CH']))
            for row in table.query("model == 'rates_only'").itertuples():
                match=ref.loc[ref.pair==codes[row.short]+'-'+codes[row.long]].iloc[0]
                assert np.isclose(row.net,match.net_pnl_usd,atol=1e-6)
                assert np.isclose(row.sharpe,match.annualized_weekly_sharpe,atol=1e-8)
            print('PASS: all six fixed-DV01 rates-only market results match saved Part 4B P&L and Sharpe.')
    print(table.round(3).to_string(index=False))
    print('PASS: 36 trade configurations; rates, costs, carry/FX, weekly reconciliation, Sharpe sign, drawdowns, benchmark substitution, shock and prior-window z-score.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--market',action='store_true'); args=parser.parse_args(); main(args.market)
