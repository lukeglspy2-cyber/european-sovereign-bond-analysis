"""Part 5 helpers. Keep alongside Parts 1–4B. No network or writes."""
import numpy as np
import pandas as pd
from sovereign_rv_backtest import simulate, risk_size, metrics
from rolling_correlations_spreads import spread_stats


def performance(path, model, sizing, nav, budget):
    p = path[model].astype(float)
    if p.empty or not np.isfinite(p).all() or nav <= 0 or budget <= 0:
        raise ValueError('Invalid P&L or capital inputs.')
    cum = p.cumsum()
    dd = cum - cum.cummax().clip(lower=0)
    # Use the same elapsed-time risk estimator as Part 4B.
    core = metrics(path, model, sizing, nav, budget)
    risk_pnl = p.iloc[1:].copy()
    risk_pnl.iloc[0] += p.iloc[0]
    weekly = risk_pnl.groupby(risk_pnl.index.to_period('W-FRI')).sum()
    net = float(cum.iloc[-1])
    assert np.isclose(weekly.sum(), net)
    return dict(net=net, nav_pct=core['return_on_nav_pct'],
                budget_pct=core['return_on_budget_pct'],
                gross_pct=core['return_on_gross_pct'],
                drawdown=core['max_drawdown_usd'],
                worst_loss=core['worst_loss_from_entry_usd'],
                sharpe=core['annualized_weekly_sharpe'],
                weeks=core['risk_intervals']), cum, dd, weekly


def run_pair(common, changes, short, long, start, end, nav, budget, fixed_dv01,
             scaled, durations, cost, borrow, funding, model, fx=None, policy=None):
    y = common.loc[start:end].dropna()
    if len(y)<2: raise ValueError('Select a period containing at least two common quotes.')
    exante, vol = risk_size(changes,short,long,y.index[0],budget)
    size = exante if scaled else fixed_dv01
    if not np.isfinite(size) or size<=0:
        raise ValueError('Risk sizing requires 60 prior aligned changes with positive volatility.')
    path, sizing = simulate(y,short,long,size,durations,fx=fx,policy=policy,
                             round_trip_bp=cost,borrow_bp=borrow,funding_bp=funding)
    met,cum,dd,weekly = performance(path,model,sizing,nav,budget)
    return dict(path=path,sizing=sizing,metrics=met,cum=cum,dd=dd,weekly=weekly,prior_vol=vol)


def stress_pnl(dv01, short_bp, long_bp):
    return dv01*(short_bp-long_bp)
