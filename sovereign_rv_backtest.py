"""Part 4B: hypothetical fixed-DV01 sovereign relative-value research.
Run beside 01_sovereign_yields.ipynb: %run sovereign_rv_backtest.py
Software test only: %run sovereign_rv_backtest.py --demo --no-show
No broker positions, executable bonds, futures, FX forwards or actual fills are used.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from bond_data import COUNTRIES, COLORS, EVENTS, REGIMES
from macro_charts import STYLE, INK, MUTED, EVENT_RED, DEFAULT_AUTHOR, export_chart
from correlation_regime_analysis import load_inputs
from macro_factor_event_study import read_series, bis_parser

ROOT = Path(__file__).resolve().parent
PAIRS = [(s, l) for s in COUNTRIES[:3] for l in ['Germany', 'Switzerland']]
CODE = dict(zip(COUNTRIES, ['FR','IT','BE','DE','CH']))
MODELS = ['rates_only', 'local_funded_proxy', 'funded_plus_spot_overlay']
NAV = 1_000_000.0
RISK_PCT = 1.0
DV01 = 100.0             # USD per bp per leg; constant target, not actual bond inventory
DURATION = {c: 8.0 for c in COUNTRIES}  # illustrative, not observed bond duration
ROUND_TRIP_BP = 2.0     # execution cost per leg in bp of USD notional (total round trip)
BORROW_BP = 25.0         # annual short borrow/specialness proxy, not live repo quote
FUNDING_BP = 25.0        # annual long funding markup above local policy rate
RISK_LOOKBACK = 60
RISK_HORIZON = 20


def pair_name(short, long):
    return f'{CODE[short]}-{CODE[long]}'


def local_inputs(levels, demo=False):
    """Read only existing Part 4 caches; never download or substitute market data."""
    dates = levels.index
    if demo:
        rng = np.random.default_rng(44)
        fx = pd.DataFrame({'EUR':1.1*np.exp(np.cumsum(rng.normal(0,.003,len(dates)))),
                           'CHF':1.05*np.exp(np.cumsum(rng.normal(0,.003,len(dates))))}, index=dates)
        policy = pd.DataFrame({'EUR':2.0,'CHF':0.5}, index=dates)
        return fx, policy
    folder = ROOT / 'data' / 'macro_raw'
    def fred(sid):
        raw = (folder / f'{sid}.csv').read_bytes()
        # Part 4 accepts either FRED header convention.
        header = pd.read_csv(folder / f'{sid}.csv', nrows=0).columns
        date_col = 'observation_date' if 'observation_date' in header else 'DATE'
        return read_series(raw, date_col, sid).dropna()
    eur = fred('DEXUSEU')  # USD per EUR
    chf = fred('DEXSZUS')  # CHF per USD; invert for USD per CHF
    if (eur<=0).any() or (chf<=0).any():
        raise ValueError('FX quotes must be positive.')
    fx = pd.DataFrame({'EUR':eur,'CHF':1/chf}).reindex(dates)
    def step(s):
        s=s.dropna().sort_index()
        if s.empty or not s.between(-10,25).all():
            raise ValueError('Missing policy data or incorrect percentage-point units.')
        return s.reindex(s.index.union(dates)).sort_index().ffill().reindex(dates).where((dates>=s.index.min()) & (dates<=s.index.max()))
    policy = pd.DataFrame({'EUR':step(fred('ECBDFR')), 'CHF':step(bis_parser((folder/'SNB.csv').read_bytes()))})
    return fx, policy


def currency(country):
    return 'CHF' if country=='Switzerland' else 'EUR'


def simulate(levels, short, long, dv01=DV01, durations=None, fx=None, policy=None,
             round_trip_bp=ROUND_TRIP_BP, borrow_bp=BORROW_BP, funding_bp=FUNDING_BP):
    """Reusable engine. Data must be in percent units; FX is USD per local currency.
    Fixed USD DV01 and constant synthetic USD notional each interval. All intervals
    span adjacent common quotes (possibly multiple calendar days). Initial and exit
    half-costs booked at respective closes. No automatic stop or reinvestment.
    Local-funded carry is previous yield minus local cash proxy, signed by leg;
    short borrow and long funding markups reduce P&L. Spot overlay is independently
    added on gross principal; not a full financing/forward/settlement simulation.
    """
    durations = DURATION if durations is None else durations
    if short==long or min(dv01,durations[short],durations[long])<=0 or min(round_trip_bp,borrow_bp,funding_bp)<0:
        raise ValueError('Invalid pair, size, duration or costs.')
    y=levels.dropna().sort_index()
    if len(y)<2 or y.index.has_duplicates or not np.isfinite(y.to_numpy()).all():
        raise ValueError('Need at least two valid common yield quotes.')
    if (fx is None)!=(policy is None): raise ValueError('Supply both FX and policy or neither.')
    if fx is not None:
        if not y.index.isin(fx.dropna().index).all() or not y.index.isin(policy.dropna().index).all():
            raise ValueError('Use common FX, policy and yield dates for overlay comparisons.')
        fx=fx.reindex(y.index); policy=policy.reindex(y.index)
        if (fx<=0).any().any() or not np.isfinite(fx.to_numpy()).all() or not np.isfinite(policy.to_numpy()).all():
            raise ValueError('Invalid macro inputs.')
    ns=dv01*10_000/durations[short]; nl=dv01*10_000/durations[long]
    f=pd.DataFrame(index=y.index)
    days=y.index.to_series().diff().dt.days.fillna(0)
    f['calendar_days']=days
    f['short_rates']=dv01*y[short].diff().mul(100).fillna(0)
    f['long_rates']=-dv01*y[long].diff().mul(100).fillna(0)
    f['rates']=f.short_rates+f.long_rates
    f['execution']=0.0
    cost=(ns+nl)*round_trip_bp/10_000
    f.loc[f.index[0],'execution']=-cost/2
    f.loc[f.index[-1],'execution']-=cost/2
    f['carry']=np.nan; f['spot_overlay']=np.nan
    f['rates_only']=f.rates+f.execution
    if fx is not None:
        cs,cl=currency(short),currency(long)
        short_carry=ns*(policy[cs].shift(1)-y[short].shift(1)-borrow_bp/100)/100*days/365
        long_carry=nl*(y[long].shift(1)-policy[cl].shift(1)-funding_bp/100)/100*days/365
        f['carry']=(short_carry+long_carry).fillna(0)
        f['spot_overlay']=(nl*fx[cl].pct_change(fill_method=None)-ns*fx[cs].pct_change(fill_method=None)).fillna(0)
        f['local_funded_proxy']=f.rates_only+f.carry
        f['funded_plus_spot_overlay']=f.local_funded_proxy+f.spot_overlay
    return f, {'short_notional_usd':ns,'long_notional_usd':nl,'gross_usd':ns+nl,
               'net_principal_usd':nl-ns,'net_dv01_usd_per_bp':0.,'dv01_per_leg':dv01,
               'short_duration':durations[short],'long_duration':durations[long]}


def risk_size(changes, short, long, start, budget):
    prior=(changes[short]-changes[long]).loc[changes.index<pd.Timestamp(start)].tail(RISK_LOOKBACK)
    vol=prior.std(ddof=1) if len(prior)==RISK_LOOKBACK else np.nan
    # Illustrative 20-session normal 95% one-sided loss quantile, zero drift, iid.
    size=budget/(1.645*np.sqrt(RISK_HORIZON)*vol) if np.isfinite(vol) and vol>1e-10 else np.nan
    return size, vol


def metrics(f, model, sizing, nav, budget):
    p=f[model]; cum=p.cumsum(); equity=pd.concat([pd.Series([0.]),cum.reset_index(drop=True)],ignore_index=True)
    drawdown=equity-equity.cummax()

    # Duration-adjusted risk metrics using all P&L
    risk_pnl = p.copy()

    # Include entry costs in the first holding interval
    risk_pnl.iloc[1] += risk_pnl.iloc[0]
    risk_pnl = risk_pnl.iloc[1:]

    weeks = risk_pnl.index.to_period("W-FRI")
    w = risk_pnl.groupby(weeks).sum()
    days = f.calendar_days.iloc[1:].groupby(weeks).sum()

    # Actual elapsed time in years
    t = days / 365.25

    assert (t > 0).all()
    assert np.isclose(w.sum(), p.sum())

    annual_drift = w.sum() / t.sum()
    annual_vol = np.nan
    sharpe = np.nan

    if len(w) >= 8:
        annual_vol = np.sqrt(
            (((w - annual_drift * t)**2) / t).sum()
            / (len(w) - 1)
        )

        if annual_vol > 1e-10:
            sharpe = annual_drift / annual_vol

    gross=sizing['gross_usd']; net=cum.iloc[-1]; worst=max(0.,-cum.min())
    return {'start':f.index[0].date().isoformat(),'end':f.index[-1].date().isoformat(),
            'intervals':len(f)-1,'calendar_days':int(f.calendar_days.sum()),'full_weeks_for_risk':int(days.eq(7).sum()),'risk_intervals':len(w),'risk_pnl_usd':float(w.sum()),
            **sizing,'rates_pnl_usd':f.rates.sum(),'short_rates_pnl_usd':f.short_rates.sum(),'long_rates_pnl_usd':f.long_rates.sum(),
            'execution_usd':f.execution.sum(),'carry_usd':f.carry.sum() if model!='rates_only' else 0.,
            'spot_overlay_usd':f.spot_overlay.sum() if model=='funded_plus_spot_overlay' else 0.,
            'net_pnl_usd':net,'return_on_gross_pct':100*net/gross,'return_on_nav_pct':100*net/nav,
            'return_on_budget_pct':100*net/budget,'worst_loss_from_entry_usd':worst,
            'worst_loss_budget_pct':100*worst/budget,'max_drawdown_usd':-drawdown.min(),
            'max_drawdown_budget_pct':-100*drawdown.min()/budget,'budget_breached':worst>=budget,
            'annualized_weekly_pnl_vol_usd':annual_vol,'annualized_weekly_sharpe':sharpe}


def heading(fig,title,subtitle,source):
    fig.text(.075,.97,title,fontsize=19,weight='bold',color=INK,va='top')
    fig.text(.075,.925,subtitle,fontsize=10,color=MUTED,va='top')
    fig.add_artist(plt.Line2D([.075,.97],[.047,.047],transform=fig.transFigure,color='#DCE3E8',lw=.8))
    fig.text(.075,.024,f'Data: {source} | Research and analysis: {DEFAULT_AUTHOR}',fontsize=8,color=MUTED,va='center')


def save(fig,out,name,show):
    export_chart(fig,out/name)
    if show: plt.show()
    plt.close(fig)


def bar_compare(summary,out,source,show):
    regimes=['Tariff uncertainty','Liberation Day shock','Pre-Iran War','Initial Iran War shock','Post-war onset','Pre-acute French stress','Emerging French stress','Acute French stress']
    frame=summary.query("sample == 'yield_calendar' and sizing_method == 'fixed_dv01' and model == 'rates_only'")
    fig,axs=plt.subplots(1,3,figsize=(14,7),sharey=True)
    fig.subplots_adjust(left=.20,right=.97,top=.84,bottom=.12,wspace=.28)
    heading(fig,'Sovereign relative value | performance across regimes','Fixed USD DV01 per leg; yield-change P&L less modeled execution costs | positive = spread widening profit',source)
    for ax,short in zip(axs,COUNTRIES[:3]):
        for i,long in enumerate(['Germany','Switzerland']):
            vals=frame.loc[frame.pair==pair_name(short,long)].set_index('regime').reindex(regimes).net_pnl_usd
            ax.barh(np.arange(len(regimes))+(i-.5)*.35,vals,height=.33,color=COLORS[long],label='Long '+long)
        ax.set_title('Short '+short,weight='bold',color=INK); ax.axvline(0,color=MUTED,lw=.8)
        ax.grid(axis='x',alpha=.2); ax.set_axisbelow(True); ax.set_xlabel('P&L (USD)')
        ax.set_yticks(np.arange(len(regimes)),regimes)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x/1000:.0f}k' if abs(x)>=1000 else f'{x:.0f}'))
    axs[0].invert_yaxis(); handles,labels=axs[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.55,.065),ncol=2,frameon=False)
    save(fig,out,'01_regime_pnl',show)


def path_charts(paths,out,source,show,budget):
    fig,axs=plt.subplots(3,2,figsize=(13,10),sharex=True)
    fig.subplots_adjust(left=.10,right=.97,top=.86,bottom=.12,hspace=.40,wspace=.23)
    heading(fig,'Sovereign relative value | P&L and drawdown','2025 onward; fixed USD DV01, yield-only less costs | dotted = events; dashed = risk-budget reference',source)
    for i,short in enumerate(COUNTRIES[:3]):
        for long in ['Germany','Switzerland']:
            f=paths[(pair_name(short,long),'rates_only')]
            cum=f.rates_only.cumsum(); dd=cum-np.maximum(cum.cummax(),0)
            for ax,s in [(axs[i,0],cum),(axs[i,1],dd)]: ax.plot(s.index,s,lw=1.6,color=COLORS[long],label='Long '+long)
        for j,ax in enumerate(axs[i]):
            ax.set_title('Short '+short+(' | cumulative P&L' if j==0 else ' | drawdown'),loc='left',weight='bold',color=INK,fontsize=11)
            ax.axhline(0,color=MUTED,lw=.7); ax.axhline(-budget,color=EVENT_RED,ls='--',lw=.9)
            ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True); ax.set_ylabel('USD')
            for date in EVENTS:
                d=pd.Timestamp(date)
                if f.index.min()<=d<=f.index.max(): ax.axvline(d,color=EVENT_RED,ls=':',lw=1)
    handles,labels=axs[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.065),ncol=2,frameon=False)
    save(fig,out,'02_pnl_drawdown',show)


def attribution(summary,out,source,show):
    f=summary.query("sample == 'macro_calendar' and sizing_method == 'fixed_dv01' and regime == '2025 onward' and model == 'funded_plus_spot_overlay'").set_index('pair')
    if f.empty:
        for suffix in ('.png','.svg'):
            (out/('03_pnl_attribution'+suffix)).unlink(missing_ok=True)
        return
    cols=['rates_pnl_usd','carry_usd','spot_overlay_usd','execution_usd','net_pnl_usd']
    fig,ax=plt.subplots(figsize=(12,6)); fig.subplots_adjust(left=.11,right=.96,top=.81,bottom=.20)
    heading(fig,'What drove the hypothetical trade P&L?','2025 onward | same joint quote dates | policy-rate carry proxy and independent spot-principal overlay',source)
    colors=['#244D80','#168578','#C58A38','#C94D4D','#103B49']
    for i,(c,lab) in enumerate(zip(cols,['Rates','Carry proxy','FX overlay','Execution','Net'])):
        ax.bar(np.arange(len(f))+(i-2)*.16,f[c],width=.15,color=colors[i],label=lab)
    ax.set_xticks(np.arange(len(f)),f.index); ax.axhline(0,color=MUTED,lw=.8); ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True); ax.set_ylabel('USD')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.12),ncol=5,frameon=False)
    save(fig,out,'03_pnl_attribution',show)


def main(demo=False,show=True,nav=NAV,risk_pct=RISK_PCT,dv01=DV01):
    if not all(np.isfinite([nav,risk_pct,dv01])) or min(nav,risk_pct,dv01)<=0: raise ValueError('Positive NAV, budget and DV01 required.')
    budget=nav*risk_pct/100
    levels,changes=load_inputs(demo)
    common=levels.dropna()
    fx=policy=None; macro=None
    try:
        fx,policy=local_inputs(levels,demo)
        macro=common.loc[common.index.intersection(fx.dropna().index).intersection(policy.dropna().index)]
        if len(macro)<2: raise ValueError('No overlapping macro observations.')
        print('Joint FX/policy/yield quote dates:',len(macro),'of',len(common))
    except (OSError,ValueError,KeyError) as e:
        print('Carry/FX overlay unavailable; rates-only comparison continues:',e)
        macro=None
    out=ROOT/'outputs'/('demo' if demo else 'market')/'part4b'; out.mkdir(parents=True,exist_ok=True)
    source='FICTIONAL SOFTWARE TEST' if demo else 'Investing.com yields; FRED FX/ECB and BIS SNB (overlays only)'
    print('PART 4B — SOVEREIGN RELATIVE VALUE |',source)
    print(f'NAV ${nav:,.0f}; risk budget ${budget:,.0f}; fixed DV01 ${dv01:,.2f}/bp per leg')
    print('Regime positions enter at first common close inside period and exit at last; no boundary return or stop execution.')
    print('Fixed-duration and policy-rate carry proxies; no actual bond returns, repo, margin, FX forwards or convexity.')
    rows=[]; allpaths=[]; paths={}; comparison=[]
    regimes=list(REGIMES)+[('2025 onward','2025-01-01',common.index[-1]),('October French surge onward','2026-10-22',common.index[-1])]
    for sample,cal in [('yield_calendar',common),('macro_calendar',macro)]:
        if cal is None: continue
        for regime,start,end in regimes:
            y=cal.loc[start:end]
            if len(y)<2: continue
            for short,long in PAIRS:
                pair=pair_name(short,long)
                exante,prior_vol=risk_size(changes,short,long,y.index[0],budget)
                for method,size in [('fixed_dv01',dv01),('exante_risk_scaled',exante)]:
                    if not np.isfinite(size): continue
                    # Keep FX/carry comparisons on identical dates and the same DV01.
                    f,sizing=simulate(y,short,long,size,fx=fx if sample=='macro_calendar' else None,policy=policy if sample=='macro_calendar' else None)
                    for model in MODELS if sample=='macro_calendar' else MODELS[:1]:
                        rows.append({'sample':sample,'regime':regime,'pair':pair,'short':short,'long':long,'sizing_method':method,'model':model,'prior_60_spread_vol_bp':prior_vol,**metrics(f,model,sizing,nav,budget)})
                    if method=='fixed_dv01' and regime=='2025 onward':
                        allpaths.append(f.assign(sample=sample,pair=pair).rename_axis('Date').reset_index())
                        if sample=='yield_calendar': paths[(pair,'rates_only')]=f
    summary=pd.DataFrame(rows)
    # Same short, same dates, model and sizing convention. Positive difference favors Switzerland.
    keys=['sample','regime','short','sizing_method','model']
    a=summary[summary.long=='Germany']; b=summary[summary.long=='Switzerland']
    comp=a.merge(b,on=keys,suffixes=('_DE','_CH'),validate='one_to_one')
    for field in ['net_pnl_usd','max_drawdown_usd','annualized_weekly_sharpe','worst_loss_budget_pct']:
        comp[field+'_CH_minus_DE']=comp[field+'_CH']-comp[field+'_DE']
    comp=comp[keys+['start_DE','end_DE','dv01_per_leg_DE','dv01_per_leg_CH']+[f+s for f in ['net_pnl_usd','max_drawdown_usd','annualized_weekly_sharpe','worst_loss_budget_pct'] for s in ['_DE','_CH','_CH_minus_DE']]]
    summary.to_csv(out/'trade_performance.csv',index=False)
    comp.to_csv(out/'switzerland_vs_germany.csv',index=False)
    pd.concat(allpaths,ignore_index=True).to_csv(out/'pnl_paths_2025_onward.csv',index=False)
    pd.DataFrame([{'nav':nav,'risk_budget_pct':risk_pct,'fixed_dv01_per_leg':dv01,'duration_assumption':8.0,'round_trip_notional_bp_per_leg':ROUND_TRIP_BP,'short_borrow_annual_bp':BORROW_BP,'long_funding_markup_annual_bp':FUNDING_BP,'demo':demo}]).to_csv(out/'assumptions.csv',index=False)
    snap=summary.query("sample == 'yield_calendar' and sizing_method == 'fixed_dv01' and model == 'rates_only' and regime in ['2025 onward','Acute French stress']")
    print('\nFixed-DV01 performance (yield-only less execution costs):')
    print(snap[['regime','pair','net_pnl_usd','return_on_nav_pct','return_on_budget_pct','worst_loss_budget_pct','max_drawdown_usd','annualized_weekly_sharpe']].round(2).to_string(index=False))
    print('\nSwiss minus German long-leg comparison, 2025 onward:')
    print(comp.query("regime == '2025 onward' and sizing_method == 'fixed_dv01'")[['sample','short','model','net_pnl_usd_DE','net_pnl_usd_CH','net_pnl_usd_CH_minus_DE','annualized_weekly_sharpe_DE','annualized_weekly_sharpe_CH']].round(2).to_string(index=False))
    print('Risk-scaled size uses prior 60 valid daily spread changes and 20-session normal 95% loss quantile; not a loss cap.')
    print('Sharpe/volatility use all P&L with elapsed-time adjustment; minimum 8 weekly intervals; exploratory estimates.')
    with plt.rc_context(STYLE):
        bar_compare(summary,out,source,show); path_charts(paths,out,source,show,budget); attribution(summary,out,source,show)
    print('\nSaved tables and charts:',out)
    print('Review provider licensing before public redistribution. Hypothetical research only.')
    return summary,comp


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--demo',action='store_true'); p.add_argument('--no-show',action='store_true')
    p.add_argument('--nav',type=float,default=NAV); p.add_argument('--risk-pct',type=float,default=RISK_PCT); p.add_argument('--dv01',type=float,default=DV01)
    a=p.parse_args(); trade_performance,benchmark_comparison=main(a.demo,not a.no_show,a.nav,a.risk_pct,a.dv01)
