"""Part 4: sovereign macro factors and event studies. Run beside Part 1 notebook.
%run macro_factor_event_study.py
%run macro_factor_event_study.py --demo --no-show  # fictional smoke test only
"""
import argparse
from pathlib import Path
from io import BytesIO
from datetime import datetime, timezone
import hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import requests
import statsmodels.api as sm
from bond_data import COUNTRIES, COLORS, START, END, EVENTS, REGIMES
from macro_charts import STYLE, INK, MUTED, EVENT_RED, DEFAULT_AUTHOR, export_chart
from correlation_regime_analysis import load_inputs

ROOT = Path(__file__).resolve().parent
FRED = {'Brent':'DCOILBRENTEU','US breakeven':'T10YIE','US Treasury':'DGS10',
        'VIX':'VIXCLS','USD per EUR':'DEXUSEU','CHF per USD':'DEXSZUS','ECB':'ECBDFR'}
BIS_URL = 'https://stats.bis.org/api/v1/data/WS_CBPOL/D.CH'
BASE = ['Brent +1%', 'US breakeven +1bp', 'US Treasury +1bp', 'VIX +1pt', 'EUR/CHF +1%']
TARGETS = COUNTRIES + ['FR-DE','IT-DE','BE-DE','FR-CH','IT-CH','BE-CH','DE-CH']
COL = {**COLORS, 'FR-DE':COLORS['France'],'IT-DE':COLORS['Italy'],'BE-DE':COLORS['Belgium'],
       'FR-CH':COLORS['France'],'IT-CH':COLORS['Italy'],'BE-CH':COLORS['Belgium'],'DE-CH':COLORS['Germany']}
REG = [(n,a,b) for n,a,b in REGIMES if n in ['Long-term baseline','Pre-Trump administration','Tariff uncertainty','Post-war onset','Pre-acute French stress','Emerging French stress','Acute French stress','Pre-Iran War','Initial Iran War shock','Liberation Day shock']]


def read_series(raw, date_col, value_col):
    df = pd.read_csv(BytesIO(raw), dtype=str)
    if date_col not in df or value_col not in df:
        raise ValueError(f'Expected {date_col}, {value_col}; found {list(df.columns)}')
    dates = pd.to_datetime(df[date_col], format='%Y-%m-%d', errors='raise')
    vals = pd.to_numeric(df[value_col].replace(['.','','NA','NaN'],np.nan),errors='raise')
    s = pd.Series(vals.to_numpy(dtype=float),index=pd.DatetimeIndex(dates)).sort_index()
    if s.index.has_duplicates or s.index.hasnans or np.isinf(s.to_numpy()).any():
        raise ValueError('Duplicate/invalid dates or infinite macro values.')
    return s


def fetch(name, url, folder, params, parser, refresh, manifest):
    path = folder / (name+'.csv')
    if path.exists() and not refresh:
        raw=path.read_bytes(); status='local cache (or user CSV)'
        s=parser(raw)
    else:
        r=requests.get(url,params=params,timeout=30,headers={'Accept':'text/csv, application/vnd.sdmx.data+csv;version=1.0.0;q=0.9','User-Agent':'SovereignResearch/1.0'})
        r.raise_for_status(); raw=r.content; s=parser(raw)
        path.write_bytes(raw); status='downloaded'
    s=s.dropna()
    if len(s)==0: raise ValueError(f'{name}: no numeric observations')
    manifest.append({'series':name,'source':url,'query':str(params),'status':status,'file':path.name,'sha256':hashlib.sha256(raw).hexdigest(),
                     'first':s.index.min().date(),'last':s.index.max().date(),'n':len(s),'checked_utc':datetime.now(timezone.utc).isoformat()})
    return s


def bis_parser(raw):
    df=pd.read_csv(BytesIO(raw),dtype=str)
    # SDMX CSV uses TIME_PERIOD and OBS_VALUE; also accept explicit manual format.
    if {'Date','SNB'}.issubset(df.columns): return read_series(raw,'Date','SNB')
    if 'REF_AREA' in df and not df['REF_AREA'].str.split(':').str[0].str.strip().eq('CH').all():
        raise ValueError('Expected Swiss BIS series only')
    if 'FREQ' in df and not df['FREQ'].str.split(':').str[0].str.strip().eq('D').all():
        raise ValueError('Expected daily BIS series only')
    return read_series(raw,'TIME_PERIOD','OBS_VALUE')


def macro_inputs(calendar, demo, refresh):
    manifest=[]; issues=[]; series={}
    if demo:
        rng=np.random.default_rng(19); dates=pd.date_range(pd.Timestamp(START)-pd.Timedelta(days=10),END)
        n=len(dates)
        for name,base,scale in [('Brent',70,.02),('US breakeven',2,.02),('US Treasury',3,.04),('VIX',20,.7),('USD per EUR',1.1,.003),('CHF per USD',.95,.003)]:
            values=base+np.cumsum(rng.normal(0,scale,n)) if name not in ['Brent','VIX'] else base*np.exp(np.cumsum(rng.normal(0,scale if name=='Brent' else .025,n)))
            series[name]=pd.Series(values,index=dates).loc[dates.dayofweek<5]
        series['ECB']=pd.Series(np.repeat([-.5,0,1,2,3,2,1],365)[:n] if n<=2555 else np.floor(np.arange(n)/365)*.5-.5,index=dates)
        series['SNB']=pd.Series(np.floor(np.arange(n)/365)*.25-.75,index=dates)
    else:
        folder=ROOT/'data'/'macro_raw'; folder.mkdir(parents=True,exist_ok=True)
        start=(pd.Timestamp(START)-pd.Timedelta(days=10)).date().isoformat()
        for name,sid in FRED.items():
            url='https://fred.stlouisfed.org/graph/fredgraph.csv'
            print('Loading',name,flush=True)
            def parser(raw, sid=sid):
                df=pd.read_csv(BytesIO(raw),nrows=0)
                d='observation_date' if 'observation_date' in df.columns else 'DATE'
                return read_series(raw,d,sid)
            try:
                series[name]=fetch(sid,url,folder,{'id':sid,'cosd':start,'coed':END},parser,refresh,manifest)
            except Exception as e:
                issues.append(f'{name}: {e}. Download https://fred.stlouisfed.org/series/{sid} CSV to {folder/sid}.csv and rerun.')
        print('Loading SNB policy rate',flush=True)
        try:
            series['SNB']=fetch('SNB',BIS_URL,folder,{'startPeriod':start,'endPeriod':END,'format':'csv'},bis_parser,refresh,manifest)
        except Exception as e:
            issues.append(f'SNB: {e}. Export daily D.CH from BIS or save Date,SNB (percent) as {folder/"SNB.csv"}.')
    missing=[k for k in FRED if k!='ECB' and k not in series]
    if missing: raise RuntimeError('Required market factors missing: '+', '.join(missing)+'\n'+'\n'.join(issues))
    raw=pd.DataFrame(series).sort_index()
    # Market data are NOT filled. Compute changes on original weekday grid before joining.
    x=raw.reindex(calendar)
    for col in ['Brent','VIX','USD per EUR','CHF per USD']:
        if (x[col].dropna()<=0).any(): raise ValueError(f'{col} must be positive.')
    fx=x['USD per EUR']*x['CHF per USD']
    factors=pd.DataFrame({BASE[0]:np.log(x['Brent']).diff()*100,BASE[1]:x['US breakeven'].diff()*100,
                          BASE[2]:x['US Treasury'].diff()*100,BASE[3]:x['VIX'].diff(),BASE[4]:np.log(fx).diff()*100},index=calendar)
    policy=pd.DataFrame(index=calendar)
    for name in ['ECB','SNB']:
        if name not in series: continue
        s=series[name].dropna().sort_index()
        if not s.between(-10,25).all(): raise ValueError(f'{name}: policy units should be percentage points.')
        # Effective policy rates are step functions; hold only within source coverage.
        daily=s.reindex(s.index.union(calendar)).sort_index().ffill().reindex(calendar)
        daily=daily.where((calendar>=s.index.min())&(calendar<=s.index.max()))
        policy[name]=daily
        factors[name+' +1bp']=daily.diff()*100
    for name in BASE:
        if factors[name].count()<.65*len(calendar): raise ValueError(f'{name}: insufficient coverage. Check source CSV.')
    for name in factors:
        last=factors[name].last_valid_index()
        if last is None or last < calendar[-1]-pd.Timedelta(days=10): issues.append(f'{name}: stale or incomplete near sample end (last valid {last}).')
    return factors,policy,pd.DataFrame(manifest),issues


def targets(changes):
    y=changes.copy()
    for a,short in [('France','FR'),('Italy','IT'),('Belgium','BE'),('Germany','DE')]:
        for b,s in [('Germany','DE'),('Switzerland','CH')]:
            if a!=b: y[f'{short}-{s}']=changes[a]-changes[b]
    return y[TARGETS]


def fit(frame, outcome, cols, minimum=80, sparse=False):
    s=frame[[outcome]+cols].dropna()
    if len(s)<max(minimum,5*len(cols)) or (s[cols].std()<1e-10).any(): return None,s
    if sparse and any((s[c].abs()>1e-10).sum()<5 for c in cols if c.endswith('policy') or c.startswith(('ECB','SNB'))): return None,s
    X=sm.add_constant(s[cols],has_constant='add')
    if np.linalg.matrix_rank(X.to_numpy())<X.shape[1]: return None,s
    return sm.OLS(s[outcome],X).fit(cov_type='HAC',cov_kwds={'maxlags':5}),s


def models(y,f):
    rows=[]; summaries=[]
    full=y.join(f)
    specifications={'Market':BASE,'Lagged market':BASE,'Market + policy':BASE+['ECB +1bp','SNB +1bp']}
    for spec,cols in specifications.items():
        if not set(cols)<=set(f.columns): continue
        frame=y.join(f)  # calendar lag handled below
        if spec=='Lagged market': frame=y.join(f.shift(1))
        for name,a,b in REG:
            for target in TARGETS:
                m,s=fit(frame.loc[a:b],target,cols,80 if spec=='Market + policy' else 30,spec=='Market + policy')
                rec={'model':spec,'regime':name,'target':target,'n':len(s),'status':'ok' if m is not None else 'insufficient sample/variation',
                     'small_sample':len(s)<80,'r2':m.rsquared if m is not None else np.nan,'adj_r2':m.rsquared_adj if m is not None else np.nan,
                     'first':s.index.min(),'last':s.index.max(),'ecb_change_days':int((s['ECB +1bp'].abs()>0).sum()) if 'ECB +1bp' in s else np.nan,'snb_change_days':int((s['SNB +1bp'].abs()>0).sum()) if 'SNB +1bp' in s else np.nan}
                summaries.append(rec)
                if m is None: continue
                ci=m.conf_int()
                for c in cols:
                    rows.append({**rec,'factor':c,'beta':m.params[c],'lo95':ci.loc[c,0],'hi95':ci.loc[c,1],'p_hac':m.pvalues[c]})
    return pd.DataFrame(rows),pd.DataFrame(summaries)


def rolling(y,f):
    rows=[]; frame=y.join(f)
    for target in COUNTRIES+['FR-DE','FR-CH']:
        s=frame[[target]+BASE].dropna()
        for i in range(89,len(s)):
            sub=s.iloc[i-89:i+1]; X=np.column_stack([np.ones(len(sub)),sub[BASE].to_numpy()]); v=sub[target].to_numpy()
            if np.linalg.matrix_rank(X)<X.shape[1]: continue
            beta=np.linalg.lstsq(X,v,rcond=None)[0]; residual=v-X@beta; denom=((v-v.mean())**2).sum()
            rows.append({'date':sub.index[-1],'target':target,'n':90,'r2':1-(residual**2).sum()/denom if denom>0 else np.nan,**dict(zip(BASE,beta[1:]))})
    return pd.DataFrame(rows)


def french(y,f):
    rows=[]; full=y.join(f)
    for name,a,b in REG:
        for t in ['IT-DE','BE-DE','IT-CH','BE-CH']:
            # Same dates for nested models; avoid including target itself as a regressor.
            cols=BASE+['FR-DE']; frame=full.loc[a:b,[t]+cols].dropna()
            m,s=fit(frame,t,cols,30); base,_=fit(frame,t,BASE,30)
            if m is not None and base is not None:
                ci=m.conf_int().loc['FR-DE']; rows.append({'regime':name,'target':t,'n':len(s),'small_sample':len(s)<80,'beta_FR_DE':m.params['FR-DE'],'lo95':ci.iloc[0],'hi95':ci.iloc[1],'r2_market':base.rsquared,'r2_plus_fr':m.rsquared,'incremental_r2':m.rsquared-base.rsquared})
    return pd.DataFrame(rows)


def event_studies(levels,policy):
    # Equal common quote dates, baseline last common date strictly before event.
    common=levels.dropna(); events=[(pd.Timestamp(d),label,'project milestone') for d,label in EVENTS.items()]
    for c in policy:
        for d,v in policy[c].diff().dropna().items():
            if abs(v)>1e-10: events.append((d,f'{c} observed effective rate change ({v*100:+.0f} bp)','effective rate observation'))
    rows=[]; paths=[]
    for date,label,kind in sorted(events):
        cutoff=date+pd.Timedelta(days=1) if kind=='project milestone' and date in [pd.Timestamp('2025-04-02'),pd.Timestamp('2025-04-09')] else date
        before=common.loc[common.index<cutoff]; after=common.loc[common.index>=cutoff]
        if before.empty or after.empty: continue
        anchor=before.iloc[-1]; path=(after.head(10)-anchor)*100
        for c in TARGETS[5:]:
            a,b=c.split('-'); lookup=dict(zip(['FR','IT','BE','DE','CH'],COUNTRIES)); path[c]=path[lookup[a]]-path[lookup[b]]
        for target in TARGETS:
            for h in (1,3,5,10):
                rows.append({'event_date':date,'event':label,'kind':kind,'cutoff':cutoff,'baseline':anchor.name,'first_quote':after.index[0],'target':target,'horizon':h,'n_available':min(len(after),h),'change_bp':path[target].iloc[h-1] if len(path)>=h else np.nan})
            for i,v in enumerate(path[target],1): paths.append({'event_date':date,'event':label,'kind':kind,'target':target,'session':i,'change_bp':v})
    return pd.DataFrame(rows),pd.DataFrame(paths)


def heading(fig,title,subtitle,source):
    fig.text(.08,.97,title,fontsize=19,weight='bold',color=INK,va='top')
    fig.text(.08,.92,subtitle,fontsize=10,color=MUTED,va='top')
    fig.text(.08,.025,f'Data: {source} | Research and analysis: {DEFAULT_AUTHOR}',fontsize=8,color=MUTED)


def save(fig,out,name,show):
    export_chart(fig,out/name)
    if show: plt.show()
    plt.close(fig)


def bars(ax,labels,vals,colors,err=None):
    pos=np.arange(len(labels)); ax.barh(pos,vals,color=colors,xerr=err,capsize=3 if err is not None else 0)
    ax.set_yticks(pos,labels); ax.invert_yaxis(); ax.axvline(0,color=MUTED,lw=.8); ax.grid(axis='x',alpha=.25); ax.set_axisbelow(True)


def charts(coef,summary,roll,fr,ev,paths,policy,out,source,show):
    sel=coef[(coef.model=='Market')&(coef.regime=='Long-term baseline')]
    fig,axs=plt.subplots(3,2,figsize=(12,11)); fig.subplots_adjust(left=.17,right=.97,top=.84,bottom=.09,hspace=.65,wspace=.55)
    heading(fig,'Sovereign yields | macro factor sensitivities','Full sample OLS | bp yield change per stated factor shock | 95% HAC intervals (exploratory)',source)
    for ax,factor in zip(axs.flat,BASE):
        s=sel[sel.factor==factor].set_index('target').reindex(COUNTRIES).dropna(subset=['beta'])
        if len(s): bars(ax,s.index,s.beta,[COL[c] for c in s.index],np.maximum(0,np.array([s.beta-s.lo95,s.hi95-s.beta])))
        ax.set_title(factor,loc='left',weight='bold'); ax.set_xlabel('Yield response (bp)')
    axs.flat[-1].axis('off'); save(fig,out,'01_macro_factor_betas',show)
    fig,axs=plt.subplots(1,2,figsize=(12,5.9)); fig.subplots_adjust(left=.15,right=.97,top=.81,bottom=.15,wspace=.55)
    heading(fig,'How much do macro factors explain?','Full sample in-sample R² | contemporaneous versus lagged weekday factors',source)
    for ax,ts in zip(axs,[COUNTRIES,['FR-DE','IT-DE','BE-DE','FR-CH','IT-CH','BE-CH','DE-CH']]):
        p=summary[(summary.regime=='Long-term baseline')&summary.model.isin(['Market','Lagged market'])].pivot(index='target',columns='model',values='r2').reindex(ts)
        p=p.reindex(columns=['Market','Lagged market']); p.plot.barh(ax=ax,color=['#244D80','#168578'],width=.75); ax.invert_yaxis(); ax.set_xlim(0,1); ax.set_ylabel(''); ax.set_xlabel('R²'); ax.legend(fontsize=8)
    save(fig,out,'02_model_r_squared',show)
    fig,axs=plt.subplots(2,1,figsize=(12,8)); fig.subplots_adjust(left=.09,right=.96,top=.83,bottom=.12,hspace=.45)
    heading(fig,'Rolling macro sensitivity | 90 matched observations','Same-date OLS; red dotted lines are project event milestones, not causal breaks',source)
    for ax,factor in zip(axs,[BASE[0],BASE[2]]):
        for c in ['France','Germany','Switzerland']:
            s=roll[roll.target==c].set_index('date').loc['2025-01-01':]; ax.plot(s.index,s[factor],label=c,color=COL[c])
        for d in EVENTS: ax.axvline(pd.Timestamp(d),ls=':',color=EVENT_RED,lw=1)
        ax.axhline(0,color=MUTED,lw=.8); ax.set_title(factor,loc='left',weight='bold'); ax.set_ylabel('Yield beta (bp)'); ax.legend(loc='best',fontsize=9)
        loc=mdates.AutoDateLocator(); ax.xaxis.set_major_locator(loc); ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    save(fig,out,'03_rolling_macro_betas',show)
    fig,axs=plt.subplots(1,2,figsize=(12,6)); fig.subplots_adjust(left=.22,right=.97,top=.79,bottom=.16,wspace=.65)
    heading(fig,'French stress | incremental explanatory power','Nested same-sample models | * n < 80 | shared benchmark and simultaneity limit interpretation',source)
    for ax,t in zip(axs,['IT-DE','BE-DE']):
        s=fr[fr.target==t]; bars(ax,[n+(' *' if small else '') for n,small in zip(s.regime,s.small_sample)],s.incremental_r2,['#168578']*len(s)); ax.set_title(t,loc='left',weight='bold'); ax.set_xlim(0,1); ax.set_xlabel('Incremental R²')
    save(fig,out,'04_french_stress_association',show)
    for suffix,ts in [('yields',COUNTRIES),('spreads',['FR-DE','IT-DE','BE-DE','FR-CH','IT-CH','BE-CH','DE-CH'])]:
        s=ev[(ev.kind=='project milestone')&(ev.horizon==5)&ev.target.isin(ts)]
        fig,axs=plt.subplots(3,2,figsize=(12,11)); fig.subplots_adjust(left=.17,right=.97,top=.84,bottom=.09,hspace=.65,wspace=.55)
        heading(fig,'Event study | '+suffix,'Five common quote sessions from baseline | tariff dates start next day; windows may overlap',source)
        for ax,(event,g) in zip(axs.flat,s.groupby('event_date',sort=True)):
            g=g.set_index('target').reindex(ts).dropna(subset=['change_bp']); bars(ax,g.index,g.change_bp,[COL[c] for c in g.index]); ax.set_title(f'{event:%Y-%m-%d} | {g.event.iloc[0] if len(g) else "Incomplete"}',loc='left',fontsize=10,weight='bold'); ax.set_xlabel('Change (bp)')
        for ax in list(axs.flat)[s.event_date.nunique():]: ax.axis('off')
        save(fig,out,'05_event_'+suffix,show)
    if len(policy.columns):
        fig,ax=plt.subplots(figsize=(12,5.8)); fig.subplots_adjust(left=.09,right=.97,top=.8,bottom=.15)
        heading(fig,'ECB and SNB | actual policy rates','Effective rates, not policy surprises or market-implied expectations',source)
        for c in policy: ax.step(policy.index,policy[c],where='post',label=c,color='#75569B' if c=='ECB' else '#103B49')
        ax.set_ylabel('Policy rate (%)'); ax.legend(); save(fig,out,'06_policy_rates',show)
    fig,axs=plt.subplots(2,2,figsize=(12,9)); fig.subplots_adjust(left=.16,right=.97,top=.82,bottom=.13,hspace=.65,wspace=.6)
    heading(fig,'Macro sensitivities | before and after French stress','Same-date models | * fewer than 80 matched observations | missing estimates omitted',source)
    regime_names=['Pre-acute French stress','Emerging French stress','Acute French stress']
    for ax,factor in zip(axs.flat,[BASE[0],BASE[1],BASE[2],BASE[4]]):
        q=coef[(coef.model=='Market')&(coef.factor==factor)&coef.regime.isin(regime_names)&coef.target.isin(['France','Germany','Switzerland'])]
        for j,c in enumerate(['France','Germany','Switzerland']):
            g=q[q.target==c].set_index('regime').reindex(regime_names)
            ax.barh(np.arange(3)+(j-1)*.23,g.beta,height=.22,color=COL[c],label=c)
        labels=[]
        for n in regime_names:
            g=q[q.regime==n]; labels.append(n+(' (n/a)' if g.empty else ' *' if g.n.min()<80 else ''))
        ax.set_yticks(np.arange(3),labels); ax.invert_yaxis(); ax.axvline(0,color=MUTED,lw=.8); ax.set_title(factor,loc='left',weight='bold'); ax.set_xlabel('Yield response (bp)')
    handles,labels=axs.flat[0].get_legend_handles_labels(); fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.065),ncol=3)
    save(fig,out,'08_regime_betas',show)
    # One chart per event (less clutter), baseline 0, actual common quote horizons.
    p=paths[(paths.kind=='project milestone')&paths.target.isin(['FR-DE','IT-DE','BE-DE'])]
    fig,axs=plt.subplots(3,2,figsize=(12,10)); fig.subplots_adjust(left=.09,right=.97,top=.84,bottom=.09,hspace=.55,wspace=.28)
    heading(fig,'Sovereign stress | event paths vs Germany','Cumulative yield spread change from pre-event close | no causal attribution',source)
    for ax,(date,g) in zip(axs.flat,p.groupby('event_date',sort=True)):
        for t,h in g.groupby('target'):
            ax.plot([0]+h.session.tolist(),[0]+h.change_bp.tolist(),label=t,color=COL[t],marker='o',ms=3)
        ax.axhline(0,color=MUTED,lw=.8); ax.set_title(f'{date:%Y-%m-%d} | {g.event.iloc[0]}',loc='left',fontsize=10,weight='bold'); ax.set_xlabel('Common quote sessions'); ax.set_ylabel('Change (bp)'); ax.legend(fontsize=8)
    for ax in list(axs.flat)[p.event_date.nunique():]: ax.axis('off')
    save(fig,out,'07_event_paths',show)


def main(demo=False,refresh=False,show=True):
    levels,changes=load_inputs(demo)
    f,policy,manifest,issues=macro_inputs(levels.index,demo,refresh)
    y=targets(changes); coef,summary=models(y,f); roll=rolling(y,f); fr=french(y,f); ev,paths=event_studies(levels,policy)
    if coef.empty or roll.empty or fr.empty: raise ValueError('Insufficient joint macro data for main analysis.')
    source='SIMULATED ONLY — fictional data' if demo else 'Investing.com; FRED (EIA, Fed, CBOE, ECB)'+('; BIS' if 'SNB' in policy else '')
    out=ROOT/'outputs'/('demo' if demo else 'market')/'part4'; out.mkdir(parents=True,exist_ok=True)
    coverage=pd.DataFrame({'valid_changes':f.count(),'first':f.apply(lambda s:s.first_valid_index()),'last':f.apply(lambda s:s.last_valid_index())})
    for name,df in [('macro_source_manifest',manifest),('factor_coverage',coverage.reset_index(names='factor')),('regression_coefficients',coef),('regression_summary',summary),('rolling_betas',roll),('french_stress_models',fr),('event_changes',ev),('event_paths',paths)]: df.to_csv(out/(name+'.csv'),index=False)
    print('\nPART 4 — MACRO FACTOR AND EVENT STUDY\n'+source)
    for issue in issues: print('REVIEW:',issue)
    print('\nFactor coverage:\n',coverage.to_string())
    print('\nFull-sample market betas (bp per factor unit):\n',coef[(coef.model=='Market')&(coef.regime=='Long-term baseline')].pivot(index='target',columns='factor',values='beta').reindex(TARGETS).round(3).to_string())
    print('\nModel fit (R², same-date market factors):\n',summary[summary.model=='Market'].pivot(index='regime',columns='target',values='r2')[COUNTRIES].round(3).to_string())
    print('\n* Regressions with fewer than 80 matched observations are exploratory; fewer than 30 omitted.\nFrench stress models:\n',fr[['regime','target','n','beta_FR_DE','incremental_r2']].round(3).to_string(index=False))
    print('\nFive-session project event spread changes (bp):\n',ev[(ev.kind=='project milestone')&(ev.horizon==5)&ev.target.isin(TARGETS[5:])].pivot(index='event',columns='target',values='change_bp').round(1).to_string())
    charts(coef,summary,roll,fr,ev,paths,policy,out,source,show)
    print('\nSaved charts and CSVs:',out.resolve()); print('Descriptive only. Same-date observations may have different close times; no causal, predictive or P&L claims. Review source licensing.')
    return coef,summary,fr,ev

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--demo',action='store_true'); parser.add_argument('--refresh',action='store_true'); parser.add_argument('--no-show',action='store_true'); a=parser.parse_args()
    with plt.rc_context(STYLE): coefficients,regression_summary,french_models,event_results=main(a.demo,a.refresh,not a.no_show)
