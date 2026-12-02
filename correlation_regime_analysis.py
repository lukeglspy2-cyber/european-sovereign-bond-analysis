"""Part 2 — European sovereign yield correlations and regime analysis.
Run from the Part 1 folder: %run correlation_regime_analysis.py
Optional software test: %run correlation_regime_analysis.py --demo
No downloads, imputation, or silent substitution of market data.
"""
import argparse
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from bond_data import COUNTRIES, COLORS, START, END, REGIMES, audit, demo_market
from macro_charts import STYLE, INK, MUTED, EVENT_RED, DEFAULT_AUTHOR, export_chart

ROOT = Path(__file__).resolve().parent
MIN_N = 15  # Retains 17-observation April 2025 sample; small samples are flagged.
PAIRS = list(combinations(COUNTRIES, 2))
SHORT = dict(zip(COUNTRIES, ['FR','IT','BE','DE','CH']))
NAMES = [x[0] for x in REGIMES]
FOCUS = [('France','Germany'), ('Italy','Germany'), ('Belgium','Germany'),
         ('France','Switzerland'), ('Italy','Switzerland'), ('Belgium','Switzerland'),
         ('Germany','Switzerland'), ('France','Italy'), ('France','Belgium')]
EVENTS = [('Liberation Day','2025-04-03'), ('Iran War onset','2026-03-02'),
          ('French stress milestone','2026-09-18'), ('French spread surge','2026-10-22')]
COMPARISONS = [('Pre-Trump administration','Liberation Day shock','Tariff shock'),
               ('Pre-Iran War','Initial Iran War shock','Initial war shock'),
               ('Pre-acute French stress','Acute French stress','French stress escalation')]
CMAP = LinearSegmentedColormap.from_list('macro_corr',[EVENT_RED,'#FFFFFF','#244D80'])
CMAP.set_bad('#E5E9ED')


def read_frame(path):
    frame = pd.read_csv(path, index_col=0, parse_dates=True)
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.hasnans or frame.index.has_duplicates:
        raise ValueError(f'{path.name}: invalid or duplicate dates.')
    if set(frame.columns) != set(COUNTRIES):
        raise ValueError(f'{path.name}: expected {COUNTRIES}.')
    frame = frame[COUNTRIES].sort_index().apply(pd.to_numeric, errors='raise')
    if np.isinf(frame.to_numpy()).any():
        raise ValueError(f'{path.name}: infinite values.')
    return frame


def load_inputs(demo=False):
    if demo:
        raw, records, _, _ = demo_market()
        levels, _, changes, _, _, _, blockers, _ = audit(raw, records, demo=True)
        if blockers: raise ValueError(blockers)
    else:
        path = ROOT / 'data' / 'processed' / 'market'
        try:
            levels = read_frame(path / 'yields_pct.csv')
            changes = read_frame(path / 'daily_yield_changes_bp.csv')
        except FileNotFoundError as e:
            raise FileNotFoundError('Run all cells in Part 1 in market mode first. Place this script beside 01_sovereign_yields.ipynb, not in a separate folder.') from e
    calendar = pd.bdate_range(START, END)
    if not levels.index.equals(calendar):
        raise ValueError('Unexpected Part 1 weekday calendar. Re-run Part 1.')
    expected = levels.diff().mul(100).dropna()
    if not expected.index.equals(changes.index) or not np.allclose(expected.to_numpy(), changes.to_numpy(), atol=1e-8, rtol=0):
        raise ValueError('Saved daily changes do not reconcile to yield levels. Re-run Part 1.')
    if len(changes) < .70*len(calendar) or len(levels.dropna()) < .80*len(calendar):
        raise ValueError('Insufficient common data coverage.')
    return levels, changes


def corr(frame, method='pearson'):
    if len(frame) < MIN_N:
        return pd.DataFrame(np.nan, index=COUNTRIES, columns=COUNTRIES)
    return frame.corr(method=method, min_periods=MIN_N)


def sample_dates(frame):
    return (frame.index[0].date().isoformat(),frame.index[-1].date().isoformat()) if len(frame) else ('','')


def pair_label(pair): return '–'.join(SHORT[c] for c in pair)


def build_results(levels, changes):
    samples, matrices, rows, stats = {}, {}, [], []
    common = levels.dropna()
    for name, start, end in REGIMES:
        s = changes.loc[start:end]
        y = common.loc[start:end]
        samples[name] = s
        matrices[name] = c = corr(s)
        # Robustness checks are descriptive, not hypothesis tests.
        rank = corr(s, 'spearman')
        extreme_removed = corr(s.loc[~(s.abs()>50).any(axis=1)])
        first, last = sample_dates(s)
        for a,b in PAIRS:
            rows.append({'regime':name,'start':start,'end':end,'first_change':first,'last_change':last,
                         'n':len(s),'small_sample':len(s)<30,'country_a':a,'country_b':b,
                         'pearson':c.loc[a,b],'spearman':rank.loc[a,b],
                         'pearson_excluding_gt50bp_days':extreme_removed.loc[a,b],
                         'n_excluding_gt50bp_days':int((~(s.abs()>50).any(axis=1)).sum())})
        for country in COUNTRIES:
            stats.append({'regime':name,'country':country,'n_changes':len(s),'n_levels':len(y),
                          'mean_yield_pct':y[country].mean(),
                          'daily_yield_vol_bp':s[country].std(ddof=1) if len(s)>=MIN_N else np.nan,
                          'annualized_yield_vol_bp':s[country].std(ddof=1)*np.sqrt(252) if len(s)>=MIN_N else np.nan,
                          'mean_spread_de_bp':(y[country]-y['Germany']).mean()*100,
                          'mean_spread_ch_bp':(y[country]-y['Switzerland']).mean()*100,
                          'first_to_last_yield_change_bp':(y[country].iloc[-1]-y[country].iloc[0])*100 if len(y)>=2 else np.nan})
    event_rows = []
    for label, cutoff in EVENTS:
        before = changes.loc[changes.index < pd.Timestamp(cutoff)]
        after = changes.loc[changes.index >= pd.Timestamp(cutoff)]
        for window in (30,60):
            pre, post = before.tail(window), after.head(window)
            valid = len(pre)==window and len(post)==window
            c0,c1 = corr(pre),corr(post)
            p0,p1=sample_dates(pre); q0,q1=sample_dates(post)
            for a,b in PAIRS:
                event_rows.append({'event':label,'first_eligible_date':cutoff,'window':window,
                                   'n_pre':len(pre),'n_post':len(post),'complete':valid,
                                   'pre_start':p0,'pre_end':p1,'post_start':q0,'post_end':q1,
                                   'country_a':a,'country_b':b,
                                   'pre_corr':c0.loc[a,b] if valid else np.nan,
                                   'post_corr':c1.loc[a,b] if valid else np.nan,
                                   'delta_corr':c1.loc[a,b]-c0.loc[a,b] if valid else np.nan})
    return samples, matrices, pd.DataFrame(rows),pd.DataFrame(stats),pd.DataFrame(event_rows)


def heading(fig,title,subtitle,source):
    fig.text(.07,.965,title,fontsize=19,weight='bold',color=INK,va='top')
    fig.text(.07,.918,subtitle,fontsize=10,color=MUTED,va='top')
    fig.add_artist(plt.Line2D([.07,.95],[.055,.055],transform=fig.transFigure,color='#DCE3E8',lw=.8))
    fig.text(.07,.029,f'Data: {source} | Research and analysis: {DEFAULT_AUTHOR}',fontsize=9,color=MUTED,va='center')


def heat(ax, frame, lo, hi, *, cmap=CMAP, fmt='.2f', size=10, signed=False):
    values=frame.to_numpy(dtype=float)
    im=ax.imshow(values,vmin=lo,vmax=hi,cmap=cmap,aspect='auto')
    ax.set_xticks(range(len(frame.columns)),frame.columns,rotation=0)
    ax.set_yticks(range(len(frame.index)),frame.index)
    ax.tick_params(length=0,pad=5,labelsize=9)
    ax.set_xticks(np.arange(-.5,len(frame.columns),1),minor=True)
    ax.set_yticks(np.arange(-.5,len(frame.index),1),minor=True)
    ax.grid(which='minor',color='white',linewidth=1.3)
    ax.tick_params(which='minor',bottom=False,left=False)
    for i,j in np.ndindex(values.shape):
        v=values[i,j]
        if np.isfinite(v):
            rgba=im.cmap(im.norm(v)); lum=.299*rgba[0]+.587*rgba[1]+.114*rgba[2]
            txt=format(0.0 if abs(v)<.005 and fmt=='.2f' else v,('+' if signed else '')+fmt)
            color='white' if lum<.52 else INK
        else: txt='n/a'; color=MUTED
        ax.text(j,i,txt,ha='center',va='center',fontsize=size,color=color)
    return im


def bar(fig,im,ax,label):
    cb=fig.colorbar(im,cax=ax); cb.set_label(label,color=MUTED); cb.outline.set_visible(False)


def square(matrix):
    return matrix.rename(index=SHORT,columns=SHORT)


def save(fig,out,name):
    export_chart(fig,out/name)
    plt.show(); plt.close(fig)


def chart_regimes(samples, matrices, out, source):
    for page, names in enumerate((NAMES[:5],NAMES[5:]),1):
        fig,axs=plt.subplots(2,3,figsize=(14,9))
        fig.subplots_adjust(left=.07,right=.88,bottom=.12,top=.84,wspace=.35,hspace=.40)
        heading(fig,f'Sovereign yield correlations | Regimes {page}/2',
                'Pearson correlation of daily 10Y yield changes (bp) | * fewer than 30 observations',source)
        for ax,name in zip(axs.flat,names):
            n=len(samples[name]); im=heat(ax,square(matrices[name]),-1,1)
            ax.set_title(f'{name}\nn = {n}'+(' *' if n<30 else ''),fontsize=11,weight='bold',color=INK,pad=9)
            ax.set_aspect('equal')
        axs.flat[-1].axis('off')
        cax=fig.add_axes([.90,.24,.012,.48]); bar(fig,im,cax,'Pearson r')
        save(fig,out,f'01_regime_correlations_{page}')


def chart_benchmarks(matrices,samples,out,source):
    fig,axs=plt.subplots(1,2,figsize=(14,8))
    fig.subplots_adjust(left=.22,right=.88,bottom=.12,top=.81,wspace=.65)
    heading(fig,'Germany and Switzerland | Correlations across regimes',
            'Same five-country sample in each regime | * fewer than 30 observations',source)
    for ax,b in zip(axs,('Germany','Switzerland')):
        others=[c for c in COUNTRIES if c!=b]
        f=pd.DataFrame([[matrices[n].loc[c,b] for c in others] for n in NAMES],
                       index=[f'{n} ({len(samples[n])})'+(' *' if len(samples[n])<30 else '') for n in NAMES],columns=[SHORT[c] for c in others])
        im=heat(ax,f,-1,1)
        ax.set_title(f'vs. {b}',color=COLORS[b],weight='bold',fontsize=13,pad=10)
        if b=='Switzerland': ax.set_yticklabels([])
    bar(fig,im,fig.add_axes([.90,.22,.012,.46]),'Pearson r')
    save(fig,out,'02_benchmark_correlations')


def chart_deltas(matrices,samples,out,source):
    fig,axs=plt.subplots(1,3,figsize=(14,6))
    fig.subplots_adjust(left=.07,right=.88,bottom=.16,top=.72,wspace=.33)
    heading(fig,'How correlations changed during stress',
            'Later regime minus earlier regime | coefficient change (not percent) | red = lower r, blue = higher r',source)
    for ax,(a,b,label) in zip(axs,COMPARISONS):
        delta = matrices[b] - matrices[a]
        delta = delta.mask(np.eye(len(delta), dtype=bool))
        im=heat(ax,square(delta),-2,2,signed=True,size=9)
        ax.set_title(f'{label}\nn = {len(samples[a])} → {len(samples[b])}',fontsize=11,weight='bold',color=INK,pad=10)
        ax.set_aspect('equal')
    bar(fig,im,fig.add_axes([.90,.22,.012,.40]),'Change in r')
    save(fig,out,'03_regime_correlation_changes')


def chart_events(events,out,source):
    for window in (30,60):
        fig,axs=plt.subplots(1,2,figsize=(14,7.4),gridspec_kw={'width_ratios':[1,1]})
        fig.subplots_adjust(left=.13,right=.88,bottom=.23,top=.79,wspace=.30)
        heading(fig,f'Before and after major shocks | {window} observations',
                'Equal-sized aligned daily-change samples | correlation change = after minus before',source)
        subset=events.loc[events.window==window]
        for ax, pairs, title in zip(axs,(FOCUS[:4],FOCUS[4:]),('Core and French relationships','Swiss and contagion relationships')):
            vals=[]; cols=[]
            for label,_ in EVENTS:
                q=subset.loc[subset.event==label]; one=q.iloc[0]
                cols.append(label.replace(' ','\n',1)+f'\n{one.n_pre}/{one.n_post}')
                vals.append([q.loc[((q.country_a==a)&(q.country_b==b))|((q.country_a==b)&(q.country_b==a)),'delta_corr'].iloc[0] for a,b in pairs])
            f=pd.DataFrame(np.array(vals).T,index=[pair_label(x) for x in pairs],columns=cols)
            im=heat(ax,f,-2,2,signed=True,size=10)
            ax.tick_params(axis='x',labelsize=8)
            ax.set_title(title,fontsize=12,weight='bold',color=INK,pad=9)
        bar(fig,im,fig.add_axes([.90,.27,.012,.43]),'Change in r')
        fig.text(.07,.12,'Column labels show available before/after observations. Incomplete windows are n/a, not shortened.',fontsize=9,color=MUTED)
        save(fig,out,f'04_event_changes_{window}')


def chart_vol(stats,out,source):
    f=stats.pivot(index='regime',columns='country',values='daily_yield_vol_bp').reindex(index=NAMES,columns=COUNTRIES)
    f=f.rename(columns=SHORT)
    fig,ax=plt.subplots(figsize=(10,7.5)); fig.subplots_adjust(left=.28,right=.88,bottom=.12,top=.83)
    heading(fig,'Sovereign yield volatility by regime','Standard deviation of daily yield changes | basis points per day (not bond return volatility)',source)
    cmap=LinearSegmentedColormap.from_list('vol',['#F5F8FA','#168578','#103B49']); cmap.set_bad('#E5E9ED')
    vmax=max(1,float(np.nanmax(f.to_numpy())))
    im=heat(ax,f,0,vmax,cmap=cmap,fmt='.1f')
    bar(fig,im,fig.add_axes([.90,.22,.015,.48]),'Daily volatility (bp)')
    save(fig,out,'05_daily_yield_volatility')


def chart_spreads(stats,out,source):
    for benchmark, field in [('Germany','mean_spread_de_bp'),('Switzerland','mean_spread_ch_bp')]:
        # Exclude CH from eurozone chart to prevent its negative cross-currency spread dominating the scale.
        countries=['France','Italy','Belgium'] if benchmark=='Germany' else ['France','Italy','Belgium','Germany']
        f=stats.pivot(index='regime',columns='country',values=field).reindex(index=NAMES,columns=countries)
        fig,ax=plt.subplots(figsize=(12,8)); fig.subplots_adjust(left=.25,right=.95,bottom=.16,top=.83)
        heading(fig,f'Average sovereign yield spreads | vs. {benchmark}',
                'Mean same-date 10Y yield differential in each regime (bp) | common five-country dates',source)
        x=np.arange(len(f)); width=.75/len(countries)
        for i,c in enumerate(countries):
            ax.barh(x+(i-(len(countries)-1)/2)*width,f[c],height=width*.92,color=COLORS[c],label=c)
        ax.set_yticks(x,f.index); ax.invert_yaxis(); ax.set_xlabel('Basis points')
        ax.axvline(0,color='#8494A3',lw=.8); ax.grid(axis='x',color='#DCE3E8'); ax.set_axisbelow(True)
        ax.legend(loc='upper left',bbox_to_anchor=(0,-.10),ncol=len(countries),fontsize=9)
        ax.tick_params(length=0)
        save(fig,out,f'06_average_spreads_{benchmark.lower()}')


def main(demo=False):
    levels,changes=load_inputs(demo)
    mode='demo' if demo else 'market'
    source='SIMULATED DATA — NOT MARKET OBSERVATIONS' if demo else 'Investing.com daily closing benchmark yields'
    out=ROOT/'outputs'/mode/'part2'; out.mkdir(parents=True,exist_ok=True)
    samples,matrices,pairs,stats,events=build_results(levels,changes)
    pairs.to_csv(out/'regime_pair_correlations.csv',index=False)
    stats.to_csv(out/'regime_yield_and_spread_statistics.csv',index=False)
    events.to_csv(out/'matched_event_correlations.csv',index=False)
    delta_rows=[]
    for a,b,label in COMPARISONS:
        for x,y in PAIRS:
            delta_rows.append({'comparison':label,'before_regime':a,'after_regime':b,'n_before':len(samples[a]),'n_after':len(samples[b]),'country_a':x,'country_b':y,'before_corr':matrices[a].loc[x,y],'after_corr':matrices[b].loc[x,y],'delta_corr':matrices[b].loc[x,y]-matrices[a].loc[x,y]})
    pd.DataFrame(delta_rows).to_csv(out/'regime_correlation_deltas.csv',index=False)
    print('PART 2 — CORRELATION AND REGIME ANALYSIS')
    print(source)
    print(f'{len(changes):,} common daily yield changes | {len(levels.dropna()):,} common yield dates | {START} to {END}')
    print('Pearson r; no forward filling; date windows are descriptive and may overlap.')
    print('Minimum 15 observations; fewer than 30 flagged. No statistical significance or causal inference claimed.')
    print('\nSelected benchmark correlations (daily yield changes):')
    view=pd.DataFrame({pair_label(p):[matrices[n].loc[p[0],p[1]] for n in NAMES] for p in FOCUS})
    view.insert(0,'n',[len(samples[n]) for n in NAMES]); view.index=NAMES
    print(view.round(2).to_string())
    print('\nMatched event sample sizes:')
    print(events[['event','window','n_pre','n_post','complete']].drop_duplicates().to_string(index=False))
    print('\nLargest absolute correlation changes across the three regime comparisons:')
    d=pd.DataFrame(delta_rows); d['magnitude']=d.delta_corr.abs()
    print(d.sort_values('magnitude',ascending=False).head(8)[['comparison','country_a','country_b','before_corr','after_corr','delta_corr']].round(2).to_string(index=False))
    print('\nRobustness: Spearman and >50bp-day exclusion are in regime_pair_correlations.csv.')
    with plt.rc_context(STYLE):
        chart_regimes(samples,matrices,out,source)
        chart_benchmarks(matrices,samples,out,source)
        chart_deltas(matrices,samples,out,source)
        chart_events(events,out,source)
        chart_vol(stats,out,source)
        chart_spreads(stats,out,source)
    print(f'\nSaved 9 charts (PNG + SVG) and 4 CSV tables to: {out}')
    print('Review source licensing before publishing charts/data. Correlations are descriptive, not proof of contagion or tradable bond returns.')
    return pairs,stats,events


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--demo',action='store_true',help='Use explicitly fictional Part 1 sample for software testing.')
    args=parser.parse_args()
    regime_pairs,regime_stats,event_correlations=main(args.demo)
