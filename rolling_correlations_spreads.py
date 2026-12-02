"""Part 3: rolling sovereign yield correlations and spread diagnostics.
Run beside Part 1 notebook: %run rolling_correlations_spreads.py
Explicit software test: %run rolling_correlations_spreads.py --demo
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from bond_data import COUNTRIES, COLORS, EVENTS
from macro_charts import STYLE, INK, MUTED, EVENT_RED, DEFAULT_AUTHOR, export_chart
from correlation_regime_analysis import load_inputs
ROOT = Path(__file__).resolve().parent
WINDOWS = (30, 60, 90, 252)
DE = [(c, 'Germany') for c in COUNTRIES[:3]]
CH = [(c, 'Switzerland') for c in COUNTRIES[:4]]
GROUP = [('France','Italy'), ('France','Belgium'), ('Italy','Belgium')]
PAIRS = DE + CH + GROUP
SHORT = dict(zip(COUNTRIES, ('FR','IT','BE','DE','CH')))
ZOOM = '2025-01-01'
HORIZON_COLORS = ['#9CBBC8','#168578','#75569B','#244D80']

def label(p): return '-'.join(SHORT[c] for c in p)

def percentile(value, history):
    return 100*(np.count_nonzero(history < value)+.5*np.count_nonzero(history == value))/len(history)

def spread_stats(s):
    f = pd.DataFrame({'spread_bp': s})
    for w in WINDOWS:
        prior = s.shift(1).rolling(w, min_periods=w)
        mean, sd = prior.mean(), prior.std(ddof=1)
        f[f'mean_{w}_bp'] = mean
        f[f'std_{w}_bp'] = sd
        f[f'z_{w}'] = (s-mean)/sd.where(sd>1e-10)
        f[f'pct_{w}'] = s.rolling(w+1, min_periods=w+1).apply(lambda a: percentile(a[-1],a[:-1]),raw=True)
    values=s.to_numpy(dtype=float)
    p=np.full(len(s),np.nan)
    for i in range(252,len(s)): p[i]=percentile(values[i],values[:i])
    f['pct_expanding']=p
    return f

def calculate(levels, changes):
    common=levels.dropna()
    corr, spreads, rows = {}, {}, []
    for a,b in PAIRS:
        p=(a,b)
        corr[p]=r=pd.DataFrame({f'r_{w}':changes[a].rolling(w,min_periods=w).corr(changes[b]).clip(-1,1) for w in WINDOWS})
        spreads[p]=s=spread_stats((common[a]-common[b])*100)
        v=s.iloc[-1]; z=v['z_252']; pct=v['pct_252']
        wide=(z>=2 or pct>=95); narrow=(z<=-2 or pct<=5)
        flag='n/a' if pd.isna(z) or pd.isna(pct) else ('Mixed' if wide and narrow else 'Wide' if wide else 'Narrow' if narrow else 'Within range')
        row={'pair':label(p),'country_a':a,'country_b':b,'spread_date':s.index[-1].date().isoformat(),'correlation_date':r.index[-1].date().isoformat(),'spread_bp':v['spread_bp']}
        for w in WINDOWS:
            row.update({f'r_{w}':r.iloc[-1][f'r_{w}'],f'z_{w}':v[f'z_{w}'],f'pct_{w}':v[f'pct_{w}'],f'mean_{w}_bp':v[f'mean_{w}_bp']})
        row.update(pct_expanding=v['pct_expanding'],screen_252=flag)
        rows.append(row)
    return corr,spreads,pd.DataFrame(rows).set_index('pair')

def heading(fig,title,subtitle,source,events=False):
    fig.text(.075,.97,title,fontsize=19,weight='bold',color=INK,va='top')
    fig.text(.075,.925,subtitle,fontsize=10,color=MUTED,va='top')
    if events:
        fig.text(.075,.885,'Dotted lines: 1 Apr 02 2025 tariffs | 2 Apr 09 pause | 3 Feb 28 2026 war | 4 Sep 18 stress | 5 Oct 22 surge',fontsize=8.5,color=EVENT_RED,va='top')
    fig.add_artist(plt.Line2D([.075,.97],[.047,.047],transform=fig.transFigure,color='#DCE3E8',lw=.8))
    fig.text(.075,.024,f'Data: {source} | Research and analysis: {DEFAULT_AUTHOR}',fontsize=8.5,color=MUTED,va='center')

def time_axis(ax,index,ylim=None,zero=False):
    ax.grid(axis='y',color='#DCE3E8',lw=.8); ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=5,labelsize=9)
    loc=mdates.AutoDateLocator(minticks=4,maxticks=7)
    ax.xaxis.set_major_locator(loc); ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    ax.set_xlim(index.min(),index.max())
    if ylim: ax.set_ylim(*ylim)
    if zero: ax.axhline(0,color='#8494A3',lw=.8)
    for i,(date,_) in enumerate(sorted(EVENTS.items()),1):
        d=pd.Timestamp(date)
        if index.min()<=d<=index.max():
            ax.axvline(d,color=EVENT_RED,ls=':',lw=1.2,alpha=.85)
            ax.annotate(str(i),xy=(d,1),xycoords=('data','axes fraction'),xytext=(0,-4-10*(i%2)),textcoords='offset points',ha='center',va='top',fontsize=8,color=EVENT_RED,bbox={'facecolor':'white','edgecolor':'none','pad':.5},annotation_clip=False)

def title_ax(ax,title,ylabel):
    ax.set_title(title,loc='left',fontsize=12,weight='bold',color=INK,pad=10); ax.set_ylabel(ylabel)

def save(fig,out,name,show):
    export_chart(fig,out/name)
    if show: plt.show()
    plt.close(fig)

def panel_figure():
    fig,axs=plt.subplots(2,2,figsize=(12,8.6))
    fig.subplots_adjust(left=.075,right=.97,top=.80,bottom=.14,hspace=.48,wspace=.23)
    return fig,axs

def shared_legend(fig,ax,n):
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.52,.062),ncol=n,fontsize=9)

def rolling_chart(corr,pairs,benchmark,out,source,show):
    fig,axs=panel_figure()
    heading(fig,f'Rolling sovereign correlations | vs. {benchmark}','Pearson r of aligned daily 10Y yield changes | 2025 onward, with earlier observations for warm-up',source,True)
    for ax,w in zip(axs.flat,WINDOWS):
        for p in pairs:
            s=corr[p][f'r_{w}'].loc[ZOOM:]
            ax.plot(s.index,s,color=COLORS[p[0]],label=p[0],lw=1.8)
        time_axis(ax,s.index,(-1,1.02),True); ax.set_yticks([-1,-.5,0,.5,1]); title_ax(ax,f'{w} observations','Correlation')
    shared_legend(fig,axs.flat[0],len(pairs))
    save(fig,out,f'0{1 if benchmark=="Germany" else 2}_rolling_vs_{benchmark.lower()}',show)

def full_history_chart(corr,out,source,show):
    fig,axs=plt.subplots(2,1,figsize=(12,8.6))
    fig.subplots_adjust(left=.075,right=.97,top=.80,bottom=.16,hspace=.67)
    heading(fig,'Swiss diversification and sovereign co-movement','60-observation rolling Pearson r | full available history',source,True)
    for ax,pairs,title in [(axs[0],CH,'Correlations with Switzerland'),(axs[1],GROUP,'Correlations within France, Italy and Belgium')]:
        for i,p in enumerate(pairs):
            s=corr[p]['r_60']; color=COLORS[p[0]] if pairs==CH else [COLORS['France'],COLORS['Belgium'],COLORS['Italy']][i]
            ax.plot(s.index,s,color=color,label=p[0] if pairs==CH else ' - '.join(p),lw=1.7)
        time_axis(ax,s.index,(-1,1.02),True); title_ax(ax,title,'Correlation')
        ax.legend(loc='upper left',bbox_to_anchor=(0,-.15),ncol=len(pairs),fontsize=9)
    save(fig,out,'03_full_history_correlations',show)

def spread_chart(spreads,pairs,benchmark,out,source,show):
    fig,axs=panel_figure()
    heading(fig,f'Sovereign yield spreads | vs. {benchmark}','Actual spread vs. prior 252-observation mean and ±2 standard deviations | 2025 onward',source,True)
    for ax,p in zip(axs.flat,pairs):
        s=spreads[p].loc[ZOOM:]; mean=s['mean_252_bp']; sd=s['std_252_bp']
        ax.fill_between(s.index,(mean-2*sd).to_numpy(),(mean+2*sd).to_numpy(),color='#CBD5DB',alpha=.5,label='Prior mean ±2 SD')
        ax.plot(s.index,mean,color='#64748B',ls='--',lw=1.4,label='Prior mean')
        ax.plot(s.index,s['spread_bp'],color=COLORS[p[0]],lw=2,label='Actual spread')
        time_axis(ax,s.index); title_ax(ax,' - '.join(p),'Basis points')
    for ax in list(axs.flat)[len(pairs):]: ax.set_visible(False)
    shared_legend(fig,axs.flat[0],3)
    save(fig,out,f'0{4 if benchmark=="Germany" else 5}_spreads_vs_{benchmark.lower()}',show)

def z_chart(spreads,out,source,show):
    fig,axs=plt.subplots(2,1,figsize=(12,8.6))
    fig.subplots_adjust(left=.075,right=.97,top=.80,bottom=.16,hspace=.67)
    heading(fig,'Sovereign spread dislocations | rolling z-scores','Current spread vs. strictly prior 252 complete observations | 2025 onward',source,True)
    for ax,pairs,benchmark in [(axs[0],DE,'Germany'),(axs[1],CH,'Switzerland')]:
        for p in pairs:
            s=spreads[p]['z_252'].loc[ZOOM:]; ax.plot(s.index,s,color=COLORS[p[0]],label=p[0],lw=1.8)
        time_axis(ax,s.index,zero=True)
        for y in [-2,2]: ax.axhline(y,color='#64748B',ls='--',lw=1)
        lo,hi=ax.get_ylim(); ax.set_ylim(min(lo,-2.3),max(hi,2.3)); title_ax(ax,f'vs. {benchmark}','Z-score')
        ax.legend(loc='upper left',bbox_to_anchor=(0,-.15),ncol=len(pairs),fontsize=9)
    save(fig,out,'06_rolling_spread_zscores',show)

def bar_chart(summary,out,source,show,kind):
    fig,axs=plt.subplots(1,2,figsize=(12,5.8))
    fig.subplots_adjust(left=.12,right=.96,top=.76,bottom=.23,wspace=.35)
    date=summary['spread_date' if kind!='r' else 'correlation_date'].iloc[0]
    if kind=='z':
        title='Latest sovereign spread z-scores'; subtitle=f'{date} | spread relative to strictly prior observations'; cols=[f'z_{w}' for w in WINDOWS]; labs=[str(w) for w in WINDOWS]; colors=HORIZON_COLORS; refs=[-2,0,2]; xlabel='Standard deviations'; fmt='+.1f'; filename='07_latest_zscores'
    elif kind=='p':
        title='How unusual are sovereign spreads?'; subtitle=f'{date} | percentile vs. prior 252 observations and all earlier history (minimum 252)'; cols=['pct_252','pct_expanding']; labs=['Prior 252','Expanding history']; colors=['#244D80','#C58A38']; refs=[5,50,95]; xlabel='Historical percentile (0–100)'; fmt='.0f'; filename='08_latest_percentiles'
    else:
        title='Latest sovereign yield correlations | four horizons'; subtitle=f'{date} | Pearson r of aligned daily yield changes'; cols=[f'r_{w}' for w in WINDOWS]; labs=[str(w) for w in WINDOWS]; colors=HORIZON_COLORS; refs=[0]; xlabel='Correlation'; fmt='.2f'; filename='09_latest_correlations'
    heading(fig,title,subtitle,source)
    vals=summary.loc[[label(p) for p in DE+CH],cols].to_numpy(dtype=float)
    maxabs=max(2.5,float(np.nanmax(np.abs(vals)))+.7) if np.isfinite(vals).any() else 2.5
    lim=(-maxabs,maxabs) if kind=='z' else (0,109) if kind=='p' else (-1.17,1.17)
    pad=(lim[1]-lim[0])*.012
    for ax,pairs,benchmark in [(axs[0],DE,'Germany'),(axs[1],CH,'Switzerland')]:
        f=summary.loc[[label(p) for p in pairs]]; y=np.arange(len(pairs)); h=.76/len(cols)
        for j,(col,lab,color) in enumerate(zip(cols,labs,colors)):
            vals=f[col].to_numpy(dtype=float); pos=y+(j-(len(cols)-1)/2)*h
            ax.barh(pos,vals,height=h*.87,color=color,label=lab)
            for yy,v in zip(pos,vals):
                ax.text((v+pad if v>=0 else v-pad) if np.isfinite(v) else 0,yy,format(v,fmt) if np.isfinite(v) else 'n/a',va='center',ha='left' if not np.isfinite(v) or v>=0 else 'right',fontsize=8,color=INK)
        for v in refs: ax.axvline(v,color='#8494A3',ls='--' if v else '-',lw=.8)
        ax.set_yticks(y,[p[0] for p in pairs]); ax.invert_yaxis(); ax.set_xlim(*lim)
        if kind=='p': ax.set_xticks([0,25,50,75,100])
        if kind=='r': ax.set_xticks([-1,-.5,0,.5,1])
        ax.grid(axis='x',color='#DCE3E8',lw=.7); ax.set_axisbelow(True); ax.tick_params(length=0,pad=5)
        ax.set_title(f'vs. {benchmark}',loc='left',fontsize=12,weight='bold',color=INK); ax.set_xlabel(xlabel)
    shared_legend(fig,axs[0],len(cols)); save(fig,out,filename,show)

def main(demo=False,show=True):
    levels,changes=load_inputs(demo)
    source='SIMULATED DATA — not market observations' if demo else 'Investing.com daily closing benchmark yields'
    out=ROOT/'outputs'/('demo' if demo else 'market')/'part3'; out.mkdir(parents=True,exist_ok=True)
    corr,spreads,summary=calculate(levels,changes)
    pd.concat({label(p):f for p,f in corr.items()},names=['pair','Date']).to_csv(out/'rolling_correlations.csv')
    pd.concat({label(p):f for p,f in spreads.items()},names=['pair','Date']).to_csv(out/'rolling_spread_statistics.csv')
    summary.to_csv(out/'latest_spread_and_correlation_snapshot.csv')
    print('PART 3 — ROLLING CORRELATIONS AND SOVEREIGN SPREADS\n'+source)
    print(f'{len(levels.dropna()):,} aligned yield levels | {len(changes):,} aligned daily changes | ending {levels.dropna().index[-1].date()}')
    print('Windows count valid aligned observations; no forward filling. Spread benchmarks use strictly prior data.')
    print('Positive spread = first country yields more than second. Cross-currency spreads are not pure credit spreads.')
    print('\nLatest correlations (daily yield changes):')
    print(summary[[f'r_{w}' for w in WINDOWS]].to_string(float_format=lambda x:f'{x:.2f}'))
    print('\nLatest spreads and dislocation screen (not trading signals):')
    print(summary[['spread_bp','z_30','z_60','z_90','z_252','pct_252','pct_expanding','screen_252']].to_string(float_format=lambda x:f'{x:.2f}'))
    print('\nScreen: wide if z >= +2 or percentile >= 95; narrow if z <= -2 or percentile <= 5 (252 prior observations). Not a probability or mean-reversion forecast.')
    with plt.rc_context(STYLE):
        rolling_chart(corr,DE,'Germany',out,source,show)
        rolling_chart(corr,CH,'Switzerland',out,source,show)
        full_history_chart(corr,out,source,show)
        spread_chart(spreads,DE,'Germany',out,source,show)
        spread_chart(spreads,CH,'Switzerland',out,source,show)
        z_chart(spreads,out,source,show)
        for kind in ('z','p','r'): bar_chart(summary,out,source,show,kind)
    print(f'\nSaved 9 charts (PNG + SVG) and 3 CSV tables to: {out.resolve()}')
    print('Review provider licensing before publication. No bond price, FX, duration, carry or trading P&L modeled.')
    return corr,spreads,summary

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--demo',action='store_true',help='Explicitly simulated software test')
    parser.add_argument('--no-show',action='store_true',help='Export without displaying charts')
    args=parser.parse_args()
    rolling_corr,spread_diagnostics,latest_snapshot=main(args.demo,not args.no_show)
