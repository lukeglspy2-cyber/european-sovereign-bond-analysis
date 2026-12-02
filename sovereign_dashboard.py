"""Part 5 — European sovereign bond research dashboard. Launch with Streamlit."""
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from bond_data import COUNTRIES, COLORS, EVENTS, REGIMES, SOURCES, START, END
from correlation_regime_analysis import load_inputs
from macro_factor_event_study import BASE, TARGETS, macro_inputs, targets, models, french, event_studies
from sovereign_rv_backtest import local_inputs, MODELS
from dashboard_analytics import run_pair, spread_stats, stress_pnl

ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='European Sovereign Bond Stress Regimes',layout='wide')
INK='#103B49'; RED='#C94D4D'; HORIZONS=[30,60,90,252]
H_COL=['#9CBBC8','#168578','#75569B','#244D80']
REG=dict((n,(a,b)) for n,a,b in REGIMES)
REG['2025 onward']=('2025-01-01',END)
REG['October French surge onward']=('2026-10-22',END)
CODE=dict(zip(COUNTRIES,['FR','IT','BE','DE','CH']))
MODEL_LABEL=dict(zip(MODELS,['Rates only, less execution','Local-funded carry proxy','Carry proxy + independent spot FX overlay']))

@st.cache_data(show_spinner=False)
def demo_data(): return load_inputs(True)

@st.cache_data(show_spinner=False)
def demo_macro():
    levels,changes=demo_data()
    f,policy,_,_=macro_inputs(levels.index,True,False)
    y=targets(changes); coef,summary=models(y,f); fr=french(y,f); ev,paths=event_studies(levels,policy)
    return coef,summary,fr,ev,paths,policy


def load_macro_tables():
    out=ROOT/'outputs'/'market'/'part4'
    names=['regression_coefficients','regression_summary','french_stress_models','event_changes','event_paths']
    return tuple(pd.read_csv(out/f'{n}.csv') for n in names)


def chart(fig,title,ylabel='',xlabel='',events=False,bounds=None,height=390):
    # One layout call, no duplicate kwargs (avoids previous dashboard bug).
    fig.update_layout(template='plotly_white',title=dict(text=title,font=dict(size=19,color=INK)),
        font=dict(family='Arial',size=13,color=INK),height=height,
        margin=dict(l=45,r=30,t=76,b=72),legend=dict(orientation='h',y=-.22),
        xaxis=dict(title=xlabel,showgrid=False,zeroline=False),
        yaxis=dict(title=ylabel,gridcolor='#E3E8EC',zerolinecolor='#A8B2BC'),
        hovermode='closest',barmode='group')
    if events and bounds:
        for i,(d,label) in enumerate(EVENTS.items(),1):
            if pd.Timestamp(bounds[0])<=pd.Timestamp(d)<=pd.Timestamp(bounds[1]):
                fig.add_shape(type='line',x0=d,x1=d,y0=0,y1=1,xref='x',yref='paper',line=dict(color=RED,dash='dot',width=1.5))
                fig.add_annotation(x=d,y=1.02+(i%2)*.06,xref='x',yref='paper',text=f'{i}',showarrow=False,font=dict(color=RED,size=12),hovertext=f'{d}: {label}')
    st.plotly_chart(fig,use_container_width=True,theme=None)
    st.caption(('FICTIONAL SOFTWARE TEST' if demo else 'Data: '+source_note)+' | Research and analysis: Luke Gillespie')


def line(frame,title,ylabel,colors=None,events=True):
    fig=go.Figure()
    for i,c in enumerate(frame):
        fig.add_trace(go.Scatter(x=frame.index,y=frame[c],name=str(c),mode='lines',connectgaps=False,line=dict(color=(colors or COLORS).get(c,H_COL[i%4]),width=2)))
    chart(fig,title,ylabel,events=events,bounds=(frame.index.min(),frame.index.max()))


def bars(frame,title,ylabel,colors=None,errors=None):
    fig=go.Figure()
    for i,c in enumerate(frame):
        kw={}
        if errors and c in errors:
            lo,hi=errors[c]; kw['error_y']=dict(type='data',symmetric=False,array=hi,arrayminus=lo,visible=True)
        fig.add_trace(go.Bar(x=frame.index.astype(str),y=frame[c],name=str(c),marker_color=(colors or COLORS).get(c,H_COL[i%4]),**kw))
    chart(fig,title,ylabel)


def table(df): st.dataframe(df.round(3),use_container_width=True)


def download(df,label,key): st.download_button(label,df.to_csv().encode(),'sovereign_'+key+'.csv','text/csv',key=key)

st.title('European Sovereign Bond Stress Regimes')
st.caption('France · Italy · Belgium · Germany · Switzerland | Global macro research terminal | Part 5')
with st.sidebar:
    st.header('Research inputs')
    mode=st.radio('Data source',['Local market data','Fictional demo'],index=0 if (ROOT/'data/processed/market/yields_pct.csv').exists() else 1)
    demo=mode=='Fictional demo'
try:
    levels,changes=demo_data() if demo else load_inputs(False)
except Exception as exc:
    st.error(f'Market inputs unavailable or invalid: {exc}'); st.info('Run Part 1 in market mode or explicitly select Fictional demo.'); st.stop()
common=levels.dropna()
source_note='Investing.com daily 10Y benchmark yields'
if demo: st.warning('FICTIONAL DEMO — all values are simulated, not historical market observations.')
else: st.info('Historical local-currency 10-year benchmark yields; not live quotes or actual bond returns. Cross-currency spreads include monetary-policy and FX-related differences.')
st.caption(f'{len(common):,} common quote dates | {len(changes):,} aligned daily changes | {common.index.min().date()} to {common.index.max().date()}')
with st.sidebar:
    period=st.selectbox('Historical period',['Custom']+list(REG),index=1+list(REG).index('2025 onward'))
    a,b=REG.get(period,(START,END))
    if period=='Custom':
        a=st.date_input('Start',pd.Timestamp('2025-01-01').date(),min_value=common.index.min().date(),max_value=common.index.max().date())
        b=st.date_input('End',common.index.max().date(),min_value=common.index.min().date(),max_value=common.index.max().date())
    a,b=pd.Timestamp(a),pd.Timestamp(b)
    selected=st.multiselect('Countries to display',COUNTRIES,default=COUNTRIES)
    bench=st.radio('Benchmark',['Switzerland','Germany'])
    window=st.selectbox('Rolling window',HORIZONS,index=1)
if a>b or common.loc[a:b].empty: st.error('Choose a valid period with available quotes.'); st.stop()
if not selected: st.warning('Select at least one country.'); st.stop()
sub=common.loc[a:b]; cs=changes.loc[a:b]
cols=st.columns(len(selected))
for col,c in zip(cols,selected): col.metric(c+' 10Y',f'{sub[c].iloc[-1]:.2f}%',f'{(sub[c].iloc[-1]-sub[c].iloc[0])*100:+.1f} bp in window',delta_color='off')
st.caption('Red dotted event markers: '+' | '.join(f'{i} {d} {v}' for i,(d,v) in enumerate(EVENTS.items(),1)))
tabs=st.tabs(['Sovereign overview','Correlation regimes','Rolling analytics','Macro factors & events','RV trade simulator','Data & methodology'])
with tabs[0]:
    line(levels.loc[a:b,selected],'10-year sovereign yields','Yield (%)')
    peers=[c for c in selected if c!=bench]
    if peers:
        sp=levels[peers].sub(levels[bench],axis=0)*100
        line(sp.loc[a:b],f'10-year yield spreads vs. {bench}','Basis points')
        table(pd.DataFrame({'Latest yield (%)':sub[peers].iloc[-1],'Latest spread (bp)':(sub[peers].iloc[-1]-sub[bench].iloc[-1])*100,'Period mean spread (bp)':(sub[peers].sub(sub[bench],axis=0)*100).mean()}))
    download(sub,'Download selected aligned yields','yields')
with tabs[1]:
    st.caption('Pearson r of aligned daily yield changes, not correlations of yield levels. Fewer than 15 observations omitted; 15–29 exploratory.')
    regimes=st.multiselect('Compare regimes',list(REG),default=['Pre-Iran War','Initial Iran War shock','Acute French stress'])
    peers=[c for c in selected if c!=bench]
    if regimes and peers:
        mat={}; sizes={}
        for n in regimes:
            x=changes.loc[slice(*REG[n])]; sizes[n]=len(x); mat[n]=x[peers].corrwith(x[bench]) if len(x)>=15 else pd.Series(np.nan,index=peers)
        r=pd.DataFrame(mat).T; r.index=[f'{n} (n={sizes[n]})'+(' *' if sizes[n]<30 else '') for n in r.index]
        bars(r,f'Yield-change correlation vs. {bench}','Pearson r'); table(r)
    if len(cs)>=15:
        st.subheader('Selected date range: all country pairs')
        matrix=cs[selected].corr(); table(matrix)
        if len(cs)<30: st.warning('Small sample: interpret correlations cautiously.')
    else: st.info('Selected date range has fewer than 15 aligned changes.')
with tabs[2]:
    peers=[c for c in selected if c!=bench]
    if peers:
        r=pd.DataFrame({c:changes[c].rolling(window,min_periods=window).corr(changes[bench]).clip(-1,1) for c in peers})
        line(r.loc[a:b],f'{window}-observation rolling correlations vs. {bench}','Pearson r')
        chosen=st.selectbox('Spread diagnostic country',peers)
        stats=spread_stats((common[chosen]-common[bench])*100).loc[a:b]
        mean=stats[f'mean_{window}_bp']; sd=stats[f'std_{window}_bp']
        fig=go.Figure(); fig.add_trace(go.Scatter(x=stats.index,y=mean-2*sd,mode='lines',line=dict(width=0),showlegend=False)); fig.add_trace(go.Scatter(x=stats.index,y=mean+2*sd,mode='lines',line=dict(width=0),fill='tonexty',fillcolor='rgba(36,77,128,.12)',name='Prior mean ±2 SD'))
        fig.add_trace(go.Scatter(x=stats.index,y=mean,name='Prior mean',line=dict(color='#8494A3',dash='dash'))); fig.add_trace(go.Scatter(x=stats.index,y=stats.spread_bp,name='Actual spread',line=dict(color=COLORS[chosen])))
        chart(fig,f'{chosen} – {bench} spread','Basis points',events=True,bounds=(a,b))
        z=stats[[f'z_{w}' for w in HORIZONS]].iloc[-1]; pct=stats[[f'pct_{w}' for w in HORIZONS]].iloc[-1]
        c1,c2=st.columns(2)
        with c1: bars(pd.DataFrame({'Z-score':z.to_numpy()},index=[str(w) for w in HORIZONS]),'Latest spread z-scores','Standard deviations')
        with c2: bars(pd.DataFrame({'Percentile':pct.to_numpy()},index=[str(w) for w in HORIZONS]),'Prior-window percentiles','Percentile (0–100)')
        st.caption(f'Expanding-history percentile for {chosen} – {bench}: {stats.pct_expanding.iloc[-1]:.1f} (0–100).')
        horizon_frame=pd.DataFrame({str(w):[changes[c].rolling(w,min_periods=w).corr(changes[bench]).loc[:b].iloc[-1] if len(changes.loc[:b]) else np.nan for c in peers] for w in HORIZONS},index=peers)
        bars(horizon_frame,'Latest yield correlations across four horizons','Pearson r',colors=dict(zip(map(str,HORIZONS),H_COL)))
        st.caption('All spread benchmarks exclude the current observation; rolling correlations include it. Historical extremes are not forecasts or automatic signals.')
        download(stats,'Download spread diagnostics','rolling')
    else: st.info('Select a country other than the benchmark.')
with tabs[3]:
    try:
        if demo: coef,summary,fr,ev,paths,pol=demo_macro()
        else: coef,summary,fr,ev,paths=load_macro_tables(); pol=None
    except Exception as exc:
        st.warning(f'Part 4 outputs unavailable: {exc}. Run macro_factor_event_study.py in Jupyter first. Other tabs remain available.')
    else:
        source_note='Investing.com; FRED (EIA, Fed, CBOE, ECB); BIS'
        st.caption('Uses Part 4 saved regressions for named regimes, not the custom sidebar period. Same-date associations are descriptive; market closing times differ.')
        rname=st.selectbox('Regression regime',[n for n,_,_ in REGIMES],index=0)
        spec=st.selectbox('Specification',['Market','Lagged market','Market + policy'])
        factor=st.selectbox('Factor',BASE+(['ECB +1bp','SNB +1bp'] if spec=='Market + policy' else []))
        targets_pick=st.multiselect('Regression targets',TARGETS,default=selected)
        pick=coef[(coef.regime==rname)&(coef.model==spec)&(coef.factor==factor)&coef.target.isin(targets_pick)].set_index('target')
        if not pick.empty:
            err={'Beta':((pick.beta-pick.lo95).clip(lower=0).to_numpy(),(pick.hi95-pick.beta).clip(lower=0).to_numpy())}
            bars(pick[['beta']].rename(columns={'beta':'Beta'}),factor+' sensitivity','Yield / spread response (bp)',errors=err)
            table(pick[['n','beta','lo95','hi95','p_hac']]);
            if (pick.n<80).any(): st.warning('Fewer than 80 observations: exploratory regression.')
        else: st.info('No eligible estimates for this selection.')
        fit=summary[(summary.regime==rname)&summary.target.isin(targets_pick)].pivot(index='target',columns='model',values='r2')
        if not fit.empty: bars(fit,'In-sample model fit','R²')
        fs=fr[fr.regime==rname].set_index('target')
        if not fs.empty:
            bars(fs[['incremental_r2']],'French spread: incremental explanatory power','Incremental R²'); table(fs[['n','beta_FR_DE','incremental_r2']]); st.caption('Shared German benchmark and simultaneous moves limit contagion interpretation.')
        event_opts=ev[['event','kind']].drop_duplicates(); event_opts=event_opts[event_opts.kind=='project milestone'].event.tolist()
        if event_opts:
            en=st.selectbox('Event study',event_opts); horizon=st.selectbox('Quote sessions after event',[1,3,5,10],index=2)
            es=ev[(ev.event==en)&(ev.horizon==horizon)&ev.target.isin(TARGETS[5:])].set_index('target')
            bars(es[['change_bp']],f'{en}: cumulative spread change','Basis points')
            wanted=[f'{CODE[c]}-{CODE[bench]}' for c in COUNTRIES[:3]]
            ep=paths[(paths.event==en)&paths.target.isin(wanted)].pivot(index='session',columns='target',values='change_bp')
            if not ep.empty: line(ep,'Event paths vs. '+bench,'Cumulative bp',colors={f'{CODE[c]}-{CODE[bench]}':COLORS[c] for c in COUNTRIES[:3]},events=False)
        if pol is None:
            try:
                _,pp=local_inputs(levels,False); pol=pp.rename(columns={'EUR':'ECB','CHF':'SNB'})
            except Exception: pass
        if pol is not None: line(pol.loc[a:b],'Effective policy rates','Percent',colors={'ECB':COLORS['Germany'],'SNB':COLORS['Switzerland']},events=False)
        source_note='Investing.com daily 10Y benchmark yields'
with tabs[4]:
    st.subheader('DV01-matched sovereign relative value')
    st.caption('Short the first country, long the second. Same USD DV01 on both legs; widening yield differential produces positive rates P&L.')
    c1,c2,c3=st.columns(3)
    short=c1.selectbox('Short country',COUNTRIES[:3]); long=c2.selectbox('Long country',['Switzerland','Germany']); nav=c3.number_input('Portfolio NAV ($)',min_value=1000.,value=1_000_000.,step=10000.)
    c1,c2,c3=st.columns(3); risk_pct=c1.number_input('Risk budget (% NAV)',min_value=.01,max_value=100.,value=1.,step=.25); dv=c2.number_input('Fixed USD DV01 per leg ($/bp)',min_value=1.,value=100.,step=25.); scaled=c3.checkbox('Scale using prior 60 changes / 20-session 95% normal loss estimate')
    budget=nav*risk_pct/100
    with st.expander('Duration, costs and financing assumptions'):
        d1,d2=st.columns(2); ds=d1.number_input('Short modified duration (years)',min_value=.1,value=8.); dl=d2.number_input('Long modified duration (years)',min_value=.1,value=8.)
        d1,d2,d3=st.columns(3); cost=d1.number_input('Round-trip notional cost / leg (bp)',min_value=0.,value=2.); borrow=d2.number_input('Annual short borrow proxy (bp)',min_value=0.,value=25.); funding=d3.number_input('Annual long funding markup (bp)',min_value=0.,value=25.)
    model=st.selectbox('P&L model',MODELS,format_func=MODEL_LABEL.get)
    fx=policy=None; cal=common
    try:
        if model!='rates_only':
            fx,policy=local_inputs(levels,demo); cal=common.loc[common.index.intersection(fx.dropna().index).intersection(policy.dropna().index)]
            st.caption('Carry and FX variants use the joint yield/FX/policy calendar. Spot principal exposure is an independent overlay, not a full currency-hedged funding model.')
        dur={c:8. for c in COUNTRIES}; dur[short]=ds; dur['Germany']=dl; dur['Switzerland']=dl
        result={l:run_pair(cal,changes,short,l,a,b,nav,budget,dv,scaled,dur,cost,borrow,funding,model,fx,policy) for l in ['Germany','Switzerland']}
    except Exception as exc: st.warning(f'Simulation unavailable: {exc}. Try rates only or a longer period.')
    else:
        source_note='Investing.com yields'+('; FRED FX/ECB and BIS SNB (overlays)' if model!='rates_only' else '')
        r=result[long]; m=r['metrics']; size=r['sizing']; path=r['path']
        st.caption(f'Entry {path.index[0].date()} | Exit {path.index[-1].date()} | {len(path)-1} quote intervals | {m["weeks"]} observed weekly risk intervals')
        cards=st.columns(5); cards[0].metric('Net modeled P&L',f'${m["net"]:,.0f}'); cards[1].metric('Return on NAV',f'{m["nav_pct"]:+.2f}%'); cards[2].metric('Return on risk budget',f'{m["budget_pct"]:+.2f}%'); cards[3].metric('Sharpe (ann., time-adjusted)',f'{m["sharpe"]:.3f}' if np.isfinite(m['sharpe']) else 'n/a'); cards[4].metric('Worst loss / budget',f'{100*m["worst_loss"]/budget:.1f}%')
        st.caption(f'Gross notional ${size["gross_usd"]:,.0f} | Return on gross {m["gross_pct"]:+.2f}% | Max drawdown ${m["drawdown"]:,.0f} ({100*m["drawdown"]/budget:.1f}% of budget). Budget is not a stop or loss cap.')
        line(pd.DataFrame({l:v['cum'] for l,v in result.items()}),'Cumulative modeled P&L: same short, alternative long legs','USD')
        line(pd.DataFrame({l:v['dd'] for l,v in result.items()}),'Drawdown from prior peak (including initial zero)','USD')
        comp=pd.DataFrame({l:v['metrics'] for l,v in result.items()}).T
        table(comp[['net','nav_pct','budget_pct','gross_pct','sharpe','drawdown','worst_loss','weeks']].rename(columns={'net':'P&L ($)','nav_pct':'NAV return (%)','budget_pct':'Risk budget return (%)','gross_pct':'Gross return (%)','sharpe':'Sharpe','drawdown':'Max drawdown ($)','worst_loss':'Worst loss ($)'}))
        st.caption('Risk-scaled mode can produce different DV01 sizes for the two long legs; fixed mode isolates benchmark substitution. Sharpe uses all P&L, including entry costs in the first holding interval, and elapsed calendar time per Friday-ending risk interval; minimum eight intervals, zero excess-return hurdle. Approximate annualization.')
        table(pd.DataFrame({l:v['sizing'] for l,v in result.items()}).T)
        parts={'Short rates':path.short_rates.sum(),'Long rates':path.long_rates.sum(),'Execution':path.execution.sum(),'Carry proxy':path.carry.sum() if model!='rates_only' else 0.,'Spot FX overlay':path.spot_overlay.sum() if model==MODELS[2] else 0.}
        bars(pd.DataFrame({'P&L':parts}),f'P&L attribution: short {short} / long {long}','USD')
        st.caption(f'Attribution reconciliation: ${sum(parts.values()):,.2f} vs net ${m["net"]:,.2f}. Weekly P&L sum: ${r["weekly"].sum():,.2f}.')
        st.subheader('Instantaneous yield shock laboratory')
        q1,q2=st.columns(2); sh=q1.slider('Short-leg yield shock (bp)',-150,150,25); lh=q2.slider('Long-leg yield shock (bp)',-150,150,-10)
        pnl=stress_pnl(size['dv01_per_leg'],sh,lh); st.metric('Incremental rates-only shock P&L',f'${pnl:,.0f}',f'{100*pnl/budget:+.1f}% of risk budget',delta_color='off')
        st.caption('Linear DV01 shock, excludes costs, FX, carry and convexity; not a forecast.')
        download(path.assign(cumulative=r['cum'],drawdown=r['dd']),'Download selected trade P&L path','trade')
        source_note='Investing.com daily 10Y benchmark yields'
with tabs[5]:
    st.markdown('''**Data and conventions**

- Parts 1–3 use daily local-currency benchmark yield observations, percentage-point units, and changes in basis points. No forward-filling market yields. Common weekday changes require all five countries on both dates.
- Rolling windows count observations, not calendar days; spreads use strictly earlier observations for their benchmarks.
- Part 4 uses saved same-date and lagged OLS outputs and HAC intervals. Events are descriptive project milestones, not causal estimates. U.S. breakevens are a proxy, not European inflation expectations.
- Part 4B/5 use fixed USD DV01, illustrative durations and execution charges. Carry is a policy-rate proxy; FX is a separate spot-principal overlay. No actual bond pricing, futures conversion factors, repo quotes, FX forwards, margin, convexity or actual fills.
- Sharpe uses the Part 4B elapsed-time estimator across all observed weekly risk intervals; entry costs are assigned to the first holding interval and no P&L is omitted. Sparse quotes and short samples limit inference. A risk budget does not cap losses.
- Research snapshot ends November 23, 2026. Demo mode is explicitly fictional, never substituted for a failed market load.''')
    st.write('**Yield sources**'); st.dataframe(pd.DataFrame({'Country':list(SOURCES),'Provider URL':list(SOURCES.values())}),use_container_width=True)
    st.markdown('Macro sources: [FRED](https://fred.stlouisfed.org/) and [BIS policy rates](https://data.bis.org/topics/CBPOL). Check each provider’s terms before publicly distributing source data, outputs or downloadable datasets. Public deployment should use fictional demo or data you have permission to publish.')
    st.write('**Local inputs:** `data/processed/market/`, `data/macro_raw/`, `outputs/market/part4/`.')
