"""Reusable Matplotlib charts for macro research. Inputs are never rescaled silently."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import FuncFormatter, PercentFormatter, StrMethodFormatter

PALETTE = ['#103B49', '#244D80', '#168578', '#C58A38', '#75569B', '#64748B']
EVENT_RED = '#C94D4D'
INK = '#172B3A'
MUTED = '#526678'
DEFAULT_AUTHOR = 'Luke Gillespie'
STYLE = {'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.labelcolor': MUTED,
         'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.edgecolor': '#CBD5DB',
         'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
         'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False,
         'axes.grid': False, 'legend.frameon': False, 'axes.prop_cycle': plt.cycler(color=PALETTE)}

def _heading(fig, title, subtitle, source, author):
    fig.text(.09, .95, title, fontsize=19, weight='bold', color=INK, va='top')
    if subtitle:
        fig.text(.09, .884, subtitle, fontsize=10, color=MUTED, va='top')
    fig.add_artist(plt.Line2D([.09,.96],[.073,.073], transform=fig.transFigure, color='#DCE3E8', lw=.8))
    fig.text(.09,.04,f'Data: {source}  |  Research and analysis: {author}', fontsize=8.5, color=MUTED, va='center')

def line_chart(data, *, title, source, subtitle='', author=DEFAULT_AUTHOR,
               unit='number', ylabel=None, events=None, zero_line=False, colors=None):
    """data: Series or DataFrame with datetime index. unit: percent (4.5=4.5%),
    fraction (.045=4.5%), bps, usd, number. events: dict date -> short label.
    Event labels use staggered rows above the axes; dates outside the sample are omitted.
    colors: optional mapping of column names to colors for consistency across charts.
    Returns (fig, ax). Does not mutate input. Missing values remain missing.
    """
    frame = data.to_frame() if isinstance(data,pd.Series) else data.copy()
    frame.index = pd.to_datetime(frame.index)
    frame = frame.sort_index()
    if frame.empty or frame.index.has_duplicates:
        raise ValueError('Supply nonempty data with unique dates.')
    if frame.index.tz is not None:
        frame.index = frame.index.tz_localize(None)
    if unit not in {'percent','fraction','bps','usd','number'}:
        raise ValueError('Unrecognized unit')
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(10,5.8))
        fig.subplots_adjust(left=.09,right=.96,bottom=.17,top=.70 if events else .81)
        _heading(fig,title,subtitle,source,author)
        for i, col in enumerate(frame.columns):
            ax.plot(frame.index,frame[col],label=str(col),lw=2.0,color=(colors or {}).get(col, PALETTE[i%len(PALETTE)]))
        ax.grid(axis='y',color='#DCE3E8',linewidth=.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis='both',length=0,pad=7)
        if unit=='percent': ax.yaxis.set_major_formatter(PercentFormatter(xmax=100,decimals=1))
        elif unit=='fraction': ax.yaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=1))
        elif unit=='bps': ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
        elif unit=='usd': ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_: f'${x:,.0f}' if x>=0 else f'−${abs(x):,.0f}'))
        if ylabel: ax.set_ylabel(ylabel)
        elif unit=='bps': ax.set_ylabel('Basis points')
        if zero_line: ax.axhline(0,color='#8494A3',lw=.9,zorder=1)
        locator=mdates.AutoDateLocator(minticks=4,maxticks=8)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        ax.margins(x=.035)
        if len(frame.columns)>1:
            ax.legend(loc='upper left',bbox_to_anchor=(0, -.11),ncol=min(5,len(frame.columns)), fontsize=9, borderaxespad=0)
            fig.subplots_adjust(bottom=.22)
        if events:
            chosen=sorted((pd.Timestamp(d).tz_localize(None) if pd.Timestamp(d).tzinfo else pd.Timestamp(d),str(label)) for d,label in events.items())
            chosen=[(d,label) for d,label in chosen if frame.index.min()<=d<=frame.index.max()]
            # Stagger labels; for crowded event calendars, use a wider time slice or fewer events.
            for i,(date,label) in enumerate(chosen):
                ax.axvline(date,color=EVENT_RED,ls=':',lw=1.5,alpha=.95,zorder=2)
                ax.annotate(f'{date:%b %d, %Y}\n{label}',xy=(date,1),xycoords=('data','axes fraction'),
                            xytext=(0,8+23*(i%2)),textcoords='offset points',ha='center',va='bottom',
                            fontsize=8,color=EVENT_RED,weight='medium',annotation_clip=False)
        return fig,ax

def correlation_heatmap(changes, *, title, source, subtitle='', author=DEFAULT_AUTHOR, min_periods=20):
    """Pearson correlations of user-supplied changes/returns; pairwise complete rows.
    Returns (fig, ax, correlation matrix). Missing/insufficient values are marked n/a.
    """
    corr=changes.corr(min_periods=min_periods)
    if corr.empty: raise ValueError('Provide numeric columns.')
    with plt.rc_context(STYLE):
        fig,ax=plt.subplots(figsize=(9,6.5))
        fig.subplots_adjust(left=.20,right=.86,top=.80,bottom=.17)
        _heading(fig,title,subtitle,source,author)
        cmap=plt.get_cmap('RdBu').copy(); cmap.set_bad('#E4E8EB')
        image=ax.imshow(corr.to_numpy(),vmin=-1,vmax=1,cmap=cmap)
        ax.set_xticks(range(len(corr)),corr.columns,rotation=25,ha='right')
        ax.set_yticks(range(len(corr)),corr.index)
        ax.tick_params(length=0)
        for i in range(len(corr)):
            for j in range(len(corr)):
                v=corr.iloc[i,j]
                ax.text(j,i,'n/a' if pd.isna(v) else f'{v:.2f}',ha='center',va='center',fontsize=10,
                        color='white' if pd.notna(v) and abs(v)>.65 else INK)
        cb=fig.colorbar(image,ax=ax,fraction=.046,pad=.04); cb.set_label('Pearson correlation'); cb.outline.set_visible(False)
        return fig,ax,corr

def export_chart(fig, filename, *, dpi=300, svg=True):
    """Save PNG (default 300 dpi) plus optional editable vector SVG. Returns paths."""
    path=Path(filename)
    if path.suffix.lower() in {'.png','.svg'}: path=path.with_suffix('')
    path.parent.mkdir(parents=True,exist_ok=True)
    png=path.with_suffix('.png'); fig.savefig(png,dpi=dpi,facecolor='white')
    paths=[png]
    if svg:
        vector=path.with_suffix('.svg'); fig.savefig(vector,facecolor='white'); paths.append(vector)
    return paths
