"""Part 1: local daily 10Y benchmark yield CSVs; no imputation or live scraping."""
from pathlib import Path
from datetime import datetime
import hashlib
import re
import numpy as np
import pandas as pd

COUNTRIES = ['France','Italy','Belgium','Germany','Switzerland']
COLORS = dict(zip(COUNTRIES,['#244D80','#168578','#C58A38','#75569B','#103B49']))
SLUGS = dict(zip(COUNTRIES,['france','italy','belguim','germany','switzerland']))
SOURCES = {c:f'https://www.investing.com/rates-bonds/{s}-10-year-bond-yield-historical-data' for c,s in SLUGS.items()}
START = '2020-01-01'
END = '2026-11-23'  # frozen initial study; deliberately excludes Nov 24 intraday quotes
EVENTS = {'2025-04-02':'Tariff announcement','2025-04-09':'Tariff pause','2026-02-28':'Iran war begins','2026-09-18':'French spread stress','2026-10-22':'French spread surge'}
REGIMES = [
('Long-term baseline',START,END),('Pre-Trump administration','2024-01-01','2025-01-19'),
('Tariff uncertainty','2025-01-20','2025-04-02'),('Liberation Day shock','2025-04-03','2025-04-30'),
('Pre-Iran War','2026-01-01','2026-02-27'),('Initial Iran War shock','2026-03-02','2026-03-31'),
('Post-war onset','2026-03-02',END),('Pre-acute French stress','2026-03-02','2026-05-31'),
('Emerging French stress','2026-06-01','2026-09-17'),('Acute French stress','2026-09-18',END)]
# Same-provider published historical table, accessed 2026-11-24. Not an independent feed.
REFERENCE = {'France':4.872,'Italy':4.407,'Belgium':4.302,'Germany':3.3026,'Switzerland':0.532}
REFERENCE_DATE = '2026-11-20'
DATE_FORMATS = ('%Y-%m-%d','%m/%d/%Y','%m/%d/%y','%b %d, %Y','%B %d, %Y','%b %d %Y','%b %d, %y')

def parse_date(s):
    for fmt in DATE_FORMATS:
        try: return pd.Timestamp(datetime.strptime(str(s).strip(),fmt))
        except ValueError: pass
    raise ValueError(f'Unrecognized date {s!r}; use English US date format or ISO YYYY-MM-DD.')

def parse_yield(s):
    t=str(s).strip().replace('−','-').replace('–','-')
    if t.endswith('%'): t=t[:-1].strip()
    if not re.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)',t):
        raise ValueError(f'Invalid yield {s!r}; use decimal point and percentage units, not a fraction.')
    v=float(t)
    if not -5 <= v <= 20: raise ValueError(f'Yield {v} outside broad plausibility range [-5%, 20%]. Check units or instrument.')
    return v

def read_country(path):
    raw=pd.read_csv(path, dtype=str, keep_default_na=False, encoding='utf-8-sig')
    raw.columns=[str(c).strip().lower() for c in raw.columns]
    value=next((c for c in ('price','close','last close','yield','yield_pct') if c in raw.columns),None)
    if 'date' not in raw or value is None: raise ValueError(f'{path.name}: expected Date and Price (closing yield). Found {list(raw.columns)}')
    dates=raw['date'].map(parse_date)
    # explicit missing values retained; all other nonnumeric values stop the import
    missing=raw[value].str.strip().isin(['','-','—','N/A','n/a','NA','NaN','null'])
    vals=raw[value].where(~missing).map(lambda x: np.nan if pd.isna(x) else parse_yield(x))
    series=pd.Series(vals.to_numpy(dtype=float), index=pd.DatetimeIndex(dates,name='Date'))
    return series

def load_market(folder='data/raw'):
    folder=Path(folder)
    files={c:sorted(p for p in folder.glob('*.csv') if p.stem.lower()==c.lower() or p.stem.lower().startswith(c.lower()+'_')) for c in COUNTRIES}
    absent=[c for c,ps in files.items() if not ps]
    if absent: raise FileNotFoundError('Missing CSV files for: '+', '.join(absent)+f'. Put country-named files in {folder.resolve()}.')
    series={}; records=[]; manifest=[]; flags=[]
    for country, paths in files.items():
        combined=pd.concat([read_country(p) for p in paths])
        duplicate_rows=int(combined.index.duplicated().sum())
        # identical overlap accepted; disagreement is never silently resolved
        conflicting=combined.groupby(level=0).nunique(dropna=True)>1
        if conflicting.any(): raise ValueError(f'{country}: conflicting duplicate yields on {list(conflicting[conflicting].index.strftime("%Y-%m-%d"))[:8]}')
        combined=combined.groupby(level=0).first().sort_index()
        weekend=int((combined.index.dayofweek>=5).sum())
        if weekend: flags.append(f'{country}: {weekend} weekend rows excluded; check source frequency.')
        s=combined.loc[combined.index.dayofweek<5].loc[START:END]
        series[country]=s
        records.append({'Country':country,'Files':len(paths),'Duplicate rows merged':duplicate_rows,'Weekend rows excluded':weekend,'Explicit missing yields':int(s.isna().sum())})
        for p in paths:
            manifest.append({'Country':country,'File':p.name,'SHA256':hashlib.sha256(p.read_bytes()).hexdigest(),'Provider page':SOURCES[country]})
    frame=pd.concat(series,axis=1).sort_index().reindex(columns=COUNTRIES)
    return frame, pd.DataFrame(records).set_index('Country'), pd.DataFrame(manifest),flags

def demo_market():
    dates=pd.bdate_range(START,END,name='Date'); rng=np.random.default_rng(87)
    common=np.cumsum(rng.normal(0,.023,len(dates)))+np.linspace(-.6,2.5,len(dates))
    frame=pd.DataFrame({c:common*(.38 if c=='Switzerland' else 1)+offset+np.cumsum(rng.normal(0,.012,len(dates))) for c,offset in zip(COUNTRIES,[.35,1.1,.5,0,-.4])},index=dates)
    # intentionally missing observations to test alignment; entirely fictional
    frame.loc[dates[75],'France']=np.nan
    records=pd.DataFrame({'Country':COUNTRIES,'Files':0,'Duplicate rows merged':0,'Weekend rows excluded':0,'Explicit missing yields':frame.isna().sum().to_numpy()}).set_index('Country')
    return frame,records,pd.DataFrame(),[]

def audit(frame,records,*,demo=False):
    grid=frame.reindex(pd.bdate_range(START,END,name='Date'))
    checks=records.copy(); blocks=[]; flags=[]; outliers=[]
    for c in COUNTRIES:
        s=grid[c].dropna(); checks.loc[c,'Valid observations']=len(s)
        checks.loc[c,'First date']=s.index.min().strftime('%Y-%m-%d') if len(s) else 'missing'
        checks.loc[c,'Last date']=s.index.max().strftime('%Y-%m-%d') if len(s) else 'missing'
        checks.loc[c,'Weekday coverage %']=round(100*len(s)/len(grid),2)
        checks.loc[c,'Min yield %']=s.min(); checks.loc[c,'Max yield %']=s.max()
        checks.loc[c,'Latest yield %']=s.iloc[-1] if len(s) else np.nan
        if len(s)<.85*len(grid) or not len(s) or s.index.min()>pd.Timestamp(START)+pd.Timedelta(days=10) or s.index.max()<pd.Timestamp(END)-pd.Timedelta(days=7):
            blocks.append(f'{c}: inadequate daily coverage or start/end dates.')
        month=s.resample('MS').count() if len(s) else pd.Series(dtype=float)
        month=month.reindex(pd.date_range(START,pd.Timestamp(END).replace(day=1),freq='MS'),fill_value=0)
        if (month.iloc[:-1]<10).any(): blocks.append(f'{c}: at least one full month has fewer than 10 observations.')
        if not demo:
            v=grid.loc[REFERENCE_DATE,c]; delta=(v-REFERENCE[c])*100
            checks.loc[c,'Nov 20 source check (bp diff)']=delta
            if pd.isna(v) or abs(delta)>1: blocks.append(f'{c}: Nov 20 reference observation missing or differs by >1 bp; check instrument, units or revision.')
        # identify large changes, do not delete genuine extreme moves
        move=s.diff()*100
        for d,v in move[move.abs()>50].items(): outliers.append({'Date':d,'Country':c,'Change since last available quote (bp)':v})
    common=grid.dropna()
    # require both dates to have all five quotes, same previous weekday interval; no fill
    changes=grid.diff().mul(100).dropna()
    if len(common)<.80*len(grid): blocks.append('Joint daily level coverage below 80% of weekdays.')
    if len(changes)<.70*len(grid): blocks.append('Joint one-weekday change coverage below 70%.')
    if outliers: flags.append(f'{len(outliers)} changes exceed 50 bp; manually verify against the source. Retained, not winsorized.')
    regime=pd.DataFrame([{'Regime':name,'Start':a,'End':b,'Common yield dates':len(common.loc[a:b]),'Common change dates':len(changes.loc[a:b])} for name,a,b in REGIMES])
    return grid,common,changes,checks,regime,pd.DataFrame(outliers,columns=['Date','Country','Change since last available quote (bp)']),blocks,flags

def benchmark_spreads(levels, benchmark):
    return levels.drop(columns=benchmark).sub(levels[benchmark],axis=0)*100
