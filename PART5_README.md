# Part 5 | European Sovereign Bond Stress Regimes

Interactive Streamlit application. This is an **add-on**, not a replacement for Parts 1–4B.

## Install and run (Windows Anaconda Prompt)

1. Extract the Part 5 zip. Copy all four Python/requirements files plus this guide into the existing project folder containing `01_sovereign_yields.ipynb`, `bond_data.py`, `macro_charts.py`, `correlation_regime_analysis.py`, `rolling_correlations_spreads.py`, `macro_factor_event_study.py`, and `sovereign_rv_backtest.py`. Keep the existing `data` and `outputs` folders. Do not replace earlier scripts or notebooks.
2. Open a **new** Anaconda Prompt (leave JupyterLab's prompt open).
3. Run the commands one at a time:

```bat
conda activate finance
cd /d "%USERPROFILE%\Downloads\European_Bonds_Part1\European_Bonds_Part1"
python -m pip install -r requirements.txt
python part5_smoke_test.py
python part5_smoke_test.py --market
python -m streamlit run sovereign_dashboard.py --server.port 8502
```

If the market test fails because the Part 4 macro caches are absent, the rates-only dashboard still works. In the browser use http://localhost:8502. Keep this second prompt open. In Jupyter the equivalent for launching the app is not `%run`; use the separate terminal above. No source downloads are performed by this dashboard.

## Six tabs

1. Sovereign overview: aligned snapshot, local yield history, benchmark spreads.
2. Correlation regimes: readable grouped bars, sample counts, full selected-pair matrix.
3. Rolling analytics: 30/60/90/252 observations, spread bands, z-scores and percentiles, including expanding history.
4. Macro factors & events: saved Part 4 regressions, HAC intervals, R², French-stress incremental R², policy rates, and event paths. Regime controls in this tab are independent of the custom sidebar date range. Run Part 4 again if the output CSVs are missing or stale.
5. RV trade simulator: short France/Italy/Belgium vs Germany/Switzerland, fixed or prior-risk-scaled USD DV01, editable NAV/risk/duration/cost inputs, rates-only or carry/spot overlays, P&L, drawdowns, attribution, shock laboratory and CSV export. Sharpe uses the same elapsed-time adjusted estimator as Part 4B, with all P&L included. Risk-scaled size uses 60 prior aligned changes, 20-session 95% normal quantile; not a loss cap.
6. Data & methodology: assumptions and limitations.

Local market inputs: `data/processed/market/yields_pct.csv`, `daily_yield_changes_bp.csv`; macro caches in `data/macro_raw/`; Part 4 tables in `outputs/market/part4/`. Historical data ends Nov 23, 2026. Keep these files local unless redistribution is permitted. The app does not fetch fresh data. Demo uses the earlier project’s explicitly fictional data and synthetic macro inputs; macro overlay demo and regression demo are separate fictional series for software testing. If local market inputs are missing, the sidebar offers the explicitly labeled demo; a failed market validation does not silently fall back.

## Publication and validation

Do not deploy the local raw or processed market data, outputs, notebook cell outputs, or downloadable source-derived series publicly without checking provider permissions. For a public code/demo version, use fictional data and include all the existing imported Python modules and the Part 5 app; use the consolidated `requirements.txt` for Streamlit Community Cloud. No claim of executable bond returns, causal inference or real trade results. Review Part 4B's separately saved summary tables for the corrected all-weeks risk methodology before publishing.
