# European Sovereign Bond Stress Regimes: France, Italy, Belgium, Germany, and Switzerland

**Independent investment research | Global macro | Sovereign rates | Python**

An empirical investigation of how five European sovereign bond markets co-move across tariff, geopolitical and fiscal stress regimes. The project compares Germany and Switzerland as alternative long legs for hypothetical sovereign relative-value positions.

**Interactive Research Dashboard:** [Launch Streamlit Application](https://european-sovereign-bond-stress.streamlit.app/)

### Research scope

Historical snapshot: January 2020–November 23, 2026; 1,743 aligned yield dates and 1,704 aligned daily yield changes. The dashboard uses the frozen local snapshot, not a live feed.

| Stage | Research |
|---|---|
| 1 | Yield data collection, validation and benchmark spreads |
| 2 | Regime correlations, matched event windows and volatility |
| 3 | 30/60/90/252-observation rolling correlations, z-scores and percentiles |
| 4 | Macro-factor OLS, HAC intervals, rolling sensitivities and event studies |
| 4B | DV01-matched relative-value modeling, carry/FX overlays, drawdowns and risk sizing |
| 5 | Interactive Streamlit research terminal with six tabs and a trade simulator |

### Selected findings

In the supplied sample, France–Germany daily yield-change correlation declined from 0.92 in the pre-acute French stress regime to 0.49 during acute stress; France–Switzerland declined from 0.66 to 0.31. These are descriptive estimates, not causal or statistically established structural breaks.

The fixed-DV01 rates-only model (less illustrative execution costs) from January 2025 through November 23, 2026 produces the following hypothetical outcomes. Each trade is separate, with USD 100/bp DV01 per leg, USD 1 million reference NAV, and USD 10,000 illustrative risk budget.

| Short / long | Return on NAV | Return on risk budget | Time-adjusted annualized Sharpe |
|---|---:|---:|---:|
| France / Germany | +0.63% | +63.49% | 0.716 |
| France / Switzerland | +1.21% | +120.70% | 0.990 |
| Italy / Germany | -0.11% | -11.11% | -0.144 |
| Italy / Switzerland | +0.46% | +46.10% | 0.393 |
| Belgium / Germany | +0.33% | +32.79% | 0.516 |
| Belgium / Switzerland | +0.90% | +90.00% | 0.865 |

Switzerland outperformed Germany as the long leg across these fixed-DV01 comparisons over the selected sample, but not in every subperiod. The rates-only model is not actual bond total-return performance. Carry and spot FX overlays are approximations; the model excludes actual repo/forward pricing, convexity and actual fills. A risk budget is not a loss cap.

### Run locally

Use Python 3.12 in a dedicated environment and run from the project root:

```bash
python -m pip install -r requirements.txt
python part5_smoke_test.py
python part5_smoke_test.py --market
python -m streamlit run sovereign_dashboard.py
```

For Streamlit Community Cloud, the entry point is `sovereign_dashboard.py`, branch `main`, Python 3.12, and the consolidated root `requirements.txt`. The app has a clearly labeled fictional mode if the market files are not present. Public distribution of provider data and derived outputs requires checking the relevant source permissions; this project package does not grant those permissions. See [Part 5 guide](PART5_README.md).

### Reproduce the research

Open `01_sovereign_yields.ipynb` in JupyterLab. Install dependencies before running cells. The notebook runs Parts 1–4B in order; the Streamlit app is launched separately. The final notebook check reconciles P&L and Sharpe direction.


## Part 1 — Historical data collection and validation
Open `01_sovereign_yields.ipynb` in JupyterLab with the project folder as its working directory. Install dependencies if needed: `python -m pip install -r requirements.txt` in your activated finance environment. The chart template `macro_charts.py` is included.

### Get the data
Use the English-language Investing.com daily historical yield pages:
- [France](https://www.investing.com/rates-bonds/france-10-year-bond-yield-historical-data) → `france.csv`
- [Italy](https://www.investing.com/rates-bonds/italy-10-year-bond-yield-historical-data) → `italy.csv`
- [Belgium](https://www.investing.com/rates-bonds/belguim-10-year-bond-yield-historical-data) → `belgium.csv` (provider URL spelling is intentional)
- [Germany](https://www.investing.com/rates-bonds/germany-10-year-bond-yield-historical-data) → `germany.csv`
- [Switzerland](https://www.investing.com/rates-bonds/switzerland-10-year-bond-yield-historical-data) → `switzerland.csv`

Select Daily and January 1, 2020–November 23, 2026. Download CSV if available; registration may be required. Save files in `data/raw`. If a single export is limited, use yearly chunks named `france_2020.csv`, etc. Do not change their Date/Price values. Use English US/ISO dates and decimal points. A row's Price is the historical closing yield in percentage units, not a bond price or a decimal fraction. The notebook defaults to market mode and stops if any file is missing. It has an explicitly fictional demo mode to test software without market data.

### Methodology and audit
The frozen initial sample excludes November 24 to avoid partial quotes. Audit reports cover date range, data density, duplicate conflicts, missing observations, extreme moves, per-regime observation counts and source fingerprints. Same-provider November 20 reference observations are a spot check, not independent verification. Daily changes use consecutive weekdays with complete observations for all five countries; holidays and missing quotes may reduce sample size. Missing observations are never forward-filled. Germany and Switzerland serve as separate benchmarks; EUR/CHF spreads incorporate different currency and monetary policy regimes, not just credit risk. No actual bond total returns or position P&L are estimated.

### Event markers
- April 2 and April 9, 2025: tariff announcement and pause (US Senate tariff timeline: https://www.sbc.senate.gov/public/_cache/files/a/7/a760a470-5f3b-40ca-b728-634359e07490/DB068FE37D91B435A2A5129F16312542E67F495E3EE68150167EF9FCC14ADE1A.the-trump-tariffs-a-small-business-crisis.pdf).
- February 28, 2026: Iran war onset (CRS report R48887: https://www.everycrsreport.com/reports/R48887.html).
- September 18, 2026: French spread stress (Reuters: https://www.reuters.com/business/finance/why-frances-budget-problems-have-driven-its-bond-risk-premium-2012-highs-2026-09-18/).
- October 22, 2026: French spread surge (Reuters: https://www.reuters.com/world/europe/french-debt-risk-premium-reaches-euro-zone-sovereign-crisis-levels-2026-10-22/).
Regime windows are research choices, not structural break estimates. The French fiscal stress predates 2026; the labels refer to selected phases of the recent escalation. Some regimes overlap by design.

### Run
Use Run → Run All Cells. Output folders `outputs/market` and `data/processed/market` contain charts and validated research inputs. Demo outputs are separate. Check all flags and the source values before treating charts as findings. Review provider terms before public redistribution; keep downloaded data and derived outputs local unless permitted. Clear notebook outputs before public commit if they contain restricted data. `.gitignore` helps only for Git tracking, not manual uploads. Research code can be shared separately.
