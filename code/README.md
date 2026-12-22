# Research code · Khaled Barazi

| Folder | What it does | Run |
|---|---|---|
| `momentum` | Out-of-sample momentum backtest. SQL builds the monthly returns | `python download_prices.py`, then `python backtest.py prices.csv` |
| `portfolio_lab` | Optimised portfolios against an equal split, 1936 to 2024, with Monte Carlo | `python study.py DATA_FOLDER`, then `python monte_carlo.py DATA_FOLDER` |
| `mule_rings` | Finds money mule rings in made-up payment networks | `python detect.py` |
| `valuation` | NVIDIA and bank valuations, written separately from the Excel models | `python nvda_model.py`, `python bank_models.py` |
| `smoking` | Permutation test and tobacco tax comparison. Original Stata model | `python tax_and_permutation.py` |
| `bonuses` | Smallest detectable effect. Original Stata model | `python detectable_effect.py` |
| `ai_investment` | Cash flow data and an 18-row regression kept as an example of a test that fails | `python panel_regression.py` |

Install with `pip install -r requirements.txt`. Check with `python -m pytest tests`.

## What was and was not rerun
All Python results were run in December 2026. The two Stata files come from the original studies and were not rerun
for this version. Their published estimates are quoted as they were first reported.

## Data
Yahoo Finance prices are downloaded by script. 
The portfolio study expects four files in one folder: `industry10.csv`, `industry49.csv` and `factors.csv` (monthly files from
Kenneth French's data library) and `etf.csv` (daily adjusted closes for the funds listed in `study.py`, plus BIL).
The payment networks are simulated. They contain no real customers.
The survey and trial files are not redistributed. The Stata files expect local copies named
`cchs_pooled_all_rows.dta` and `bonus_trial.dta`.
