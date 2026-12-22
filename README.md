# Research projects

Equity research, quantitative research and policy studies by Khaled Barazi, MA Economics candidate at the University of Waterloo.

| Project | Finding | Report | Model or code |
|---|---|---|---|
| **Portfolio lab** | Over 88 years, a textbook optimiser expected a Sharpe ratio of 0.85 and delivered 0.49. An equal split delivered 0.57 | [PDF](reports/Portfolio_Lab.pdf) | [Code](code/portfolio_lab) |
| **NVIDIA valuation** | Neutral. $134 a share against a $141 price on December 21, 2026 | [PDF](reports/NVDA_Research.pdf) | [Excel](models/NVDA_Research.xlsx) · [Code](code/valuation) |
| **Money mule rings** | 82% of reviews find a mule on familiar ring styles, 39% on a new one, 87% after retraining. Simulated data | [PDF](reports/Mule_Rings.pdf) | [Code](code/mule_rings) |
| **Momentum backtest** | The best of 24 rules before 2015 ranked 21st afterwards | [PDF](reports/Momentum_Backtest.pdf) | [Code and SQL](code/momentum) |
| **TD Bank** | Underweight. 5.7% expected return against a 9.5% hurdle | [PDF](reports/TD_Memo.pdf) | [Excel](models/TD_Model.xlsx) · [Slides](slides/TD_Pitch.pdf) |
| **AI investment race** | Five firms have signed $1.28tn of leases that have not started | [PDF](reports/AI_Investment_Race.pdf) | [Data and code](code/ai_investment) · [Slides](slides/AI_Briefing.pdf) |
| **Royal Bank of Canada** | Neutral. Three methods give C$237 to C$249 against a C$258 price | [PDF](reports/RBC_Valuation.pdf) | [Excel](models/RBC_Model.xlsx) · [Code](code/valuation) |
| **Smoking bans in Canada** | A 1.07 point fall in smoking, with tobacco taxes as a likely confounder | [PDF](reports/Canadian_Smoking_Bans.pdf) | [Code](code/smoking) |
| **Reemployment bonuses** | An effect too small to pay for itself | [PDF](reports/Reemployment_Bonuses.pdf) | [Code](code/bonuses) |
| **Chart levels test** | Support and resistance levels held no more often than random lines | [PDF](reports/Chart_Levels_Test.pdf) | [Code](https://github.com/KhaledBarazi/equity-terminal/blob/main/equity-terminal/tools/validate.py) |

The [equity research terminal](https://khaled-equity-terminal.streamlit.app/) has its own [repository](https://github.com/KhaledBarazi/equity-terminal).

## Run the code
```
cd code
pip install -r requirements.txt
python -m pytest tests
```
[code/README.md](code/README.md) explains each folder, its data and what was rerun.

These are student studies. Nothing here is investment advice.
