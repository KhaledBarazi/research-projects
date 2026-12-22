"""Does an optimised portfolio beat an equal split once it meets new data?

Every month: estimate from the past window only, set weights, hold for the next month, pay for the trades.

Run:  python study.py DATA_FOLDER        (see README for the files it expects)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from optimisers import RULES

HERE = Path(__file__).resolve().parent
COST = .0010                 # 0.10% of the value traded
WINDOW = 120                 # ten years of monthly data
ASSETS = "SPY IWM EFA EEM VNQ TLT IEF LQD HYG TIP GLD DBC".split()


def french(path, rf):
    """First block of a Kenneth French file: value-weighted monthly returns, in per cent."""
    rows, header = [], None
    for line in Path(path).read_text().splitlines():
        cells = [c.strip() for c in line.split(",")]
        if header is None and len(cells) > 8 and cells[1] and not cells[0].isdigit():
            header = cells[1:]
        elif header and len(cells[0]) == 6 and cells[0].isdigit():
            if rows and int(cells[0]) <= rows[-1][0]:
                break
            rows.append([int(cells[0]), *map(float, cells[1:])])
        elif rows:
            break
    table = pd.DataFrame(rows, columns=["month", *header]).set_index("month")
    table = table.where(table > -99) / 100
    table.index = [f"{m // 100}-{m % 100:02d}" for m in table.index]
    common = table.index.intersection(rf.index)
    return table.loc[common].dropna(), rf[common]


def load(folder):
    folder = Path(folder)
    rf = []
    for line in (folder / "factors.csv").read_text().splitlines():
        cells = [c.strip() for c in line.split(",")]
        if len(cells) == 5 and len(cells[0]) == 6 and cells[0].isdigit():
            rf.append((f"{cells[0][:4]}-{cells[0][4:]}", float(cells[4]) / 100))
    rf = pd.Series(dict(rf))
    prices = pd.read_csv(folder / "etf.csv", index_col=0)
    monthly = prices.groupby(prices.index.str[:7]).last().pct_change(fill_method=None)
    funds = monthly[ASSETS + ["BIL"]].loc["2007-06":"2026-11"].dropna()
    return {"10 industries": french(folder / "industry10.csv", rf), "49 industries": french(folder / "industry49.csv", rf),
            "12 funds": (funds[ASSETS], funds["BIL"])}


def backtest(returns, rf, rule, window=WINDOW, cost=COST):
    """Returns after costs, turnover, and the yearly Sharpe ratio each estimate promised."""
    R, F = returns.to_numpy(), rf[returns.index].to_numpy()
    held, out = None, []
    for t in range(window, len(R)):
        past = R[t - window:t] - F[t - window:t, None]
        w = rule(past)
        trade = np.abs(w - held).sum() if held is not None else 1.0
        inside = past @ w
        gross = R[t] @ w
        out.append((gross - cost * trade - F[t], trade, inside.mean() / inside.std(ddof=1) * 12 ** .5, gross - cost * trade, w.max()))
        held = w * (1 + R[t]) / (1 + gross)
    return pd.DataFrame(out, index=returns.index[window:], columns=["excess", "turnover", "promised", "total", "largest"])


def sharpe(x):
    return x.mean() / x.std(ddof=1) * 12 ** .5


def sharpe_gap(a, b, draws=10_000, block=12, seed=607):
    """Paired circular block bootstrap. Months stay together, so shared market moves cancel out."""
    rng, n = np.random.default_rng(seed), len(a)
    starts = rng.integers(0, n, (draws, -(-n // block)))
    index = ((starts[..., None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]
    s = lambda v: v.mean(-1) / v.std(-1, ddof=1) * 12 ** .5
    gaps = s(a[index]) - s(b[index])
    actual = s(a) - s(b)
    p = (1 + (np.abs(gaps - actual) >= abs(actual)).sum()) / (draws + 1)     # centred on no difference
    return actual, np.percentile(gaps, [2.5, 97.5]), p


def holm(p):
    order = np.argsort(p)
    adjusted, running = np.empty(len(p)), 0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adjusted[i] = min(running, 1)
    return adjusted


def summarise(runs):
    base = runs["Equal weight"].excess.to_numpy()
    rows, ps = {}, []
    for name, r in runs.items():
        wealth = (1 + r.total).cumprod()
        rows[name] = dict(months=len(r), sharpe=sharpe(r.excess), promised=r.promised.mean(), annual_return=wealth.iloc[-1] ** (12 / len(r)) - 1,
                          volatility=r.total.std() * 12 ** .5, max_drawdown=(wealth / wealth.cummax().clip(lower=1) - 1).min(),
                          turnover=r.turnover.iloc[1:].mean() * 12, largest=r.largest.mean())
        if name != "Equal weight":
            gap, (low, high), p = sharpe_gap(r.excess.to_numpy(), base)
            rows[name].update(gap=gap, low=low, high=high, p=p)
            ps.append(p)
    for name, p in zip(list(runs)[1:], holm(np.array(ps))):
        rows[name]["p_holm"] = p
    return rows


def main(folder):
    data, out = load(folder), {}
    results = HERE / "results"
    results.mkdir(exist_ok=True)
    for name, (returns, rf) in data.items():
        window = 60 if name == "12 funds" else WINDOW
        runs = {k: backtest(returns, rf, f, window) for k, f in RULES.items()}
        out[name] = dict(first=runs["Equal weight"].index[0], last=returns.index[-1], window=window, rules=summarise(runs))
        pd.DataFrame({k: r.total for k, r in runs.items()}).to_csv(results / f"returns_{name.replace(' ', '_')}.csv", float_format="%.6f")
        if name == "10 industries":
            eras = [("1936-07", "1959-12"), ("1960-01", "1979-12"), ("1980-01", "1999-12"), ("2000-01", "2024-12")]
            out["eras"] = {f"{a[:4]}-{b[:4]}": {k: sharpe(r.excess.loc[a:b]) for k, r in runs.items()} for a, b in eras}
            out["windows"] = {str(w): {k: sharpe(backtest(returns, rf, f, w).excess.loc["1946-07":]) for k, f in RULES.items()} for w in (60, 120, 240)}
            out["costs"] = {str(int(c * 1e4)): {k: sharpe(backtest(returns, rf, f, cost=c).excess) for k, f in RULES.items()} for c in (0, .001, .0025, .005)}
        print(name, out[name]["first"], out[name]["last"])
        print(pd.DataFrame(out[name]["rules"]).T.round(3).to_string())
    (results / "summary.json").write_text(json.dumps(out, indent=1, default=float))
    for k in ("eras", "windows", "costs"):
        print(k, "\n", pd.DataFrame(out[k]).round(2).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
