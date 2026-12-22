"""Does momentum survive costs, out of sample?

Rules fixed before looking at the test period
  Universe     18 liquid ETFs covering equities, sectors, bonds, gold, commodities and property
  Development  returns through December 2014 (choose one configuration out of 24)
  Test         January 2015 to November 2026 (evaluate that configuration once)
  Trading      signal uses month-end data, held for the NEXT month, cost charged on turnover

Run:  python backtest.py prices.csv
"""
import json
import re
import sqlite3
import sys
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
UNIVERSE = "SPY IWM EFA EEM XLB XLE XLF XLI XLK XLP XLU XLV XLY TLT IEF LQD GLD VNQ".split()
CASH = "SHY"                 # short Treasuries stand in for cash
SPLIT = "2014-12"            # last development month
LAST = "2026-11"             # last complete month
COST = 0.0010                # 10 basis points of traded value
GRID = list(product([3, 6, 9, 12], [0, 1], [4, 6, 9]))   # lookback, skipped months, funds held


def load_queries(path=HERE / "queries.sql"):
    parts = re.split(r"-- name: (\w+)\n", path.read_text())
    return dict(zip(parts[1::2], parts[2::2]))


def monthly_returns(csv_path):
    """Load daily prices into SQLite and let SQL build the month-end return table."""
    sql = load_queries()
    wide = pd.read_csv(csv_path, index_col=0)[UNIVERSE + [CASH]]
    long = wide.rename_axis("day").reset_index().melt("day", var_name="ticker", value_name="close").dropna()
    with sqlite3.connect(":memory:") as db:
        db.executescript(sql["schema"])
        db.executemany("INSERT INTO prices VALUES (?, ?, ?)", long.itertuples(index=False))
        coverage = pd.read_sql(sql["coverage"], db)
        returns = pd.read_sql(sql["month_end_returns"], db)
    table = returns.pivot(index="month", columns="ticker", values="ret").loc[:LAST]
    return table.dropna(), coverage


def momentum(returns, lookback, skip):
    """Compounded return over `lookback` months, ending `skip` months before the signal date."""
    return (1 + returns).rolling(lookback).apply(np.prod, raw=True).shift(skip) - 1


def run(returns, lookback, skip, held, cost=COST):
    """Equal-weight the strongest funds. A fund must also beat cash, otherwise its slot stays in cash."""
    risky, cash = returns[UNIVERSE], returns[CASH]
    score = momentum(risky, lookback, skip)
    hurdle = momentum(returns[[CASH]], lookback, skip)[CASH]
    picks = score.rank(axis=1, ascending=False).le(held) & score.gt(hurdle, axis=0)
    weights = (picks / held).shift(1)                       # decided last month, earned this month
    weights = weights[score[UNIVERSE[0]].shift(1).notna()]
    gross = (weights * risky.loc[weights.index]).sum(axis=1) + (1 - weights.sum(axis=1)) * cash[weights.index]
    drifted = (weights * (1 + risky.loc[weights.index])).div(1 + gross, axis=0).shift(1).fillna(0)
    turnover = (weights - drifted).abs().sum(axis=1)
    return gross - cost * turnover, turnover, weights


def equal_weight(returns, cost=COST):
    r = returns[UNIVERSE]
    gross = r.mean(axis=1)
    w = 1 / len(UNIVERSE)
    drift = (w * (1 + r)).div(1 + gross, axis=0)
    return gross - cost * (drift - w).abs().sum(axis=1).shift(1).fillna(0)


def describe(x, cash):
    ex = x - cash.loc[x.index]
    wealth = (1 + x).cumprod()
    tail = np.sort(x)[: max(1, int(.05 * len(x)))]
    return dict(months=len(x), annual_return=wealth.iloc[-1] ** (12 / len(x)) - 1, volatility=x.std() * 12 ** .5,
                sharpe=ex.mean() / ex.std() * 12 ** .5, max_drawdown=(wealth / wealth.cummax().clip(lower=1) - 1).min(),
                worst_month=x.min(), expected_shortfall_95=tail.mean())


def newey_west(y, X, lags=6):
    X = np.column_stack([np.ones(len(y)), X])
    b = np.linalg.solve(X.T @ X, X.T @ y)
    u = (y - X @ b)[:, None] * X
    S = u.T @ u
    for k in range(1, lags + 1):
        G = u[k:].T @ u[:-k]
        S += (1 - k / (lags + 1)) * (G + G.T)
    inv = np.linalg.inv(X.T @ X)
    return b, np.sqrt(np.diag(inv @ S @ inv))


def deflated_sharpe(x, trial_sharpes):
    """Bailey and Lopez de Prado (2014). Monthly Sharpe ratios throughout."""
    n, T = len(trial_sharpes), len(x)
    sr = x.mean() / x.std()
    euler = 0.5772156649
    hurdle = np.std(trial_sharpes, ddof=1) * ((1 - euler) * stats.norm.ppf(1 - 1 / n) + euler * stats.norm.ppf(1 - 1 / (n * np.e)))
    spread = np.sqrt(1 - stats.skew(x) * sr + (stats.kurtosis(x, fisher=False) - 1) / 4 * sr ** 2)
    return stats.norm.cdf((sr - hurdle) * np.sqrt(T - 1) / spread), hurdle


def overfit_probability(matrix, blocks=10):
    """Share of balanced splits where the in-sample winner lands in the bottom half out of sample."""
    parts = np.array_split(np.arange(len(matrix)), blocks)
    sharpe = lambda m: m.mean(0) / m.std(0)
    low = []
    for chosen in combinations(range(blocks), blocks // 2):
        a = np.concatenate([parts[i] for i in chosen])
        b = np.concatenate([parts[i] for i in range(blocks) if i not in chosen])
        best = sharpe(matrix[a]).argmax()
        low.append(stats.rankdata(sharpe(matrix[b]))[best] / (matrix.shape[1] + 1) < .5)
    return float(np.mean(low)), len(low)


def bootstrap_gap(a, b, cash, draws=5000, block=6, seed=607):
    """Stationary-length block bootstrap for the difference in annual Sharpe ratios."""
    rng = np.random.default_rng(seed)
    A, B, n = (a - cash).to_numpy(), (b - cash).to_numpy(), len(a)
    s = lambda v: v.mean(-1) / v.std(-1, ddof=1) * 12 ** .5
    starts = rng.integers(0, n, (draws, int(np.ceil(n / block))))
    idx = ((starts[..., None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]
    return s(A) - s(B), np.percentile(s(A[idx]) - s(B[idx]), [2.5, 97.5])


def ridge_forecast(returns, penalty=10.0, first="2010-01"):
    """Expanding-window ridge forecast of next month's return for each fund, from four past-return features."""
    r = returns[UNIVERSE]
    raw = {"m1": r, "m3": momentum(r, 3, 0), "m12": momentum(r, 12, 1), "vol": r.rolling(12).std()}
    feats = pd.concat({k: v.sub(v.mean(axis=1), axis=0).div(v.std(axis=1), axis=0) for k, v in raw.items()}, axis=1)
    target = r.sub(r.mean(axis=1), axis=0).shift(-1)
    months = [m for m in r.index if m >= first and m < r.index[-1]]
    rows = []
    for m in months:
        past = [p for p in r.index if p < m and not feats.loc[p].isna().any()]   # targets known by month m
        X = np.concatenate([np.column_stack([feats.loc[p, k][UNIVERSE] for k in raw]) for p in past])
        y = np.concatenate([target.loc[p, UNIVERSE] for p in past])
        beta = np.linalg.solve(X.T @ X + penalty * np.eye(4), X.T @ y)
        now = np.column_stack([feats.loc[m, k][UNIVERSE] for k in raw]) @ beta
        real = target.loc[m, UNIVERSE].to_numpy(float)
        rows.append((r.index[r.index.get_loc(m) + 1], stats.spearmanr(now, real)[0], ((real - now) ** 2).sum(), (real ** 2).sum()))
    return pd.DataFrame(rows, columns=["month", "ic", "sse", "sst"]).set_index("month")


def main(csv_path):
    returns, coverage = monthly_returns(csv_path)
    cash = returns[CASH]
    results = {g: run(returns, *g)[0] for g in GRID}
    start = max(x.index[0] for x in results.values())
    matrix = pd.DataFrame(results).loc[start:]
    dev = matrix.loc[:SPLIT]
    sharpes = dev.sub(cash.loc[dev.index], axis=0).pipe(lambda d: d.mean() / d.std())
    best = sharpes.idxmax()

    test_months = matrix.loc[SPLIT:].index[1:]
    bench = equal_weight(returns)
    chosen, turnover, weights = run(returns, *best)
    test, eq, spy = chosen[test_months], bench[test_months], returns.SPY[test_months]
    test_all = matrix.loc[test_months].sub(cash[test_months], axis=0).pipe(lambda d: d.mean() / d.std() * 12 ** .5)
    ex = (test - cash[test_months])
    b, se = newey_west(ex.to_numpy(), np.column_stack([(spy - cash[test_months]), returns.TLT[test_months] - cash[test_months]]))
    gap, ci = bootstrap_gap(test, eq, cash[test_months])
    dsr, hurdle = deflated_sharpe((dev[best] - cash[dev.index]).to_numpy(), sharpes.to_numpy())
    pbo, splits = overfit_probability(matrix.sub(cash.loc[matrix.index], axis=0).to_numpy())
    ridge = ridge_forecast(returns)
    ridge_test = ridge.loc[test_months[0]:]
    ic = ridge_test.ic
    out = dict(
        first_month=matrix.index[0], split=SPLIT, test=[test_months[0], test_months[-1]], configurations=len(GRID),
        chosen=dict(zip(["lookback", "skip", "held"], map(int, best))),
        development={k: describe(v, cash) for k, v in dict(momentum=dev[best], equal_weight=bench[dev.index], spy=returns.SPY[dev.index]).items()},
        test_period={k: describe(v, cash) for k, v in dict(momentum=test, equal_weight=eq, spy=spy).items()},
        grid_test_sharpe=dict(min=test_all.min(), median=test_all.median(), max=test_all.max(), chosen=test_all[best], chosen_rank=int(test_all.rank(ascending=False)[best])),
        sharpe_gap_vs_equal_weight=dict(gap=gap, low=ci[0], high=ci[1]),
        regression=dict(alpha_annual=b[0] * 12, alpha_se=se[0] * 12, alpha_t=b[0] / se[0], beta_spy=b[1], beta_tlt=b[2]),
        deflated_sharpe_dev=dsr, deflated_hurdle_annual=hurdle * 12 ** .5, overfit_probability=pbo, overfit_splits=splits,
        turnover_annual=turnover[test_months].mean() * 12,
        cost_sensitivity={str(int(c * 1e4)): describe(run(returns, *best, cost=c)[0][test_months], cash)["sharpe"] for c in (0, .0005, .001, .002, .005)},
        average_cash_share=float(1 - weights.loc[test_months].sum(axis=1).mean()),
        ridge=dict(months=len(ic), mean_ic=ic.mean(), ic_t=ic.mean() / ic.std() * len(ic) ** .5, r2=1 - ridge_test.sse.sum() / ridge_test.sst.sum()),
    )
    folder = HERE / "results"
    folder.mkdir(exist_ok=True)
    clean = lambda o: {k: clean(v) for k, v in o.items()} if isinstance(o, dict) else [clean(v) for v in o] if isinstance(o, (list, tuple)) else round(float(o), 6) if isinstance(o, (float, np.floating)) else o
    (folder / "summary.json").write_text(json.dumps(clean(out), indent=2))
    pd.DataFrame(dict(momentum=test, equal_weight=eq, spy=spy, cash=cash[test_months])).to_csv(folder / "test_returns.csv", float_format="%.6f")
    pd.DataFrame([(*g, sharpes[g] * 12 ** .5, test_all[g]) for g in GRID], columns=["lookback", "skip", "held", "dev_sharpe", "test_sharpe"]).to_csv(folder / "grid.csv", index=False, float_format="%.4f")
    coverage.to_csv(folder / "coverage.csv", index=False)
    print(json.dumps(clean(out), indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
