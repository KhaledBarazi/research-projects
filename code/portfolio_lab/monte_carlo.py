"""Two simulations for the portfolio lab.

1. Unstable weights. Resample one ten-year window 2,000 times. How much do the "optimal" weights move?
2. Range of outcomes. Resample each rule's actual out-of-sample returns in one-year blocks to see 20-year results.

Run:  python monte_carlo.py DATA_FOLDER
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from optimisers import RULES
from study import WINDOW, load

HERE = Path(__file__).resolve().parent


def block_index(n, length, draws, block, rng):
    starts = rng.integers(0, n, (draws, -(-length // block)))
    return ((starts[..., None] + np.arange(block)) % n).reshape(draws, -1)[:, :length]


def weight_ranges(returns, rf, draws=2000, seed=607):
    x = returns.iloc[-WINDOW:].sub(rf[returns.index[-WINDOW:]], axis=0).to_numpy()
    index = block_index(WINDOW, WINDOW, draws, 6, np.random.default_rng(seed))
    out = {}
    for name in ("Maximum Sharpe", "Minimum variance", "Risk parity"):
        w = np.array([RULES[name](x[i]) for i in index])
        low, mid, high = np.percentile(w, [5, 50, 95], axis=0)
        out[name] = {a: dict(now=float(n), low=float(l), mid=float(m), high=float(h)) for a, n, l, m, h in zip(returns.columns, RULES[name](x), low, mid, high)}
    return out


def outcomes(total, years=20, draws=10_000, seed=607):
    index = block_index(len(total), years * 12, draws, 12, np.random.default_rng(seed))
    out = {}
    for name in total:
        wealth = np.prod(1 + total[name].to_numpy()[index], axis=1)
        out[name] = dict(zip(("p5", "p25", "p50", "p75", "p95"), np.percentile(wealth, [5, 25, 50, 75, 95]).tolist()), loses_money=float((wealth < 1).mean()))
    return out


if __name__ == "__main__":
    returns, rf = load(sys.argv[1])["10 industries"]
    total = pd.read_csv(HERE / "results/returns_10_industries.csv", index_col=0)
    result = dict(weights=weight_ranges(returns, rf), outcomes=outcomes(total))
    (HERE / "results/monte_carlo.json").write_text(json.dumps(result, indent=1))
    for k, v in result["weights"].items():
        print(k, "\n", pd.DataFrame(v).T.round(2).to_string())
    print(pd.DataFrame(result["outcomes"]).T.round(2).to_string())
