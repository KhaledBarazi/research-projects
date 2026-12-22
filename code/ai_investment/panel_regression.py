"""The 18-row regression kept as an example of a test that fails.

Relates each firm's spending (over opening assets) to its rival's spending a year earlier, with firm and year
effects. Drops one firm at a time to show how unstable the answer is. Do not draw conclusions from it.
"""
from pathlib import Path

import numpy as np
import pandas as pd

TERMS = ["lagcash", "lagq", "lagleverage", "lagpeer"]


def fit(data):
    dummies = [pd.get_dummies(data[c], drop_first=True) for c in ("firm", "year")]
    X = np.column_stack([np.ones(len(data)), data[TERMS], *dummies]).astype(float)
    y = data.rate.to_numpy()
    inverse = np.linalg.inv(X.T @ X)
    beta = inverse @ X.T @ y
    residual = y - X @ beta
    firms = data.firm.unique()
    scores = np.array([X[data.firm == f].T @ residual[data.firm == f] for f in firms])
    n, k, g = len(y), X.shape[1], len(firms)
    cov = inverse @ scores.T @ scores @ inverse * g / (g - 1) * (n - 1) / (n - k)
    return beta[4], np.sqrt(cov[4, 4]), n - k


if __name__ == "__main__":
    panel = pd.read_csv(Path(__file__).resolve().parent / "panel.csv")
    slope, error, free = fit(panel)
    print(f"All firms: {slope:.3f} (SE {error:.3f}), {free} degrees of freedom")
    for firm in panel.firm.unique():
        print(f"Without {firm}: {fit(panel[panel.firm != firm])[0]:.3f}")
