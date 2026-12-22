"""Long-only portfolio rules. Each takes a window of monthly excess returns and returns weights that sum to one.

Two of the problems reduce to non-negative least squares. For a covariance matrix S = L L', the vector y >= 0 that
minimises y'Sy / 2 - b'y points in the direction of
    the maximum Sharpe portfolio  when b is the vector of expected excess returns
    the minimum variance portfolio when b is a vector of ones
"""
import numpy as np
from scipy.optimize import nnls


def _long_only(cov, b):
    L = np.linalg.cholesky(cov)
    y, _ = nnls(L.T, np.linalg.solve(L, b), maxiter=1000)
    return y / y.sum()


def ledoit_wolf(x):
    """Shrink the sample covariance toward a scaled identity matrix (Ledoit and Wolf, 2004)."""
    t, n = x.shape
    x = x - x.mean(0)
    sample = x.T @ x / t
    target = np.trace(sample) / n
    distance = ((sample - target * np.eye(n)) ** 2).sum()
    noise = ((x ** 2).T @ (x ** 2) / t - sample ** 2).sum() / t
    share = min(noise / distance, 1.0)
    return share * target * np.eye(n) + (1 - share) * sample


def bayes_stein(x, cov):
    """Shrink average returns toward the minimum variance portfolio's return (Jorion, 1986)."""
    t, n = x.shape
    mean, inverse = x.mean(0), np.linalg.inv(cov * t / max(t - n - 2, 1))
    ones = np.ones(n)
    centre = ones @ inverse @ mean / (ones @ inverse @ ones)
    gap = mean - centre
    share = (n + 2) / (n + 2 + t * gap @ inverse @ gap)
    return (1 - share) * mean + share * centre


def equal_weight(x):
    return np.full(x.shape[1], 1 / x.shape[1])


def minimum_variance(x):
    return _long_only(ledoit_wolf(x), np.ones(x.shape[1]))


def maximum_sharpe(x):
    """The textbook optimiser: sample averages and sample covariance, taken at face value."""
    mean = x.mean(0)
    if mean.max() <= 0:                       # nothing is expected to beat cash, so take the least risk
        return minimum_variance(x)
    return _long_only(np.cov(x.T), mean)


def shrunk_sharpe(x):
    cov = ledoit_wolf(x)
    mean = bayes_stein(x, cov)
    return minimum_variance(x) if mean.max() <= 0 else _long_only(cov, mean)


def risk_parity(x, tolerance=1e-10):
    """Every asset contributes the same amount of risk. Solved by cyclical coordinate descent."""
    cov = ledoit_wolf(x)
    n = len(cov)
    w = 1 / np.sqrt(np.diag(cov))
    for _ in range(500):
        old = w.copy()
        for i in range(n):
            other = cov[i] @ w - cov[i, i] * w[i]
            w[i] = (-other + np.sqrt(other ** 2 + 4 * cov[i, i] / n)) / (2 * cov[i, i])
        if np.abs(w - old).max() < tolerance * w.max():
            break
    return w / w.sum()


RULES = {"Equal weight": equal_weight, "Maximum Sharpe": maximum_sharpe, "Shrunk Sharpe": shrunk_sharpe,
         "Minimum variance": minimum_variance, "Risk parity": risk_parity}
