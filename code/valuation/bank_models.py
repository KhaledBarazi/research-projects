"""RBC equity cash flow model and the peer evidence behind both bank ratings."""
import numpy as np
from scipy import stats

# Fiscal 2026, C$ per share. Close 17 December 2026; adjusted EPS, adjusted ROE, book value, CET1 from each bank's Q4 release
BANKS = {
    "RBC":           dict(price=257.67, eps=16.40, roe=.176, book=97.23, cet1=.133, beta=.94),
    "TD":            dict(price=154.41, eps=10.03, roe=.146, book=69.21, cet1=.140, beta=.90),
    "BMO":           dict(price=210.40, eps=14.85, roe=.133, book=112.04, cet1=.130, beta=1.16),
    "Scotiabank":    dict(price=113.44, eps=8.51, roe=.135, book=63.53, cet1=.127, beta=1.24),
    "CIBC":          dict(price=147.42, eps=10.61, roe=.166, book=65.11, cet1=.132, beta=1.21),
    "National Bank": dict(price=204.30, eps=13.17, roe=.165, book=82.70, cet1=.132, beta=1.15),
}
FEES = {"Personal": (5535, .045), "Commercial": (1271, .05), "Wealth": (18937, .065),
        "Insurance": (1356, .04), "Markets": (10854, .05), "Corporate": (-767, 0)}


def rbc_value(margin_bp=0, loss_bp=36, growth=.055, equity_cost=.09275, long_run_roe=.165, long_run_growth=.035, cost_ratio=38682 / 72196):
    """Present value per share of cash RBC can distribute after funding its capital target. C$ millions."""
    loans, assets, equity, total = 1_128_693, 2_582_924, 133_811, 0
    opening_average = 2_582_924 + 2_325_006
    for year in range(1, 11):
        new_loans = 1_128_693 * (1 + growth) ** year
        new_assets = new_loans + 1_454_231 * 1.05 ** year
        interest = 35_010 * (1 + margin_bp / 154) * (new_assets + assets) / opening_average
        fees = sum(base * (1 + g) ** year for base, g in FEES.values())
        losses = (loans + new_loans) / 2 * loss_bp / 1e4
        profit = ((interest + fees) * (1 - cost_ratio) - losses) * .78 - 558
        required = 133_811 + .133 * 792_193 * ((1 + growth) ** year - 1)
        total += (profit + equity - required) / (1 + equity_cost) ** year
        loans, assets, equity = new_loans, new_assets, required
    terminal = equity * (long_run_roe - long_run_growth) / (equity_cost - long_run_growth) / (1 + equity_cost) ** 10
    return (total + terminal) / 1376.206


def peer_check(name):
    """Value one bank from the other five: average P/E, and price to book fitted on ROE."""
    bank, others = BANKS[name], [v for k, v in BANKS.items() if k != name]
    pe = np.mean([v["price"] / v["eps"] for v in others])
    fit = stats.linregress([v["roe"] for v in others], [v["price"] / v["book"] for v in others])
    pb = fit.intercept + fit.slope * bank["roe"]
    return dict(peer_pe=pe, value_pe=pe * bank["eps"], fitted_pb=pb, value_pb=pb * bank["book"], r2=fit.rvalue ** 2)


def shrunk_beta(name, standard_error):
    """Weight a bank's own beta against the group average by how precisely each is known."""
    betas = np.array([v["beta"] for v in BANKS.values()])
    spread = betas.var(ddof=1)
    own = spread / (spread + standard_error ** 2)
    return own * BANKS[name]["beta"] + (1 - own) * betas.mean()


def simulate_rbc(ranges, correlation=0.0, draws=10_000, seed=607):
    """Triangular draws. Loan growth and credit losses can move together through a Gaussian copula."""
    cov = np.eye(6)
    cov[1, 2] = cov[2, 1] = correlation
    u = stats.norm.cdf(np.random.default_rng(seed).multivariate_normal(np.zeros(6), cov, draws))
    x = [stats.triang.ppf(u[:, i], (m - a) / (b - a), a, b - a) for i, (a, m, b) in enumerate(ranges)]
    return np.array([rbc_value(*row) for row in zip(*x)])


ORIGINAL_RANGES = [(-10, 0, 6), (28, 36, 66), (.035, .055, .065), (.08, .09275, .11), (.14, .165, .175), (.025, .035, .045)]
CENTRED_RANGES = [(-8, 0, 8), (22, 36, 50), (.040, .055, .070), (.08275, .09275, .10275), (.15, .165, .18), (.030, .035, .040)]

if __name__ == "__main__":
    print("RBC base", round(rbc_value(), 2))
    for bank in ("RBC", "TD"):
        print(bank, {k: round(v, 3) for k, v in peer_check(bank).items()})
    for label, r, c in (("original", ORIGINAL_RANGES, 0), ("centred", CENTRED_RANGES, 0), ("centred, correlated", CENTRED_RANGES, .4)):
        d = simulate_rbc(r, c)
        print(label, np.percentile(d, [10, 50, 90]).round(1), f"below close {np.mean(d < 257.67):.1%}")
    b = shrunk_beta("RBC", .15); ke = .035 + b * .055
    print("shrunk beta RBC", round(b, 3), "TD", round(shrunk_beta("TD", .16), 3), "value", round(rbc_value(equity_cost=ke), 2))
    for beta in (.94, 1.0, 1.02, 1.05, 1.10):
        k = .035 + beta * .055; v = rbc_value(equity_cost=k); print(beta, round(k, 5), round(v, 1), "12m", f"{v * (1 + k) / 257.67 - 1:.1%}", "gap", f"{v * (1 + k) / 257.67 - 1 - k:.1%}")
