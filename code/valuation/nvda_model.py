"""NVIDIA valuation, written independently of the workbook so each can check the other.

october_case()   reproduces the 9 October 2026 study (229.28 dollar close)
december_case()  values the company on 21 December 2026 with customer budgets as the constraint
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

# Forecast paths for the ten fiscal years after FY27, in per cent
GROWTH = np.array([[65, 35, 25, 15, 12, 10, 8, 7, 6, 5],      # hyperscale customers
                   [85, 45, 30, 20, 15, 12, 10, 8, 6, 5],     # AI clouds, industrial, enterprise
                   [20, 15, 12, 10, 9, 8, 7, 6, 5, 4]]) / 100  # edge computing
MARGIN = np.array([64.5, 63.3, 61.1, 59, 57, 55, 53, 51, 49, 47]) / 100
TAX = np.array([18, 19, 20] + [21] * 7) / 100
CAPEX = np.array([3, 2.8, 2.5, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8]) / 100
WORKING_CAPITAL = np.array([17, 16, 15] + [14] * 7) / 100
LONG_RUN_TAX, EQUITY_PREMIUM, DEBT_SPREAD = .21, .045, .008

# Trailing twelve-month operating cash flow of the five largest buyers, US$ billions
BUYER_CASH = dict(Microsoft=195.878, Alphabet=179.551, Meta=133.087, Amazon=168.300, Oracle=51.281)
VENDOR_SHARE = .60 * .55        # equipment share of capital spending x NVIDIA share of equipment


@dataclass
class Case:
    price: float
    shares: float               # billions
    debt: float
    risk_free: float
    beta: float
    sales: list = field(default_factory=list)   # FY27 sales by platform
    stub: float = 0             # free cash flow left in FY27
    stub_years: float = 0
    net_assets: float = 0       # cash and investments less debt
    working_capital: float = 73.846
    plant: float = 19.405
    margin_shift: float = 0
    terminal_growth: float = .035
    terminal_roic: float = .30

    @property
    def wacc(self):
        equity_cost = self.risk_free + self.beta * EQUITY_PREMIUM
        weight = self.debt / (self.debt + self.price * self.shares)
        return equity_cost * (1 - weight) + (self.risk_free + DEBT_SPREAD) * (1 - LONG_RUN_TAX) * weight


def value(case, scale=1.0, wacc=None, margin_shift=None, growth=None):
    """Equity value per share plus the sales path. `scale` multiplies every annual growth rate."""
    w = case.wacc if wacc is None else wacc
    shift = case.margin_shift if margin_shift is None else margin_shift
    g = case.terminal_growth if growth is None else growth
    platform, plant, prior_wc = np.array(case.sales, float), case.plant, case.working_capital
    total, sales = case.stub / (1 + w) ** case.stub_years, []
    for i in range(10):
        platform = platform * (1 + GROWTH[:, i] * scale)
        revenue = platform.sum()
        profit = revenue * (MARGIN[i] + shift) * (1 - TAX[i])
        spending, wc, depreciation = revenue * CAPEX[i], revenue * WORKING_CAPITAL[i], plant / 5
        years = i + 1 + case.stub_years
        total += (profit + depreciation - spending - (wc - prior_wc)) / (1 + w) ** years
        plant, prior_wc = plant - depreciation + spending, wc
        sales.append(revenue)
    final_profit = revenue * (MARGIN[-1] + shift) * (1 - LONG_RUN_TAX)
    terminal = final_profit * (1 + g) * (1 - g / case.terminal_roic) / (w - g) / (1 + w) ** years
    return (total + terminal + case.net_assets) / case.shares, np.array(sales)


def october_case(beta=1.4):
    return Case(price=229.28, shares=24.157, debt=32.368, risk_free=.05248, beta=beta, sales=[211.152, 170.192, 28.493],
                stub=63.383, stub_years=114 / 365, net_assets=115.21245)


def adjusted_beta(*raw):
    """Average the raw estimates, then pull one third of the way to the market (Blume)."""
    return .67 * np.mean(raw) + .33


def december_case():
    full_year = 177.837 + 115.844 + 130.0                   # H1 actual, Q3 actual, Q4 guidance midpoint
    ex_china = full_year - 23.48                            # nine-month China revenue removed
    mix = np.array([211.152, 170.192, 28.493])
    stub = (130.0 * .715 - 11.0) * (1 - .17) * .85          # Q4 guidance, 85% cash conversion assumed
    assets = 29.089 + 24.423 + .90 * 44.219 + .75 * 65.528 - 32.371 - .986
    return Case(price=141.44, shares=24.186, debt=32.371, risk_free=.0501, beta=adjusted_beta(2.39, 2.08),
                sales=list(mix / mix.sum() * ex_china), stub=stub, stub_years=41 / 365, net_assets=assets, margin_shift=-.025)


def funded_scale(case, cash_growth, years=4.25):
    """Growth scale at which hyperscale sales in FY31 equal what buyers can fund from operating cash."""
    ceiling = sum(BUYER_CASH.values()) * (1 + cash_growth) ** years * VENDOR_SHARE
    gap = lambda s: case.sales[0] * np.prod(1 + GROWTH[0, :4] * s) - ceiling
    return brentq(gap, -.5, 3), ceiling


def implied_scale(case):
    return brentq(lambda s: value(case, s)[0] - case.price, -.5, 3)


def annual_growth(case, sales):
    return (sales[-1] / sum(case.sales)) ** .1 - 1


def triangular(u, low, mode, high):
    cut = (mode - low) / (high - low)
    return np.where(u < cut, low + np.sqrt(u * (high - low) * (mode - low)), high - np.sqrt((1 - u) * (high - low) * (high - mode)))


def simulate(case, ranges, correlation, draws=10_000, seed=607):
    """ranges = growth scale, margin shift, WACC, terminal growth. Growth and margin share a Gaussian copula."""
    cov = np.eye(4)
    cov[0, 1] = cov[1, 0] = correlation
    u = norm.cdf(np.random.default_rng(seed).multivariate_normal(np.zeros(4), cov, draws))
    x = [triangular(u[:, i], *r) for i, r in enumerate(ranges)]
    return np.array([value(case, s, w, m, g)[0] for s, m, w, g in zip(*x)])


if __name__ == "__main__":
    october, december = october_case(), december_case()
    print(f"October base {value(october)[0]:.2f}; at measured beta {value(october_case(adjusted_beta(2.18, 1.84)))[0]:.2f}")
    for name, rate in (("Bear", .10), ("Base", .15), ("Bull", .20)):
        scale, ceiling = funded_scale(december, rate)
        worth, sales = value(december, scale)
        print(f"{name}: scale {scale:.3f}, hyperscale ceiling {ceiling:.0f}bn, value {worth:.2f}, growth {annual_growth(december, sales):.1%}")
    s = implied_scale(december)
    print(f"Price implies {annual_growth(december, value(december, s)[1]):.1%} a year")
