"""Run with: python -m pytest tests"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / d) for d in ("momentum", "valuation", "smoking", "ai_investment", "portfolio_lab", "mule_rings")]
import backtest as bt  # noqa: E402
import bank_models as bank  # noqa: E402
import detect  # noqa: E402
import nvda_model as nvda  # noqa: E402
import optimisers as opt  # noqa: E402
import panel_regression as panel  # noqa: E402
import simulate  # noqa: E402
import study  # noqa: E402
import tax_and_permutation as smoking  # noqa: E402


@pytest.fixture
def returns():
    rng = np.random.default_rng(1)
    months = pd.period_range("2006-01", periods=120, freq="M").astype(str)
    return pd.DataFrame(rng.normal(.005, .04, (120, len(bt.UNIVERSE) + 1)), index=months, columns=bt.UNIVERSE + [bt.CASH])


def test_future_prices_cannot_change_past_positions(returns):
    _, _, before = bt.run(returns, 6, 1, 4)
    changed = returns.copy()
    changed.iloc[80:] = .5
    _, _, after = bt.run(changed, 6, 1, 4)
    cut = returns.index[80]                         # position for this month was set using month 79
    pd.testing.assert_frame_equal(before.loc[:cut], after.loc[:cut])


def test_costs_reduce_returns_by_turnover(returns):
    free, turnover, _ = bt.run(returns, 3, 0, 6, cost=0)
    paid, _, _ = bt.run(returns, 3, 0, 6, cost=.001)
    assert np.allclose(free - paid, .001 * turnover)


def test_weights_never_exceed_one(returns):
    _, _, weights = bt.run(returns, 3, 0, 6)
    assert weights.sum(axis=1).max() <= 1 + 1e-12


def test_sql_month_end_returns(tmp_path):
    days = pd.bdate_range("2020-01-01", "2020-03-31")
    prices = pd.DataFrame({t: np.linspace(100, 130, len(days)) for t in bt.UNIVERSE + [bt.CASH]}, index=days.strftime("%Y-%m-%d"))
    prices.to_csv(tmp_path / "p.csv")
    table, _ = bt.monthly_returns(tmp_path / "p.csv")
    ends = prices.SPY.groupby(prices.index.str[:7]).last()
    assert np.allclose(table.SPY, ends.pct_change().dropna())


def test_nvidia_matches_workbook():
    assert nvda.value(nvda.october_case())[0] == pytest.approx(282.2131, abs=1e-3)
    case = nvda.december_case()
    for rate, expected in ((.10, 108.5435), (.15, 134.1184), (.20, 165.6435)):
        assert nvda.value(case, nvda.funded_scale(case, rate)[0])[0] == pytest.approx(expected, abs=1e-3)


def test_rbc_matches_workbook():
    assert bank.rbc_value() == pytest.approx(245.5597, abs=1e-3)
    assert bank.peer_check("TD")["peer_pe"] == pytest.approx(14.523, abs=1e-3)


def test_smoking_contrast_and_panel():
    cells = pd.read_csv(ROOT / "smoking/cells.csv")
    change = cells[cells.period == "policy"].set_index("province").delta
    assert smoking.permutation(change)[1:] == (2, 21)
    assert panel.fit(pd.read_csv(ROOT / "ai_investment/panel.csv"))[0] == pytest.approx(-.4785, abs=1e-3)


# ---------- portfolio lab
@pytest.fixture
def window():
    rng = np.random.default_rng(3)
    return rng.multivariate_normal([.006, .004, .008, .002, .005], np.diag([.04, .03, .06, .02, .05]) @ (.4 + .6 * np.eye(5)) @ np.diag([.04, .03, .06, .02, .05]), 120)


def slsqp(objective, n):
    best = min((minimize(objective, w, bounds=[(0, 1)] * n, constraints={"type": "eq", "fun": lambda w: w.sum() - 1}, options=dict(maxiter=1000, ftol=1e-14))
                for w in np.vstack([np.full(n, 1 / n), np.eye(n) * .9 + .1 / n])), key=lambda r: r.fun)
    return best.fun


def test_optimisers_agree_with_a_general_solver(window):
    mean, cov = window.mean(0), np.cov(window.T)
    ours = opt.maximum_sharpe(window)
    assert -(ours @ mean) / np.sqrt(ours @ cov @ ours) == pytest.approx(slsqp(lambda w: -(w @ mean) / np.sqrt(w @ cov @ w), 5), abs=1e-5)
    shrunk = opt.ledoit_wolf(window)
    least = opt.minimum_variance(window)
    assert 1e4 * least @ shrunk @ least == pytest.approx(slsqp(lambda w: 1e4 * w @ shrunk @ w, 5), abs=1e-5)


def test_ledoit_wolf_matches_scikit_learn(window):
    from sklearn.covariance import ledoit_wolf
    assert np.allclose(opt.ledoit_wolf(window), ledoit_wolf(window)[0])


def test_weights_are_valid_and_risk_parity_is_equal(window):
    for rule in opt.RULES.values():
        w = rule(window)
        assert w.min() >= 0 and w.sum() == pytest.approx(1)
    w, cov = opt.risk_parity(window), opt.ledoit_wolf(window)
    share = w * (cov @ w) / (w @ cov @ w)
    assert np.allclose(share, .2, atol=1e-6)


def test_portfolios_never_see_the_future():
    rng = np.random.default_rng(5)
    months = pd.period_range("2000-01", periods=100, freq="M").astype(str)
    returns = pd.DataFrame(rng.normal(.006, .04, (100, 4)), index=months)
    rf = pd.Series(.001, index=months)
    before = study.backtest(returns, rf, opt.maximum_sharpe, 60)
    changed = returns.copy()
    changed.iloc[80:] *= -3
    after = study.backtest(changed, rf, opt.maximum_sharpe, 60)
    pd.testing.assert_frame_equal(before.iloc[:20], after.iloc[:20])


# ---------- mule rings
def test_first_in_first_out_matching():
    tx = pd.DataFrame([(0.0, 1, 0, 100.0), (1.0, 2, 0, 50.0), (1.5, 0, 3, 120.0), (9.0, 0, 3, 30.0)], columns=["day", "source", "target", "amount"])
    assert detect.passed_on(tx, 4, 48)[0] == pytest.approx(120 / 150)
    assert detect.passed_on(tx, 4, 24)[0] == pytest.approx(50 / 150)


def test_labels_never_enter_the_features():
    tx, accounts = simulate.network(9, people=1500, rings=3)
    f, _ = detect.features(tx, accounts)
    scrambled = accounts.assign(role="x", ring=-1, mule=0)
    pd.testing.assert_frame_equal(f, detect.features(tx, scrambled)[0])
    assert not {"role", "ring", "mule"} & set(f.columns)


def test_network_is_reproducible_and_test_seeds_are_separate():
    pd.testing.assert_frame_equal(simulate.network(4, people=1500, rings=2)[0], simulate.network(4, people=1500, rings=2)[0])
    seeds = [*detect.TRAIN, *detect.RETRAIN, *detect.TEST_A, *detect.TEST_B]
    assert len(set(seeds)) == len(seeds)
