"""Download adjusted closes for the 18 funds and the cash proxy. Prices are not redistributed in this package."""
import yfinance as yf

from backtest import CASH, UNIVERSE

yf.download(UNIVERSE + [CASH], start="2002-01-01", end="2026-12-22", auto_adjust=True)["Close"].to_csv("prices.csv")
