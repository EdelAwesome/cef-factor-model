"""
fetch_data.py
-------------
Pull and cache daily closing values for the CEF NAV factor model.

What this produces: data/prices_daily.csv, one row per trading day, with seven
columns — four closed-end-fund NAVs and three factor ETFs. This is the RAW
data layer only. Resampling to weekly returns and building the factors happens
in a separate step, on purpose: "get the data" and "transform the data" are
easier to debug when they're not tangled together.

Run it with:   .venv/bin/python fetch_data.py
"""

from pathlib import Path
import pandas as pd
import yfinance as yf

# --- where the cache lives -------------------------------------------------
DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)          # make data/ if it isn't there yet
RAW_CSV = DATA_DIR / "prices_daily.csv"

# --- what to pull ----------------------------------------------------------
# Clean column name -> Yahoo Finance symbol.
#
# The four funds use NAV pseudo-tickers (the "X____X" symbols), NOT their normal
# market tickers. That is the whole point of the project: we model each fund's
# NET ASSET VALUE, because the market PRICE carries discount/premium sentiment
# noise that our three factors can't explain.
TICKERS = {
    # CEF NAVs (net asset value, not market price)
    "PDI": "XPDIX",   # PIMCO Dynamic Income (multi-sector)
    "NMZ": "XNMZX",   # Nuveen Municipal High Income  <- the regime-flip story
    "FFC": "XFFCX",   # Flaherty & Crumrine Preferred
    "PHK": "XPHKX",   # PIMCO High Income (heavy high-yield)
    # Factor ETFs (these are real, tradable funds; market price is fine here)
    "IEF": "IEF",     # 7-10yr Treasuries -> RATE factor
    "LQD": "LQD",     # investment-grade corp bonds -> IG factor  (LQD - IEF)
    "HYG": "HYG",     # high-yield "junk" bonds -> JUNK factor    (HYG - LQD)
}

# Start in 2021 (not 2020): this warms up the 52-week rolling window with ~1.5
# years of pre-flip data so the chart shows NMZ's "risky" regime BEFORE the 2023
# flip. We deliberately stop short of 2020 to keep the March-2020 COVID crash —
# an unrelated outlier regime — out of the sample, which would otherwise distort
# the full-history beta and the earliest rolling windows.
START = "2021-01-01"


def fetch_one(symbol: str) -> pd.Series:
    """Download one symbol's adjusted daily close as a clean, tz-naive Series."""
    h = yf.Ticker(symbol).history(start=START, auto_adjust=True)
    close = h["Close"].copy()
    # Yahoo returns a timezone-aware index (e.g. -04:00). Strip the tz and the
    # intraday time so every series aligns on a plain calendar date.
    close.index = close.index.tz_localize(None).normalize()
    return close


def main() -> None:
    series = {}
    for name, symbol in TICKERS.items():
        s = fetch_one(symbol)
        print(f"{name:4} ({symbol:6}) {len(s):4} rows  "
              f"{s.index.min().date()} -> {s.index.max().date()}")
        series[name] = s

    # Building a DataFrame from a dict of Series aligns them on the union of
    # dates and leaves NaN wherever a series has no value that day (e.g. a NAV
    # not yet published). We keep those NaNs honest here and handle them when
    # we build returns.
    df = pd.DataFrame(series).sort_index()
    df.index.name = "date"

    df.to_csv(RAW_CSV)
    print(f"\nsaved {RAW_CSV}  shape={df.shape}")


if __name__ == "__main__":
    main()
