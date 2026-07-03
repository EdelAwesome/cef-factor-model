"""
build_factors.py
----------------
Turn the raw daily closes into the WEEKLY returns and three factors that the
regression actually consumes.

  reads:  data/prices_daily.csv   (produced by fetch_data.py)
  writes: data/weekly_returns.csv

Output columns:
  PDI, NMZ, FFC, PHK   -> the four funds' weekly NAV returns  (the "y" we explain)
  rate, IG, junk       -> the three factors                   (the "X" we explain with)

This is the TRANSFORM stage, deliberately separate from the FETCH stage so we
can re-run it freely without re-downloading anything.

Run it with:   .venv/bin/python build_factors.py
"""

from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
RAW_CSV = DATA_DIR / "prices_daily.csv"
OUT_CSV = DATA_DIR / "weekly_returns.csv"

# The four funds are our dependent variables (y): we want to explain THEIR returns.
FUNDS = ["PDI", "NMZ", "FFC", "PHK"]


def main() -> None:
    # Load the cached daily closes. index_col + parse_dates rebuild the date index
    # as real datetimes (a CSV is just text, so dates come back as strings otherwise).
    px = pd.read_csv(RAW_CSV, index_col="date", parse_dates=True)

    # 1) Daily -> weekly. 'W-FRI' groups rows into weeks labeled by their Friday.
    #    .last() takes the final AVAILABLE close in each week (Friday's, or the most
    #    recent prior day if Friday was a holiday / NAV not yet posted). This is the
    #    fix for CEF NAVs being a day stale: one clean weekly observation per fund.
    weekly_px = px.resample("W-FRI").last()

    # 2) Weekly simple returns: this week's close vs last week's, as a fraction.
    #    pct_change() does (today - yesterday) / yesterday down each column.
    ret = weekly_px.pct_change()

    # 3) Build the output: fund returns first, then the three factors as nested
    #    differences. Differencing strips the shared lower-risk component so each
    #    factor isolates ONE incremental risk (see the SVB-week walkthrough).
    out = pd.DataFrame(index=ret.index)
    for fund in FUNDS:
        out[fund] = ret[fund]
    out["rate"] = ret["IEF"]                   # rate    = Treasuries
    out["IG"] = ret["LQD"] - ret["IEF"]        # IG      = corp IG minus the rate part
    out["junk"] = ret["HYG"] - ret["LQD"]      # junk    = high yield minus the IG part

    # 4) Drop the first week: it's all NaN because there's no prior week to diff
    #    against. dropna() removes any row with a missing value in ANY column.
    before = len(out)
    out = out.dropna()

    out.to_csv(OUT_CSV)
    print(f"weekly observations: {before} total -> {len(out)} usable (dropped {before - len(out)})")
    print(f"date range: {out.index.min().date()} -> {out.index.max().date()}")
    print(f"columns: {list(out.columns)}")
    print(f"saved {OUT_CSV}  shape={out.shape}")


if __name__ == "__main__":
    main()
