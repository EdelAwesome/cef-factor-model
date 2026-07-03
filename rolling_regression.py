"""
rolling_regression.py
---------------------
Step 4 — the rolling-window regression (the payoff).

Instead of ONE regression over all weeks, we slide a fixed 52-week window
through time and re-fit `fund ~ rate + IG + junk` at every step, recording the
betas as of each date. This turns each static beta into a time series, which is
how we SEE NMZ's junk beta flip sign around 2023.

  reads:  data/weekly_returns.csv
          data/full_history_betas.csv   (for the naive baseline line)
  writes: data/rolling_junk_betas.csv   (every fund's junk beta over time)
          data/nmz_rolling_betas.csv    (NMZ's full set of rolling betas)
          figures/nmz_junk_beta_rolling.png
          figures/all_funds_junk_beta_rolling.png

Why a FIXED rolling window (not expanding): a 52-week window forgets data older
than a year, so the beta reflects only recent behavior and is free to change.
An expanding window would keep averaging in 2022 data forever and mute the flip.

Run it with:   .venv/bin/python rolling_regression.py
"""

from pathlib import Path
import pandas as pd
import statsmodels.api as sm
from statsmodels.regression.rolling import RollingOLS

import matplotlib
matplotlib.use("Agg")          # save-to-file backend; no GUI window needed
import matplotlib.pyplot as plt

DATA_DIR = Path(__file__).parent / "data"
FIG_DIR = Path(__file__).parent / "figures"
FIG_DIR.mkdir(exist_ok=True)

WINDOW = 52                     # one year of weekly observations
FUNDS = ["PDI", "NMZ", "FFC", "PHK"]
FACTORS = ["rate", "IG", "junk"]


def rolling_betas(w: pd.DataFrame, fund: str) -> pd.DataFrame:
    """Rolling-window OLS of one fund on the 3 factors; returns betas over time."""
    X = sm.add_constant(w[FACTORS])          # add the intercept (alpha) column
    y = w[fund]
    res = RollingOLS(y, X, window=WINDOW).fit()
    # res.params is a DataFrame indexed by date with columns const, rate, IG, junk.
    # The first WINDOW-1 rows are NaN (not enough data to fill the window yet).
    return res.params


def main() -> None:
    w = pd.read_csv(DATA_DIR / "weekly_returns.csv", index_col="date", parse_dates=True)
    baseline = pd.read_csv(DATA_DIR / "full_history_betas.csv", index_col="fund")

    # Every fund's rolling JUNK beta, side by side.
    junk = pd.DataFrame({fund: rolling_betas(w, fund)["junk"] for fund in FUNDS})
    junk.to_csv(DATA_DIR / "rolling_junk_betas.csv")

    # NMZ's full set of rolling betas (alpha + 3 factors) for the detailed file.
    nmz = rolling_betas(w, "NMZ").rename(columns={"const": "alpha"})
    nmz.to_csv(DATA_DIR / "nmz_rolling_betas.csv")

    # --- text evidence of the flip (visible without opening the images) ------
    nmz_junk = junk["NMZ"].dropna()
    nmz_naive = baseline.loc["NMZ", "b_junk"]
    # find sign-change points: where the product of consecutive values is negative
    sign_changes = nmz_junk.index[(nmz_junk.shift(1) * nmz_junk < 0)]
    print(f"NMZ rolling junk beta: start={nmz_junk.iloc[0]:+.3f}  "
          f"min={nmz_junk.min():+.3f}  max={nmz_junk.max():+.3f}  end={nmz_junk.iloc[-1]:+.3f}")
    print(f"NMZ naive full-history junk beta: {nmz_naive:+.3f} (the misleading single number)")
    print("zero-crossing dates:", ", ".join(d.date().isoformat() for d in sign_changes) or "none")

    # --- plot 1: NMZ rolling junk beta vs the naive baseline -----------------
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(nmz_junk.index, nmz_junk.values, color="#c0392b", lw=2, label="NMZ rolling junk beta (52-wk)")
    ax.axhline(0, color="black", lw=1)                                   # the risky/safe-haven divide
    ax.axhline(nmz_naive, color="gray", ls="--", lw=1.5,
               label=f"naive full-history beta ({nmz_naive:+.2f})")
    ax.fill_between(nmz_junk.index, 0, nmz_junk.values, where=(nmz_junk.values > 0),
                    color="#c0392b", alpha=0.12)
    ax.fill_between(nmz_junk.index, 0, nmz_junk.values, where=(nmz_junk.values < 0),
                    color="#2980b9", alpha=0.12)
    ax.set_title("NMZ junk-credit beta flips sign: risky (>0) -> safe-haven (<0)")
    ax.set_ylabel("junk beta (sensitivity to HYG - LQD)")
    ax.text(0.01, 0.95, "above 0 = moves WITH junk (risky)", transform=ax.transAxes,
            color="#c0392b", fontsize=9, va="top")
    ax.text(0.01, 0.06, "below 0 = moves AGAINST junk (safe-haven)", transform=ax.transAxes,
            color="#2980b9", fontsize=9, va="bottom")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "nmz_junk_beta_rolling.png", dpi=130)

    # --- plot 2: all four funds' rolling junk beta (the contrast) ------------
    fig2, ax2 = plt.subplots(figsize=(10, 5.5))
    for fund in FUNDS:
        lw, alpha = (2.5, 1.0) if fund == "NMZ" else (1.3, 0.7)
        ax2.plot(junk.index, junk[fund], lw=lw, alpha=alpha, label=fund)
    ax2.axhline(0, color="black", lw=1)
    ax2.set_title("Rolling junk beta, all four funds — only NMZ crosses zero")
    ax2.set_ylabel("junk beta (52-week rolling)")
    ax2.legend(loc="upper right")
    fig2.tight_layout()
    fig2.savefig(FIG_DIR / "all_funds_junk_beta_rolling.png", dpi=130)

    print(f"\nsaved data/rolling_junk_betas.csv, data/nmz_rolling_betas.csv")
    print(f"saved figures/nmz_junk_beta_rolling.png, figures/all_funds_junk_beta_rolling.png")


if __name__ == "__main__":
    main()
