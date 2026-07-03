"""
regression.py
-------------
Step 3 — the full-history OLS regression (the "naive" baseline).

For each fund we fit, over ALL weeks at once:

    fund_return = alpha + b_rate*rate + b_IG*IG + b_junk*junk + error

  reads:  data/weekly_returns.csv   (produced by build_factors.py)
  writes: data/full_history_betas.csv

What each output means:
  alpha  -> average weekly return the 3 factors DON'T explain (the intercept)
  beta   -> sensitivity: how much the fund moves per 1 unit of that factor
  t-stat -> is that beta statistically distinguishable from 0? (|t| > ~2 => yes)
  R^2    -> share of the fund's weekly variance the 3 factors jointly explain

This single full-history junk beta is the "naive" number that the rolling
regression in step 4 will overturn for NMZ.

Run it with:   .venv/bin/python regression.py
"""

from pathlib import Path
import pandas as pd
import statsmodels.formula.api as smf

DATA_DIR = Path(__file__).parent / "data"
IN_CSV = DATA_DIR / "weekly_returns.csv"
OUT_CSV = DATA_DIR / "full_history_betas.csv"

FUNDS = ["PDI", "NMZ", "FFC", "PHK"]
FACTORS = ["rate", "IG", "junk"]


def main() -> None:
    w = pd.read_csv(IN_CSV, index_col="date", parse_dates=True)

    rows = []
    for fund in FUNDS:
        # 'fund ~ rate + IG + junk' fits the fund on the three factors.
        # The intercept (alpha) is added automatically. .fit() runs the OLS.
        # NOTE: plain OLS standard errors here. The standard refinement for
        # weekly return data is HAC / Newey-West errors (.fit(cov_type="HAC",
        # cov_kwds={"maxlags": 4})), which only changes the t-stats, not the betas.
        model = smf.ols(f"{fund} ~ rate + IG + junk", data=w).fit()

        # Collect coefficients, their t-stats, and the model's R^2 into one row.
        row = {"fund": fund, "alpha": model.params["Intercept"], "R2": model.rsquared,
               "n": int(model.nobs)}
        for f in FACTORS:
            row[f"b_{f}"] = model.params[f]
            row[f"t_{f}"] = model.tvalues[f]
        rows.append(row)

    betas = pd.DataFrame(rows).set_index("fund")
    betas.to_csv(OUT_CSV)

    # --- console report -----------------------------------------------------
    pd.set_option("display.width", 130)

    print("=== BETAS (sensitivity to each factor) ===")
    print(betas[[f"b_{f}" for f in FACTORS]].round(3).to_string())

    print("\n=== T-STATS (|t| > ~2 means the beta is statistically real) ===")
    print(betas[[f"t_{f}" for f in FACTORS]].round(2).to_string())

    print("\n=== FIT (R^2) and weekly alpha ===")
    fit = betas[["R2", "alpha", "n"]].copy()
    fit["alpha_%"] = (fit["alpha"] * 100).round(3)
    print(fit[["R2", "alpha_%", "n"]].round(3).to_string())

    print(f"\nsaved {OUT_CSV}")


if __name__ == "__main__":
    main()
