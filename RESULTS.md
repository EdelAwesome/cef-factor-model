# CEF NAV Factor Model — Results Summary

*A 3-factor OLS decomposition of four closed-end bond funds' weekly NAV returns,
with a 52-week rolling regression that surfaces a mid-2023 regime change in a
municipal fund. Data through 2026-07-02.*

---

## The one-sentence result

A municipal high-yield CEF (NMZ) had a high-yield-credit ("junk") beta that
**crossed zero in mid-2023 (2023-06-16) and has been predominantly negative
since** — flipping from risky (moving with junk credit) to safe-haven
(moving against it). The naive full-history beta is +0.19, statistically
insignificant, and even changes sign with the start date — it averages over
the regime change and hides it. The other three funds' junk betas stay firmly
positive the whole time, so the flip is specific to NMZ, not a factor artifact.

---

## Data

| | |
|---|---|
| Funds modeled (dependent `y`) | PDI, NMZ, FFC, PHK — NAV, not price |
| Factor ETFs (independent `X`) | IEF (rate), LQD (IG), HYG (high yield) |
| Source | Yahoo Finance; NAV via `X____X` pseudo-tickers, total-return closes |
| Daily rows | 1,380 (2021-01-04 → 2026-07-02) |
| Weekly observations | **286 usable** (Friday-resampled, 2021-01-15 → 2026-07-03) |
| Sample window rationale | Start 2021 to warm up the 52-wk window with ~1.5 yrs pre-flip; stop short of 2020 to exclude the COVID-crash outlier regime |

**Factors as nested differences** so each isolates one incremental risk:
`rate = IEF`, `IG = LQD − IEF`, `junk = HYG − LQD`.

**Why NAV not price:** NAV is the underlying bond basket the factors *can*
explain; market price adds a discount/premium sentiment layer they can't.

---

## Full-history (naive) betas — `fund ~ rate + IG + junk`, n = 286

| Fund | β_rate | β_IG | β_junk | R² | weekly α |
|------|-------:|-----:|-------:|----:|---------:|
| PDI  | 0.468  | 0.469 | 0.344  | 0.286 | −0.119% |
| NMZ  | 1.044  | 0.843 | **0.195** | 0.440 | −0.073% |
| FFC  | 0.778  | 1.233 | 0.646 | 0.477 | −0.082% |
| PHK  | 0.546  | 0.504 | 0.342  | 0.381 | −0.056% |

**t-stats** (|t| > ~2 = statistically real):

| Fund | t_rate | t_IG | t_junk |
|------|-------:|-----:|-------:|
| PDI  | 8.48  | 6.15  | 5.17 |
| NMZ  | 11.17 | 6.52  | **1.72 (insignificant)** |
| FFC  | 10.35 | 11.85 | 7.12 |
| PHK  | 10.73 | 7.16  | 5.57 |

Reads:
- Every fund has a strong, significant rate beta — these are bond funds.
- FFC carries the heaviest IG load (β=1.23, t=11.9) and highest R² (0.48) —
  its bank/preferred concentration is well-explained by the factors.
- NMZ's junk beta is the only insignificant one — the tell that a single
  number is the wrong tool for this fund.

---

## Rolling result (the payoff) — 52-week window

**NMZ rolling junk beta:** start +0.39 · max +1.31 (2022 rate shock) ·
min −1.03 · end −0.11.

**Naive full-history junk beta:** +0.19 — the misleading single number.

**Zero-crossing dates:** 2023-06-16, then minor re-grazes 2025-03-21,
2025-04-04, 2026-04-10, 2026-04-17.

### Honest caveats
- NMZ crossed mid-2023 and has been *predominantly* negative since — not
  "negative every week for three years." The 2025–2026 re-grazes near zero are
  real and minor.
- The 2022 "risky/positive" regime is partly the rate shock dragging everything
  down together, not pure junk tracking. Cleaner phrasing: NMZ moved *with* junk
  in 2022's broad selloff, *against* it in the post-2023 flight-to-quality.
- Peers PDI/FFC/PHK stay firmly positive across the whole sample → the flip is
  fund-specific, not a market-wide artifact.

### Figures
- `figures/nmz_junk_beta_rolling.png` — NMZ's junk beta vs the naive baseline,
  shaded risky (red, >0) / safe-haven (blue, <0).
- `figures/all_funds_junk_beta_rolling.png` — all four funds; only NMZ dips below zero.

---

## Robustness

- **Insignificance + instability of the naive beta** is itself the argument for
  time-varying betas: β_junk is +0.19 (t=1.72) full-history and flips sign just
  by moving the start date (−0.13 from a 2022 start vs +0.19 from 2021).
- **Rolling beta is stable on overlapping windows.** Extending history back a
  year (2022→2021) left overlapping rolling betas and the 2023-06-16 crossing
  date unchanged — a 52-wk window only looks back a year, so earlier data can't
  move later estimates.
- **Factor correlations:** rate↔IG ≈ 0.00 (differencing removed mechanical
  overlap), IG↔junk ≈ 0.06 (decorrelated), rate↔junk ≈ −0.67 (real risk-on/
  risk-off economics — widens the rate/junk CIs but OLS stays valid).

---

## Reproduce

```bash
python fetch_data.py           # 1,380 daily closes -> data/prices_daily.csv
python build_factors.py        # 286 weekly rows + 3 factors -> data/weekly_returns.csv
python regression.py           # full-history betas -> data/full_history_betas.csv
python rolling_regression.py   # rolling betas + charts -> data/*.csv, figures/*.png
```

*Stack: Python · pandas · yfinance · statsmodels · matplotlib.*
</content>
