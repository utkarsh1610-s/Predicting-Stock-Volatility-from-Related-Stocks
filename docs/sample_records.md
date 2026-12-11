# Sample records

Five rows from `data/features/panel.parquet` joined with `data/features/neighbors.parquet`, all from one
training-period day (2018-06-15; test years are not shown). One row is one stock on one trading day.
Each row's target `y` is the **next** trading day's log Garman-Klass volatility; every other column uses data
up to and including the row's date.

| ticker | sector | har_1 | har_5 | har_22 | ret | vix | sec_har_1 | sec_har_22 | sec_n | cor_har_1 | cor_n | y (next day) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AAPL | Information Technology | -5.128 | -5.171 | -4.984 | -0.010 | 11.98 | -4.290 | -4.404 | 70 | -4.364 | 10 | -4.956 |
| JPM | Financials | -4.277 | -4.509 | -4.645 | -0.001 | 11.98 | -4.459 | -4.565 | 73 | -4.434 | 10 | -4.614 |
| KO | Consumer Staples | -4.823 | -5.216 | -5.153 | 0.012 | 11.98 | -4.655 | -4.585 | 31 | -4.632 | 10 | -4.859 |
| NEE | Utilities | -4.428 | -4.699 | -4.732 | 0.005 | 11.98 | -4.350 | -4.430 | 29 | -4.399 | 10 | -5.040 |
| XOM | Energy | -4.825 | -4.872 | -4.765 | -0.015 | 11.98 | -4.258 | -4.275 | 19 | -4.380 | 10 | -4.725 |

Columns:

- `har_1`, `har_5`, `har_22`: log of the mean daily volatility over the last 1, 5 and 22 days (the HAR inputs).
- `ret`: the day's log return. `vix`: the VIX close that day (market-level information).
- `sec_har_*`: the same HAR averages, averaged over the stock's sector peers on the same day; `sec_n` = peers with data.
- `cor_har_*`: averaged over the 10 stocks most correlated with it over the prior 60 trading days; `cor_n` = how many.
- `y`: next-day log volatility, winsorized at the 0.1% / 99.9% training quantiles. A value of -4.9 is a daily
  volatility of exp(-4.9) = 0.74%.

Other columns in the files: `split`, `y_date`, `lv` (today's log volatility; equals `har_1`), `dlogvol`, `cor_*` for 5 and 22 days.
The full panel has 1,867,262 rows (train 1,125,805, validation 245,001, test 496,456) for 499 stocks, 2010-02-03 to 2025-12-30.
