import numpy as np
import pandas as pd


def make_synthetic_quotes(
    n_days: int = 80,
    tickers: tuple[str, ...] = ("AAA", "BBB"),
    start: str = "2020-01-02",
) -> pd.DataFrame:
    dates = pd.bdate_range(start, periods=n_days)
    rows = []
    for offset, ticker in enumerate(tickers):
        prices = 100.0 + offset * 50.0 + np.arange(n_days, dtype=float)
        for day, price in zip(dates, prices, strict=True):
            rows.append(
                {
                    "Date": day,
                    "Ticker": ticker,
                    "Open": price,
                    "High": price + 1.0,
                    "Low": price - 1.0,
                    "Close": price + 0.5,
                    "Adj Close": price,
                    "Volume": 1000.0 + offset * 500.0 + (day.day * 10.0),
                }
            )
    return pd.DataFrame(rows)
