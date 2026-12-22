import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from utils.dataset import (
    BASE_FEATURE_COLS,
    FEATURE_GROUPS,
    QUOTE_FIELDS,
    TOP_TICKERS,
    add_base_features,
    add_extended_features,
    add_targets,
    load_quotes_clean,
    prepare_dataset,
    purged_time_series_splits,
)


def make_synthetic_quotes(n_days=80, tickers=("AAA", "BBB")):
    dates = pd.bdate_range("2020-01-02", periods=n_days)
    rows = []
    for offset, ticker in enumerate(tickers):
        prices = 100.0 + offset * 50.0 + np.arange(n_days, dtype=float)
        for day, price in zip(dates, prices):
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


def make_raw_prices() -> pd.DataFrame:
    # Include weekday holidays so load_quotes_clean must apply the trading calendar.
    dates = pd.bdate_range("2010-01-01", "2025-12-31", name="Date")
    columns = pd.MultiIndex.from_product([QUOTE_FIELDS, TOP_TICKERS], names=["Price", "Ticker"])
    values = np.arange(len(dates), dtype=float)[:, None] + 100.0
    prices = np.broadcast_to(values, (len(dates), len(columns)))
    return pd.DataFrame(prices, index=dates, columns=columns)


class DatasetPipelineTests(unittest.TestCase):
    def test_load_quotes_clean_reads_local_cache_without_network(self):
        with TemporaryDirectory() as directory:
            with patch("utils.dataset.yf.download", return_value=make_raw_prices()):
                original = load_quotes_clean(data_dir=directory)
            with patch("utils.dataset.yf.download", side_effect=AssertionError("network call")):
                quotes = load_quotes_clean(data_dir=directory)

        pd.testing.assert_frame_equal(original, quotes)
        self.assertEqual(len(quotes), 40240)
        self.assertEqual(set(quotes["Ticker"].unique()), set(TOP_TICKERS))
        self.assertFalse(quotes.isna().any().any())

    def test_add_targets_stays_within_ticker_and_applies_thresholds(self):
        quotes = make_synthetic_quotes(n_days=10, tickers=("AAA", "BBB"))
        # Для AAA задаём точные доходности через 2 шага: -5%, 0%, +5%.
        aaa = quotes["Ticker"] == "AAA"
        quotes.loc[aaa, "Adj Close"] = [100.0, 100.0, 95.0, 100.0, 100.0, 105.0, 100.0, 100.0, 100.0, 100.0]

        out = add_targets(quotes, horizon=2, threshold=0.03)
        aaa_out = out[out["Ticker"] == "AAA"].reset_index(drop=True)

        self.assertAlmostEqual(aaa_out.loc[0, "target_return"], -0.05)
        self.assertEqual(aaa_out.loc[0, "target_class"], -1)
        self.assertAlmostEqual(aaa_out.loc[1, "target_return"], 0.0)
        self.assertEqual(aaa_out.loc[1, "target_class"], 0)
        self.assertAlmostEqual(aaa_out.loc[3, "target_return"], 0.05)
        self.assertEqual(aaa_out.loc[3, "target_class"], 1)
        self.assertTrue(aaa_out.loc[8:, "target_return"].isna().all())

    def test_base_features_have_no_lookahead_leakage(self):
        quotes = make_synthetic_quotes(n_days=60)
        cutoff = quotes["Date"].unique()[40]

        base = add_base_features(quotes)
        altered = quotes.copy()
        altered.loc[altered["Date"] > cutoff, ["Adj Close", "Volume"]] *= 5.0
        after = add_base_features(altered)

        left = base.loc[base["Date"] <= cutoff, BASE_FEATURE_COLS].reset_index(drop=True)
        right = after.loc[after["Date"] <= cutoff, BASE_FEATURE_COLS].reset_index(drop=True)
        pd.testing.assert_frame_equal(left, right)

    def test_extended_features_have_no_lookahead_leakage(self):
        quotes = make_synthetic_quotes(n_days=100, tickers=("AAA", "BBB", "CCC"))
        cutoff = quotes["Date"].unique()[75]
        all_cols = [column for group in FEATURE_GROUPS.values() for column in group]

        base = add_extended_features(quotes)
        altered = quotes.copy()
        altered.loc[altered["Date"] > cutoff, ["Open", "High", "Low", "Close", "Adj Close", "Volume"]] *= 5.0
        after = add_extended_features(altered)

        left = base.loc[base["Date"] <= cutoff, all_cols].reset_index(drop=True)
        right = after.loc[after["Date"] <= cutoff, all_cols].reset_index(drop=True)
        pd.testing.assert_frame_equal(left, right)

    def test_split_by_dates_purges_boundary_targets(self):
        with (
            TemporaryDirectory() as directory,
            patch("utils.dataset.yf.download", return_value=make_raw_prices()),
        ):
            splits, feature_cols = prepare_dataset(data_dir=directory)

        self.assertEqual(feature_cols, BASE_FEATURE_COLS)
        for name in ("train", "val", "test"):
            self.assertGreater(len(splits[name]), 0)
            self.assertFalse(splits[name][feature_cols + ["target_return", "target_class"]].isna().any().any())

        self.assertLess(splits["train"]["target_date"].max(), splits["val"]["Date"].min())
        self.assertLess(splits["val"]["target_date"].max(), splits["test"]["Date"].min())

    def test_purged_time_series_splits_respects_trading_day_gap(self):
        quotes = make_synthetic_quotes(n_days=120, tickers=("AAA", "BBB", "CCC"))
        unique_dates = pd.Index(sorted(quotes["Date"].unique()))
        gap = 21

        folds = list(purged_time_series_splits(quotes["Date"], n_splits=3, gap=gap))
        self.assertEqual(len(folds), 3)

        for train_idx, val_idx in folds:
            max_train = quotes.iloc[train_idx]["Date"].max()
            min_val = quotes.iloc[val_idx]["Date"].min()
            distance = unique_dates.get_loc(min_val) - unique_dates.get_loc(max_train)
            self.assertGreater(distance, gap)


if __name__ == "__main__":
    unittest.main()
