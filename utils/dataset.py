import hashlib
import json
import tempfile
from pathlib import Path

import exchange_calendars as xcals
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.model_selection import TimeSeriesSplit

TOP_TICKERS = ("AAPL", "BAC", "C", "AMZN", "GOOG", "XOM", "WFC", "GS", "MSFT", "JPM")
QUOTE_FIELDS = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
KEYS = ["Date", "Ticker"]

DEFAULT_START = "2010-01-01"
DEFAULT_END = "2026-01-01"
DEFAULT_HORIZON = 21
DEFAULT_CLASS_THRESHOLD = 0.03
DEFAULT_SPLITS = {
    "train": ("2010-01-01", "2019-12-31"),
    "val": ("2020-01-01", "2022-12-31"),
    "test": ("2023-01-01", "2025-12-31"),
}

BASE_FEATURE_COLS = [
    "ret_1d",
    "ret_5d",
    "ret_21d",
    "vol_5d",
    "vol_21d",
    "close_to_sma_21",
    "log_volume",
    "volume_to_med_21",
]

FEATURE_GROUPS = {
    "base": list(BASE_FEATURE_COLS),
    "volatility": [
        "vol_63d",
        "vol_ratio_5_21",
        "vol_ratio_21_63",
        "intraday_range",
        "intraday_range_21",
        "candle_body",
    ],
    "momentum": [
        "ret_10d",
        "ret_63d",
        "mom_5_21",
        "rsi_14",
        "pos_in_range_21",
        "drawdown_63",
    ],
    "market": [
        "mkt_ret_5d",
        "mkt_ret_21d",
        "mkt_vol_21d",
        "rel_ret_21d",
        "rank_ret_21d",
    ],
}


def find_project_root():
    return Path(__file__).resolve().parents[1]


def load_or_download(dataset, parameters, download, data_dir=None, refresh=False):
    cache_dir = Path(data_dir) if data_dir is not None else find_project_root() / "data" / "raw"
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(json.dumps(parameters, sort_keys=True).encode()).hexdigest()[:16]
    cache_path = cache_dir / f"{dataset}-{key}.pkl"

    if cache_path.exists() and not refresh:
        return pd.read_pickle(cache_path)

    frame = download()
    if not isinstance(frame, pd.DataFrame) or frame.dropna(how="all").empty:
        raise RuntimeError(f"Не удалось загрузить {dataset}: пустые данные не сохраняем")

    with tempfile.NamedTemporaryFile(dir=cache_dir, suffix=".tmp", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        frame.to_pickle(tmp_path)
        tmp_path.replace(cache_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return frame


def find_quality_issues(frame, sessions):
    values = frame[QUOTE_FIELDS].apply(pd.to_numeric, errors="coerce")
    prices = values[QUOTE_FIELDS[:-1]]
    volume = values["Volume"]
    ohlc = values[["Open", "High", "Low", "Close"]]
    complete_ohlc = ohlc.notna().all(axis=1) & np.isfinite(ohlc).all(axis=1)
    tolerance = 1e-8
    inconsistent_ohlc = (
        (ohlc["High"] + tolerance < ohlc[["Open", "Close"]].max(axis=1))
        | (ohlc["Low"] - tolerance > ohlc[["Open", "Close"]].min(axis=1))
        | (ohlc["Low"] > ohlc["High"] + tolerance)
    )
    return pd.DataFrame(
        {
            "missing": frame[QUOTE_FIELDS].isna().any(axis=1),
            "non_numeric": (frame[QUOTE_FIELDS].notna() & values.isna()).any(axis=1),
            "infinite": np.isinf(values).any(axis=1),
            "non_positive_price": prices.le(0).any(axis=1),
            "negative_volume": volume.lt(0),
            "fractional_volume": np.isfinite(volume) & volume.mod(1).abs().gt(tolerance),
            "invalid_ohlc": complete_ohlc & inconsistent_ohlc,
            "duplicate_key": frame.duplicated(KEYS, keep=False),
            "non_trading_date": ~frame["Date"].isin(sessions),
        },
        index=frame.index,
    )


def load_quotes_clean(
    tickers=TOP_TICKERS,
    start=DEFAULT_START,
    end=DEFAULT_END,
    refresh=False,
    data_dir=None,
):
    ohlcv_params = {
        "tickers": list(tickers),
        "start": start,
        "end": end,
        "auto_adjust": False,
    }
    raw = load_or_download(
        "ohlcv",
        {"yfinance_version": yf.__version__, **ohlcv_params},
        lambda: yf.download(**ohlcv_params),
        data_dir=data_dir,
        refresh=refresh,
    )

    period_start = pd.Timestamp(start)
    period_end = pd.Timestamp(end) - pd.Timedelta(days=1)
    sessions = xcals.get_calendar("XNYS", start=period_start, end=period_end).sessions

    quotes = (
        raw.rename_axis("Date")
        .stack("Ticker")
        .reset_index()[KEYS + QUOTE_FIELDS]
        .sort_values(KEYS)
        .drop_duplicates()
        .reset_index(drop=True)
    )
    invalid = find_quality_issues(quotes, sessions).any(axis=1)
    return quotes.loc[~invalid, KEYS + QUOTE_FIELDS].reset_index(drop=True)


def add_targets(quotes, horizon=DEFAULT_HORIZON, threshold=DEFAULT_CLASS_THRESHOLD):
    df = quotes.sort_values(["Ticker", "Date"]).copy()
    by_ticker = df.groupby("Ticker", sort=False)

    df["target_date"] = by_ticker["Date"].shift(-horizon)
    future_price = by_ticker["Adj Close"].shift(-horizon)
    df["target_return"] = future_price / df["Adj Close"] - 1

    labels = pd.Series(pd.NA, index=df.index, dtype="Int64")
    valid = df["target_return"].notna()
    labels.loc[valid] = 0
    labels.loc[valid & (df["target_return"] < -threshold)] = -1
    labels.loc[valid & (df["target_return"] > threshold)] = 1
    df["target_class"] = labels
    return df


def add_base_features(quotes):
    df = quotes.sort_values(["Ticker", "Date"]).copy()
    by_ticker = df.groupby("Ticker", sort=False)

    df["ret_1d"] = by_ticker["Adj Close"].pct_change(1, fill_method=None)
    df["ret_5d"] = by_ticker["Adj Close"].pct_change(5, fill_method=None)
    df["ret_21d"] = by_ticker["Adj Close"].pct_change(21, fill_method=None)

    df["vol_5d"] = df.groupby("Ticker", sort=False)["ret_1d"].transform(lambda s: s.rolling(5).std())
    df["vol_21d"] = df.groupby("Ticker", sort=False)["ret_1d"].transform(lambda s: s.rolling(21).std())

    sma_21 = by_ticker["Adj Close"].transform(lambda s: s.rolling(21).mean())
    df["close_to_sma_21"] = df["Adj Close"] / sma_21 - 1

    df["log_volume"] = np.log1p(df["Volume"])
    vol_med_21 = by_ticker["Volume"].transform(lambda s: s.rolling(21).median()).replace(0, np.nan)
    df["volume_to_med_21"] = df["Volume"] / vol_med_21
    return df


def add_extended_features(quotes):
    df = add_base_features(quotes)
    by_ticker = df.groupby("Ticker", sort=False)

    df["vol_63d"] = df.groupby("Ticker", sort=False)["ret_1d"].transform(lambda s: s.rolling(63).std())
    df["vol_ratio_5_21"] = df["vol_5d"] / df["vol_21d"].replace(0, np.nan)
    df["vol_ratio_21_63"] = df["vol_21d"] / df["vol_63d"].replace(0, np.nan)
    df["intraday_range"] = (df["High"] - df["Low"]) / df["Close"]
    df["intraday_range_21"] = df.groupby("Ticker", sort=False)["intraday_range"].transform(
        lambda s: s.rolling(21).mean()
    )
    df["candle_body"] = (df["Close"] - df["Open"]) / df["Open"]

    df["ret_10d"] = by_ticker["Adj Close"].pct_change(10, fill_method=None)
    df["ret_63d"] = by_ticker["Adj Close"].pct_change(63, fill_method=None)
    df["mom_5_21"] = df["ret_5d"] - df["ret_21d"]

    delta = by_ticker["Adj Close"].diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.groupby(df["Ticker"], sort=False).transform(lambda s: s.rolling(14).mean())
    avg_loss = loss.groupby(df["Ticker"], sort=False).transform(lambda s: s.rolling(14).mean())
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi_14"] = 100 - 100 / (1 + rs)
    df.loc[(avg_loss == 0) & (avg_gain > 0), "rsi_14"] = 100.0
    df.loc[(avg_loss == 0) & (avg_gain == 0), "rsi_14"] = 50.0

    roll_high_21 = by_ticker["Adj Close"].transform(lambda s: s.rolling(21).max())
    roll_low_21 = by_ticker["Adj Close"].transform(lambda s: s.rolling(21).min())
    df["pos_in_range_21"] = (df["Adj Close"] - roll_low_21) / (roll_high_21 - roll_low_21).replace(0, np.nan)

    roll_max_63 = by_ticker["Adj Close"].transform(lambda s: s.rolling(63).max())
    df["drawdown_63"] = df["Adj Close"] / roll_max_63 - 1

    by_date = df.groupby("Date", sort=False)
    df["mkt_ret_5d"] = by_date["ret_5d"].transform("mean")
    df["mkt_ret_21d"] = by_date["ret_21d"].transform("mean")
    df["mkt_vol_21d"] = by_date["vol_21d"].transform("mean")
    df["rel_ret_21d"] = df["ret_21d"] - df["mkt_ret_21d"]
    df["rank_ret_21d"] = by_date["ret_21d"].rank(pct=True)
    return df


def split_by_dates(frame, splits=DEFAULT_SPLITS, feature_cols=None):
    required = ["target_date", "target_return", "target_class"]
    if feature_cols is not None:
        required = [*required, *feature_cols]
    valid = frame.dropna(subset=required).copy()
    valid["target_class"] = valid["target_class"].astype(int)

    result = {}
    for name, (start, end) in splits.items():
        start_ts = pd.Timestamp(start)
        end_ts = pd.Timestamp(end)
        # Исключаем строки, чей таргет выходит за правую границу сплита.
        mask = (valid["Date"] >= start_ts) & (valid["Date"] <= end_ts) & (valid["target_date"] <= end_ts)
        result[name] = valid.loc[mask].sort_values(["Date", "Ticker"]).reset_index(drop=True)
    return result


def purged_time_series_splits(dates, n_splits=5, gap=DEFAULT_HORIZON):
    dates_series = pd.Series(pd.to_datetime(dates)).reset_index(drop=True)
    unique_dates = np.sort(dates_series.unique())
    splitter = TimeSeriesSplit(n_splits=n_splits, gap=gap)

    for train_date_idx, val_date_idx in splitter.split(unique_dates):
        train_dates = unique_dates[train_date_idx]
        val_dates = unique_dates[val_date_idx]
        train_idx = np.flatnonzero(dates_series.isin(train_dates))
        val_idx = np.flatnonzero(dates_series.isin(val_dates))
        yield train_idx, val_idx


def prepare_dataset(
    horizon=DEFAULT_HORIZON,
    threshold=DEFAULT_CLASS_THRESHOLD,
    splits=DEFAULT_SPLITS,
    **load_kwargs,
):
    quotes = load_quotes_clean(**load_kwargs)
    df = add_base_features(quotes)
    df = add_targets(df, horizon=horizon, threshold=threshold)
    split_frames = split_by_dates(df, splits=splits, feature_cols=BASE_FEATURE_COLS)
    return split_frames, list(BASE_FEATURE_COLS)
