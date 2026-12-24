from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.main import load_quotes
from app.ml.classifier import FEATURES, ReturnClassifier, features_at
from app.ml.errors import InsufficientHistoryError, QuoteNotFoundError
from tests.quotes_factory import make_synthetic_quotes
from utils.dataset import add_extended_features

ARTIFACTS_DIR = Path("artifacts")


def test_feature_set() -> None:
    assert len(set(FEATURES)) == len(FEATURES) == 14
    assert "vol_63d" in FEATURES
    assert "target_class" not in FEATURES


def test_features_at_has_no_lookahead_leakage_and_handles_unsorted_quotes() -> None:
    quotes = make_synthetic_quotes(n_days=80, tickers=("AAA",))
    day = quotes.iloc[63]["Date"].date()

    before = features_at(quotes, "AAA", day)
    assert before.shape == (1, 14)

    shuffled = quotes.sample(frac=1.0, random_state=42)
    pd.testing.assert_frame_equal(before, features_at(shuffled, "AAA", day))

    altered = quotes.copy()
    altered.loc[64:, "Adj Close"] *= 10.0
    after = features_at(altered, "AAA", day)
    pd.testing.assert_frame_equal(before, after)


def test_features_at_rejects_missing_quote_short_history_duplicates_and_bad_values() -> None:
    quotes = make_synthetic_quotes(n_days=80, tickers=("AAA",))
    day = quotes.iloc[63]["Date"].date()

    with pytest.raises(QuoteNotFoundError):
        features_at(quotes, "UNKNOWN", day)

    with pytest.raises(QuoteNotFoundError):
        features_at(quotes, "AAA", date(2020, 1, 4))  # Saturday

    with pytest.raises(InsufficientHistoryError):
        features_at(quotes, "AAA", quotes.iloc[62]["Date"].date())

    duplicated = pd.concat([quotes, quotes.iloc[[10]]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate dates"):
        features_at(duplicated, "AAA", day)

    flat = quotes.copy()
    flat["Adj Close"] = 100.0  # zero std -> NaN vol ratios
    with pytest.raises(InsufficientHistoryError, match="Invalid features"):
        features_at(flat, "AAA", day)


def test_classifier_load_validation_and_prediction(tmp_path: Path) -> None:
    quotes = make_synthetic_quotes(n_days=90, tickers=("AAA",))
    rng = np.random.default_rng(42)
    quotes["Adj Close"] = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, size=len(quotes))))
    quotes["Close"] = quotes["Adj Close"]
    quotes["Open"] = quotes["Adj Close"] * 0.999
    quotes["High"] = quotes["Adj Close"] * 1.01
    quotes["Low"] = quotes["Adj Close"] * 0.99

    feats = add_extended_features(quotes).dropna(subset=FEATURES)
    labels = np.resize([-1, 0, 1], len(feats))

    pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=500))])
    pipe.fit(feats[FEATURES], labels)

    model_path = tmp_path / "classifier.joblib"
    joblib.dump(
        {
            "pipeline": pipe,
            "features": FEATURES,
            "version": "test-v1",
            "horizon": 21,
            "threshold": 0.03,
        },
        model_path,
    )
    classifier = ReturnClassifier.load(model_path)
    day = quotes.iloc[-1]["Date"].date()
    result = classifier.predict(quotes, "AAA", day)

    assert result.version == "test-v1"
    assert result.horizon == 21
    assert result.predicted_class in (-1, 0, 1)
    assert set(result.probabilities) == {"down", "neutral", "up"}
    assert sum(result.probabilities.values()) == pytest.approx(1.0)

    bad_path = tmp_path / "bad.joblib"
    joblib.dump({"pipeline": pipe}, bad_path)
    with pytest.raises(ValueError, match="missing keys"):
        ReturnClassifier.load(bad_path)

    with pytest.raises(ValueError, match="threshold"):
        ReturnClassifier(pipe, FEATURES, "test-v1", 21, float("nan"))

    with pytest.raises(ValueError, match="version"):
        ReturnClassifier(pipe, FEATURES, "  ", 21, 0.03)


def test_load_quotes_validates_csv(tmp_path: Path) -> None:
    quotes = make_synthetic_quotes(n_days=5, tickers=("AAA",))
    valid_path = tmp_path / "valid.csv"
    quotes.to_csv(valid_path, index=False)
    loaded = load_quotes(valid_path)
    assert len(loaded) == 5

    bad_date = tmp_path / "bad_date.csv"
    bad_df = quotes.astype({"Date": str})
    bad_df.loc[0, "Date"] = "not-a-date"
    bad_df.to_csv(bad_date, index=False)
    with pytest.raises(ValueError):
        load_quotes(bad_date)

    bad_price = tmp_path / "bad_price.csv"
    bad_num = quotes.astype({"Close": str})
    bad_num.loc[0, "Close"] = "oops"
    bad_num.to_csv(bad_price, index=False)
    with pytest.raises(ValueError):
        load_quotes(bad_price)

    dup_path = tmp_path / "dup.csv"
    pd.concat([quotes, quotes.iloc[[0]]], ignore_index=True).to_csv(dup_path, index=False)
    with pytest.raises(ValueError, match="duplicate"):
        load_quotes(dup_path)


@pytest.mark.skipif(
    not (ARTIFACTS_DIR / "classifier.joblib").is_file()
    or not (ARTIFACTS_DIR / "quotes.csv").is_file(),
    reason="Trained artifacts are not present locally",
)
def test_saved_classifier_reproduces_reference_prediction() -> None:
    classifier = ReturnClassifier.load(ARTIFACTS_DIR / "classifier.joblib")
    quotes = load_quotes(ARTIFACTS_DIR / "quotes.csv")

    result = classifier.predict(quotes, "AAPL", date(2025, 11, 10))

    assert result.version == "logreg-v1"
    assert result.horizon == 21
    assert result.predicted_class == 0
    np.testing.assert_allclose(
        [
            result.probabilities["down"],
            result.probabilities["neutral"],
            result.probabilities["up"],
        ],
        [0.343968, 0.346576, 0.309456],
        atol=1e-5,
    )
