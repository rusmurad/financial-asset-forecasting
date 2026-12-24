from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.ml.classifier import (
    FEATURES,
    InsufficientHistoryError,
    QuoteNotFoundError,
    ReturnClassifier,
    features_at,
)
from tests.quotes_factory import make_synthetic_quotes
from utils.dataset import add_extended_features

ARTIFACTS_DIR = Path("artifacts")


def test_feature_set() -> None:
    assert len(set(FEATURES)) == len(FEATURES) == 14
    assert "vol_63d" in FEATURES
    assert "target_class" not in FEATURES


def test_features_at_has_no_lookahead_leakage() -> None:
    quotes = make_synthetic_quotes(n_days=80, tickers=("AAA",))
    day = quotes.iloc[63]["Date"].date()

    before = features_at(quotes, "AAA", day)
    assert before.shape == (1, 14)

    altered = quotes.copy()
    altered.loc[64:, "Adj Close"] *= 10.0
    after = features_at(altered, "AAA", day)
    pd.testing.assert_frame_equal(before, after)


def test_features_at_rejects_missing_quote_and_short_history() -> None:
    quotes = make_synthetic_quotes(n_days=80, tickers=("AAA",))

    with pytest.raises(QuoteNotFoundError):
        features_at(quotes, "UNKNOWN", quotes.iloc[63]["Date"].date())

    with pytest.raises(QuoteNotFoundError):
        features_at(quotes, "AAA", date(2020, 1, 4))  # Saturday

    with pytest.raises(InsufficientHistoryError):
        features_at(quotes, "AAA", quotes.iloc[62]["Date"].date())


def test_classifier_predicts_on_synthetic_quotes(tmp_path: Path) -> None:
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


@pytest.mark.skipif(
    not (ARTIFACTS_DIR / "classifier.joblib").exists()
    or not (ARTIFACTS_DIR / "quotes.csv").exists(),
    reason="Trained artifacts are not present locally",
)
def test_saved_classifier_reproduces_reference_prediction() -> None:
    classifier = ReturnClassifier.load(ARTIFACTS_DIR / "classifier.joblib")
    quotes = pd.read_csv(ARTIFACTS_DIR / "quotes.csv", parse_dates=["Date"])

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
