from collections.abc import Iterator
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.config import get_settings
from app.dependencies import (
    get_forecast_service,
    get_prediction_repository,
    get_user_repository,
)
from app.main import app
from app.ml.classifier import FEATURES, ReturnClassifier
from app.repositories.predictions import InMemoryPredictionRepository
from app.repositories.users import InMemoryUserRepository
from app.security import create_access_token, hash_password
from app.services.forecast import ForecastService, RegressionPrediction
from tests.quotes_factory import make_synthetic_quotes
from utils.dataset import add_extended_features


class FakeRegressor:
    def __init__(self, predicted_return: float = 0.025, fail: bool = False) -> None:
        self.predicted_return = predicted_return
        self.fail = fail
        self.calls: list[tuple[str, date, int]] = []

    def predict(self, history: pd.DataFrame, ticker: str, day: date) -> RegressionPrediction:
        self.calls.append((ticker, day, len(history)))
        if self.fail:
            raise RuntimeError("regressor failure")
        return RegressionPrediction(
            version="linear-v1",
            horizon=21,
            predicted_return=self.predicted_return,
        )


def make_test_quotes_and_classifier() -> tuple[pd.DataFrame, ReturnClassifier]:
    quotes = make_synthetic_quotes(n_days=90, tickers=("AAPL",), start="2023-01-03")
    rng = np.random.default_rng(7)
    quotes["Adj Close"] = 150.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, size=len(quotes))))
    quotes["Close"] = quotes["Adj Close"]
    quotes["Open"] = quotes["Adj Close"] * 0.998
    quotes["High"] = quotes["Adj Close"] * 1.01
    quotes["Low"] = quotes["Adj Close"] * 0.99

    feats = add_extended_features(quotes).dropna(subset=FEATURES)
    labels = np.resize([-1, 0, 1], len(feats))
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=500))])
    pipe.fit(feats[FEATURES], labels)

    classifier = ReturnClassifier(
        pipeline=pipe,
        features=FEATURES,
        version="logreg-v1",
        horizon=21,
        threshold=0.03,
    )
    return quotes, classifier


@pytest.fixture
def env(
    jwt_secret: str,
) -> Iterator[
    tuple[
        TestClient,
        dict[str, str],
        InMemoryPredictionRepository,
        FakeRegressor,
        pd.DataFrame,
    ]
]:
    quotes, classifier = make_test_quotes_and_classifier()
    regressor = FakeRegressor()
    users = InMemoryUserRepository()
    predictions = InMemoryPredictionRepository()
    user = users.add("alice", hash_password("correct-password"))
    token = create_access_token(user.id, jwt_secret, timedelta(minutes=30))
    headers = {"Authorization": f"Bearer {token}"}

    service = ForecastService(
        quotes=quotes,
        classifier=classifier,
        regressor=regressor,
        start_date=date(2023, 1, 1),
        end_date=date(2025, 12, 31),
    )

    app.dependency_overrides[get_user_repository] = lambda: users
    app.dependency_overrides[get_prediction_repository] = lambda: predictions
    app.dependency_overrides[get_forecast_service] = lambda: service
    with TestClient(app) as client:
        yield client, headers, predictions, regressor, quotes
    app.dependency_overrides.clear()


def test_forward_requires_auth(
    env: tuple[
        TestClient, dict[str, str], InMemoryPredictionRepository, FakeRegressor, pd.DataFrame
    ],
) -> None:
    client, _, predictions, _, quotes = env
    day = quotes.iloc[-1]["Date"].date().isoformat()
    response = client.post("/forward", json={"ticker": "AAPL", "date": day})
    assert response.status_code == 401
    assert predictions.list_by_user(1) == []


def test_forward_classification_mode(
    env: tuple[
        TestClient, dict[str, str], InMemoryPredictionRepository, FakeRegressor, pd.DataFrame
    ],
) -> None:
    client, headers, predictions, regressor, quotes = env
    day = quotes.iloc[-1]["Date"].date().isoformat()

    response = client.post(
        "/forward",
        json={"ticker": " aapl ", "date": day, "model": "classification"},
        headers=headers,
    )

    assert response.status_code == 200
    body = response.json()
    assert body["prediction_id"] == 1
    assert body["ticker"] == "AAPL"
    assert body["date"] == day
    assert body["classification"]["version"] == "logreg-v1"
    assert body["classification"]["horizon"] == 21
    assert body["classification"]["predicted_class"] in (-1, 0, 1)
    probs = body["classification"]["probabilities"]
    assert sum(probs.values()) == pytest.approx(1.0)
    assert "regression" not in body
    assert regressor.calls == []
    assert len(predictions.list_by_user(1)) == 1


def test_forward_regression_mode(
    env: tuple[
        TestClient, dict[str, str], InMemoryPredictionRepository, FakeRegressor, pd.DataFrame
    ],
) -> None:
    client, headers, predictions, regressor, quotes = env
    day = quotes.iloc[-1]["Date"].date().isoformat()

    response = client.post(
        "/forward",
        json={"ticker": "AAPL", "date": day, "model": "regression"},
        headers=headers,
    )

    assert response.status_code == 200
    body = response.json()
    assert body["prediction_id"] == 1
    assert "classification" not in body
    assert body["regression"] == {
        "version": "linear-v1",
        "horizon": 21,
        "predicted_return": 0.025,
    }
    assert len(regressor.calls) == 1
    assert len(predictions.list_by_user(1)) == 1


def test_forward_both_mode_creates_single_record(
    env: tuple[
        TestClient, dict[str, str], InMemoryPredictionRepository, FakeRegressor, pd.DataFrame
    ],
) -> None:
    client, headers, predictions, regressor, quotes = env
    day = quotes.iloc[-1]["Date"].date().isoformat()

    response = client.post(
        "/forward",
        json={"ticker": "AAPL", "date": day, "model": "both"},
        headers=headers,
    )

    assert response.status_code == 200
    body = response.json()
    assert body["prediction_id"] == 1
    assert body["classification"]["version"] == "logreg-v1"
    assert body["regression"]["version"] == "linear-v1"
    assert len(regressor.calls) == 1
    records = predictions.list_by_user(1)
    assert len(records) == 1
    assert records[0].classification is not None
    assert records[0].regression is not None


def test_forward_both_mode_does_not_save_partial_result_on_error(
    env: tuple[
        TestClient, dict[str, str], InMemoryPredictionRepository, FakeRegressor, pd.DataFrame
    ],
) -> None:
    client, headers, predictions, regressor, quotes = env
    regressor.fail = True
    day = quotes.iloc[-1]["Date"].date().isoformat()

    with pytest.raises(RuntimeError, match="regressor failure"):
        client.post(
            "/forward",
            json={"ticker": "AAPL", "date": day, "model": "both"},
            headers=headers,
        )

    assert predictions.list_by_user(1) == []


def test_forward_validation_and_domain_errors(
    env: tuple[
        TestClient, dict[str, str], InMemoryPredictionRepository, FakeRegressor, pd.DataFrame
    ],
) -> None:
    client, headers, predictions, _, quotes = env
    valid_day = quotes.iloc[-1]["Date"].date().isoformat()
    too_early_history_day = quotes.iloc[10]["Date"].date().isoformat()

    bad_model = client.post(
        "/forward",
        json={"ticker": "AAPL", "date": valid_day, "model": "unknown"},
        headers=headers,
    )
    assert bad_model.status_code == 422

    weekend = client.post(
        "/forward",
        json={"ticker": "AAPL", "date": "2023-04-08", "model": "classification"},
        headers=headers,
    )
    assert weekend.status_code == 404

    unknown_ticker = client.post(
        "/forward",
        json={"ticker": "ZZZZ", "date": valid_day, "model": "classification"},
        headers=headers,
    )
    assert unknown_ticker.status_code == 404

    short_history = client.post(
        "/forward",
        json={"ticker": "AAPL", "date": too_early_history_day, "model": "classification"},
        headers=headers,
    )
    assert short_history.status_code == 400

    out_of_range = client.post(
        "/forward",
        json={"ticker": "AAPL", "date": "2022-12-30", "model": "classification"},
        headers=headers,
    )
    assert out_of_range.status_code == 400
    assert predictions.list_by_user(1) == []


def test_forward_returns_503_when_artifacts_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    jwt_secret: str,
) -> None:
    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path))
    get_settings.cache_clear()

    users = InMemoryUserRepository()
    user = users.add("alice", hash_password("correct-password"))
    token = create_access_token(user.id, jwt_secret, timedelta(minutes=30))
    app.dependency_overrides[get_user_repository] = lambda: users
    try:
        with TestClient(app) as client:
            response = client.post(
                "/forward",
                json={"ticker": "AAPL", "date": "2025-11-10", "model": "classification"},
                headers={"Authorization": f"Bearer {token}"},
            )
            assert response.status_code == 503
    finally:
        app.dependency_overrides.clear()
        get_settings.cache_clear()
