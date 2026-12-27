from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.config import Settings
from app.dependencies import (
    get_forecast_service,
    get_prediction_repository,
    get_user_repository,
)
from app.main import app
from app.ml.classifier import FEATURES, ReturnClassifier
from app.ml.regressor import FEATURES as REGRESSION_FEATURES
from app.ml.regressor import ReturnRegressor
from app.ml.regressor import features_at as regression_features_at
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
        self.calls: list[tuple[str, date, date]] = []

    def predict(self, history: pd.DataFrame, ticker: str, day: date) -> RegressionPrediction:
        max_date = history["Date"].max().date()
        self.calls.append((ticker, day, max_date))
        if self.fail:
            raise RuntimeError("regressor failure")
        return RegressionPrediction(
            version="linear-v1",
            horizon=21,
            predicted_return=self.predicted_return,
        )


@dataclass
class ForwardEnv:
    client: TestClient
    headers: dict[str, str]
    other_headers: dict[str, str]
    predictions: InMemoryPredictionRepository
    regressor: FakeRegressor
    quotes: pd.DataFrame
    service: ForecastService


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
def env(jwt_secret: str) -> Iterator[ForwardEnv]:
    quotes, classifier = make_test_quotes_and_classifier()
    regressor = FakeRegressor()
    users = InMemoryUserRepository()
    predictions = InMemoryPredictionRepository()
    alice = users.add("alice", hash_password("correct-password"))
    bob = users.add("bob", hash_password("correct-password"))
    alice_token = create_access_token(alice.id, jwt_secret, timedelta(minutes=30))
    bob_token = create_access_token(bob.id, jwt_secret, timedelta(minutes=30))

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
    try:
        with TestClient(app) as client:
            yield ForwardEnv(
                client=client,
                headers={"Authorization": f"Bearer {alice_token}"},
                other_headers={"Authorization": f"Bearer {bob_token}"},
                predictions=predictions,
                regressor=regressor,
                quotes=quotes,
                service=service,
            )
    finally:
        app.dependency_overrides.clear()


def test_forward_requires_valid_auth(env: ForwardEnv, jwt_secret: str) -> None:
    day = env.quotes.iloc[-1]["Date"].date().isoformat()
    assert env.client.post("/forward", json={"ticker": "AAPL", "date": day}).status_code == 401

    expired = create_access_token(1, jwt_secret, timedelta(seconds=-1))
    response = env.client.post(
        "/forward",
        json={"ticker": "AAPL", "date": day},
        headers={"Authorization": f"Bearer {expired}"},
    )
    assert response.status_code == 401
    assert env.predictions.list_by_user(1) == []


def test_forward_classification_mode_and_user_attribution(env: ForwardEnv) -> None:
    day = env.quotes.iloc[-1]["Date"].date().isoformat()

    response = env.client.post(
        "/forward",
        json={"ticker": " aapl ", "date": day},
        headers=env.headers,
    )

    assert response.status_code == 200
    body = response.json()
    assert body["prediction_id"] == 1
    assert body["ticker"] == "AAPL"
    assert body["date"] == day
    assert body["classification"]["version"] == "logreg-v1"
    assert body["classification"]["horizon"] == 21
    assert body["classification"]["predicted_class"] in (-1, 0, 1)
    assert sum(body["classification"]["probabilities"].values()) == pytest.approx(1.0)
    assert "regression" not in body
    assert env.regressor.calls == []

    second = env.client.post(
        "/forward",
        json={"ticker": "AAPL", "date": day, "model": "classification"},
        headers=env.other_headers,
    )
    assert second.status_code == 200
    assert len(env.predictions.list_by_user(1)) == 1
    assert len(env.predictions.list_by_user(2)) == 1


def test_forward_regression_mode_receives_cutoff_history(env: ForwardEnv) -> None:
    day = env.quotes.iloc[70]["Date"].date()

    response = env.client.post(
        "/forward",
        json={"ticker": "AAPL", "date": day.isoformat(), "model": "regression"},
        headers=env.headers,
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
    assert env.regressor.calls == [("AAPL", day, day)]


def test_forward_both_mode_creates_single_record(env: ForwardEnv) -> None:
    day = env.quotes.iloc[-1]["Date"].date().isoformat()

    response = env.client.post(
        "/forward",
        json={"ticker": "AAPL", "date": day, "model": "both"},
        headers=env.headers,
    )

    assert response.status_code == 200
    body = response.json()
    assert body["prediction_id"] == 1
    assert body["classification"]["version"] == "logreg-v1"
    assert body["regression"]["version"] == "linear-v1"
    records = env.predictions.list_by_user(1)
    assert len(records) == 1
    assert records[0].classification is not None
    assert records[0].regression is not None


def test_forward_both_mode_does_not_save_partial_result_on_error(env: ForwardEnv) -> None:
    env.regressor.fail = True
    day = env.quotes.iloc[-1]["Date"].date().isoformat()

    with pytest.raises(RuntimeError, match="regressor failure"):
        env.client.post(
            "/forward",
            json={"ticker": "AAPL", "date": day, "model": "both"},
            headers=env.headers,
        )

    assert env.predictions.list_by_user(1) == []


def test_forward_rejects_non_finite_regression_before_saving(env: ForwardEnv) -> None:
    env.regressor.predicted_return = float("nan")
    day = env.quotes.iloc[-1]["Date"].date().isoformat()

    with pytest.raises(ValidationError):
        env.client.post(
            "/forward",
            json={"ticker": "AAPL", "date": day, "model": "regression"},
            headers=env.headers,
        )

    assert env.predictions.list_by_user(1) == []


def test_forward_returns_503_when_regressor_not_configured(env: ForwardEnv) -> None:
    env.service.regressor = None
    day = env.quotes.iloc[-1]["Date"].date().isoformat()

    for model in ("regression", "both"):
        response = env.client.post(
            "/forward",
            json={"ticker": "AAPL", "date": day, "model": model},
            headers=env.headers,
        )
        assert response.status_code == 503
    assert env.predictions.list_by_user(1) == []


def test_forward_validation_and_domain_errors(env: ForwardEnv) -> None:
    valid_day = env.quotes.iloc[-1]["Date"].date().isoformat()
    too_early_history_day = env.quotes.iloc[10]["Date"].date().isoformat()

    assert (
        env.client.post(
            "/forward",
            json={"ticker": "AAPL", "date": valid_day, "model": "unknown"},
            headers=env.headers,
        ).status_code
        == 422
    )

    for model in ("classification", "regression"):
        assert (
            env.client.post(
                "/forward",
                json={"ticker": "AAPL", "date": "2023-04-08", "model": model},
                headers=env.headers,
            ).status_code
            == 404
        )
        assert (
            env.client.post(
                "/forward",
                json={"ticker": "ZZZZ", "date": valid_day, "model": model},
                headers=env.headers,
            ).status_code
            == 404
        )

    assert (
        env.client.post(
            "/forward",
            json={"ticker": "AAPL", "date": too_early_history_day, "model": "classification"},
            headers=env.headers,
        ).status_code
        == 400
    )

    for bad_date in ("2022-12-30", "2026-01-02"):
        assert (
            env.client.post(
                "/forward",
                json={"ticker": "AAPL", "date": bad_date, "model": "classification"},
                headers=env.headers,
            ).status_code
            == 400
        )

    assert env.predictions.list_by_user(1) == []


def test_forward_returns_503_when_artifacts_missing(jwt_secret: str) -> None:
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


def test_settings_rejects_inverted_forecast_date_range(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FORECAST_START_DATE", "2025-12-31")
    monkeypatch.setenv("FORECAST_END_DATE", "2023-01-01")
    with pytest.raises(ValidationError):
        Settings()  # type: ignore[call-arg]


def test_forward_real_regressor(env: ForwardEnv) -> None:
    X = pd.DataFrame(
        [
            [0.01, 0.02, 0.03],
            [0.02, 0.04, 0.01],
            [-0.01, 0.03, 0.05],
            [0.03, -0.02, 0.04],
            [-0.02, -0.01, 0.02],
        ],
        columns=REGRESSION_FEATURES,
    )

    y = np.array([0.03, 0.02, -0.01, 0.04, -0.02])

    model = LinearRegression().fit(X, y)

    regressor = ReturnRegressor(
        pipeline=model,
        features=REGRESSION_FEATURES,
        version="linreg-v1",
        horizon=21,
    )

    env.service.regressor = regressor

    day = env.quotes.iloc[-1]["Date"].date()

    features = regression_features_at(env.quotes, "AAPL", day)
    expected = float(model.predict(features)[0])

    response = env.client.post(
        "/forward",
        headers=env.headers,
        json={
            "ticker": "AAPL",
            "date": day.isoformat(),
            "model": "regression",
        },
    )

    assert response.status_code == 200

    body = response.json()

    assert body["ticker"] == "AAPL"
    assert body["date"] == day.isoformat()
    assert body["regression"]["version"] == "linreg-v1"
    assert body["regression"]["horizon"] == 21
    assert body["regression"]["predicted_return"] == pytest.approx(expected)
    assert "classification" not in body

    records = env.predictions.list_by_user(1)

    assert len(records) == 1
    assert records[0].id == body["prediction_id"]
    assert records[0].requested_model == "regression"
    assert records[0].regression is not None
    assert records[0].regression.predicted_return == pytest.approx(expected)
    assert records[0].classification is None

    both_response = env.client.post(
        "/forward",
        headers=env.headers,
        json={
            "ticker": "AAPL",
            "date": day.isoformat(),
            "model": "both",
        },
    )

    assert both_response.status_code == 200

    both_body = both_response.json()

    assert "classification" in both_body
    assert "regression" in both_body
    assert both_body["regression"] == body["regression"]
    assert both_body["prediction_id"] != body["prediction_id"]

    records = env.predictions.list_by_user(1)

    assert len(records) == 2

    both_record = next(record for record in records if record.id == both_body["prediction_id"])

    assert both_record.requested_model == "both"
    assert both_record.classification is not None
    assert both_record.regression is not None
    assert both_record.regression.predicted_return == pytest.approx(expected)
