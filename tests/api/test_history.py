from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient

from app.dependencies import get_prediction_repository, get_user_repository
from app.main import app
from app.repositories.predictions import InMemoryPredictionRepository
from app.repositories.users import InMemoryUserRepository
from app.schemas import ClassificationResult, ClassProbabilities, RegressionResult
from app.security import create_access_token


@dataclass
class HistoryEnv:
    client: TestClient
    headers: dict[str, str]
    other_headers: dict[str, str]
    predictions: InMemoryPredictionRepository


@pytest.fixture
def env(jwt_secret: str) -> Iterator[HistoryEnv]:
    users = InMemoryUserRepository()
    predictions = InMemoryPredictionRepository()

    alice = users.add("alice", "unused-test-hash")
    bob = users.add("bob", "unused-test-hash")

    alice_token = create_access_token(alice.id, jwt_secret, timedelta(minutes=30))

    bob_token = create_access_token(bob.id, jwt_secret, timedelta(minutes=30))

    regression = RegressionResult(
        version="linreg-v1",
        horizon=21,
        predicted_return=0.025,
    )

    classification = ClassificationResult(
        version="logreg-v1",
        horizon=21,
        predicted_class=1,
        probabilities=ClassProbabilities(
            down=0.2,
            neutral=0.3,
            up=0.5,
        ),
    )

    predictions.add(
        user_id=alice.id,
        ticker="AAPL",
        quote_date=date(2025, 1, 10),
        requested_model="regression",
        classification=None,
        regression=regression,
    )

    predictions.add(
        user_id=alice.id,
        ticker="MSFT",
        quote_date=date(2025, 2, 10),
        requested_model="classification",
        classification=classification,
        regression=None,
    )

    predictions.add(
        user_id=alice.id,
        ticker="AAPL",
        quote_date=date(2025, 3, 10),
        requested_model="both",
        classification=classification,
        regression=regression,
    )

    predictions.add(
        user_id=bob.id,
        ticker="AAPL",
        quote_date=date(2025, 1, 10),
        requested_model="regression",
        classification=None,
        regression=regression,
    )

    app.dependency_overrides[get_user_repository] = lambda: users
    app.dependency_overrides[get_prediction_repository] = lambda: predictions

    try:
        with TestClient(app) as client:
            yield HistoryEnv(
                client=client,
                headers={"Authorization": f"Bearer {alice_token}"},
                other_headers={"Authorization": f"Bearer {bob_token}"},
                predictions=predictions,
            )
    finally:
        app.dependency_overrides.clear()


def test_get_history(env: HistoryEnv) -> None:
    response = env.client.get("/history", headers=env.headers)

    assert response.status_code == 200

    body = response.json()

    assert body["limit"] == 50
    assert body["offset"] == 0
    assert len(body["items"]) == 3

    assert [item["prediction_id"] for item in body["items"]] == [3, 2, 1]

    assert body["items"][0]["classification"] is not None
    assert body["items"][0]["regression"] is not None


@pytest.mark.parametrize(
    ("params", "expected_ids"),
    [
        ({"ticker": "AAPL"}, [3, 1]),
        ({"ticker": " aapl "}, [3, 1]),
        ({"ticker": "MSFT"}, [2]),
        ({"model": "regression"}, [1]),
        ({"model": "classification"}, [2]),
        ({"model": "both"}, [3]),
        ({"date_from": "2025-02-10"}, [3, 2]),
        ({"date_to": "2025-02-10"}, [2, 1]),
        (
            {"date_from": "2025-02-10", "date_to": "2025-02-10"},
            [2],
        ),
        (
            {
                "ticker": "AAPL",
                "model": "both",
                "date_from": "2025-01-01",
                "date_to": "2025-12-31",
            },
            [3],
        ),
        ({"ticker": "GOOG"}, []),
    ],
)
def test_history_filters(
    env: HistoryEnv,
    params: dict[str, str],
    expected_ids: list[int],
) -> None:
    response = env.client.get(
        "/history",
        headers=env.headers,
        params=params,
    )

    assert response.status_code == 200

    items = response.json()["items"]

    assert [item["prediction_id"] for item in items] == expected_ids


def test_history_pagination(env: HistoryEnv) -> None:
    response = env.client.get(
        "/history",
        headers=env.headers,
        params={"limit": 1, "offset": 1},
    )

    assert response.status_code == 200

    body = response.json()

    assert body["limit"] == 1
    assert body["offset"] == 1
    assert len(body["items"]) == 1
    assert body["items"][0]["prediction_id"] == 2


def test_history_filters_before_pagination(env: HistoryEnv) -> None:
    response = env.client.get(
        "/history",
        headers=env.headers,
        params={"ticker": "AAPL", "limit": 1, "offset": 1},
    )

    assert response.status_code == 200

    items = response.json()["items"]

    assert len(items) == 1
    assert items[0]["prediction_id"] == 1


def test_history_offset_out_of_range(env: HistoryEnv) -> None:
    response = env.client.get(
        "/history",
        headers=env.headers,
        params={"offset": 100},
    )

    assert response.status_code == 200
    assert response.json()["items"] == []


@pytest.mark.parametrize(
    "params",
    [
        {"limit": "0"},
        {"limit": "101"},
        {"offset": "-1"},
        {"ticker": "   "},
        {"ticker": "ABCDEFGHIJK"},
        {"model": "unknown"},
        {"date_from": "invalid-date"},
        {"date_from": "2025-12-01", "date_to": "2025-01-01"},
        {"unknown_parameter": "value"},
        {"user_id": "2"},
    ],
)
def test_history_validation_errors(
    env: HistoryEnv,
    params: dict[str, str],
) -> None:
    response = env.client.get(
        "/history",
        headers=env.headers,
        params=params,
    )

    assert response.status_code == 422


@pytest.mark.parametrize("method", ["GET", "DELETE"])
def test_history_requires_authentication(
    env: HistoryEnv,
    method: str,
) -> None:
    response = env.client.request(method, "/history")

    assert response.status_code == 401
    assert len(env.predictions.list_by_user(1)) == 3


def test_history_user_isolation(env: HistoryEnv) -> None:
    response = env.client.get(
        "/history",
        headers=env.other_headers,
    )

    assert response.status_code == 200

    items = response.json()["items"]

    assert len(items) == 1
    assert items[0]["prediction_id"] == 4


def test_delete_history(env: HistoryEnv) -> None:
    response = env.client.delete(
        "/history",
        headers=env.headers,
    )

    assert response.status_code == 200
    assert response.json()["deleted"] == 3

    history = env.client.get("/history", headers=env.headers)

    assert history.status_code == 200
    assert history.json()["items"] == []
    assert env.predictions.list_by_user(1) == []


def test_delete_history_preserves_other_users(env: HistoryEnv) -> None:
    response = env.client.delete(
        "/history",
        headers=env.headers,
    )

    assert response.status_code == 200

    other_history = env.client.get(
        "/history",
        headers=env.other_headers,
    )

    assert other_history.status_code == 200

    items = other_history.json()["items"]

    assert len(items) == 1
    assert items[0]["prediction_id"] == 4


def test_delete_empty_history(env: HistoryEnv) -> None:
    first = env.client.delete("/history", headers=env.headers)
    second = env.client.delete("/history", headers=env.headers)

    assert first.status_code == 200
    assert first.json()["deleted"] == 3

    assert second.status_code == 200
    assert second.json()["deleted"] == 0
