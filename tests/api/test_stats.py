from collections.abc import Iterator
from datetime import timedelta

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.dependencies import (
    get_request_log_repository,
    get_user_repository,
)
from app.main import app
from app.middleware import RequestStatsMiddleware
from app.repositories.request_logs import InMemoryRequestLogRepository, RequestLogEntry
from app.repositories.users import InMemoryUserRepository
from app.security import create_access_token, hash_password
from app.services.stats import summarize


def test_summarize_quantiles_and_empty() -> None:
    stats = summarize([10.0, 20.0, 30.0, 40.0], errors=1)
    assert stats.total == 4
    assert stats.errors == 1
    assert stats.p50_ms == 25.0
    assert stats.p95_ms == pytest.approx(38.5)
    assert stats.p99_ms == pytest.approx(39.7)

    empty = summarize([], errors=0)
    assert empty.total == 0
    assert empty.errors == 0
    assert empty.p50_ms is None
    assert empty.p95_ms is None
    assert empty.p99_ms is None


@pytest.fixture
def stats_client(
    jwt_secret: str,
) -> Iterator[tuple[TestClient, InMemoryRequestLogRepository, dict[str, str]]]:
    logs = InMemoryRequestLogRepository()
    users = InMemoryUserRepository()
    user = users.add("alice", hash_password("correct-password"))
    token = create_access_token(user.id, jwt_secret, timedelta(minutes=30))
    headers = {"Authorization": f"Bearer {token}"}

    app.dependency_overrides[get_request_log_repository] = lambda: logs
    app.dependency_overrides[get_user_repository] = lambda: users
    with TestClient(app) as client:
        yield client, logs, headers
    app.dependency_overrides.clear()


def test_stats_counts_requests_and_excludes_service_paths(
    stats_client: tuple[TestClient, InMemoryRequestLogRepository, dict[str, str]],
) -> None:
    client, logs, headers = stats_client

    initial = client.get("/stats")
    assert initial.status_code == 200
    assert initial.json() == {
        "total": 0,
        "errors": 0,
        "p50_ms": None,
        "p95_ms": None,
        "p99_ms": None,
    }

    assert client.get("/info").status_code == 200
    assert (
        client.post(
            "/forward",
            json={"ticker": "AAPL", "date": "2025-11-10", "model": "unknown"},
            headers=headers,
        ).status_code
        == 422
    )
    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").status_code == 200

    first = client.get("/stats")
    second = client.get("/stats")
    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json() == second.json()

    body = first.json()
    assert body["total"] == 2
    assert body["errors"] == 1
    assert body["p50_ms"] >= 0
    assert body["p95_ms"] >= body["p50_ms"]
    assert body["p99_ms"] >= body["p95_ms"]
    assert [entry.path for entry in logs.list_all()] == ["/info", "/forward"]


def test_stats_middleware_records_500_on_unhandled_error() -> None:
    logs = InMemoryRequestLogRepository()
    temp_app = FastAPI()
    temp_app.add_middleware(RequestStatsMiddleware, fastapi_app=temp_app)
    temp_app.dependency_overrides[get_request_log_repository] = lambda: logs

    @temp_app.get("/boom")
    def boom() -> None:
        raise RuntimeError("boom")

    with TestClient(temp_app, raise_server_exceptions=False) as client:
        response = client.get("/boom")

    assert response.status_code == 500
    entries = logs.list_all()
    assert len(entries) == 1
    assert entries[0].status_code == 500
    assert entries[0].path == "/boom"


def test_stats_logging_failure_does_not_break_response() -> None:
    class BrokenLogs:
        def add(self, entry: RequestLogEntry) -> None:
            raise RuntimeError("db down")

        def list_all(self) -> list[RequestLogEntry]:
            return []

    app.dependency_overrides[get_request_log_repository] = lambda: BrokenLogs()
    try:
        with TestClient(app) as client:
            response = client.get("/info")
        assert response.status_code == 200
    finally:
        app.dependency_overrides.clear()
