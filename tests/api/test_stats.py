from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.exc import SQLAlchemyError

from app.db.models import RequestLogModel
from app.dependencies import (
    get_request_log_repository,
    get_request_log_writer,
    get_user_repository,
)
from app.main import app
from app.middleware import RequestStatsMiddleware
from app.repositories.postgres_request_logs import PostgresRequestLogRepository
from app.repositories.request_logs import InMemoryRequestLogRepository, RequestLogEntry
from app.repositories.users import InMemoryUserRepository
from app.security import create_access_token, hash_password
from app.services.stats import summarize


def test_summarize_quantiles_single_and_empty() -> None:
    stats = summarize([10.0, 20.0, 30.0, 40.0], errors=1)
    assert stats.total == 4
    assert stats.errors == 1
    assert stats.p50_ms == 25.0
    assert stats.p95_ms == pytest.approx(38.5)
    assert stats.p99_ms == pytest.approx(39.7)

    single = summarize([42.0], errors=0)
    assert single.total == 1
    assert single.p50_ms == 42.0
    assert single.p95_ms == 42.0
    assert single.p99_ms == 42.0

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
    app.dependency_overrides[get_request_log_writer] = lambda: logs.add
    app.dependency_overrides[get_user_repository] = lambda: users
    try:
        with TestClient(app) as client:
            yield client, logs, headers
    finally:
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

    assert client.get("/info?token=secret").status_code == 200
    assert (
        client.post(
            "/forward",
            json={"ticker": "AAPL", "date": "2025-11-10", "model": "unknown"},
            headers=headers,
        ).status_code
        == 422
    )
    assert client.get("/does-not-exist/secret-id").status_code == 404
    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").status_code == 200
    assert client.get("/favicon.ico").status_code == 404
    assert client.get("/stats/").status_code == 200

    first = client.get("/stats")
    second = client.get("/stats")
    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json() == second.json()

    body = first.json()
    assert body["total"] == 3
    assert body["errors"] == 2
    assert body["p50_ms"] >= 0
    assert body["p95_ms"] >= body["p50_ms"]
    assert body["p99_ms"] >= body["p95_ms"]
    assert [entry.path for entry in logs.list_all()] == ["/info", "/forward", "<unmatched>"]


def test_stats_middleware_captures_route_template_and_500() -> None:
    logs = InMemoryRequestLogRepository()
    temp_app = FastAPI()
    temp_app.add_middleware(RequestStatsMiddleware, fastapi_app=temp_app)
    temp_app.dependency_overrides[get_request_log_writer] = lambda: logs.add

    @temp_app.get("/items/{item_id}")
    def read_item(item_id: int) -> dict[str, int]:
        return {"item_id": item_id}

    @temp_app.get("/boom")
    def boom() -> None:
        raise RuntimeError("boom")

    with TestClient(temp_app, raise_server_exceptions=False) as client:
        assert client.get("/items/123?secret=1").status_code == 200
        assert client.get("/boom").status_code == 500

    entries = logs.list_all()
    assert [(e.path, e.status_code) for e in entries] == [
        ("/items/{item_id}", 200),
        ("/boom", 500),
    ]


def test_stats_logging_failure_does_not_break_200_or_mask_500() -> None:
    def broken_writer(entry: RequestLogEntry) -> None:
        raise RuntimeError("db down")

    temp_app = FastAPI()
    temp_app.add_middleware(RequestStatsMiddleware, fastapi_app=temp_app)
    temp_app.dependency_overrides[get_request_log_writer] = lambda: broken_writer

    @temp_app.get("/ok")
    def ok() -> dict[str, bool]:
        return {"ok": True}

    @temp_app.get("/fail")
    def fail() -> None:
        raise RuntimeError("app failure")

    with TestClient(temp_app, raise_server_exceptions=False) as client:
        assert client.get("/ok").status_code == 200
        assert client.get("/fail").status_code == 500


def test_postgres_request_log_repository_add_list_and_rollback() -> None:
    class FakeSession:
        def __init__(self, fail_commit: bool = False) -> None:
            self.fail_commit = fail_commit
            self.rows: list[RequestLogModel] = []
            self.committed = 0
            self.rolled_back = 0

        def add(self, row: RequestLogModel) -> None:
            self.rows.append(row)

        def commit(self) -> None:
            if self.fail_commit:
                raise SQLAlchemyError("db error")
            self.committed += 1

        def rollback(self) -> None:
            self.rolled_back += 1

        def scalars(self, statement: Any) -> list[RequestLogModel]:
            return list(self.rows)

    now = datetime.now(UTC)
    entry = RequestLogEntry(
        method="POST",
        path="/forward",
        status_code=200,
        duration_ms=12.5,
        created_at=now,
    )

    session: Any = FakeSession()
    repo = PostgresRequestLogRepository(session)
    repo.add(entry)
    assert session.committed == 1
    assert repo.list_all() == [entry]

    failing_session: Any = FakeSession(fail_commit=True)
    with pytest.raises(SQLAlchemyError):
        PostgresRequestLogRepository(failing_session).add(entry)
    assert failing_session.rolled_back == 1
