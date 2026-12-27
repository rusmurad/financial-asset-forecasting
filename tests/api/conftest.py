from collections.abc import Iterator
from pathlib import Path

import pytest

from app.config import get_database_settings, get_settings
from app.dependencies import get_request_log_writer
from app.main import app
from app.repositories.request_logs import InMemoryRequestLogRepository

TEST_SECRET = "test-only-secret-that-is-long-enough-123"
TEST_POSTGRES_PASSWORD = "test-only-postgres-password"


@pytest.fixture(autouse=True)
def jwt_secret(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[str]:
    monkeypatch.setenv("JWT_SECRET", TEST_SECRET)
    monkeypatch.setenv("ACCESS_TOKEN_EXPIRE_MINUTES", "30")
    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path))
    monkeypatch.setenv("POSTGRES_HOST", "localhost")
    monkeypatch.setenv("POSTGRES_PORT", "5432")
    monkeypatch.setenv("POSTGRES_DB", "forecasting_test")
    monkeypatch.setenv("POSTGRES_USER", "forecasting_test")
    monkeypatch.setenv("POSTGRES_PASSWORD", TEST_POSTGRES_PASSWORD)
    get_settings.cache_clear()
    get_database_settings.cache_clear()
    test_logs = InMemoryRequestLogRepository()
    app.dependency_overrides[get_request_log_writer] = lambda: test_logs.add
    try:
        yield TEST_SECRET
    finally:
        app.dependency_overrides.pop(get_request_log_writer, None)
        get_settings.cache_clear()
        get_database_settings.cache_clear()
