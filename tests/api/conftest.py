from collections.abc import Iterator
from pathlib import Path

import pytest

from app.config import get_settings
from app.dependencies import _temporary_predictions, _temporary_request_logs

TEST_SECRET = "test-only-secret-that-is-long-enough-123"


@pytest.fixture(autouse=True)
def jwt_secret(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[str]:
    monkeypatch.setenv("JWT_SECRET", TEST_SECRET)
    monkeypatch.setenv("ACCESS_TOKEN_EXPIRE_MINUTES", "30")
    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path))
    get_settings.cache_clear()
    _temporary_request_logs.clear()
    _temporary_predictions.clear()
    yield TEST_SECRET
    _temporary_request_logs.clear()
    _temporary_predictions.clear()
    get_settings.cache_clear()
