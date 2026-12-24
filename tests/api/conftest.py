from collections.abc import Iterator

import pytest

from app.config import get_settings

TEST_SECRET = "test-only-secret-that-is-long-enough-123"


@pytest.fixture(autouse=True)
def jwt_secret(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    monkeypatch.setenv("JWT_SECRET", TEST_SECRET)
    monkeypatch.setenv("ACCESS_TOKEN_EXPIRE_MINUTES", "30")
    get_settings.cache_clear()
    yield TEST_SECRET
    get_settings.cache_clear()
