from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import jwt
import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.config import Settings
from app.db.session import get_db
from app.dependencies import get_user_repository, require_admin
from app.main import app
from app.repositories.users import InMemoryUserRepository
from app.security import create_access_token, hash_password

CREDENTIALS = {"username": "alice", "password": "correct-password"}


@pytest.fixture
def users() -> InMemoryUserRepository:
    return InMemoryUserRepository()


@pytest.fixture
def client(users: InMemoryUserRepository) -> Iterator[TestClient]:
    app.dependency_overrides[get_user_repository] = lambda: users
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def login_token(client: TestClient) -> str:
    response = client.post("/auth/login", data=CREDENTIALS)
    assert response.status_code == 200
    return str(response.json()["access_token"])


def test_register_login_me(client: TestClient, users: InMemoryUserRepository) -> None:
    response = client.post("/auth/register", json=CREDENTIALS)
    assert response.status_code == 201
    assert response.json() == {"id": 1, "username": "alice", "is_admin": False}

    stored = users.get_by_username("alice")
    assert stored is not None
    assert stored.password_hash != CREDENTIALS["password"]

    me = client.get("/auth/me", headers=bearer(login_token(client)))
    assert me.status_code == 200
    assert me.json()["username"] == "alice"


def test_duplicate_username_ignores_case(client: TestClient) -> None:
    client.post("/auth/register", json=CREDENTIALS)
    response = client.post("/auth/register", json={**CREDENTIALS, "username": " ALICE "})
    assert response.status_code == 400


@pytest.mark.parametrize(
    "payload",
    [
        {"username": "alice", "password": "abc123"},
        {"username": "a b", "password": "correct-password"},
        {"username": "alice", "password": "correct-password", "is_admin": True},
        {"password": "correct-password"},
    ],
)
def test_register_validation_does_not_echo_password(
    client: TestClient, payload: dict[str, object]
) -> None:
    response = client.post("/auth/register", json=payload)
    assert response.status_code == 422
    assert str(payload["password"]) not in response.text


@pytest.mark.parametrize(
    ("username", "password"),
    [("alice", "wrong-password"), ("nobody", "correct-password")],
)
def test_bad_credentials(client: TestClient, username: str, password: str) -> None:
    client.post("/auth/register", json=CREDENTIALS)
    response = client.post("/auth/login", data={"username": username, "password": password})
    assert response.status_code == 401
    assert response.json() == {"detail": "Incorrect username or password"}


def test_me_rejects_bad_tokens(client: TestClient, jwt_secret: str) -> None:
    client.post("/auth/register", json=CREDENTIALS)
    future = datetime.now(UTC) + timedelta(minutes=5)
    bad_tokens = [
        "garbage",
        create_access_token(1, jwt_secret, timedelta(seconds=-1)),  # expired
        create_access_token(1, "another-secret-of-sufficient-length-456", timedelta(minutes=5)),
        create_access_token(999, jwt_secret, timedelta(minutes=5)),  # no such user
        jwt.encode({"sub": "1"}, jwt_secret, algorithm="HS256"),  # no exp
        jwt.encode({"sub": "1", "exp": future}, None, algorithm="none"),  # unsigned
    ]
    assert client.get("/auth/me").status_code == 401
    for token in bad_tokens:
        assert client.get("/auth/me", headers=bearer(token)).status_code == 401, token


def test_require_admin(users: InMemoryUserRepository, jwt_secret: str) -> None:
    # Временный app: тест не опирается на будущий DELETE /history.
    protected = FastAPI()
    protected.delete("/protected", dependencies=[Depends(require_admin)])(lambda: None)
    protected.dependency_overrides[get_user_repository] = lambda: users
    protected.dependency_overrides[get_db] = lambda: Session()
    regular = users.add("alice", hash_password("x"))
    admin = users.add("root", hash_password("x"), is_admin=True)
    lifetime = timedelta(minutes=5)

    with TestClient(protected) as client:
        assert client.delete("/protected").status_code == 401
        for user, expected in ((regular, 403), (admin, 200)):
            token = create_access_token(user.id, jwt_secret, lifetime)
            response = client.delete("/protected", headers=bearer(token))
            assert response.status_code == expected


def test_short_secret_is_rejected_and_not_printed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JWT_SECRET", "too-short-value")
    with pytest.raises(ValidationError) as error:
        Settings()  # type: ignore[call-arg]
    assert "too-short-value" not in str(error.value)
