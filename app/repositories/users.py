"""Контракт хранилища пользователей и in-memory реализация для изолированных тестов."""

from dataclasses import dataclass
from threading import Lock
from typing import Protocol


@dataclass(frozen=True)
class User:
    id: int
    username: str
    password_hash: str
    is_admin: bool = False


class UsernameTakenError(Exception):
    pass


class UserRepository(Protocol):
    """Обязательная для auth часть хранилища. БД должна предлагать такие же методы."""

    def add(self, username: str, password_hash: str, is_admin: bool = False) -> User:
        """Создаём юзера. Выдаёт UsernameTakenError при наличии имени."""
        ...

    def get_by_id(self, user_id: int) -> User | None: ...

    def get_by_username(self, username: str) -> User | None: ...


class InMemoryUserRepository:
    """In-memory реализация для изолированных unit-тестов.

    Основное приложение использует PostgreSQL.
    """

    def __init__(self) -> None:
        self._users: dict[int, User] = {}
        self._lock = Lock()

    def add(self, username: str, password_hash: str, is_admin: bool = False) -> User:
        with self._lock:
            if self.get_by_username(username) is not None:
                raise UsernameTakenError
            user = User(len(self._users) + 1, username, password_hash, is_admin)
            self._users[user.id] = user
            return user

    def get_by_id(self, user_id: int) -> User | None:
        return self._users.get(user_id)

    def get_by_username(self, username: str) -> User | None:
        return next((u for u in self._users.values() if u.username == username), None)
