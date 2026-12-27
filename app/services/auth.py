"""Правила регистрации и login."""

from app.repositories.users import User, UserRepository
from app.security import DUMMY_HASH, hash_password, verify_password


def normalize_username(username: str) -> str:
    return username.strip().lower()


def register_user(users: UserRepository, username: str, password: str) -> User:
    # API не создаёт админов!
    return users.add(username, hash_password(password))


def authenticate_user(users: UserRepository, username: str, password: str) -> User | None:
    user = users.get_by_username(normalize_username(username))
    if user is None:
        verify_password(password, DUMMY_HASH) # см. config.py
        return None
    return user if verify_password(password, user.password_hash) else None
