"""SQLAlchemy-реализация хранилища пользователей."""

from psycopg.errors import UniqueViolation
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.db.models import USERNAME_UNIQUE_CONSTRAINT, UserModel
from app.repositories.users import User, UsernameTakenError


class PostgresUserRepository:
    """Постоянное хранилище пользователей в PostgreSQL."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def add(self, username: str, password_hash: str, is_admin: bool = False) -> User:
        model = UserModel(username=username, password_hash=password_hash, is_admin=is_admin)
        self._session.add(model)
        try:
            self._session.flush()
            user = self._to_user(model)
            self._session.commit()
        except SQLAlchemyError as exc:
            self._session.rollback()
            if (
                isinstance(exc, IntegrityError)
                and isinstance(exc.orig, UniqueViolation)
                and exc.orig.diag.constraint_name == USERNAME_UNIQUE_CONSTRAINT
            ):
                raise UsernameTakenError from None
            raise
        return user

    def get_by_id(self, user_id: int) -> User | None:
        model = self._session.get(UserModel, user_id)
        return None if model is None else self._to_user(model)

    def get_by_username(self, username: str) -> User | None:
        model = self._session.scalars(
            select(UserModel).where(UserModel.username == username)
        ).one_or_none()
        return None if model is None else self._to_user(model)

    @staticmethod
    def _to_user(model: UserModel) -> User:
        return User(
            id=model.id,
            username=model.username,
            password_hash=model.password_hash,
            is_admin=model.is_admin,
        )
