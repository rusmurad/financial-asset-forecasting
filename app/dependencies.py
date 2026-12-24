"""Зависимости FastAPI, shared by routes."""

from typing import Annotated

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer

from app.config import Settings, get_settings
from app.repositories.users import InMemoryUserRepository, User, UserRepository
from app.security import decode_access_token

# нет header => 401. В Swagger появляется кнопка Authorize.
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="auth/login")

_temporary_users = InMemoryUserRepository()


def get_user_repository() -> UserRepository:
    # TODO(db): взять сессию БД через Depends и вернуть SQLAlchemy репу.
    return _temporary_users


# прокидываем Depends
UsersDep = Annotated[UserRepository, Depends(get_user_repository)]
SettingsDep = Annotated[Settings, Depends(get_settings)]


def get_current_user(
    token: Annotated[str, Depends(oauth2_scheme)],
    users: UsersDep,
    settings: SettingsDep,
) -> User:
    user_id = decode_access_token(token, settings.jwt_secret.get_secret_value())
    user = None if user_id is None else users.get_by_id(user_id)
    if user is None:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "Could not validate credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


CurrentUserDep = Annotated[User, Depends(get_current_user)]


def require_admin(user: CurrentUserDep) -> User:
    if not user.is_admin:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Admin rights required")
    return user
