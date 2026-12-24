"""Зависимости FastAPI, shared by routes."""

from collections.abc import Callable
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.db.session import get_db
from app.repositories.postgres_predictions import PostgresPredictionRepository
from app.repositories.postgres_users import PostgresUserRepository
from app.repositories.predictions import PredictionRepository
from app.repositories.request_logs import (
    InMemoryRequestLogRepository,
    RequestLogEntry,
    RequestLogRepository,
)
from app.repositories.users import User, UserRepository
from app.security import decode_access_token
from app.services.forecast import ForecastService

# нет header => 401. В Swagger появляется кнопка Authorize.
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="auth/login")

_temporary_request_logs = InMemoryRequestLogRepository()


def get_user_repository(
    session: Annotated[Session, Depends(get_db, scope="function")],
) -> UserRepository:
    return PostgresUserRepository(session)


def get_prediction_repository(
    session: Annotated[Session, Depends(get_db, scope="function")],
) -> PredictionRepository:
    return PostgresPredictionRepository(session)


def get_request_log_repository() -> RequestLogRepository:
    # TODO(db): для роута GET /stats взять сессию БД через Depends и вернуть SQLAlchemy репу.
    return _temporary_request_logs


def get_request_log_writer() -> Callable[[RequestLogEntry], None]:
    # TODO(db): middleware вызывает writer в отдельном потоке без FastAPI Depends;
    # вернуть функцию, которая сама открывает сессию БД, пишет entry, делает commit и закрывает ее.
    return _temporary_request_logs.add


def get_forecast_service(request: Request) -> ForecastService:
    service: ForecastService = request.app.state.forecast_service
    return service


# прокидываем Depends
UsersDep = Annotated[UserRepository, Depends(get_user_repository)]
PredictionsDep = Annotated[PredictionRepository, Depends(get_prediction_repository)]
RequestLogsDep = Annotated[RequestLogRepository, Depends(get_request_log_repository)]
ForecastServiceDep = Annotated[ForecastService, Depends(get_forecast_service)]
SettingsDep = Annotated[Settings, Depends(get_settings)]


def get_current_user(
    token: Annotated[str, Depends(oauth2_scheme)],
    users: UsersDep,
    settings: SettingsDep,
    session: Annotated[Session, Depends(get_db, scope="function")],
) -> User:
    user_id = decode_access_token(token, settings.jwt_secret.get_secret_value())
    user = None if user_id is None else users.get_by_id(user_id)
    if user is None:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "Could not validate credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )
    # Освобождаем соединение после чтения пользователя до ML inference.
    session.rollback()
    return user


CurrentUserDep = Annotated[User, Depends(get_current_user)]


def require_admin(user: CurrentUserDep) -> User:
    if not user.is_admin:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Admin rights required")
    return user
