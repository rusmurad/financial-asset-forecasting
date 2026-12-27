"""Зависимости FastAPI, shared by routes."""

from collections.abc import Callable
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.db.session import get_db
from app.repositories.postgres_predictions import PostgresPredictionRepository
from app.repositories.postgres_request_logs import PostgresRequestLogRepository
from app.repositories.postgres_users import PostgresUserRepository
from app.repositories.predictions import PredictionRepository
from app.repositories.request_logs import RequestLogEntry, RequestLogRepository
from app.repositories.users import User, UserRepository
from app.security import decode_access_token
from app.services.forecast import ForecastService

# нет header => 401. В Swagger появляется кнопка Authorize.
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="auth/login")


def get_user_repository(
    session: Annotated[Session, Depends(get_db, scope="function")],
) -> UserRepository:
    return PostgresUserRepository(session)


def get_prediction_repository(
    session: Annotated[Session, Depends(get_db, scope="function")],
) -> PredictionRepository:
    return PostgresPredictionRepository(session)


def get_request_log_repository(
    session: Annotated[Session, Depends(get_db, scope="function")],
) -> RequestLogRepository:
    return PostgresRequestLogRepository(session)


def get_request_log_writer(application: FastAPI) -> Callable[[RequestLogEntry], None]:
    session_factory = application.state.db_sessionmaker

    def write(entry: RequestLogEntry) -> None:
        with session_factory() as session:
            PostgresRequestLogRepository(session).add(entry)

    return write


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
