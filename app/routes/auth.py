from datetime import timedelta
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm

from app.auth_schemas import ErrorResponse, RegisterRequest, TokenResponse, UserResponse
from app.dependencies import CurrentUserDep, SettingsDep, UsersDep
from app.repositories.users import User, UsernameTakenError
from app.security import create_access_token
from app.services.auth import authenticate_user, register_user

router = APIRouter(prefix="/auth", tags=["auth"])

BAD_REQUEST: dict[int | str, dict[str, Any]] = {400: {"model": ErrorResponse}}
UNAUTHORIZED: dict[int | str, dict[str, Any]] = {401: {"model": ErrorResponse}}
UNAVAILABLE: dict[int | str, dict[str, Any]] = {
    503: {"model": ErrorResponse, "description": "Database unavailable"}
}
REGISTER_RESPONSES = {**BAD_REQUEST, **UNAVAILABLE}
LOGIN_RESPONSES = {**UNAUTHORIZED, **UNAVAILABLE}
ME_RESPONSES = {**UNAUTHORIZED, **UNAVAILABLE}


def _to_response(user: User) -> UserResponse:
    # Перечисляем только безопасные поля.
    return UserResponse(id=user.id, username=user.username, is_admin=user.is_admin)


# не async def! FastAPI выполняет функции в отдельных потоках,
# и Argon2 (медленный) не блокирует сервер
@router.post(
    "/register",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
    responses=REGISTER_RESPONSES,
)
def register(body: RegisterRequest, users: UsersDep) -> UserResponse:
    try:
        user = register_user(users, body.username, body.password.get_secret_value())
    except UsernameTakenError:
        # `from None` убирает исходное исключение из цепочки
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Username is already taken") from None
    return _to_response(user)


@router.post("/login", response_model=TokenResponse, responses=LOGIN_RESPONSES)
def login(
    form: Annotated[OAuth2PasswordRequestForm, Depends()],
    users: UsersDep,
    settings: SettingsDep,
) -> TokenResponse:
    user = authenticate_user(users, form.username, form.password)
    if user is None:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token = create_access_token(
        user.id,
        settings.jwt_secret.get_secret_value(),
        timedelta(minutes=settings.access_token_expire_minutes),
    )
    return TokenResponse(access_token=token)


@router.get("/me", response_model=UserResponse, responses=ME_RESPONSES)
def me(user: CurrentUserDep) -> UserResponse:
    return _to_response(user)
