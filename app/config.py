"""Считывание настроек из env."""

from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # не показываем в ошибках секреты; игнорируем сторонние секреты
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", hide_input_in_errors=True)
    jwt_secret: SecretStr = Field(min_length=32)  # секрет, без дефолта
    access_token_expire_minutes: int = Field(default=30, gt=0)  # время жизни токена > 0


# считываем только раз; скрываем тип от mypy
@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]
