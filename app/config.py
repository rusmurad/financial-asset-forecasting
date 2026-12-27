"""Считывание настроек из env."""

from datetime import date
from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL


class DatabaseSettings(BaseSettings):
    # не показываем в ошибках секреты; игнорируем сторонние секреты
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", hide_input_in_errors=True)
    postgres_host: str = "db"
    postgres_port: int = Field(default=5432, ge=1, le=65535)
    postgres_db: str = "forecasting"
    postgres_user: str = "forecasting"
    postgres_password: SecretStr = Field(min_length=1, repr=False)

    @field_validator("postgres_host", "postgres_db", "postgres_user")
    @classmethod
    def check_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("PostgreSQL connection value must not be blank")
        return value

    @field_validator("postgres_password")
    @classmethod
    def check_password_not_blank(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value().strip():
            raise ValueError("postgres_password must not be blank")
        return value

    def database_url(self) -> URL:
        return URL.create(
            "postgresql+psycopg",
            username=self.postgres_user,
            password=self.postgres_password.get_secret_value(),
            host=self.postgres_host,
            port=self.postgres_port,
            database=self.postgres_db,
        )


class Settings(DatabaseSettings):
    jwt_secret: SecretStr = Field(min_length=32)  # секрет, без дефолта
    access_token_expire_minutes: int = Field(default=30, gt=0)  # время жизни токена > 0
    artifacts_dir: Path = Path("artifacts")
    forecast_start_date: date = date(2023, 1, 1)
    forecast_end_date: date = date(2025, 12, 31)

    @model_validator(mode="after")
    def check_forecast_date_range(self) -> "Settings":
        if self.forecast_start_date > self.forecast_end_date:
            raise ValueError("forecast_start_date must be <= forecast_end_date")
        return self


# считываем только раз; скрываем тип от mypy
@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]


@lru_cache(maxsize=1)
def get_database_settings() -> DatabaseSettings:
    return DatabaseSettings()  # type: ignore[call-arg]
