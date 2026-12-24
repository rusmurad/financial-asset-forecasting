"""Считывание настроек из env."""

from datetime import date
from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # не показываем в ошибках секреты; игнорируем сторонние секреты
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", hide_input_in_errors=True)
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
@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]
