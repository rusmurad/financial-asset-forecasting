"""Форматы данных auth."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

from app.services.auth import normalize_username


class RegisterRequest(BaseModel):
    # отказывает вариантам вроде `"is_admin": true`:
    model_config = ConfigDict(extra="forbid")

    username: str = Field(min_length=3, max_length=32, pattern=r"^[a-z0-9_]+$")
    password: SecretStr = Field(min_length=8, max_length=128)

    @field_validator("username", mode="before")
    @classmethod
    def normalize(cls, value: object) -> object:
        return normalize_username(value) if isinstance(value, str) else value


class UserResponse(BaseModel):
    id: int
    username: str
    is_admin: bool


class TokenResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"


class ErrorResponse(BaseModel):
    detail: str
