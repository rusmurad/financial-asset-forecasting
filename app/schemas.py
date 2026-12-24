import re
from datetime import date as Date
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ServiceInfo(BaseModel):
    description: str
    classifier: str
    classification_horizon: int
    threshold: float


class ForecastRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticker: str = Field(strict=True, min_length=1, max_length=10)
    date: Date
    model: Literal["classification", "regression", "both"] = "classification"

    @field_validator("ticker", mode="before")
    @classmethod
    def normalize_ticker(cls, value: object) -> object:
        return value.strip().upper() if isinstance(value, str) else value

    @field_validator("date", mode="before")
    @classmethod
    def check_date_format(cls, value: object) -> object:
        if type(value) is Date:
            return value
        if not isinstance(value, str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
            raise ValueError("Expected a date in YYYY-MM-DD format")
        return value


class ClassProbabilities(BaseModel):
    down: float = Field(allow_inf_nan=False)
    neutral: float = Field(allow_inf_nan=False)
    up: float = Field(allow_inf_nan=False)


class ClassificationResult(BaseModel):
    version: str
    horizon: int
    predicted_class: int
    probabilities: ClassProbabilities


class RegressionResult(BaseModel):
    version: str
    horizon: int
    predicted_return: float = Field(allow_inf_nan=False)


class ForecastResponse(BaseModel):
    prediction_id: int
    ticker: str
    date: Date
    classification: ClassificationResult | None = None
    regression: RegressionResult | None = None


class HistoryItem(BaseModel):
    prediction_id: int
    ticker: str
    date: Date
    requested_model: Literal["classification", "regression", "both"]
    classification: ClassificationResult | None
    regression: RegressionResult | None
    created_at: datetime


class HistoryResponse(BaseModel):
    items: list[HistoryItem]
    limit: int
    offset: int


class DeleteHistoryResponse(BaseModel):
    deleted: int


class StatsResponse(BaseModel):
    total: int
    errors: int
    p50_ms: float | None = None
    p95_ms: float | None = None
    p99_ms: float | None = None


class HealthOK(BaseModel):
    status: Literal["ok"]
    database: Literal["ok"]


class HealthUnavailable(BaseModel):
    status: Literal["unavailable"]
    database: Literal["unavailable"]
