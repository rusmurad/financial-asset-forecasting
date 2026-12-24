"""Временное in-memory хранилище прогнозов до подключения БД."""

from dataclasses import dataclass
from datetime import UTC, date, datetime
from threading import Lock
from typing import Protocol

from app.schemas import ClassificationResult, RegressionResult


@dataclass(frozen=True)
class PredictionRecord:
    id: int
    user_id: int
    ticker: str
    quote_date: date
    requested_model: str
    created_at: datetime
    classification: ClassificationResult | None = None
    regression: RegressionResult | None = None


class PredictionRepository(Protocol):
    def add(
        self,
        user_id: int,
        ticker: str,
        quote_date: date,
        requested_model: str,
        classification: ClassificationResult | None,
        regression: RegressionResult | None,
    ) -> int: ...

    def list_by_user(self, user_id: int) -> list[PredictionRecord]: ...


class InMemoryPredictionRepository:
    """TODO(db): заменить на SQLAlchemy."""

    def __init__(self) -> None:
        self._records: list[PredictionRecord] = []
        self._lock = Lock()

    def add(
        self,
        user_id: int,
        ticker: str,
        quote_date: date,
        requested_model: str,
        classification: ClassificationResult | None,
        regression: RegressionResult | None,
    ) -> int:
        with self._lock:
            record = PredictionRecord(
                id=len(self._records) + 1,
                user_id=user_id,
                ticker=ticker,
                quote_date=quote_date,
                requested_model=requested_model,
                created_at=datetime.now(UTC),
                classification=classification,
                regression=regression,
            )
            self._records.append(record)
            return record.id

    def list_by_user(self, user_id: int) -> list[PredictionRecord]:
        with self._lock:
            return [r for r in self._records if r.user_id == user_id]

    def clear(self) -> None:
        with self._lock:
            self._records.clear()
