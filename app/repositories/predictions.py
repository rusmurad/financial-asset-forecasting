"""Контракт хранилища прогнозов и in-memory реализация для unit-тестов."""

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

    def list_by_user(
        self, user_id: int, *, limit: int | None = None, offset: int = 0
    ) -> list[PredictionRecord]: ...

    def delete_by_user(self, user_id: int) -> int: ...


class InMemoryPredictionRepository:
    """In-memory реализация для изолированных unit-тестов."""

    def __init__(self) -> None:
        self._records: list[PredictionRecord] = []
        self._next_id = 1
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
                id=self._next_id,
                user_id=user_id,
                ticker=ticker,
                quote_date=quote_date,
                requested_model=requested_model,
                created_at=datetime.now(UTC),
                classification=classification,
                regression=regression,
            )
            self._next_id += 1
            self._records.append(record)
            return record.id

    def list_by_user(
        self, user_id: int, *, limit: int | None = None, offset: int = 0
    ) -> list[PredictionRecord]:
        with self._lock:
            records = [r for r in self._records if r.user_id == user_id]
            records.sort(key=lambda r: (r.created_at, r.id), reverse=True)
            if limit is None:
                return records[offset:]
            return records[offset : offset + limit]

    def delete_by_user(self, user_id: int) -> int:
        with self._lock:
            remaining = [r for r in self._records if r.user_id != user_id]
            deleted = len(self._records) - len(remaining)
            self._records = remaining
            return deleted
