"""Контракт хранилища логов запросов и in-memory реализация для тестов."""

from dataclasses import dataclass
from datetime import datetime
from threading import Lock
from typing import Protocol


@dataclass(frozen=True)
class RequestLogEntry:
    method: str
    path: str
    status_code: int
    duration_ms: float
    created_at: datetime


class RequestLogRepository(Protocol):
    def add(self, entry: RequestLogEntry) -> None: ...

    def list_all(self) -> list[RequestLogEntry]: ...


class InMemoryRequestLogRepository:
    """In-memory реализация для unit-тестов без PostgreSQL."""

    def __init__(self) -> None:
        self._entries: list[RequestLogEntry] = []
        self._lock = Lock()

    def add(self, entry: RequestLogEntry) -> None:
        with self._lock:
            self._entries.append(entry)

    def list_all(self) -> list[RequestLogEntry]:
        with self._lock:
            return list(self._entries)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
