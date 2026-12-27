"""SQLAlchemy-реализация хранилища логов HTTP-запросов."""

from datetime import UTC

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.db.models import RequestLogModel
from app.repositories.request_logs import RequestLogEntry


class PostgresRequestLogRepository:
    """Постоянное хранилище логов запросов в PostgreSQL."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def add(self, entry: RequestLogEntry) -> None:
        model = RequestLogModel(
            method=entry.method[:16],
            path=entry.path[:255],
            status_code=entry.status_code,
            duration_ms=entry.duration_ms,
            created_at=entry.created_at,
        )
        try:
            self._session.add(model)
            self._session.commit()
        except SQLAlchemyError:
            self._session.rollback()
            raise

    def list_all(self) -> list[RequestLogEntry]:
        statement = select(RequestLogModel).order_by(RequestLogModel.id)
        return [
            RequestLogEntry(
                method=row.method,
                path=row.path,
                status_code=row.status_code,
                duration_ms=row.duration_ms,
                created_at=row.created_at.astimezone(UTC),
            )
            for row in self._session.scalars(statement)
        ]
