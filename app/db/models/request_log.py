"""ORM-модель таблицы логов HTTP-запросов."""

from datetime import datetime

from sqlalchemy import BigInteger, DateTime, Double, Identity, Index, Integer, String, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base

REQUEST_LOGS_CREATED_AT_INDEX = "ix_request_logs_created_at_id"


class RequestLogModel(Base):
    __tablename__ = "request_logs"
    __table_args__ = (Index(REQUEST_LOGS_CREATED_AT_INDEX, "created_at", "id"),)

    id: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    method: Mapped[str] = mapped_column(String(16), nullable=False)
    path: Mapped[str] = mapped_column(String(255), nullable=False)
    status_code: Mapped[int] = mapped_column(Integer, nullable=False)
    duration_ms: Mapped[float] = mapped_column(Double, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
