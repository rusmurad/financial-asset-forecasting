"""ORM-модель таблицы истории прогнозов."""

from datetime import date, datetime

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Date,
    DateTime,
    ForeignKey,
    Identity,
    Index,
    String,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base

PREDICTION_USER_INDEX = "ix_predictions_user_id_created_at_id"
PREDICTION_RESULTS_CHECK = "ck_predictions_requested_model_results"
PREDICTION_USER_FOREIGN_KEY = "fk_predictions_user_id_users"

_RESULTS_CHECK_SQL = (
    "("
    "(requested_model = 'classification' AND classification IS NOT NULL"
    " AND regression IS NULL)"
    " OR (requested_model = 'regression' AND classification IS NULL"
    " AND regression IS NOT NULL)"
    " OR (requested_model = 'both' AND classification IS NOT NULL"
    " AND regression IS NOT NULL)"
    ")"
    " AND (classification IS NULL OR jsonb_typeof(classification) = 'object')"
    " AND (regression IS NULL OR jsonb_typeof(regression) = 'object')"
)


class PredictionModel(Base):
    __tablename__ = "predictions"
    __table_args__ = (
        Index(PREDICTION_USER_INDEX, "user_id", "created_at", "id"),
        CheckConstraint(_RESULTS_CHECK_SQL, name=PREDICTION_RESULTS_CHECK),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    user_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("users.id", name=PREDICTION_USER_FOREIGN_KEY),
        nullable=False,
    )
    ticker: Mapped[str] = mapped_column(String(10), nullable=False)
    quote_date: Mapped[date] = mapped_column(Date, nullable=False)
    requested_model: Mapped[str] = mapped_column(String(32), nullable=False)
    classification: Mapped[dict[str, object] | None] = mapped_column(
        JSONB(none_as_null=True),
        nullable=True,
    )
    regression: Mapped[dict[str, object] | None] = mapped_column(
        JSONB(none_as_null=True),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
