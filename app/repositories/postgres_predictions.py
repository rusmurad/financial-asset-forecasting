"""SQLAlchemy-реализация хранилища прогнозов."""

from datetime import UTC, date
from typing import Any, cast

from sqlalchemy import delete, select
from sqlalchemy.engine import CursorResult
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.db.models import PredictionModel
from app.repositories.predictions import PredictionRecord
from app.schemas import ClassificationResult, RegressionResult

MAX_POSTGRES_OFFSET = 2**63 - 1


class PostgresPredictionRepository:
    """Постоянное хранилище истории прогнозов в PostgreSQL."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def add(
        self,
        user_id: int,
        ticker: str,
        quote_date: date,
        requested_model: str,
        classification: ClassificationResult | None,
        regression: RegressionResult | None,
    ) -> int:
        model = PredictionModel(
            user_id=user_id,
            ticker=ticker,
            quote_date=quote_date,
            requested_model=requested_model,
            classification=(
                None if classification is None else classification.model_dump(mode="json")
            ),
            regression=None if regression is None else regression.model_dump(mode="json"),
        )
        try:
            self._session.add(model)
            self._session.flush()
            prediction_id = int(model.id)
            self._session.commit()
        except SQLAlchemyError:
            self._session.rollback()
            raise
        return prediction_id

    def list_by_user(
        self,
        user_id: int,
        *,
        ticker: str | None = None,
        model: str | None = None,
        date_from: date | None = None,
        date_to: date | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[PredictionRecord]:
        if offset > MAX_POSTGRES_OFFSET:
            return []

        statement = select(PredictionModel).where(PredictionModel.user_id == user_id)

        if ticker is not None:
            statement = statement.where(PredictionModel.ticker == ticker)

        if model is not None:
            statement = statement.where(PredictionModel.requested_model == model)

        if date_from is not None:
            statement = statement.where(PredictionModel.quote_date >= date_from)

        if date_to is not None:
            statement = statement.where(PredictionModel.quote_date <= date_to)

        statement = statement.order_by(
            PredictionModel.created_at.desc(),
            PredictionModel.id.desc(),
        )

        if limit is not None:
            statement = statement.limit(limit)

        if offset:
            statement = statement.offset(offset)

        return [self._to_record(record) for record in self._session.scalars(statement)]

    def delete_by_user(self, user_id: int) -> int:
        statement = (
            delete(PredictionModel)
            .where(PredictionModel.user_id == user_id)
            .execution_options(synchronize_session=False)
        )
        try:
            result = cast(CursorResult[Any], self._session.execute(statement))
            deleted = int(result.rowcount)
            self._session.commit()
        except SQLAlchemyError:
            self._session.rollback()
            raise
        return deleted

    @staticmethod
    def _to_record(model: PredictionModel) -> PredictionRecord:
        classification = (
            None
            if model.classification is None
            else ClassificationResult.model_validate(model.classification)
        )
        regression = (
            None if model.regression is None else RegressionResult.model_validate(model.regression)
        )
        return PredictionRecord(
            id=model.id,
            user_id=model.user_id,
            ticker=model.ticker,
            quote_date=model.quote_date,
            requested_model=model.requested_model,
            created_at=model.created_at.astimezone(UTC),
            classification=classification,
            regression=regression,
        )
