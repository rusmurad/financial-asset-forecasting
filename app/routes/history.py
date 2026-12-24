from typing import Annotated, Any

from fastapi import APIRouter, Query

from app.auth_schemas import ErrorResponse
from app.dependencies import CurrentUserDep, PredictionsDep
from app.schemas import (
    DeleteHistoryResponse,
    HistoryItem,
    HistoryQuery,
    HistoryResponse,
)

router = APIRouter(tags=["history"])

HISTORY_RESPONSES: dict[int | str, dict[str, Any]] = {
    401: {"model": ErrorResponse},
    503: {"model": ErrorResponse, "description": "Database unavailable"},
}


@router.get(
    "/history",
    response_model=HistoryResponse,
    response_model_exclude_none=False,
    responses=HISTORY_RESPONSES,
)
def get_history(
    user: CurrentUserDep,
    predictions: PredictionsDep,
    query: Annotated[HistoryQuery, Query()],
) -> HistoryResponse:
    """Return prediction history with optional filters and pagination."""

    records = predictions.list_by_user(
        user.id,
        ticker=query.ticker,
        model=query.model,
        date_from=query.date_from,
        date_to=query.date_to,
        limit=query.limit,
        offset=query.offset,
    )

    items = [
        HistoryItem.model_validate(
            {
                "prediction_id": record.id,
                "ticker": record.ticker,
                "date": record.quote_date,
                "requested_model": record.requested_model,
                "classification": record.classification,
                "regression": record.regression,
                "created_at": record.created_at,
            }
        )
        for record in records
    ]

    return HistoryResponse(
        items=items,
        limit=query.limit,
        offset=query.offset,
    )


@router.delete(
    "/history",
    response_model=DeleteHistoryResponse,
    responses=HISTORY_RESPONSES,
)
def delete_history(user: CurrentUserDep, predictions: PredictionsDep) -> DeleteHistoryResponse:
    return DeleteHistoryResponse(deleted=predictions.delete_by_user(user.id))
