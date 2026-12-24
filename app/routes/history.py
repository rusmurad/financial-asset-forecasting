from typing import Annotated, Any

from fastapi import APIRouter, Query

from app.auth_schemas import ErrorResponse
from app.dependencies import CurrentUserDep, PredictionsDep
from app.schemas import DeleteHistoryResponse, HistoryItem, HistoryResponse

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
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> HistoryResponse:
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
        for record in predictions.list_by_user(user.id, limit=limit, offset=offset)
    ]
    return HistoryResponse(items=items, limit=limit, offset=offset)


@router.delete(
    "/history",
    response_model=DeleteHistoryResponse,
    responses=HISTORY_RESPONSES,
)
def delete_history(user: CurrentUserDep, predictions: PredictionsDep) -> DeleteHistoryResponse:
    return DeleteHistoryResponse(deleted=predictions.delete_by_user(user.id))
