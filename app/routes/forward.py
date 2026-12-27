from typing import Any

from fastapi import APIRouter, HTTPException, status

from app.auth_schemas import ErrorResponse
from app.dependencies import CurrentUserDep, ForecastServiceDep, PredictionsDep
from app.ml.errors import InsufficientHistoryError, QuoteNotFoundError
from app.schemas import ForecastRequest, ForecastResponse
from app.services.forecast import ForecastDateOutOfRangeError, ModelNotAvailableError

router = APIRouter(tags=["forecast"])

FORWARD_RESPONSES: dict[int | str, dict[str, Any]] = {
    400: {"model": ErrorResponse},
    401: {"model": ErrorResponse},
    404: {"model": ErrorResponse},
    503: {"model": ErrorResponse, "description": "Database, forecast data, or model unavailable"},
}


@router.post(
    "/forward",
    response_model=ForecastResponse,
    response_model_exclude_none=True,
    responses=FORWARD_RESPONSES,
)
def forward(
    body: ForecastRequest,
    user: CurrentUserDep,
    service: ForecastServiceDep,
    predictions: PredictionsDep,
) -> ForecastResponse:
    try:
        return service.predict(body, user_id=user.id, predictions=predictions)
    except (ForecastDateOutOfRangeError, InsufficientHistoryError) as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from None
    except QuoteNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from None
    except ModelNotAvailableError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from None
