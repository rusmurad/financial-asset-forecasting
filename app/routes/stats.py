from typing import Any

from fastapi import APIRouter

from app.auth_schemas import ErrorResponse
from app.dependencies import RequestLogsDep
from app.schemas import StatsResponse
from app.services.stats import collect_stats

router = APIRouter(tags=["stats"])

STATS_RESPONSES: dict[int | str, dict[str, Any]] = {
    503: {"model": ErrorResponse, "description": "Database unavailable"},
}


@router.get("/stats", response_model=StatsResponse, responses=STATS_RESPONSES)
def stats(logs: RequestLogsDep) -> StatsResponse:
    return collect_stats(logs)
