from fastapi import APIRouter

from app.dependencies import RequestLogsDep
from app.schemas import StatsResponse
from app.services.stats import collect_stats

router = APIRouter(tags=["stats"])


@router.get("/stats", response_model=StatsResponse)
def stats(logs: RequestLogsDep) -> StatsResponse:
    return collect_stats(logs)
