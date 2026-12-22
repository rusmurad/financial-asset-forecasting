from fastapi import APIRouter

from app.schemas import ServiceInfo
from utils.dataset import DEFAULT_CLASS_THRESHOLD, DEFAULT_HORIZON

router = APIRouter()


@router.get("/info", response_model=ServiceInfo)
def info() -> ServiceInfo:
    return ServiceInfo(
        description="Forecast the return class of a stock using adjusted closing prices.",
        classifier="LogisticRegression",
        classification_horizon=DEFAULT_HORIZON,
        threshold=DEFAULT_CLASS_THRESHOLD,
    )
