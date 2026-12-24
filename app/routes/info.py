from fastapi import APIRouter

from app.schemas import ServiceInfo
from utils.dataset import DEFAULT_CLASS_THRESHOLD, DEFAULT_HORIZON

router = APIRouter()


@router.get("/info", response_model=ServiceInfo)
def info() -> ServiceInfo:
    """Return service description and supported prediction models."""

    return ServiceInfo(
        description=("Forecast stock returns and return classes using historical market data."),
        classifier="LogisticRegression",
        regressor="LinearRegression",
        classification_horizon=DEFAULT_HORIZON,
        regression_horizon=DEFAULT_HORIZON,
        threshold=DEFAULT_CLASS_THRESHOLD,
        supported_modes=["classification", "regression", "both"],
    )
