import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy.exc import (
    DBAPIError,
    IntegrityError,
    OperationalError,
    SQLAlchemyError,
)
from sqlalchemy.exc import TimeoutError as SATimeoutError
from sqlalchemy.orm import sessionmaker

from app.config import get_settings
from app.db.session import create_db_engine
from app.middleware import RequestStatsMiddleware
from app.ml.classifier import ReturnClassifier
from app.ml.regressor import ReturnRegressor
from app.routes.auth import router as auth_router
from app.routes.forward import router as forward_router
from app.routes.health import health
from app.routes.health import router as health_router
from app.routes.history import router as history_router
from app.routes.info import router as info_router
from app.routes.stats import router as stats_router
from app.schemas import HealthUnavailable
from app.services.forecast import ForecastService
from utils.dataset import KEYS, QUOTE_FIELDS

logger = logging.getLogger(__name__)


def load_quotes(path: Path) -> pd.DataFrame:
    quotes = pd.read_csv(path)
    required = set(KEYS + QUOTE_FIELDS)
    missing = required - set(quotes.columns)
    if missing:
        raise ValueError(f"Quotes file is missing columns: {sorted(missing)}")

    quotes["Date"] = pd.to_datetime(quotes["Date"], format="ISO8601", errors="raise")
    if quotes["Date"].isna().any():
        raise ValueError("Quotes file contains invalid Date values")

    for col in QUOTE_FIELDS:
        quotes[col] = pd.to_numeric(quotes[col], errors="raise")
    if not np.isfinite(quotes[QUOTE_FIELDS].to_numpy(dtype=float)).all():
        raise ValueError("Quotes file contains non-finite OHLCV values")

    if quotes["Ticker"].isna().any():
        raise ValueError("Quotes file contains missing Ticker values")
    if quotes.duplicated(KEYS).any():
        raise ValueError("Quotes file contains duplicate (Date, Ticker) rows")
    return quotes


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()

    quotes_path = settings.artifacts_dir / "quotes.csv"
    classifier_path = settings.artifacts_dir / "classifier.joblib"
    regressor_path = settings.artifacts_dir / "regressor.joblib"

    quotes = load_quotes(quotes_path) if quotes_path.is_file() else None

    classifier = ReturnClassifier.load(classifier_path) if classifier_path.is_file() else None

    regressor = ReturnRegressor.load(regressor_path) if regressor_path.is_file() else None

    if quotes is None:
        logger.warning(
            "Quotes dataset not found in %s",
            settings.artifacts_dir,
        )

    if classifier is None:
        logger.warning(
            "Classifier artifact not found in %s",
            settings.artifacts_dir,
        )

    if regressor is None:
        logger.warning(
            "Regressor artifact not found in %s",
            settings.artifacts_dir,
        )

    application.state.forecast_service = ForecastService(
        quotes=quotes,
        classifier=classifier,
        regressor=regressor,
        start_date=settings.forecast_start_date,
        end_date=settings.forecast_end_date,
    )

    engine = create_db_engine(settings)

    try:
        application.state.db_sessionmaker = sessionmaker(bind=engine)
        yield
    finally:
        engine.dispose()


app = FastAPI(title="Financial Asset Forecasting", lifespan=lifespan)
app.add_middleware(RequestStatsMiddleware, fastapi_app=app)
app.include_router(info_router)
app.include_router(auth_router)
app.include_router(forward_router)
app.include_router(history_router)
app.include_router(stats_router)
app.include_router(health_router)

UNAVAILABLE_SQLSTATES = frozenset({"3D000", "53300", "57014", "57P01", "57P02", "57P03"})


def _sqlstate(exc: DBAPIError) -> str | None:
    state = getattr(exc.orig, "sqlstate", None)
    return state if isinstance(state, str) and state else None


def _is_database_unavailable(exc: SQLAlchemyError) -> bool:
    if isinstance(exc, IntegrityError):
        return False
    if isinstance(exc, SATimeoutError):
        return True
    if isinstance(exc, DBAPIError):
        if exc.connection_invalidated:
            return True
        state = _sqlstate(exc)
        if state is not None:
            return state[:2] in {"08", "28"} or state in UNAVAILABLE_SQLSTATES
    if isinstance(exc, OperationalError):
        return _sqlstate(exc) is None
    return False


@app.exception_handler(SQLAlchemyError)
async def database_error(request: Request, exc: SQLAlchemyError) -> JSONResponse:
    if request.scope.get("endpoint") is health:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=HealthUnavailable(status="unavailable", database="unavailable").model_dump(),
        )
    if _is_database_unavailable(exc):
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"detail": "Database unavailable"},
        )
    logger.error("Database operation failed")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "Internal server error"},
    )


# Заменяет стандартный 422 на безопасный
@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
    errors = [{key: error[key] for key in ("type", "loc", "msg")} for error in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": errors})
