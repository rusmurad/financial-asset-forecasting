import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.middleware import RequestStatsMiddleware
from app.ml.classifier import ReturnClassifier
from app.routes.auth import router as auth_router
from app.routes.forward import router as forward_router
from app.routes.info import router as info_router
from app.routes.stats import router as stats_router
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
    settings = get_settings()  # fail если JWT_SECRET нет или некорректен
    quotes_path = settings.artifacts_dir / "quotes.csv"
    classifier_path = settings.artifacts_dir / "classifier.joblib"

    quotes = load_quotes(quotes_path) if quotes_path.is_file() else None
    classifier = ReturnClassifier.load(classifier_path) if classifier_path.is_file() else None
    if quotes is None or classifier is None:
        logger.warning(
            "ML artifacts not found in %s; /forward will return 503",
            settings.artifacts_dir,
        )

    application.state.forecast_service = ForecastService(
        quotes=quotes,
        classifier=classifier,
        start_date=settings.forecast_start_date,
        end_date=settings.forecast_end_date,
    )
    yield


app = FastAPI(title="Financial Asset Forecasting", lifespan=lifespan)
app.add_middleware(RequestStatsMiddleware, fastapi_app=app)
app.include_router(info_router)
app.include_router(auth_router)
app.include_router(forward_router)
app.include_router(stats_router)


# Заменяет стандартный 422 на безопасный
@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
    errors = [{key: error[key] for key in ("type", "loc", "msg")} for error in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": errors})
