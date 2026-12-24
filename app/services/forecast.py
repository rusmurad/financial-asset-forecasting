from dataclasses import dataclass
from datetime import date
from typing import Protocol

import pandas as pd

from app.ml.classifier import ReturnClassifier
from app.ml.errors import QuoteNotFoundError
from app.repositories.predictions import PredictionRepository
from app.schemas import (
    ClassificationResult,
    ClassProbabilities,
    ForecastRequest,
    ForecastResponse,
    RegressionResult,
)


class ForecastDateOutOfRangeError(ValueError):
    pass


class ModelNotAvailableError(RuntimeError):
    pass


@dataclass(frozen=True)
class RegressionPrediction:
    version: str
    horizon: int
    predicted_return: float


class Regressor(Protocol):
    def predict(self, history: pd.DataFrame, ticker: str, day: date) -> RegressionPrediction: ...


class ForecastService:
    def __init__(
        self,
        quotes: pd.DataFrame | None,
        classifier: ReturnClassifier | None,
        regressor: Regressor | None = None,
        start_date: date = date(2023, 1, 1),
        end_date: date = date(2025, 12, 31),
    ) -> None:
        self.quotes = quotes
        self.classifier = classifier
        self.regressor = regressor
        self.start_date = start_date
        self.end_date = end_date

    def predict(
        self,
        request: ForecastRequest,
        user_id: int,
        predictions: PredictionRepository,
    ) -> ForecastResponse:
        if not (self.start_date <= request.date <= self.end_date):
            raise ForecastDateOutOfRangeError(
                f"Date must be between {self.start_date.isoformat()} and {self.end_date.isoformat()}"
            )
        if self.quotes is None:
            raise ModelNotAvailableError("Quotes dataset is not loaded")

        need_cls = request.model in ("classification", "both")
        need_reg = request.model in ("regression", "both")

        if need_cls and self.classifier is None:
            raise ModelNotAvailableError("Classification model is not loaded")
        if need_reg and self.regressor is None:
            raise ModelNotAvailableError("Regression model is not configured")

        cutoff = pd.Timestamp(request.date)
        mask = (self.quotes["Ticker"] == request.ticker) & (self.quotes["Date"] <= cutoff)
        filtered = self.quotes.loc[mask]
        if filtered["Date"].duplicated().any():
            raise ValueError(f"Duplicate dates found for {request.ticker}")

        history = filtered.sort_values("Date")
        if history.empty or history.iloc[-1]["Date"] != cutoff:
            raise QuoteNotFoundError(
                f"No quote found for {request.ticker} on {request.date.isoformat()}"
            )

        classification: ClassificationResult | None = None
        if need_cls and self.classifier is not None:
            cls_pred = self.classifier.predict(history, request.ticker, request.date)
            classification = ClassificationResult(
                version=cls_pred.version,
                horizon=cls_pred.horizon,
                predicted_class=cls_pred.predicted_class,
                probabilities=ClassProbabilities(
                    down=cls_pred.probabilities["down"],
                    neutral=cls_pred.probabilities["neutral"],
                    up=cls_pred.probabilities["up"],
                ),
            )

        regression: RegressionResult | None = None
        if need_reg and self.regressor is not None:
            reg_pred = self.regressor.predict(history, request.ticker, request.date)
            regression = RegressionResult(
                version=reg_pred.version,
                horizon=reg_pred.horizon,
                predicted_return=reg_pred.predicted_return,
            )

        prediction_id = predictions.add(
            user_id=user_id,
            ticker=request.ticker,
            quote_date=request.date,
            requested_model=request.model,
            classification=classification,
            regression=regression,
        )
        return ForecastResponse(
            prediction_id=prediction_id,
            ticker=request.ticker,
            date=request.date,
            classification=classification,
            regression=regression,
        )
