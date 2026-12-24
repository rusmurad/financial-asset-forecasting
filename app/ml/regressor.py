from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from app.ml.errors import InsufficientHistoryError, QuoteNotFoundError
from app.services.forecast import RegressionPrediction
from utils.dataset import DEFAULT_HORIZON, add_base_features

FEATURES = ["ret_1d", "ret_5d", "ret_21d"]
MIN_HISTORY_DAYS = 22

REQUIRED_BUNDLE_KEYS = frozenset({"pipeline", "features", "version", "horizon"})


def features_at(
    history: pd.DataFrame,
    ticker: str,
    day: date,
) -> pd.DataFrame:

    cutoff = pd.Timestamp(day)

    window = history.tail(MIN_HISTORY_DAYS)

    if window.empty or window.iloc[-1]["Date"] != cutoff:
        raise QuoteNotFoundError(f"No quote found for {ticker} on {day.isoformat()}")

    if len(window) < MIN_HISTORY_DAYS:
        raise InsufficientHistoryError(
            f"Insufficient history for {ticker} on {day.isoformat()}: "
            f"need {MIN_HISTORY_DAYS} sessions"
        )

    row = add_base_features(window)[FEATURES].tail(1)

    if not np.isfinite(row.to_numpy(dtype=float)).all():
        raise InsufficientHistoryError(
            f"Invalid regression features for {ticker} on {day.isoformat()}"
        )

    return row


class ReturnRegressor:
    def __init__(
        self,
        pipeline: Any,
        features: list[str],
        version: str,
        horizon: int,
    ) -> None:
        if features != FEATURES:
            raise ValueError("Regressor artifact features do not match expected FEATURES")

        if horizon != DEFAULT_HORIZON:
            raise ValueError(f"Unexpected regression horizon: {horizon}")

        if not callable(getattr(pipeline, "predict", None)):
            raise TypeError("Regressor pipeline is missing predict method")

        if hasattr(pipeline, "feature_names_in_") and list(pipeline.feature_names_in_) != FEATURES:
            raise ValueError("Pipeline feature names do not match expected FEATURES")

        self.pipeline = pipeline
        self.features = list(features)
        self.version = version
        self.horizon = horizon

    @classmethod
    def load(cls, path: Path) -> "ReturnRegressor":

        bundle = joblib.load(path)

        if not isinstance(bundle, Mapping):
            raise TypeError("Regressor artifact must be a mapping")

        missing = REQUIRED_BUNDLE_KEYS - set(bundle.keys())

        if missing:
            raise ValueError(f"Regressor artifact is missing keys: {sorted(missing)}")

        return cls(
            pipeline=bundle["pipeline"],
            features=list(bundle["features"]),
            version=str(bundle["version"]),
            horizon=int(bundle["horizon"]),
        )

    def predict(
        self,
        history: pd.DataFrame,
        ticker: str,
        day: date,
    ) -> RegressionPrediction:

        row = features_at(history, ticker, day)

        predicted_return = float(self.pipeline.predict(row)[0])

        if not np.isfinite(predicted_return):
            raise ValueError("Regressor returned a non-finite prediction")

        return RegressionPrediction(
            version=self.version,
            horizon=self.horizon,
            predicted_return=predicted_return,
        )
