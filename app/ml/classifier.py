import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from app.ml.errors import InsufficientHistoryError, QuoteNotFoundError
from utils.dataset import FEATURE_GROUPS, add_extended_features

FEATURES: list[str] = FEATURE_GROUPS["base"] + FEATURE_GROUPS["volatility"]
MIN_HISTORY_DAYS = 64
EXPECTED_CLASSES = (-1, 0, 1)
CLASS_NAMES = {-1: "down", 0: "neutral", 1: "up"}
REQUIRED_BUNDLE_KEYS = frozenset({"pipeline", "features", "version", "horizon", "threshold"})


@dataclass(frozen=True)
class ClassificationPrediction:
    version: str
    horizon: int
    predicted_class: int
    probabilities: dict[str, float]


def features_at(quotes: pd.DataFrame, ticker: str, day: date) -> pd.DataFrame:
    cutoff = pd.Timestamp(day)
    mask = (quotes["Ticker"] == ticker) & (quotes["Date"] <= cutoff)
    filtered = quotes.loc[mask]
    if filtered["Date"].duplicated().any():
        raise ValueError(f"Duplicate dates found for {ticker}")

    window = filtered.sort_values("Date").tail(MIN_HISTORY_DAYS)
    if window.empty or window.iloc[-1]["Date"] != cutoff:
        raise QuoteNotFoundError(f"No quote found for {ticker} on {day.isoformat()}")
    if len(window) < MIN_HISTORY_DAYS:
        raise InsufficientHistoryError(
            f"Insufficient history for {ticker} on {day.isoformat()}: need {MIN_HISTORY_DAYS} sessions"
        )

    row = add_extended_features(window)[FEATURES].tail(1)
    if not np.isfinite(row.to_numpy(dtype=float)).all():
        raise InsufficientHistoryError(f"Invalid features for {ticker} on {day.isoformat()}")
    return row


class ReturnClassifier:
    def __init__(
        self,
        pipeline: Any,
        features: list[str],
        version: str,
        horizon: int,
        threshold: float,
    ) -> None:
        if not version.strip():
            raise ValueError("Classifier version must be non-empty")
        if horizon <= 0:
            raise ValueError("Classifier horizon must be positive")
        if not math.isfinite(threshold) or threshold <= 0:
            raise ValueError("Classifier threshold must be finite and positive")
        if list(features) != FEATURES:
            raise ValueError("Classifier artifact features do not match expected FEATURES")
        if not (
            hasattr(pipeline, "classes_")
            and callable(getattr(pipeline, "predict", None))
            and callable(getattr(pipeline, "predict_proba", None))
        ):
            raise ValueError("Classifier pipeline is missing required sklearn methods")
        if hasattr(pipeline, "feature_names_in_") and list(pipeline.feature_names_in_) != FEATURES:
            raise ValueError("Pipeline feature names do not match expected FEATURES")
        if tuple(int(c) for c in pipeline.classes_) != EXPECTED_CLASSES:
            raise ValueError(f"Unexpected classifier classes: {list(pipeline.classes_)}")

        self.pipeline = pipeline
        self.features = list(features)
        self.version = version
        self.horizon = horizon
        self.threshold = threshold

    @classmethod
    def load(cls, path: Path) -> "ReturnClassifier":
        bundle = joblib.load(path)
        if not isinstance(bundle, Mapping):
            raise TypeError("Classifier artifact must be a mapping")
        missing = REQUIRED_BUNDLE_KEYS - set(bundle.keys())
        if missing:
            raise ValueError(f"Classifier artifact is missing keys: {sorted(missing)}")
        return cls(
            pipeline=bundle["pipeline"],
            features=list(bundle["features"]),
            version=str(bundle["version"]),
            horizon=int(bundle["horizon"]),
            threshold=float(bundle["threshold"]),
        )

    def predict(self, quotes: pd.DataFrame, ticker: str, day: date) -> ClassificationPrediction:
        row = features_at(quotes, ticker, day)
        probs = self.pipeline.predict_proba(row)[0]
        by_label = {
            int(label): float(score)
            for label, score in zip(self.pipeline.classes_, probs, strict=True)
        }
        predicted_class = int(self.pipeline.predict(row)[0])
        return ClassificationPrediction(
            version=self.version,
            horizon=self.horizon,
            predicted_class=predicted_class,
            probabilities={name: by_label[label] for label, name in CLASS_NAMES.items()},
        )
