from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from app.ml.errors import InsufficientHistoryError, QuoteNotFoundError
from app.ml.regressor import FEATURES, MIN_HISTORY_DAYS, ReturnRegressor, features_at
from app.services.forecast import RegressionPrediction
from tests.quotes_factory import make_synthetic_quotes
from utils.dataset import DEFAULT_HORIZON


def test_features_at_calculates_correct_returns() -> None:
    history = make_synthetic_quotes(n_days=30, tickers=("AAA",))
    day = history.iloc[-1]["Date"].date()

    result = features_at(history, "AAA", day)

    assert result.shape == (1, 3)
    assert list(result.columns) == FEATURES

    assert result.iloc[0]["ret_1d"] == pytest.approx(129 / 128 - 1)
    assert result.iloc[0]["ret_5d"] == pytest.approx(129 / 124 - 1)
    assert result.iloc[0]["ret_21d"] == pytest.approx(129 / 108 - 1)


def test_features_at_accepts_minimum_history() -> None:
    history = make_synthetic_quotes(
        n_days=MIN_HISTORY_DAYS,
        tickers=("AAA",),
    )
    day = history.iloc[-1]["Date"].date()

    result = features_at(history, "AAA", day)

    assert result.shape == (1, 3)
    assert np.isfinite(result.to_numpy()).all()


def test_features_at_rejects_insufficient_history() -> None:
    history = make_synthetic_quotes(
        n_days=MIN_HISTORY_DAYS - 1,
        tickers=("AAA",),
    )
    day = history.iloc[-1]["Date"].date()

    with pytest.raises(InsufficientHistoryError):
        features_at(history, "AAA", day)


def test_features_at_rejects_empty_history() -> None:
    history = pd.DataFrame()

    with pytest.raises(QuoteNotFoundError):
        features_at(history, "AAA", date(2025, 1, 1))


def test_features_at_rejects_missing_quote_date() -> None:
    history = make_synthetic_quotes(n_days=30, tickers=("AAA",))

    with pytest.raises(QuoteNotFoundError):
        features_at(history, "AAA", date(2025, 1, 1))


def test_features_at_rejects_non_finite_values() -> None:
    history = make_synthetic_quotes(n_days=30, tickers=("AAA",))
    day = history.iloc[-1]["Date"].date()

    history.loc[history.index[-1], "Adj Close"] = np.nan

    with pytest.raises(InsufficientHistoryError):
        features_at(history, "AAA", day)


@pytest.fixture
def trained_model() -> LinearRegression:

    X = pd.DataFrame(
        [
            [0.01, 0.02, 0.03],
            [0.02, 0.04, 0.01],
            [-0.01, 0.03, 0.05],
            [0.03, -0.02, 0.04],
            [-0.02, -0.01, 0.02],
        ],
        columns=FEATURES,
    )

    y = np.array([0.03, 0.02, -0.01, 0.04, -0.02])

    return LinearRegression().fit(X, y)


def test_regressor_predict(trained_model: LinearRegression) -> None:
    regressor = ReturnRegressor(
        pipeline=trained_model,
        features=FEATURES,
        version="linreg-v1",
        horizon=DEFAULT_HORIZON,
    )

    history = make_synthetic_quotes(n_days=30, tickers=("AAA",))
    day = history.iloc[-1]["Date"].date()

    result = regressor.predict(history, "AAA", day)

    expected = trained_model.predict(features_at(history, "AAA", day))[0]

    assert isinstance(result, RegressionPrediction)
    assert result.version == "linreg-v1"
    assert result.horizon == 21
    assert isinstance(result.predicted_return, float)
    assert np.isfinite(result.predicted_return)
    assert result.predicted_return == pytest.approx(expected)


def test_regressor_load(
    trained_model: LinearRegression,
    tmp_path: Path,
) -> None:
    path = tmp_path / "regressor.joblib"

    joblib.dump(
        {
            "pipeline": trained_model,
            "features": FEATURES,
            "version": "linreg-v1",
            "horizon": DEFAULT_HORIZON,
        },
        path,
    )

    regressor = ReturnRegressor.load(path)

    assert regressor.version == "linreg-v1"
    assert regressor.horizon == 21
    assert regressor.features == FEATURES

    history = make_synthetic_quotes(n_days=30, tickers=("AAA",))
    day = history.iloc[-1]["Date"].date()

    result = regressor.predict(history, "AAA", day)
    expected = trained_model.predict(features_at(history, "AAA", day))[0]

    assert result.predicted_return == pytest.approx(expected)


def test_regressor_rejects_wrong_features(
    trained_model: LinearRegression,
) -> None:
    with pytest.raises(ValueError, match="features"):
        ReturnRegressor(
            pipeline=trained_model,
            features=["ret_1d", "ret_5d"],
            version="linreg-v1",
            horizon=DEFAULT_HORIZON,
        )


def test_regressor_rejects_wrong_horizon(
    trained_model: LinearRegression,
) -> None:
    with pytest.raises(ValueError, match="horizon"):
        ReturnRegressor(
            pipeline=trained_model,
            features=FEATURES,
            version="linreg-v1",
            horizon=5,
        )


def test_regressor_rejects_invalid_pipeline() -> None:
    with pytest.raises(TypeError, match="predict"):
        ReturnRegressor(
            pipeline=object(),
            features=FEATURES,
            version="linreg-v1",
            horizon=DEFAULT_HORIZON,
        )


def test_regressor_rejects_missing_keys(tmp_path: Path) -> None:
    path = tmp_path / "regressor.joblib"

    joblib.dump({"version": "linreg-v1"}, path)

    with pytest.raises(ValueError, match="missing keys"):
        ReturnRegressor.load(path)


def test_regressor_rejects_invalid_artifact(tmp_path: Path) -> None:
    path = tmp_path / "regressor.joblib"

    joblib.dump("invalid artifact", path)

    with pytest.raises(TypeError, match="mapping"):
        ReturnRegressor.load(path)
