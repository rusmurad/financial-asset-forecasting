from pathlib import Path

import joblib
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, root_mean_squared_error

from app.ml.regressor import FEATURES
from utils.dataset import (
    BASE_FEATURE_COLS,
    DEFAULT_HORIZON,
    add_base_features,
    add_targets,
    load_quotes_clean,
    split_by_dates,
)

MODEL_VERSION = "linreg-v1"

TRAIN_SPLITS = {
    "fit": ("2010-01-01", "2022-12-31"),
    "test": ("2023-01-01", "2025-12-31"),
}


def train(output_dir: Path = Path("artifacts")) -> dict[str, float | int]:
    """Обучает общую линейную регрессию и сохраняет модель."""

    quotes = load_quotes_clean()

    frame = add_targets(
        add_base_features(quotes),
        horizon=DEFAULT_HORIZON,
    )

    splits = split_by_dates(
        frame,
        splits=TRAIN_SPLITS,
        feature_cols=BASE_FEATURE_COLS,
    )

    fit_df = splits["fit"]
    test_df = splits["test"]

    model = LinearRegression()

    model.fit(
        fit_df[FEATURES],
        fit_df["target_return"],
    )

    predictions = model.predict(test_df[FEATURES])

    mse = float(mean_squared_error(test_df["target_return"], predictions))
    rmse = float(root_mean_squared_error(test_df["target_return"], predictions))
    mae = float(mean_absolute_error(test_df["target_return"], predictions))

    output_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "pipeline": model,
            "features": FEATURES,
            "version": MODEL_VERSION,
            "horizon": DEFAULT_HORIZON,
        },
        output_dir / "regressor.joblib",
    )

    return {
        "fit_rows": len(fit_df),
        "test_rows": len(test_df),
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
    }


def main() -> None:
    metrics = train()

    print(
        f"fit={metrics['fit_rows']} "
        f"test={metrics['test_rows']} "
        f"mse={metrics['mse']:.6f} "
        f"rmse={metrics['rmse']:.6f} "
        f"mae={metrics['mae']:.6f}"
    )


if __name__ == "__main__":
    main()
