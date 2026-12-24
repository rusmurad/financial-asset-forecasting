from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.ml.classifier import FEATURES
from utils.dataset import (
    DEFAULT_CLASS_THRESHOLD,
    DEFAULT_HORIZON,
    FEATURE_GROUPS,
    add_extended_features,
    add_targets,
    load_quotes_clean,
    split_by_dates,
)

MODEL_VERSION = "logreg-v1"
TRAIN_SPLITS = {
    "fit": ("2010-01-01", "2022-12-31"),
    "test": ("2023-01-01", "2025-12-31"),
}


def train(output_dir: Path = Path("artifacts")) -> dict[str, float | int]:
    quotes = load_quotes_clean()
    frame = add_targets(add_extended_features(quotes))
    # Фильтруем пропуски по всем 25 признакам, чтобы точно повторить сплит из ноутбука.
    all_features = [col for group in FEATURE_GROUPS.values() for col in group]
    splits = split_by_dates(frame, splits=TRAIN_SPLITS, feature_cols=all_features)
    fit_df, test_df = splits["fit"], splits["test"]

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    solver="saga",
                    l1_ratio=1.0,
                    C=0.1,
                    class_weight="balanced",
                    max_iter=3000,
                    random_state=42,
                ),
            ),
        ]
    )
    model.fit(fit_df[FEATURES], fit_df["target_class"])
    macro_f1 = float(
        f1_score(test_df["target_class"], model.predict(test_df[FEATURES]), average="macro")
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": model,
            "features": FEATURES,
            "version": MODEL_VERSION,
            "threshold": DEFAULT_CLASS_THRESHOLD,
            "horizon": DEFAULT_HORIZON,
        },
        output_dir / "classifier.joblib",
    )
    quotes.to_csv(output_dir / "quotes.csv", index=False)

    return {"fit_rows": len(fit_df), "test_rows": len(test_df), "macro_f1": macro_f1}


def main() -> None:
    metrics = train()
    print(
        f"fit={metrics['fit_rows']} test={metrics['test_rows']} macro_f1={metrics['macro_f1']:.6f}"
    )


if __name__ == "__main__":
    main()
