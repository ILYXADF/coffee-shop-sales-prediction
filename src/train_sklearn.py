"""Cross-validated multi-feature scikit-learn training pipeline for coffee shop sales.

Compares LinearRegression, RidgeCV, RandomForestRegressor, and HistGradientBoostingRegressor
via 5-fold cross-validation on the training split (zero test-set leakage), selects the best
model by CV RMSE, evaluates on the held-out 20% test set, and serializes both the model
artifact and evaluation metadata.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from generate_data import FEATURE_COLUMNS, TARGET_COLUMN

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "coffee_sales.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "coffee_model.joblib"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"


def build_candidate_models(random_state: int = 42) -> dict[str, BaseEstimator]:
    """Return classic ML regression candidates with principled regularization."""
    return {
        "LinearRegression": Pipeline(
            steps=[
                ("model", LinearRegression()),
            ]
        ),
        "RidgeCV": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("model", RidgeCV(alphas=np.logspace(-3, 3, 25))),
            ]
        ),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=3,
            random_state=random_state,
            n_jobs=-1,
        ),
        "HistGradientBoostingRegressor": HistGradientBoostingRegressor(
            max_iter=200,
            max_depth=4,
            learning_rate=0.05,
            l2_regularization=1.0,
            random_state=random_state,
        ),
    }


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute R2, MAE, and RMSE regression metrics."""
    y_true_arr = np.asarray(y_true, dtype=np.float64)
    y_pred_arr = np.asarray(y_pred, dtype=np.float64)
    return {
        "r2": float(r2_score(y_true_arr, y_pred_arr)),
        "mae": float(mean_absolute_error(y_true_arr, y_pred_arr)),
        "rmse": float(root_mean_squared_error(y_true_arr, y_pred_arr)),
    }


def extract_linear_parameters(
    estimator: BaseEstimator,
    feature_names: tuple[str, ...],
) -> tuple[dict[str, float] | None, float | None]:
    """Extract raw-scale coefficients and intercept if estimator is a linear pipeline."""
    if not isinstance(estimator, Pipeline):
        return None, None

    model = estimator.named_steps.get("model")
    if model is None or not hasattr(model, "coef_"):
        return None, None

    coefs = np.asarray(model.coef_, dtype=np.float64).ravel()
    intercept = float(model.intercept_)

    scaler = estimator.named_steps.get("scaler")
    if isinstance(scaler, StandardScaler):
        scales = np.asarray(scaler.scale_, dtype=np.float64)
        means = np.asarray(scaler.mean_, dtype=np.float64)
        raw_coefs = coefs / scales
        raw_intercept = intercept - float(np.dot(raw_coefs, means))
    else:
        raw_coefs = coefs
        raw_intercept = intercept

    coef_map = {name: float(val) for name, val in zip(feature_names, raw_coefs, strict=True)}
    return coef_map, float(raw_intercept)


def predict_sales(
    model: BaseEstimator,
    temp_c: float,
    is_raining: bool | int,
    is_weekend: bool | int,
    promo_active: bool | int,
) -> float:
    """Predict daily iced coffee cups sold (clamped >= 0.0) using exact training schema."""
    row = pd.DataFrame(
        [
            {
                "temp_c": float(temp_c),
                "is_raining": int(bool(is_raining)),
                "is_weekend": int(bool(is_weekend)),
                "promo_active": int(bool(promo_active)),
            }
        ],
        columns=list(FEATURE_COLUMNS),
    )
    pred = float(model.predict(row)[0])
    return max(0.0, pred)


def train_and_evaluate(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[BaseEstimator, dict[str, Any]]:
    """Run 5-fold CV model selection on train split and evaluate on held-out test split."""
    x = df[list(FEATURE_COLUMNS)]
    y = df[TARGET_COLUMN].to_numpy(dtype=np.float64)

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=random_state,
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=random_state)
    candidates = build_candidate_models(random_state=random_state)
    comparison: list[dict[str, Any]] = []
    fitted_models: dict[str, BaseEstimator] = {}

    for name, estimator in candidates.items():
        scores = cross_validate(
            estimator,
            x_train,
            y_train,
            cv=cv,
            scoring={
                "r2": "r2",
                "neg_mae": "neg_mean_absolute_error",
                "neg_rmse": "neg_root_mean_squared_error",
            },
            n_jobs=1,
        )
        cv_rmse = float(-np.mean(scores["test_neg_rmse"]))
        cv_mae = float(-np.mean(scores["test_neg_mae"]))
        cv_r2 = float(np.mean(scores["test_r2"]))

        estimator.fit(x_train, y_train)
        fitted_models[name] = estimator

        test_preds = np.clip(estimator.predict(x_test), 0.0, None)
        test_metrics = evaluate_predictions(y_test, test_preds)

        comparison.append(
            {
                "model": name,
                "cv_r2": round(cv_r2, 4),
                "cv_mae": round(cv_mae, 4),
                "cv_rmse": round(cv_rmse, 4),
                "test_r2": round(test_metrics["r2"], 4),
                "test_mae": round(test_metrics["mae"], 4),
                "test_rmse": round(test_metrics["rmse"], 4),
            }
        )

    comparison.sort(key=lambda row: row["cv_rmse"])
    best_entry = comparison[0]
    best_name = best_entry["model"]
    best_model = fitted_models[best_name]

    best_test_preds = np.clip(best_model.predict(x_test), 0.0, None)
    residuals = y_test - best_test_preds
    residual_std = float(np.std(residuals, ddof=1))

    coefs, intercept = extract_linear_parameters(best_model, FEATURE_COLUMNS)

    metadata: dict[str, Any] = {
        "best_model": best_name,
        "feature_columns": list(FEATURE_COLUMNS),
        "target_column": TARGET_COLUMN,
        "dataset_rows": len(df),
        "train_rows": len(x_train),
        "test_rows": len(x_test),
        "cv_metrics": {
            "r2": best_entry["cv_r2"],
            "mae": best_entry["cv_mae"],
            "rmse": best_entry["cv_rmse"],
        },
        "test_metrics": {
            "r2": best_entry["test_r2"],
            "mae": best_entry["test_mae"],
            "rmse": best_entry["test_rmse"],
        },
        "residual_std": round(residual_std, 4),
        "linear_coefficients": coefs,
        "linear_intercept": intercept,
        "model_comparison": comparison,
    }
    return best_model, metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate multi-feature scikit-learn models for coffee sales."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--metadata-out", type=Path, default=DEFAULT_METADATA_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.data)
    best_model, metadata = train_and_evaluate(df)

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, args.model_out)

    args.metadata_out.parent.mkdir(parents=True, exist_ok=True)
    args.metadata_out.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("=== 5-Fold CV & Test Set Model Comparison ===")
    print(pd.DataFrame(metadata["model_comparison"]).to_string(index=False))
    print(
        f"\nSelected Best Model: {metadata['best_model']} | "
        f"Test R2={metadata['test_metrics']['r2']:.4f}, "
        f"MAE={metadata['test_metrics']['mae']:.2f} cups, "
        f"RMSE={metadata['test_metrics']['rmse']:.2f} cups"
    )
    if metadata["linear_coefficients"] is not None:
        print(
            f"Learned Coefficients: {metadata['linear_coefficients']} | "
            f"Intercept: {metadata['linear_intercept']:.4f}"
        )
    print(f"Saved model    -> {args.model_out}")
    print(f"Saved metadata -> {args.metadata_out}")


if __name__ == "__main__":
    main()
