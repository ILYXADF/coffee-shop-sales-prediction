"""Unit tests for the multi-feature scikit-learn training and inference pipeline."""

from pathlib import Path

import joblib
import pytest

from generate_data import generate_sales_dataset
from train_sklearn import predict_sales, train_and_evaluate


def test_training_pipeline_meets_accuracy_bar_and_recovers_truth(tmp_path: Path) -> None:
    df = generate_sales_dataset(num_rows=1000, seed=42)
    best_model, metadata = train_and_evaluate(df)

    # Blueprint target: R2 > 0.85 (linear DGP with sigma=10 achieves ~0.95)
    assert metadata["test_metrics"]["r2"] > 0.90
    assert metadata["test_metrics"]["mae"] < 10.5
    assert metadata["best_model"] in {"LinearRegression", "RidgeCV"}

    # Coefficients should closely recover ground truth
    coefs = metadata["linear_coefficients"]
    assert coefs is not None
    assert coefs["temp_c"] == pytest.approx(4.5, abs=0.4)
    assert coefs["is_raining"] == pytest.approx(-25.0, abs=4.0)
    assert coefs["is_weekend"] == pytest.approx(30.0, abs=4.0)
    assert coefs["promo_active"] == pytest.approx(20.0, abs=4.0)

    # Serialization round-trip & monotonic behavioral checks
    model_path = tmp_path / "coffee_model.joblib"
    joblib.dump(best_model, model_path)
    reloaded = joblib.load(model_path)

    cold_rain = predict_sales(reloaded, temp_c=8.0, is_raining=True, is_weekend=False, promo_active=False)
    hot_promo_weekend = predict_sales(
        reloaded, temp_c=32.0, is_raining=False, is_weekend=True, promo_active=True
    )
    assert cold_rain >= 0.0
    assert hot_promo_weekend > cold_rain + 100.0
