"""Unit tests for pure-NumPy from-scratch Gradient Descent."""

import numpy as np
import pytest

from generate_data import generate_sales_dataset
from train_from_scratch import (
    compute_closed_form_ols,
    train_gradient_descent,
    train_standardized_gradient_descent,
)


def test_raw_gradient_descent_decreases_mse() -> None:
    df = generate_sales_dataset(num_rows=500, seed=42)
    x = df["temp_c"].to_numpy(dtype=np.float64)
    y = df["cups_sold"].to_numpy(dtype=np.float64)

    res = train_gradient_descent(x, y, learning_rate=0.001, epochs=1000, verbose=False)
    assert res.final_mse < res.initial_mse * 0.1
    assert res.loss_history[-1] < res.loss_history[0]
    assert np.isfinite(res.weight) and np.isfinite(res.bias)


def test_standardized_gd_matches_closed_form_ols() -> None:
    df = generate_sales_dataset(num_rows=500, seed=42)
    x = df["temp_c"].to_numpy(dtype=np.float64)
    y = df["cups_sold"].to_numpy(dtype=np.float64)

    ols_w, ols_b, ols_mse = compute_closed_form_ols(x, y)
    res = train_standardized_gradient_descent(x, y, learning_rate=0.05, epochs=500, verbose=False)

    assert res.weight == pytest.approx(ols_w, rel=1e-4)
    assert res.bias == pytest.approx(ols_b, rel=1e-4)
    assert res.final_mse == pytest.approx(ols_mse, rel=1e-4)
