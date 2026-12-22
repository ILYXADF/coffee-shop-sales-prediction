"""Pure-NumPy Gradient Descent trainer for 1-feature coffee sales regression.

Implements both raw-feature Gradient Descent (matching the foundational blueprint)
and feature-standardized Gradient Descent (demonstrating convergence acceleration
to the closed-form Ordinary Least Squares optimum).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "coffee_sales.csv"
DEFAULT_HISTORY_PATH = PROJECT_ROOT / "models" / "gd_history.json"


@dataclass(frozen=True)
class GDResult:
    weight: float
    bias: float
    final_mse: float
    initial_mse: float
    loss_history: list[float]


def compute_mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Return Mean Squared Error between targets and predictions."""
    return float(np.mean((y_pred - y_true) ** 2))


def compute_closed_form_ols(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Compute exact 1D OLS weight, bias, and MSE for verification."""
    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    x_centered = x - x_mean
    denom = float(np.dot(x_centered, x_centered))
    if denom == 0.0:
        raise ValueError("Feature variance is zero; OLS slope is undefined.")
    weight = float(np.dot(x_centered, y - y_mean) / denom)
    bias = y_mean - weight * x_mean
    mse = compute_mse(y, weight * x + bias)
    return weight, bias, mse


def train_gradient_descent(
    x: np.ndarray,
    y: np.ndarray,
    learning_rate: float = 0.001,
    epochs: int = 1000,
    verbose: bool = True,
) -> GDResult:
    """Train y = w * x + b via batch Gradient Descent from scratch."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    n = len(x_arr)
    if n == 0:
        raise ValueError("Training arrays must not be empty.")

    w = 0.0
    b = 0.0
    loss_history: list[float] = []

    for epoch in range(1, epochs + 1):
        y_pred = w * x_arr + b
        errors = y_pred - y_arr
        mse = float(np.mean(errors**2))
        loss_history.append(mse)

        dw = float((2.0 / n) * np.dot(errors, x_arr))
        db = float((2.0 / n) * np.sum(errors))

        w -= learning_rate * dw
        b -= learning_rate * db

        if verbose and (epoch == 1 or epoch % 100 == 0):
            print(f"[Raw GD] Epoch {epoch:4d}/{epochs} | MSE: {mse:10.4f} | w={w:.4f}, b={b:.4f}")

    final_mse = compute_mse(y_arr, w * x_arr + b)
    return GDResult(
        weight=w,
        bias=b,
        final_mse=final_mse,
        initial_mse=loss_history[0],
        loss_history=loss_history,
    )


def train_standardized_gradient_descent(
    x: np.ndarray,
    y: np.ndarray,
    learning_rate: float = 0.05,
    epochs: int = 1000,
    verbose: bool = True,
) -> GDResult:
    """Train via Gradient Descent on standardized features, then map back to raw scale."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    x_mean = float(np.mean(x_arr))
    x_std = float(np.std(x_arr))
    if x_std == 0.0:
        raise ValueError("Cannot standardize constant feature.")

    x_scaled = (x_arr - x_mean) / x_std
    n = len(x_arr)

    w_s = 0.0
    b_s = 0.0
    loss_history: list[float] = []

    for epoch in range(1, epochs + 1):
        y_pred = w_s * x_scaled + b_s
        errors = y_pred - y_arr
        mse = float(np.mean(errors**2))
        loss_history.append(mse)

        dw_s = float((2.0 / n) * np.dot(errors, x_scaled))
        db_s = float((2.0 / n) * np.sum(errors))

        w_s -= learning_rate * dw_s
        b_s -= learning_rate * db_s

        if verbose and (epoch == 1 or epoch % 200 == 0):
            w_raw = w_s / x_std
            b_raw = b_s - w_raw * x_mean
            print(
                f"[Scaled GD] Epoch {epoch:4d}/{epochs} | MSE: {mse:10.4f} "
                f"| w={w_raw:.4f}, b={b_raw:.4f}"
            )

    w_raw = w_s / x_std
    b_raw = b_s - w_raw * x_mean
    final_mse = compute_mse(y_arr, w_raw * x_arr + b_raw)
    return GDResult(
        weight=w_raw,
        bias=b_raw,
        final_mse=final_mse,
        initial_mse=loss_history[0],
        loss_history=loss_history,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run pure-NumPy Gradient Descent on temp_c -> cups_sold."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--history-out", type=Path, default=DEFAULT_HISTORY_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.data)
    x = df["temp_c"].to_numpy(dtype=np.float64)
    y = df["cups_sold"].to_numpy(dtype=np.float64)

    ols_w, ols_b, ols_mse = compute_closed_form_ols(x, y)
    raw_res = train_gradient_descent(x, y, learning_rate=args.lr, epochs=args.epochs, verbose=True)
    scaled_res = train_standardized_gradient_descent(
        x, y, learning_rate=0.05, epochs=args.epochs, verbose=True
    )

    print("\n--- Convergence Summary (1-Feature: temp_c -> cups_sold) ---")
    print(f"Raw GD    : w={raw_res.weight:.4f}, b={raw_res.bias:.4f}, MSE={raw_res.final_mse:.4f}")
    print(
        f"Scaled GD : w={scaled_res.weight:.4f}, b={scaled_res.bias:.4f}, "
        f"MSE={scaled_res.final_mse:.4f}"
    )
    print(f"Exact OLS : w={ols_w:.4f}, b={ols_b:.4f}, MSE={ols_mse:.4f}")

    # Persist thinned convergence trace for dashboard plotting
    stride = max(1, args.epochs // 100)
    epochs_logged = list(range(1, args.epochs + 1, stride))
    payload = {
        "epochs": epochs_logged,
        "raw_gd": {
            **{k: v for k, v in asdict(raw_res).items() if k != "loss_history"},
            "loss_curve": [raw_res.loss_history[e - 1] for e in epochs_logged],
        },
        "scaled_gd": {
            **{k: v for k, v in asdict(scaled_res).items() if k != "loss_history"},
            "loss_curve": [scaled_res.loss_history[e - 1] for e in epochs_logged],
        },
        "exact_ols": {"weight": ols_w, "bias": ols_b, "mse": ols_mse},
    }
    args.history_out.parent.mkdir(parents=True, exist_ok=True)
    args.history_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved GD history -> {args.history_out}")


if __name__ == "__main__":
    main()
