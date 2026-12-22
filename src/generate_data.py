"""Synthetic daily iced coffee sales dataset generator.

Generates realistic daily weather, calendar, promotion, and sales records
following the ground-truth linear data-generating process with Gaussian noise.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

FEATURE_COLUMNS: tuple[str, ...] = (
    "temp_c",
    "is_raining",
    "is_weekend",
    "promo_active",
)
TARGET_COLUMN: str = "cups_sold"

# Ground-truth parameters (hidden from models during training)
TRUE_COEFFICIENTS: dict[str, float] = {
    "temp_c": 4.5,
    "is_raining": -25.0,
    "is_weekend": 30.0,
    "promo_active": 20.0,
}
TRUE_INTERCEPT: float = 15.0
NOISE_STD: float = 10.0

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "coffee_sales.csv"


def generate_sales_dataset(num_rows: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Generate a reproducible synthetic coffee shop sales DataFrame."""
    if num_rows <= 0:
        raise ValueError(f"num_rows must be positive, got {num_rows}.")

    rng = np.random.default_rng(seed)

    temp_c = np.round(rng.uniform(5.0, 35.0, size=num_rows), 2)
    is_raining = rng.binomial(n=1, p=0.30, size=num_rows).astype(int)
    is_weekend = rng.binomial(n=1, p=2.0 / 7.0, size=num_rows).astype(int)
    promo_active = rng.binomial(n=1, p=0.15, size=num_rows).astype(int)

    noise = rng.normal(loc=0.0, scale=NOISE_STD, size=num_rows)
    raw_sales = (
        TRUE_COEFFICIENTS["temp_c"] * temp_c
        + TRUE_COEFFICIENTS["is_raining"] * is_raining
        + TRUE_COEFFICIENTS["is_weekend"] * is_weekend
        + TRUE_COEFFICIENTS["promo_active"] * promo_active
        + TRUE_INTERCEPT
        + noise
    )
    cups_sold = np.rint(np.clip(raw_sales, 0.0, None)).astype(int)

    return pd.DataFrame(
        {
            "temp_c": temp_c,
            "is_raining": is_raining,
            "is_weekend": is_weekend,
            "promo_active": promo_active,
            "cups_sold": cups_sold,
        }
    )


def save_dataset(df: pd.DataFrame, output_path: Path = DEFAULT_OUTPUT_PATH) -> Path:
    """Persist the generated dataset to CSV, creating parent directories if needed."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate synthetic coffee shop daily iced coffee sales data."
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=1000,
        help="Number of daily records to generate (default: 1000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Output CSV path (default: {DEFAULT_OUTPUT_PATH}).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = generate_sales_dataset(num_rows=args.rows, seed=args.seed)
    saved_path = save_dataset(df, args.output)
    print(f"Generated {len(df)} rows -> {saved_path}")
    print(df.describe().round(2).to_string())


if __name__ == "__main__":
    main()
