"""Unit tests for synthetic coffee shop sales dataset generation."""

from pathlib import Path

import pandas as pd
import pytest

from generate_data import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    generate_sales_dataset,
    save_dataset,
)


def test_dataset_schema_and_ranges() -> None:
    df = generate_sales_dataset(num_rows=800, seed=42)
    assert list(df.columns) == [*FEATURE_COLUMNS, TARGET_COLUMN]
    assert len(df) == 800
    assert df["temp_c"].between(5.0, 35.0).all()
    for binary_col in ("is_raining", "is_weekend", "promo_active"):
        assert set(df[binary_col].unique()).issubset({0, 1})
    assert (df[TARGET_COLUMN] >= 0).all()
    assert pd.api.types.is_integer_dtype(df[TARGET_COLUMN])


def test_reproducibility_and_saving(tmp_path: Path) -> None:
    df1 = generate_sales_dataset(num_rows=200, seed=123)
    df2 = generate_sales_dataset(num_rows=200, seed=123)
    pd.testing.assert_frame_equal(df1, df2)

    out_path = save_dataset(df1, tmp_path / "coffee_sales.csv")
    reloaded = pd.read_csv(out_path)
    pd.testing.assert_frame_equal(df1, reloaded)


def test_invalid_row_count_raises() -> None:
    with pytest.raises(ValueError):
        generate_sales_dataset(num_rows=0)
