"""Data loading and preprocessing utilities."""

from pathlib import Path
import pandas as pd


def load_raw_sales(path: str | Path) -> pd.DataFrame:
    """Load raw coffee shop sales data from a CSV file."""
    return pd.read_csv(path)


def clean_sales_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw sales data (handle missing values, types, and duplicates)."""
    # TODO: Implement domain-specific cleaning steps.
    return df.dropna().drop_duplicates().reset_index(drop=True)
