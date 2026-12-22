"""Feature engineering utilities for coffee shop sales."""

import pandas as pd


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create model features (e.g., day-of-week, hour, lags, rolling averages)."""
    # TODO: Add calendar, promotion, and rolling-window features.
    return df.copy()
