"""Model training entry point."""

from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_model_pipeline(random_state: int = 42) -> Pipeline:
    """Construct a baseline scikit-learn regression pipeline."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("regressor", RandomForestRegressor(random_state=random_state)),
        ]
    )


def main() -> None:
    """Run training workflow."""
    # TODO: Wire up data loading, feature engineering, train/test split, and model saving.
    raise NotImplementedError("Training pipeline not yet connected to a dataset.")


if __name__ == "__main__":
    main()
