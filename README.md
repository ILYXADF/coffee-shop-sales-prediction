# Coffee Shop Sales Prediction

Classic machine learning starter repository for predicting coffee shop sales using Python, `pandas`, and `scikit-learn`.

## Project Structure

```text
coffee-shop-sales-prediction/
├── data/
│   ├── raw/              # Original immutable datasets
│   └── processed/        # Cleaned and feature-engineered datasets
├── models/               # Serialized model artifacts
├── notebooks/            # Exploratory data analysis notebooks
├── src/
│   └── coffee_sales/
│       ├── __init__.py
│       ├── data.py       # Data loading and cleaning
│       ├── features.py   # Feature engineering
│       ├── train.py      # Model training entry point
│       └── evaluate.py   # Regression evaluation metrics
├── tests/
│   └── test_pipeline.py
├── pyproject.toml
└── requirements.txt
```

## Getting Started

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -e ".[dev]"
pytest
```

## Planned Workflow

1. Place raw sales CSV data in `data/raw/`.
2. Implement cleaning logic in `src/coffee_sales/data.py`.
3. Add time, weather, and product features in `src/coffee_sales/features.py`.
4. Train baseline classic ML regressors (e.g., Linear Regression, Random Forest, Gradient Boosting) in `src/coffee_sales/train.py`.
5. Track MAE, RMSE, and R² in `src/coffee_sales/evaluate.py`.
