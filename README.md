# Coffee Shop Sales Predictor

A complete, production-structured supervised machine learning application that predicts daily iced coffee sales from weather and calendar features. Includes both a pure-NumPy Gradient Descent implementation from scratch and a cross-validated `scikit-learn` model selection pipeline, served via an interactive Streamlit web app.

## Project Structure

```text
coffee-shop-sales-prediction/
├── data/
│   └── coffee_sales.csv          # Synthetic daily sales dataset
├── models/
│   ├── coffee_model.joblib       # Best serialized scikit-learn pipeline
│   └── model_metadata.json       # Cross-validation, test metrics, and GD logs
├── src/
│   ├── generate_data.py          # Reproducible synthetic dataset generator
│   ├── train_from_scratch.py     # Pure NumPy Gradient Descent (raw & standardized)
│   └── train_sklearn.py          # Multi-model CV training & model selection pipeline
├── tests/                        # Automated pytest suite
├── app.py                        # Live Streamlit web application
├── pyproject.toml
└── requirements.txt
```

## Quick Start

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate data & train models
python src/generate_data.py
python src/train_from_scratch.py
python src/train_sklearn.py

# 4. Run unit tests
pytest -v

# 5. Launch the live Streamlit app
streamlit run app.py
```
