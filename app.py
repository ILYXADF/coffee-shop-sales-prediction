"""Live Streamlit application for Coffee Shop Iced Coffee Sales Prediction."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from train_sklearn import predict_sales

DATA_PATH = PROJECT_ROOT / "data" / "coffee_sales.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "coffee_model.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
GD_HISTORY_PATH = PROJECT_ROOT / "models" / "gd_history.json"


@st.cache_resource
def load_model() -> Any:
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_metadata() -> dict[str, Any]:
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


@st.cache_data
def load_gd_history() -> dict[str, Any] | None:
    if not GD_HISTORY_PATH.exists():
        return None
    return json.loads(GD_HISTORY_PATH.read_text(encoding="utf-8"))


def build_sales_scatter(
    df: pd.DataFrame,
    model: Any,
    temp_c: float,
    is_raining: bool,
    is_weekend: bool,
    promo_active: bool,
    predicted_cups: float,
    residual_std: float,
) -> plt.Figure:
    """Create scatter plot of historical sales with regression curve and live marker."""
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#111827")

    matching_mask = (
        (df["is_raining"] == int(is_raining))
        & (df["is_weekend"] == int(is_weekend))
        & (df["promo_active"] == int(promo_active))
    )
    other_df = df[~matching_mask]
    matched_df = df[matching_mask]

    ax.scatter(
        other_df["temp_c"],
        other_df["cups_sold"],
        alpha=0.22,
        s=22,
        color="#94a3b8",
        label="All historical days",
    )
    if not matched_df.empty:
        ax.scatter(
            matched_df["temp_c"],
            matched_df["cups_sold"],
            alpha=0.72,
            s=36,
            color="#38bdf8",
            edgecolors="#0f172a",
            linewidths=0.4,
            label="Matching condition days",
        )

    temps_grid = np.linspace(5.0, 35.0, 120)
    grid_df = pd.DataFrame(
        {
            "temp_c": temps_grid,
            "is_raining": int(is_raining),
            "is_weekend": int(is_weekend),
            "promo_active": int(promo_active),
        }
    )
    line_preds = np.clip(model.predict(grid_df), 0.0, None)
    ci_half = 1.96 * residual_std

    ax.plot(
        temps_grid,
        line_preds,
        color="#f59e0b",
        linewidth=2.4,
        label="Model prediction curve",
    )
    ax.fill_between(
        temps_grid,
        np.clip(line_preds - ci_half, 0.0, None),
        line_preds + ci_half,
        color="#f59e0b",
        alpha=0.14,
        label="95% prediction interval",
    )

    ax.scatter(
        [temp_c],
        [predicted_cups],
        s=280,
        marker="*",
        color="#ef4444",
        edgecolors="#fef08a",
        linewidths=1.4,
        zorder=6,
        label=f"Tomorrow's prediction ({predicted_cups:.0f} cups)",
    )
    ax.annotate(
        f"{predicted_cups:.0f} cups\n@ {temp_c:.1f}°C",
        xy=(temp_c, predicted_cups),
        xytext=(12, 12),
        textcoords="offset points",
        color="#fef08a",
        fontsize=9.5,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#1e293b", "edgecolor": "#f59e0b"},
    )

    ax.set_xlabel("Temperature (°C)", color="#e2e8f0", fontsize=10.5)
    ax.set_ylabel("Iced Coffees Sold (cups)", color="#e2e8f0", fontsize=10.5)
    ax.set_title(
        "Historical Temperature vs. Iced Coffee Sales",
        color="#f8fafc",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.tick_params(colors="#cbd5e1")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.grid(color="#334155", linestyle="--", linewidth=0.5, alpha=0.5)
    ax.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8.5)
    fig.tight_layout()
    return fig


def build_contribution_chart(
    metadata: dict[str, Any],
    temp_c: float,
    is_raining: bool,
    is_weekend: bool,
    promo_active: bool,
) -> plt.Figure | None:
    """Plot linear feature contributions explaining tomorrow's prediction."""
    coefs = metadata.get("linear_coefficients")
    intercept = metadata.get("linear_intercept")
    if not coefs or intercept is None:
        return None

    labels = ["Base Demand", f"Temp ({temp_c:.1f}°C)", "Rain", "Weekend", "Promotion"]
    values = [
        float(intercept),
        float(coefs["temp_c"]) * temp_c,
        float(coefs["is_raining"]) * int(is_raining),
        float(coefs["is_weekend"]) * int(is_weekend),
        float(coefs["promo_active"]) * int(promo_active),
    ]
    colors = ["#64748b" if i == 0 else ("#22c55e" if v >= 0 else "#ef4444") for i, v in enumerate(values)]

    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#111827")

    bars = ax.barh(labels, values, color=colors, edgecolor="#0f172a")
    ax.axvline(0.0, color="#cbd5e1", linewidth=0.9)
    for bar, val in zip(bars, values, strict=True):
        offset = 2.0 if val >= 0 else -2.0
        align = "left" if val >= 0 else "right"
        ax.text(
            val + offset,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:+.1f}",
            va="center",
            ha=align,
            color="#f8fafc",
            fontsize=9,
            fontweight="bold",
        )

    ax.set_xlabel("Contribution (cups)", color="#e2e8f0")
    ax.set_title("Prediction Breakdown by Factor", color="#f8fafc", fontweight="bold")
    ax.tick_params(colors="#cbd5e1")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.grid(axis="x", color="#334155", linestyle="--", linewidth=0.5, alpha=0.5)
    ax.invert_yaxis()
    fig.tight_layout()
    return fig


def build_gd_chart(gd_history: dict[str, Any]) -> plt.Figure:
    """Plot MSE convergence of raw vs. standardized Gradient Descent."""
    fig, ax = plt.subplots(figsize=(8.0, 3.8))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#111827")

    epochs = gd_history["epochs"]
    ax.plot(
        epochs,
        gd_history["raw_gd"]["loss_curve"],
        label=f"Raw GD (final MSE={gd_history['raw_gd']['final_mse']:.1f})",
        color="#f97316",
        linewidth=2.0,
    )
    ax.plot(
        epochs,
        gd_history["scaled_gd"]["loss_curve"],
        label=f"Standardized GD (final MSE={gd_history['scaled_gd']['final_mse']:.1f})",
        color="#38bdf8",
        linewidth=2.2,
    )
    ax.axhline(
        gd_history["exact_ols"]["mse"],
        color="#22c55e",
        linestyle="--",
        linewidth=1.5,
        label=f"Exact 1D OLS floor ({gd_history['exact_ols']['mse']:.1f})",
    )

    ax.set_yscale("log")
    ax.set_xlabel("Epoch", color="#e2e8f0")
    ax.set_ylabel("MSE Loss (log scale)", color="#e2e8f0")
    ax.set_title("From-Scratch Gradient Descent Convergence (1 Feature: temp_c)", color="#f8fafc", fontweight="bold")
    ax.tick_params(colors="#cbd5e1")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.grid(color="#334155", linestyle="--", linewidth=0.5, alpha=0.5)
    ax.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc")
    fig.tight_layout()
    return fig


def main() -> None:
    st.set_page_config(
        page_title="Coffee Shop Sales Predictor",
        page_icon="☕",
        layout="wide",
    )

    st.markdown(
        """
        <style>
        .hero-card {
            background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
            border: 1px solid #334155;
            border-radius: 14px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1rem;
        }
        .hero-value {
            font-size: 2.6rem;
            font-weight: 800;
            color: #fbbf24;
            line-height: 1.1;
        }
        .hero-label {
            font-size: 0.9rem;
            color: #94a3b8;
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("☕ Coffee Shop Iced Coffee Sales Predictor")
    st.caption(
        "Supervised ML forecasting powered by cross-validated regression (`scikit-learn`) "
        "alongside pure-NumPy Gradient Descent benchmarks."
    )

    model = load_model()
    df = load_data()
    metadata = load_metadata()
    gd_history = load_gd_history()

    with st.sidebar:
        st.header("Tomorrow's Forecast Inputs")
        temp_c = st.slider(
            "Temperature (°C)",
            min_value=5.0,
            max_value=35.0,
            value=24.0,
            step=0.5,
        )
        is_raining = st.checkbox("Is it raining?", value=False)
        is_weekend = st.checkbox("Is it a weekend?", value=False)
        promo_active = st.checkbox("Is a promotion active?", value=False)

        st.divider()
        st.subheader("Active Model Summary")
        st.write(f"**Model:** `{metadata['best_model']}`")
        st.write(f"**Test R²:** `{metadata['test_metrics']['r2']:.4f}`")
        st.write(f"**Test MAE:** `{metadata['test_metrics']['mae']:.2f} cups`")
        st.write(f"**Test RMSE:** `{metadata['test_metrics']['rmse']:.2f} cups`")

    predicted_cups = predict_sales(
        model=model,
        temp_c=temp_c,
        is_raining=is_raining,
        is_weekend=is_weekend,
        promo_active=promo_active,
    )
    residual_std = float(metadata.get("residual_std", 10.0))
    low_ci = max(0.0, predicted_cups - 1.96 * residual_std)
    high_ci = predicted_cups + 1.96 * residual_std
    hist_mean = float(df["cups_sold"].mean())
    delta_vs_avg = predicted_cups - hist_mean

    col1, col2, col3, col4 = st.columns([1.6, 1.1, 1.0, 1.0])
    with col1:
        st.markdown(
            f"""
            <div class="hero-card">
                <div class="hero-label">Predicted Iced Coffees Sold</div>
                <div class="hero-value">{predicted_cups:.0f} cups</div>
                <div style="color:#cbd5e1;font-size:0.88rem;margin-top:0.35rem;">
                    95% interval: <b>{low_ci:.0f} – {high_ci:.0f} cups</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.metric(
            label="vs. Historical Average",
            value=f"{predicted_cups:.1f} cups",
            delta=f"{delta_vs_avg:+.1f} cups",
        )
    with col3:
        st.metric(
            label="Model Test R²",
            value=f"{metadata['test_metrics']['r2']:.4f}",
            delta=f"CV R² {metadata['cv_metrics']['r2']:.4f}",
        )
    with col4:
        st.metric(
            label="Model Test MAE",
            value=f"{metadata['test_metrics']['mae']:.2f} cups",
            delta=f"RMSE {metadata['test_metrics']['rmse']:.2f}",
            delta_color="off",
        )

    left_col, right_col = st.columns([1.65, 1.0])
    with left_col:
        scatter_fig = build_sales_scatter(
            df=df,
            model=model,
            temp_c=temp_c,
            is_raining=is_raining,
            is_weekend=is_weekend,
            promo_active=promo_active,
            predicted_cups=predicted_cups,
            residual_std=residual_std,
        )
        st.pyplot(scatter_fig, width="stretch")
        plt.close(scatter_fig)

    with right_col:
        contrib_fig = build_contribution_chart(
            metadata=metadata,
            temp_c=temp_c,
            is_raining=is_raining,
            is_weekend=is_weekend,
            promo_active=promo_active,
        )
        if contrib_fig is not None:
            st.pyplot(contrib_fig, width="stretch")
            plt.close(contrib_fig)

        st.info(
            f"**Conditions:** {temp_c:.1f}°C · "
            f"{'Rainy' if is_raining else 'Dry'} · "
            f"{'Weekend' if is_weekend else 'Weekday'} · "
            f"{'Promo ON' if promo_active else 'No Promo'}"
        )

    tab_models, tab_gd = st.tabs(
        ["📊 5-Fold CV Model Comparison", "📉 From-Scratch Gradient Descent"]
    )
    with tab_models:
        st.dataframe(
            pd.DataFrame(metadata["model_comparison"]),
            width="stretch",
            hide_index=True,
        )
    with tab_gd:
        if gd_history is not None:
            gd_fig = build_gd_chart(gd_history)
            st.pyplot(gd_fig, width="stretch")
            plt.close(gd_fig)
        else:
            st.warning("Run `python src/train_from_scratch.py` to generate Gradient Descent history.")


if __name__ == "__main__":
    main()
