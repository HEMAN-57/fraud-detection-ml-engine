"""Interactive Streamlit dashboard for fraud detection.

Loads a trained XGBoost pipeline, lets the user tweak transaction features
with sliders, shows live fraud probability %, risk decision banner based on
``best_threshold`` from ``models/metrics.json``, and displays a Top-5 SHAP
feature attribution bar chart.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))


import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import re
def _fix_xgb_shap_explainer(clf, background_sample):
    try:
        return shap.TreeExplainer(clf)
    except ValueError:
        booster = clf.get_booster()
        cleaned = re.sub(r'"base_score":"\[([^\]]+)\]"', r'"base_score":"\1"', booster.save_config())
        booster.load_config(cleaned)
        try:
            return shap.TreeExplainer(booster)
        except Exception:
            return shap.Explainer(lambda x: clf.predict_proba(x)[:, 1], background_sample[:100])

import streamlit as st

from src.config import METRICS_PATH, MODEL_PATH

# ── Load model & metrics (cached via Streamlit) ──────────────────────────────
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_resource
def load_metrics():
    with open(METRICS_PATH) as f:
        return json.load(f)


# ── Pre-built sample transactions (one legitimate, one fraudulent) ───────────
def sample_legit() -> pd.DataFrame:
    """Return a single synthetic legitimate transaction."""
    return pd.DataFrame(
        {
            "Time": [12345.0],
            "V1": [0.123456,],
            "V2": [-0.234567,],
            "V3": [0.456789,],
            "V4": [-0.123456,],
            "V5": [0.234567,],
            "V6": [-0.456789,],
            "V7": [0.123456,],
            "V8": [-0.234567,],
            "V9": [0.456789,],
            "V10": [-0.123456,],
            "V11": [0.234567,],
            "V12": [-0.456789,],
            "V13": [0.123456,],
            "V14": [-0.234567,],
            "V15": [0.456789,],
            "V16": [-0.123456,],
            "V17": [0.234567,],
            "V18": [-0.456789,],
            "V19": [0.123456,],
            "V20": [-0.234567,],
            "V21": [0.456789,],
            "V22": [-0.123456,],
            "V23": [0.234567,],
            "V24": [-0.456789,],
            "V25": [0.123456,],
            "V26": [-0.234567,],
            "V27": [0.456789,],
            "V28": [-0.123456,],
            "Amount": [24.50],
        }
    )


def sample_fraud() -> pd.DataFrame:
    """Return a single synthetic fraudulent transaction."""
    return pd.DataFrame(
        {
            "Time": [0.0],
            "V1": [-1.359807,],
            "V2": [-1.358078,],
            "V3": [-1.514880,],
            "V4": [1.726188,],
            "V5": [0.293767,],
            "V6": [0.986948,],
            "V7": [-0.473236,],
            "V8": [0.601133,],
            "V9": [0.768484,],
            "V10": [-0.233155,],
            "V11": [0.682415,],
            "V12": [0.332306,],
            "V13": [0.262311,],
            "V14": [0.014434,],
            "V15": [-0.013506,],
            "V16": [0.400676,],
            "V17": [0.688019,],
            "V18": [0.336741,],
            "V19": [0.434188,],
            "V20": [-0.540088,],
            "V21": [0.791384,],
            "V22": [0.581592,],
            "V23": [-0.405238,],
            "V24": [-0.431221,],
            "V25": [-0.409466,],
            "V26": [0.047921,],
            "V27": [-0.298263,],
            "V28": [-0.163816,],
            "Amount": [0.00],
        }
    )


# ── Page setup ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Fraud Detection Dashboard",
    page_icon="🔒",
    layout="wide",
)

st.title("🔒 Real-Time Credit Card Fraud Detection Dashboard")
st.caption(
    "Leveraging leakage-free feature engineering, SMOTE inside CV folds, "
    "Optuna-tuned XGBoost, and SHAP explainability."
)

# ── Load model & metrics ─────────────────────────────────────────────────────
try:
    pipeline = load_model()
    metrics = load_metrics()
    best_threshold = metrics["test"]["best_threshold"]
except Exception as exc:
    st.error(f"Failed to load model or metrics: {exc}")
    st.stop()

# ── Sidebar: preset buttons ───────────────────────────────────────────────────
st.sidebar.header("📋 Quick Presets")
col1, col2 = st.sidebar.columns(2)

with col1:
    if st.button("✅ Load Sample Legitimate"):
        st.session_state["preset"] = sample_legit()

with col2:
    if st.button("🚨 Load Sample Fraudulent"):
        st.session_state["preset"] = sample_fraud()

# ── Main panel: interactive feature sliders ───────────────────────────────────
st.subheader("🎛️  Transaction Features")

# Get default transaction (from preset or fresh defaults)
if "preset" in st.session_state:
    txn = st.session_state["preset"].copy()
    # Remove after use so sliders reflect loaded values
    # (we will use these as defaults for sliders)
    default_txn = txn.iloc[0].to_dict()
else:
    default_txn = sample_legit().iloc[0].to_dict()

# Create slider columns for key features
slider_cols = st.columns(3)

with slider_cols[0]:
    st.write("**Time & Amount**")
    time_val = st.slider("Time (seconds since first txn)", 0.0, 172792.0, float(default_txn["Time"]))
    amount_val = st.slider("Amount ($)", 0.0, 5000.0, float(default_txn["Amount"]))

with slider_cols[1]:
    st.write("**PCA Components (V1–V14)**")
    v1_val = st.slider("V1", -5.0, 5.0, float(default_txn["V1"]))
    v2_val = st.slider("V2", -5.0, 5.0, float(default_txn["V2"]))
    v3_val = st.slider("V3", -5.0, 5.0, float(default_txn["V3"]))
    v4_val = st.slider("V4", -5.0, 5.0, float(default_txn["V4"]))
    v5_val = st.slider("V5", -5.0, 5.0, float(default_txn["V5"]))
    v6_val = st.slider("V6", -5.0, 5.0, float(default_txn["V6"]))
    v7_val = st.slider("V7", -5.0, 5.0, float(default_txn["V7"]))
    v8_val = st.slider("V8", -5.0, 5.0, float(default_txn["V8"]))
    v9_val = st.slider("V9", -5.0, 5.0, float(default_txn["V9"]))
    v10_val = st.slider("V10", -5.0, 5.0, float(default_txn["V10"]))
    v11_val = st.slider("V11", -5.0, 5.0, float(default_txn["V11"]))
    v12_val = st.slider("V12", -5.0, 5.0, float(default_txn["V12"]))
    v13_val = st.slider("V13", -5.0, 5.0, float(default_txn["V13"]))
    v14_val = st.slider("V14", -5.0, 5.0, float(default_txn["V14"]))

with slider_cols[2]:
    st.write("**PCA Components (V15–V28)**")
    v15_val = st.slider("V15", -5.0, 5.0, float(default_txn["V15"]))
    v16_val = st.slider("V16", -5.0, 5.0, float(default_txn["V16"]))
    v17_val = st.slider("V17", -5.0, 5.0, float(default_txn["V17"]))
    v18_val = st.slider("V18", -5.0, 5.0, float(default_txn["V18"]))
    v19_val = st.slider("V19", -5.0, 5.0, float(default_txn["V19"]))
    v20_val = st.slider("V20", -5.0, 5.0, float(default_txn["V20"]))
    v21_val = st.slider("V21", -5.0, 5.0, float(default_txn["V21"]))
    v22_val = st.slider("V22", -5.0, 5.0, float(default_txn["V22"]))
    v23_val = st.slider("V23", -5.0, 5.0, float(default_txn["V23"]))
    v24_val = st.slider("V24", -5.0, 5.0, float(default_txn["V24"]))
    v25_val = st.slider("V25", -5.0, 5.0, float(default_txn["V25"]))
    v26_val = st.slider("V26", -5.0, 5.0, float(default_txn["V26"]))
    v27_val = st.slider("V27", -5.0, 5.0, float(default_txn["V27"]))
    v28_val = st.slider("V28", -5.0, 5.0, float(default_txn["V28"]))

# ── Assemble transaction DataFrame from slider values ─────────────────────────
transaction = pd.DataFrame(
    {
        "Time": [time_val],
        "V1": [v1_val],
        "V2": [v2_val],
        "V3": [v3_val],
        "V4": [v4_val],
        "V5": [v5_val],
        "V6": [v6_val],
        "V7": [v7_val],
        "V8": [v8_val],
        "V9": [v9_val],
        "V10": [v10_val],
        "V11": [v11_val],
        "V12": [v12_val],
        "V13": [v13_val],
        "V14": [v14_val],
        "V15": [v15_val],
        "V16": [v16_val],
        "V17": [v17_val],
        "V18": [v18_val],
        "V19": [v19_val],
        "V20": [v20_val],
        "V21": [v21_val],
        "V22": [v22_val],
        "V23": [v23_val],
        "V24": [v24_val],
        "V25": [v25_val],
        "V26": [v26_val],
        "V27": [v27_val],
        "V28": [v28_val],
        "Amount": [amount_val],
    }
)

# ── Prediction ────────────────────────────────────────────────────────────────
st.subheader("🔮 Prediction")

with st.spinner("Scoring transaction ..."):
    proba = float(pipeline.predict_proba(transaction)[:, 1][0])

col_p, col_th = st.columns(2)
with col_p:
    st.metric("Fraud Probability", f"{proba:.4%}")
with col_th:
    st.metric("Decision Threshold", f"{best_threshold:.4f}")

# ── Risk Decision Banner ──────────────────────────────────────────────────────
st.markdown("---")
if proba >= best_threshold:
    st.error(
        f"🚨 **FRAUD DETECTED** — Probability ({proba:.2%}) exceeds "
        f"threshold ({best_threshold:.2%}). This transaction is flagged as fraudulent."
    )
else:
    st.success(
        f"✅ **LEGITIMATE** — Probability ({proba:.2%}) is below "
        f"threshold ({best_threshold:.2%}). This transaction appears legitimate."
    )

# ── SHAP Feature Attribution (Top-5) ─────────────────────────────────────────
st.subheader("📊 Top-5 SHAP Feature Attributions")
st.caption("Feature contributions to the current prediction (higher = more impactful)")

try:
    # Transform the transaction through the feature engineer
    feature_engineer = pipeline.named_steps["feature_engineer"]
    transformed = feature_engineer.transform(transaction)

    clf = pipeline.named_steps["classifier"]
    explainer = _fix_xgb_shap_explainer(clf, transformed)
    shap_values = explainer.shap_values(transformed) if isinstance(explainer, shap.TreeExplainer) else explainer(transformed).values

    if isinstance(shap_values, list) and len(shap_values) > 1:
        sv = shap_values[1]
    else:
        sv = shap_values

    # Handle single-row: take first row of shap_values
    sv_row = sv[0] if sv.ndim > 1 else sv
    feature_names = transformed.columns.tolist()

    # Top-5 by absolute SHAP value
    top5_idx = np.argsort(np.abs(sv_row))[::-1][:5]
    top5_features = [feature_names[i] for i in top5_idx]
    top5_values = [sv_row[i] for i in top5_idx]

    # Plot with matplotlib and display via st.pyplot
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = ["#dc2626" if v > 0 else "#2563eb" for v in top5_values]
    ax.barh(
        range(len(top5_values)),
        top5_values,
        color=colors,
        edgecolor="white",
        linewidth=0.5,
    )
    ax.set_yticks(range(len(top5_values)))
    ax.set_yticklabels(top5_features, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel("SHAP Value (contribution to fraud score)")
    ax.axvline(0, color="gray", linewidth=0.8)
    ax.set_title("Top-5 SHAP Feature Attributions")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # Display table
    st.dataframe(
        pd.DataFrame(
            {
                "Feature": top5_features,
                "SHAP Value": [f"{v:+.4f}" for v in top5_values],
                "Direction": ["↑ Increases fraud risk" if v > 0 else "↓ Decreases fraud risk" for v in top5_values],
            }
        ),
        use_container_width=True,
    )

except Exception as exc:
    st.warning(f"SHAP attribution unavailable: {exc}")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption(
    "Model: Optuna-tuned XGBoost | "
    "Feature engineering: leakage-free (SMOTE inside CV) | "
    "SHAP explainability | "
    f"Best F1 threshold: {best_threshold:.4f}"
)