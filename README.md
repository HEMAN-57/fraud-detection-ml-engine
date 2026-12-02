# Real-Time Transaction Fraud Detection Engine

An end-to-end Machine Learning pipeline and interactive inference dashboard for detecting fraudulent credit card transactions under extreme class imbalance (`0.172%` positive fraud class; built and verified on Python 3.14), engineered with strict zero test-set leakage and out-of-fold threshold calibration.

---

## System Architecture & Performance Highlights

* **Architecture:** Uses Stratified K-Fold CV, SMOTE strictly inside training folds, Optuna-tuned XGBoost, and an out-of-fold calibrated decision threshold (`0.7554`).
* **Held-Out Test Performance (56,962 transactions):** 
  * **PR-AUC:** `0.8817`
  * **ROC-AUC:** `0.9758`
  * **Precision:** `0.9318` (`93.2%`)
  * **Recall:** `0.8367` (`83.7%`)
  * **F1-Score:** `0.8817`

---

## Visual Evaluation & Explainability

### 1. Precision-Recall Curve
![Precision-Recall Curve](assets/pr_curve.png)

### 2. Confusion Matrix (OOF Threshold = 0.755)
![Confusion Matrix](assets/confusion_matrix.png)

### 3. Global SHAP Feature Attribution
![SHAP Feature Summary](assets/shap_summary.png)

---

## Quickstart

```bash
# 1. Clone repository & install dependencies
git clone https://github.com/HEMAN-57/fraud-detection-ml-engine
cd fraud-detection-ml-engine
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Train models & evaluate
PYTHONPATH=src python -m src.train
PYTHONPATH=src python -m src.evaluate

# 3. Launch interactive Streamlit dashboard
streamlit run app.py
```

> **Note:** On a fresh clone, `python -m src.train` automatically downloads the dataset from OpenML (requires internet access) and generates the gitignored model artifact (`models/xgb_fraud_pipeline.joblib`) required before running `streamlit run app.py`.
