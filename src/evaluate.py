import json
import re
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from config import ASSETS_DIR, METRICS_PATH, MODEL_PATH, RANDOM_STATE
from data_loader import load_and_split
from train import exact_average_precision, exact_pr_curve

warnings.filterwarnings("ignore")


def _save(fig, path):
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


def _fix_xgb_shap_explainer(clf, background_sample):
    try:
        return shap.TreeExplainer(clf)
    except ValueError:
        booster = clf.get_booster()
        raw_cfg = booster.save_config()
        cleaned_cfg = re.sub(r'"base_score":"\[([^\]]+)\]"', r'"base_score":"\1"', raw_cfg)
        booster.load_config(cleaned_cfg)
        try:
            return shap.TreeExplainer(booster)
        except Exception:
            return shap.Explainer(lambda x: clf.predict_proba(x)[:, 1], background_sample[:100])


def main():
    _, X_test, _, y_test = load_and_split()
    y_true = np.asarray(y_test, dtype=int)
    pipeline = joblib.load(MODEL_PATH)

    with open(METRICS_PATH) as f:
        metrics = json.load(f)
    best_threshold = float(metrics["threshold_oof"])

    y_scores = np.asarray(pipeline.predict_proba(X_test)[:, 1], dtype=np.float64)
    y_pred = (y_scores >= best_threshold).astype(int)

    precisions, recalls, thresholds = exact_pr_curve(y_true, y_scores)
    best_idx = min(range(len(thresholds)), key=lambda i: abs(thresholds[i] - best_threshold))

    pr_auc = exact_average_precision(y_true, y_scores)
    roc_auc = float(roc_auc_score(y_true, y_scores))
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    print(f"\n[Honest Test Metrics] AP(PR-AUC)={pr_auc:.4f} | ROC-AUC={roc_auc:.4f} | P={precision:.4f} | R={recall:.4f} | F1={f1:.4f} | OOF_Thresh={best_threshold:.4f}")

    # 1. PR Curve
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(recalls, precisions, color="#2563eb", lw=2, label=f"Optuna XGBoost (Average Precision = {pr_auc:.4f})")
    ax.plot(recalls[best_idx], precisions[best_idx], marker="*", color="#dc2626", markersize=14, label=f"OOF-Selected Threshold = {best_threshold:.3f} (Test F1 = {f1:.3f})")
    ax.axhline(float(np.mean(y_true)), color="gray", linestyle="--", alpha=0.7, label=f"Baseline Fraud Rate ({np.mean(y_true):.4f})")
    ax.set_xlabel("Recall (Fraud Detection Rate)")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve — Held-Out Test Set")
    ax.legend(loc="lower left")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.05)
    _save(fig, str(ASSETS_DIR / "pr_curve.png"))

    # 2. Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Legitimate (0)", "Fraud (1)"])
    ax.set_yticklabels(["Legitimate (0)", "Fraud (1)"])
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(f"Confusion Matrix (OOF Threshold = {best_threshold:.3f})")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n({cm_norm[i, j]:.1%})", ha="center", va="center", color="white" if cm_norm[i, j] > 0.5 else "black", fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    _save(fig, str(ASSETS_DIR / "confusion_matrix.png"))

    # 3. SHAP Summary (all positives + random negatives up to 1,000 rows)
    print("  Computing SHAP values on positive-enriched 1,000-row sample ...")
    X_test_tx = pipeline.named_steps["feature_engineer"].transform(X_test)
    rng = np.random.default_rng(RANDOM_STATE)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = rng.choice(np.where(y_true == 0)[0], size=min(1000 - len(pos_idx), np.sum(y_true == 0)), replace=False)
    sample = X_test_tx.iloc[np.concatenate([pos_idx, neg_idx])]

    clf = pipeline.named_steps["classifier"]
    explainer = _fix_xgb_shap_explainer(clf, sample)
    shap_out = explainer(sample) if not isinstance(explainer, shap.TreeExplainer) else explainer.shap_values(sample)
    shap_vals = shap_out.values if hasattr(shap_out, "values") else (shap_out[1] if isinstance(shap_out, list) else shap_out)

    plt.figure(figsize=(10, 7))
    shap.summary_plot(shap_vals, sample, show=False, max_display=15)
    plt.title("SHAP Feature Attribution — Top 15 Fraud Drivers")
    _save(plt.gcf(), str(ASSETS_DIR / "shap_summary.png"))

    metrics["test"] = {
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "best_threshold": best_threshold,
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    print("[Save] Updated metrics.json")


if __name__ == "__main__":
    main()
