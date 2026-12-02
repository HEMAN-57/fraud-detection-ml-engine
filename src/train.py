import json
import warnings

import joblib
import lightgbm as lgbm
import numpy as np
import optuna
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from config import CV_FOLDS, METRICS_PATH, MODEL_PATH, RANDOM_STATE
from data_loader import load_and_split
from features import TransactionFeatureEngineer

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)


def exact_average_precision(y_true, y_scores) -> float:
    """Exact rank-based Average Precision computed via pure-Python descending score sort."""
    pairs = sorted(zip(map(float, y_scores), map(int, y_true)), key=lambda x: x[0], reverse=True)
    total_pos = sum(label for _, label in pairs)
    if total_pos == 0:
        return 0.0
    tp = 0
    ap_sum = 0.0
    for rank, (_, label) in enumerate(pairs, start=1):
        if label == 1:
            tp += 1
            ap_sum += tp / rank
    return float(ap_sum / total_pos)


def exact_pr_curve(y_true, y_scores):
    """Exact Precision-Recall curve sorted by descending score (pure Python lists)."""
    pairs = sorted(zip(map(float, y_scores), map(int, y_true)), key=lambda x: x[0], reverse=True)
    total_pos = max(sum(label for _, label in pairs), 1)
    precisions, recalls, thresholds = [], [], []
    tp = 0
    for idx, (score, label) in enumerate(pairs, start=1):
        if label == 1:
            tp += 1
        precisions.append(tp / idx)
        recalls.append(tp / total_pos)
        thresholds.append(score)
    return precisions, recalls, thresholds


def _make_logreg():
    return LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)


def _make_rf():
    return RandomForestClassifier(
        n_estimators=100, max_depth=10, random_state=RANDOM_STATE, n_jobs=-1
    )


def _make_lgbm():
    return lgbm.LGBMClassifier(
        n_estimators=200, learning_rate=0.05, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1
    )


def _make_xgb(params=None):
    defaults = {
        "n_estimators": 200,
        "max_depth": 5,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "scale_pos_weight": 5,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
        "eval_metric": "aucpr",
    }
    if params:
        defaults.update(params)
    return XGBClassifier(**defaults)


def _build_pipeline(clf):
    return ImbPipeline(
        steps=[
            ("feature_engineer", TransactionFeatureEngineer()),
            ("smote", SMOTE(sampling_strategy=0.1, random_state=RANDOM_STATE)),
            ("classifier", clf),
        ]
    )


def _benchmark_cv(make_clf_fn, X_train, y_train):
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    pr_scores, f1_scores = [], []
    y_arr = np.asarray(y_train, dtype=int)

    for train_idx, val_idx in cv.split(X_train, y_arr):
        pipe = _build_pipeline(make_clf_fn())
        pipe.fit(X_train.iloc[train_idx], y_arr[train_idx])
        probs = pipe.predict_proba(X_train.iloc[val_idx])[:, 1]
        preds = (probs >= 0.5).astype(int)
        pr_scores.append(exact_average_precision(y_arr[val_idx], probs))
        f1_scores.append(f1_score(y_arr[val_idx], preds, zero_division=0))

    return {
        "pr_auc_mean": float(np.mean(pr_scores)),
        "pr_auc_std": float(np.std(pr_scores)),
        "f1_mean": float(np.mean(f1_scores)),
        "f1_std": float(np.std(f1_scores)),
    }


def _make_optuna_objective(X_train, y_train):
    y_arr = np.asarray(y_train, dtype=int)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    def objective(trial):
        params = {
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 100, 350),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 15.0),
        }
        pr_scores = []
        for train_idx, val_idx in cv.split(X_train, y_arr):
            pipe = _build_pipeline(_make_xgb(params))
            pipe.fit(X_train.iloc[train_idx], y_arr[train_idx])
            probs = pipe.predict_proba(X_train.iloc[val_idx])[:, 1]
            pr_scores.append(exact_average_precision(y_arr[val_idx], probs))
        return float(np.mean(pr_scores))

    return objective


def main():
    X_train, _, y_train, _ = load_and_split()
    y_arr = np.asarray(y_train, dtype=int)
    print(f"[Data] Train: {len(y_arr):,} | Fraud rate: {np.mean(y_arr):.4%}")

    models = {
        "LogisticRegression": _make_logreg,
        "RandomForest": _make_rf,
        "LGBM": _make_lgbm,
        "XGBoost": _make_xgb,
    }
    bench_results = {}
    for name, fn in models.items():
        print(f"  -> {name} ...", end=" ", flush=True)
        res = _benchmark_cv(fn, X_train, y_arr)
        bench_results[name] = res
        print(f"AP(PR-AUC)={res['pr_auc_mean']:.4f} (+/- {res['pr_auc_std']:.4f})  F1={res['f1_mean']:.4f}")

    print("\n[Optuna] Running 15 trials (3-fold CV) ...")
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(_make_optuna_objective(X_train, y_arr), n_trials=15)
    print(f"[Optuna] Best 3-Fold CV AP(PR-AUC) = {study.best_value:.4f}")

    print("[Thresh] Computing out-of-fold threshold strictly on TRAIN set ...")
    oof_probs = np.zeros(len(y_arr), dtype=np.float64)
    cv_outer = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    for tr_idx, va_idx in cv_outer.split(X_train, y_arr):
        p = _build_pipeline(_make_xgb(study.best_params))
        p.fit(X_train.iloc[tr_idx], y_arr[tr_idx])
        oof_probs[va_idx] = p.predict_proba(X_train.iloc[va_idx])[:, 1]

    oof_p, oof_r, oof_thr = exact_pr_curve(y_arr, oof_probs)
    best_f1_val, threshold_oof = -1.0, 0.5
    for p_val, r_val, t_val in zip(oof_p, oof_r, oof_thr):
        if 0.05 <= t_val <= 0.99 and (p_val + r_val) > 0:
            f1_val = 2.0 * p_val * r_val / (p_val + r_val)
            if f1_val > best_f1_val:
                best_f1_val = f1_val
                threshold_oof = float(t_val)
    print(f"[Thresh] Selected OOF threshold = {threshold_oof:.4f}")

    final_pipeline = _build_pipeline(_make_xgb(study.best_params))
    final_pipeline.fit(X_train, y_arr)
    joblib.dump(final_pipeline, MODEL_PATH)

    payload = {
        "benchmarks": bench_results,
        "optuna": {"best_params": study.best_params, "best_pr_auc_cv": float(study.best_value)},
        "threshold_oof": threshold_oof,
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(payload, f, indent=2)
    print("[Save] Model & metrics saved.")


if __name__ == "__main__":
    main()
