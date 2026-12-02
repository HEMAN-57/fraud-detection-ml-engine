"""Leakage-free feature engineering for fraud detection.

Implements ``TransactionFeatureEngineer`` — a scikit-learn
``BaseEstimator`` / ``TransformerMixin`` that:

* fits statistics strictly on the training fold (no data leakage)
* applies cyclical time encoding, log-transforms ``Amount``,
  computes an ``Amount`` z-score, and Robust-scales the numeric block
* returns a clean ``pd.DataFrame`` with ``get_feature_names_out()`` support
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import RobustScaler


class TransactionFeatureEngineer(BaseEstimator, TransformerMixin):
    """Leak-free feature engineering for credit card fraud detection.

    Steps performed in ``fit`` (training data only):
        1. Compute ``amount_mean_`` and ``amount_std_`` on ``X["Amount"]``.
        2. Fit a :class:`~sklearn.preprocessing.RobustScaler` on the block
           ``["log_amount", "amount_zscore"] + [f"V{i}" for i in range(1, 29)]``.

    Steps performed in ``transform``:
        1. Cyclical time encoding: ``hour_sin``, ``hour_cos`` from
           ``Time % 86400``.
        2. ``log_amount = np.log1p(np.maximum(Amount, 0))``.
        3. ``amount_zscore = (Amount - amount_mean_) / amount_std_``.
        4. Robust-scale the numeric block and return a clean ``pd.DataFrame``.
    """

    def __init__(self):
        self.amount_mean_ = None
        self.amount_std_ = None
        self.scaler_ = None
        self.feature_names_out_ = None

    # ------------------------------------------------------------------
    # fit
    # ------------------------------------------------------------------
    def fit(self, X: pd.DataFrame, y=None) -> "TransactionFeatureEngineer":
        """Compute training-only statistics and fit the RobustScaler."""
        X = pd.DataFrame(X)
        amount_col = X["Amount"].astype(float)

        # Amount statistics — computed on training data ONLY
        self.amount_mean_ = float(amount_col.mean())
        self.amount_std_ = float(amount_col.std())
        if self.amount_std_ == 0:
            self.amount_std_ = 1.0

        # Build the numeric block for RobustScaler fitting
        v_cols = [f"V{i}" for i in range(1, 29)]
        log_amount = np.log1p(np.maximum(amount_col, 0))
        amount_zscore = (amount_col - self.amount_mean_) / self.amount_std_

        numeric_block = pd.DataFrame(
            {
                "log_amount": log_amount,
                "amount_zscore": amount_zscore,
            }
        )
        for v in v_cols:
            numeric_block[v] = X[v].astype(float)

        self.scaler_ = RobustScaler()
        self.scaler_.fit(numeric_block)

        # Store output feature names in deterministic order
        self.feature_names_out_ = [
            "hour_sin",
            "hour_cos",
            "log_amount",
            "amount_zscore",
        ] + v_cols

        return self

    # ------------------------------------------------------------------
    # transform
    # ------------------------------------------------------------------
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply leakage-free feature engineering and return a DataFrame."""
        if self.amount_mean_ is None:
            raise RuntimeError(
                "TransactionFeatureEngineer must be fit before transform."
            )

        X = pd.DataFrame(X)

        # --- Cyclical time encoding (hour of day) -----------------------
        seconds_in_day = 86400
        hour_of_day = (X["Time"].astype(float) % seconds_in_day) / 3600.0
        hour_sin = np.sin(2 * np.pi * hour_of_day / 24.0)
        hour_cos = np.cos(2 * np.pi * hour_of_day / 24.0)

        # --- Amount transforms ------------------------------------------
        amount_col = X["Amount"].astype(float)
        log_amount = np.log1p(np.maximum(amount_col, 0))
        amount_zscore = (amount_col - self.amount_mean_) / self.amount_std_

        # --- Numeric block for scaling ----------------------------------
        v_cols = [f"V{i}" for i in range(1, 29)]
        numeric_block = pd.DataFrame(
            {
                "log_amount": log_amount,
                "amount_zscore": amount_zscore,
            },
            index=X.index,
        )
        for v in v_cols:
            numeric_block[v] = X[v].astype(float)

        scaled = self.scaler_.transform(numeric_block)
        scaled_df = pd.DataFrame(scaled, index=numeric_block.index, columns=numeric_block.columns)

        # --- Assemble final output --------------------------------------
        out = pd.DataFrame(
            {
                "hour_sin": hour_sin.values,
                "hour_cos": hour_cos.values,
                "log_amount": scaled_df["log_amount"].values,
                "amount_zscore": scaled_df["amount_zscore"].values,
            },
            index=X.index,
        )
        for v in v_cols:
            out[v] = scaled_df[v].values

        out = out[self.feature_names_out_]
        return out

    # ------------------------------------------------------------------
    # scikit-learn transformer API
    # ------------------------------------------------------------------
    def get_feature_names_out(self, input_features=None):
        """Return output feature names for scikit-learn compatibility."""
        return list(self.feature_names_out_)

    def fit_transform(self, X, y=None):
        """Convenience: fit then transform."""
        return self.fit(X, y).transform(X)