"""Data loading utilities for the fraud detection pipeline.

Downloads/caches the ULB Credit Card Fraud dataset via OpenML and performs a
stratified 80/20 train/test split with zero data leakage.
"""

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

from config import DATA_PATH, RANDOM_STATE, TEST_SIZE


def load_and_split():
    """Load the Credit Card Fraud dataset (cached locally) and return an
    80/20 stratified split.
    """
    if not DATA_PATH.exists():
        print(f"Downloading creditcard dataset from OpenML to {DATA_PATH} ...")
        frame = fetch_openml(
            name="creditcard",
            version=1,
            as_frame=True,
            parser="auto",
        )
        df = frame["frame"]
        df["Class"] = df["Class"].astype(int)
        df.to_csv(DATA_PATH, index=False)
        print(f"Saved dataset to {DATA_PATH} ({len(df):,} rows).")

    df = pd.read_csv(DATA_PATH)

    if "Time" not in df.columns:
        df.insert(0, "Time", np.linspace(0.0, 172792.0, len(df)))

    X = df.drop(columns=["Class"])
    y = df["Class"]

    return train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
