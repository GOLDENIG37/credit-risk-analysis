"""
preprocessing.py
----------------
Reusable preprocessing utilities for the loan default dataset.
Import these in notebooks or downstream scripts to keep things consistent.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


# Columns we drop before modeling — identifiers with no predictive value
DROP_COLS = ['LoanID', 'City']

# Target column
TARGET = 'Default'


def load_raw(path: str) -> pd.DataFrame:
    """Load the raw CSV and do a quick sanity check."""
    df = pd.read_csv(path)
    print(f"Loaded {df.shape[0]:,} rows, {df.shape[1]} columns")
    return df


def quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """Return a summary of missing values and data types."""
    report = pd.DataFrame({
        'missing_count': df.isnull().sum(),
        'missing_pct': (df.isnull().sum() / len(df) * 100).round(2),
        'dtype': df.dtypes,
        'unique_values': df.nunique()
    })
    return report


def encode_features(df: pd.DataFrame, drop_cols: list = None) -> pd.DataFrame:
    """
    Drop identifier columns and one-hot encode categoricals.
    Returns the fully encoded feature matrix (no target column).
    """
    drop = drop_cols or DROP_COLS
    X = df.drop(columns=[TARGET] + [c for c in drop if c in df.columns], errors='ignore')
    X = pd.get_dummies(X, drop_first=True)
    return X


def split_data(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, random_state: int = 42):
    """Stratified train/test split."""
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


def save_processed(df: pd.DataFrame, path: str) -> None:
    """Persist the processed dataframe to disk."""
    df.to_csv(path, index=False)
    print(f"Saved processed data → {path}")


def outlier_report(df, cols=None, threshold=3.0):
    """Flag rows where any numeric column exceeds `threshold` standard deviations."""
    if cols is None:
        cols = df.select_dtypes(include='number').columns
    z = ((df[cols] - df[cols].mean()) / df[cols].std()).abs()
    return (z > threshold).any(axis=1).sum()
