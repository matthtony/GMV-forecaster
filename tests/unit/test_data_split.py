"""
Unit tests for src/training/split.py — temporal train/test split.

Covers MODEL-05: temporal split preserves date ordering (no future data leaks
into training set) and shapes are correct.
"""
import numpy as np
import pandas as pd
import pytest

from src.training.split import temporal_split, FEATURE_COLS, TARGET_COL


def test_temporal_split_ordering(synthetic_feature_df):
    """All training campaign_start dates must be earlier than all test dates."""
    df = synthetic_feature_df
    X_train, y_train, X_test, y_test, cutoff_date = temporal_split(df, test_fraction=0.4)

    n = len(df)
    cutoff_idx = int(n * (1 - 0.4))

    train_dates = df["campaign_start"].iloc[:cutoff_idx]
    test_dates = df["campaign_start"].iloc[cutoff_idx:]

    assert train_dates.max() <= test_dates.min(), (
        f"Data leakage: max train date {train_dates.max()} > min test date {test_dates.min()}"
    )


def test_temporal_split_shapes(synthetic_feature_df):
    """X arrays have 7 features and y lengths sum to total rows."""
    df = synthetic_feature_df
    X_train, y_train, X_test, y_test, cutoff_date = temporal_split(df, test_fraction=0.2)

    assert X_train.shape[1] == 7, f"Expected 7 features, got {X_train.shape[1]}"
    assert X_test.shape[1] == 7, f"Expected 7 features, got {X_test.shape[1]}"
    assert len(y_train) + len(y_test) == len(df), (
        f"y_train ({len(y_train)}) + y_test ({len(y_test)}) != total ({len(df)})"
    )


def test_temporal_split_returns_float64(synthetic_feature_df):
    """Arrays must be float64 for XGBoost and LightGBM compatibility."""
    df = synthetic_feature_df
    X_train, y_train, X_test, y_test, cutoff_date = temporal_split(df, test_fraction=0.2)

    assert X_train.dtype == np.float64, f"Expected float64, got {X_train.dtype}"
    assert X_test.dtype == np.float64, f"Expected float64, got {X_test.dtype}"
    assert y_train.dtype == np.float64, f"Expected float64, got {y_train.dtype}"
    assert y_test.dtype == np.float64, f"Expected float64, got {y_test.dtype}"
