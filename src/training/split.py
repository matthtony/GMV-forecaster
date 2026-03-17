"""
Temporal train/test split for the GMV Forecaster training pipeline.

Ensures all training rows have campaign_start earlier than all test rows,
which is required for honest time-series evaluation (no data leakage).
"""
from typing import Any

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Feature column definitions — SINGLE SOURCE OF TRUTH for column order.
# Both XGBoost and LightGBM training tasks import from here.
# Must match engineer_features() output keys in src/features/engineer.py.
# ---------------------------------------------------------------------------

FEATURE_COLS = [
    "log_subscriber_count",
    "engagement_rate_normalized",
    "posting_frequency_30d",
    "niche_encoded",
    "log_avg_product_price",
    "seasonality_index",
    "past_gmv_proxy",
]

TARGET_COL = "log_gmv_proxy"


def temporal_split(
    df: pd.DataFrame,
    test_fraction: float = 0.2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Any]:
    """
    Split a chronologically-ordered DataFrame into train and test sets.

    The loader guarantees ORDER BY campaign_start, but we assert here to
    catch any caller that bypasses the loader.

    Args:
        df: DataFrame with FEATURE_COLS, TARGET_COL, and campaign_start columns,
            sorted ascending by campaign_start.
        test_fraction: Fraction of rows to hold out as the test set (latest rows).

    Returns:
        Tuple of (X_train, y_train, X_test, y_test, cutoff_date) where:
          X_train, X_test — float64 arrays of shape (n, 7)
          y_train, y_test — float64 arrays of shape (n,)
          cutoff_date     — the campaign_start value at the split boundary
    """
    assert df["campaign_start"].is_monotonic_increasing, (
        "DataFrame must be sorted ascending by campaign_start. "
        "Use load_feature_vectors() which guarantees ORDER BY campaign_start."
    )

    cutoff_idx = int(len(df) * (1 - test_fraction))
    cutoff_date = df.iloc[cutoff_idx]["campaign_start"]

    X = df[FEATURE_COLS].values.astype(np.float64)
    y = df[TARGET_COL].values.astype(np.float64)

    X_train = X[:cutoff_idx]
    y_train = y[:cutoff_idx]
    X_test = X[cutoff_idx:]
    y_test = y[cutoff_idx:]

    return X_train, y_train, X_test, y_test, cutoff_date
