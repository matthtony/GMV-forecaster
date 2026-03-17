"""
Training data loader for the GMV Forecaster.

Loads feature vectors joined with campaign start dates from PostgreSQL,
ordered chronologically so temporal_split() can rely on monotonic ordering.
"""
import pandas as pd
from sqlalchemy import text

from src.db.session import engine


def load_feature_vectors() -> pd.DataFrame:
    """
    Load all feature vectors joined with campaign start dates from PostgreSQL.

    Returns a DataFrame ordered by campaign_start (ascending), with columns:
      - 7 feature columns (matching FEATURE_COLS in split.py)
      - log_gmv_proxy (training target)
      - campaign_start (date column, used by temporal_split)
      - id, campaign_id, engineered_at (passthrough metadata)

    The ORDER BY guarantees temporal_split can safely assert monotonic ordering.
    """
    query = """
        SELECT fv.*, c.campaign_start
        FROM feature_vectors fv
        JOIN campaigns c ON fv.campaign_id = c.id
        ORDER BY c.campaign_start
    """
    return pd.read_sql(text(query), engine)
