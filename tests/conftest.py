"""Shared pytest fixtures for unit tests."""
import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.db.session import Base
from src.db.models import Creator, Campaign, FeatureVector  # noqa: F401 — registers ORM classes


@pytest.fixture
def test_engine():
    """SQLite in-memory engine for unit tests."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    yield engine
    Base.metadata.drop_all(engine)
    engine.dispose()


@pytest.fixture
def test_session(test_engine):
    """Session bound to in-memory SQLite database."""
    Session = sessionmaker(bind=test_engine)
    session = Session()
    yield session
    session.rollback()
    session.close()


@pytest.fixture
def synthetic_feature_df():
    """50-row synthetic DataFrame mimicking feature_vectors JOIN campaigns."""
    np.random.seed(42)
    n = 50
    dates = pd.date_range("2023-01-01", periods=n, freq="W")
    df = pd.DataFrame({
        "log_subscriber_count": np.random.uniform(5, 15, n),
        "engagement_rate_normalized": np.random.uniform(0.5, 2.0, n),
        "posting_frequency_30d": np.random.randint(1, 30, n),
        "niche_encoded": np.random.randint(0, 15, n),
        "log_avg_product_price": np.random.uniform(1, 5, n),
        "seasonality_index": np.sin(2 * np.pi * np.arange(n) / 12),
        "past_gmv_proxy": np.random.uniform(0, 10, n),
        "log_gmv_proxy": np.random.uniform(3, 10, n),
        "campaign_start": dates,
    })
    return df
