"""Schema tests for DATA-01, DATA-02, DATA-03."""
from sqlalchemy import inspect


def test_creators_table_exists(test_session):
    """DATA-01: creators table exists with all required columns."""
    inspector = inspect(test_session.bind)
    columns = {c["name"] for c in inspector.get_columns("creators")}
    required = {"id", "platform", "handle", "subscriber_count",
                "avg_engagement_rate", "posting_frequency_30d",
                "niche_category", "avg_product_price", "audience_age_18_34"}
    assert required.issubset(columns)


def test_campaigns_table_exists(test_session):
    """DATA-02: campaigns table exists with GMV proxy label column."""
    inspector = inspect(test_session.bind)
    columns = {c["name"] for c in inspector.get_columns("campaigns")}
    required = {"id", "creator_id", "campaign_start", "campaign_end",
                "gmv_proxy_usd", "source"}
    assert required.issubset(columns)


def test_feature_vectors_table_exists(test_session):
    """DATA-01/DATA-02: feature_vectors table exists with all feature columns."""
    inspector = inspect(test_session.bind)
    columns = {c["name"] for c in inspector.get_columns("feature_vectors")}
    required = {"id", "campaign_id", "log_subscriber_count",
                "engagement_rate_normalized", "posting_frequency_30d",
                "niche_encoded", "log_avg_product_price",
                "seasonality_index", "past_gmv_proxy", "log_gmv_proxy"}
    assert required.issubset(columns)


def test_creators_unique_constraint(test_session):
    """DATA-01: platform+handle is unique."""
    from src.db.models import Creator
    from sqlalchemy.exc import IntegrityError
    import pytest
    c1 = Creator(platform="youtube", handle="test_handle")
    c2 = Creator(platform="youtube", handle="test_handle")
    test_session.add(c1)
    test_session.commit()
    test_session.add(c2)
    with pytest.raises(IntegrityError):
        test_session.commit()


def test_campaign_creator_fk(test_session):
    """DATA-02: campaigns.creator_id references creators.id."""
    inspector = inspect(test_session.bind)
    fks = inspector.get_foreign_keys("campaigns")
    fk_columns = [fk["constrained_columns"] for fk in fks]
    assert ["creator_id"] in fk_columns


def test_alembic_versions_dir_exists():
    """DATA-03: Alembic versions directory contains at least one migration."""
    import os
    versions_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "alembic", "versions"
    )
    migration_files = [f for f in os.listdir(versions_dir) if f.endswith(".py") and f != "__pycache__"]
    assert len(migration_files) >= 1
