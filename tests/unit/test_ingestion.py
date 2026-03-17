"""Tests for DATA-04: static dataset ingestion."""
import os
import tempfile
import pandas as pd
import pytest


def test_normalize_niche():
    from src.ingestion.kaggle_loader import normalize_niche
    assert normalize_niche("Fashion") == "fashion"
    assert normalize_niche("GAMING") == "gaming"
    assert normalize_niche("makeup") == "beauty"
    assert normalize_niche("blockchain") == "other"


def test_static_load_creates_rows(test_session):
    """DATA-04: Ingestion populates creators and campaigns."""
    from src.ingestion.kaggle_loader import load_roi_dataset
    from src.db.models import Creator, Campaign
    from sqlalchemy import select

    # Create a minimal test CSV
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        f.write("campaign_id,platform,influencer_category,campaign_type,start_date,end_date,engagements,estimated_reach,product_sales,campaign_duration_days\n")
        f.write("1,youtube,Fashion,sponsored,2024-01-01,2024-01-15,5000,100000,200,14\n")
        f.write("2,instagram,Gaming,affiliate,2024-02-01,2024-02-28,8000,200000,150,27\n")
        csv_path = f.name

    try:
        count = load_roi_dataset(csv_path, session=test_session)
        assert count == 2

        creators = test_session.execute(select(Creator)).scalars().all()
        assert len(creators) == 2
        assert creators[0].niche_category in ("fashion", "gaming")

        campaigns = test_session.execute(select(Campaign)).scalars().all()
        assert len(campaigns) == 2
        assert all(c.gmv_proxy_usd > 0 for c in campaigns)
        assert all(c.source == "kaggle_roi_v1" for c in campaigns)
    finally:
        os.unlink(csv_path)


def test_engagement_rate_computed(test_session):
    """DATA-04: Engagement rate derived from engagements/estimated_reach."""
    from src.ingestion.kaggle_loader import load_roi_dataset
    from src.db.models import Creator
    from sqlalchemy import select
    import tempfile, os

    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        f.write("campaign_id,platform,influencer_category,campaign_type,start_date,end_date,engagements,estimated_reach,product_sales,campaign_duration_days\n")
        f.write("1,youtube,Tech,sponsored,2024-01-01,2024-01-15,5000,100000,100,14\n")
        csv_path = f.name

    try:
        load_roi_dataset(csv_path, session=test_session)
        creator = test_session.execute(select(Creator)).scalar_one()
        assert float(creator.avg_engagement_rate) == pytest.approx(0.05, rel=1e-2)  # 5000/100000
    finally:
        os.unlink(csv_path)
