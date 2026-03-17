"""
SQLAlchemy ORM table definitions for the GMV forecaster.

Tables:
  creators       — creator profile data (static Kaggle + live YouTube)
  campaigns      — campaign history with constructed GMV proxy label
  feature_vectors — engineered features derived from creators + campaigns
"""
from sqlalchemy import (
    Column, Integer, BigInteger, Numeric, String, Date,
    DateTime, ForeignKey, UniqueConstraint, func
)
from src.db.session import Base


class Creator(Base):
    __tablename__ = "creators"

    id = Column(Integer, primary_key=True)
    platform = Column(String(20), nullable=False)          # 'youtube' | 'kaggle_static'
    handle = Column(String(255), nullable=False)
    display_name = Column(String(255))
    subscriber_count = Column(BigInteger)
    avg_engagement_rate = Column(Numeric(6, 4))
    posting_frequency_30d = Column(Integer)
    niche_category = Column(String(50))                    # controlled vocabulary only
    avg_product_price = Column(Numeric(10, 2))
    audience_age_18_34 = Column(Numeric(5, 2))
    fetched_at = Column(DateTime(timezone=True), server_default=func.now())

    __table_args__ = (UniqueConstraint("platform", "handle"),)


class Campaign(Base):
    __tablename__ = "campaigns"

    id = Column(Integer, primary_key=True)
    creator_id = Column(Integer, ForeignKey("creators.id"))
    campaign_start = Column(Date)
    campaign_end = Column(Date)
    product_category = Column(String(100))
    avg_product_price = Column(Numeric(10, 2))
    gmv_proxy_usd = Column(Numeric(14, 2))                 # constructed label
    source = Column(String(50))                            # e.g. 'kaggle_roi_v1'
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class FeatureVector(Base):
    __tablename__ = "feature_vectors"

    id = Column(Integer, primary_key=True)
    campaign_id = Column(Integer, ForeignKey("campaigns.id"))
    log_subscriber_count = Column(Numeric(10, 4))
    engagement_rate_normalized = Column(Numeric(6, 4))
    posting_frequency_30d = Column(Integer)
    niche_encoded = Column(Integer)
    log_avg_product_price = Column(Numeric(10, 4))
    seasonality_index = Column(Numeric(6, 4))
    past_gmv_proxy = Column(Numeric(10, 4))
    log_gmv_proxy = Column(Numeric(10, 4))                 # training target
    engineered_at = Column(DateTime(timezone=True), server_default=func.now())
