"""initial_schema_creators_campaigns_features

Revision ID: bf22fbbd9b5b
Revises:
Create Date: 2026-03-17 18:20:08.650194

Creates:
  creators        — creator profile data (DATA-01)
  campaigns       — campaign history with GMV proxy label (DATA-02)
  feature_vectors — engineered feature vectors (DATA-01/DATA-02)
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op


# revision identifiers, used by Alembic.
revision: str = 'bf22fbbd9b5b'
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Create all tables: creators, campaigns, feature_vectors."""
    op.create_table(
        "creators",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("platform", sa.String(length=20), nullable=False),
        sa.Column("handle", sa.String(length=255), nullable=False),
        sa.Column("display_name", sa.String(length=255), nullable=True),
        sa.Column("subscriber_count", sa.BigInteger(), nullable=True),
        sa.Column("avg_engagement_rate", sa.Numeric(precision=6, scale=4), nullable=True),
        sa.Column("posting_frequency_30d", sa.Integer(), nullable=True),
        sa.Column("niche_category", sa.String(length=50), nullable=True),
        sa.Column("avg_product_price", sa.Numeric(precision=10, scale=2), nullable=True),
        sa.Column("audience_age_18_34", sa.Numeric(precision=5, scale=2), nullable=True),
        sa.Column(
            "fetched_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=True,
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("platform", "handle"),
    )

    op.create_table(
        "campaigns",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("creator_id", sa.Integer(), nullable=True),
        sa.Column("campaign_start", sa.Date(), nullable=True),
        sa.Column("campaign_end", sa.Date(), nullable=True),
        sa.Column("product_category", sa.String(length=100), nullable=True),
        sa.Column("avg_product_price", sa.Numeric(precision=10, scale=2), nullable=True),
        sa.Column("gmv_proxy_usd", sa.Numeric(precision=14, scale=2), nullable=True),
        sa.Column("source", sa.String(length=50), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=True,
        ),
        sa.ForeignKeyConstraint(["creator_id"], ["creators.id"]),
        sa.PrimaryKeyConstraint("id"),
    )

    op.create_table(
        "feature_vectors",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("campaign_id", sa.Integer(), nullable=True),
        sa.Column("log_subscriber_count", sa.Numeric(precision=10, scale=4), nullable=True),
        sa.Column("engagement_rate_normalized", sa.Numeric(precision=6, scale=4), nullable=True),
        sa.Column("posting_frequency_30d", sa.Integer(), nullable=True),
        sa.Column("niche_encoded", sa.Integer(), nullable=True),
        sa.Column("log_avg_product_price", sa.Numeric(precision=10, scale=4), nullable=True),
        sa.Column("seasonality_index", sa.Numeric(precision=6, scale=4), nullable=True),
        sa.Column("past_gmv_proxy", sa.Numeric(precision=10, scale=4), nullable=True),
        sa.Column("log_gmv_proxy", sa.Numeric(precision=10, scale=4), nullable=True),
        sa.Column(
            "engineered_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=True,
        ),
        sa.ForeignKeyConstraint(["campaign_id"], ["campaigns.id"]),
        sa.PrimaryKeyConstraint("id"),
    )


def downgrade() -> None:
    """Drop all tables in reverse dependency order."""
    op.drop_table("feature_vectors")
    op.drop_table("campaigns")
    op.drop_table("creators")
