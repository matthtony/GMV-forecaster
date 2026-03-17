"""
Kaggle CSV ingestion for the GMV Forecaster.

DATA-04: Load static Kaggle influencer ROI datasets into creators and campaigns
PostgreSQL tables.

Dataset: tfisthis/influencer-marketing-roi-dataset
Columns: campaign_id, platform, influencer_category, campaign_type,
         start_date, end_date, engagements, estimated_reach,
         product_sales, campaign_duration_days

NOTE: This dataset does not contain subscriber/follower counts (Pitfall 5).
subscriber_count is stored as None and must be enriched from a second dataset.
"""
import pandas as pd
import numpy as np

from src.db.models import Creator, Campaign
from src.db.session import SessionLocal
from src.features.engineer import NICHE_TAXONOMY
from src.ingestion.label_builder import build_gmv_proxy, CATEGORY_PRICE_DEFAULTS


# ---------------------------------------------------------------------------
# Niche mapping: Kaggle category strings -> controlled NICHE_TAXONOMY values
# All values in the target NICHE_TAXONOMY must be present as keys.
# Unmapped strings fall back to "other".
# ---------------------------------------------------------------------------
NICHE_MAP = {
    "fashion": "fashion",
    "style": "fashion",
    "beauty": "beauty",
    "makeup": "beauty",
    "skincare": "beauty",
    "fitness": "fitness",
    "health": "fitness",
    "wellness": "fitness",
    "gaming": "gaming",
    "games": "gaming",
    "tech": "tech",
    "technology": "tech",
    "finance": "finance",
    "business": "finance",
    "food": "food",
    "cooking": "food",
    "travel": "travel",
    "parenting": "parenting",
    "family": "parenting",
    "lifestyle": "lifestyle",
    "entertainment": "entertainment",
    "comedy": "entertainment",
    "music": "entertainment",
    "education": "education",
    "sports": "sports",
    "home": "home",
    "diy": "home",
}


def normalize_niche(raw: str) -> str:
    """Map a raw Kaggle category string to NICHE_TAXONOMY.

    Lowercases, strips whitespace, and maps through NICHE_MAP.
    Returns "other" for any string not present in the map.

    Args:
        raw: Raw category string from the Kaggle CSV.

    Returns:
        str: Normalized niche value from NICHE_TAXONOMY.
    """
    if raw is None:
        return "other"
    normalized = raw.lower().strip()
    return NICHE_MAP.get(normalized, "other")


def load_roi_dataset(csv_path: str, session=None) -> int:
    """Load Kaggle influencer ROI dataset CSV into creators and campaigns tables.

    Creates one Creator and one Campaign row per CSV row. The Creator is a
    synthetic record with platform='kaggle_static' — no real creator identity
    is available in this dataset.

    Args:
        csv_path: Path to the Kaggle ROI CSV file.
        session: Optional SQLAlchemy session (for testing with in-memory SQLite).
            If None, creates a new session from SessionLocal.

    Returns:
        int: Number of campaigns inserted.
    """
    df = pd.read_csv(csv_path)

    # Parse date columns if present
    for date_col in ("start_date", "end_date"):
        if date_col in df.columns:
            df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    # Manage session lifecycle
    owns_session = session is None
    if owns_session:
        session = SessionLocal()

    try:
        count = 0
        for _, row in df.iterrows():
            # Normalize niche
            raw_category = str(row.get("influencer_category", "")) if pd.notna(row.get("influencer_category", "")) else ""
            niche = normalize_niche(raw_category)

            # Engagement rate: engagements / estimated_reach if both present
            avg_engagement_rate = None
            if "engagements" in df.columns and "estimated_reach" in df.columns:
                engagements = row.get("engagements")
                reach = row.get("estimated_reach")
                if (
                    pd.notna(engagements)
                    and pd.notna(reach)
                    and float(reach) > 0
                ):
                    avg_engagement_rate = float(engagements) / float(reach)

            # Campaign ID for synthetic handle
            campaign_id = row.get("campaign_id", count + 1)

            # Create synthetic Creator per campaign row
            # (Pitfall 5: no subscriber count in ROI dataset)
            creator = Creator(
                platform="kaggle_static",
                handle=f"kaggle_{campaign_id}",
                display_name=None,
                subscriber_count=None,
                avg_engagement_rate=avg_engagement_rate,
                posting_frequency_30d=None,
                niche_category=niche,
                avg_product_price=CATEGORY_PRICE_DEFAULTS.get(niche, 50.0),
                audience_age_18_34=None,
            )
            session.add(creator)
            session.flush()  # Assigns creator.id

            # Parse campaign dates
            campaign_start = None
            campaign_end = None
            if "start_date" in df.columns and pd.notna(row.get("start_date")):
                campaign_start = row["start_date"].date() if hasattr(row["start_date"], "date") else None
            if "end_date" in df.columns and pd.notna(row.get("end_date")):
                campaign_end = row["end_date"].date() if hasattr(row["end_date"], "date") else None

            # Construct GMV proxy label
            product_sales = float(row.get("product_sales", 0) or 0)
            gmv_proxy = build_gmv_proxy(product_sales, niche)

            campaign = Campaign(
                creator_id=creator.id,
                campaign_start=campaign_start,
                campaign_end=campaign_end,
                product_category=raw_category,
                avg_product_price=CATEGORY_PRICE_DEFAULTS.get(niche, 50.0),
                gmv_proxy_usd=gmv_proxy,
                source="kaggle_roi_v1",
            )
            session.add(campaign)
            count += 1

        session.commit()
        return count

    except Exception:
        session.rollback()
        raise
    finally:
        if owns_session:
            session.close()
