"""
Feature vector rebuild script for the GMV Forecaster.

Recomputes all feature vectors from the raw creators and campaigns tables
without re-ingesting CSVs. This is a safe re-run operation: feature_vectors
is a derived artifact that can always be regenerated from the raw tables.

Usage:
    python scripts/rebuild_features.py

Side effects:
    - Overwrites the feature_vectors table (if_exists="replace")
    - Saves artifacts/niche_medians.json (niche engagement medians from training set)
"""
import sys
import os

# Ensure src/ is importable when running as a script
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import numpy as np
import pandas as pd

from src.db.session import engine
from src.features.engineer import engineer_features


def rebuild() -> int:
    """Rebuild feature_vectors table from raw creators and campaigns tables.

    Steps:
    1. Load creators and campaigns from PostgreSQL.
    2. Merge on creator_id.
    3. Compute niche_engagement_medians from training data.
    4. Save medians to artifacts/niche_medians.json (serving-time artifact).
    5. Call engineer_features() per row — no duplicated feature logic.
    6. Write results to feature_vectors table (replace existing data).

    Returns:
        int: Number of feature vector rows written.
    """
    creators = pd.read_sql("SELECT * FROM creators", engine)
    campaigns = pd.read_sql("SELECT * FROM campaigns", engine)

    if creators.empty or campaigns.empty:
        print("No data in creators or campaigns tables. Run ingestion first.")
        return 0

    # Merge campaigns with their creator profiles
    merged = campaigns.merge(
        creators,
        left_on="creator_id",
        right_on="id",
        suffixes=("_c", "_cr"),
    )

    # Compute niche engagement medians from training set
    # These are saved to disk for serving-time normalization (avoids recomputation per request)
    niche_medians = (
        merged.groupby("niche_category")["avg_engagement_rate"]
        .median()
        .fillna(0.0)
        .to_dict()
    )
    # Convert any non-serializable types (e.g., Decimal) to float
    niche_medians = {k: float(v) if v is not None else 0.0 for k, v in niche_medians.items()}

    artifacts_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "artifacts",
    )
    os.makedirs(artifacts_dir, exist_ok=True)
    medians_path = os.path.join(artifacts_dir, "niche_medians.json")
    with open(medians_path, "w") as f:
        json.dump(niche_medians, f, indent=2)
    print(f"Niche medians saved to {medians_path}")

    # Engineer features row by row using shared engineer_features() module
    rows = []
    for _, row in merged.iterrows():
        profile = row.to_dict()

        # Extract campaign month for seasonality encoding
        campaign_start = row.get("campaign_start_c") or row.get("campaign_start")
        if campaign_start is not None and not (isinstance(campaign_start, float) and np.isnan(campaign_start)):
            try:
                profile["campaign_month"] = pd.to_datetime(campaign_start).month
            except Exception:
                profile["campaign_month"] = 6  # mid-year default
        else:
            profile["campaign_month"] = 6

        # Use subscriber_count_cr if available (suffixed column from merge)
        if "subscriber_count_cr" in profile:
            profile["subscriber_count"] = profile["subscriber_count_cr"]
        if "avg_engagement_rate_cr" in profile:
            profile["avg_engagement_rate"] = profile["avg_engagement_rate_cr"]
        if "niche_category_cr" in profile:
            profile["niche_category"] = profile["niche_category_cr"]
        if "avg_product_price_cr" in profile:
            profile["avg_product_price"] = profile["avg_product_price_cr"]
        if "posting_frequency_30d_cr" in profile:
            profile["posting_frequency_30d"] = profile["posting_frequency_30d_cr"]

        features = engineer_features(profile, niche_medians)

        # Add campaign_id and log_gmv_proxy (training target)
        campaign_id_col = "id_c" if "id_c" in row.index else "id"
        features["campaign_id"] = int(row[campaign_id_col])

        gmv_proxy = row.get("gmv_proxy_usd_c") or row.get("gmv_proxy_usd") or 0.0
        try:
            gmv_proxy = float(gmv_proxy)
        except (TypeError, ValueError):
            gmv_proxy = 0.0
        features["log_gmv_proxy"] = float(np.log1p(max(gmv_proxy, 0)))

        rows.append(features)

    fv_df = pd.DataFrame(rows)
    fv_df.to_sql("feature_vectors", engine, if_exists="replace", index=False)

    return len(fv_df)


if __name__ == "__main__":
    count = rebuild()
    print(f"Rebuilt {count} feature vectors.")
