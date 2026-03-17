"""
Shared feature engineering module for the GMV Forecaster.

This is the SINGLE SOURCE OF TRUTH for feature computation.
Both the training pipeline and the FastAPI serving layer import from here.
Any feature logic outside this module creates training-serving skew.

Satisfies:
  MODEL-01: Single shared module — both training and serving import engineer_features()
  MODEL-02: Returns all 7 required features with correct transforms
"""
import numpy as np
from typing import Dict, Any

# ---------------------------------------------------------------------------
# Niche taxonomy — controlled vocabulary (15 values)
# Must be defined before any data is ingested. All Kaggle category strings
# must be mapped to this taxonomy during ingestion.
# ---------------------------------------------------------------------------

NICHE_TAXONOMY = [
    "beauty", "fashion", "fitness", "gaming", "tech",
    "finance", "food", "travel", "parenting", "lifestyle",
    "entertainment", "education", "sports", "home", "other"
]

NICHE_TO_INT: Dict[str, int] = {n: i for i, n in enumerate(NICHE_TAXONOMY)}


def engineer_features(
    profile: Dict[str, Any],
    niche_engagement_medians: Dict[str, float]
) -> Dict[str, float]:
    """
    Convert a raw creator profile dict to a model-ready feature dict.

    Called by:
      - Training pipeline (batch): processes each row of the training dataset
      - FastAPI /predict endpoint (online): processes a single incoming request

    Args:
        profile: Dict with keys matching the creators table columns.
            Expected keys (all optional with safe defaults):
              subscriber_count (int)      — defaults to 1
              avg_engagement_rate (float) — defaults to 0.0
              posting_frequency_30d (int) — defaults to 0
              niche_category (str)        — defaults to "other"
              avg_product_price (float)   — defaults to 0.0
              campaign_month (int, 1-12)  — defaults to 6 (mid-year)
              past_gmv_proxy (float)      — defaults to 0.0

        niche_engagement_medians: Dict mapping niche string -> median engagement
            rate computed from the training set.
            CRITICAL: This must be serialized to artifacts/niche_medians.json
            and loaded at serving time. Do not recompute per request.

    Returns:
        Dict of feature_name -> float with exactly these 7 keys:
          log_subscriber_count       — np.log1p(subscriber_count), clamped >= 1
          engagement_rate_normalized — raw_rate / niche_median; 1.0 if median==0
          posting_frequency_30d      — raw posts-per-30-days count
          niche_encoded              — integer index into NICHE_TAXONOMY
          log_avg_product_price      — np.log1p(avg_product_price), clamped >= 0
          seasonality_index          — np.sin(2*pi*month/12), cyclic encoding
          past_gmv_proxy             — np.log1p(past_gmv_proxy), clamped >= 0
    """
    # --- Niche normalization ---
    niche = profile.get("niche_category", "other")
    if niche is None:
        niche = "other"
    niche = niche.lower()
    if niche not in NICHE_TO_INT:
        niche = "other"

    # --- Subscriber count: clamp to >= 1 before log transform ---
    follower_count = max(profile.get("subscriber_count", 1) or 1, 1)

    # --- Engagement rate: normalize within niche ---
    engagement_rate = profile.get("avg_engagement_rate", 0.0) or 0.0
    niche_median = niche_engagement_medians.get(niche, engagement_rate) or engagement_rate
    if niche_median > 0:
        engagement_rate_normalized = engagement_rate / niche_median
    else:
        engagement_rate_normalized = 1.0

    # --- Seasonality: cyclic sine encoding (December and January are adjacent) ---
    month = profile.get("campaign_month", 6)  # 1-12; default mid-year
    seasonality_index = np.sin(2 * np.pi * month / 12)

    return {
        "log_subscriber_count": float(np.log1p(follower_count)),
        "engagement_rate_normalized": float(engagement_rate_normalized),
        "posting_frequency_30d": float(profile.get("posting_frequency_30d", 0) or 0),
        "niche_encoded": float(NICHE_TO_INT[niche]),
        "log_avg_product_price": float(np.log1p(max(profile.get("avg_product_price", 0) or 0, 0))),
        "seasonality_index": float(seasonality_index),
        "past_gmv_proxy": float(np.log1p(max(profile.get("past_gmv_proxy", 0) or 0, 0))),
    }
