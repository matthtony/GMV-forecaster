"""
Unit tests for src/features/engineer.py

Covers MODEL-01: engineer_features() is importable as a shared module.
Covers MODEL-02: engineer_features() returns all 7 required features with correct transforms.

All tests use:
  sample_profile: a minimal creator profile dict
  sample_medians: a minimal niche engagement medians dict
"""
import math
import pytest
import numpy as np

from src.features.engineer import engineer_features, NICHE_TAXONOMY, NICHE_TO_INT


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

SAMPLE_PROFILE = {
    "subscriber_count": 1000,
    "avg_engagement_rate": 0.06,
    "posting_frequency_30d": 10,
    "niche_category": "gaming",
    "avg_product_price": 50.0,
    "campaign_month": 6,
    "past_gmv_proxy": 5000,
}

SAMPLE_MEDIANS = {
    "gaming": 0.03,
    "beauty": 0.05,
    "tech": 0.02,
}


# ---------------------------------------------------------------------------
# MODEL-01: Importability
# ---------------------------------------------------------------------------

def test_engineer_importable():
    """MODEL-01: engineer_features is importable from src.features.engineer."""
    # If the import at module level succeeded, this test passes.
    assert callable(engineer_features)


# ---------------------------------------------------------------------------
# MODEL-02: Feature keys
# ---------------------------------------------------------------------------

def test_feature_keys_complete():
    """MODEL-02: engineer_features returns exactly the 7 required feature keys."""
    result = engineer_features(SAMPLE_PROFILE, SAMPLE_MEDIANS)
    expected_keys = {
        "log_subscriber_count",
        "engagement_rate_normalized",
        "posting_frequency_30d",
        "niche_encoded",
        "log_avg_product_price",
        "seasonality_index",
        "past_gmv_proxy",
    }
    assert set(result.keys()) == expected_keys


# ---------------------------------------------------------------------------
# MODEL-02: Log transforms
# ---------------------------------------------------------------------------

def test_log_subscriber_transform():
    """MODEL-02: subscriber_count=1000 -> log_subscriber_count == np.log1p(1000)."""
    result = engineer_features(SAMPLE_PROFILE, SAMPLE_MEDIANS)
    assert result["log_subscriber_count"] == pytest.approx(np.log1p(1000), rel=1e-4)


def test_log_product_price_transform():
    """MODEL-02: avg_product_price=50 -> log_avg_product_price == np.log1p(50)."""
    result = engineer_features(SAMPLE_PROFILE, SAMPLE_MEDIANS)
    assert result["log_avg_product_price"] == pytest.approx(np.log1p(50), rel=1e-4)


def test_past_gmv_proxy_log():
    """MODEL-02: past_gmv_proxy=5000 -> past_gmv_proxy feature == np.log1p(5000)."""
    result = engineer_features(SAMPLE_PROFILE, SAMPLE_MEDIANS)
    assert result["past_gmv_proxy"] == pytest.approx(np.log1p(5000), rel=1e-4)


# ---------------------------------------------------------------------------
# MODEL-02: Engagement rate normalization
# ---------------------------------------------------------------------------

def test_engagement_normalization():
    """MODEL-02: engagement_rate=0.06 with niche median=0.03 -> normalized == 2.0."""
    result = engineer_features(SAMPLE_PROFILE, SAMPLE_MEDIANS)
    assert result["engagement_rate_normalized"] == pytest.approx(2.0, rel=1e-4)


def test_engagement_normalization_zero_median():
    """MODEL-02: niche median of 0.0 -> engagement_rate_normalized == 1.0 (safe fallback)."""
    profile = {**SAMPLE_PROFILE, "avg_engagement_rate": 0.05}
    medians = {"gaming": 0.0}
    result = engineer_features(profile, medians)
    assert result["engagement_rate_normalized"] == pytest.approx(1.0, rel=1e-4)


# ---------------------------------------------------------------------------
# MODEL-02: Seasonality cyclic encoding
# ---------------------------------------------------------------------------

def test_seasonality_cyclic():
    """MODEL-02: month=12 and month=1 are closer than month=12 and month=9 (cyclic adjacency).

    sin(2*pi*12/12) = sin(2*pi) = 0.0   (December)
    sin(2*pi*1/12)  = sin(pi/6) ≈ 0.5   (January)
    sin(2*pi*9/12)  = sin(3*pi/2) = -1.0 (September, diagonally opposite)

    dist(Dec, Jan) = 0.5 < dist(Dec, Sep) = 1.0  — demonstrates cyclic encoding
    is better than picking arbitrary non-adjacent months.
    """
    profile_dec = {**SAMPLE_PROFILE, "campaign_month": 12}
    profile_jan = {**SAMPLE_PROFILE, "campaign_month": 1}
    profile_sep = {**SAMPLE_PROFILE, "campaign_month": 9}

    result_dec = engineer_features(profile_dec, SAMPLE_MEDIANS)
    result_jan = engineer_features(profile_jan, SAMPLE_MEDIANS)
    result_sep = engineer_features(profile_sep, SAMPLE_MEDIANS)

    dist_dec_jan = abs(result_dec["seasonality_index"] - result_jan["seasonality_index"])
    dist_dec_sep = abs(result_dec["seasonality_index"] - result_sep["seasonality_index"])

    assert dist_dec_jan < dist_dec_sep


def test_seasonality_june_peak():
    """MODEL-02: month=3 (quarter through year) -> sin(2*pi*3/12) = sin(pi/2) = 1.0."""
    profile = {**SAMPLE_PROFILE, "campaign_month": 3}
    result = engineer_features(profile, SAMPLE_MEDIANS)
    assert result["seasonality_index"] == pytest.approx(1.0, rel=1e-4)


# ---------------------------------------------------------------------------
# MODEL-02: Niche taxonomy
# ---------------------------------------------------------------------------

def test_niche_taxonomy_length():
    """MODEL-02: NICHE_TAXONOMY has exactly 15 entries."""
    assert len(NICHE_TAXONOMY) == 15


def test_niche_unknown_maps_to_other():
    """MODEL-02: unknown niche 'blockchain' maps to NICHE_TO_INT['other']."""
    profile = {**SAMPLE_PROFILE, "niche_category": "blockchain"}
    result = engineer_features(profile, SAMPLE_MEDIANS)
    assert result["niche_encoded"] == pytest.approx(float(NICHE_TO_INT["other"]), rel=1e-4)


def test_niche_case_insensitive():
    """MODEL-02: niche_category='GAMING' maps to same niche_encoded as 'gaming'."""
    profile_upper = {**SAMPLE_PROFILE, "niche_category": "GAMING"}
    profile_lower = {**SAMPLE_PROFILE, "niche_category": "gaming"}
    result_upper = engineer_features(profile_upper, SAMPLE_MEDIANS)
    result_lower = engineer_features(profile_lower, SAMPLE_MEDIANS)
    assert result_upper["niche_encoded"] == result_lower["niche_encoded"]


# ---------------------------------------------------------------------------
# MODEL-02: Edge cases (missing fields, negative values)
# ---------------------------------------------------------------------------

def test_missing_fields_defaults():
    """MODEL-02: profile with no subscriber_count defaults to log_subscriber_count == np.log1p(1)."""
    profile = {}
    result = engineer_features(profile, {})
    assert result["log_subscriber_count"] == pytest.approx(np.log1p(1), rel=1e-4)


def test_negative_values_clamped():
    """MODEL-02: avg_product_price=-10 -> log_avg_product_price == np.log1p(0) == 0.0."""
    profile = {**SAMPLE_PROFILE, "avg_product_price": -10}
    result = engineer_features(profile, SAMPLE_MEDIANS)
    assert result["log_avg_product_price"] == pytest.approx(0.0, abs=1e-9)
