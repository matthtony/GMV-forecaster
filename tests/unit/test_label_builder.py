"""Tests for DATA-05: GMV proxy label construction."""
from src.ingestion.label_builder import build_gmv_proxy, CATEGORY_PRICE_DEFAULTS


def test_gmv_proxy_formula():
    """DATA-05: GMV = product_sales * category_avg_price."""
    assert build_gmv_proxy(100, "fashion") == 100 * 65.0  # 6500.0
    assert build_gmv_proxy(50, "tech") == 50 * 150.0      # 7500.0


def test_gmv_proxy_unknown_category_uses_default():
    assert build_gmv_proxy(10, "unknown_niche") == 10 * 50.0  # 500.0


def test_gmv_proxy_zero_sales():
    assert build_gmv_proxy(0, "gaming") == 0.0


def test_category_price_defaults_covers_taxonomy():
    from src.features.engineer import NICHE_TAXONOMY
    for niche in NICHE_TAXONOMY:
        assert niche in CATEGORY_PRICE_DEFAULTS, f"Missing price for {niche}"


def test_gmv_proxy_not_commission():
    """DATA-05: Verify label is product_sales * price, not a commission percentage."""
    result = build_gmv_proxy(100, "beauty")
    assert result == 4000.0  # 100 * 40, not 100 * 0.05 (commission)
    assert result > 100  # Must be greater than unit sales (not a percentage)
