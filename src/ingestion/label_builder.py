"""
GMV proxy label construction for the GMV Forecaster.

DATA-05: GMV proxy is product_sales * category_avg_price.
NOT affiliate commissions. Affiliate data is 1-10% of actual GMV and
reflects evergreen content, not campaign bursts.

The label formula:
    gmv_proxy_usd = product_sales * CATEGORY_PRICE_DEFAULTS[niche_category]

This is a documented assumption: the Kaggle ROI dataset contains product_sales
(unit count) but no product price. Category-based median prices are used.
"""

CATEGORY_PRICE_DEFAULTS = {
    "fashion": 65.0,
    "beauty": 40.0,
    "fitness": 80.0,
    "tech": 150.0,
    "gaming": 60.0,
    "food": 30.0,
    "travel": 200.0,
    "finance": 0.0,
    "parenting": 45.0,
    "lifestyle": 50.0,
    "entertainment": 40.0,
    "education": 35.0,
    "sports": 70.0,
    "home": 55.0,
    "other": 50.0,
}


def build_gmv_proxy(product_sales: float, niche_category: str) -> float:
    """Construct GMV proxy: product_sales * category_avg_price.

    NOT affiliate commissions. This satisfies DATA-05.

    Args:
        product_sales: Number of units sold (from Kaggle ROI dataset column).
        niche_category: Normalized niche string (must be in NICHE_TAXONOMY).
            Unknown categories fall back to the 'other' default price ($50).

    Returns:
        float: GMV proxy in USD (product_sales * assumed_avg_price).
    """
    price = CATEGORY_PRICE_DEFAULTS.get(niche_category, 50.0)
    return float(product_sales * price)
