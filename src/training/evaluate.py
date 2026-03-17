"""
Evaluation module for quantile regression models.

Computes MAPE, pinball loss, and empirical coverage on the temporal hold-out set.

CRITICAL: MAPE is computed on EXPONENTIATED dollar values (np.expm1), NOT on
log-scale values. Log-scale MAPE produces artificially low numbers that do not
reflect real-world percentage error in GMV dollars.

Satisfies MODEL-07: hold-out MAPE and empirical coverage (pinball loss) are
documented and retrievable from MLflow.
"""
import numpy as np
from sklearn.metrics import mean_absolute_percentage_error, mean_pinball_loss


def clamp_quantiles(preds: np.ndarray) -> np.ndarray:
    """
    Fix quantile crossing: ensure p10 <= p50 <= p90 for every row.

    XGBoost documentation explicitly notes that quantile crossing can occur
    even with native multi-quantile training. This post-processing step is
    required before logging predictions or computing coverage metrics.

    Args:
        preds: Array of shape (n, 3) with columns [p10, p50, p90].
               Values should be in the same scale (log or dollar) consistently.

    Returns:
        A COPY of preds with clamped values. Does not modify the input array.
    """
    out = preds.copy()
    out[:, 0] = np.minimum(out[:, 0], out[:, 1])  # p10 <= p50
    out[:, 2] = np.maximum(out[:, 2], out[:, 1])  # p90 >= p50
    return out


def evaluate_quantile_model(
    y_true_log: np.ndarray,
    preds_log: np.ndarray,
    quantile_alphas: list[float] = [0.1, 0.5, 0.9],
) -> dict[str, float]:
    """
    Evaluate quantile regression predictions on the hold-out set.

    CRITICAL: MAPE is computed on EXPONENTIATED dollar values (np.expm1),
    NOT log-scale values. This is the business-meaningful metric.

    Args:
        y_true_log: Log-scale ground truth labels, shape (n,).
                    These are log_gmv_proxy values from the feature_vectors table.
        preds_log:  Log-scale quantile predictions, shape (n, 3).
                    Columns correspond to quantile_alphas [p10, p50, p90].
                    XGBoost multi-quantile output has this shape natively.
        quantile_alphas: Quantile levels for pinball loss. Default [0.1, 0.5, 0.9].

    Returns:
        Dict with keys:
          mape            — Mean Absolute Percentage Error on dollar scale (p50 vs actual)
          coverage_p10_p90 — Fraction of true values within [p10, p90] interval
          pinball_p10     — Pinball loss at alpha=0.1 (dollar scale)
          pinball_p50     — Pinball loss at alpha=0.5 (dollar scale)
          pinball_p90     — Pinball loss at alpha=0.9 (dollar scale)
    """
    # Convert log-scale to dollar scale before all metric computations
    y_true = np.expm1(y_true_log)
    preds = np.expm1(preds_log)  # shape (n, 3)

    # MAPE uses p50 (median prediction) vs actual dollar values
    mape = mean_absolute_percentage_error(y_true, preds[:, 1])

    # Pinball loss per quantile — measures interval calibration quality
    pinball: dict[str, float] = {}
    for i, alpha in enumerate(quantile_alphas):
        key = f"pinball_p{int(alpha * 100):02d}"
        pinball[key] = float(mean_pinball_loss(y_true, preds[:, i], alpha=alpha))

    # Empirical coverage: fraction of true values falling within [p10, p90]
    # Well-calibrated 80% interval should produce ~0.80 coverage
    coverage = float(np.mean((y_true >= preds[:, 0]) & (y_true <= preds[:, 2])))

    return {"mape": float(mape), "coverage_p10_p90": coverage, **pinball}
