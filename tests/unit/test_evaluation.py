"""
Unit tests for src/training/evaluate.py — quantile model evaluation.

Covers MODEL-07: evaluate_quantile_model returns correct metric keys,
MAPE is computed on dollar scale (not log scale), clamp_quantiles fixes
quantile crossing, and empirical coverage is correct.
"""
import numpy as np
import pytest
from sklearn.metrics import mean_absolute_percentage_error

from src.training.evaluate import evaluate_quantile_model, clamp_quantiles


def test_evaluate_metric_keys():
    """evaluate_quantile_model returns exactly the 5 required metric keys."""
    n = 20
    y_true_log = np.log1p(np.linspace(100, 1000, n))
    # preds_log: shape (n, 3) — p10, p50, p90 all equal to y_true for simplicity
    preds_log = np.column_stack([
        y_true_log - 0.1,
        y_true_log,
        y_true_log + 0.1,
    ])

    result = evaluate_quantile_model(y_true_log, preds_log)

    expected_keys = {"mape", "coverage_p10_p90", "pinball_p10", "pinball_p50", "pinball_p90"}
    assert set(result.keys()) == expected_keys, (
        f"Expected keys {expected_keys}, got {set(result.keys())}"
    )


def test_mape_computed_on_dollars():
    """MAPE must be computed on np.expm1(log) values — dollar scale, not log scale."""
    y_true_log = np.log1p(np.array([100.0, 200.0, 300.0]))
    # Perfect p50 predictions on log scale
    preds_perfect_log = np.column_stack([
        y_true_log - 0.1,
        y_true_log,        # p50 == y_true_log
        y_true_log + 0.1,
    ])

    result = evaluate_quantile_model(y_true_log, preds_perfect_log)

    # Perfect p50 predictions => MAPE on dollars should be 0.0
    assert result["mape"] == pytest.approx(0.0, abs=1e-10), (
        f"Expected MAPE 0.0 for perfect predictions, got {result['mape']}"
    )

    # Offset p50 predictions in log space — MAPE on dollar scale differs from log-scale MAPE
    offset = 0.3
    preds_offset_log = preds_perfect_log.copy()
    preds_offset_log[:, 1] += offset  # shift p50 by offset in log space

    result_offset = evaluate_quantile_model(y_true_log, preds_offset_log)

    # Log-scale MAPE (wrong approach): should differ from dollar-scale MAPE
    log_scale_mape = mean_absolute_percentage_error(y_true_log, preds_offset_log[:, 1])
    dollar_scale_mape = result_offset["mape"]

    assert dollar_scale_mape != pytest.approx(log_scale_mape, rel=0.01), (
        "MAPE should differ between dollar scale and log scale, but values are equal — "
        "this suggests expm1 is not being applied"
    )
    assert dollar_scale_mape > 0, "Offset predictions should produce non-zero MAPE"


def test_clamp_quantiles():
    """clamp_quantiles must fix rows where p10 > p50 (quantile crossing)."""
    # Row 0: p10=5.0 > p50=3.0 — crossing
    # Row 1: already ordered
    preds = np.array([
        [5.0, 3.0, 7.0],
        [1.0, 2.0, 4.0],
    ])

    out = clamp_quantiles(preds)

    # Row 0: p10 should be clamped down to p50=3.0
    assert out[0, 0] == pytest.approx(3.0), f"Expected clamped p10=3.0, got {out[0, 0]}"
    assert out[0, 1] == pytest.approx(3.0), f"Expected p50=3.0 unchanged, got {out[0, 1]}"
    assert out[0, 2] == pytest.approx(7.0), f"Expected p90=7.0 unchanged, got {out[0, 2]}"

    # All rows must satisfy p10 <= p50 <= p90
    assert np.all(out[:, 0] <= out[:, 1]), "p10 must be <= p50 after clamping"
    assert np.all(out[:, 1] <= out[:, 2]), "p50 must be <= p90 after clamping"


def test_clamp_noop_when_ordered():
    """clamp_quantiles must not modify already-ordered predictions."""
    preds = np.array([
        [1.0, 2.0, 4.0],
        [0.5, 1.5, 3.0],
        [10.0, 20.0, 30.0],
    ])
    original = preds.copy()

    out = clamp_quantiles(preds)

    np.testing.assert_array_equal(out, original, err_msg="Ordered preds should be unchanged by clamp")


def test_coverage_perfect_interval():
    """Coverage should be 1.0 when all y_true values fall within [p10, p90]."""
    n = 10
    y_true_log = np.log1p(np.linspace(100, 200, n))
    y_true_dollars = np.expm1(y_true_log)

    # Build preds where p10 is always below y_true and p90 is always above
    preds_log = np.column_stack([
        np.log1p(y_true_dollars - 10),   # p10: 10 dollars below actual
        y_true_log,                        # p50: exact
        np.log1p(y_true_dollars + 10),   # p90: 10 dollars above actual
    ])

    result = evaluate_quantile_model(y_true_log, preds_log)

    assert result["coverage_p10_p90"] == pytest.approx(1.0), (
        f"Expected coverage 1.0 when all true values within [p10, p90], got {result['coverage_p10_p90']}"
    )
