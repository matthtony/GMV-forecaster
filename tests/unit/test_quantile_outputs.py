"""
Unit tests for XGBoost multi-quantile and LightGBM quantile regression outputs.

Tests verify:
  - XGBoost output shape is (n_test, 3) for quantile_alpha=[0.1, 0.5, 0.9]
  - XGBoost predictions satisfy p10 <= p50 <= p90 after clamp_quantiles
  - LightGBM p50 model produces 1D output of shape (n_test,)
  - Three LightGBM models stacked produce shape (n_test, 3)

Satisfies MODEL-03 and MODEL-04 requirements.
"""
import numpy as np
import pytest
import xgboost as xgb
import lightgbm as lgb
from src.training.evaluate import clamp_quantiles


@pytest.fixture
def synthetic_xy():
    np.random.seed(42)
    X = np.random.uniform(0, 10, (50, 7)).astype(np.float64)
    y = np.random.uniform(3, 10, 50).astype(np.float64)
    return X[:35], y[:35], X[35:], y[35:]


def test_xgboost_output_shape(synthetic_xy):
    """XGBoost with quantile_alpha=[0.1,0.5,0.9] must produce shape (n_test, 3)."""
    X_train, y_train, X_test, y_test = synthetic_xy
    model = xgb.XGBRegressor(
        objective="reg:quantileerror",
        tree_method="hist",
        quantile_alpha=np.array([0.1, 0.5, 0.9]),
        n_estimators=10, max_depth=3,
    )
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    preds = model.predict(X_test)
    assert preds.shape == (len(X_test), 3)


def test_xgboost_quantile_ordering(synthetic_xy):
    """After clamp_quantiles, every row must satisfy p10 <= p50 <= p90."""
    X_train, y_train, X_test, y_test = synthetic_xy
    model = xgb.XGBRegressor(
        objective="reg:quantileerror",
        tree_method="hist",
        quantile_alpha=np.array([0.1, 0.5, 0.9]),
        n_estimators=10, max_depth=3,
    )
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    preds = clamp_quantiles(model.predict(X_test))
    assert np.all(preds[:, 0] <= preds[:, 1]), "p10 must be <= p50"
    assert np.all(preds[:, 1] <= preds[:, 2]), "p50 must be <= p90"


def test_lightgbm_p50_output(synthetic_xy):
    """LightGBM with alpha=0.5 must produce 1D predictions of length n_test."""
    X_train, y_train, X_test, _ = synthetic_xy
    model = lgb.LGBMRegressor(
        objective="quantile", alpha=0.5,
        n_estimators=10, num_leaves=15, verbose=-1,
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    assert preds.ndim == 1
    assert len(preds) == len(X_test)


def test_lightgbm_three_models(synthetic_xy):
    """Three LightGBM models (p10/p50/p90) stacked must produce shape (n_test, 3)."""
    X_train, y_train, X_test, _ = synthetic_xy
    alphas = {"p10": 0.1, "p50": 0.5, "p90": 0.9}
    preds_list = []
    for name, alpha in alphas.items():
        m = lgb.LGBMRegressor(
            objective="quantile", alpha=alpha,
            n_estimators=10, num_leaves=15, verbose=-1,
        )
        m.fit(X_train, y_train)
        preds_list.append(m.predict(X_test))
    stacked = np.column_stack(preds_list)
    assert stacked.shape == (len(X_test), 3)
