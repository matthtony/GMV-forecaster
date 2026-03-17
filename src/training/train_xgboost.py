"""
XGBoost multi-quantile training module.

Trains a single XGBRegressor with reg:quantileerror objective and
quantile_alpha=[0.1, 0.5, 0.9] to produce p10/p50/p90 outputs in one pass.

CRITICAL: tree_method="hist" is mandatory for quantile regression. The XGBoost
docs explicitly warn not to use the exact tree method for quantile regression.

Satisfies MODEL-03: XGBoost model trained with native quantile objective to
produce p10/p50/p90 outputs in a single pass.
"""
import numpy as np
import xgboost as xgb
import mlflow
import mlflow.xgboost
from src.training.evaluate import clamp_quantiles

QUANTILE_ALPHA = np.array([0.1, 0.5, 0.9])


def train_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    params: dict | None = None,
) -> tuple[xgb.XGBRegressor, str]:
    """
    Train an XGBoost multi-quantile regression model and log to MLflow.

    Uses reg:quantileerror with quantile_alpha=[0.1, 0.5, 0.9] to produce
    p10/p50/p90 predictions in a single model pass.

    Args:
        X_train: Training features, shape (n_train, n_features).
        y_train: Training labels (log_gmv_proxy), shape (n_train,).
        X_test:  Hold-out features, shape (n_test, n_features).
        y_test:  Hold-out labels (log_gmv_proxy), shape (n_test,).
        params:  Optional dict to override default hyperparameters.

    Returns:
        Tuple of (trained XGBRegressor, MLflow run_id string).
        model.predict(X) returns shape (n, 3) — columns are [p10, p50, p90].
        Apply clamp_quantiles() before logging or computing coverage metrics.
    """
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("gmv-forecaster-xgboost")

    default_params = {
        "objective": "reg:quantileerror",
        "tree_method": "hist",
        "quantile_alpha": QUANTILE_ALPHA,
        "learning_rate": 0.05,
        "max_depth": 6,
        "n_estimators": 300,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
    }
    if params:
        default_params.update(params)

    with mlflow.start_run(run_name="xgboost-quantile") as run:
        mlflow.xgboost.autolog()
        model = xgb.XGBRegressor(**default_params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            verbose=False,
        )
        # Post-process predictions to fix potential quantile crossing before logging
        preds = clamp_quantiles(model.predict(X_test))
        assert preds.shape == (len(X_test), 3), (
            f"Expected predict shape (n_test, 3), got {preds.shape}"
        )
        # Log model — MLflow 3.x requires name= parameter
        mlflow.xgboost.log_model(model, name="xgboost-quantile")
        return model, run.info.run_id
