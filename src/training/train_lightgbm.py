"""
LightGBM three-model quantile training module.

LightGBM has no native multi-quantile output — trains three separate models,
one per quantile (alpha=0.1, 0.5, 0.9). Each model is logged as a nested MLflow
run under a parent run. The p50 model's MAPE is used for model selection in Plan 03.

Satisfies MODEL-04: LightGBM trained as comparison candidate with quantile objective.
"""
import numpy as np
import lightgbm as lgb
import mlflow
import mlflow.lightgbm

QUANTILE_ALPHAS = {"p10": 0.1, "p50": 0.5, "p90": 0.9}


def train_lightgbm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    params: dict | None = None,
) -> tuple[dict[str, lgb.LGBMRegressor], str]:
    """
    Train three LightGBM quantile models (p10/p50/p90) and log to MLflow.

    Each quantile requires a separate model since LightGBM has no native
    multi-quantile output. Models are grouped under a parent MLflow run.

    Args:
        X_train: Training features, shape (n_train, n_features).
        y_train: Training labels (log_gmv_proxy), shape (n_train,).
        X_test:  Hold-out features, shape (n_test, n_features).
        y_test:  Hold-out labels (log_gmv_proxy), shape (n_test,).
        params:  Optional dict to override default hyperparameters for all models.

    Returns:
        Tuple of (models dict, parent MLflow run_id).
        models dict has keys "p10", "p50", "p90" — each is a fitted LGBMRegressor.
        To get (n, 3) predictions: np.column_stack([m.predict(X) for m in models.values()])
    """
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("gmv-forecaster-lightgbm")
    models = {}

    # Use a parent run to group all three quantile models under one experiment entry
    with mlflow.start_run(run_name="lightgbm-quantile") as parent_run:
        for q_name, alpha in QUANTILE_ALPHAS.items():
            with mlflow.start_run(run_name=f"lightgbm-{q_name}", nested=True):
                mlflow.lightgbm.autolog()
                lgb_params = {
                    "objective": "quantile",
                    "alpha": alpha,
                    "metric": "quantile",
                    "num_leaves": 63,
                    "learning_rate": 0.05,
                    "n_estimators": 300,
                    "subsample": 0.8,
                    "colsample_bytree": 0.8,
                    "verbose": -1,
                }
                if params:
                    lgb_params.update(params)
                model = lgb.LGBMRegressor(**lgb_params)
                model.fit(
                    X_train, y_train,
                    eval_set=[(X_test, y_test)],
                )
                # MLflow 3.x requires name= parameter
                mlflow.lightgbm.log_model(model, name=f"lgbm-{q_name}")
                models[q_name] = model

    return models, parent_run.info.run_id
