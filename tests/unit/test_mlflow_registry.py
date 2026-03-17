"""
Unit tests for MLflow model registration with alias-based promotion.

Verifies:
- register_champion() creates a registered model with 'champion' alias
- load_champion() returns a model that can produce predictions
- No deprecated MLflow stage transitions in register.py
"""
import numpy as np
import pytest
import mlflow
from mlflow import MlflowClient
import xgboost as xgb


@pytest.fixture
def mlflow_temp_dir(tmp_path):
    """Isolated MLflow tracking directory for test isolation."""
    tracking_uri = f"file:{tmp_path}/mlruns"
    mlflow.set_tracking_uri(tracking_uri)
    return tracking_uri


def test_register_champion_creates_alias(mlflow_temp_dir):
    from src.training.register import register_champion, MODEL_REGISTRY_NAME

    mlflow.set_experiment("test-registry")
    X = np.random.uniform(0, 1, (20, 7))
    y = np.random.uniform(0, 1, 20)
    model = xgb.XGBRegressor(
        objective="reg:quantileerror",
        tree_method="hist",
        quantile_alpha=np.array([0.1, 0.5, 0.9]),
        n_estimators=5,
        max_depth=2,
    )
    model.fit(X, y, verbose=False)
    with mlflow.start_run() as run:
        mlflow.xgboost.log_model(model, name="xgboost-quantile")
        run_id = run.info.run_id

    version = register_champion(run_id, artifact_name="xgboost-quantile")

    client = MlflowClient()
    mv = client.get_model_version_by_alias(MODEL_REGISTRY_NAME, "champion")
    assert mv is not None
    assert int(mv.version) >= 1
    assert version >= 1


def test_load_champion_returns_model(mlflow_temp_dir):
    from src.training.register import register_champion, load_champion

    mlflow.set_experiment("test-registry-load")
    X = np.random.uniform(0, 1, (20, 7))
    y = np.random.uniform(0, 1, 20)
    model = xgb.XGBRegressor(
        objective="reg:quantileerror",
        tree_method="hist",
        quantile_alpha=np.array([0.1, 0.5, 0.9]),
        n_estimators=5,
        max_depth=2,
    )
    model.fit(X, y, verbose=False)
    with mlflow.start_run() as run:
        mlflow.xgboost.log_model(model, name="xgboost-quantile")
        run_id = run.info.run_id

    register_champion(run_id, artifact_name="xgboost-quantile")
    loaded = load_champion()
    preds = loaded.predict(X)
    assert preds.shape == (20, 3)


def test_no_deprecated_stages():
    """register.py must NOT use transition_model_version_stage (removed in MLflow 3.x)."""
    import pathlib

    register_src = pathlib.Path(__file__).resolve().parents[2] / "src" / "training" / "register.py"
    content = register_src.read_text()
    assert "transition_model_version_stage" not in content, (
        "register.py must not use deprecated transition_model_version_stage"
    )
    assert "artifact_path" not in content, (
        "register.py must not use deprecated artifact_path parameter"
    )
