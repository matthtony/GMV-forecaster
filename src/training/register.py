"""
MLflow Model Registry module for the GMV Forecaster.

Provides register_champion() and load_champion() using MLflow 3.x alias API.
Uses set_registered_model_alias("champion") — NOT the deprecated
stage-based promotion API which was removed in MLflow 3.x.

Phase 3 serving layer calls load_champion() at startup to get the winning model.

Satisfies MODEL-06: Winning model registered to MLflow Model Registry with
champion alias, loadable via models:/gmv-forecaster@champion URI.
"""
import mlflow
from mlflow import MlflowClient

MODEL_REGISTRY_NAME = "gmv-forecaster"


def register_champion(run_id: str, artifact_name: str = "xgboost-quantile") -> int:
    """
    Register model from a completed MLflow run and set 'champion' alias.

    Uses MLflow 3.x alias API — NOT the deprecated stage-based promotion.

    Args:
        run_id: MLflow run ID containing the logged model.
        artifact_name: Name used when logging the model (the name= parameter
                       passed to mlflow.xgboost.log_model or similar).

    Returns:
        The registered version number (int).
    """
    model_uri = f"runs:/{run_id}/{artifact_name}"
    registered = mlflow.register_model(model_uri, MODEL_REGISTRY_NAME)

    client = MlflowClient()
    client.set_registered_model_alias(
        name=MODEL_REGISTRY_NAME,
        alias="champion",
        version=registered.version,
    )
    print(f"Registered {MODEL_REGISTRY_NAME} v{registered.version} as champion")
    return int(registered.version)


def load_champion():
    """
    Load the champion model for serving.

    Phase 3 calls this at FastAPI startup to get the production model.
    Uses the models:/name@alias URI format introduced in MLflow 2.9+.

    Returns:
        An MLflow pyfunc model that supports predict().
    """
    return mlflow.pyfunc.load_model(f"models:/{MODEL_REGISTRY_NAME}@champion")
