#!/usr/bin/env python
"""
End-to-end training pipeline for GMV Forecaster.

Runs:
  1. Load feature vectors from PostgreSQL
  2. Temporal train/test split
  3. Train XGBoost (multi-quantile) and LightGBM (three models)
  4. Evaluate both on hold-out set (MAPE on dollar scale)
  5. Select winner (lower p50 MAPE)
  6. Register winner to MLflow Model Registry as "champion"
  7. Compute SHAP feature importance on hold-out set
  8. Write artifacts/model_report.json and artifacts/shap_importance.json

Usage:
  python scripts/train.py
"""
import json
import os
import sys

import numpy as np
import mlflow
import shap

# Ensure project root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.training.loader import load_feature_vectors
from src.training.split import temporal_split, FEATURE_COLS
from src.training.train_xgboost import train_xgboost
from src.training.train_lightgbm import train_lightgbm
from src.training.evaluate import evaluate_quantile_model, clamp_quantiles
from src.training.register import register_champion
from mlflow import MlflowClient

mlflow.set_tracking_uri("file:./mlruns")


def main():
    print("=== Loading feature vectors from PostgreSQL ===")
    df = load_feature_vectors()
    print(f"Loaded {len(df)} rows")

    # Drop rows with null campaign_start (campaigns missing start dates cannot
    # participate in temporal split and would break monotonic ordering assertion)
    null_dates = df["campaign_start"].isna().sum()
    if null_dates > 0:
        df = df.dropna(subset=["campaign_start"]).reset_index(drop=True)
        print(f"Dropped {null_dates} rows with null campaign_start, {len(df)} remaining")

    print("=== Temporal train/test split ===")
    X_train, y_train, X_test, y_test, cutoff_date = temporal_split(df, test_fraction=0.2)
    print(f"Train: {len(X_train)}, Test: {len(X_test)}, Cutoff: {cutoff_date}")

    print("=== Training XGBoost (multi-quantile) ===")
    xgb_model, xgb_run_id = train_xgboost(X_train, y_train, X_test, y_test)
    xgb_preds = clamp_quantiles(xgb_model.predict(X_test))
    xgb_metrics = evaluate_quantile_model(y_test, xgb_preds)
    print(f"XGBoost MAPE: {xgb_metrics['mape']:.4f}")
    print(f"XGBoost Coverage: {xgb_metrics['coverage_p10_p90']:.4f}")

    # Log XGBoost evaluation metrics to its run
    with mlflow.start_run(run_id=xgb_run_id):
        for k, v in xgb_metrics.items():
            mlflow.log_metric(f"holdout_{k}", v)

    print("=== Training LightGBM (three quantile models) ===")
    lgb_models, lgb_run_id = train_lightgbm(X_train, y_train, X_test, y_test)
    lgb_preds = clamp_quantiles(np.column_stack([
        lgb_models["p10"].predict(X_test),
        lgb_models["p50"].predict(X_test),
        lgb_models["p90"].predict(X_test),
    ]))
    lgb_metrics = evaluate_quantile_model(y_test, lgb_preds)
    print(f"LightGBM MAPE: {lgb_metrics['mape']:.4f}")
    print(f"LightGBM Coverage: {lgb_metrics['coverage_p10_p90']:.4f}")

    # Log LightGBM evaluation metrics to its parent run
    with mlflow.start_run(run_id=lgb_run_id):
        for k, v in lgb_metrics.items():
            mlflow.log_metric(f"holdout_{k}", v)

    # === Model selection: lower p50 MAPE wins ===
    print("=== Model Selection ===")
    if xgb_metrics["mape"] <= lgb_metrics["mape"]:
        winner = "xgboost"
        winner_run_id = xgb_run_id
        winner_metrics = xgb_metrics
        artifact_name = "xgboost-quantile"
        shap_model = xgb_model
    else:
        winner = "lightgbm"
        # LightGBM logs each quantile model in a nested run under the parent.
        # Find the nested run containing the p50 model for registration.
        client = MlflowClient()
        parent_run = client.get_run(lgb_run_id)
        experiment_id = parent_run.info.experiment_id
        nested_runs = client.search_runs(
            experiment_ids=[experiment_id],
            filter_string=f"tags.mlflow.parentRunId = '{lgb_run_id}' AND tags.mlflow.runName = 'lightgbm-p50'",
        )
        if not nested_runs:
            raise RuntimeError(f"Could not find nested lightgbm-p50 run under parent {lgb_run_id}")
        winner_run_id = nested_runs[0].info.run_id
        winner_metrics = lgb_metrics
        artifact_name = "lgbm-p50"
        shap_model = lgb_models["p50"]
    print(f"Winner: {winner} (MAPE: {winner_metrics['mape']:.4f})")

    # === Register winner as champion ===
    print("=== Registering champion model ===")
    version = register_champion(winner_run_id, artifact_name=artifact_name)

    # === SHAP feature importance on hold-out set ===
    print("=== Computing SHAP feature importance ===")
    # Use bare model object -- NOT a sklearn Pipeline (Pitfall 5 from research)
    explainer = shap.TreeExplainer(shap_model)
    shap_values = explainer.shap_values(X_test)

    # Handle multi-output (XGBoost returns list of arrays for multi-quantile)
    if isinstance(shap_values, list):
        # Use p50 (index 1) for feature importance display
        shap_abs = np.abs(shap_values[1])
    else:
        shap_abs = np.abs(shap_values)

    mean_shap = shap_abs.mean(axis=0)
    importance = dict(zip(FEATURE_COLS, mean_shap.tolist()))
    importance_sorted = dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))

    # Write SHAP artifact
    os.makedirs("artifacts", exist_ok=True)
    with open("artifacts/shap_importance.json", "w") as f:
        json.dump(importance_sorted, f, indent=2)
    print(f"SHAP importance saved: {list(importance_sorted.keys())[:3]} (top 3)")

    # === Write model report ===
    report = {
        "winner": winner,
        "winner_version": version,
        "winner_run_id": winner_run_id,
        "cutoff_date": str(cutoff_date),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "xgboost": {k: round(v, 6) for k, v in xgb_metrics.items()},
        "lightgbm": {k: round(v, 6) for k, v in lgb_metrics.items()},
        "shap_top_features": list(importance_sorted.keys())[:5],
    }
    with open("artifacts/model_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print("Model report saved to artifacts/model_report.json")

    print("=== Training pipeline complete ===")
    print(f"Champion: {winner} v{version}")
    print(f"Load with: models:/gmv-forecaster@champion")


if __name__ == "__main__":
    main()
