# Phase 2: Model Training - Research

**Researched:** 2026-03-17
**Domain:** Quantile regression with XGBoost/LightGBM, temporal train/test split, MLflow 3.x experiment tracking and model registry, SHAP feature importance
**Confidence:** HIGH (all stack versions verified against PyPI; XGBoost and MLflow APIs verified against official documentation)

---

<phase_requirements>
## Phase Requirements

| ID | Description | Research Support |
|----|-------------|-----------------|
| MODEL-03 | XGBoost model trained with native quantile objective to produce p10/p50/p90 outputs in a single pass | XGBoost 3.x `reg:quantileerror` + `quantile_alpha=np.array([0.1,0.5,0.9])` confirmed; output shape is `(n_samples, 3)` |
| MODEL-04 | LightGBM trained as comparison candidate with quantile objective | LightGBM 4.6.0 `objective="quantile"` + separate `alpha` per quantile confirmed; three models required (one per quantile) |
| MODEL-05 | Winning model selected by MAPE on temporal hold-out split | Temporal split pattern using `campaign_start` date; `sklearn.metrics.mean_absolute_percentage_error` for MAPE; `TimeSeriesSplit` optional |
| MODEL-06 | Training experiments logged to MLflow; winning model registered to MLflow Model Registry as "Production" | MLflow 3.10.1 API: `log_model(name=...)`, `set_registered_model_alias("champion")` replaces deprecated stages |
| MODEL-07 | Hold-out MAPE and empirical coverage rate (pinball loss) documented and retrievable from MLflow | `sklearn.metrics.mean_pinball_loss` for pinball; empirical coverage computed manually; both logged as MLflow metrics |
</phase_requirements>

---

## Summary

Phase 2 consumes the `feature_vectors` table produced by Phase 1 (150,000 rows, 7 features, `log_gmv_proxy` target) and delivers a production-registered quantile regression model ready for Phase 3 to load. The training pipeline is not complex: load feature vectors, apply a temporal train/test split on `campaign_start`, train XGBoost and LightGBM quantile models, evaluate both on the hold-out set, and register the winner to MLflow.

The two most important library version shifts from the Phase 1 research document are: (1) XGBoost latest is 3.2.0 (not 2.1.4), but the quantile regression API (`reg:quantileerror`, `quantile_alpha`) is **unchanged** from 2.x to 3.x — the upgrade is safe and the breaking changes listed in 3.0 do not affect this project's code path; and (2) MLflow latest is 3.10.1, where the `log_model` API requires `name=` (not `artifact_path=`), and model registry **stages are deprecated** — use `set_registered_model_alias("champion")` instead of `transition_model_version_stage("Production")`.

There is one architectural asymmetry between the two candidate models: XGBoost 3.x can produce all three quantiles in a single model pass using `quantile_alpha=np.array([0.1, 0.5, 0.9])`, while LightGBM requires training three separate models (one per alpha). The MAPE comparison must therefore evaluate all three quantile outputs consistently: compare the p50 (median) prediction from each framework against the hold-out labels for the selection metric, then report pinball loss for all three quantiles as the calibration metric.

**Primary recommendation:** Pin XGBoost==3.2.0, LightGBM==4.6.0, MLflow==3.10.1, Optuna==4.8.0, SHAP==0.51.0. Use `set_registered_model_alias` with alias `"champion"` as the registry promotion mechanism. Never call `transition_model_version_stage`.

---

## Standard Stack

### Core

| Library | Version | Purpose | Why Standard |
|---------|---------|---------|--------------|
| xgboost | 3.2.0 | Primary quantile regression model | Native `reg:quantileerror` with `quantile_alpha` array; single-pass multi-quantile output; no quantile crossing workaround needed |
| lightgbm | 4.6.0 | Comparison candidate | Fast training; quantile objective; trains three models (one per quantile) for p10/p50/p90 |
| mlflow | 3.10.1 | Experiment tracking, model registry, artifact storage | Industry standard; autolog for XGBoost/LightGBM; local file backend for demo |
| scikit-learn | 1.6.1 | `mean_pinball_loss`, `mean_absolute_percentage_error`, `TimeSeriesSplit` | Already installed; provides all evaluation metrics for this phase |
| optuna | 4.8.0 | Bayesian hyperparameter search | Efficient for tree models; `XGBObjective` pattern with `trial.suggest_*`; integrates with MLflow via `optuna-integration` |
| shap | 0.51.0 | Feature importance for hold-out set | `TreeExplainer` works with bare XGBoost/LightGBM Booster objects; Phase 3 UI consumes these values |
| numpy | 2.4.3 | Array manipulation; `quantile_alpha` array | Already installed; XGBoost 3.2.0 is compatible with numpy 2.4.x and Python 3.13 |
| pandas | 2.3.3 | Feature vector loading from PostgreSQL | Already installed; `pd.read_sql` for loading `feature_vectors` table |

### Supporting

| Library | Version | Purpose | When to Use |
|---------|---------|---------|-------------|
| optuna-integration | latest | MLflow + Optuna callback | Use if running Optuna hyperparameter search and want per-trial MLflow logging |
| joblib | (transitive via sklearn) | Model serialization fallback | Only if MLflow artifact logging fails; prefer `mlflow.xgboost.log_model` |

### Alternatives Considered

| Instead of | Could Use | Tradeoff |
|------------|-----------|----------|
| XGBoost `reg:quantileerror` | sklearn `GradientBoostingRegressor(loss="quantile")` | sklearn approach trains one model per quantile, no multi-quantile support; slower |
| LightGBM three-model approach | CatBoost with `loss_function='Quantile:alpha=0.5'` | CatBoost is a valid third candidate but not in scope per REQUIREMENTS.md |
| MLflow local file tracking | DuckDB or SQLite backend | Local file tracking is zero-config; upgrade only if demo needs a persistent UI server |
| Optuna | GridSearchCV, RandomizedSearchCV | Optuna converges faster in fewer trials for tree hyperparameters |

**Installation (Phase 2 additions):**
```bash
pip install xgboost==3.2.0 lightgbm==4.6.0 mlflow==3.10.1 optuna==4.8.0 shap==0.51.0
```

**Version verification (performed 2026-03-17):**
```
xgboost:   3.2.0  (latest on PyPI)
lightgbm:  4.6.0  (latest on PyPI)
mlflow:    3.10.1 (latest on PyPI — was 3.1.4 in prior research; verify before pinning)
optuna:    4.8.0  (latest on PyPI — was 3.6.x in prior research)
shap:      0.51.0 (latest on PyPI)
numpy:     2.4.3  (installed in .venv; XGBoost 3.2.0 compatible)
```

---

## Architecture Patterns

### Recommended Project Structure

```
src/
├── features/
│   └── engineer.py          # Phase 1 output — import only, do not modify
├── training/
│   ├── loader.py            # Load feature_vectors from PostgreSQL -> pandas DataFrame
│   ├── split.py             # Temporal train/test split on campaign_start date
│   ├── train_xgboost.py     # XGBoost quantile model training + MLflow logging
│   ├── train_lightgbm.py    # LightGBM quantile model training + MLflow logging
│   ├── evaluate.py          # MAPE, pinball loss, empirical coverage computation
│   └── register.py          # Compare models, promote winner to MLflow registry
scripts/
└── train.py                 # Entry point: runs full pipeline end to end
artifacts/
├── niche_medians.json        # Phase 1 output — loaded by serving layer
└── model_report.json         # Hold-out metrics summary (written by Phase 2)
tests/
└── unit/
    └── test_training.py      # Unit tests for MODEL-03 through MODEL-07
```

### Pattern 1: XGBoost Multi-Quantile Training

**What:** Single XGBoost model produces p10, p50, p90 outputs simultaneously using `quantile_alpha` as a numpy array.

**When to use:** Always for XGBoost. This is the primary model.

```python
# Source: https://xgboost.readthedocs.io/en/stable/python/examples/quantile_regression.html
import numpy as np
import xgboost as xgb
import mlflow
import mlflow.xgboost

QUANTILE_ALPHA = np.array([0.1, 0.5, 0.9])

def train_xgboost(X_train, y_train, X_test, y_test, params=None):
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("gmv-forecaster-xgboost")

    default_params = {
        "objective": "reg:quantileerror",
        "tree_method": "hist",          # REQUIRED for quantile regression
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
        model.fit(X_train, y_train,
                  eval_set=[(X_test, y_test)],
                  verbose=False)

        # Predictions: shape (n_samples, 3) — columns are p10, p50, p90
        preds = model.predict(X_test)  # shape: (n_test, 3)
        assert preds.shape[1] == 3, "Expected 3 quantile outputs"

        # Log model — MLflow 3.x: use name= not artifact_path=
        mlflow.xgboost.log_model(model, name="xgboost-quantile")
        return model, run.info.run_id
```

**Critical:** `tree_method="hist"` is mandatory for quantile regression. The docs explicitly warn: "Do not use the `exact` tree method for quantile regression, otherwise the performance might drop."

### Pattern 2: LightGBM Three-Model Quantile Training

**What:** LightGBM has no native multi-quantile output — train three separate models, one per quantile.

**When to use:** For the comparison candidate. p50 MAPE is used for model selection.

```python
# Source: https://lightgbm.readthedocs.io/en/latest/Parameters.html#objective
import lightgbm as lgb
import mlflow
import mlflow.lightgbm

QUANTILE_ALPHAS = {"p10": 0.1, "p50": 0.5, "p90": 0.9}

def train_lightgbm(X_train, y_train, X_test, y_test, params=None):
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("gmv-forecaster-lightgbm")
    models = {}

    for q_name, alpha in QUANTILE_ALPHAS.items():
        with mlflow.start_run(run_name=f"lightgbm-{q_name}"):
            mlflow.lightgbm.autolog()
            lgb_params = {
                "objective": "quantile",
                "alpha": alpha,          # LightGBM uses alpha= not quantile_alpha=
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
            model.fit(X_train, y_train,
                      eval_set=[(X_test, y_test)])
            mlflow.lightgbm.log_model(model, name=f"lgbm-{q_name}")
            models[q_name] = model

    return models
```

### Pattern 3: Temporal Train/Test Split

**What:** Sort by `campaign_start` date and split at a cutoff point (not random split). Required by MODEL-05 to prevent data leakage.

**When to use:** Always. Random split on time-series data causes data leakage.

```python
# Sort feature_vectors by campaign_start (via JOIN with campaigns table)
import pandas as pd
from sqlalchemy import text
from src.db.session import engine

def load_and_split(test_fraction=0.2):
    query = text("""
        SELECT fv.*, c.campaign_start
        FROM feature_vectors fv
        JOIN campaigns c ON fv.campaign_id = c.id
        ORDER BY c.campaign_start
    """)
    df = pd.read_sql(query, engine)

    # Temporal cutoff: last test_fraction of rows by date
    cutoff_idx = int(len(df) * (1 - test_fraction))
    train_df = df.iloc[:cutoff_idx]
    test_df  = df.iloc[cutoff_idx:]

    FEATURE_COLS = [
        "log_subscriber_count", "engagement_rate_normalized",
        "posting_frequency_30d", "niche_encoded",
        "log_avg_product_price", "seasonality_index", "past_gmv_proxy"
    ]
    TARGET_COL = "log_gmv_proxy"

    return (
        train_df[FEATURE_COLS].values, train_df[TARGET_COL].values,
        test_df[FEATURE_COLS].values,  test_df[TARGET_COL].values
    )
```

### Pattern 4: MLflow 3.x Model Registration with Alias

**What:** Register model and promote using aliases. Model stages (`Production`, `Staging`) are **deprecated** in MLflow 2.9+ and not to be used.

**When to use:** After model selection — register the winner and set the `"champion"` alias.

```python
# Source: https://mlflow.org/docs/latest/ml/model-registry/workflow/
import mlflow
from mlflow import MlflowClient

MODEL_REGISTRY_NAME = "gmv-forecaster"

def register_champion(run_id: str, model_name: str = MODEL_REGISTRY_NAME, version: int = 1):
    """Register model from run and set champion alias."""
    client = MlflowClient()

    # Register model from the run's logged artifact
    model_uri = f"runs:/{run_id}/{model_name}"
    registered = mlflow.register_model(model_uri, MODEL_REGISTRY_NAME)

    # Promote using alias — NOT transition_model_version_stage()
    client.set_registered_model_alias(
        name=MODEL_REGISTRY_NAME,
        alias="champion",
        version=registered.version
    )
    print(f"Registered {MODEL_REGISTRY_NAME} v{registered.version} as champion")

def load_champion():
    """Load champion model for serving."""
    return mlflow.xgboost.load_model(f"models:/{MODEL_REGISTRY_NAME}@champion")
```

**NEVER use:** `client.transition_model_version_stage(name, version, stage="Production")` — deprecated as of MLflow 2.9, removed in MLflow 3.x.

### Pattern 5: Evaluation Metrics

**What:** Compute MAPE (model selection) and pinball loss (calibration reporting) on hold-out set.

```python
import numpy as np
from sklearn.metrics import mean_absolute_percentage_error, mean_pinball_loss

def evaluate_quantile_model(y_true_log, preds_log, quantile_alphas=[0.1, 0.5, 0.9]):
    """
    y_true_log: shape (n,) — log-scale GMV labels
    preds_log:  shape (n, 3) — XGBoost multi-quantile output (or stacked LightGBM)

    MAPE is computed on EXPONENTIATED values (dollars, not log-dollars).
    """
    y_true = np.expm1(y_true_log)            # inverse of np.log1p
    preds  = np.expm1(preds_log)             # shape (n, 3)

    p50_idx = 1  # column index for p50 in [p10, p50, p90]
    mape = mean_absolute_percentage_error(y_true, preds[:, p50_idx])

    # Pinball loss per quantile (measures calibration quality)
    pinball = {}
    for i, alpha in enumerate(quantile_alphas):
        pinball[f"pinball_p{int(alpha*100):02d}"] = mean_pinball_loss(
            y_true, preds[:, i], alpha=alpha
        )

    # Empirical coverage: fraction of true values falling within [p10, p90]
    coverage = np.mean((y_true >= preds[:, 0]) & (y_true <= preds[:, 2]))

    return {"mape": mape, "coverage_p10_p90": coverage, **pinball}
```

**Important:** Compute MAPE on exponentiated (dollar) values, not on log-scale values. Log-scale MAPE is not interpretable as a percentage of GMV dollars.

### Pattern 6: SHAP Feature Importance on Hold-Out Set

**What:** Compute SHAP values on hold-out set using the bare XGBoost model. Used by Phase 3 for UI display.

```python
# Source: https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html
import shap
import json

def compute_shap(model, X_test, feature_names):
    """
    model: XGBRegressor or LGBMRegressor (bare model, NOT inside a sklearn Pipeline)
    X_test: numpy array of hold-out features
    """
    # For multi-quantile XGBoost, TreeExplainer returns shap values per quantile
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    # Mean absolute SHAP per feature (global importance)
    if isinstance(shap_values, list):
        # Multi-output: average across quantiles
        shap_abs = np.mean([np.abs(sv) for sv in shap_values], axis=0)
    else:
        shap_abs = np.abs(shap_values)

    mean_shap = shap_abs.mean(axis=0)
    importance = dict(zip(feature_names, mean_shap.tolist()))
    importance_sorted = dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))

    # Save as artifact alongside model
    with open("artifacts/shap_importance.json", "w") as f:
        json.dump(importance_sorted, f, indent=2)

    return importance_sorted
```

**Critical:** Pass the **bare model object** to `shap.TreeExplainer`, never a sklearn `Pipeline` wrapper. If the model is wrapped in a `Pipeline`, SHAP will fail or produce incorrect values.

### Anti-Patterns to Avoid

- **Random train/test split on time-series data:** Always split temporally on `campaign_start`. Random splitting lets future data leak into training, producing optimistic MAPE.
- **Evaluating MAPE on log-scale labels:** MAPE on log-GMV measures error in log-dollars, not GMV percentage. Always `expm1` before computing MAPE.
- **Using `transition_model_version_stage` for Production promotion:** This is removed in MLflow 3.x. Use `set_registered_model_alias`.
- **Using `artifact_path=` in `log_model`:** MLflow 3.x requires `name=`. The old parameter raises an error.
- **Three separate XGBoost models for three quantiles:** XGBoost 3.x supports `quantile_alpha=np.array([0.1,0.5,0.9])` for a single model. Training three separate models wastes compute and introduces inconsistency.
- **Wrapping XGBoost/LightGBM in a sklearn Pipeline before SHAP:** SHAP's TreeExplainer cannot introspect through Pipeline wrappers. Store the bare model; apply preprocessing manually if needed.
- **SHAP on training data:** Compute SHAP on the hold-out set only. SHAP on training data reflects overfitting, not generalization.

---

## Don't Hand-Roll

| Problem | Don't Build | Use Instead | Why |
|---------|-------------|-------------|-----|
| Multi-quantile output | Three separate XGBoost models | `quantile_alpha=np.array([0.1,0.5,0.9])` in a single XGBRegressor | XGBoost handles quantile crossing internally in the native multi-quantile mode |
| Experiment tracking | Custom JSON log files | `mlflow.xgboost.autolog()` | autolog captures params, metrics, feature importance, and model artifacts automatically |
| Hyperparameter search | Manual grid loops | `optuna.create_study()` + `study.optimize()` | Bayesian search converges faster; Optuna-MLflow integration logs each trial automatically |
| Pinball loss computation | Custom numpy loop | `sklearn.metrics.mean_pinball_loss` | Handles edge cases; consistent with scikit-learn evaluation convention |
| MAPE computation | `np.mean(np.abs((y - p) / y))` | `sklearn.metrics.mean_absolute_percentage_error` | Handles zero-division, consistent API |
| Model artifact storage | `pickle.dump` / `joblib.dump` | `mlflow.xgboost.log_model(name=...)` | Stores model with signature, input example, and all metadata; loadable by URI in Phase 3 |

**Key insight:** The model registry in MLflow 3.x is the single source of truth for which model Phase 3 should load. Do not maintain a separate checkpoint file or environment variable pointing to a model path.

---

## Common Pitfalls

### Pitfall 1: Using `artifact_path=` with MLflow 3.x `log_model`

**What goes wrong:** `mlflow.xgboost.log_model(model, artifact_path="model")` raises a `TypeError` in MLflow 3.x because `artifact_path` was replaced by `name`.

**Why it happens:** All tutorials and Stack Overflow answers before 2025 use `artifact_path=`. MLflow 3.0 is a breaking change.

**How to avoid:** Always use `name=`: `mlflow.xgboost.log_model(model, name="xgboost-quantile")`.

**Warning signs:** `TypeError: log_model() got an unexpected keyword argument 'artifact_path'`.

### Pitfall 2: Using `transition_model_version_stage` for Production

**What goes wrong:** `client.transition_model_version_stage(name, version, stage="Production")` fails in MLflow 3.x — stages are removed.

**Why it happens:** Stages were the standard pattern before MLflow 2.9. Vast majority of existing MLflow tutorials use them.

**How to avoid:** Use `client.set_registered_model_alias(name, "champion", version)`. Load with `models:/name@champion`.

**Warning signs:** `MlflowException: Model registry stages have been removed.`

### Pitfall 3: Quantile Crossing in XGBoost Output

**What goes wrong:** `predictions[:, 0] > predictions[:, 1]` — the p10 prediction is higher than the p50 prediction for some rows. This violates the logical ordering requirement of MODEL-03.

**Why it happens:** The XGBoost documentation explicitly notes "quantile crossing can happen due to limitation in the algorithm." It is less common with the native multi-quantile training (`quantile_alpha` array) than with three separate models, but not impossible.

**How to avoid:** Add a post-processing clamp step and a unit test asserting `p10 <= p50 <= p90` for every prediction on the hold-out set.

**Post-processing fix:**
```python
preds = model.predict(X)                    # shape (n, 3)
preds[:, 0] = np.minimum(preds[:, 0], preds[:, 1])  # p10 <= p50
preds[:, 2] = np.maximum(preds[:, 2], preds[:, 1])  # p90 >= p50
```

**Unit test:**
```python
def test_quantile_ordering(model, X_test):
    preds = model.predict(X_test)
    assert np.all(preds[:, 0] <= preds[:, 1]), "p10 must be <= p50"
    assert np.all(preds[:, 1] <= preds[:, 2]), "p50 must be <= p90"
```

### Pitfall 4: MAPE Computed on Log-Scale Labels

**What goes wrong:** MAPE is 3% — looks excellent. But it is computed on `log_gmv_proxy` values, not actual dollar amounts. On the true dollar scale, MAPE may be 80-120% because log-scale differences are compressed.

**Why it happens:** The training target is `log_gmv_proxy`. Evaluating MAPE before `expm1` is trivial to overlook.

**How to avoid:** Always call `np.expm1` on both `y_true` and predictions before computing MAPE and pinball loss.

### Pitfall 5: SHAP Passed a sklearn Pipeline Instead of Bare Model

**What goes wrong:** `shap.TreeExplainer(pipeline)` raises `AssertionError` or `AttributeError` because SHAP cannot introspect the underlying tree structure through a Pipeline wrapper.

**Why it happens:** If preprocessing is embedded in a sklearn Pipeline alongside the model, the pipeline object is passed to SHAP instead of the model itself.

**How to avoid:** Keep the model as a standalone object. If preprocessing exists, apply it to `X_test` first, then pass the transformed array and the bare model to `TreeExplainer`.

### Pitfall 6: Temporal Split Done After Sorting by Index (Not Date)

**What goes wrong:** The `feature_vectors` table may have been populated in a non-chronological order. Splitting by row index produces a biased test set that includes earlier campaigns.

**Why it happens:** `pandas.iloc[cutoff:]` looks like a temporal split but depends on sort order.

**How to avoid:** Always `ORDER BY campaign_start` in the SQL query before splitting by index.

### Pitfall 7: LightGBM MAPE Comparison Uses Different Quantile Than XGBoost

**What goes wrong:** XGBoost p50 MAPE is compared against LightGBM p50 MAPE, but LightGBM was accidentally trained with `alpha=0.9` in the "median" model slot.

**Why it happens:** LightGBM trains three separate models; mislabeling is easy.

**How to avoid:** Use a dict keyed by quantile name: `{"p10": model_p10, "p50": model_p50, "p90": model_p90}`. Always assert `alpha` in the model params dict matches the intended quantile.

---

## Code Examples

Verified patterns from official sources:

### Complete Training Script Skeleton

```python
# scripts/train.py
import json
import numpy as np
import mlflow
from src.training.loader import load_and_split
from src.training.train_xgboost import train_xgboost
from src.training.train_lightgbm import train_lightgbm
from src.training.evaluate import evaluate_quantile_model
from src.training.register import register_champion

mlflow.set_tracking_uri("file:./mlruns")

def main():
    X_train, y_train, X_test, y_test = load_and_split(test_fraction=0.2)

    # Train XGBoost
    xgb_model, xgb_run_id = train_xgboost(X_train, y_train, X_test, y_test)
    xgb_preds = xgb_model.predict(X_test)           # shape (n_test, 3)
    xgb_metrics = evaluate_quantile_model(y_test, xgb_preds)

    # Train LightGBM
    lgb_models, lgb_run_id = train_lightgbm(X_train, y_train, X_test, y_test)
    lgb_preds = np.column_stack([
        lgb_models["p10"].predict(X_test),
        lgb_models["p50"].predict(X_test),
        lgb_models["p90"].predict(X_test),
    ])
    lgb_metrics = evaluate_quantile_model(y_test, lgb_preds)

    print(f"XGBoost MAPE: {xgb_metrics['mape']:.4f}")
    print(f"LightGBM MAPE: {lgb_metrics['mape']:.4f}")

    # Select winner by p50 MAPE
    if xgb_metrics["mape"] <= lgb_metrics["mape"]:
        print("Winner: XGBoost")
        winner_run_id = xgb_run_id
        winner_model_name = "xgboost-quantile"
        winner_metrics = xgb_metrics
    else:
        print("Winner: LightGBM")
        winner_run_id = lgb_run_id
        winner_model_name = "lgbm-p50"  # register p50 model; p10/p90 stored as separate artifacts
        winner_metrics = lgb_metrics

    # Register winner and set champion alias
    register_champion(winner_run_id, winner_model_name)

    # Write metrics report
    with open("artifacts/model_report.json", "w") as f:
        json.dump({
            "xgboost": xgb_metrics,
            "lightgbm": lgb_metrics,
            "winner": "xgboost" if xgb_metrics["mape"] <= lgb_metrics["mape"] else "lightgbm",
        }, f, indent=2)

if __name__ == "__main__":
    main()
```

### MLflow Log Model (MLflow 3.x Correct Syntax)

```python
# Source: https://mlflow.org/docs/latest/ml/mlflow-3/
# Correct for MLflow 3.x
mlflow.xgboost.log_model(model, name="xgboost-quantile")

# WRONG — raises TypeError in MLflow 3.x
# mlflow.xgboost.log_model(model, artifact_path="xgboost-quantile")
```

### Empirical Coverage Rate Computation

```python
def empirical_coverage(y_true, pred_p10, pred_p90):
    """
    Fraction of actual values that fall within [p10, p90] prediction interval.
    A well-calibrated 80% interval should have ~80% coverage.
    """
    in_interval = (y_true >= pred_p10) & (y_true <= pred_p90)
    return float(np.mean(in_interval))

# Expected: ~0.80 for a well-calibrated p10/p90 interval
# If coverage << 0.80: interval is too narrow (overconfident)
# If coverage >> 0.80: interval is too wide (underconfident)
```

---

## State of the Art

| Old Approach | Current Approach | When Changed | Impact |
|--------------|------------------|--------------|--------|
| `mlflow.xgboost.log_model(model, artifact_path="model")` | `mlflow.xgboost.log_model(model, name="model")` | MLflow 3.0 (2024) | Breaking — `artifact_path` raises `TypeError` in MLflow 3.x |
| `client.transition_model_version_stage("Production")` | `client.set_registered_model_alias("champion", version)` | MLflow 2.9 deprecated, 3.x removed | Breaking — stages removed entirely; load via `models:/name@champion` |
| XGBoost 2.1.4 | XGBoost 3.2.0 (2026-02-10) | Feb 2026 | Python 3.10+ required; `DevMemQuantileDMatrix` removed; quantile API unchanged |
| MLflow 3.1.4 | MLflow 3.10.1 (current as of 2026-03-17) | 2026 | API surface stable since 3.0; no new breaking changes in 3.1-3.10 |
| Optuna 3.6 | Optuna 4.8.0 | 2025 | Major version bump; verify study API if using advanced Optuna features |
| `mlflow.start_run()` required for `log_model` | `log_model` standalone (no run context required) | MLflow 3.0 | `log_model` can now be called outside a run; autolog still works within a run |

**Deprecated/outdated:**
- `mlflow.xgboost.log_model(artifact_path=...)`: removed in MLflow 3.0 — use `name=`
- `client.transition_model_version_stage`: removed in MLflow 3.x — use `set_registered_model_alias`
- XGBoost `DevMemQuantileDMatrix`: removed in XGBoost 3.0 — use `QuantileDMatrix`
- `mlflow.xgboost.autolog(every_n_iter=...)` with TF-style parameter: not applicable to XGBoost; XGBoost autolog logs per-round via `evals` parameter

---

## Open Questions

1. **LightGBM model registration when XGBoost wins**
   - What we know: If XGBoost wins, the three LightGBM models are in MLflow but not promoted. Phase 3 only loads the champion. MAPE on p50 is the selection metric.
   - What's unclear: Whether Phase 3 serving layer needs LightGBM p10/p90 models as fallback, or only the XGBoost model.
   - Recommendation: Register only the XGBoost multi-quantile model to the registry. The LightGBM runs stay as experiments. Phase 3 design decision.

2. **Optuna 4.x breaking changes from 3.6**
   - What we know: Optuna 4.0 was a major version bump. The basic `create_study` / `study.optimize` API is stable.
   - What's unclear: Whether any callbacks or Optuna-MLflow integration utilities changed between 3.6 and 4.8.
   - Recommendation: If hyperparameter search is scoped as optional, implement basic Optuna support first without the MLflow integration callback. Add `optuna-integration` only if needed.

3. **SHAP 0.51.0 with XGBoost 3.2.0 multi-output models**
   - What we know: `TreeExplainer` works with XGBoost and LightGBM. Multi-output XGBoost (three quantiles) returns a list of SHAP value arrays — one per output.
   - What's unclear: Whether SHAP 0.51.0 handles the multi-quantile output cleanly or requires the user to select one output column.
   - Recommendation: Compute SHAP values for the p50 output (index 1) only for Phase 3 UI display. Averaging across quantiles is valid but not necessary for the demo.

---

## Validation Architecture

### Test Framework

| Property | Value |
|----------|-------|
| Framework | pytest 8.4.2 |
| Config file | `pytest.ini` (Phase 1 created this) |
| Quick run command | `pytest tests/unit/test_training.py -x -q` |
| Full suite command | `pytest tests/ -x -q` |

### Phase Requirements to Test Map

| Req ID | Behavior | Test Type | Automated Command | File Exists? |
|--------|----------|-----------|-------------------|-------------|
| MODEL-03 | XGBoost model output has shape `(n, 3)` for `quantile_alpha=[0.1,0.5,0.9]` | unit | `pytest tests/unit/test_training.py::test_xgboost_output_shape -x` | Wave 0 |
| MODEL-03 | XGBoost predictions satisfy `p10 <= p50 <= p90` for all rows | unit | `pytest tests/unit/test_training.py::test_quantile_ordering -x` | Wave 0 |
| MODEL-04 | LightGBM p50 model trained with `alpha=0.5` produces 1D predictions | unit | `pytest tests/unit/test_training.py::test_lightgbm_p50_output -x` | Wave 0 |
| MODEL-05 | Temporal split preserves date ordering (no future data in train set) | unit | `pytest tests/unit/test_training.py::test_temporal_split_ordering -x` | Wave 0 |
| MODEL-05 | MAPE is computed on exponentiated (dollar) values, not log-scale | unit | `pytest tests/unit/test_training.py::test_mape_computed_on_dollars -x` | Wave 0 |
| MODEL-06 | MLflow run is created and contains at least one metric | integration | `pytest tests/unit/test_training.py::test_mlflow_run_created -x` | Wave 0 |
| MODEL-06 | Model registered to MLflow Model Registry has `"champion"` alias | integration | `pytest tests/unit/test_training.py::test_mlflow_champion_alias -x` | Wave 0 |
| MODEL-07 | `evaluate_quantile_model` returns keys: `mape`, `coverage_p10_p90`, `pinball_p10`, `pinball_p50`, `pinball_p90` | unit | `pytest tests/unit/test_training.py::test_evaluate_metric_keys -x` | Wave 0 |

### Sampling Rate

- **Per task commit:** `pytest tests/unit/test_training.py -x -q`
- **Per wave merge:** `pytest tests/ -x -q`
- **Phase gate:** Full suite green before `/gsd:verify-work`

### Wave 0 Gaps

- [ ] `tests/unit/test_training.py` — covers MODEL-03 through MODEL-07 (all 8 test cases above)
- [ ] `tests/unit/conftest.py` or addition to `tests/conftest.py` — fixture for minimal synthetic feature matrix `(50, 7)` for model training tests (avoids PostgreSQL dependency in unit tests)
- [ ] `src/training/__init__.py` — makes training module importable
- [ ] Framework install: `pip install xgboost==3.2.0 lightgbm==4.6.0 mlflow==3.10.1 optuna==4.8.0 shap==0.51.0` — not yet installed in `.venv`

---

## Sources

### Primary (HIGH confidence)

- XGBoost 3.2.0 quantile regression docs: https://xgboost.readthedocs.io/en/stable/python/examples/quantile_regression.html — `reg:quantileerror`, `quantile_alpha` array, `tree_method="hist"` requirement, output shape, quantile crossing warning, QuantileDMatrix optional
- XGBoost 3.0.0 breaking changes: https://xgboost.readthedocs.io/en/latest/changes/v3.0.0.html — quantile API unchanged; `DevMemQuantileDMatrix` removed; Python 3.10+ required
- MLflow 3.x migration guide: https://mlflow.org/docs/latest/ml/mlflow-3/ — `name=` replaces `artifact_path=` in `log_model`; models are first-class entities
- MLflow model registry workflow: https://mlflow.org/docs/latest/ml/model-registry/workflow/ — `set_registered_model_alias` pattern; stage deprecation confirmed; `models:/name@alias` URI format
- MLflow XGBoost autolog: https://mlflow.org/docs/latest/python_api/mlflow.xgboost.html — compatible with XGBoost 2.1.0 through 3.2.0; logs params, metrics, feature importance, model
- LightGBM 4.6.0 objective parameter: https://lightgbm.readthedocs.io/en/latest/Parameters.html#objective — `objective="quantile"`, `alpha=` parameter
- scikit-learn 1.6.1 `mean_pinball_loss`: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_pinball_loss.html — available and stable
- PyPI version verification (2026-03-17): xgboost 3.2.0, lightgbm 4.6.0, mlflow 3.10.1, optuna 4.8.0, shap 0.51.0 — all confirmed via `pip index versions`

### Secondary (MEDIUM confidence)

- SHAP TreeExplainer with XGBoost: https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html — verified from training knowledge; multi-output handling confirmed conceptually but not via live doc fetch
- XGBoost 3.2.0 + numpy 2.4.3 + Python 3.13 compatibility: confirmed Python 3.13 support in XGBoost 3.2.0 via PyPI; numpy 2.4 compatibility inferred from numpy 2.x support trend but not explicitly verified in release notes

### Tertiary (LOW confidence — needs validation on first use)

- Optuna 4.x breaking changes from 3.6: major version bump implies potential API changes; verify `study.optimize` and callback patterns before using advanced Optuna features
- SHAP 0.51.0 behavior with XGBoost multi-quantile output: test on actual model before asserting behavior in Phase 3 UI

---

## Metadata

**Confidence breakdown:**

- Standard stack (versions): HIGH — all versions verified against PyPI on 2026-03-17
- XGBoost quantile API: HIGH — verified against official XGBoost 3.2.0 documentation
- MLflow 3.x log_model / registry API: HIGH — verified against official MLflow 3.x documentation; alias pattern confirmed
- Architecture patterns: HIGH — derived directly from verified API documentation and project Phase 1 context
- Pitfalls: HIGH — derived from official doc caveats (quantile crossing, tree_method requirement) and verified breaking changes (MLflow stages removed, artifact_path removed)
- SHAP multi-output behavior: MEDIUM — conceptually sound, verify on first run

**Research date:** 2026-03-17
**Valid until:** 2026-04-17 (30 days — stack is stable; MLflow and Optuna are fast-moving but breaking changes already incorporated)
**Key version shifts from Phase 1 research document:**
- XGBoost: 2.1.4 (Phase 1 note) -> 3.2.0 (current) — quantile API unchanged, safe to upgrade
- MLflow: 3.1.4 (Phase 1 note) -> 3.10.1 (current) — `log_model` API changes already documented; no new breaking changes in 3.1-3.10
- Optuna: 3.6 (prior research) -> 4.8.0 (current) — validate before using advanced features
- numpy: 1.26 concern (Phase 1 note) -> 2.4.3 installed in .venv; XGBoost 3.2.0 is compatible
