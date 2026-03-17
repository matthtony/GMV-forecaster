# Architecture Patterns

**Domain:** Influencer GMV Forecasting ML System
**Researched:** 2026-03-17
**Confidence:** HIGH (well-established ML system patterns; stack is mature and standard)

---

## Recommended Architecture

The system has five distinct layers arranged as a pipeline. Data moves forward through the pipeline; predictions are served back to users via API and UI.

```
[External APIs / Datasets]
        |
        v
[Data Ingestion Layer]
        |
        v
[PostgreSQL — Creator Profiles + Campaign History]
        |
        v
[Feature Engineering Layer]
        |
        v
[Feature Store (PostgreSQL feature_vectors table)]
        |
        v
[Model Training Pipeline — XGBoost/LightGBM + MLflow]
        |
        v
[Model Registry — MLflow]
        |
        v
[Model Serving — FastAPI]
        |
        v
[Frontend UI — Live lookup / Manual input]
```

---

## Component Boundaries

| Component | Responsibility | Communicates With |
|-----------|---------------|-------------------|
| Data Ingestion | Fetch raw creator metrics from YouTube Data API v3, Reddit PRAW, Modash; load static datasets (Amazon affiliate, Kaggle) | PostgreSQL (writes raw creator + campaign rows) |
| PostgreSQL | Persist raw creator profiles, campaign history, engineered feature vectors, model run metadata (via MLflow backend store) | Feature Engineering (reads), Model Serving (reads feature vectors), MLflow (metadata) |
| Feature Engineering | Transform raw creator metrics into model-ready numeric features; write feature vectors to DB | PostgreSQL (reads raw, writes feature_vectors) |
| Model Training Pipeline | Load feature vectors, run train/val splits, fit XGBoost/LightGBM quantile models, log params/metrics/artifacts to MLflow | PostgreSQL (reads feature_vectors), MLflow (writes runs + artifacts) |
| MLflow Tracking + Registry | Track experiments, compare runs, promote best model to "Production" stage in Model Registry | Model Training Pipeline (receives logs), Model Serving (provides model artifact) |
| FastAPI Serving | Load production model from MLflow Registry on startup; accept creator handle or manual metrics; run feature engineering inline; return p10/p50/p90 JSON | MLflow Registry (reads model), PostgreSQL (reads/writes creator cache), Feature Engineering module (calls) |
| Frontend UI | Two-mode input form: live handle lookup (calls FastAPI enrichment endpoint) or manual metric entry; displays confidence intervals | FastAPI (HTTP requests) |

---

## Data Flow: Creator Metrics → Features → Predictions

### Batch path (training time)

```
1. Ingestion scripts pull creator metrics from YouTube API / PRAW / Modash
   → store in PostgreSQL: creators table (raw metrics)

2. Ingestion scripts load Amazon affiliate / Kaggle campaign CSVs
   → store in PostgreSQL: campaigns table (GMV ground truth proxies)

3. Feature Engineering joins creators + campaigns
   → computes derived features (engagement_rate, posting_frequency_30d,
      niche_category_encoded, avg_product_price, audience_demo_index,
      seasonality_index, gmv_proxy_per_1k_followers)
   → writes to PostgreSQL: feature_vectors table (one row per creator-campaign)

4. Training script reads feature_vectors
   → fits XGBoost/LightGBM with quantile objective (alpha=[0.1, 0.5, 0.9])
   → logs to MLflow: params, RMSE/MAPE, feature importances, model artifact
   → promotes best run to MLflow Model Registry "Production" stage
```

### Online path (inference time)

```
1. User inputs creator handle in UI
   → UI calls FastAPI POST /enrich/{handle}
   → FastAPI calls YouTube API / PRAW to fetch live metrics
   → FastAPI runs inline feature engineering (same functions as batch path)
   → FastAPI runs model.predict() → returns {p10, p50, p90}
   → FastAPI caches creator metrics in PostgreSQL: creator_cache table

2. User inputs manual metrics in UI
   → UI calls FastAPI POST /predict
   → FastAPI runs inline feature engineering on provided values
   → FastAPI runs model.predict() → returns {p10, p50, p90}
   (no caching — no canonical creator identity)

3. FastAPI loads model from MLflow Registry at startup
   → mlflow.pyfunc.load_model("models:/gmv-forecaster/Production")
   → model held in memory for request lifetime
```

**Critical constraint:** Feature engineering logic MUST be a shared module used by both batch training and online inference. Divergence between training features and serving features is the most common cause of prediction drift. Define feature computation once in `src/features/engineer.py`, import in both contexts.

---

## PostgreSQL Schema Considerations

### Core tables

**`creators`** — raw creator profiles, refreshed by ingestion
```sql
CREATE TABLE creators (
    id              SERIAL PRIMARY KEY,
    platform        VARCHAR(20) NOT NULL,         -- 'youtube' | 'reddit' | 'modash'
    handle          VARCHAR(255) NOT NULL,
    display_name    VARCHAR(255),
    subscriber_count    BIGINT,
    avg_views_30d       BIGINT,
    avg_engagement_rate NUMERIC(6,4),             -- likes+comments / views
    posting_frequency_30d INTEGER,
    niche_category      VARCHAR(100),
    audience_age_18_34  NUMERIC(5,2),             -- % share
    audience_female_pct NUMERIC(5,2),
    top_country         VARCHAR(5),
    fetched_at      TIMESTAMPTZ DEFAULT now(),
    UNIQUE (platform, handle)
);
```

**`campaigns`** — historical campaign records (from public datasets)
```sql
CREATE TABLE campaigns (
    id              SERIAL PRIMARY KEY,
    creator_id      INTEGER REFERENCES creators(id),
    campaign_start  DATE,
    campaign_end    DATE,
    product_category VARCHAR(100),
    avg_product_price NUMERIC(10,2),
    gmv_usd         NUMERIC(14,2),               -- ground truth (proxy)
    source          VARCHAR(50),                 -- 'amazon_affiliate' | 'kaggle_*'
    created_at      TIMESTAMPTZ DEFAULT now()
);
```

**`feature_vectors`** — engineered, model-ready features (rebuilt on each ingestion run)
```sql
CREATE TABLE feature_vectors (
    id              SERIAL PRIMARY KEY,
    campaign_id     INTEGER REFERENCES campaigns(id),
    -- engineered features
    log_subscriber_count    NUMERIC(10,4),
    engagement_rate         NUMERIC(6,4),
    posting_frequency_30d   INTEGER,
    niche_encoded           INTEGER,             -- label-encoded
    log_avg_product_price   NUMERIC(10,4),
    audience_demo_index     NUMERIC(6,4),
    seasonality_index       NUMERIC(6,4),
    gmv_proxy_per_1k        NUMERIC(10,4),
    -- labels
    log_gmv_usd             NUMERIC(10,4),       -- target (log-transformed for regression)
    engineered_at           TIMESTAMPTZ DEFAULT now()
);
```

**`creator_cache`** — live lookup cache for serving layer
```sql
CREATE TABLE creator_cache (
    platform    VARCHAR(20) NOT NULL,
    handle      VARCHAR(255) NOT NULL,
    raw_metrics JSONB NOT NULL,                  -- flexible, stores whatever API returns
    cached_at   TIMESTAMPTZ DEFAULT now(),
    PRIMARY KEY (platform, handle)
);
```

**Schema note:** Log-transform `subscriber_count`, `avg_product_price`, and the GMV target before model training. These variables are log-normally distributed in influencer populations. Storing the log-transformed versions in `feature_vectors` avoids recomputing at training time and makes the feature set explicit.

---

## MLflow Integration Pattern

### Experiment tracking during training

```python
import mlflow
import mlflow.xgboost

mlflow.set_tracking_uri("postgresql://user:pass@localhost/mlflow")
mlflow.set_experiment("gmv-forecaster")

with mlflow.start_run():
    mlflow.log_params({"n_estimators": 500, "learning_rate": 0.05, "alpha": 0.5})
    model.fit(X_train, y_train)
    mlflow.log_metric("val_mape", mape)
    mlflow.xgboost.log_model(model, "model", registered_model_name="gmv-forecaster")
```

Train three separate models: one per quantile (alpha=0.1, 0.5, 0.9). Bundle them as a single pyfunc wrapper that returns all three outputs. This keeps the serving interface clean — one model load, one predict call returns `{p10, p50, p90}`.

### Model Registry lifecycle

```
None → Staging (after training run)
Staging → Production (manual promotion after validation)
Production → Archived (when new Production is set)
```

FastAPI loads `models:/gmv-forecaster/Production` at startup. To deploy a new model version, promote in MLflow UI — no FastAPI restart required if using `mlflow.pyfunc.load_model` with lazy reload on each request (acceptable at demo scale).

### MLflow backend store

Use PostgreSQL as the MLflow backend store (not the default local SQLite). This keeps all persistence in one place for the demo. Set via `MLFLOW_TRACKING_URI=postgresql://...` environment variable.

```
mlflow server \
  --backend-store-uri postgresql://user:pass@localhost/mlflow \
  --default-artifact-root ./mlflow-artifacts \
  --host 0.0.0.0 --port 5000
```

---

## FastAPI Serving Structure

```
src/
  api/
    main.py          # FastAPI app, lifespan: load model from MLflow on startup
    routes/
      predict.py     # POST /predict  (manual metric input)
      enrich.py      # POST /enrich/{platform}/{handle}  (live lookup + predict)
      health.py      # GET /health  (model version, last loaded)
    schemas.py       # Pydantic request/response models
  features/
    engineer.py      # Shared feature engineering — used by training AND serving
  model/
    loader.py        # MLflow model load, caching handle
  ingestion/
    youtube.py       # YouTube Data API v3 client
    reddit.py        # PRAW Reddit client
    modash.py        # Modash API client
  training/
    train.py         # Training script
    evaluate.py      # MAPE, coverage (p10-p90 interval hit rate)
```

### Key API contracts

**POST /predict** — manual input
```json
Request:  { "subscriber_count": 500000, "engagement_rate": 0.032, ... }
Response: { "p10": 4200, "p50": 11500, "p90": 28000, "model_version": "3" }
```

**POST /enrich/{platform}/{handle}** — live lookup
```json
Response: {
  "creator": { "handle": "...", "subscriber_count": 500000, ... },
  "forecast": { "p10": 4200, "p50": 11500, "p90": 28000 }
}
```

---

## Suggested Build Order (Dependencies Drive Sequence)

| Order | Component | Why This Position | Blocks |
|-------|-----------|-------------------|--------|
| 1 | PostgreSQL schema + migrations | Everything persists here; must exist before any data flows | Ingestion, Feature store, MLflow backend |
| 2 | Data Ingestion (static datasets first) | Amazon/Kaggle CSVs give immediate training data without API rate limits | Feature engineering |
| 3 | Feature Engineering module (`engineer.py`) | Shared by training AND serving — define once before either consumes it | Model Training, FastAPI serving |
| 4 | Model Training + MLflow | Requires feature vectors to exist; produces the artifact serving needs | FastAPI |
| 5 | FastAPI serving layer | Requires trained model in MLflow Registry | UI |
| 6 | Frontend UI | Requires FastAPI endpoints to be stable | — |
| 7 | Live API Ingestion (YouTube, Reddit, Modash) | Adds live lookup capability; not required for core demo to function | Enrich endpoint |

**Rationale:** The feature engineering module (step 3) is the highest-leverage early investment. Getting it correct before training prevents the training-serving skew pitfall. The static dataset path (steps 1-5) should be a fully working demo before adding live API enrichment (step 7) — live lookups are additive, not foundational.

---

## Anti-Patterns to Avoid

### Anti-Pattern 1: Training-Serving Feature Skew
**What:** Feature computation written twice — once in the training notebook, once in FastAPI. Implementations diverge silently.
**Why bad:** Model sees different feature distributions at inference than at training. Predictions degrade in unpredictable ways.
**Instead:** `src/features/engineer.py` is the single source of truth. Training script imports it. FastAPI imports it. Tests validate both paths produce identical output for the same input.

### Anti-Pattern 2: Storing Raw API Responses Directly as Features
**What:** Passing raw JSON from YouTube API directly into the model without normalization.
**Why bad:** API response shapes change; subscriber counts span 5+ orders of magnitude and break tree models when not log-transformed; missing fields raise exceptions in production.
**Instead:** Explicit schema mapping in `engineer.py`. Handle missing values with documented defaults. Log-transform skewed numeric fields before storing in `feature_vectors`.

### Anti-Pattern 3: Three Separate Model Files for Three Quantiles
**What:** Training three models and storing as three separate MLflow artifacts. Serving layer loads three models.
**Why bad:** Adds deployment complexity (three model versions to keep in sync), increases startup time, and pollutes the Model Registry.
**Instead:** Wrap all three quantile models in a single `mlflow.pyfunc.PythonModel` that returns `{p10, p50, p90}` from one `predict()` call. Register as a single model named `gmv-forecaster`.

### Anti-Pattern 4: SQLite for MLflow in Demo
**What:** Using MLflow's default local SQLite backend store.
**Why bad:** Works locally, silently breaks when running MLflow server as a separate process (file locking). PostgreSQL is already in the stack.
**Instead:** Point MLflow backend store at the existing PostgreSQL instance from day one.

---

## Scalability Considerations

This is a demo system. Scale decisions are irrelevant at demo scope, but the architecture does not preclude scaling.

| Concern | Demo (1-100 requests) | If Productionized |
|---------|----------------------|-------------------|
| Model serving | Load model into FastAPI process memory | Add model server (BentoML, Seldon, or SageMaker endpoint) |
| Feature computation | Inline in FastAPI request | Precompute and cache in feature store |
| Training | Manual script run | Airflow or Prefect DAG on schedule |
| Database | Single PostgreSQL instance | Read replicas for serving layer |
| API rate limits | Cache creator metrics in `creator_cache` table with TTL | Async background refresh |

---

## Sources

- MLflow documentation: https://mlflow.org/docs/latest/model-registry.html (MEDIUM confidence — verified against training knowledge; web access unavailable)
- FastAPI lifespan documentation: https://fastapi.tiangolo.com/advanced/events/ (MEDIUM confidence)
- XGBoost quantile regression: https://xgboost.readthedocs.io/en/stable/tutorials/quantile_regression.html (HIGH confidence — XGBoost native quantile support added in v2.0, confirmed stable)
- LightGBM quantile regression: objective="quantile", alpha parameter (HIGH confidence — long-stable feature)
- MLflow PostgreSQL backend: https://mlflow.org/docs/latest/tracking/backend-stores.html (MEDIUM confidence)
- Architecture patterns for ML systems: "Designing Machine Learning Systems" (Chip Huyen, O'Reilly 2022) — training/serving skew section (HIGH confidence)
