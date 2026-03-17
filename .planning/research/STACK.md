# Technology Stack

**Project:** GMV Forecaster (Influencer/Creator GMV Forecasting ML System)
**Researched:** 2026-03-17
**Confidence note:** External web tools (WebSearch, WebFetch, Bash) were unavailable during this research session. Version numbers are drawn from training knowledge (cutoff August 2025) and flagged with confidence levels. Verify all versions against PyPI before pinning in requirements.txt.

---

## Recommended Stack

### Data Ingestion Layer

| Technology | Version | Purpose | Why |
|------------|---------|---------|-----|
| PRAW | `^7.7` | Reddit creator data ingestion | Official Reddit API wrapper; asyncpraw available but sync PRAW is simpler for batch ingestion. Mature, well-documented. |
| google-api-python-client | `^2.120` | YouTube Data API v3 calls | Google's official Python client; handles auth, quota management, pagination. Use `youtube.channels().list()` and `youtube.videos().list()`. |
| google-auth-oauthlib | `^1.2` | OAuth2 flow for YouTube API | Required companion to google-api-python-client for service-account or OAuth credentials. |
| httpx | `^0.27` | Modash REST API calls | Modern async-capable HTTP client. Modash has no official Python SDK; call their REST API directly. httpx preferred over requests for future async compatibility. |
| tenacity | `^8.3` | Retry logic for all API calls | Rate limits from YouTube/Reddit/Modash require exponential backoff. tenacity is the standard retry library in the Python ecosystem. |

**Modash note:** Modash does not have a public self-serve API — access requires a paid plan and API key provisioned by their sales team. For the demo, build the Modash ingestion module as a stub that reads from a JSON fixture file. The interface should mirror what a live Modash response looks like so it can be swapped in later. Confidence: MEDIUM (Modash API availability subject to commercial agreement).

---

### Feature Engineering

| Technology | Version | Purpose | Why |
|------------|---------|---------|-----|
| pandas | `^2.2` | Tabular data manipulation, feature construction | Industry standard for tabular ML. Version 2.x uses the Copy-on-Write model by default in 2.2+; avoids silent mutation bugs. |
| numpy | `^1.26` | Numerical operations, array math | pandas dependency; also used directly for quantile math and array operations. Pin to 1.x series for broadest compatibility with scikit-learn/XGBoost. |
| scikit-learn | `^1.5` | Preprocessing pipelines, StandardScaler, OrdinalEncoder, train/test split, cross-validation | The `Pipeline` and `ColumnTransformer` primitives are essential for reproducible feature engineering. Use sklearn pipelines to wrap the full preprocessing + model chain so MLflow can serialize the whole thing as a single artifact. |
| category_encoders | `^2.6` | Target encoding for high-cardinality categoricals (niche, country) | Better than one-hot for high-cardinality features that correlate with the target. scikit-learn's built-in OrdinalEncoder is fine for low-cardinality; use category_encoders for niche/category columns with many unique values. |

**Feature list to engineer from raw ingestion:**
- `follower_count` (log-transformed)
- `engagement_rate` = (likes + comments) / reach
- `posting_frequency_30d`
- `niche_category` (encoded)
- `avg_product_price_usd` (from Amazon affiliate dataset)
- `audience_demo_18_34_pct`
- `seasonality_index` (month-of-year sine/cosine encoding)
- `past_gmv_proxy` (from Amazon affiliate/Kaggle data)
- `platform` (YouTube / Reddit / TikTok — one-hot)

---

### Model Training

| Technology | Version | Purpose | Why |
|------------|---------|---------|-----|
| xgboost | `^2.0` | Primary gradient boosting model | XGBoost 2.0 introduced native quantile regression via `objective="reg:quantileerror"` with the `quantile_alpha` parameter. This is the cleanest path to p10/p50/p90 without wrapping. Faster than 1.x on CPU for tabular data. |
| lightgbm | `^4.3` | Alternative / ensemble candidate | LightGBM supports quantile loss natively via `objective="quantile"` + `alpha=`. Trains faster than XGBoost on large datasets. Keep both; run an experiment comparing them; pick whichever wins on holdout MAPE. |
| scikit-learn | `^1.5` | (see above) Cross-validation, metrics | `mean_absolute_percentage_error`, `mean_pinball_loss` (for quantile evaluation) are both in sklearn.metrics. |
| optuna | `^3.6` | Hyperparameter tuning | Bayesian optimization; integrates with MLflow via `optuna-integration`. Preferred over GridSearchCV for tree models with many hyperparameters. |

**Quantile regression implementation pattern:**

For XGBoost 2.0+:
```python
import xgboost as xgb

models = {}
for q, alpha in [("p10", 0.1), ("p50", 0.5), ("p90", 0.9)]:
    models[q] = xgb.XGBRegressor(
        objective="reg:quantileerror",
        quantile_alpha=alpha,
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
    )
    models[q].fit(X_train, y_train)
```

For LightGBM:
```python
import lightgbm as lgb

models = {}
for q, alpha in [("p10", 0.1), ("p50", 0.5), ("p90", 0.9)]:
    models[q] = lgb.LGBMRegressor(
        objective="quantile",
        alpha=alpha,
        n_estimators=500,
        learning_rate=0.05,
    )
    models[q].fit(X_train, y_train)
```

Train three separate models per algorithm (one per quantile). Log all six as MLflow runs under the same experiment.

---

### Experiment Tracking

| Technology | Version | Purpose | Why |
|------------|---------|---------|-----|
| mlflow | `^2.13` | Experiment tracking, model registry, artifact storage | Industry standard for Python ML experiments. Self-hosted with SQLite backend for demo simplicity (no extra infrastructure). Tracks: params, metrics (MAPE, pinball loss per quantile), feature importance plots, serialized model artifacts. |
| mlflow[extras] | — | Built-in XGBoost and LightGBM autolog | `mlflow.xgboost.autolog()` and `mlflow.lightgbm.autolog()` capture all params/metrics automatically. Enable before training loop. |

**MLflow setup for demo (SQLite backend, local artifact store):**
```python
import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("gmv-forecaster")
mlflow.xgboost.autolog()
```

Run `mlflow ui --backend-store-uri sqlite:///mlflow.db` to view the UI. No server required for demo.

---

### Model Serving

| Technology | Version | Purpose | Why |
|------------|---------|---------|-----|
| fastapi | `^0.111` | REST API serving predictions | Best-in-class Python async web framework. Automatic OpenAPI docs at `/docs` make the demo self-documenting. Pydantic validation is built in. |
| uvicorn | `^0.30` | ASGI server for FastAPI | Standard uvicorn is the correct pairing for FastAPI. Use `uvicorn[standard]` for websocket support (not needed here, but no cost). |
| pydantic | `^2.7` | Request/response validation | FastAPI 0.100+ uses Pydantic v2 natively. Pydantic v2 is 5-50x faster than v1 for validation due to Rust core. Do not use Pydantic v1. |

**API endpoint design:**

```
POST /predict
  Body: CreatorInput (handle OR manual metrics)
  Response: GMVForecast { p10, p50, p90, currency, confidence_note }

GET /creator/{handle}
  Response: CreatorProfile (fetched live from YouTube/Reddit)

GET /health
  Response: { status: "ok", model_version: "..." }
```

**Model loading pattern:** Load the trained sklearn Pipeline (which wraps preprocessing + XGBoost) from MLflow model registry at startup. Cache in module-level variable. Do not reload per request.

```python
import mlflow.sklearn

model = mlflow.sklearn.load_model("models:/gmv-forecaster/Production")
```

---

### Storage

| Technology | Version | Purpose | Why |
|------------|---------|---------|-----|
| PostgreSQL | `^16` | Creator profiles, ingestion cache, prediction log | Relational structure fits this domain well (creator → campaigns → predictions). Version 16 is the current stable release. Use locally via Docker for demo. |
| SQLAlchemy | `^2.0` | ORM + connection management | SQLAlchemy 2.0 async support via `asyncpg` is the modern pattern. For a sync demo, use the standard sync engine with `psycopg2`. Version 2.0 is a breaking change from 1.4 — use 2.0 patterns (not legacy `Query` API). |
| psycopg2-binary | `^2.9` | PostgreSQL driver | Binary wheel for demo convenience. Use `psycopg2` (non-binary) in production. |
| alembic | `^1.13` | Database migrations | Pairs with SQLAlchemy. Manage schema changes as migration scripts from day one, even for demo — avoids manual `DROP TABLE` cycles. |

**Core schema (simplified):**
```sql
creator_profiles (id, platform, handle, follower_count, engagement_rate, niche, fetched_at)
predictions      (id, creator_id, p10, p50, p90, model_version, predicted_at)
ingestion_cache  (id, creator_handle, platform, raw_json, cached_at)
```

---

### Demo UI

**Recommendation: Streamlit `^1.35`**

| Technology | Version | Purpose | Why |
|------------|---------|---------|-----|
| Streamlit | `^1.35` | Interactive demo frontend | Zero JavaScript required. `st.text_input`, `st.number_input`, and `st.metric` cover the entire UI spec. Ships in minutes. The p10/p50/p90 display as a chart (`st.bar_chart` or `plotly`) reads cleanly to a non-technical audience. Runs as a separate process alongside FastAPI. |

**Why not Gradio:** Gradio is optimized for model demos with fixed input schemas (image, audio, text). A creator lookup flow with dynamic fields, live API calls, and tabular output is better served by Streamlit's layout primitives.

**Why not React:** Frontend build tooling (Vite, bundlers, TypeScript) adds ~1-2 days of setup with no demonstration value for an ML demo. Streamlit delivers a polished-enough result in hours.

**UI flow:**
1. User selects input mode: "Handle Lookup" or "Manual Entry"
2. Handle Lookup: enters `@username` + platform → FastAPI calls YouTube/Reddit live → returns pre-filled metrics
3. Manual Entry: user fills `follower_count`, `engagement_rate`, `niche`, `avg_price`, etc.
4. On submit: calls `POST /predict` → displays p10/p50/p90 as metric cards + a range bar chart
5. Shows model version and data source for transparency

---

### Public Datasets (GMV Ground Truth Proxy)

| Dataset | Source | What It Provides |
|---------|--------|------------------|
| Amazon Influencer/Affiliate Commission Data | Public Kaggle datasets (search "amazon influencer") | Creator handle → estimated revenue proxy |
| Social Media Influencer Dataset | Kaggle ("social media influencer dataset") | Follower count, engagement rate, niche across platforms |
| YouTube Statistics Dataset | Kaggle ("YouTube statistics") | Channel metrics at scale for feature distribution |

**Important:** None of these datasets contain true GMV (transaction-level sales from campaigns). The model predicts a GMV proxy — estimated revenue based on public signals. This must be clearly communicated in the demo UI and any pitch materials.

---

## Alternatives Considered

| Category | Recommended | Alternative | Why Not |
|----------|-------------|-------------|---------|
| Demo UI | Streamlit | Gradio | Gradio's input schema is too rigid for the two-mode (handle / manual) creator input flow |
| Demo UI | Streamlit | React + Vite | Frontend build overhead unjustified for a demo; adds 1-2 days with no ML demonstration value |
| Model | XGBoost 2.0 | sklearn GradientBoostingRegressor | sklearn GBR is 10-30x slower to train; no GPU support; quantile output requires a custom wrapper vs XGBoost's native `reg:quantileerror` |
| HTTP client | httpx | requests | requests is sync-only; httpx supports both sync and async, better for future FastAPI integration tests |
| DB driver | psycopg2-binary | asyncpg | asyncpg requires async SQLAlchemy throughout; overkill for a demo with no concurrent load |
| Experiment tracking | MLflow | Weights & Biases | W&B requires account/cloud signup; MLflow runs fully local with SQLite backend, zero dependencies |
| Hyperparameter tuning | Optuna | sklearn GridSearchCV | GridSearchCV is exhaustive (exponential combinations); Optuna's Bayesian search finds good params in 50-100 trials vs 500+ |
| ORM | SQLAlchemy 2.0 | Django ORM | Django ORM requires Django's full app structure; SQLAlchemy is standalone and pairs directly with FastAPI |

---

## Installation

```bash
# Core ML
pip install xgboost>=2.0 lightgbm>=4.3 scikit-learn>=1.5 pandas>=2.2 numpy>=1.26

# Feature engineering
pip install category_encoders>=2.6 optuna>=3.6 optuna-integration>=3.6

# Experiment tracking
pip install mlflow>=2.13

# Data ingestion
pip install praw>=7.7 google-api-python-client>=2.120 google-auth-oauthlib>=1.2 httpx>=0.27 tenacity>=8.3

# API serving
pip install "fastapi>=0.111" "uvicorn[standard]>=0.30" pydantic>=2.7

# Database
pip install sqlalchemy>=2.0 psycopg2-binary>=2.9 alembic>=1.13

# Demo UI
pip install streamlit>=1.35

# Dev / testing
pip install pytest>=8.0 pytest-asyncio>=0.23 httpx  # httpx doubles as test client for FastAPI
```

---

## Confidence Assessment

| Library | Version Confidence | Notes |
|---------|-------------------|-------|
| XGBoost | MEDIUM | 2.0 release with native quantile regression is confirmed in training data (late 2023); 2.x series is current as of Aug 2025. Exact patch version unverified. |
| LightGBM | MEDIUM | 4.x series is current; 4.3 is plausible but exact version unverified externally. |
| MLflow | MEDIUM | 2.x series is current; 2.13 is within the range known from training data. |
| FastAPI | MEDIUM | 0.111 is within the known 0.10x range; Pydantic v2 integration is confirmed stable in this range. |
| Streamlit | MEDIUM | 1.3x series is current as of training cutoff. |
| pandas | HIGH | 2.2 is confirmed stable with Copy-on-Write default; widely documented. |
| scikit-learn | HIGH | 1.5 is confirmed stable with `mean_pinball_loss` in metrics. |
| SQLAlchemy | HIGH | 2.0 breaking change and new patterns are well-documented. |
| PRAW | MEDIUM | 7.x series is current; exact patch unverified. |
| google-api-python-client | LOW | 2.x series is current direction; exact minor version unverified. |

**Action required before building:** Run `pip index versions <package>` for each library and pin exact versions in `requirements.txt`.

---

## Sources

- Training knowledge (cutoff August 2025) — all versions flagged MEDIUM/LOW should be independently verified
- XGBoost 2.0 quantile regression: https://xgboost.readthedocs.io/en/stable/tutorials/quantile_regression.html (verify current)
- MLflow autolog docs: https://mlflow.org/docs/latest/tracking/autolog.html (verify current)
- FastAPI + Pydantic v2: https://fastapi.tiangolo.com/release-notes/ (verify current)
- SQLAlchemy 2.0 migration: https://docs.sqlalchemy.org/en/20/changelog/migration_20.html
- NOTE: All URLs above should be verified; external fetch was unavailable during this research session.
