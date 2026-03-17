# Phase 1: Foundation - Research

**Researched:** 2026-03-17
**Domain:** PostgreSQL schema design, Alembic migrations, static dataset ingestion, GMV proxy label construction, shared feature engineering module
**Confidence:** MEDIUM-HIGH

---

<phase_requirements>
## Phase Requirements

| ID | Description | Research Support |
|----|-------------|-----------------|
| DATA-01 | System stores creator profiles (follower count, engagement rate, posting frequency, niche, avg product price, audience demographics) in PostgreSQL | Schema design section; creators table definition with all required columns |
| DATA-02 | System stores campaign history (creator, GMV proxy label, feature snapshot, date) in PostgreSQL | Schema design section; campaigns table definition |
| DATA-03 | Database schema is version-controlled via Alembic migrations | Alembic 1.16.5 patterns; init/revision/upgrade workflow documented |
| DATA-04 | Static Kaggle/Amazon influencer datasets are ingested into PostgreSQL as training data | Dataset evaluation section; ingestion pattern for CSV-to-PostgreSQL via pandas + SQLAlchemy |
| DATA-05 | GMV proxy label is constructed from campaign-level Kaggle data (not Amazon affiliate commissions) | Proxy label construction section; formula using product_sales * avg_product_price with documented assumptions |
| MODEL-01 | Feature engineering logic lives in a single shared module (src/features/engineer.py) used by both training and serving | Feature engineering module section; import pattern for both training and FastAPI |
| MODEL-02 | Features include: follower count, engagement rate (normalized within niche), posting frequency, niche category, avg product price, seasonality index, past GMV proxy history | Feature vector specification section; all seven required features with transformation details |
</phase_requirements>

---

## Summary

Phase 1 delivers three concrete prerequisites that every downstream phase depends on: a PostgreSQL schema under Alembic version control, training data loaded from public Kaggle datasets with a constructed GMV proxy label, and a locked shared feature engineering module (`src/features/engineer.py`). None of these three deliverables block each other in terms of code — they can be built in parallel — but the schema must exist before data ingestion, and the feature module must be finalized before any model training begins.

The most important design decision in this phase is the GMV proxy label construction. No available Kaggle influencer dataset contains true GMV. The best candidate (`tfisthis/influencer-marketing-roi-dataset`) contains `product_sales` (unit count) and `engagements`/`estimated_reach` but no revenue column. The label must be constructed as `product_sales * assumed_avg_product_price`, with the assumption documented explicitly and the average product price treated as a feature (not baked into the label silently). This construction is consistent with DATA-05's requirement that the label come from campaign-level data, not affiliate commissions.

The second most important decision is niche taxonomy. The `niche_category` field in the creators table must be a controlled vocabulary (10-15 values maximum) defined before any data is loaded. All Kaggle-sourced category strings must be mapped to this taxonomy during ingestion. If this is done after ingestion, niche normalization (engagement rate percentile within niche) becomes impossible without a full re-run.

**Primary recommendation:** Define the niche taxonomy first, build the Alembic migration second, ingest data third, then lock `src/features/engineer.py` — in that order. Any deviation from this sequence creates rework.

---

## Standard Stack

### Core (Phase 1 only)

| Library | Version | Purpose | Why Standard |
|---------|---------|---------|--------------|
| PostgreSQL | 16 | Persistence for all tables | Relational structure fits creator→campaign→feature hierarchy; JSONB support for raw API cache |
| SQLAlchemy | 2.0.48 | ORM + connection management | 2.0 patterns (not legacy Query API); pairs with Alembic and FastAPI; sync engine with psycopg2 is correct for this workload |
| Alembic | 1.16.5 | Database migrations | Version-controls schema; pairs with SQLAlchemy 2.0; `alembic init`, `revision`, `upgrade head` workflow |
| psycopg2-binary | 2.9.11 | PostgreSQL driver for local/demo use | Binary wheel eliminates C compilation for demo; swap to `psycopg2` (non-binary) for production |
| pandas | 2.3.3 | CSV ingestion and feature construction | Industry standard tabular manipulation; 2.x Copy-on-Write prevents silent mutation bugs |
| numpy | 2.0.2 | Numerical operations, log transforms | Direct dependency of pandas and scikit-learn; 2.x series is current |
| scikit-learn | 1.6.1 | OrdinalEncoder for niche encoding, train/test utilities | `mean_pinball_loss` in metrics; `ColumnTransformer` for reproducible preprocessing |
| category_encoders | 2.6.4 | Target encoding for niche if cardinality is high | Better than one-hot for niche categories that correlate with GMV target |
| pytest | 8.4.2 | Unit tests for feature engineering module | `src/features/engineer.py` must have tests before training consumes it |

**Version note:** All versions above are verified against PyPI as of 2026-03-17.

**Installation (Phase 1 subset):**
```bash
pip install sqlalchemy==2.0.48 alembic==1.16.5 psycopg2-binary==2.9.11
pip install pandas==2.3.3 "numpy>=2.0,<3" scikit-learn==1.6.1 category_encoders==2.6.4
pip install pytest==8.4.2
```

**Not installed in Phase 1 (Phase 2+):**
```bash
# Phase 2: xgboost==2.1.4 lightgbm==4.6.0 mlflow==3.1.4 optuna shap
# Phase 3: fastapi uvicorn pydantic
```

---

## Architecture Patterns

### Recommended Project Structure

```
src/
├── db/
│   ├── models.py         # SQLAlchemy ORM table definitions
│   └── session.py        # Engine + SessionLocal factory
├── features/
│   └── engineer.py       # SHARED module — training and serving both import this
├── ingestion/
│   ├── kaggle_loader.py  # CSV read + normalize to creators/campaigns tables
│   └── label_builder.py  # GMV proxy label construction logic
alembic/
├── env.py                # Alembic env config pointing to src/db/models.py
├── versions/             # Migration scripts
└── alembic.ini
scripts/
└── ingest_static.py      # Entry point: run ingestion + feature engineering
tests/
├── test_engineer.py      # Unit tests for src/features/engineer.py
└── conftest.py           # Shared fixtures (in-memory SQLite or test DB)
```

### Pattern 1: Alembic Migration Workflow

**What:** Version-control the schema by generating migration scripts from SQLAlchemy model definitions, then applying them with `upgrade head`.

**When to use:** Every schema change — add a column, create a table, add an index. Never run raw `CREATE TABLE` in a terminal.

**Setup:**
```bash
alembic init alembic
# Edit alembic/env.py to import your metadata:
# from src.db.models import Base
# target_metadata = Base.metadata
alembic revision --autogenerate -m "initial_schema"
alembic upgrade head
```

**Alembic 1.16.x note:** The current version (1.16.5) changed several internal APIs but the user-facing workflow (init, revision, upgrade) is unchanged. Use sync engine in `env.py` for this project — async Alembic is not needed here.

### Pattern 2: SQLAlchemy 2.0 Session Pattern

**What:** Use `sessionmaker` to create sessions; avoid the legacy `Query` API entirely.

```python
# src/db/session.py
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, DeclarativeBase

DATABASE_URL = "postgresql://user:pass@localhost/gmv_forecaster"
engine = create_engine(DATABASE_URL, echo=False)
SessionLocal = sessionmaker(bind=engine)

class Base(DeclarativeBase):
    pass
```

```python
# Usage in ingestion scripts
from src.db.session import SessionLocal

with SessionLocal() as session:
    session.add(creator_row)
    session.commit()
```

**Do not use:** `session.query(Model)` (legacy 1.x style). Use `session.execute(select(Model))` instead.

### Pattern 3: Shared Feature Engineering Module

**What:** `src/features/engineer.py` defines one function that accepts a raw creator profile dict and returns a feature dict. Both the training script and FastAPI will import this function.

**When to use:** Always. Any feature logic that lives outside this module creates training-serving skew.

```python
# src/features/engineer.py
import numpy as np
from typing import Dict, Any

NICHE_TAXONOMY = [
    "beauty", "fashion", "fitness", "gaming", "tech",
    "finance", "food", "travel", "parenting", "lifestyle",
    "entertainment", "education", "sports", "home", "other"
]
NICHE_TO_INT = {n: i for i, n in enumerate(NICHE_TAXONOMY)}

def engineer_features(profile: Dict[str, Any], niche_engagement_medians: Dict[str, float]) -> Dict[str, float]:
    """
    Convert a raw creator profile dict to a model-ready feature dict.
    Called by: training pipeline (batch) and FastAPI /predict (online).

    Args:
        profile: dict with keys matching creators table columns
        niche_engagement_medians: dict mapping niche -> median engagement rate
                                  (computed from training set, loaded at serving time)
    Returns:
        dict of feature_name -> float value
    """
    niche = profile.get("niche_category", "other").lower()
    if niche not in NICHE_TO_INT:
        niche = "other"

    follower_count = max(profile.get("subscriber_count", 1), 1)
    engagement_rate = profile.get("avg_engagement_rate", 0.0) or 0.0
    niche_median = niche_engagement_medians.get(niche, engagement_rate) or engagement_rate
    engagement_rate_normalized = engagement_rate / niche_median if niche_median > 0 else 1.0

    month = profile.get("campaign_month", 6)  # 1-12; default mid-year
    seasonality_index = np.sin(2 * np.pi * month / 12)

    return {
        "log_subscriber_count": np.log1p(follower_count),
        "engagement_rate_normalized": engagement_rate_normalized,
        "posting_frequency_30d": float(profile.get("posting_frequency_30d", 0)),
        "niche_encoded": float(NICHE_TO_INT[niche]),
        "log_avg_product_price": np.log1p(max(profile.get("avg_product_price", 0), 0)),
        "seasonality_index": float(seasonality_index),
        "past_gmv_proxy": np.log1p(max(profile.get("past_gmv_proxy", 0), 0)),
    }
```

**Critical constraint:** `niche_engagement_medians` must be computed from the training set once, serialized to a JSON file (e.g., `artifacts/niche_medians.json`), and loaded by FastAPI at startup alongside the model. If this lookup is hardcoded or recomputed per request, the normalization will differ between training and serving.

### Pattern 4: GMV Proxy Label Construction

**What:** Construct a numeric GMV proxy from the `product_sales` column in the Kaggle ROI dataset, multiplied by an average product price signal.

**Dataset:** `kaggle datasets download -d tfisthis/influencer-marketing-roi-dataset`

**Available columns:**
- `campaign_id`, `platform`, `influencer_category`, `campaign_type`
- `start_date`, `end_date`, `engagements`, `estimated_reach`
- `product_sales` (units sold — NOT revenue), `campaign_duration_days`

**Label formula:**
```python
# label_builder.py
# avg_product_price_usd comes from a separate lookup or assumed default by category
df["gmv_proxy_usd"] = df["product_sales"] * df["avg_product_price_usd"]
df["log_gmv_proxy"] = np.log1p(df["gmv_proxy_usd"])
```

**Product price assumption:** If the Kaggle dataset does not include product price, assign a category-based median price from an external lookup table (documented assumption). Example defaults:
```python
CATEGORY_PRICE_DEFAULTS = {
    "fashion": 65, "beauty": 40, "fitness": 80, "tech": 150,
    "gaming": 60, "food": 30, "travel": 200, "finance": 0,
    "lifestyle": 50, "other": 50
}
```

**Critical:** Document this formula in the codebase and expose it in the UI data provenance note. Never treat `product_sales` alone as the GMV target.

### Anti-Patterns to Avoid

- **Free-text niche field:** Store niche as a controlled vocabulary from day one. "Beauty & Makeup" and "beauty" are the same category — normalize during ingestion, not later.
- **Raw engagement rate as a feature:** Engagement norms differ dramatically by niche. Gaming creators at 3% are performing at median; finance creators at 3% are high performers. Always normalize within niche.
- **Log transform after the fact:** Apply `np.log1p` to `subscriber_count`, `avg_product_price`, and `gmv_proxy_usd` before storing in `feature_vectors`. Doing this in the training script but not in `engineer.py` causes training-serving skew.
- **Using Amazon affiliate commissions as the GMV label:** Amazon affiliate data signals audience purchase behavior (valid feature) but is 1-10% of actual GMV and reflects evergreen content, not campaign bursts. If using Amazon data, use it as the `past_gmv_proxy` feature, not as the label.
- **Flat table for raw Kaggle JSON:** Store raw CSV rows in a staging table with the original columns intact plus a `source` column. The `feature_vectors` table holds engineered outputs. Never modify the raw staging table.

---

## Don't Hand-Roll

| Problem | Don't Build | Use Instead | Why |
|---------|-------------|-------------|-----|
| Schema migrations | Manual `ALTER TABLE` scripts | Alembic `autogenerate` | Alembic detects column additions/removals from SQLAlchemy model diff; manual scripts cause drift |
| CSV-to-DB loading | Custom file readers | `pandas.read_csv` + `DataFrame.to_sql` | pandas handles encoding, type inference, chunking; `to_sql` with `method='multi'` batches efficiently |
| Niche taxonomy encoding | Custom string→int map | `scikit-learn OrdinalEncoder` | Handles unseen categories (important for live inference), serializable, reproducible |
| Seasonality encoding | Custom calendar logic | `np.sin/cos` of month | Sine/cosine encoding is the standard continuous cyclic encoding; preserves December-January adjacency |
| Connection pooling | Custom pool | SQLAlchemy `create_engine` defaults | SQLAlchemy's default pool (5 connections) is correct for this demo workload |

**Key insight:** The feature engineering module is the highest-value investment in this phase. Every shortcut taken here (hardcoded values, inline transformations, inconsistent normalization) will require a full model retrain when discovered in Phase 2 or Phase 3.

---

## Common Pitfalls

### Pitfall 1: GMV Proxy Label Uses Amazon Affiliate Revenue as the Target

**What goes wrong:** Amazon affiliate data (commission amounts) is 1-10% of actual GMV. Training a regression model on affiliate commissions produces a model calibrated to predict commissions, not campaigns. The p10/p50/p90 outputs will be one to two orders of magnitude below real campaign GMV.

**Why it happens:** Amazon affiliate datasets are the most accessible public financial signal linked to creators. They feel like a valid proxy because they involve real purchases.

**How to avoid:** Use the `product_sales` column from the Kaggle campaign-level dataset as the basis for the label. Multiply by a category price to get a revenue-denominated label. Use Amazon affiliate data only as the `past_gmv_proxy` feature.

**Warning signs:** Training labels cluster in the $10-$200 range for mid-size creators. Label distribution is smooth and monotone with follower count (no campaign burst pattern).

### Pitfall 2: Training-Serving Feature Skew from Split Implementation

**What goes wrong:** A developer adds a new feature to the training script directly without updating `engineer.py`. Three weeks later, the FastAPI serving layer does not compute that feature and the model silently receives a zero/null for a column it expects.

**Why it happens:** Training scripts are Jupyter notebooks or ad-hoc files. "I'll refactor later" never happens.

**How to avoid:** `src/features/engineer.py` is the only place where feature logic lives. The training script must import `engineer_features` — no inline feature computation in the training script. Write a test that calls `engineer_features` and validates the output keys match the model's expected feature list.

**Warning signs:** Feature computation duplicated between `scripts/train.py` and `src/api/routes/predict.py`. Any `if training_mode:` conditional in feature code.

### Pitfall 3: Niche Category Not Normalized Before Engagement Rate Computation

**What goes wrong:** Engagement rate is computed as raw `(likes + comments) / views` across all niches. A gaming creator at 3% engagement looks identical to a finance creator at 3% engagement, but the finance creator is dramatically outperforming their niche median while the gaming creator is at median. The model has no vertical signal.

**Why it happens:** Raw engagement rate is the obvious first implementation.

**How to avoid:** Compute `niche_engagement_medians` from the training dataset after niche normalization. Store it in `artifacts/niche_medians.json`. Use `engagement_rate / niche_median` as the feature. Lock the niche taxonomy before ingesting data.

**Warning signs:** `niche_encoded` feature has high importance but `engagement_rate` has near-zero importance in Phase 2 SHAP analysis — this indicates engagement rate is not providing niche-adjusted signal.

### Pitfall 4: Alembic Migration Not Run Before Ingestion

**What goes wrong:** Developer skips `alembic upgrade head` and runs `Base.metadata.create_all(engine)` directly. Schema is not version-controlled. The first time a column is added, there is no migration history and the team must choose between dropping and recreating the table or writing a manual migration.

**How to avoid:** `alembic upgrade head` is the only way to initialize the schema. Add it to the project setup documentation. Never call `create_all` outside of tests.

**Warning signs:** `alembic_version` table does not exist in the database. No files in `alembic/versions/`.

### Pitfall 5: Kaggle Dataset Has No Creator-Level Follower Count

**What goes wrong:** The `tfisthis/influencer-marketing-roi-dataset` confirmed it does not include subscriber/follower counts. If the training data has no follower count, the feature vector for the training set will have zero variance in `log_subscriber_count` — or the column cannot be populated from this dataset at all.

**Why it happens:** Kaggle influencer datasets split into two categories: creator-profile datasets (follower counts, engagement stats, no revenue) and campaign-performance datasets (revenue/sales, no follower counts). The Phase 1 goal requires both.

**How to avoid:** Ingest two datasets:
1. A creator-profile dataset for subscriber count, engagement rate, and niche (e.g., `bhavyadhingra00020/top-100-social-media-influencers-2024-countrywise` or similar).
2. A campaign-performance dataset for `product_sales` / revenue proxy (e.g., `tfisthis/influencer-marketing-roi-dataset`).

Join them on `influencer_category` / niche for training (approximate, not exact creator-level join). This is an inherent limitation of public proxy data — document it.

**Warning signs:** `feature_vectors` table has null `log_subscriber_count` for most rows after ingestion.

### Pitfall 6: `feature_vectors` Table Populated Before `engineer.py` is Locked

**What goes wrong:** Feature vectors are computed and loaded in Phase 1. Then in Phase 2, during model training, a feature is found to be wrong (e.g., engagement rate not normalized). The `feature_vectors` table must be recomputed, which means re-running the ingestion pipeline. This is fine but adds latency to the Phase 2 cycle.

**How to avoid:** Treat `feature_vectors` as a derived artifact that can always be recomputed. Add a `scripts/rebuild_features.py` script that drops and repopulates `feature_vectors` from the raw `creators` and `campaigns` tables. This makes iteration safe.

---

## Code Examples

Verified patterns from documentation and version-confirmed sources:

### Alembic env.py Configuration (SQLAlchemy 2.0, sync)

```python
# alembic/env.py (relevant section)
from sqlalchemy import engine_from_config, pool
from src.db.session import Base  # imports your DeclarativeBase
from src.db.models import *  # ensure all models are imported so metadata is populated

target_metadata = Base.metadata

def run_migrations_online() -> None:
    connectable = engine_from_config(
        config.get_section(config.config_ini_section),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()
```

### PostgreSQL Schema (SQLAlchemy 2.0 ORM)

```python
# src/db/models.py
from sqlalchemy import Column, Integer, BigInteger, Numeric, String, Date, DateTime, ForeignKey, func
from src.db.session import Base

class Creator(Base):
    __tablename__ = "creators"
    id = Column(Integer, primary_key=True)
    platform = Column(String(20), nullable=False)          # 'youtube' | 'kaggle_static'
    handle = Column(String(255), nullable=False)
    display_name = Column(String(255))
    subscriber_count = Column(BigInteger)
    avg_engagement_rate = Column(Numeric(6, 4))
    posting_frequency_30d = Column(Integer)
    niche_category = Column(String(50))                    # controlled vocabulary only
    avg_product_price = Column(Numeric(10, 2))
    audience_age_18_34 = Column(Numeric(5, 2))
    fetched_at = Column(DateTime(timezone=True), server_default=func.now())
    __table_args__ = (UniqueConstraint("platform", "handle"),)

class Campaign(Base):
    __tablename__ = "campaigns"
    id = Column(Integer, primary_key=True)
    creator_id = Column(Integer, ForeignKey("creators.id"))
    campaign_start = Column(Date)
    campaign_end = Column(Date)
    product_category = Column(String(100))
    avg_product_price = Column(Numeric(10, 2))
    gmv_proxy_usd = Column(Numeric(14, 2))                 # constructed label
    source = Column(String(50))                            # 'kaggle_roi_v1'
    created_at = Column(DateTime(timezone=True), server_default=func.now())

class FeatureVector(Base):
    __tablename__ = "feature_vectors"
    id = Column(Integer, primary_key=True)
    campaign_id = Column(Integer, ForeignKey("campaigns.id"))
    log_subscriber_count = Column(Numeric(10, 4))
    engagement_rate_normalized = Column(Numeric(6, 4))
    posting_frequency_30d = Column(Integer)
    niche_encoded = Column(Integer)
    log_avg_product_price = Column(Numeric(10, 4))
    seasonality_index = Column(Numeric(6, 4))
    past_gmv_proxy = Column(Numeric(10, 4))
    log_gmv_proxy = Column(Numeric(10, 4))                 # training target
    engineered_at = Column(DateTime(timezone=True), server_default=func.now())
```

### Kaggle CSV Ingestion Pattern

```python
# src/ingestion/kaggle_loader.py
import pandas as pd
import numpy as np
from src.db.session import SessionLocal, engine

NICHE_MAP = {
    # map Kaggle category strings to controlled vocabulary
    "fashion": "fashion", "style": "fashion",
    "beauty": "beauty", "makeup": "beauty",
    "fitness": "fitness", "health": "fitness",
    "gaming": "gaming", "games": "gaming",
    "tech": "tech", "technology": "tech",
    "finance": "finance",
    "food": "food", "cooking": "food",
    "travel": "travel",
}

CATEGORY_PRICE_DEFAULTS = {
    "fashion": 65.0, "beauty": 40.0, "fitness": 80.0, "tech": 150.0,
    "gaming": 60.0, "food": 30.0, "travel": 200.0, "finance": 0.0,
    "lifestyle": 50.0, "other": 50.0,
}

def load_roi_dataset(csv_path: str) -> None:
    df = pd.read_csv(csv_path, parse_dates=["start_date", "end_date"])
    df["niche_category"] = df["influencer_category"].str.lower().map(NICHE_MAP).fillna("other")
    df["avg_product_price"] = df["niche_category"].map(CATEGORY_PRICE_DEFAULTS)
    df["gmv_proxy_usd"] = df["product_sales"] * df["avg_product_price"]
    # Write to DB using pandas to_sql with SQLAlchemy engine
    df[["platform", "influencer_category", "niche_category",
        "start_date", "end_date", "product_sales",
        "avg_product_price", "gmv_proxy_usd"]].to_sql(
        "campaigns_staging", engine, if_exists="append", index=False
    )
```

### Feature Vector Population Script

```python
# scripts/rebuild_features.py
import json
import numpy as np
import pandas as pd
from src.db.session import engine
from src.features.engineer import engineer_features, NICHE_TAXONOMY

def rebuild():
    # Load raw data
    creators = pd.read_sql("SELECT * FROM creators", engine)
    campaigns = pd.read_sql("SELECT * FROM campaigns", engine)
    df = campaigns.merge(creators, left_on="creator_id", right_on="id", suffixes=("_c", "_cr"))

    # Compute niche medians from training set (must be saved as artifact)
    niche_medians = df.groupby("niche_category")["avg_engagement_rate"].median().to_dict()
    with open("artifacts/niche_medians.json", "w") as f:
        json.dump(niche_medians, f)

    # Engineer features row by row
    rows = []
    for _, row in df.iterrows():
        profile = row.to_dict()
        profile["campaign_month"] = pd.to_datetime(row["campaign_start"]).month
        features = engineer_features(profile, niche_medians)
        features["campaign_id"] = int(row["id_c"])
        features["log_gmv_proxy"] = np.log1p(max(row["gmv_proxy_usd"], 0))
        rows.append(features)

    fv_df = pd.DataFrame(rows)
    fv_df.to_sql("feature_vectors", engine, if_exists="replace", index=False)
    print(f"Rebuilt {len(fv_df)} feature vectors.")

if __name__ == "__main__":
    rebuild()
```

---

## State of the Art

| Old Approach | Current Approach | When Changed | Impact |
|--------------|------------------|--------------|--------|
| numpy 1.x (pin to 1.26) | numpy 2.0.x is current stable | Mid-2024 | Some XGBoost/LightGBM builds require numpy 2.x compatibility; verify XGBoost 2.1.4 works with numpy 2.0.2 before pinning |
| MLflow 2.x (`mlflow.set_tracking_uri("file:./mlruns")`) | MLflow 3.x (3.1.4 current); models are first-class entities | 2025 | Phase 1 is not affected (no MLflow usage); Phase 2 must use MLflow 3.x patterns |
| Alembic 1.13 | Alembic 1.16.5 is current | 2025 | User-facing workflow unchanged; internal API changes don't affect standard init/revision/upgrade |
| pandas 2.2 (Copy-on-Write default) | pandas 2.3.3 current | 2025 | 2.3.x continues Copy-on-Write; no behavior change for standard ingestion patterns |
| scikit-learn 1.5 | scikit-learn 1.6.1 current | Late 2024 | `mean_pinball_loss` stable; OrdinalEncoder API unchanged |

**MLflow 3 impact on Phase 1:** Zero. Phase 1 does not use MLflow. Phase 2 will use MLflow 3.1.4. The key MLflow 3 change to be aware of for planning Phase 2: `log_model` now uses `name=` instead of `artifact_path=`, and models are stored outside the run artifact directory. This is a Phase 2 concern, not Phase 1.

---

## Open Questions

1. **Kaggle dataset follower count gap**
   - What we know: `tfisthis/influencer-marketing-roi-dataset` contains `product_sales` but not subscriber counts.
   - What's unclear: Which second Kaggle dataset to use for creator profile metrics (subscriber count, engagement rate). Candidates exist but require download and inspection to confirm column availability.
   - Recommendation: At Phase 1 start, download both `tfisthis/influencer-marketing-roi-dataset` and `bhavyadhingra00020/top-100-social-media-influencers-2024-countrywise` and inspect actual columns. If the profile dataset lacks engagement data, synthesize posting frequency from campaign duration. Document all assumptions.

2. **numpy 2.0 compatibility with XGBoost 2.1.4**
   - What we know: numpy 2.0.2 is installed locally; XGBoost 2.1.4 is current on PyPI.
   - What's unclear: Whether XGBoost 2.1.4 wheels on this machine's platform support numpy 2.x without recompilation.
   - Recommendation: Phase 1 does not install XGBoost. In Phase 2, test `import xgboost` with numpy 2.0.2 first. If incompatible, pin `numpy==1.26.4` (last 1.x release).

3. **Product price assumption for GMV proxy**
   - What we know: The Kaggle ROI dataset has `product_sales` (units) but no product price. The label must be constructed with assumed prices.
   - What's unclear: Whether any available Kaggle dataset includes a product price column that could provide a less-assumed label.
   - Recommendation: Use the category-based price defaults table defined in this research document. Log the assumption in a `README_data.md` file in the `data/` directory.

---

## Validation Architecture

### Test Framework

| Property | Value |
|----------|-------|
| Framework | pytest 8.4.2 |
| Config file | `pytest.ini` or `pyproject.toml` — Wave 0 creates this |
| Quick run command | `pytest tests/test_engineer.py -x -q` |
| Full suite command | `pytest tests/ -x -q` |

### Phase Requirements to Test Map

| Req ID | Behavior | Test Type | Automated Command | File Exists? |
|--------|----------|-----------|-------------------|-------------|
| MODEL-01 | `engineer_features()` is importable by a training script | unit | `pytest tests/test_engineer.py::test_engineer_importable -x` | Wave 0 |
| MODEL-02 | `engineer_features()` returns all 7 required feature keys | unit | `pytest tests/test_engineer.py::test_feature_keys_complete -x` | Wave 0 |
| MODEL-02 | `engagement_rate_normalized` uses niche median, not raw rate | unit | `pytest tests/test_engineer.py::test_engagement_normalization -x` | Wave 0 |
| MODEL-02 | `log_subscriber_count` is `np.log1p(subscriber_count)` | unit | `pytest tests/test_engineer.py::test_log_transform -x` | Wave 0 |
| MODEL-02 | `seasonality_index` is cyclic (Jan and Dec are adjacent) | unit | `pytest tests/test_engineer.py::test_seasonality_cyclic -x` | Wave 0 |
| DATA-03 | Alembic `upgrade head` runs without error on clean DB | integration | `pytest tests/test_migrations.py::test_alembic_upgrade -x` | Wave 0 |
| DATA-04 | Ingestion script populates `creators` and `campaigns` tables | integration | `pytest tests/test_ingestion.py::test_static_load -x` | Wave 0 |
| DATA-05 | GMV proxy label is `product_sales * avg_product_price` (not commission) | unit | `pytest tests/test_label_builder.py::test_gmv_proxy_formula -x` | Wave 0 |

### Sampling Rate

- **Per task commit:** `pytest tests/test_engineer.py -x -q`
- **Per wave merge:** `pytest tests/ -x -q`
- **Phase gate:** Full suite green before `/gsd:verify-work`

### Wave 0 Gaps

- [ ] `tests/test_engineer.py` — covers MODEL-01, MODEL-02 (all 7 features, normalization, transforms)
- [ ] `tests/test_migrations.py` — covers DATA-03 (Alembic upgrade on test DB)
- [ ] `tests/test_ingestion.py` — covers DATA-04 (CSV load populates tables)
- [ ] `tests/test_label_builder.py` — covers DATA-05 (proxy label formula)
- [ ] `tests/conftest.py` — shared fixtures: test PostgreSQL URL or SQLite in-memory engine
- [ ] `pytest.ini` — configure testpaths and markers

---

## Datasets Reference

### Primary Candidate: Influencer Marketing ROI Dataset

- **URL:** https://www.kaggle.com/datasets/tfisthis/influencer-marketing-roi-dataset
- **Columns confirmed:** `campaign_id`, `platform`, `influencer_category`, `campaign_type`, `start_date`, `end_date`, `engagements`, `estimated_reach`, `product_sales`, `campaign_duration_days`
- **Revenue column:** None — must construct `gmv_proxy_usd = product_sales * category_price_default`
- **Subscriber count:** Not present — requires a second dataset
- **Use for:** `campaigns` table, GMV proxy label (DATA-04, DATA-05)

### Secondary Candidate: Top 100 Social Media Influencers 2024

- **URL:** https://www.kaggle.com/datasets/bhavyadhingra00020/top-100-social-media-influencers-2024-countrywise
- **Likely columns:** follower count, engagement rate, platform, niche, country
- **Use for:** `creators` table (DATA-01)
- **Caveat:** Inspect on download — exact columns unconfirmed until file is opened

### Join Strategy for Training Set

No direct creator-level join is possible between the two datasets (different creator identities). Use a **category-level join**: match `influencer_category` from the campaign dataset to `niche` in the profile dataset. Each campaign row gets a synthetic creator profile derived from the median profile for that niche. This is a known limitation of public proxy data and must be documented.

---

## Sources

### Primary (HIGH confidence)

- PyPI version verification (2026-03-17): xgboost 2.1.4, lightgbm 4.6.0, alembic 1.16.5, sqlalchemy 2.0.48, pandas 2.3.3, scikit-learn 1.6.1, numpy 2.0.2, psycopg2-binary 2.9.11, pytest 8.4.2 — all verified via `pip index versions`
- XGBoost quantile regression docs: https://xgboost.readthedocs.io/en/stable/python/examples/quantile_regression.html — `reg:quantileerror`, `quantile_alpha` as numpy array for multi-quantile single model, `QuantileDMatrix` usage
- SQLAlchemy 2.0 patterns: https://docs.sqlalchemy.org/en/20/ — `DeclarativeBase`, session patterns, no legacy Query API
- Alembic tutorial: https://alembic.sqlalchemy.org/en/latest/tutorial.html — init/revision/upgrade workflow unchanged in 1.16.x
- MLflow 3 migration guide: https://mlflow.org/docs/latest/ml/mlflow-3/ — `name=` replaces `artifact_path=`, models stored outside run directory
- MLflow 3 breaking changes: https://mlflow.org/docs/latest/genai/mlflow-3/breaking-changes/ — removal of Recipes, fastai, mleap; `greater_is_better` replaces `higher_is_better`

### Secondary (MEDIUM confidence)

- Kaggle ROI dataset columns: https://www.kaggle.com/datasets/tfisthis/influencer-marketing-roi-dataset — confirmed via WebFetch; `product_sales` present, no revenue column, no follower count
- Kaggle Marketing Campaign Performance Dataset: https://www.kaggle.com/datasets/manishabhatt22/marketing-campaign-performance-dataset — confirmed ROI and Conversion_Rate columns but no GMV; 200k rows synthetic data
- Project domain research (SUMMARY.md, ARCHITECTURE.md, STACK.md, PITFALLS.md) — produced 2026-03-17 from training knowledge

### Tertiary (LOW confidence — needs validation on first use)

- Top 100 Social Media Influencers 2024 dataset columns: exact schema unconfirmed until download
- numpy 2.0 / XGBoost 2.1.4 compatibility: requires local test at Phase 2 start

---

## Metadata

**Confidence breakdown:**

- Standard stack: HIGH — all versions verified against PyPI on 2026-03-17
- Schema design: HIGH — SQLAlchemy 2.0 and Alembic patterns are stable and well-documented
- Feature engineering module: HIGH — numpy/scikit-learn transforms are stable; niche normalization pattern is standard
- GMV proxy label construction: MEDIUM — formula is sound but depends on Kaggle dataset column inspection; exact schema confirmed for ROI dataset only
- Dataset availability: MEDIUM — primary Kaggle dataset confirmed; secondary (creator profiles) requires download and inspection

**Research date:** 2026-03-17
**Valid until:** 2026-04-17 (30 days — stack is stable)
**Re-verify before Phase 2:** MLflow 3.x autolog patterns for XGBoost (breaking changes may affect logging API)
