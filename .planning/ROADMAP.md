# Roadmap: GMV Forecaster

## Overview

The build follows a linear dependency chain: the database schema and feature engineering module must exist before any data flows or models run; a trained model artifact must exist before the serving layer can load it; stable API endpoints must exist before the UI is built; and live YouTube API enrichment is additive and comes last so it cannot block the rest of the demo. Four phases deliver a fully demonstrable end-to-end system — manual input working by Phase 3, live handle lookup as the Phase 4 flourish.

## Phases

**Phase Numbering:**
- Integer phases (1, 2, 3): Planned milestone work
- Decimal phases (2.1, 2.2): Urgent insertions (marked with INSERTED)

Decimal phases appear between their surrounding integers in numeric order.

- [x] **Phase 1: Foundation** - PostgreSQL schema, static dataset ingestion, and shared feature engineering module (completed 2026-03-17)
- [x] **Phase 2: Model Training** - Train XGBoost/LightGBM quantile models, evaluate, and register to MLflow (completed 2026-03-17)
- [ ] **Phase 3: Demo Interface** - FastAPI serving layer and Streamlit UI with manual input mode
- [ ] **Phase 4: Live API Enrichment** - YouTube Data API v3 integration, caching, and handle lookup UI

## Phase Details

### Phase 1: Foundation
**Goal**: The database exists, training data is loaded, and the shared feature engineering module is locked — all three prerequisites for model training are met
**Depends on**: Nothing (first phase)
**Requirements**: DATA-01, DATA-02, DATA-03, DATA-04, DATA-05, MODEL-01, MODEL-02
**Success Criteria** (what must be TRUE):
  1. PostgreSQL database is running with all tables created via Alembic migration (creator profiles, campaign history, feature vectors)
  2. Kaggle/Amazon influencer datasets are ingested into PostgreSQL with a constructed GMV proxy label derived from campaign-level data, not affiliate commissions
  3. `src/features/engineer.py` produces a complete feature vector (follower count, engagement rate normalized within niche, posting frequency, niche category, avg product price, seasonality index, past GMV proxy) from a creator profile row and a training script can import it without error
  4. Feature vectors table is populated from the ingested static dataset and is ready to pass directly to model training
**Plans**: 3 plans
Plans:
- [x] 01-01-PLAN.md — Project setup, PostgreSQL schema, and Alembic migrations
- [x] 01-02-PLAN.md — Shared feature engineering module with unit tests
- [x] 01-03-PLAN.md — Kaggle dataset ingestion, GMV proxy label, and feature vector population

### Phase 2: Model Training
**Goal**: A winning quantile regression model is trained, evaluated, and registered to MLflow as champion — ready to be loaded by the serving layer
**Depends on**: Phase 1
**Requirements**: MODEL-03, MODEL-04, MODEL-05, MODEL-06, MODEL-07
**Success Criteria** (what must be TRUE):
  1. XGBoost model trained with `reg:quantileerror` objective produces p10/p50/p90 outputs in a single pass and satisfies `p10 <= p50 <= p90` for every prediction in the hold-out set
  2. LightGBM comparison candidate is trained with quantile objective and its MAPE on the temporal hold-out split is recorded alongside XGBoost MAPE
  3. Winning model (lower hold-out MAPE) is registered to MLflow Model Registry with "champion" alias, with params, metrics, and artifacts logged
  4. Hold-out MAPE and empirical coverage rate (pinball loss) are documented and retrievable from MLflow
**Plans**: 3 plans
Plans:
- [ ] 02-01-PLAN.md — Training data pipeline (loader, temporal split, evaluation module) and unit tests
- [ ] 02-02-PLAN.md — XGBoost multi-quantile and LightGBM comparison model training
- [ ] 02-03-PLAN.md — Model selection, MLflow registration, SHAP importance, and end-to-end training script

### Phase 3: Demo Interface
**Goal**: A fully working end-to-end demo exists — a user can enter creator metrics manually and receive a p10/p50/p90 GMV forecast with SHAP explanation, without any external API dependency
**Depends on**: Phase 2
**Requirements**: API-01, API-02, API-03, API-04, API-05, UI-01, UI-03, UI-04, UI-05, UI-06
**Success Criteria** (what must be TRUE):
  1. POST /predict endpoint accepts manual feature values and returns p10/p50/p90 GMV forecast with model version metadata; GET /health returns service status; /docs renders OpenAPI documentation
  2. User can fill in creator metrics via the Streamlit form and receive a forecast displayed as p10/p50/p90 metric cards with a range bar chart
  3. UI shows top 3 SHAP feature importances alongside each prediction so the evaluator can see why the model made its estimate
  4. UI displays model performance metrics (hold-out MAPE and coverage rate) and a visible data provenance note clarifying that the model runs on proxy data, not real Entropi campaign data
**Plans**: TBD

### Phase 4: Live API Enrichment
**Goal**: A user can paste a YouTube handle and have the system fetch live creator metrics, run feature engineering, and return a forecast — making the demo feel like a real product
**Depends on**: Phase 3
**Requirements**: DATA-06, DATA-07, UI-02
**Success Criteria** (what must be TRUE):
  1. GET /enrich/youtube/{handle} fetches live channel metrics via YouTube Data API v3 (`channels.list` + `playlistItems.list`), runs `src/features/engineer.py`, and returns a p10/p50/p90 forecast
  2. YouTube API responses are cached in PostgreSQL so a second lookup for the same handle within 24 hours does not consume additional quota
  3. User can paste a YouTube handle in the Streamlit UI handle-lookup mode and receive a forecast populated from live data, with the same p10/p50/p90 display as manual input mode
**Plans**: TBD

## Progress

**Execution Order:**
Phases execute in numeric order: 1 → 2 → 3 → 4

| Phase | Plans Complete | Status | Completed |
|-------|----------------|--------|-----------|
| 1. Foundation | 3/3 | Complete    | 2026-03-17 |
| 2. Model Training | 3/3 | Complete   | 2026-03-17 |
| 3. Demo Interface | 0/TBD | Not started | - |
| 4. Live API Enrichment | 0/TBD | Not started | - |
