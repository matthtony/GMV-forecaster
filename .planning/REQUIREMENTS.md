# Requirements: GMV Forecaster

**Defined:** 2026-03-17
**Core Value:** Given a creator, predict how much GMV their campaign will generate — with honest uncertainty bounds (p10/p50/p90).

## v1 Requirements

### Data

- [x] **DATA-01**: System stores creator profiles (follower count, engagement rate, posting frequency, niche, avg product price, audience demographics) in PostgreSQL
- [x] **DATA-02**: System stores campaign history (creator, GMV proxy label, feature snapshot, date) in PostgreSQL
- [x] **DATA-03**: Database schema is version-controlled via Alembic migrations
- [x] **DATA-04**: Static Kaggle/Amazon influencer datasets are ingested into PostgreSQL as training data
- [x] **DATA-05**: GMV proxy label is constructed from campaign-level Kaggle data (not Amazon affiliate commissions)
- [ ] **DATA-06**: System can fetch live creator metrics from YouTube Data API v3 (channels.list + playlistItems.list) given a YouTube handle
- [ ] **DATA-07**: YouTube API responses are cached in PostgreSQL to avoid quota exhaustion during demo

### Model

- [x] **MODEL-01**: Feature engineering logic lives in a single shared module (src/features/engineer.py) used by both training and serving
- [x] **MODEL-02**: Features include: follower count, engagement rate (normalized within niche), posting frequency, niche category, avg product price, seasonality index, past GMV proxy history
- [x] **MODEL-03**: XGBoost model is trained with native quantile objective to produce p10/p50/p90 outputs in a single pass
- [x] **MODEL-04**: LightGBM model is trained as a comparison candidate with quantile objective
- [x] **MODEL-05**: Winning model is selected by MAPE on temporal hold-out split (train before month N, test after)
- [ ] **MODEL-06**: Training experiments are logged to MLflow (params, metrics, artifacts); winning model is registered to MLflow Model Registry with champion alias
- [x] **MODEL-07**: Hold-out MAPE and empirical coverage rate (pinball loss) are documented as model performance metrics

### API

- [ ] **API-01**: POST /predict endpoint accepts manual feature values and returns p10/p50/p90 GMV forecast
- [ ] **API-02**: GET /enrich/{platform}/{handle} endpoint fetches live creator metrics, runs feature engineering, and returns p10/p50/p90 GMV forecast
- [ ] **API-03**: API response includes model version metadata (MLflow run ID, model version)
- [ ] **API-04**: GET /health endpoint returns service status
- [ ] **API-05**: OpenAPI documentation is auto-generated and accessible at /docs

### UI

- [ ] **UI-01**: User can enter creator metrics manually via a form and receive a GMV forecast
- [ ] **UI-02**: User can paste a YouTube handle and have metrics fetched automatically before forecasting
- [ ] **UI-03**: Forecast is displayed as p10/p50/p90 metric cards with a range bar chart
- [ ] **UI-04**: UI shows model performance metrics (MAPE + coverage on hold-out set) so evaluators can assess accuracy
- [ ] **UI-05**: UI shows top 3 SHAP feature importances per prediction to explain the forecast
- [ ] **UI-06**: UI displays a visible data provenance note clarifying that the model runs on proxy data, not real Entropi campaign data

## v2 Requirements

### Data

- **DATA-V2-01**: Reddit (PRAW) ingestion — fetch subreddit activity and engagement metrics for a given username
- **DATA-V2-02**: Modash API ingestion — live creator analytics (stub with fixture for demo)
- **DATA-V2-03**: Creator cache with 24-hour TTL for Reddit and Modash responses

### UI

- **UI-V2-01**: Creator comparison view — forecast two creators side-by-side
- **UI-V2-02**: Price sensitivity slider — adjust avg product price and see forecast update
- **UI-V2-03**: Historical prediction log — view past forecasts run through the system

## Out of Scope

| Feature | Reason |
|---------|--------|
| Real Entropi campaign data | No access; demo uses public/proxy data sources |
| Production deployment / cloud infrastructure | Demo scope only |
| User authentication and accounts | Not needed for demo |
| Real-time GMV actuals tracking | No feedback loop without Entropi data |
| TikTok / Instagram ingestion | Additive complexity, no additional ML signal for demo |
| Batch CSV upload for bulk forecasting | Out of demo scope |
| LLM-based creator summarization | Scope trap; no ML value for pitch |

## Traceability

Which phases cover which requirements. Updated during roadmap creation.

| Requirement | Phase | Phase Name | Status |
|-------------|-------|------------|--------|
| DATA-01 | Phase 1 | Foundation | Pending |
| DATA-02 | Phase 1 | Foundation | Pending |
| DATA-03 | Phase 1 | Foundation | Pending |
| DATA-04 | Phase 1 | Foundation | Pending |
| DATA-05 | Phase 1 | Foundation | Pending |
| MODEL-01 | Phase 1 | Foundation | Pending |
| MODEL-02 | Phase 1 | Foundation | Pending |
| MODEL-03 | Phase 2 | Model Training | Pending |
| MODEL-04 | Phase 2 | Model Training | Pending |
| MODEL-05 | Phase 2 | Model Training | Pending |
| MODEL-06 | Phase 2 | Model Training | Pending |
| MODEL-07 | Phase 2 | Model Training | Pending |
| API-01 | Phase 3 | Demo Interface | Pending |
| API-02 | Phase 3 | Demo Interface | Pending |
| API-03 | Phase 3 | Demo Interface | Pending |
| API-04 | Phase 3 | Demo Interface | Pending |
| API-05 | Phase 3 | Demo Interface | Pending |
| UI-01 | Phase 3 | Demo Interface | Pending |
| UI-03 | Phase 3 | Demo Interface | Pending |
| UI-04 | Phase 3 | Demo Interface | Pending |
| UI-05 | Phase 3 | Demo Interface | Pending |
| UI-06 | Phase 3 | Demo Interface | Pending |
| DATA-06 | Phase 4 | Live API Enrichment | Pending |
| DATA-07 | Phase 4 | Live API Enrichment | Pending |
| UI-02 | Phase 4 | Live API Enrichment | Pending |

**Coverage:**
- v1 requirements: 25 total
- Mapped to phases: 25
- Unmapped: 0 ✓

---
*Requirements defined: 2026-03-17*
*Last updated: 2026-03-17 after roadmap creation*
