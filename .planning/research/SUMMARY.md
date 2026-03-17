# Project Research Summary

**Project:** GMV Forecaster (Influencer/Creator GMV Forecasting ML System)
**Domain:** Creator analytics / influencer marketing ML — tabular regression with quantile output
**Researched:** 2026-03-17
**Confidence:** MEDIUM (no external web verification was available; all research draws on training knowledge through August 2025)

---

## Executive Summary

This is a tabular ML prediction system, not a deep learning or NLP problem. The core value proposition — p10/p50/p90 GMV confidence intervals per creator — maps cleanly onto quantile regression using XGBoost 2.0 or LightGBM 4.x, both of which have native quantile objectives. The recommended architecture is a five-layer pipeline: data ingestion from YouTube/Reddit APIs and public Kaggle datasets, PostgreSQL for persistence, a shared feature engineering module, MLflow-tracked model training, and a FastAPI serving layer with a Streamlit frontend. The entire system can be built as a working demo without any cloud infrastructure.

The most important strategic decision is to build the static dataset path (Kaggle/Amazon proxy data) to a fully working end-to-end demo before introducing live API ingestion. This approach delivers a demonstrable, debuggable artifact at each step and avoids the trap of blocking model training on API quota issues or Modash commercial access. The "live handle lookup" feature is a powerful demo flourish but is additive — not foundational. The manual input fallback must ship before any live API integration begins.

The primary risk is not technical but presentational: the model is trained on proxy data (Amazon affiliate earnings, Kaggle influencer datasets), not real Entropi campaign GMV. If this distinction is not surfaced clearly in the UI, evaluators will test it with real creators and dismiss the accuracy. The selling point is the system's architecture and capability, not its current calibration. Frame the demo explicitly as a system capability demonstration, include a data provenance disclaimer in the UI, and the risk is fully managed.

---

## Key Findings

### Recommended Stack

The stack is conventional for a Python tabular ML system. XGBoost 2.0 is the clear model choice because it introduced native multi-quantile output (`objective="reg:quantileerror"`, `quantile_alpha=[0.1, 0.5, 0.9]`) — this eliminates the need to train three separate models and avoids the quantile crossing problem. LightGBM 4.x is a valid alternative and should be trained as a comparison candidate; whichever achieves lower MAPE on the hold-out set becomes the production model.

For the demo, MLflow should start with local file-based tracking (`mlflow.set_tracking_uri("file:./mlruns")`), not a PostgreSQL-backed server. ARCHITECTURE.md recommends PostgreSQL-backed MLflow, but PITFALLS.md correctly flags that MLflow server configuration can consume 2-3 days without adding demo value. Use autolog and local tracking first; upgrade to the server UI only if time permits. Version pinning is mandatory — LightGBM/XGBoost/MLflow all have breaking changes between minor versions.

**Core technologies:**
- **XGBoost 2.0+**: Primary quantile regression model — native `reg:quantileerror` objective eliminates quantile crossing and wrapping complexity
- **LightGBM 4.x**: Comparison candidate; faster training, comparable accuracy — train both and pick the winner
- **scikit-learn 1.5**: Pipeline and ColumnTransformer for reproducible preprocessing; `mean_pinball_loss` for evaluation
- **pandas 2.2 / numpy 1.26**: Feature engineering; 2.x pandas Copy-on-Write model prevents silent mutation bugs
- **MLflow 2.x**: Experiment tracking, model registry, artifact storage — start with local file backend
- **FastAPI 0.111 + Pydantic v2**: REST serving; automatic OpenAPI docs make the demo self-documenting
- **Streamlit 1.35**: Demo UI — zero JavaScript, ships in hours, handles the two-mode (handle lookup / manual entry) input flow cleanly
- **PostgreSQL 16 + SQLAlchemy 2.0**: Persistence for creator profiles, feature vectors, predictions, and API cache
- **PRAW 7.x + google-api-python-client 2.x**: YouTube and Reddit ingestion clients
- **SHAP**: Feature importance and explainability — `shap.TreeExplainer` on the bare model object (not a sklearn Pipeline wrapper)
- **Optuna 3.6**: Bayesian hyperparameter tuning — more efficient than GridSearchCV for tree models

**Version caveat:** External web tools were unavailable during research. Verify all versions via `pip index versions <package>` before pinning in requirements.txt.

---

### Expected Features

The feature research is opinionated and well-structured. The must-have set is small enough to build in a focused sprint; the differentiators are clearly prioritized.

**Must have (table stakes):**
- Creator lookup by handle (YouTube handle or Reddit username) — the "wow" entry point; without it the product is a notebook
- p10/p50/p90 confidence interval display — the core differentiator; a single-number forecast looks naive to any analytics-aware evaluator
- Key creator metrics display alongside the forecast — transparency that prevents "black box" dismissal
- Niche/category classification — GMV varies by vertical; without it the model has no vertical signal
- Manual input fallback — must ship before live API integration; guarantees the demo always works
- Model version/metadata display — surfaces that this is an ML system backed by MLflow, not a rules engine

**Should have (differentiators, in priority order):**
1. SHAP feature importance (top 3-5 features per prediction) — single highest-leverage differentiator; turns "black box" into "insight engine"
2. Model performance metrics panel (MAPE + coverage on hold-out) — answers "how accurate is this?" with data
3. Confidence interval width as a risk signal — derived from existing p10/p90 outputs; zero additional model work
4. Data provenance note — low effort, high trust signal; also serves as the proxy-data disclaimer

**Defer to v2 / post-pitch:**
- Creator comparison (A vs B) — valuable but doubles prediction UI complexity; note verbally
- Price sensitivity slider — good for second demo meeting
- Historical prediction log — only useful once the demo has enough real usage to populate; seed with synthetic history if including
- Multi-platform aggregation (TikTok, Instagram) — additive complexity with no additional ML signal for a demo
- User authentication, batch CSV upload, LLM-based creator summarization — explicitly anti-features for demo scope

---

### Architecture Approach

The architecture follows a standard offline-training / online-serving ML pipeline pattern. The most critical design decision is the shared feature engineering module: `src/features/engineer.py` must be imported by both the training script and the FastAPI serving layer. Any divergence between training features and serving features causes silent prediction drift — this is the highest-risk architectural failure mode for this class of system.

The build order derived from component dependencies is: PostgreSQL schema first, then static dataset ingestion (bypasses API rate limit issues), then the shared feature engineering module (before either training or serving touch it), then model training + MLflow logging, then FastAPI serving, then Streamlit UI, then live YouTube/Reddit API enrichment last. Live API enrichment is explicitly positioned last because it is additive to a working demo, not a prerequisite.

**Major components:**
1. **Data Ingestion** — fetches from YouTube API v3 / PRAW / Modash; loads static Kaggle/Amazon CSVs; writes raw creator profiles and campaign history to PostgreSQL
2. **PostgreSQL** — single persistence layer for creators, campaigns, feature vectors, API cache, and (optionally) MLflow backend store
3. **Feature Engineering (`src/features/engineer.py`)** — shared module; defines the single source of truth for feature computation used at both training time and inference time
4. **Model Training + MLflow** — loads feature vectors from PostgreSQL; trains XGBoost/LightGBM quantile models; logs all params, metrics, artifacts, and model artifacts to MLflow registry
5. **FastAPI Serving** — loads production model from MLflow registry at startup; handles `/predict` (manual input) and `/enrich/{platform}/{handle}` (live lookup); runs inline feature engineering using the shared module
6. **Streamlit UI** — two-mode input form; calls FastAPI endpoints; displays p10/p50/p90 as metric cards and range chart

---

### Critical Pitfalls

Ten critical and seven moderate/minor pitfalls were identified. The five most impactful for this build:

1. **Training-serving feature skew** — Feature computation written separately in the training script and FastAPI will diverge silently. Define `src/features/engineer.py` once, import everywhere, test both paths. This is not optional.

2. **Data leakage through proxy GMV construction** — If any feature in the training data reflects information that would not be knowable before a campaign ran (e.g., total lifetime views including post-campaign), the model will appear highly accurate in validation and fail completely on live inference. Build a temporal validation split (train before month N, test after) and audit every feature's T=0 eligibility before training.

3. **Conflating Amazon affiliate earnings with campaign GMV** — Affiliate commissions are 1-10% of actual GMV and reflect evergreen organic content, not burst campaign behavior. Use affiliate data as a *feature* (signals audience purchase behavior), not as the GMV label. Construct the label from campaign-level Kaggle datasets.

4. **YouTube API quota exhaustion** — `search.list` costs 100 quota units; the daily quota is 10,000 units. A few batch collection runs will exhaust it. Use `channels.list` + `playlistItems.list` only. Cache all responses in PostgreSQL with a 24-hour TTL. Pre-fetch the 10-15 demo creators before the presentation. Request a quota increase from Google Cloud Console 1-3 days before the demo.

5. **Proxy data framing** — The model is not calibrated on real Entropi campaign data. If the UI shows absolute GMV dollar amounts for well-known creators without a disclaimer, evaluators will dismiss the system when the numbers are wrong. Add a visible data provenance note. Frame the demo as a system capability demonstration. Emphasize relative comparisons (Creator A outperforms Creator B by 40%) over absolute figures.

**Additional high-priority pitfalls:** Quantile crossing when p10 > p50 (add unit test asserting `p10 <= p50 <= p90`); MLflow configuration spiral (start with local file tracking, not PostgreSQL backend); SHAP incompatibility with sklearn Pipeline wrappers (pass bare model to `shap.TreeExplainer`); engagement rate must be normalized within niche category, not used as a raw cross-niche rate.

---

## Implications for Roadmap

Based on combined research, the build order is driven by dependency constraints, not feature priority. The architecture's linear pipeline means each phase genuinely blocks the next.

### Phase 1: Foundation — Schema, Data Sources, and Feature Engineering Module

**Rationale:** PostgreSQL schema must exist before any data flows. The feature engineering module must be locked before training and serving both consume it — changing it later requires retraining. Static dataset ingestion (Kaggle/Amazon CSVs) delivers training data immediately without API rate limit exposure.

**Delivers:** Working database schema with Alembic migrations; loaded training dataset in PostgreSQL; `src/features/engineer.py` with full feature computation logic and unit tests; feature vectors table populated and ready for model training.

**Addresses:** Creator metrics (follower count, engagement rate, posting frequency, niche, avg product price, seasonality index, GMV proxy label)

**Avoids:** Training-serving feature skew (Pitfall 1); data leakage (Pitfall 1 from PITFALLS.md); affiliate earnings conflated with GMV label (Pitfall 2); flat table for JSON storage (Pitfall 13); niche as free-text field (Pitfall 15)

**Research flag:** Standard patterns. No additional research phase needed.

---

### Phase 2: Model Training and Experiment Tracking

**Rationale:** Feature vectors from Phase 1 are the direct input. Model training must precede serving. This phase locks the model artifact that Phase 3 loads at startup.

**Delivers:** Trained XGBoost (and LightGBM comparison) quantile models for p10/p50/p90; MLflow experiment tracking with autolog; model promoted to MLflow registry "Production" stage; hold-out MAPE and coverage (pinball loss) metrics documented; SHAP feature importance computed on hold-out set.

**Uses:** XGBoost 2.0 (`objective="reg:quantileerror"`), LightGBM 4.x (`objective="quantile"`), scikit-learn 1.5, MLflow 2.x with local file tracking, Optuna for hyperparameter search

**Avoids:** Wrong evaluation metric (RMSE instead of pinball loss + coverage) (Pitfall 5); quantile crossing bug (unit test `p10 <= p50 <= p90`) (Pitfall 5); MLflow complexity spiral — start with `file:./mlruns` (Pitfall 8); overfitting small dataset via aggressive regularization and k-fold CV (Pitfall 12); log-scale skew in GMV labels without `np.log1p` transformation (Pitfall 11)

**Research flag:** Standard patterns for quantile regression and MLflow autolog. No additional research phase needed.

---

### Phase 3: FastAPI Serving Layer and Manual Input Mode

**Rationale:** Loads the trained model from Phase 2. Manual input mode must ship before live API integration — it is the fallback that guarantees the demo works regardless of API availability. This phase makes the system usable end-to-end without any external API dependency.

**Delivers:** FastAPI app with `/predict` (manual input), `/health` endpoints; Pydantic v2 request/response schemas; model loaded from MLflow registry at startup; manual entry form fully functional; `/docs` OpenAPI documentation auto-generated.

**Implements:** FastAPI serving layer component; model loader module; inline feature engineering (reusing `src/features/engineer.py` from Phase 1)

**Avoids:** Modash/API dependency blocking demo (Pitfall 10); training-serving skew via shared engineer.py import (Pitfall 1)

**Research flag:** Standard patterns. FastAPI + MLflow model loading is well-documented. No additional research phase needed.

---

### Phase 4: Streamlit Demo UI

**Rationale:** UI depends on stable FastAPI endpoints from Phase 3. This phase delivers the visual demo artifact — the thing the evaluator screenshots. Completing this phase means a working, demonstrable product exists.

**Delivers:** Two-mode Streamlit UI (handle lookup stub + manual entry); p10/p50/p90 displayed as metric cards and range bar chart; confidence interval width displayed as "forecast reliability" signal; SHAP top-3 feature importance displayed per prediction; model version and data provenance note visible in UI.

**Addresses (from FEATURES.md):** Creator metrics display, p10/p50/p90 forecast display, feature importance/SHAP, confidence interval width signal, model version/metadata display, data provenance note

**Avoids:** Proxy data framing failure (Pitfall 9 — data provenance note is mandatory in this phase); live API calls during demo (pre-warm strategy defined here)

**Research flag:** Standard Streamlit patterns. No additional research phase needed.

---

### Phase 5: Live API Enrichment (YouTube + Reddit)

**Rationale:** This phase is additive. Phases 1-4 deliver a fully demonstrable product. Live handle lookup is the "wow" moment that elevates the pitch but does not define it. By building it last, API rate limit debugging cannot block the rest of the demo.

**Delivers:** YouTube Data API v3 integration (`channels.list` + `playlistItems.list`); PRAW Reddit integration (optional, nullable); `/enrich/{platform}/{handle}` FastAPI endpoint; PostgreSQL `creator_cache` table with 24-hour TTL; pre-fetched fixture files for 10-15 demo creators as fallback.

**Avoids:** YouTube quota exhaustion (Pitfall 3 — use channels.list not search.list; cache all responses; request quota increase; fixture fallback); Reddit sparsity (Pitfall 4 — Reddit enrichment is optional and gracefully skipped); Modash dependency (treat as optional enrichment, stub with JSON fixture for demo)

**Research flag:** YouTube API quota behavior and `playlistItems.list` pagination are worth verifying against current Google documentation before building the ingestion module, as quota allocations and API versions do change.

---

### Phase Ordering Rationale

- Phase 1 before everything: PostgreSQL schema is a prerequisite for all data flow; the shared feature engineering module must be defined before training or serving can consume it.
- Phase 2 before Phase 3: The serving layer loads a trained artifact; you cannot serve what does not exist.
- Phase 3 before Phase 4: The UI depends on stable API contracts; building UI before API endpoints are stable causes rework.
- Phase 3 before Phase 5: Manual input must be working before live lookup is added — it is the fallback that keeps the demo alive if API integration hits issues.
- Phase 5 last: Live API enrichment is additive. Building it last means API debugging cannot block the demo.

---

### Research Flags

**Needs `/gsd:research-phase` during planning:**
- **Phase 5 (YouTube API enrichment):** YouTube Data API quota mechanics, `playlistItems.list` pagination behavior, and current quota units per endpoint should be verified against live documentation before implementation. The quota model is well-understood in principle but the specific units for each endpoint variant can change.

**Standard patterns — skip research-phase:**
- **Phase 1 (Schema + Feature Engineering):** PostgreSQL schema design, Alembic migrations, and scikit-learn preprocessing pipeline patterns are thoroughly documented with no ambiguity.
- **Phase 2 (Model Training):** XGBoost 2.0 quantile regression and MLflow autolog are stable, well-documented APIs. Quantile crossing prevention is a known solved problem.
- **Phase 3 (FastAPI Serving):** FastAPI + MLflow model loading patterns are standard and well-documented.
- **Phase 4 (Streamlit UI):** Streamlit layout primitives for this use case are straightforward.

---

## Confidence Assessment

| Area | Confidence | Notes |
|------|------------|-------|
| Stack | MEDIUM | Version numbers drawn from training knowledge (cutoff August 2025); external PyPI verification was unavailable. Core technology choices (XGBoost for quantile regression, FastAPI, MLflow, Streamlit) are HIGH confidence — version pins are MEDIUM. Verify all versions before requirements.txt. |
| Features | MEDIUM-HIGH | Table stakes and anti-features are HIGH confidence — derived from standard ML demo patterns and PROJECT.md requirements. Competitive feature landscape (vs. Modash, CreatorIQ) is MEDIUM — based on training knowledge of those products, not live product verification. |
| Architecture | HIGH | Five-layer ML pipeline pattern is well-established. Training-serving skew prevention via shared feature module is a documented best practice. Build order derived directly from component dependencies — no ambiguity. |
| Pitfalls | MEDIUM-HIGH | YouTube quota mechanics (HIGH), quantile crossing (HIGH), data leakage (HIGH), training-serving skew (HIGH). Modash API specifics (LOW — third-party paid API, may have changed). Reddit sparsity (MEDIUM — domain reasoning). |

**Overall confidence: MEDIUM-HIGH**

The architecture and build order are solid. The model training approach is unambiguous. The main uncertainty is version numbers (verify before pinning) and Modash API commercial terms (treat as a stub for the demo regardless).

---

### Gaps to Address

- **Exact library versions:** Run `pip index versions <package>` for XGBoost, LightGBM, MLflow, FastAPI, Streamlit before writing requirements.txt. Do not use research-derived version numbers directly as pins.
- **Modash API access:** Modash requires a paid plan with API credentials. Build the ingestion module as a JSON fixture stub from the start. Confirm with Entropi whether a Modash account is available before planning live Modash enrichment.
- **YouTube quota allocation:** Verify current quota units per endpoint at https://developers.google.com/youtube/v3/getting-started#quota before building the ingestion module. Submit a quota increase request to Google Cloud Console at Phase 5 start.
- **Kaggle dataset suitability:** The specific Amazon affiliate and influencer Kaggle datasets need to be evaluated for label quality (does any dataset have campaign-level GMV vs. affiliate commission only?) before committing to the proxy label construction strategy. This assessment is needed at Phase 1 start.
- **SHAP version compatibility with sklearn Pipeline:** Verify `shap.TreeExplainer` behavior with the pinned shap version against either bare XGBoost/LightGBM models or sklearn Pipeline wrappers before implementing the explainability feature in Phase 4.

---

## Sources

### Primary (HIGH confidence)
- XGBoost quantile regression (v2.0 native): https://xgboost.readthedocs.io/en/stable/tutorials/quantile_regression.html
- LightGBM quantile objective: https://lightgbm.readthedocs.io/en/latest/Parameters.html#objective
- scikit-learn 1.5 `mean_pinball_loss`: sklearn.metrics documentation
- SQLAlchemy 2.0 migration guide: https://docs.sqlalchemy.org/en/20/changelog/migration_20.html
- "Designing Machine Learning Systems" (Chip Huyen, O'Reilly 2022) — training/serving skew patterns

### Secondary (MEDIUM confidence)
- MLflow model registry and autolog: https://mlflow.org/docs/latest/model-registry.html, https://mlflow.org/docs/latest/tracking/autolog.html
- FastAPI lifespan and Pydantic v2 integration: https://fastapi.tiangolo.com/release-notes/
- YouTube Data API v3 quota documentation: https://developers.google.com/youtube/v3/getting-started#quota
- SHAP TreeExplainer: https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html
- Modash, CreatorIQ, Grin feature set knowledge (training data, knowledge cutoff August 2025)

### Tertiary (LOW confidence — needs live verification)
- Modash API commercial terms and rate limits: https://modash.io (verify current pricing and API availability)
- Exact minor version numbers for all libraries: verify via `pip index versions`

---
*Research completed: 2026-03-17*
*Ready for roadmap: yes*
