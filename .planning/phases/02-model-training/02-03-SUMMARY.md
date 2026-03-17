---
phase: 02-model-training
plan: "03"
subsystem: training
tags: [mlflow, shap, lightgbm, xgboost, model-registry, champion-alias]

requires:
  - phase: 02-model-training (plans 01, 02)
    provides: loader, split, evaluate, train_xgboost, train_lightgbm modules
provides:
  - register_champion() and load_champion() via MLflow 3.x alias API
  - scripts/train.py end-to-end training pipeline entry point
  - artifacts/model_report.json with hold-out MAPE and coverage for both models
  - artifacts/shap_importance.json with 7 features ranked by mean |SHAP|
  - Champion model registered to MLflow as gmv-forecaster@champion
affects: [03-api-ui, serving, deployment]

tech-stack:
  added: [shap 0.51.0 (TreeExplainer)]
  patterns: [MLflow alias-based promotion (set_registered_model_alias), SHAP on bare model not Pipeline, nested run lookup for LightGBM registration]

key-files:
  created:
    - src/training/register.py
    - scripts/train.py
    - artifacts/model_report.json
    - artifacts/shap_importance.json
    - tests/unit/test_mlflow_registry.py
  modified: []

key-decisions:
  - "LightGBM wins model selection (MAPE 3.5640 vs XGBoost 3.5763) -- registered as champion v1"
  - "Rows with null campaign_start dropped before temporal split (62,241 of 150,000) -- these lack temporal ordering for honest evaluation"
  - "SHAP computed on p50 LightGBM model only (not averaged across quantiles) -- most interpretable for Phase 3 UI"
  - "LightGBM p50 nested run used for registration (not parent run) -- parent run has no model artifact"

patterns-established:
  - "Champion model loading: mlflow.pyfunc.load_model('models:/gmv-forecaster@champion') -- Phase 3 serving uses this URI"
  - "SHAP on bare model: shap.TreeExplainer(model) not shap.TreeExplainer(pipeline) -- TreeExplainer requires direct tree access"
  - "Training entry point: python scripts/train.py runs full pipeline end-to-end"

requirements-completed: [MODEL-03, MODEL-05, MODEL-06, MODEL-07]

duration: 5min
completed: 2026-03-17
---

# Phase 2 Plan 03: Model Selection, Registration, and SHAP Summary

**LightGBM p50 model selected as champion (MAPE 3.56) over XGBoost (MAPE 3.58), registered to MLflow with champion alias, SHAP top feature: log_avg_product_price**

## Performance

- **Duration:** 5 min
- **Started:** 2026-03-17T13:36:49Z
- **Completed:** 2026-03-17T13:42:00Z
- **Tasks:** 2
- **Files modified:** 5

## Accomplishments

- Created `src/training/register.py` with `register_champion()` and `load_champion()` using MLflow 3.x alias API (no deprecated stages)
- Built `scripts/train.py` end-to-end pipeline: loads 87,759 rows from PostgreSQL, trains XGBoost + LightGBM, evaluates on temporal hold-out, selects winner, registers champion, computes SHAP
- LightGBM selected as champion by p50 MAPE (3.5640 vs XGBoost 3.5763), registered as gmv-forecaster v1 with "champion" alias
- SHAP feature importance computed on bare LightGBM model: top features are log_avg_product_price (0.358), niche_encoded (0.184), engagement_rate_normalized (0.033)
- Champion model loadable via `models:/gmv-forecaster@champion` -- ready for Phase 3 serving

## Model Results

| Metric | XGBoost | LightGBM | Winner |
|--------|---------|----------|--------|
| MAPE (dollar scale) | 3.5763 | 3.5640 | LightGBM |
| Coverage (p10-p90) | 0.7899 | 0.7821 | XGBoost |
| Pinball p10 | 20,146 | 20,208 | XGBoost |
| Pinball p50 | 56,536 | 56,539 | XGBoost |
| Pinball p90 | 20,238 | 20,323 | XGBoost |

**Selection criteria:** Lower p50 MAPE on temporal hold-out set (dollar scale via np.expm1).

## SHAP Feature Importance (Top 5)

| Rank | Feature | Mean |SHAP| |
|------|---------|-------------|
| 1 | log_avg_product_price | 0.3576 |
| 2 | niche_encoded | 0.1838 |
| 3 | engagement_rate_normalized | 0.0329 |
| 4 | seasonality_index | 0.0165 |
| 5 | log_subscriber_count | 0.0000 |

## Task Commits

Each task was committed atomically:

1. **Task 1: MLflow registration module (TDD)** - `1b44a66` (test: failing tests) + `4981461` (feat: implementation)
2. **Task 2: End-to-end training script** - `853f21c` (feat: train.py + artifacts)

## Files Created/Modified

- `src/training/register.py` - MLflow champion registration and loading via alias API
- `scripts/train.py` - End-to-end training pipeline entry point
- `artifacts/model_report.json` - Hold-out metrics for both models + winner designation
- `artifacts/shap_importance.json` - Global SHAP feature importance (7 features)
- `tests/unit/test_mlflow_registry.py` - 3 unit tests for MLflow registry

## Decisions Made

- LightGBM wins model selection (MAPE 3.5640 vs XGBoost 3.5763) -- registered as champion v1
- Rows with null campaign_start dropped before temporal split (62,241 of 150,000) -- these lack temporal ordering for honest evaluation
- SHAP computed on p50 LightGBM model only (not averaged across quantiles) -- most interpretable for Phase 3 UI display
- LightGBM p50 nested run used for registration (not parent run) -- parent run has no model artifact, p50 nested run contains the logged model

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 3 - Blocking] Null campaign_start rows breaking temporal split**
- **Found during:** Task 2 (training script execution)
- **Issue:** 62,241 of 150,000 feature vector rows have null campaign_start from the JOIN, causing `is_monotonic_increasing` assertion to fail in temporal_split()
- **Fix:** Added dropna(subset=["campaign_start"]) in scripts/train.py before calling temporal_split, with informative log message
- **Files modified:** scripts/train.py
- **Verification:** Training pipeline completes; 87,759 rows used for training
- **Committed in:** 853f21c (Task 2 commit)

**2. [Rule 3 - Blocking] LightGBM nested run ID needed for model registration**
- **Found during:** Task 2 (training script execution)
- **Issue:** register_champion() was called with LightGBM parent run ID, but the p50 model artifact was logged in a nested run. MLflow could not find artifact "lgbm-p50" under the parent run.
- **Fix:** Added MlflowClient search_runs() to find the nested run matching "lightgbm-p50" under the parent run, then used the nested run ID for registration
- **Files modified:** scripts/train.py
- **Verification:** Champion model registered and loadable via models:/gmv-forecaster@champion
- **Committed in:** 853f21c (Task 2 commit)

**3. [Rule 1 - Bug] Docstring contained banned string "transition_model_version_stage"**
- **Found during:** Task 1 (test execution)
- **Issue:** test_no_deprecated_stages greps register.py for the deprecated API name; docstring mentions it in narrative text
- **Fix:** Reworded docstring to say "deprecated stage-based promotion API" instead of the exact function name
- **Files modified:** src/training/register.py
- **Verification:** All 3 MLflow registry tests pass
- **Committed in:** 4981461 (Task 1 commit)

---

**Total deviations:** 3 auto-fixed (1 bug, 2 blocking)
**Impact on plan:** All auto-fixes necessary for correctness. No scope creep.

## Issues Encountered

- MLflow `artifact_path` deprecation warnings appear during LightGBM autolog (mlflow.lightgbm.autolog uses the old parameter internally). These are warnings only, not errors -- the autolog still works correctly.

## User Setup Required

None - no external service configuration required.

## Next Phase Readiness

- Champion model registered and loadable via `models:/gmv-forecaster@champion` -- Phase 3 serving layer calls `load_champion()` at startup
- `artifacts/model_report.json` provides MAPE and coverage metrics for Phase 3 UI display
- `artifacts/shap_importance.json` provides ranked feature importance for Phase 3 explainability UI
- Full test suite (43 tests) green across Phase 1 + Phase 2

## Self-Check: PASSED

All 5 files verified present. All 3 task commits verified in git log.

---
*Phase: 02-model-training*
*Completed: 2026-03-17*
