---
phase: 02-model-training
plan: "02"
subsystem: training
tags: [xgboost, lightgbm, mlflow, quantile-regression, model-training]

# Dependency graph
requires:
  - phase: 02-01
    provides: evaluate.py (clamp_quantiles, evaluate_quantile_model), split.py (FEATURE_COLS, temporal_split), loader.py (load_feature_vectors)
provides:
  - src/training/train_xgboost.py — train_xgboost() returning (XGBRegressor, run_id), single-pass (n,3) multi-quantile output
  - src/training/train_lightgbm.py — train_lightgbm() returning (dict[str,LGBMRegressor], run_id), three-model approach
  - tests/unit/test_quantile_outputs.py — 4 unit tests verifying output shapes and quantile ordering
affects:
  - 02-03 (model comparison and registry promotion consumes train_xgboost and train_lightgbm)
  - 03 (serving layer loads champion model from MLflow registry)

# Tech tracking
tech-stack:
  added:
    - libomp 22.1.1 (brew) — OpenMP runtime required by XGBoost dylib on macOS
  patterns:
    - XGBoost single-pass multi-quantile: reg:quantileerror + tree_method=hist + quantile_alpha=np.array([0.1,0.5,0.9]) -> shape (n,3)
    - LightGBM three-model quantile: one LGBMRegressor per alpha under nested MLflow runs
    - MLflow 3.x log_model: name= parameter (not artifact_path=)
    - clamp_quantiles applied to XGBoost output before asserting or logging predictions

key-files:
  created:
    - src/training/train_xgboost.py
    - src/training/train_lightgbm.py
    - tests/unit/test_quantile_outputs.py
  modified: []

key-decisions:
  - "XGBoost uses single-pass quantile_alpha array (not three separate models) — native multi-quantile avoids quantile crossing inconsistencies"
  - "LightGBM three models grouped under a parent MLflow run for clean experiment organization"
  - "clamp_quantiles applied inside train_xgboost before asserting shape — defense-in-depth for downstream callers"

patterns-established:
  - "Pattern: XGBoost quantile output always run through clamp_quantiles before use"
  - "Pattern: LightGBM models keyed by quantile name (p10/p50/p90) in dict to prevent mislabeling"
  - "Pattern: MLflow nested runs for multi-model experiments (parent groups all quantiles)"

requirements-completed: [MODEL-03, MODEL-04]

# Metrics
duration: 3min
completed: 2026-03-17
---

# Phase 2 Plan 02: Model Training Summary

**XGBoost single-pass multi-quantile (reg:quantileerror, tree_method=hist) producing shape (n,3) and three-model LightGBM comparison — both logged to MLflow 3.x with name= API**

## Performance

- **Duration:** ~3 min
- **Started:** 2026-03-17T13:31:25Z
- **Completed:** 2026-03-17T13:34:13Z
- **Tasks:** 1 (TDD: test + feat commits)
- **Files created:** 3

## Accomplishments

- XGBoost training module with native multi-quantile output (reg:quantileerror, quantile_alpha=[0.1,0.5,0.9]) producing shape (n,3) in a single model pass
- LightGBM training module with three separate models (alpha=0.1/0.5/0.9) grouped under a parent MLflow run with nested child runs per quantile
- 4 unit tests verifying output shapes and p10<=p50<=p90 ordering after clamp_quantiles
- Both modules use MLflow 3.x name= parameter (no artifact_path=) with autolog enabled

## Task Commits

Each task was committed atomically (TDD approach):

1. **TDD RED — test_quantile_outputs.py** - `336e430` (test)
2. **TDD GREEN — train_xgboost.py + train_lightgbm.py** - `210f09f` (feat)

_Note: TDD tasks have separate test and feat commits. No refactor phase needed._

## Files Created/Modified

- `tests/unit/test_quantile_outputs.py` — 4 unit tests: XGBoost output shape, quantile ordering, LightGBM p50 shape, LightGBM three-model stacking
- `src/training/train_xgboost.py` — train_xgboost() with reg:quantileerror, tree_method=hist, clamp_quantiles assertion, MLflow 3.x log_model
- `src/training/train_lightgbm.py` — train_lightgbm() with three nested MLflow runs (p10/p50/p90), MLflow 3.x log_model

## Decisions Made

- XGBoost uses quantile_alpha=np.array([0.1,0.5,0.9]) for single-pass output — avoids training three separate models which would introduce quantile crossing inconsistencies between models
- LightGBM three models are grouped under a parent MLflow run for experiment organization — parent run_id is returned for Plan 03 model comparison
- clamp_quantiles is applied inside train_xgboost (not just in tests) — defensive post-processing for all callers

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 3 - Blocking] Installed missing libomp OpenMP runtime**
- **Found during:** Task 1 (TDD RED phase — running test_quantile_outputs.py)
- **Issue:** XGBoost dylib on macOS requires libomp (`/opt/homebrew/opt/libomp/lib/libomp.dylib`) which was not installed; XGBoost raised `XGBoostError: XGBoost Library (libxgboost.dylib) could not be loaded`
- **Fix:** `brew install libomp` — installs to `/opt/homebrew/opt/libomp/` which is the exact rpath XGBoost searches
- **Files modified:** None (system-level install)
- **Verification:** Tests ran immediately after install; 4/4 passed
- **Committed in:** Brew install, not a file commit

---

**Total deviations:** 1 auto-fixed (1 blocking system dependency)
**Impact on plan:** Single system dependency fix; no scope creep. All planned files created as specified.

## Issues Encountered

- XGBoost could not load libxgboost.dylib on first test run — missing libomp on macOS. Resolved immediately with `brew install libomp`. XGBoost's keg-only brew formula expects libomp at `/opt/homebrew/opt/libomp/lib/libomp.dylib` which matches the rpath baked into the dylib.

## User Setup Required

None — libomp is installed at the system level; no environment variables or dashboard configuration needed.

## Next Phase Readiness

- Plan 02-03 (model comparison and registry) can consume train_xgboost() and train_lightgbm() immediately
- Both functions return (model/models_dict, run_id) — run_id enables Plan 03 to register the winner to MLflow registry
- MLflow experiments "gmv-forecaster-xgboost" and "gmv-forecaster-lightgbm" will be created on first training run
- Full test suite is green (40 tests passing)

---
*Phase: 02-model-training*
*Completed: 2026-03-17*

## Self-Check: PASSED

- FOUND: src/training/train_xgboost.py
- FOUND: src/training/train_lightgbm.py
- FOUND: tests/unit/test_quantile_outputs.py
- FOUND: .planning/phases/02-model-training/02-02-SUMMARY.md
- FOUND commit: 336e430 (test — RED phase)
- FOUND commit: 210f09f (feat — GREEN phase)
