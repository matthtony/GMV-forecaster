---
phase: 02-model-training
plan: "01"
subsystem: training
tags: [xgboost, lightgbm, mlflow, optuna, shap, pandas, numpy, sklearn, quantile-regression, temporal-split]

# Dependency graph
requires:
  - phase: 01-foundation
    provides: src/db/session.py engine, src/db/models.py FeatureVector/Campaign, src/features/engineer.py FEATURE_COLS

provides:
  - src/training/__init__.py (package init)
  - src/training/loader.py with load_feature_vectors() returning chronologically-sorted DataFrame from PostgreSQL
  - src/training/split.py with temporal_split(), FEATURE_COLS (7 cols), TARGET_COL
  - src/training/evaluate.py with evaluate_quantile_model() and clamp_quantiles()
  - tests/unit/test_data_split.py (3 tests)
  - tests/unit/test_evaluation.py (5 tests)
  - Phase 2 deps installed: xgboost==3.2.0, lightgbm==4.6.0, mlflow==3.10.1, optuna==4.8.0, shap==0.51.0

affects:
  - 02-02 (XGBoost training — imports temporal_split, evaluate_quantile_model)
  - 02-03 (LightGBM training — imports temporal_split, evaluate_quantile_model)
  - 02-04 (model registration — imports evaluate metrics)
  - 03-api (serving layer — imports FEATURE_COLS, TARGET_COL from split.py)

# Tech tracking
tech-stack:
  added:
    - xgboost==3.2.0
    - lightgbm==4.6.0
    - mlflow==3.10.1 (local file tracking at file:./mlruns)
    - optuna==4.8.0
    - shap==0.51.0
  patterns:
    - Temporal train/test split via campaign_start ORDER BY in SQL; assertion in split.py guards against unsorted input
    - MAPE evaluated on np.expm1(log_gmv_proxy) — dollar scale, not log scale
    - Quantile crossing handled by clamp_quantiles() post-processing (p10 <= p50 <= p90)
    - evaluate_quantile_model returns dict with 5 keys: mape, coverage_p10_p90, pinball_p10, pinball_p50, pinball_p90
    - TDD pattern: failing tests committed first (RED), then implementation (GREEN)

key-files:
  created:
    - src/training/__init__.py
    - src/training/loader.py
    - src/training/split.py
    - src/training/evaluate.py
    - tests/unit/test_data_split.py
    - tests/unit/test_evaluation.py
  modified:
    - requirements.txt (added 5 Phase 2 deps)
    - tests/conftest.py (added synthetic_feature_df fixture)

key-decisions:
  - "MAPE computed on np.expm1 dollar values, not log-scale — guards against compressed log-scale errors misrepresenting actual GMV accuracy"
  - "temporal_split asserts df['campaign_start'].is_monotonic_increasing — loader guarantees ORDER BY but assertion provides defense-in-depth"
  - "clamp_quantiles returns a COPY, never modifies input — caller retains original predictions for debugging"
  - "synthetic_feature_df fixture in tests/conftest.py (not unit test file) — shared across test_data_split.py and future training tests"

patterns-established:
  - "Pattern 1 (temporal split): Always ORDER BY campaign_start in loader SQL + assert monotonic in split.py"
  - "Pattern 2 (MAPE): Always np.expm1 both y_true and preds before any metric computation"
  - "Pattern 3 (quantile clamping): Apply clamp_quantiles() before evaluate_quantile_model() to ensure valid interval ordering"
  - "Pattern 4 (evaluation dict): evaluate_quantile_model always returns exactly 5 keys — downstream code can safely index by name"

requirements-completed: [MODEL-05, MODEL-07]

# Metrics
duration: 4min
completed: 2026-03-17
---

# Phase 2 Plan 01: Training Infrastructure Summary

**Temporal split pipeline with dollar-scale MAPE evaluation using np.expm1, quantile crossing guard (clamp_quantiles), and 5 Phase 2 deps installed at pinned versions (xgboost==3.2.0, lightgbm==4.6.0, mlflow==3.10.1, optuna==4.8.0, shap==0.51.0)**

## Performance

- **Duration:** 4 min
- **Started:** 2026-03-17T13:23:45Z
- **Completed:** 2026-03-17T13:28:43Z
- **Tasks:** 2
- **Files modified:** 8

## Accomplishments

- Installed all 5 Phase 2 Python dependencies at pinned versions; 36-test suite stays green with no regressions
- Created `src/training/` package with loader, split, and evaluate modules — all importable and fully tested
- 8 new unit tests covering temporal ordering, dtype correctness, dollar-scale MAPE, quantile clamping, and empirical coverage

## Task Commits

Each task was committed atomically:

1. **Task 1: Install Phase 2 deps and create training data pipeline** - `13f8686` (feat)
2. **Task 2: TDD RED — failing tests for evaluation and split** - `3c1894c` (test)
3. **Task 2: TDD GREEN — implement evaluate.py** - `8ad2ac7` (feat)

**Plan metadata:** (docs commit — next)

_Note: Task 2 used TDD pattern with separate RED (test) and GREEN (feat) commits._

## Files Created/Modified

- `src/training/__init__.py` — empty package init
- `src/training/loader.py` — `load_feature_vectors()` using `pd.read_sql(text(query), engine)` with `ORDER BY c.campaign_start`
- `src/training/split.py` — `temporal_split()`, `FEATURE_COLS` (7 cols), `TARGET_COL`; asserts monotonic ordering
- `src/training/evaluate.py` — `evaluate_quantile_model()` with `np.expm1` dollar-scale MAPE; `clamp_quantiles()` for quantile crossing
- `tests/unit/test_data_split.py` — 3 tests: temporal ordering, shapes, float64 dtype
- `tests/unit/test_evaluation.py` — 5 tests: metric keys, dollar-scale MAPE proof, clamp fix, clamp noop, perfect coverage
- `tests/conftest.py` — added `synthetic_feature_df` fixture (50-row DataFrame with weekly campaign_start dates)
- `requirements.txt` — added xgboost==3.2.0, lightgbm==4.6.0, mlflow==3.10.1, optuna==4.8.0, shap==0.51.0

## Decisions Made

- MAPE is computed on `np.expm1` dollar values, not log-scale — confirmed by `test_mape_computed_on_dollars` which proves the two scales differ
- `temporal_split` asserts `df["campaign_start"].is_monotonic_increasing` for defense-in-depth (loader guarantees ORDER BY but assertion guards against callers who bypass the loader)
- `clamp_quantiles` returns a copy, never modifies input in place — safe for callers who need original predictions
- `synthetic_feature_df` fixture placed in `tests/conftest.py` (shared) rather than a per-file fixture — available to both split and evaluation tests, and to future training tests in plans 02 and 03

## Deviations from Plan

None - plan executed exactly as written.

## Issues Encountered

None.

## User Setup Required

None - no external service configuration required. PostgreSQL connection is already configured from Phase 1.

## Next Phase Readiness

- `src/training/` package complete: loader, split, evaluate all importable and tested
- All Phase 2 dependencies installed at pinned versions
- Ready for Plan 02: XGBoost multi-quantile model training (`train_xgboost.py`)
- Ready for Plan 03: LightGBM three-model training (`train_lightgbm.py`)
- Callers import: `from src.training.split import temporal_split, FEATURE_COLS, TARGET_COL` and `from src.training.evaluate import evaluate_quantile_model, clamp_quantiles`

---
*Phase: 02-model-training*
*Completed: 2026-03-17*
