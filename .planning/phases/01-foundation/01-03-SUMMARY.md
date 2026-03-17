---
phase: 01-foundation
plan: "03"
subsystem: database
tags: [pandas, sqlalchemy, kaggle, postgresql, ingestion, feature-engineering]

# Dependency graph
requires:
  - phase: 01-foundation-01
    provides: ORM models (Creator, Campaign, FeatureVector), Alembic migration, SessionLocal
  - phase: 01-foundation-02
    provides: engineer_features() shared module, NICHE_TAXONOMY, artifacts/niche_medians.json pattern
provides:
  - src/ingestion/kaggle_loader.py — load_roi_dataset() ingests Kaggle ROI CSV into creators/campaigns tables
  - src/ingestion/label_builder.py — build_gmv_proxy() constructs GMV label as product_sales * category_price
  - scripts/ingest_static.py — entry point: CSV ingestion then feature vector rebuild
  - scripts/rebuild_features.py — recomputes feature_vectors table from raw tables without re-ingesting
  - artifacts/niche_medians.json — niche engagement medians saved for serving-time normalization
  - tests/unit/test_label_builder.py — 5 tests verifying DATA-05 proxy label formula
  - tests/unit/test_ingestion.py — 3 tests verifying DATA-04 CSV ingestion behavior
affects:
  - phase 02 model training (consumes feature_vectors table and niche_medians.json)
  - phase 03 serving (loads niche_medians.json at startup for engineer_features() normalization)

# Tech tracking
tech-stack:
  added: []
  patterns:
    - "Ingestion creates one Creator + one Campaign ORM row per CSV row; session.flush() after Creator to obtain creator.id before Campaign insert"
    - "GMV proxy = product_sales * CATEGORY_PRICE_DEFAULTS[niche]; documented assumption, not affiliate commissions"
    - "Niche normalization via NICHE_MAP lookup during ingestion — raw Kaggle strings never stored in niche_category column"
    - "rebuild_features.py is a safe idempotent re-run script (if_exists='replace') — feature_vectors is always derived from raw tables"
    - "niche_engagement_medians passed as parameter to engineer_features() and serialized to artifacts/niche_medians.json (not recomputed per-request)"

key-files:
  created:
    - src/ingestion/__init__.py
    - src/ingestion/label_builder.py
    - src/ingestion/kaggle_loader.py
    - scripts/rebuild_features.py
    - scripts/ingest_static.py
    - data/raw/.gitkeep
    - artifacts/.gitkeep
    - tests/unit/test_label_builder.py
    - tests/unit/test_ingestion.py
  modified:
    - .gitignore (replaced artifacts/ blanket rule with specific file-type exclusions)

key-decisions:
  - "GMV proxy label is product_sales * CATEGORY_PRICE_DEFAULTS[niche] — not affiliate commissions (DATA-05 explicit anti-pattern)"
  - "Creator rows are synthetic (platform=kaggle_static, handle=kaggle_{campaign_id}) — ROI dataset has no real creator identities"
  - "subscriber_count stored as None for Kaggle ROI rows — this dataset has no follower counts (Pitfall 5); needs second dataset enrichment"
  - ".gitignore artifacts/ blanket rule replaced with targeted exclusions to allow artifacts/.gitkeep to be tracked"
  - "rebuild_features.py uses if_exists=replace on feature_vectors — safe re-run semantics; feature vectors are always derivable from raw tables"

patterns-established:
  - "Pattern: session.flush() before campaign insert to obtain ORM-assigned creator.id without committing"
  - "Pattern: Decimal columns from SQLAlchemy Numeric must be cast to float() before pytest.approx comparison"

requirements-completed: [DATA-04, DATA-05]

# Metrics
duration: 8min
completed: 2026-03-17
---

# Phase 01 Plan 03: Kaggle Ingestion and GMV Proxy Label Summary

**Kaggle ROI dataset ingestion with product_sales * category_price GMV proxy label, niche normalization to 15-value taxonomy, and idempotent feature vector rebuild script**

## Performance

- **Duration:** ~8 min
- **Started:** 2026-03-17T10:26:00Z
- **Completed:** 2026-03-17T10:34:00Z
- **Tasks:** 2 of 3 (Task 3 is human-verify checkpoint — awaiting verification)
- **Files modified:** 9 created, 1 modified

## Accomplishments

- Ingestion module loads Kaggle ROI CSV rows as synthetic Creator + Campaign ORM rows, with niche normalized to NICHE_TAXONOMY during ingestion (not stored as raw strings)
- GMV proxy label built as `product_sales * CATEGORY_PRICE_DEFAULTS[niche]` — documented assumption, explicitly not affiliate commissions (DATA-05)
- Feature vector rebuild script calls `engineer_features()` from shared module — zero duplicated feature logic
- Niche engagement medians computed from training data and serialized to `artifacts/niche_medians.json` for serving-time use
- All 8 unit tests pass (5 label builder, 3 ingestion)

## Task Commits

Each task committed atomically:

1. **Task 1: Create ingestion modules, label builder, and their tests** - `84a33f7` (feat)
2. **Task 2: Create feature vector rebuild script and niche medians artifact** - `f22e6cc` (feat)
3. **Task 3: Verify end-to-end ingestion on PostgreSQL** - *awaiting human verification*

## Files Created/Modified

- `src/ingestion/__init__.py` - Empty package init
- `src/ingestion/label_builder.py` - build_gmv_proxy() with CATEGORY_PRICE_DEFAULTS for all 15 NICHE_TAXONOMY entries
- `src/ingestion/kaggle_loader.py` - load_roi_dataset() with normalize_niche(), Creator+Campaign batch insert
- `scripts/rebuild_features.py` - rebuild() loads raw tables, calls engineer_features(), saves niche_medians.json, writes feature_vectors
- `scripts/ingest_static.py` - Entry point: chains load_roi_dataset() then rebuild()
- `data/raw/.gitkeep` - Directory placeholder for Kaggle CSVs
- `artifacts/.gitkeep` - Directory placeholder for niche_medians.json and other artifacts
- `tests/unit/test_label_builder.py` - 5 tests: formula, unknown category, zero sales, taxonomy coverage, anti-commission
- `tests/unit/test_ingestion.py` - 3 tests: normalize_niche, row count, engagement rate derivation
- `.gitignore` - Replaced `artifacts/` blanket exclude with targeted exclusions so artifacts/.gitkeep is trackable

## Decisions Made

- GMV proxy is `product_sales * CATEGORY_PRICE_DEFAULTS[niche]` — not affiliate commissions (DATA-05 explicit anti-pattern). Commission data is 1-10% of actual GMV and would calibrate the model to the wrong target.
- Creator rows are synthetic (`platform="kaggle_static"`, `handle=f"kaggle_{campaign_id}"`) because the Kaggle ROI dataset has no real creator identities.
- `subscriber_count=None` for all Kaggle ROI rows — this dataset does not include follower counts (Pitfall 5 from research). Phase 2 may need to enrich from a second dataset.
- `artifacts/` gitignore rule replaced with file-type specific excludes so the directory placeholder can be committed.
- Feature vectors table uses `if_exists="replace"` in rebuild — safe idempotent re-run semantics.

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 1 - Bug] Cast Decimal to float in engagement rate assertion**
- **Found during:** Task 1 (test_engagement_rate_computed)
- **Issue:** SQLAlchemy `Numeric` columns return `decimal.Decimal` objects. `pytest.approx` cannot subtract `float - Decimal` and raises `TypeError`.
- **Fix:** Added `float()` cast: `assert float(creator.avg_engagement_rate) == pytest.approx(0.05, rel=1e-2)`
- **Files modified:** tests/unit/test_ingestion.py
- **Verification:** pytest exits 0 with all 8 tests passing
- **Committed in:** 84a33f7 (Task 1 commit)

**2. [Rule 3 - Blocking] Fixed .gitignore preventing artifacts/.gitkeep from being staged**
- **Found during:** Task 2 (git add artifacts/.gitkeep)
- **Issue:** `.gitignore` contained `artifacts/` which blocks the entire directory, including `.gitkeep`. Git refused to stage the file.
- **Fix:** Replaced the blanket `artifacts/` rule with specific exclusions (`artifacts/*.db`, `artifacts/mlflow_*`) that block MLflow data files while allowing `.gitkeep` to be tracked.
- **Files modified:** .gitignore
- **Verification:** `git add artifacts/.gitkeep` succeeds; git status shows the file staged
- **Committed in:** f22e6cc (Task 2 commit)

---

**Total deviations:** 2 auto-fixed (1 Rule 1 bug, 1 Rule 3 blocking)
**Impact on plan:** Both fixes required for correctness and successful task completion. No scope creep.

## Issues Encountered

None beyond the auto-fixed deviations above.

## User Setup Required

**Task 3 requires manual PostgreSQL verification.** Before continuing:

1. Ensure PostgreSQL is running: `psql -U postgres -c "\l"`
2. Create the database if needed: `createdb -U postgres gmv_forecaster`
3. Run migration: `cd "/Users/matthewanthony/Documents/Files/Documents/Job Searching/Job Searching Year 4/Entropi/Demo Code" && alembic upgrade head`
4. Download the Kaggle dataset: `kaggle datasets download -d tfisthis/influencer-marketing-roi-dataset -p data/raw/ --unzip`
5. Run ingestion: `python scripts/ingest_static.py data/raw/influencer_roi.csv`
6. Verify counts in creators, campaigns, feature_vectors tables
7. Check `artifacts/niche_medians.json` exists and contains niche->median mapping
8. Run full test suite: `pytest tests/ -x -q`

## Next Phase Readiness

- Code complete: ingestion, label builder, rebuild script all implemented and unit-tested
- Awaiting Task 3 (human-verify checkpoint): end-to-end PostgreSQL verification with real Kaggle data
- Phase 2 model training can proceed once feature_vectors table is populated and test suite is fully green

## Self-Check

- [x] src/ingestion/label_builder.py created with build_gmv_proxy() and CATEGORY_PRICE_DEFAULTS (15 entries)
- [x] src/ingestion/kaggle_loader.py created with load_roi_dataset() and normalize_niche()
- [x] scripts/rebuild_features.py created with rebuild() -> int
- [x] scripts/ingest_static.py created with if __name__ == "__main__":
- [x] 8 unit tests pass
- [x] Scripts parse without SyntaxError
- [x] Task 1 commit: 84a33f7
- [x] Task 2 commit: f22e6cc

---
*Phase: 01-foundation*
*Completed: 2026-03-17 (partial — awaiting Task 3 human-verify checkpoint)*
