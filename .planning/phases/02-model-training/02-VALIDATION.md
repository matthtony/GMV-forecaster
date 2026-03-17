---
phase: 2
slug: model-training
status: draft
nyquist_compliant: false
wave_0_complete: false
created: 2026-03-17
---

# Phase 2 — Validation Strategy

> Per-phase validation contract for feedback sampling during execution.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | pytest 8.x |
| **Config file** | `pytest.ini` (exists from Phase 1) |
| **Quick run command** | `pytest tests/unit/ -q` |
| **Full suite command** | `pytest tests/ -q` |
| **Estimated runtime** | ~15 seconds (unit tests only; model training itself is a script, not a test) |

---

## Sampling Rate

- **After every task commit:** Run `pytest tests/unit/ -q`
- **After every plan wave:** Run `pytest tests/ -q`
- **Before `/gsd:verify-work`:** Full suite must be green
- **Max feedback latency:** 15 seconds

---

## Per-Task Verification Map

| Task ID | Plan | Wave | Requirement | Test Type | Automated Command | Status |
|---------|------|------|-------------|-----------|-------------------|--------|
| data-split | 02-01 | 1 | MODEL-05 | unit | `pytest tests/unit/test_data_split.py -q` | ⬜ pending |
| xgboost-train | 02-01 | 1 | MODEL-03 | script | `python scripts/train_xgboost.py --dry-run && pytest tests/unit/test_quantile_outputs.py -q` | ⬜ pending |
| lgbm-train | 02-01 | 1 | MODEL-04 | script | `python scripts/train_lgbm.py --dry-run` | ⬜ pending |
| model-eval | 02-02 | 2 | MODEL-05, MODEL-07 | unit | `pytest tests/unit/test_evaluation.py -q` | ⬜ pending |
| mlflow-register | 02-02 | 2 | MODEL-06 | unit | `pytest tests/unit/test_mlflow_registry.py -q` | ⬜ pending |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

---

## Wave 0 Requirements

- [ ] `tests/unit/test_data_split.py` — stubs for MODEL-05 (temporal split)
- [ ] `tests/unit/test_quantile_outputs.py` — stubs for MODEL-03 (p10 <= p50 <= p90 assertion)
- [ ] `tests/unit/test_evaluation.py` — stubs for MODEL-05, MODEL-07 (MAPE on dollar scale, pinball loss)
- [ ] `tests/unit/test_mlflow_registry.py` — stubs for MODEL-06 (alias-based registry, champion alias)

---

## Manual-Only Verifications

| Behavior | Requirement | Why Manual | Test Instructions |
|----------|-------------|------------|-------------------|
| MLflow UI shows experiment runs | MODEL-06 | Requires browser | Run `mlflow ui --backend-store-uri file:./mlruns` and verify runs appear at localhost:5000 |
| Hold-out MAPE is plausible | MODEL-07 | Requires judgment on value range | Check logged MAPE in MLflow — should be 50-150% on dollar scale (not 3-5% log scale) |
| Champion alias loads correctly | MODEL-06 | End-to-end load test | Run `python -c "import mlflow; m = mlflow.pyfunc.load_model('models:/gmv-forecaster@champion'); print('loaded')"` |

---

## Validation Sign-Off

- [ ] All tasks have `<automated>` verify or Wave 0 dependencies
- [ ] Sampling continuity: no 3 consecutive tasks without automated verify
- [ ] Wave 0 covers all MISSING references
- [ ] No watch-mode flags
- [ ] Feedback latency < 15s
- [ ] `nyquist_compliant: true` set in frontmatter

**Approval:** pending
