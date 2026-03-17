---
phase: 1
slug: foundation
status: draft
nyquist_compliant: false
wave_0_complete: false
created: 2026-03-17
---

# Phase 1 — Validation Strategy

> Per-phase validation contract for feedback sampling during execution.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | pytest 8.x |
| **Config file** | `pytest.ini` or `pyproject.toml [tool.pytest.ini_options]` — Wave 0 installs |
| **Quick run command** | `pytest tests/unit/ -q` |
| **Full suite command** | `pytest tests/ -q` |
| **Estimated runtime** | ~10 seconds |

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
| schema | 01 | 1 | DATA-01, DATA-02, DATA-03 | integration | `alembic upgrade head && pytest tests/unit/test_schema.py -q` | ⬜ pending |
| ingest | 01 | 2 | DATA-04, DATA-05 | unit | `pytest tests/unit/test_ingestion.py -q` | ⬜ pending |
| engineer | 01 | 3 | MODEL-01, MODEL-02 | unit | `pytest tests/unit/test_engineer.py -q` | ⬜ pending |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

---

## Wave 0 Requirements

- [ ] `tests/__init__.py` — test package init
- [ ] `tests/unit/__init__.py` — unit test package
- [ ] `tests/unit/test_schema.py` — stubs for DATA-01, DATA-02, DATA-03
- [ ] `tests/unit/test_ingestion.py` — stubs for DATA-04, DATA-05
- [ ] `tests/unit/test_engineer.py` — stubs for MODEL-01, MODEL-02
- [ ] `tests/conftest.py` — shared fixtures (e.g., in-memory SQLite or test PostgreSQL connection)
- [ ] `pytest` install confirmed in requirements.txt

---

## Manual-Only Verifications

| Behavior | Requirement | Why Manual | Test Instructions |
|----------|-------------|------------|-------------------|
| PostgreSQL running and reachable | DATA-01 | Depends on local system PostgreSQL service | Run `psql -U postgres -c "\l"` and confirm DB exists |
| Kaggle CSV downloads present | DATA-04 | File system / network download | Confirm CSV files exist in `data/raw/` before running ingestion |
| GMV proxy label sanity check | DATA-05 | Requires human judgment on value range | Query `SELECT MIN(gmv_proxy), MAX(gmv_proxy), AVG(gmv_proxy) FROM campaigns` and confirm plausible range |

---

## Validation Sign-Off

- [ ] All tasks have `<automated>` verify or Wave 0 dependencies
- [ ] Sampling continuity: no 3 consecutive tasks without automated verify
- [ ] Wave 0 covers all MISSING references
- [ ] No watch-mode flags
- [ ] Feedback latency < 15s
- [ ] `nyquist_compliant: true` set in frontmatter

**Approval:** pending
