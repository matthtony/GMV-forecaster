# GMV Forecaster

## What This Is

A portfolio demo for Entropi — an influencer marketing platform — that predicts 30-day Gross Merchandise Value (GMV) for creator campaigns. Given a creator's profile (looked up live from YouTube/Reddit or entered manually), the system returns p10/p50/p90 GMV confidence intervals powered by a trained XGBoost/LightGBM model.

## Core Value

Given a creator, predict how much GMV their campaign will generate — with honest uncertainty bounds (p10/p50/p90).

## Requirements

### Validated

(None yet — ship to validate)

### Active

- [ ] Ingest creator data from YouTube Data API v3, Reddit (PRAW), and Modash
- [ ] Supplement with public datasets (Amazon affiliate/influencer data, Kaggle campaign datasets) for GMV ground truth
- [ ] Engineer features: follower count, engagement rate, posting frequency, niche category, avg product price, audience demographics, seasonality index, past GMV proxy
- [ ] Train XGBoost or LightGBM regression model with quantile outputs (p10, p50, p90)
- [ ] Track experiments and model versions with MLflow
- [ ] Serve predictions via FastAPI REST endpoint
- [ ] Store creator profiles and campaign history in PostgreSQL
- [ ] Simple frontend UI to demo forecasts interactively
- [ ] UI supports two input modes: paste a creator handle (live lookup) or fill in metrics manually

### Out of Scope

- Real Entropi platform data — not accessible, using public sources instead
- Production deployment / scaling — this is a demo
- Creator authentication or accounts — no user system needed
- Real-time GMV tracking — predictions only, no actuals feedback loop

## Context

This is a demo project built to pitch to Entropi without access to their internal data. The strategy is to approximate real-world inputs using:
- YouTube Data API v3 and Reddit PRAW for creator metrics
- Modash for creator analytics ingestion
- Amazon influencer/affiliate public data + Kaggle datasets as GMV ground truth proxies

The demo needs to be convincing enough to show Entropi what the system would look like with their real campaign data piped in.

## Constraints

- **Data**: No access to Entropi's internal campaign data — must use public/API sources
- **Demo scope**: Functional end-to-end demo, not production-hardened
- **Stack**: Python (scikit-learn, XGBoost/LightGBM, pandas), MLflow, FastAPI, PostgreSQL

## Key Decisions

| Decision | Rationale | Outcome |
|----------|-----------|---------|
| XGBoost/LightGBM for regression | Standard for tabular prediction, interpretable, fast to train | — Pending |
| Quantile regression (p10/p50/p90) | Honest uncertainty — more compelling than a single point estimate | — Pending |
| Public data as GMV proxy | No access to real campaign data; Amazon affiliate data is closest available signal | — Pending |
| FastAPI + simple UI | Shows end-to-end demo, not just a notebook | — Pending |

---
*Last updated: 2026-03-17 after initialization*
