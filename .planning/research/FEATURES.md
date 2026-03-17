# Feature Landscape

**Domain:** Influencer GMV Forecasting / Creator Analytics ML System
**Researched:** 2026-03-17
**Confidence note:** Web search unavailable during this session. Findings draw on training data knowledge of platforms (Modash, Grin, AspireIQ, Traackr, CreatorIQ, Linqia, Influencer.co) and ML prediction system conventions. Confidence is MEDIUM for feature categorization, HIGH for ML/prediction interface patterns.

---

## Table Stakes

Features the demo must have or the pitch falls flat. An evaluator from Entropi who uses or has seen creator analytics tools will expect these immediately.

| Feature | Why Expected | Complexity | Notes |
|---------|--------------|------------|-------|
| Creator lookup by handle | Entry point to the whole product. Without it you have a notebook, not a tool. | Medium | YouTube Data API v3 + Reddit PRAW. Must handle @handle, channel URL, and bare username inputs. |
| p10 / p50 / p90 GMV confidence intervals | Core value prop per PROJECT.md. Showing a single number looks naive; intervals show the model understands uncertainty. | Medium | Quantile regression outputs from XGBoost/LightGBM. p50 = median forecast, p10/p90 = downside/upside. |
| Key creator metrics display | Evaluators need to see what went into the prediction: follower count, engagement rate, niche. Unexplained output = magic box = no trust. | Low | Pull from API; display alongside forecast. |
| Niche / category classification | GMV varies enormously by vertical (beauty vs. tech vs. fitness). Without category, the model's predictions are meaningless across verticals. | Medium | Either user-selects or inferred from channel tags / subreddit. |
| Manual input fallback | Not every creator is on YouTube/Reddit or has public API data. Demo must not break when lookup fails. | Low | Form fields mirroring the feature vector: followers, engagement rate, avg price point, category, etc. |
| Prediction result page / response | A clean display of the forecast result. This is what the evaluator screenshots and puts in a Slack message. | Low | FastAPI JSON → frontend card showing p10/p50/p90 plus creator summary. |
| Model version / metadata display | Shows this is an ML system, not a rules engine. Evaluators who are technical will look for this. | Low | Surface MLflow run ID, model version, training date. |

---

## Differentiators

Features that go beyond expectation. Not required for the demo to work, but each one meaningfully elevates the pitch.

| Feature | Value Proposition | Complexity | Notes |
|---------|-------------------|------------|-------|
| Feature importance / SHAP explainability | Shows WHY the model predicted that number. "High engagement rate is driving the upside" is a business insight, not just an output. Directly answers "why should I trust this?" | High | SHAP values on XGBoost/LightGBM are well-supported. Display top 3-5 contributing features per prediction. Requires shap library. |
| Confidence interval width as a risk signal | Narrow p10-p90 band = predictable creator. Wide band = high variance risk. Surfacing this explicitly turns the forecast into a budget planning tool. | Low | Derived from existing quantile outputs. Width = p90 - p10. Show as "forecast reliability" indicator. |
| Seasonality index visualization | Shows the model accounts for time-of-year. Q4 / holiday GMV lift is real. Demonstrating temporal awareness is a strong signal for a forecasting system. | Medium | Requires seasonality feature in the model. Can display a monthly index chart. Needs synthetic or public data to populate. |
| Model performance metrics panel | MAPE, RMSE, coverage (what % of actuals fell within p10-p90). Turns the demo from "trust us" to "here's our track record". | Medium | Computed on hold-out set during training. Display on a /model-info or dashboard page. Requires ground truth actuals in training data. |
| Data pipeline visibility / lineage | Shows where data came from: "YouTube API, fetched 2026-03-15, 847 videos analyzed." Builds trust that inputs are real, not hardcoded. | Medium | Log data sources and fetch timestamps. Display in a "data provenance" section on the result card. |
| Creator comparison (A vs B) | "Which creator should we book?" is the actual business question. Comparing two forecasts side-by-side maps directly to a campaign planning workflow. | Medium | Requires running two independent predictions and rendering a diff view. Depends on: creator lookup + prediction result. |
| Historical prediction log | Shows the system has been used before. A table of past lookups with their p50 forecasts and (where available) actual outcomes reinforces credibility. | Low | PostgreSQL query on campaign_history table. Simple table view. Depends on: PostgreSQL storage of predictions. |
| Avg product price input / sensitivity | GMV = volume x price. Letting the user adjust avg product price and watching the forecast update shows the model understands the economics. | Medium | Price is already a planned feature in the model. Expose as a slider with live re-prediction or a parameter field. |

---

## Anti-Features

Things to deliberately NOT build for this demo. Each one costs time without advancing the pitch.

| Anti-Feature | Why Avoid | What to Do Instead |
|--------------|-----------|-------------------|
| User authentication / accounts | Zero value for a demo. Adds auth complexity, session management, password flows. Evaluator just needs to open a URL. | No auth. Single shared instance, open access. |
| Real-time GMV tracking (actuals ingestion) | PROJECT.md explicitly out of scope. No feedback loop means no actuals to ingest. Building this would require brand integrations that don't exist. | Show model performance metrics on held-out training data instead. |
| Campaign management workflows (briefs, contracts, payments) | That's the Entropi platform. Building it in the demo blurs what you're pitching: the ML forecasting layer, not the CRM. | Stay narrowly focused on the prediction interface. Reference "this would plug into your campaign workflow" verbally. |
| Multi-platform aggregation (TikTok, Instagram, Pinterest) | YouTube + Reddit is already two APIs. Adding TikTok/Instagram API auth, rate limits, and schema differences multiplies complexity with no additional ML signal for a demo. | Note in the UI that "additional platforms can be added" without building them. |
| Audience demographic breakdown (age, gender, geo) | Interesting feature but requires expensive third-party enrichment (Modash paid tier) or probabilistic modeling that isn't validated. False precision is worse than omission. | Use niche/category as the demographic proxy. Note it as a future enhancement. |
| Email / Slack alerting | Notification infrastructure for a demo no one is monitoring is dead weight. | Not needed. |
| A/B tested UI variants | Premature optimization. Pick the best design and ship it. | Single polished UI. |
| Batch CSV upload for bulk predictions | Looks like an enterprise feature but requires file handling, async processing, and a results delivery mechanism. | Offer the REST endpoint as the "batch path" — an engineer can call it in a loop. |
| Fine-tuned LLM for creator summarization | Tempting "AI" flourish but introduces latency, cost, hallucination risk, and distracts from the quantitative forecasting story. | Use structured metrics display. Let the numbers speak. |

---

## Feature Dependencies

```
Creator lookup (handle input)
  → Creator metrics display
  → Feature vector assembly
    → Prediction endpoint (p10/p50/p90)
      → Prediction result page
        → Confidence interval width signal (derived)
        → Feature importance / SHAP (requires shap on same model)
        → Historical prediction log (write to PostgreSQL)
        → Creator comparison (run twice, diff view)

Model training pipeline
  → Model version / metadata display (MLflow)
  → Model performance metrics panel (hold-out evaluation)

Seasonality index
  → Prediction endpoint (must be included as model feature)
  → Seasonality visualization (reads same feature)

Avg product price input
  → Prediction endpoint (price is a model feature)
  → Price sensitivity slider (re-calls prediction endpoint)
```

---

## MVP Recommendation

For the demo to be convincing as a pitch artifact, prioritize in this order:

1. **Creator lookup** — The "wow" entry point. Paste a YouTube handle, get a forecast.
2. **p10/p50/p90 forecast display** — The core differentiator vs. a single-number tool.
3. **Key metrics display alongside forecast** — Transparency; evaluator sees what drove the prediction.
4. **Feature importance / SHAP (top 3 features)** — The single highest-leverage differentiator. Turns "black box" into "insight engine." Do this before creator comparison.
5. **Model performance metrics** — MAPE + coverage on held-out data. Answers "how accurate is this?"
6. **Data provenance note** — Simple timestamp + source label. Low effort, high trust signal.
7. **Manual input fallback** — Needed for demos where API rate limits hit or creator isn't on YouTube.

**Defer (post-pitch or v2):**
- Creator comparison: valuable but doubles prediction UI complexity. Note it verbally.
- Price sensitivity slider: good for a second demo meeting, not the first.
- Historical prediction log: only useful if the demo has been running long enough to accumulate entries; seed the DB with synthetic history if including.

---

## Confidence Assessment

| Area | Confidence | Notes |
|------|------------|-------|
| Table stakes categorization | MEDIUM | Based on knowledge of Modash, CreatorIQ, Grin feature sets from training data. No live verification of current product state. |
| ML prediction interface patterns | HIGH | p10/p50/p90 quantile output, SHAP explainability, and MLflow metadata are well-established patterns with no ambiguity. |
| Anti-features | HIGH | These are architectural decisions that are context-independent for a demo scope. |
| Feature dependencies | HIGH | Derived from the PROJECT.md requirements and standard ML serving patterns. |

---

## Sources

- PROJECT.md feature requirements (follower count, engagement rate, posting frequency, niche, avg product price, audience demographics, seasonality index, past GMV proxy)
- Domain knowledge: Modash, Grin, AspireIQ, Traackr, CreatorIQ feature sets (training data, knowledge cutoff August 2025)
- SHAP library documentation patterns for XGBoost/LightGBM explainability (HIGH confidence — well-established)
- MLflow model registry and experiment tracking conventions (HIGH confidence)
- Note: Web search was unavailable during this research session. Competitive feature landscape should be spot-checked against current Modash and CreatorIQ product pages before roadmap finalization.
