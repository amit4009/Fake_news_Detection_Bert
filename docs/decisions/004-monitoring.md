# 004: Monitoring with replayed traffic, local Prometheus/Grafana and our own drift checks

- **Status:** accepted (2026-12-10).
- **Decision:** the API exposes Prometheus metrics and logs every prediction to SQLite. Dashboards
  and alert rules run in a local docker compose stack. Drift is decided by our own, unit-tested
  checks; Evidently only renders the HTML report. Since the demo has no real users, traffic is
  replayed from held-out and out-of-domain data, and a weekly GitHub Action checks committed
  samples of that traffic.

## Context

- The model is trained on ISOT headlines from 2016-17. Phase 4 showed it does not transfer: macro
  F1 about 0.61 on PolitiFact and 0.30 on GossipCop. Detecting that kind of input is the main job
  of monitoring here.
- The AWS deployment is on demand with a $5/month budget (decision 002). There is no always-on
  service, so no continuous traffic and no place for an always-on Prometheus.

## Choices

| Question | Choice | Why | Rejected |
|---|---|---|---|
| Metrics | `prometheus-fastapi-instrumentator` for HTTP, plus model metrics (predictions by label, P(fake) histogram, model latency, errors by reason, feedback) | Standard pull model; the model metrics show behaviour HTTP metrics cannot | Logs only: no rates or percentiles without a log pipeline |
| Where dashboards run | Local compose: API + Prometheus v3.16 + Grafana 13.0, all provisioned from files | $0; one command; the same `/metrics` exists on Fargate | Amazon Managed Prometheus/Grafana: Grafana alone is ~$9 per user per month, over the budget |
| Prediction log | SQLite, path from `FAKENEWS_PREDICTION_DB`, off by default | One file, no server, enough for one replica | RDS Postgres: ~$12+ per month. With several replicas the same schema moves there |
| Privacy | Store a SHA-256 of the title and its features; raw text only with `FAKENEWS_LOG_RAW_TEXT=1` | Titles users send may be private; length, style and score drift need no text | Always storing text |
| Drift decision | Own checks: PSI on length, word count, uppercase share and P(fake); predicted fake share; out-of-vocabulary rate; domain-classifier AUC | Each is a few lines, unit-tested with hand-computed values, and explainable | Evidently's verdict: a black box, and a heavy dependency |
| Drift report | Evidently 0.7.23 renders the HTML, in an isolated `uv run --with` environment | A recognised tool for exploring columns | Evidently in the project: it does not import with pandas 3 (the project's version) |
| Traffic | `scripts/replay.py` sends validation, test, PolitiFact and GossipCop titles, tagged, with 20% feedback | Reproducible; the out-of-domain sets are a real distribution shift | Waiting for users who will not come |
| Scheduled check | Weekly GitHub Action on committed samples; opens or updates one `drift` issue | Proves the alerting path end to end at $0 | Scheduled runs against the API: it is down most of the time |

## Thresholds

| Check | Threshold | Source |
|---|---|---|
| PSI per feature | 0.2 | Common rule of thumb: < 0.1 stable, 0.1-0.2 moderate, > 0.2 significant |
| Predicted fake share | 15 points | Roadmap. Baseline 45.3% = the validation replay |
| Out-of-vocabulary rate | +10 points over held-out reference titles | Chosen before the replays. Reference-vs-reference churn is already 28% |
| Domain classifier AUC | 0.75 | Chosen before the replays. 0.5 = cannot tell the windows apart |
| p95 `/predict` latency | 1 s for 5 min | Roadmap. v3 measures 0.47 s on Fargate (decision 003) |
| 5xx error rate | 1% for 5 min | Roadmap |

The thresholds were fixed before the replays and not tuned on their results.

## Results

Reference: 1,000 validation titles replayed through the local container (v3). Each row compares
one replayed window with it (`reports/drift/<name>/summary.md`).

| Current window | Verdict | PSI P(fake) | Fake share | OOV delta | Domain AUC | Accuracy (feedback) |
|---|---|---:|---:|---:|---:|---:|
| Test, 1,000 titles | no drift (0 of 7 checks) | 0.017 | 45.3% → 46.5% | -0.5 pts | 0.51 | 1.000 (n=178) |
| PolitiFact, 900 | drift (6 of 7) | 1.89 | 45.3% → 69.2% | +6.6 pts | 0.87 | 0.636 (n=162) |
| GossipCop, 1,000 | drift (5 of 7) | 3.72 | 45.3% → 86.4% | +22.8 pts | 0.98 | 0.287 (n=178) |

- The in-domain window passes every check and the out-of-domain windows fail most of them.
- On out-of-domain titles the model does not just become uncertain: it leans heavily towards "fake".
  86% of the replayed GossipCop titles are labelled fake, but only 25% are (PolitiFact: 69% vs
  44%). The predicted-fake-share alert would
  catch this within a day.
- PolitiFact titles are short statements, so length PSI catches them. GossipCop titles have
  news-like length but different words, so OOV and the domain classifier catch them. Several
  independent checks are needed, because different shifts show up in different ones.

## Consequences

- `/predict` responses now carry a `prediction_id`, and `POST /feedback` labels it. That is the
  start of a labelled data stream for retraining (rules in the [runbook](../runbook.md)).
- The prediction log is off on Fargate (its disk is lost on shutdown). A long-running deployment
  would mount a volume or move the log to Postgres.
- Logging is best-effort: if a write fails, the prediction is still served, and the failure is
  counted (`log_error`) and alerted on.
