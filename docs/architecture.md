# Architecture

The system has two halves. Offline, a data build feeds training and evaluation, MLflow records
every run, and a release step turns a registered model into a servable folder. Online, that folder
is baked into a CPU image that serves a FastAPI app, which Prometheus scrapes and whose prediction
log feeds the drift report. Each box below names the module or file that implements it.

## Model lifecycle (offline)

```mermaid
flowchart LR
    raw["ISOT CSVs<br/>FakeNewsNet"] --> data["Data build<br/>fakenews.data<br/>poe data"]
    data --> splits[("Parquet splits<br/>+ manifest, data card<br/>data/processed")]
    splits --> base["Baselines<br/>fakenews.baselines<br/>poe baselines"]
    splits --> train["QLoRA training<br/>fakenews.training<br/>poe train (GPU)"]
    base --> harness["Evaluation harness<br/>fakenews.evaluation"]
    train --> harness
    harness --> mlflow[("MLflow<br/>runs + registry<br/>mlruns/")]
    harness --> board["reports/<br/>leaderboard.md"]
    mlflow -->|"@champion"| release["Release<br/>calibrate, check parity<br/>poe release package"]
    release --> merge["Merge LoRA<br/>into 16-bit weights<br/>poe merge"]
    merge --> folder[("outputs/merged/v3<br/>weights +<br/>model_metadata.json")]
    folder --> hub[("Hugging Face Hub<br/>public weights")]
```

- **One evaluation path.** Baselines and the QLoRA model implement the same `Classifier`
  protocol (`fit`, `predict_proba`), so they are scored by the same code on the same four test
  sets: random test, style-neutralized test, PolitiFact and GossipCop.
- **Traceability.** Every MLflow run logs the config, git commit, data version and package
  versions. A registered version carries `model_metadata.json` (temperature, threshold, data
  version, metrics), which travels with the weights to every place they are served.
- **Parity check.** `release package` re-scores every test set with the release exactly as it
  will be served and fails if macro F1 moves more than 0.002 from the training run.

## Serving and monitoring (online)

```mermaid
flowchart LR
    client(["Client or<br/>web UI at /"]) -->|"POST /predict<br/>/predict/batch"| lb["ALB (AWS)<br/>or localhost"]
    client -->|"POST /feedback"| lb
    lb --> api

    subgraph container["Docker image: CPU torch + FastAPI + model v3"]
        api["FastAPI app<br/>fakenews.api"] --> predictor["Predictor<br/>clean, score,<br/>calibrate, threshold"]
        predictor --> model["Qwen2.5-0.5B<br/>+ merged LoRA"]
    end

    api -->|"each prediction"| log[("SQLite<br/>prediction log<br/>+ feedback")]
    prom["Prometheus<br/>alerts.yml"] -->|"scrape /metrics"| api
    prom --> grafana["Grafana<br/>dashboard"]
    log -->|"poe monitoring-snapshot"| drift["Drift report<br/>fakenews.monitoring.drift<br/>poe drift run"]
    drift --> mlflow2[("MLflow<br/>drift experiment")]
    samples[("Committed samples<br/>reports/drift/samples")] --> action["Weekly GitHub Action<br/>drift.yml"]
    action -->|"drift found"| issue["GitHub issue<br/>label: drift"]
```

- **The model loads once**, in the app's lifespan hook. A failed load stops startup, so an
  orchestrator restarts the container instead of routing traffic to a broken one.
- **One model call at a time.** Routes are synchronous and run in the thread pool; a lock serializes
  model access because one forward pass already uses all CPU threads.
- **Best-effort logging.** A failed log write never fails a prediction; it is counted and alerted on.
- **Where it runs.** Locally, `docker compose` starts the API, Prometheus and Grafana. On AWS, the
  same image runs on ECS Fargate (2 vCPU) behind an ALB, created on demand by Terraform and removed
  after 3 hours (decision 002). Prometheus and Grafana run only locally.

## Code layout

| Package | Responsibility | Runs in |
|---|---|---|
| `fakenews.config` | YAML config validated by Pydantic; unknown keys rejected | everywhere |
| `fakenews.data` | Load, clean, deduplicate, split, validate; data card | offline |
| `fakenews.baselines` | Majority, regex, TF-IDF + logistic regression | offline |
| `fakenews.evaluation` | Metrics, bootstrap CIs, calibration, error analysis, leaderboard | offline |
| `fakenews.training` | QLoRA classifier, training entry point, registry helpers | GPU |
| `fakenews.inference` | `Predictor`, model loading (adapter or merged), metadata, release | offline + image |
| `fakenews.api` | FastAPI app, request/response schemas, settings from env vars; `static/` holds the web UI (plain HTML, CSS and JS, no build step) | image |
| `fakenews.monitoring` | Prometheus metrics, prediction log, text features (in the image); drift checks (offline) | both |
| `fakenews.tracking` | MLflow runs with config, git and environment info | offline |

The serving image installs only the core dependencies and CPU torch. A test fails if importing the
API ever pulls in a training-only package (MLflow, scikit-learn, peft, bitsandbytes).

## Decision records

| Record | Decision |
|---|---|
| [001](decisions/001-serving-model.md) | Serve a merged 16-bit model on CPU; pick model size with a latency rule written before benchmarking |
| [002](decisions/002-aws-on-demand-deployment.md) | Deploy on AWS only on demand, with a $5 budget and a self-destruct timer |
| [003](decisions/003-serve-0.5b-on-fargate.md) | Serve the 0.5B model, because the 1.5B one took 1.3 s per headline on Fargate |
| [004](decisions/004-monitoring.md) | Monitor with replayed traffic, local Prometheus/Grafana and our own drift checks |
