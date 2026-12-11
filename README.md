# Fake news headline classification: from a shortcut-learning notebook to a monitored LLM service

[![CI](https://github.com/amit4009/fake-news-detection-qlora/actions/workflows/ci.yml/badge.svg)](https://github.com/amit4009/fake-news-detection-qlora/actions/workflows/ci.yml)
[![Drift report](https://github.com/amit4009/fake-news-detection-qlora/actions/workflows/drift.yml/badge.svg)](https://github.com/amit4009/fake-news-detection-qlora/actions/workflows/drift.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)

A Qwen2.5 model fine-tuned with QLoRA on a laptop GPU to classify news headlines, served by
FastAPI on CPU, deployed to AWS with Terraform, and monitored for drift. The project started from
a notebook whose BERT model **lost to a regular expression**; rebuilding the evaluation to remove
that shortcut is what the rest of the work is built on.

![Demo: the web UI classifies headlines, then Grafana shows live traffic](docs/images/demo.gif)

**Run it yourself.** The fine-tuned weights are not published yet, so the model is trained first
(about 25 minutes on an 8 GB laptop GPU; see [Development](#development)). With the merged model
in `outputs/merged/v3`, one command builds the image and starts the API, Prometheus and Grafana:

```bash
docker compose -f deploy/docker-compose.yml up --build
```

Then open http://127.0.0.1:8000 for the web UI, http://127.0.0.1:8000/docs for the API and
http://127.0.0.1:3000 for the Grafana dashboard. A public AWS deployment exists but runs only on demand (about $0.17/hour), so there is
no permanent URL; see [AWS deployment](#aws-deployment-on-demand).

## The finding

The original notebook reported 86% accuracy for a frozen BERT model. Re-run on a deduplicated
split, it scored **87.3%**; a regular expression that only checks for an ALL-CAPS word scored
**88.3%** ([Phase 0 notebook](notebooks/01_eda_and_baselines.ipynb),
[results](reports/phase0_results.csv)). The dataset's fake headlines come from a few websites that
write in capitals, add "[Video]" tags and use curly quotes; the true ones are all Reuters. A model
can score well by recognizing the style and never reading the content.

So every model here is also scored on a **style-neutralized** copy of the test set (lowercased,
plain punctuation, tags removed), on a **temporal** split (train on older days, test on the
newest), and on two **out-of-domain** datasets from other sources.

## Results

Macro F1 with 95% bootstrap confidence intervals, random split. Source:
[`reports/leaderboard.md`](reports/leaderboard.md), generated from MLflow runs.

| Model | Test | Style-neutral test | PolitiFact (out-of-domain) | GossipCop (out-of-domain) |
|---|---:|---:|---:|---:|
| Majority class | 0.350 | 0.350 | 0.361 | 0.435 |
| Regex: any ALL-CAPS word | 0.872 | 0.350 | 0.616 | 0.476 |
| TF-IDF + logistic regression, cased | 0.991 | 0.357 | 0.639 | 0.452 |
| TF-IDF + logistic regression, uncased | 0.953 | 0.938 | 0.635 | 0.379 |
| Qwen2.5-1.5B QLoRA, no augmentation, selected on raw validation | 0.999 | 0.358 | 0.579 | 0.369 |
| **Qwen2.5-0.5B QLoRA (served, v3)** | 0.998 | **0.975** [0.970, 0.979] | 0.611 | 0.299 |
| Qwen2.5-1.5B QLoRA (v4) | 0.999 | **0.981** | 0.588 | 0.298 |

- **Style shortcuts are the main risk.** The cased TF-IDF model and the LLM trained without the
  fixes below both score 0.99+ on the raw test set and collapse to ~0.36 when the style is removed.
  Training on style-neutralized titles half the time, and choosing checkpoints on style-neutral
  validation data, fixes it: 0.981 vs 0.938 for the best baseline. (The two fixes were applied
  together, so their separate effects are not measured.)
- **It holds over time.** On the temporal split the 1.5B model scores 0.944 style-neutral, against
  0.898 for TF-IDF ([leaderboard](reports/leaderboard.md#temporal-split)).
- **It does not transfer to other sources.** On PolitiFact and GossipCop the fine-tuned models are
  below the TF-IDF baselines, and on GossipCop below a majority-class guess. In replayed traffic the
  served model labels 86% of GossipCop titles fake when 25% are
  ([decision 004](docs/decisions/004-monitoring.md)). This is reported, not tuned away: tuning on
  these sets would make them stop being test sets. The service monitors for it instead.
- **Calibrated.** Temperature scaling (T = 1.92) brings style-neutral expected calibration error
  to 0.013 ([model card](MODEL_CARD.md)).

The served model is the 0.5B one: the 1.5B model took about 1.3 s per headline on the 2-vCPU
Fargate host against a 500 ms budget; the 0.5B takes p50 370 / p95 471 ms there, 0.6 points of
macro F1 less ([decision 003](docs/decisions/003-serve-0.5b-on-fargate.md),
[benchmark](reports/benchmark.md)).

Under load, one replica serves about 9 titles/s in a 2-CPU container on the laptop, at any
concurrency: one model call runs at a time, so p95 grows from 154 ms with 1 user to 1.27 s with 10
([load test](reports/load_test.md)). Batches of 16 raise that only to 10.3 titles/s
([batch load test](reports/load_test_batch.md)), because the 2 CPUs are already saturated; more
throughput needs more replicas.

## How it works

```mermaid
flowchart LR
    data["Data build<br/>dedupe, splits, OOD sets"] --> train["QLoRA training<br/>RTX 5070 Laptop, 8 GB"]
    data --> eval["Evaluation harness<br/>4 test sets, CIs, calibration"]
    train --> eval
    eval --> mlflow[("MLflow<br/>runs + registry")]
    mlflow -->|"@champion"| release["Calibrate + merge<br/>16-bit weights"]
    release --> image["Docker image<br/>CPU torch + FastAPI"]
    image --> aws["AWS Fargate + ALB<br/>(Terraform, on demand)"]
    image --> local["docker compose<br/>+ Prometheus + Grafana"]
    local --> drift["Drift report<br/>+ weekly GitHub Action"]
```

| Stage | What it does | Where |
|---|---|---|
| Data | Deduplicates titles on a normalized key before splitting (6,178 of 44,898 removed); random and temporal splits; style-neutral and out-of-domain test sets; hashes every file into a data version and writes a [data card](reports/data_card.md) | `src/fakenews/data/` |
| Evaluation | One `Classifier` protocol for every model; macro F1, PR-AUC, bootstrap CIs, calibration, error analysis; one MLflow run per model and split | `src/fakenews/evaluation/` |
| Training | Qwen2.5 in 4-bit NF4 + LoRA (r=16) on all projections; style augmentation; early stopping on style-neutral validation; 21 min for the 0.5B model, 1.1 GB GPU memory | `src/fakenews/training/` |
| Release | Temperature scaling; a parity check that re-scores every test set as served; LoRA merged into the dequantized weights (100% label agreement on 2,000 titles) | `src/fakenews/inference/` |
| Serving | FastAPI; model loaded once at startup; input validation; `prediction_id`, `/feedback`, `/metrics`; a dependency-free web UI at `/` | `src/fakenews/api/` |
| Deployment | Multi-stage CPU image (no CUDA, MLflow or training packages); ECR + ECS Fargate + ALB in Terraform with a $5 budget and a 3-hour self-destruct | `Dockerfile`, `infra/` |
| Monitoring | Prometheus metrics and 5 alert rules, Grafana dashboard, SQLite prediction log, drift report, weekly drift Action, runbook | `src/fakenews/monitoring/`, `deploy/` |

More detail: [architecture](docs/architecture.md), [model card](MODEL_CARD.md),
[runbook](docs/runbook.md) and the [decision records](docs/decisions/).

## API

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
     -d '{"text": "Senate passes bipartisan infrastructure bill after weeks of talks"}'
```

```json
{"prediction_id": "20b7b225201e44cc87035ab1f5566f38", "label": "true", "p_fake": 0.0041,
 "truncated": false, "model_version": "3", "latency_ms": 84.4}
```

| Endpoint | Purpose |
|---|---|
| `GET /` | Web UI: classify a headline, see the calibrated score, send feedback |
| `POST /predict` | One headline: `prediction_id`, `label`, calibrated `p_fake`, `truncated`, `model_version`, `latency_ms` |
| `POST /predict/batch` | Up to 16 headlines, results in input order |
| `POST /feedback` | The correct label for a served `prediction_id` |
| `GET /health` | Liveness, and whether the model is loaded |
| `GET /metadata` | Model version, calibration, data version, evaluation metrics, intended use |
| `GET /metrics` | Prometheus metrics |

Invalid input (empty after cleaning, over 1,000 characters, too many titles) returns 422 with a
readable `detail`. Settings come from `FAKENEWS_*` environment variables
([`settings.py`](src/fakenews/api/settings.py)). The score means "resembles the fake headlines in
ISOT"; it is not a fact check ([model card](MODEL_CARD.md#out-of-scope-uses)).

## Monitoring

![Grafana dashboard during a load test](docs/images/grafana_dashboard.png)

*Grafana during a load test at 3 requests/s: in-domain test titles, then PolitiFact titles from
about 05:55. The confidence heatmap shows the switch as scores spread from 0 and 1 into the middle.
Latency before 05:55 includes requests from before a histogram-bucket fix; afterwards p95 is
about 0.19 s.*

The demo has no real users, so monitoring is exercised by replaying held-out and out-of-domain
titles through the API. The drift report compares a window of predictions with a reference window
on title length, word count, uppercase share and P(fake) (population stability index), the
predicted fake share, the out-of-vocabulary rate and a domain classifier:

| Current window vs. 1,000 validation titles | Verdict | Domain classifier AUC | Predicted fake share | Accuracy on feedback |
|---|---|---:|---:|---:|
| [Test (in-domain)](reports/drift/test/summary.md) | no drift | 0.51 | 45% → 47% | 1.00 |
| [PolitiFact](reports/drift/politifact/summary.md) | drift, 6 of 7 checks | 0.87 | 45% → 69% | 0.64 |
| [GossipCop](reports/drift/gossipcop/summary.md) | drift, 5 of 7 checks | 0.98 | 45% → 86% | 0.29 |

A [weekly GitHub Action](.github/workflows/drift.yml) runs the same report on committed samples
and opens an issue labelled `drift` when it finds drift
([example: issue #11](https://github.com/amit4009/fake-news-detection-qlora/issues/11)).

## Experiment tracking

![MLflow run comparison](docs/images/mlflow_runs.png)

*The MLflow UI comparing the four full QLoRA runs on style-neutral macro F1, with its confidence
bounds: purple = 1.5B, brown = 0.5B (served), red = 1.5B on the temporal split, grey = 1.5B without
augmentation and selected on raw validation titles.*

Every data build, baseline, training run and drift report is an MLflow run that logs the config,
git commit, data version and package versions. Trained models are versions of
`fakenews-classifier` in the registry; the API serves whichever has the `champion` alias, and a
rollback is moving the alias (`uv run poe release promote --version <n>`).

## AWS deployment (on demand)

The image runs on ECS Fargate (2 vCPU) behind an Application Load Balancer, defined in Terraform
under [`infra/`](infra/README.md). It is created for demos and destroyed afterwards: about
$0.17/hour while up and $0.40/month otherwise, with a $5/month budget alarm and a 3-hour
self-destruct ([decision 002](docs/decisions/002-aws-on-demand-deployment.md)).

```bash
uv run poe aws-demo push     # build, tag v3-<git sha>, push to ECR
uv run poe aws-demo up       # terraform apply, wait for healthy, smoke test
uv run poe aws-demo down     # terraform destroy
```

## Development

Requires [uv](https://docs.astral.sh/uv/). Training needs an NVIDIA GPU with CUDA 12.8+ drivers.

```bash
uv sync                      # everything, including the GPU training stack
uv run pre-commit install
```

Download `True.csv` and `Fake.csv` from the Kaggle
["Fake and Real News"](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)
dataset into `data/raw/`; the FakeNewsNet files are downloaded by `uv run poe data`.

| Command | What it does |
|---|---|
| `uv run poe data` | Build, validate and log all datasets; writes the data card |
| `uv run poe baselines` | Train and evaluate the baselines; regenerates the leaderboard |
| `uv run poe train --config configs/qlora_qwen_small.yaml` | QLoRA fine-tune, evaluate and register (`--pilot` for a quick check) |
| `uv run poe release package --version 3` / `poe merge` | Calibrate a registered model; merge its adapter for CPU serving |
| `uv run poe benchmark` | Latency, throughput and memory per format and device |
| `uv run poe load-test` | Closed-loop load test of a running API at 1, 2, 5, 10 users; writes `reports/load_test.md` |
| `uv run poe serve` | API at http://127.0.0.1:8000 (model from `FAKENEWS_MODEL_SOURCE`) |
| `uv run poe docker-build` / `monitoring-up` / `monitoring-down` | Image from the local model; local monitoring stack |
| `uv run poe replay` / `monitoring-snapshot` / `drift run` | Replay traffic, copy the prediction log, drift report |
| `uv run poe mlflow` | MLflow UI at http://127.0.0.1:5000 |
| `uv run poe check` | Everything CI runs: lint, format check, type-check, tests |

CI runs ruff, mypy (strict) and 179 tests (a few that need torch are skipped), builds the serving
image without the model and scans it with Trivy (failing on any HIGH or CRITICAL vulnerability that
has a fix), and checks the Terraform. It also runs weekly, so a newly published fix fails the build
even without a push. Dependabot opens weekly PRs for Python packages, GitHub Actions, the base image
and the Terraform providers.

## Project structure

```text
├── src/fakenews/          # the package: config, data, baselines, evaluation, training,
│                          #   inference, api, monitoring, tracking
├── tests/                 # pytest; HTTP layer tested with a fake model, no torch needed
├── configs/               # base.yaml + QLoRA configs, validated by Pydantic
├── scripts/               # replay, load test, drift report, benchmark, merge, AWS demo, smoke tests
├── deploy/                # docker compose, Prometheus rules, Grafana dashboard
├── infra/                 # Terraform: bootstrap (ECR, state, budget) and demo (Fargate, ALB)
├── reports/               # leaderboard, data card, benchmark, load test, drift reports
├── docs/                  # architecture, runbook, decision records, write-up
├── notebooks/             # Phase 0 notebook; the original one in archive/
├── legacy/                # the original Flask app
├── Dockerfile, MODEL_CARD.md, pyproject.toml, uv.lock
```

## Limitations

- **Not a fact checker.** The model learned what headlines from a few 2016-17 fake-news sites look
  like, not whether claims are true. Use it only with human review.
- **Narrow domain.** Out-of-domain macro F1 is 0.61 on PolitiFact and 0.30 on GossipCop. New
  sources need new labelled data, not a threshold change ([runbook](docs/runbook.md#when-to-retrain)).
- **Titles only**, English only, 64 tokens.
- **The demo's traffic is replayed**, not real; the drift thresholds have not met real users.
- **CPU latency** leaves little headroom on 2 vCPU (p95 471 ms against a 500 ms budget), and one
  replica keeps p95 under 500 ms only up to about 2 concurrent users locally
  ([load test](reports/load_test.md)); on Fargate, where each title is ~3.4x slower, that is
  likely only 1 (not load-tested there).

## Write-up

[A regex beat my BERT model: what I learned about shortcut learning](docs/writeup.md).

## License

Code: [MIT](LICENSE). Model weights: Apache-2.0, following the
[Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-0.5B) base model. ISOT and FakeNewsNet are research
datasets; check their terms before commercial use.
