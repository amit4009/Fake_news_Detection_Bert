# Fake News Detection with BERT

[![CI](https://github.com/amit4009/Fake_news_Detection_Bert/actions/workflows/ci.yml/badge.svg)](https://github.com/amit4009/Fake_news_Detection_Bert/actions/workflows/ci.yml)

## Overview

This project builds a BERT-based fake news classification model to classify news headlines as true or fake. The goal is to apply transformer-based NLP to misinformation detection and evaluate how well a BERT encoder with a trained classification head performs on a labeled news dataset.

This project is a supervised text classification workflow. It is not a production misinformation-detection system.

## Business Problem

Fake news and misleading online content can distort public understanding, influence decision-making, and reduce trust in digital information. Automated text classification can help support content review workflows by flagging potentially unreliable news items for further investigation.

This project demonstrates how transformer-based NLP can be applied to classify news content using labeled examples of true and fake articles.

## Dataset

* **Source:** Kaggle Fake and Real News Dataset
* **Total Records:** 44,898 news articles
* **Files Used:** `True.csv` and `Fake.csv`
* **Target Label:** `label`
* **Label Mapping:** True = 0, Fake = 1
* **Input Used for Modeling:** News headline/title

The original dataset includes article title, text, subject, and publication date. In this notebook, the model is trained on article titles rather than full article body text.

## Methodology

* Loaded true and fake news CSV files
* Assigned text labels and numeric target labels
* Merged true and fake articles into one shuffled dataset
* Checked label balance across true and fake classes
* Split the dataset into train, validation, and test sets using a 70/15/15 split
* Loaded `bert-base-uncased` tokenizer and BERT base model from Hugging Face
* Tokenized news titles with a maximum sequence length of 15 tokens
* Converted tokenized inputs into PyTorch tensors
* Created PyTorch `DataLoader` objects for training and validation
* Froze the pretrained BERT encoder layers
* Trained a custom neural classification head on top of BERT embeddings
* Evaluated model performance using precision, recall, F1-score, and accuracy
* Tested the model on unseen example headlines

## Model Architecture

The model uses a frozen BERT encoder with a custom classifier head:

* `bert-base-uncased` pretrained BERT encoder
* Dropout layer
* Fully connected layer: 768 → 512
* ReLU activation
* Fully connected output layer: 512 → 2
* LogSoftmax output for binary classification

Because the BERT encoder is frozen, the project trains the classification head rather than fully fine-tuning all BERT layers.

## Training Setup

* **Framework:** PyTorch
* **Transformer Library:** Hugging Face Transformers
* **Optimizer:** AdamW
* **Loss Function:** Negative Log-Likelihood Loss
* **Epochs:** 3
* **Batch Size:** 32
* **Train / Validation / Test Split:** 70% / 15% / 15%
* **Device:** GPU when available

## Model Evaluation

| Class            | Precision |   Recall | F1-score |   Support |
| ---------------- | --------: | -------: | -------: | --------: |
| True News        |      0.83 |     0.89 |     0.86 |     3,212 |
| Fake News        |      0.90 |     0.83 |     0.86 |     3,523 |
| **Accuracy**     |           |          | **0.86** | **6,735** |
| **Macro Avg**    |  **0.86** | **0.86** | **0.86** | **6,735** |
| **Weighted Avg** |  **0.86** | **0.86** | **0.86** | **6,735** |

The model achieved **86% test accuracy** and **86% macro F1-score**, with balanced performance across true and fake news classes.

## Unseen Headline Test

The trained model was tested on four unseen news headlines:

```text
Predictions: [1, 1, 0, 0]
```

Using the project label mapping:

```text
0 = True
1 = Fake
```

The sample predictions correctly identified the first two examples as fake and the last two examples as true.

## Web Application

The original Flask demo is kept in `legacy/flask_app/` for reference. It has been replaced by a FastAPI service (see [Serving API](#serving-api)).
![Flask web app](docs/images/web_app.png)

## Business Impact

This project shows how transformer-based NLP can support misinformation review workflows by classifying news headlines into true or fake categories. The model can help prioritize content for human review, reduce manual screening effort, and demonstrate how pretrained language models can be adapted to text classification tasks.

## Tech Stack

Python, Pandas, NumPy, PyTorch, Hugging Face Transformers, BERT, Scikit-learn, Matplotlib, Flask, Jupyter Notebook

## Repository Structure

> The project is being rebuilt from a notebook into a production-style package. Folders under `src/fakenews/` fill in phase by phase.

```text
Fake_news_Detection_Bert/
├── .github/workflows/
│   ├── ci.yml                 # lint, type-check, test, and build the serving image's dependencies
│   └── drift.yml              # weekly drift report on committed samples; opens a `drift` issue
├── deploy/                    # local monitoring stack: docker compose, Prometheus rules, Grafana dashboard
├── Dockerfile                 # CPU serving image (merged v4 + FastAPI)
├── infra/                     # Terraform: bootstrap (ECR, state, budget) + on-demand demo (ECS Fargate, ALB)
├── configs/base.yaml          # project config, validated by src/fakenews/config.py
├── data/                      # not in git: raw/ (True.csv, Fake.csv), processed/
├── docs/
│   ├── images/                # README images
│   ├── decisions/             # design decision records
│   └── runbook.md             # alerts, rollback, retraining
├── legacy/                    # original Flask app, requirements.txt, myvenv.yml
├── notebooks/
│   ├── 01_eda_and_baselines.ipynb   # Phase 0: leak-free split, shortcut probes, baselines
│   └── archive/               # 00_original_frozen_bert.ipynb
├── reports/                   # results tables and figures
├── scripts/gpu_smoke_test.py  # checks QLoRA training works on the local GPU
├── src/fakenews/              # package: config, utils, data, baselines, evaluation, training, ...
├── tests/
├── .pre-commit-config.yaml
├── pyproject.toml             # dependencies, tool settings and tasks
└── uv.lock
```

## How to Run

Requires [uv](https://docs.astral.sh/uv/). Training needs an NVIDIA GPU with CUDA 12.8+ drivers.

```bash
git clone https://github.com/amit4009/Fake_news_Detection_Bert.git
cd Fake_news_Detection_Bert
uv sync                      # installs everything, including the GPU training stack
uv run pre-commit install    # run lint and format checks before every commit
```

Download `True.csv` and `Fake.csv` from the Kaggle "Fake and Real News" dataset into `data/raw/`. The FakeNewsNet out-of-domain test files are downloaded automatically by `uv run poe data`. See [`reports/data_card.md`](reports/data_card.md) for what the build produces.

Common tasks (defined in `pyproject.toml`, run with [poethepoet](https://poethepoet.natn.io/)):

| Command | What it does |
| --- | --- |
| `uv run poe data` | Build, validate and log all datasets; writes `reports/data_card.md` |
| `uv run poe baselines` | Train and evaluate all baselines; regenerates [`reports/leaderboard.md`](reports/leaderboard.md) |
| `uv run poe mlflow` | MLflow UI at http://127.0.0.1:5000 (runs, metrics, data versions) |
| `uv run poe check` | Everything CI runs: lint, format check, type-check, tests |
| `uv run poe test` | Tests with coverage |
| `uv run poe format` | Auto-format the code |
| `uv run poe smoke` | QLoRA GPU smoke test |
| `uv run poe notebook` | Open the Phase 0 notebook |
| `uv run poe serve` | FastAPI service at http://127.0.0.1:8000/docs |
| `uv run poe docker-build` / `docker-run` | Build and run the CPU serving image |
| `uv run poe smoke-api` | End-to-end checks against a running API |
| `uv run poe monitoring-up` / `monitoring-down` | Local API + Prometheus + Grafana stack |
| `uv run poe replay` | Replay held-out or out-of-domain headlines through a running API |
| `uv run poe drift run` | Drift report: reference vs current window, logged to MLflow |

### Serving API

The service loads the model once at startup and exposes:

| Endpoint | Purpose |
| --- | --- |
| `POST /predict` | `{"text": "..."}` returns `prediction_id`, `label`, calibrated `p_fake`, `truncated`, `model_version`, `latency_ms` |
| `POST /predict/batch` | `{"texts": [...]}`, up to 16 titles, results in input order |
| `POST /feedback` | `{"prediction_id": "...", "label": "fake" or "true"}`: the correct label for a served prediction |
| `GET /health` | Liveness, and whether the model is loaded |
| `GET /metadata` | Model version, calibration, data version, evaluation metrics and intended use |
| `GET /metrics` | Prometheus metrics: HTTP traffic and latency, predictions by label, P(fake) histogram, model latency, errors, feedback |

Settings come from environment variables (`src/fakenews/api/settings.py`). To serve the merged model on CPU, as in [decision 003](docs/decisions/003-serve-0.5b-on-fargate.md):

```bash
FAKENEWS_MODEL_SOURCE=outputs/merged/v3 FAKENEWS_DEVICE=cpu FAKENEWS_TORCH_THREADS=2 uv run poe serve
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
     -d '{"text": "Senate passes bipartisan infrastructure bill after weeks of talks"}'
```

The default source is `models:/fakenews-classifier@champion` (the 4-bit adapter, which needs a GPU). On 2 laptop CPU threads a single headline takes about 280 ms end to end with v4 and about 100 ms with v3. Invalid input (empty after cleaning, over 1,000 characters, too many titles) returns 422 with a readable `detail`. The score measures resemblance to ISOT-style fake headlines; it is not a fact check.

### Docker

The `Dockerfile` builds a CPU serving image with the merged v3 model (Qwen2.5-0.5B) baked in (`outputs/merged/v3`, produced by `uv run poe merge`; pass `--build-arg MODEL_DIR=outputs/merged/v4` for the 1.5B model). It installs only the locked `serve` dependency group (CPU torch 2.11, transformers, FastAPI), not CUDA, peft, bitsandbytes, MLflow or scikit-learn. It runs as a non-root user and has a health check on `/health`.

```bash
uv run poe docker-build        # docker build -t fakenews-api:dev .
uv run poe docker-run          # serves on http://127.0.0.1:8000
uv run poe smoke-api           # end-to-end checks + latency against a running server
```

On Fargate (2 vCPU), the served v3 model takes p50 370 / p95 471 ms per headline; v4 took ~1.3 s there, which is why v3 is served ([decision 003](docs/decisions/003-serve-0.5b-on-fargate.md)). Measured locally for the v4 image with the limits of the target host (`--cpus 2 --memory 16g`): model load 6.1 s, `/predict` p50 278 ms / p95 389 ms over 20 calls, 7.3 GB RAM, clean shutdown on SIGTERM in about 1 s. The image holds 2.9 GB of weights and a 1.2 GB Python environment. CI builds the dependency stage on every push and checks that it contains CPU torch and no training packages.

### AWS demo (on demand)

The image runs on ECS Fargate behind an Application Load Balancer, defined in Terraform under [`infra/`](infra/README.md). The stack is created only for demos: about $0.17/hour while it is up, about $0.40/month otherwise. A $5/month budget alarm and a 3-hour self-destruct timer cap the cost. Rationale and numbers: [decision 002](docs/decisions/002-aws-on-demand-deployment.md).

```bash
uv run poe aws-demo push    # build, tag v3-<git sha>, push to ECR
uv run poe aws-demo up      # terraform apply, wait for healthy, smoke test
uv run poe aws-demo down    # terraform destroy
```

### Monitoring

The API exposes Prometheus metrics and, when `FAKENEWS_PREDICTION_DB` is set, logs every prediction to SQLite: id, model version, P(fake), label, title length and style features, and a SHA-256 of the title (raw text only with `FAKENEWS_LOG_RAW_TEXT=1`). The demo has no real users, so traffic is replayed from held-out and out-of-domain data ([decision 004](docs/decisions/004-monitoring.md)).

```bash
uv run poe docker-build && uv run poe monitoring-up      # API, Prometheus :9090, Grafana :3000
uv run poe replay --source val --n 1000                  # reference window
uv run poe replay --source politifact --n 900            # out-of-domain: simulated drift
uv run poe monitoring-snapshot                           # copy the prediction log out
uv run poe drift run --db outputs/monitoring/predictions.db \
    --reference-tag replay:val --current-tag replay:politifact --name politifact
```

The drift report compares a window with the reference on length, word count, uppercase share and P(fake) (PSI), the predicted fake share, the out-of-vocabulary rate and a domain classifier, and adds an [Evidently](https://www.evidentlyai.com/) HTML report. Results on replayed traffic:

| Current window vs. 1,000 validation titles | Verdict | Domain AUC | Predicted fake share | Accuracy (feedback) |
| --- | --- | ---: | ---: | ---: |
| Test (in-domain) | no drift | 0.51 | 45% → 47% | 1.00 |
| PolitiFact | drift, 6 of 7 checks | 0.87 | 45% → 69% | 0.64 |
| GossipCop | drift, 5 of 7 checks | 0.98 | 45% → 86% | 0.29 |

![Grafana dashboard during a load test](docs/images/grafana_dashboard.png)

*Local Grafana during a 6-minute load test at 3 requests/s: in-domain test titles, then PolitiFact titles from about 05:55. The confidence heatmap shows the switch: scores spread from 0 and 1 into the middle, and live accuracy from feedback drops. The request-latency lines before 05:55 still include requests from before a histogram-bucket fix (5-minute window); afterwards p95 is about 0.19 s, and client-measured p95 is 0.13 s.*

Alert rules (p95 latency, 5xx rate, fake-share shift, API down, logging failures) are in [`deploy/prometheus/alerts.yml`](deploy/prometheus/alerts.yml), and what to do for each is in the [runbook](docs/runbook.md). A weekly GitHub Action runs the drift report on committed samples and opens a `drift` issue when it finds drift.

The original notebook is at `notebooks/archive/00_original_frozen_bert.ipynb`.

## Limitations

* The model is trained on news titles only, not full article text.
* The BERT encoder is frozen, so the project does not fully fine-tune all BERT layers.
* The maximum sequence length is 15 tokens, which may truncate longer headlines.
* The dataset may contain publisher/source patterns that the model can learn instead of true misinformation signals.
* The model should not be treated as a production misinformation-detection system without broader validation.
* Real-world fake news detection requires additional context, source reliability signals, temporal validation, and human review.

## Future Improvements

* Train on full article text in addition to titles
* Increase maximum sequence length for richer context
* Fine-tune all or selected BERT layers instead of freezing the encoder
* Add confusion matrix visualization
* Compare BERT with DistilBERT and RoBERTa
* Add SHAP or attention-based interpretability analysis
* Improve the Flask app with cleaner UI and API endpoint examples
