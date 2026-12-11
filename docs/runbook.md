# Runbook: fake-news API

What to do when an alert fires, how to roll back, and when to retrain. Monitoring design and
thresholds: [decision 004](decisions/004-monitoring.md).

## Where things are

| What | Local stack (`uv run poe monitoring-up`) | AWS demo (`uv run poe aws-demo up`) |
|---|---|---|
| Web UI | http://127.0.0.1:8000 | `<alb url>/` |
| API docs | http://127.0.0.1:8000/docs | `<alb url>/docs` |
| Metrics | http://127.0.0.1:8000/metrics | `<alb url>/metrics` (not scraped) |
| Alerts | http://127.0.0.1:9090/alerts | none (no Prometheus on AWS) |
| Dashboard | http://127.0.0.1:3000, "Fake news API" | none |
| Request logs | `docker compose -f deploy/docker-compose.yml logs api` | CloudWatch log group `/ecs/fakenews-demo` |
| Prediction log | volume `fakenews-monitoring_predictions`, `predictions.db` | off (the task's disk is lost on shutdown) |

Every request log line is JSON with `request_id`, `path`, `status` and `ms`. Clients get the same
id in the `X-Request-ID` response header, so a user report can be matched to its log line.

Copy the prediction log out of the local stack for a drift report. This uses SQLite's online
backup, so the copy is consistent while the API keeps writing (a plain file copy can miss rows
still in the write-ahead log):

```bash
uv run poe monitoring-snapshot    # -> outputs/monitoring/predictions.db
```

## Alerts

### FakenewsApiDown

Prometheus could not scrape `/metrics` for 2 minutes.

1. `docker compose -f deploy/docker-compose.yml ps`: is `api` running or restarting?
2. Read the last log lines. A failed model load stops startup on purpose (`model_loaded` never
   appears), so the cause is in the traceback: a missing model folder, or out of memory (the 0.5B
   model needs about 3 GB of RAM).
3. If the newest image is the cause, roll back (below).

### FakenewsHighLatency

p95 of single-title `/predict` calls is above 1 s for 5 minutes. Expected p95 for v3 is about
0.13 s in the local container and 0.47 s on Fargate with 2 vCPU (decision 003).

1. Dashboard, "Model latency per request": if model time is also high, the CPU is the bottleneck.
   If only request latency is high, requests are queueing for the model lock: traffic is above
   what one replica serves (on Fargate about 2.7 titles/s with v3, since each takes ~370 ms;
   in the local 2-CPU container about 9 titles/s whatever the concurrency, see
   [reports/load_test.md](../reports/load_test.md)). Batching barely helps on 2 CPUs (10.3
   titles/s with batches of 16), so the fix is more replicas.
2. Check that the container has its 2 CPUs and that `FAKENEWS_TORCH_THREADS` matches them.
3. Fixes, in order: add replicas behind the load balancer; move bulk scoring to an offline batch
   job; serve a smaller model.

### FakenewsHighErrorRate

More than 1% of requests return 5xx for 5 minutes. Rejected titles are 422 and do not count.

1. Dashboard, "Errors by reason". `model_error` = an exception inside the model; find the
   `request_id` of a 500 in the request log and read the traceback above it.
2. If errors started with a deploy, roll back first and debug afterwards.

### FakenewsFakeShareShift

Over the last day, the share of titles labelled fake moved more than 15 points from the 45%
baseline (at least 200 predictions). This is the first sign of drift, or of a change in who calls
the API. It does not by itself mean the model is wrong.

1. Run a drift report on the last day (section "Drift").
2. Look at a sample of recent titles (if raw text logging is on) or their length and style.
3. If the inputs are a new kind of text, see "When to retrain".

### FakenewsPredictionLogFailing

Predictions are served, but writing them to SQLite failed. The API keeps answering on purpose;
drift reports will miss these predictions. Check the disk space and the volume mount, then
restart the API.

## Drift

```bash
# local stack: snapshot the log (above), then compare the last day with the reference replay
uv run poe drift run --db outputs/monitoring/predictions.db \
    --reference-tag replay:val --current-since-hours 24 --name last-day
```

Open `reports/drift/<name>/summary.md` for the verdict and `evidently.html` for the per-column
detail. The same files are logged to the MLflow `drift` experiment (`uv run poe mlflow`).

| Check | Drifted when | What it usually means |
|---|---|---|
| `psi_n_chars`, `psi_n_words` | PSI > 0.2 | Titles got longer or shorter: a new source or format |
| `psi_upper_share` | PSI > 0.2 | Different style (more or fewer ALL-CAPS words), the cue the original model over-used |
| `psi_p_fake` | PSI > 0.2 | The model's scores moved: drift in inputs or in the share of fake news |
| `fake_share_delta` | > 15 points | As above, on the final labels |
| `oov_rate_delta` | > 10 points | Many words the reference never saw: new topics or names |
| `domain_auc` | > 0.75 | A simple classifier can tell recent titles from reference ones |

The weekly GitHub Action ([drift.yml](../.github/workflows/drift.yml)) runs the same report on the
committed samples in `reports/drift/samples/` and opens or updates an issue labelled `drift`.
Run it by hand with `current_ood` to see a drift issue.

## Roll back

The serving model is baked into the image, so a rollback is a redeploy of an earlier image tag.
Tags are `v<model version>-<git sha>` and immutable; ECR keeps the last 2 images.

```bash
# AWS demo
aws ecr describe-images --repository-name fakenews-api --query "imageDetails[].imageTags" --output text
uv run poe aws-demo up --tag v3-ac0710b

# local stack: build or tag the older image as fakenews-api:dev, then
docker compose -f deploy/docker-compose.yml up -d api
```

To change the model rather than the code, move the registry alias and rebuild:
`uv run poe release promote --version <old>`, then `uv run poe docker-build --build-arg
MODEL_DIR=outputs/merged/v<old>` (decision 001). Every version keeps its own calibration
temperature and threshold in `model_metadata.json`, so they come back with it.

## When to retrain

Retrain when the inputs have moved **and** the model is worse on them, not on drift alone:

- the drift report shows `domain_auc` or `oov_rate_delta` drifted for 2 weeks in a row, **and**
- accuracy on feedback-labelled predictions is more than 5 points below the reference window, or
  a freshly labelled sample of recent titles scores macro F1 below 0.90.

Then: add labelled recent titles to the data build (`uv run poe data`), retrain
(`uv run poe train`), and compare on the old test sets **and** the new sample before promoting.
The out-of-domain results in Phase 4 show why: a model trained only on ISOT does not transfer to
other sources (PolitiFact macro F1 about 0.59), so new sources need new training data, not a
threshold change.
