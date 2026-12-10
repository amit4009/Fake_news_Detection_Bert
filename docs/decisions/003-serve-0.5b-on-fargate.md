# 003: Serve the 0.5B model (v3) on Fargate

- **Status:** accepted (2026-12-10). Amends [001](001-serving-model.md): the rule stays the same, but the measurement it was based on did not hold on the real host.
- **Decision:** `fakenews-classifier` **v3** (Qwen2.5-0.5B + QLoRA, temperature 1.92) becomes `champion` and is the model baked into the serving image (`outputs/merged/v3`, merged fp32 on CPU). v4 (1.5B) stays registered and is one command away.

## Context

Decision 001 applied the rule "serve the 1.5B model if CPU p95 at batch 1 is under 500 ms" using a laptop limited to 2 torch threads as a stand-in for a 2-vCPU host: v4 measured p95 367 ms and was chosen.

The first deployment to the real target (ECS Fargate, 2 vCPU / 10 GB, us-east-1, image `fakenews-api:v4-8120368`) measured:

| Measure | Value |
| --- | ---: |
| `/health` round trip from my machine (network only) | ~46 ms |
| Server-side model time per headline (`latency_ms`) | ~1,280 ms |
| Client p50 / p95 over 10 `/predict` calls | 1,411 / 1,433 ms |

So ~3.5x slower than the laptop proxy, and almost all of it is compute, not network. The rule fails in production.

**Why the proxy was wrong:** limiting torch to 2 threads limits *parallelism*, not *per-core speed*. A Fargate vCPU is one hyperthread on a shared server core (often an older generation with a lower clock than a recent laptop core), so 2 vCPU is closer to one slow physical core.

## Decision and reasons

1. **Apply the rule's fallback branch:** serve v3. Locally it was 3.3x faster than v4 at 2 threads (p95 111 ms vs 367 ms), so it is expected to land under 500 ms on Fargate.
2. **Cost of the switch:** style-neutral macro F1 0.975 vs 0.981 (0.6 points), slightly worse in-domain calibration (ECE 0.013 vs 0.008). Out-of-domain results are no worse (PolitiFact 0.611 vs 0.588). v3 and v4 disagree on 2.1% of titles.
3. **Cheaper than the alternatives:** 4 vCPU doubles the hourly price for at most ~2x speed; ONNX/int8 needs a new numerical-parity check. Both stay open if v3 is still too slow.

## Consequences

- `scripts/aws_demo.py` passes `MODEL_DIR` to `docker build`, so the image tag (`v<model>-<git sha>`) always names the model inside it. The Dockerfile default is `outputs/merged/v3`.
- Registry: `uv run poe release promote --version 3` (done). Rollback to the larger model: `promote --version 4`, push with `MODEL_DIR_REL = "outputs/merged/v4"`, `aws-demo up`.
- Benchmarks must run on the target hardware (or the same instance family) before a serving decision, not on a thread-limited laptop.

## Result on Fargate

Image `fakenews-api:v3-ac0710b` (1.16 GB compressed vs 2.82 GB for v4), same task size (2 vCPU / 10 GB), rolling update from v4 with no downtime. Smoke test 7/7 pass.

| Measure (20 `/predict` calls, mixed headlines) | v4 (1.5B) | v3 (0.5B) |
| --- | ---: | ---: |
| Server-side model time p50 / p95 | ~1,280 ms | 370 / 471 ms |
| Client p50 / p95 (incl. ~46 ms network) | 1,411 / 1,433 ms | 434 / 540 ms |

v3 meets the rule (p95 471 ms < 500 ms), but with little headroom: v3 is ~3.4x slower on Fargate than on the laptop, the same ratio as v4. If latency needs margin, the next steps are ONNX Runtime / int8 on CPU, then a larger task.
