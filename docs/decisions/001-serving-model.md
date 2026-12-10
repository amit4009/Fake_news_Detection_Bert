# 001: Which model to serve, in which format

- **Status:** accepted (2026-12-07)
- **Decision:** `fakenews-classifier` **v4** (Qwen2.5-1.5B + QLoRA adapter, temperature 1.83) becomes `champion`. It is served as **merged fp32 weights on CPU** by default, with merged bf16 on GPU as the fast option. **v3** (Qwen2.5-0.5B) is the documented fallback.
- **Evidence:** [`reports/leaderboard.md`](../../reports/leaderboard.md), [`reports/benchmark.md`](../../reports/benchmark.md), MLflow experiments `releases` and `benchmark`.

## Context

Phase 4 produced two models that clear the in-domain robustness bar, trained with the same recipe (50% style augmentation, checkpoint chosen on style-neutral validation):

| | v4: 1.5B | v3: 0.5B | Best baseline |
| --- | ---: | ---: | ---: |
| Style-neutral macro F1 | **0.981** [0.977, 0.985] | 0.975 [0.970, 0.979] | 0.938 |
| PolitiFact / GossipCop macro F1 | 0.588 / 0.298 | 0.611 / 0.299 | 0.635 / 0.379 |
| Style-neutral ECE after temperature scaling | 0.008 | 0.013 | n/a |

Phase 7 deploys to a small CPU host (a free Hugging Face Space has 2 vCPUs and 16 GB RAM), and the API answers one headline at a time interactively.

**Rule set before benchmarking (from the roadmap):** serve the 1.5B model if its CPU p95 latency at batch size 1 is under 500 ms; otherwise serve the 0.5B model on CPU and keep the 1.5B model for GPU.

## Measurements (end-to-end `Predictor.predict`, style-neutral test titles)

| Config | p50 / p95 ms, batch 1 | Titles/s, batch 32 | Peak memory |
| --- | ---: | ---: | ---: |
| v4 merged fp32, CPU, 20 threads | 116 / 139 | 10 | 7.4 GB RAM |
| **v4 merged fp32, CPU, 2 threads** | **309 / 367** | 3 | 7.2 GB RAM |
| v3 merged fp32, CPU, 2 threads | 90 / 111 | 12 | 3.1 GB RAM |
| v4 merged bf16, GPU | 29 / 57 | 328 | 3.1 GB VRAM |
| v4 4-bit adapter, GPU (as trained) | 65 / 128 | 226 | 1.4 GB VRAM |

## Decision and reasons

1. **v4 passes the rule even on 2 CPU threads** (p95 367 ms < 500 ms) and fits in 16 GB RAM, so the more accurate model is served. Its style-neutral F1 is 0.6 points higher with non-overlapping confidence intervals, and it is better calibrated.
2. **Merged weights, not the 4-bit adapter, for serving.** 4-bit NF4 is a *training-memory* technique: on the GPU it was 2x *slower* than merged bf16 (de-quantizing on every matmul) and bitsandbytes needs CUDA. The merge folds LoRA into the *de-quantized NF4* weights the adapter was trained against. On 2,000 titles, the merged model gave the same label as the 4-bit model on 100% of them (GPU), and 99.7% after the fp32 CPU conversion.
3. **fp32 on CPU** because most CPUs have no fast bf16 matrix units; that doubles memory (7.4 GB), which still fits.

## Consequences

- **Batch requests are expensive on CPU.** v4 scores ~3 titles/s on 2 threads (batch 32 takes ~10 s). The Phase 6 API will cap batch size (16) and document the limit; bulk scoring belongs on the GPU path or an offline job.
- **Fallback is one command away.** If production p95 exceeds 500 ms (slower host, longer inputs), promote v3: `uv run poe release promote --version 3` then re-merge. It is 3.3x faster on CPU at a cost of 0.6 points of style-neutral F1. Note that v3 and v4 disagree on 2.1% of titles: they are different models, not a compressed copy.
- **Out-of-domain weakness is unchanged by this choice.** Both models are below the TF-IDF baselines on PolitiFact and GossipCop; temperature scaling halves their log loss there but barely moves ECE (0.38 to 0.36 on PolitiFact). The API must present scores as "similar to ISOT-style fake news", and Phase 8 monitors input drift.
- **Rollback:** `uv run poe release promote --version <previous>` moves the alias back; the API reloads `@champion`.

## Alternatives considered

- **Serve v3 (0.5B) by default:** faster and smaller, but the rule says the larger model fits the budget, and it is more accurate in-domain.
- **Serve the 4-bit adapter:** smallest GPU memory (1.4 GB), but slower than bf16, GPU-only, and adds bitsandbytes to the serving image.
- **ONNX / int8 CPU quantization:** likely 2-4x faster on CPU; deferred until latency is a real problem, since it adds another numerical-parity check.
