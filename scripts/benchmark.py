"""Serving benchmark: latency, throughput, memory and quality per model / format / device.

Usage:
    uv run poe benchmark                       # every config whose model folder exists
    uv run poe benchmark --only v3-merged-cpu  # one config

Each config runs in a fresh subprocess so its peak memory is its own. Latency is measured
end to end through ``Predictor.predict`` (cleaning, tokenizing, model, calibration), on real
style-neutral test titles, after warm-up calls. Writes reports/benchmark.md and logs one
MLflow run per config to the ``benchmark`` experiment.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIGS: dict[str, dict[str, str]] = {
    "v4-adapter-nf4-gpu": {"source": "outputs/releases/v4/adapter", "device": "cuda"},
    "v3-adapter-nf4-gpu": {"source": "outputs/releases/v3/adapter", "device": "cuda"},
    "v4-merged-bf16-gpu": {"source": "outputs/merged/v4", "device": "cuda"},
    "v3-merged-bf16-gpu": {"source": "outputs/merged/v3", "device": "cuda"},
    "v4-merged-fp32-cpu": {"source": "outputs/merged/v4", "device": "cpu"},
    "v3-merged-fp32-cpu": {"source": "outputs/merged/v3", "device": "cpu"},
    # 2 threads ~ a small cloud CPU instance (e.g. a free Hugging Face Space has 2 vCPUs)
    "v4-merged-fp32-cpu-2t": {"source": "outputs/merged/v4", "device": "cpu", "threads": "2"},
    "v3-merged-fp32-cpu-2t": {"source": "outputs/merged/v3", "device": "cpu", "threads": "2"},
}
REFERENCE = "v4-adapter-nf4-gpu"  # what was trained and evaluated; others are compared to it
BATCH_SIZES = (1, 8, 32)
QUALITY_TITLES = 1000


def _iterations(device: str, batch: int) -> int:
    if device == "cuda":
        return {1: 200, 8: 60, 32: 30}[batch]
    return {1: 40, 8: 12, 32: 6}[batch]


def worker(name: str, out: Path) -> None:
    """Benchmark one config; write results JSON and the quality-sample probabilities."""
    import psutil
    import torch

    from fakenews.config import load_config
    from fakenews.evaluation.datasets import load_eval_data
    from fakenews.evaluation.metrics import classification_metrics
    from fakenews.inference.loading import load_predictor

    spec = CONFIGS[name]
    device = spec["device"]
    if "threads" in spec:
        torch.set_num_threads(int(spec["threads"]))
    config = load_config(ROOT / "configs/base.yaml")
    data = load_eval_data(config.paths.resolve(ROOT).processed_dir, "random")
    neutral = data.tests["test_neutral"].sample(frac=1.0, random_state=0)
    titles = neutral["title"].tolist()

    start = time.perf_counter()
    predictor = load_predictor(ROOT / spec["source"], device=device)  # type: ignore[arg-type]
    load_s = time.perf_counter() - start

    latency: dict[str, dict[str, float]] = {}
    cursor = 0
    for batch in BATCH_SIZES:
        times = []
        for i in range(3 + _iterations(device, batch)):  # 3 warm-up calls
            chunk = [titles[(cursor + j) % len(titles)] for j in range(batch)]
            cursor += batch
            t0 = time.perf_counter()
            predictor.predict(chunk)
            if device == "cuda":
                torch.cuda.synchronize()
            if i >= 3:
                times.append(time.perf_counter() - t0)
        arr = np.array(times) * 1000
        latency[str(batch)] = {
            "p50_ms": float(np.percentile(arr, 50)),
            "p95_ms": float(np.percentile(arr, 95)),
            "titles_per_s": float(batch * len(arr) / (arr.sum() / 1000)),
        }

    sample = neutral.head(QUALITY_TITLES)
    p = predictor.p_fake(sample["title"].tolist())
    y = sample["label"].to_numpy(dtype=np.int64)
    np.save(out.with_suffix(".npy"), p)

    proc = psutil.Process()
    mem = proc.memory_info()
    peak_rss = getattr(mem, "peak_wset", None) or mem.rss  # Windows exposes the true peak
    result = {
        "config": name,
        "device": device,
        "format": predictor.metadata.format,
        "base_model": predictor.metadata.base_model,
        "model_version": predictor.metadata.model_version,
        "load_s": load_s,
        "latency": latency,
        "peak_gpu_gb": torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else None,
        "peak_ram_gb": peak_rss / 2**30,
        "test_neutral_sample_macro_f1": classification_metrics(y, p)["macro_f1"],
        "torch_threads": torch.get_num_threads(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")


def _agreement_with_stored(p: np.ndarray) -> float | None:
    ref_path = ROOT / "outputs" / "benchmark_reference.npy"
    if not ref_path.is_file():
        return None
    return float(np.mean((p >= 0.5) == (np.load(ref_path) >= 0.5)))


def render(results: list[dict[str, Any]], hardware: dict[str, str]) -> str:
    lines = [
        "# Serving benchmark",
        "_Generated by `uv run poe benchmark`. Do not edit by hand._",
        "End-to-end `Predictor.predict` latency (cleaning, tokenizing, model, calibration) on "
        "style-neutral test titles, after 3 warm-up calls. *Agreement* is the share of "
        f"{QUALITY_TITLES:,} titles given the same label as `{REFERENCE}`, the model as "
        "trained and evaluated.",
        "**Hardware:** " + ", ".join(f"{k}: {v}" for k, v in hardware.items()),
    ]
    header = (
        "| Config | Load (s) | p50 / p95 ms, batch 1 | p50 / p95 ms, batch 8 | "
        "p50 / p95 ms, batch 32 | Titles/s (batch 32) | Peak GPU (GB) | Peak RAM (GB) | "
        "Macro F1 (sample) | Agreement |"
    )
    rows = [header, "|" + " --- |" * 10]
    for r in results:
        lat = r["latency"]
        cells = [
            f"`{r['config']}`",
            f"{r['load_s']:.1f}",
            *(f"{lat[b]['p50_ms']:.0f} / {lat[b]['p95_ms']:.0f}" for b in ("1", "8", "32")),
            f"{lat['32']['titles_per_s']:.0f}",
            "n/a" if r["peak_gpu_gb"] is None else f"{r['peak_gpu_gb']:.2f}",
            f"{r['peak_ram_gb']:.1f}",
            f"{r['test_neutral_sample_macro_f1']:.3f}",
            "n/a" if r.get("agreement") is None else f"{r['agreement']:.4f}",
        ]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n\n".join([*lines, "\n".join(rows)]) + "\n"


def log_to_mlflow(results: list[dict[str, Any]]) -> None:
    from fakenews.config import load_config
    from fakenews.tracking import start_run

    config = load_config(ROOT / "configs/base.yaml")
    for r in results:
        with start_run(
            "benchmark",
            config,
            run_name=r["config"],
            tags={"phase": "5", "device": r["device"], "format": r["format"]},
            params={"base_model": r["base_model"], "model_version": r["model_version"]},
            root=ROOT,
        ):
            import mlflow

            metrics = {f"batch{b}.{k}": v for b, d in r["latency"].items() for k, v in d.items()}
            metrics.update(
                {
                    "load_s": r["load_s"],
                    "peak_ram_gb": r["peak_ram_gb"],
                    "sample_macro_f1": r["test_neutral_sample_macro_f1"],
                }
            )
            if r["peak_gpu_gb"] is not None:
                metrics["peak_gpu_gb"] = r["peak_gpu_gb"]
            if r.get("agreement") is not None:
                metrics["agreement_with_reference"] = r["agreement"]
            mlflow.log_metrics(metrics)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.out)
        return

    import psutil

    names = [n for n in (args.only or CONFIGS) if (ROOT / CONFIGS[n]["source"]).is_dir()]
    tmp = Path(tempfile.mkdtemp(prefix="benchmark-"))
    json_path = ROOT / "reports" / "benchmark.json"
    previous: dict[str, dict[str, Any]] = {}
    if args.only and json_path.is_file():  # partial rerun: keep the other configs' rows
        previous = {r["config"]: r for r in json.loads(json_path.read_text())["results"]}
    results, probs = [], {}
    for name in names:
        print(f"benchmarking {name} ...", flush=True)
        out = tmp / f"{name}.json"
        subprocess.run(
            [sys.executable, __file__, "--worker", name, "--out", str(out)],
            check=True,
            env={**os.environ, "PYTHONWARNINGS": "ignore"},
        )
        result = json.loads(out.read_text(encoding="utf-8"))
        probs[name] = np.load(out.with_suffix(".npy"))
        results.append(result)
        print(json.dumps(result["latency"]), flush=True)

    if REFERENCE in probs:
        ref = probs[REFERENCE] >= 0.5
        for r in results:
            r["agreement"] = float(np.mean((probs[r["config"]] >= 0.5) == ref))
    else:  # partial rerun: agreement with the stored reference predictions
        for r in results:
            r["agreement"] = _agreement_with_stored(probs[r["config"]])
    if REFERENCE in probs:
        np.save(ROOT / "outputs" / "benchmark_reference.npy", probs[REFERENCE])
    logged = list(results)
    merged = {**previous, **{r["config"]: r for r in results}}
    results = [merged[n] for n in CONFIGS if n in merged]

    hardware = {
        "GPU": next((r["gpu"] for r in results if r["gpu"]), "none"),
        "CPU": platform.processor() or platform.machine(),
        "cores": f"{psutil.cpu_count(logical=False)} physical / {psutil.cpu_count()} logical",
        "RAM": f"{psutil.virtual_memory().total / 2**30:.0f} GB",
        "torch threads": f"{max(r['torch_threads'] for r in results)} (2 for -2t configs)",
    }
    path = ROOT / "reports" / "benchmark.md"
    path.write_text(render(results, hardware), encoding="utf-8", newline=chr(10))
    json_path.write_text(
        json.dumps({"hardware": hardware, "results": results}, indent=2) + chr(10),
        encoding="utf-8",
        newline=chr(10),
    )
    log_to_mlflow(logged)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
