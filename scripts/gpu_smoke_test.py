"""GPU smoke test for QLoRA training.

Loads a small LLM in 4-bit NF4, attaches LoRA adapters for sequence classification,
and runs a few training steps on real headlines. Reports speed, peak GPU memory,
and whether the loss is finite and falling.

Usage:
    uv run poe smoke
    uv run python scripts/gpu_smoke_test.py --model Qwen/Qwen2.5-0.5B --steps 10
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import random
import sys
import time
from pathlib import Path

# Transformers 5 loads optional "hub kernels" (e.g. Liger) by default. They need Triton,
# which has no Windows build, so turn them off there. Must be set before importing transformers.
if sys.platform == "win32":
    os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig

from fakenews.utils import seed_everything

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"


def load_titles(n: int, seed: int) -> tuple[list[str], list[int]]:
    """Read n balanced headlines from the raw CSVs (0 = true, 1 = fake)."""
    csv.field_size_limit(10**9)
    rows: list[tuple[str, int]] = []
    for name, label in (("True.csv", 0), ("Fake.csv", 1)):
        with open(RAW_DIR / name, encoding="utf-8") as f:
            titles = [r["title"] for r in csv.DictReader(f) if r["title"].strip()]
        rng = random.Random(seed)
        rows += [(t, label) for t in rng.sample(titles, n // 2)]
    random.Random(seed).shuffle(rows)
    return [t for t, _ in rows], [y for _, y in rows]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-length", type=int, default=48)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if not torch.cuda.is_available():
        print("FAIL: CUDA is not available to PyTorch.")
        return 1

    seed_everything(args.seed)
    gpu = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"GPU: {gpu} (sm_{cap[0]}{cap[1]}), compute dtype: {compute_dtype}")

    # 1. Load the base model in 4-bit NF4
    t0 = time.perf_counter()
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=2,
        quantization_config=bnb,
        device_map={"": 0},
        dtype=compute_dtype,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    load_s = time.perf_counter() - t0
    mem_after_load = torch.cuda.memory_allocated() / 2**30
    print(f"Loaded {args.model} in 4-bit in {load_s:.1f}s, GPU memory {mem_after_load:.2f} GB")

    # 2. Attach LoRA adapters
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    # 3. Train for a few steps on real headlines
    texts, labels = load_titles(args.steps * args.batch_size, args.seed)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=2e-4)
    model.train()
    torch.cuda.reset_peak_memory_stats()
    losses: list[float] = []
    step_times: list[float] = []
    for step in range(args.steps):
        sl = slice(step * args.batch_size, (step + 1) * args.batch_size)
        batch = tokenizer(
            texts[sl],
            padding=True,
            truncation=True,
            max_length=args.max_length,
            return_tensors="pt",
        ).to(0)
        y = torch.tensor(labels[sl], device=0)
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = model(**batch, labels=y)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        step_times.append(time.perf_counter() - t)
        losses.append(out.loss.item())
        if step % 5 == 0 or step == args.steps - 1:
            print(f"  step {step:>3}  loss {losses[-1]:.4f}  {step_times[-1] * 1000:.0f} ms")

    # 4. Report
    peak = torch.cuda.max_memory_allocated() / 2**30
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    warm = step_times[3:] or step_times
    ms_per_step = 1000 * sum(warm) / len(warm)
    first, last = sum(losses[:5]) / 5, sum(losses[-5:]) / 5
    finite = all(math.isfinite(x) for x in losses)
    est_epoch_min = (31_000 / args.batch_size) * ms_per_step / 1000 / 60

    print("\n=== Result ===")
    print(f"Peak GPU memory during training: {peak:.2f} GB of {total:.1f} GB")
    print(f"Average step time (batch {args.batch_size}, warm): {ms_per_step:.0f} ms")
    print(f"Estimated time per epoch on ~31k training titles: {est_epoch_min:.1f} min")
    print(f"Loss: first 5 steps avg {first:.4f} -> last 5 steps avg {last:.4f}")
    ok = finite and last < first
    print(
        "PASS: QLoRA training works on this GPU."
        if ok
        else "CHECK: loss did not fall or was not finite."
    )
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
