"""Merge a release's LoRA adapter into standalone 16-bit weights, for serving without bitsandbytes.

Usage:
    uv run poe merge --release outputs/releases/v4/adapter --out outputs/merged/v4

The adapter was trained against the *4-bit NF4* base. Merging it into the original bf16
weights would pair it with slightly different base weights than it learned on. So, when a GPU
is available, the base is loaded in 4-bit exactly as in training, dequantized to bf16 (the
values the adapter actually saw), and only then merged: W' = dequant(W_nf4) + (alpha/r)·B·A.
The script then checks the merged model against the adapter model on real titles.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from fakenews.config import QLoRAConfig, load_config
from fakenews.evaluation.datasets import load_eval_data
from fakenews.inference.loading import load_predictor
from fakenews.inference.metadata import ModelMetadata
from fakenews.training.qlora import QLoRAClassifier, _has_cuda
from fakenews.utils import find_project_root


def merge(release: Path, out: Path) -> ModelMetadata:
    meta = ModelMetadata.read(release)
    if meta.format != "adapter":
        raise ValueError(f"{release} is already merged")
    from_nf4 = meta.quantize_4bit and _has_cuda()
    cfg = QLoRAConfig(
        base_model=meta.base_model, revision=meta.base_revision, quantize_4bit=from_nf4
    )
    kwargs = QLoRAClassifier(cfg)._base_model_kwargs()
    if not from_nf4:
        kwargs["dtype"] = torch.bfloat16
    base = AutoModelForSequenceClassification.from_pretrained(meta.base_model, **kwargs)
    if from_nf4:
        base = base.dequantize()  # NF4 -> bf16, bit-for-bit what the adapter was trained on
    tokenizer = AutoTokenizer.from_pretrained(release)
    base.config.pad_token_id = tokenizer.pad_token_id
    merged = PeftModel.from_pretrained(base, release).merge_and_unload()
    merged = merged.to(device="cpu", dtype=torch.bfloat16)
    merged.config.quantization_config = None  # a plain 16-bit model now

    if out.exists():
        shutil.rmtree(out)
    merged.save_pretrained(out)
    tokenizer.save_pretrained(out)
    merged_meta = meta.model_copy(
        update={"format": "merged", "quantize_4bit": False, "merged_from_nf4": from_nf4}
    )
    merged_meta.write(out)
    return merged_meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", required=True, type=Path, help="adapter release folder")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--verify", type=int, default=2000, help="titles to compare (0 = skip)")
    args = parser.parse_args()

    meta = merge(args.release, args.out)
    size = sum(f.stat().st_size for f in args.out.glob("*.safetensors")) / 2**30
    print(f"merged -> {args.out} ({size:.2f} GB, from NF4: {meta.merged_from_nf4})")
    if not args.verify:
        return

    root = find_project_root()
    config = load_config(root / "configs/base.yaml")
    data = load_eval_data(config.paths.resolve(root).processed_dir, meta.split_strategy)
    titles = data.tests["test_neutral"]["title"].sample(args.verify, random_state=0).tolist()
    p_adapter = load_predictor(args.release).p_fake(titles)
    torch.cuda.empty_cache()
    p_merged = load_predictor(args.out).p_fake(titles)  # bf16 on GPU, fp32 on CPU
    agree = np.mean((p_adapter >= meta.threshold) == (p_merged >= meta.threshold))
    print(
        f"merged vs adapter on {len(titles)} style-neutral titles: label agreement "
        f"{agree:.4f}, mean |dp| {np.mean(np.abs(p_adapter - p_merged)):.4f}, "
        f"max |dp| {np.max(np.abs(p_adapter - p_merged)):.4f}"
    )


if __name__ == "__main__":
    main()
