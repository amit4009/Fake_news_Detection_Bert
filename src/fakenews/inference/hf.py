"""Hugging Face scoring with only torch and transformers.

The serving image imports this module and nothing from training: no peft, no bitsandbytes, no
MLflow. Training-time evaluation (``fakenews.training.qlora``) imports ``score_logits`` from here,
so the served model and the evaluated model are scored by the same function.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

# Transformers 5 loads optional Triton "hub kernels" by default; Triton has no Windows build.
if sys.platform == "win32":
    os.environ.setdefault("USE_HUB_KERNELS", "NO")

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, PreTrainedTokenizerBase

from fakenews.evaluation.protocol import FloatArray
from fakenews.inference.metadata import ModelMetadata

Device = Literal["auto", "cpu", "cuda"]
DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


def has_cuda() -> bool:
    """A usable GPU. On Windows is_available() can be True with no visible device."""
    return bool(torch.cuda.is_available() and torch.cuda.device_count() > 0)


def default_device() -> torch.device:
    return torch.device("cuda" if has_cuda() else "cpu")


def compute_dtype() -> torch.dtype:
    if has_cuda():
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def score_logits(
    model: Any,
    tokenizer: PreTrainedTokenizerBase,
    texts: Sequence[str],
    *,
    max_length: int,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> FloatArray:
    """Log-odds of "fake" (logit[fake] - logit[true]) per text, in input order.

    Shared by training-time evaluation and the serving Predictor, so both score identically.
    sigmoid(log-odds) equals softmax(logits)[fake]; temperature scaling divides the log-odds.
    """
    model.eval()
    texts = list(texts)
    order = np.argsort([len(t) for t in texts])  # similar lengths per batch = less padding
    out = np.empty(len(texts), dtype=np.float64)
    with torch.no_grad():
        for begin in range(0, len(texts), batch_size):
            idx = order[begin : begin + batch_size]
            batch = tokenizer(
                [texts[i] for i in idx],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            inputs = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device.type, dtype=dtype, enabled=device.type == "cuda"):
                logits = model(**inputs).logits.float()
            out[idx] = (logits[:, 1] - logits[:, 0]).cpu().numpy()
    return out


def token_counts(tokenizer: PreTrainedTokenizerBase, texts: Sequence[str]) -> list[int]:
    """Untruncated token count per text (to flag inputs longer than max_length)."""
    return [len(ids) for ids in tokenizer(list(texts), truncation=False)["input_ids"]]


class HFScorer:
    """``Scorer`` backed by a Hugging Face sequence-classification model."""

    def __init__(
        self,
        model: Any,
        tokenizer: PreTrainedTokenizerBase,
        *,
        max_length: int,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.model, self.tokenizer = model, tokenizer
        self.max_length, self.batch_size = max_length, batch_size
        self.device, self.dtype = device, dtype

    def logits(self, texts: Sequence[str]) -> FloatArray:
        return score_logits(
            self.model,
            self.tokenizer,
            texts,
            max_length=self.max_length,
            batch_size=self.batch_size,
            device=self.device,
            dtype=self.dtype,
        )

    def token_counts(self, texts: Sequence[str]) -> list[int]:
        return token_counts(self.tokenizer, texts)


def load_merged(
    directory: Path,
    meta: ModelMetadata,
    *,
    batch_size: int,
    device: Device = "auto",
    dtype: str | None = None,
) -> HFScorer:
    """Merged (standalone 16-bit) weights; runs on CPU or GPU without bitsandbytes."""
    dev = default_device() if device == "auto" else torch.device(device)
    if dtype is not None:
        torch_dtype = DTYPES[dtype]
    else:  # CPUs are fastest in float32; GPUs in bf16/fp16
        torch_dtype = compute_dtype() if dev.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(directory)
    model = AutoModelForSequenceClassification.from_pretrained(directory, dtype=torch_dtype)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.to(dev)
    return HFScorer(
        model,
        tokenizer,
        max_length=meta.max_length,
        batch_size=batch_size,
        device=dev,
        dtype=torch_dtype,
    )
