"""Load a released model (registry alias or local folder) into a ready ``Predictor``.

Needs the training stack (torch, transformers, peft). Two weight formats:

* ``adapter``: the LoRA adapter on the base model, loaded in 4-bit NF4 (GPU + bitsandbytes),
  exactly as it was trained and evaluated.
* ``merged``: LoRA folded into 16-bit weights (``scripts/merge_adapter.py``); no bitsandbytes,
  so it also runs on CPU.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import mlflow
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedTokenizerBase,
)

from fakenews.config import QLoRAConfig
from fakenews.evaluation.protocol import FloatArray
from fakenews.inference.metadata import ModelMetadata
from fakenews.inference.predictor import Predictor
from fakenews.training.qlora import (
    QLoRAClassifier,
    _compute_dtype,
    _device,
    score_logits,
    token_counts,
)

Device = Literal["auto", "cpu", "cuda"]
DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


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


def _load_adapter(
    directory: Path, meta: ModelMetadata, batch_size: int, device: Device
) -> HFScorer:
    cfg = QLoRAConfig(
        base_model=meta.base_model,
        revision=meta.base_revision,
        quantize_4bit=meta.quantize_4bit,
        max_length=meta.max_length,
        eval_batch_size=batch_size,
    )
    clf = QLoRAClassifier(cfg)
    if device == "cpu":  # 16-bit adapter models only (checked by the caller)
        clf.device, clf.dtype = torch.device("cpu"), torch.float32
    clf.load_adapter(directory)
    assert clf.tokenizer is not None
    return HFScorer(
        clf.model,
        clf.tokenizer,
        max_length=meta.max_length,
        batch_size=batch_size,
        device=clf.device,
        dtype=clf.dtype,
    )


def _load_merged(
    directory: Path, meta: ModelMetadata, batch_size: int, device: Device, dtype: str | None
) -> HFScorer:
    dev = _device() if device == "auto" else torch.device(device)
    if dtype is not None:
        torch_dtype = DTYPES[dtype]
    else:  # CPUs are fastest in float32; GPUs in bf16/fp16
        torch_dtype = _compute_dtype() if dev.type == "cuda" else torch.float32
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


def resolve_release(source: str | Path, cache_dir: Path | None = None) -> Path:
    """A local release folder, downloading it first if ``source`` is a ``models:/`` URI.

    For a URI the MLflow tracking store must already be configured (``fakenews.tracking``).
    """
    if isinstance(source, str) and source.startswith("models:/"):
        dst = None
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            dst = str(cache_dir)
        return Path(mlflow.artifacts.download_artifacts(source, dst_path=dst))
    path = Path(source)
    if not path.is_dir():
        raise FileNotFoundError(f"model folder {path} not found")
    return path


def load_predictor(
    source: str | Path,
    *,
    device: Device = "auto",
    dtype: str | None = None,
    batch_size: int = 64,
    cache_dir: Path | None = None,
) -> Predictor:
    """Predictor for a registry URI (``models:/fakenews-classifier@champion``) or a folder."""
    directory = resolve_release(source, cache_dir)
    meta = ModelMetadata.read(directory)
    if meta.format == "merged":
        scorer = _load_merged(directory, meta, batch_size, device, dtype)
    else:
        if device == "cpu" and meta.quantize_4bit:
            raise RuntimeError("4-bit adapter models need a GPU; merge it for CPU serving")
        scorer = _load_adapter(directory, meta, batch_size, device)
    return Predictor(scorer, meta)
