"""Load a released model (registry alias or local folder) into a ready ``Predictor``.

Two weight formats:

* ``adapter``: the LoRA adapter on the base model, loaded in 4-bit NF4 (GPU + bitsandbytes),
  exactly as it was trained and evaluated.
* ``merged``: LoRA folded into 16-bit weights (``scripts/merge_adapter.py``); no bitsandbytes,
  so it also runs on CPU. Needs only torch and transformers: this is the serving image's path.

The training stack (peft, bitsandbytes) and MLflow are imported only when an adapter or a
``models:/`` URI is actually loaded.
"""

from __future__ import annotations

from pathlib import Path

import torch

from fakenews.inference.hf import Device, HFScorer, load_merged
from fakenews.inference.metadata import ModelMetadata
from fakenews.inference.predictor import Predictor


def _load_adapter(
    directory: Path, meta: ModelMetadata, batch_size: int, device: Device
) -> HFScorer:
    from fakenews.config import QLoRAConfig
    from fakenews.training.qlora import QLoRAClassifier  # peft + bitsandbytes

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


def resolve_release(source: str | Path, cache_dir: Path | None = None) -> Path:
    """A local release folder, downloading it first if ``source`` is a ``models:/`` URI.

    For a URI the MLflow tracking store must already be configured (``fakenews.tracking``).
    """
    if isinstance(source, str) and source.startswith("models:/"):
        dst = None
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            dst = str(cache_dir)
        import mlflow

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
        scorer = load_merged(directory, meta, batch_size=batch_size, device=device, dtype=dtype)
    else:
        if device == "cpu" and meta.quantize_4bit:
            raise RuntimeError("4-bit adapter models need a GPU; merge it for CPU serving")
        scorer = _load_adapter(directory, meta, batch_size, device)
    return Predictor(scorer, meta)
