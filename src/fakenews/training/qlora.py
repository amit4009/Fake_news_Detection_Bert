"""QLoRA fine-tuning of a decoder LLM (Qwen2.5) as a fake-news classifier.

The base model is loaded in 4-bit NF4 with double quantization and frozen; LoRA adapters on
every attention and MLP projection, plus the new 2-class "score" head, are trained in higher
precision. ``QLoRAClassifier`` implements the same ``Classifier`` protocol as the baselines,
so it goes through the identical evaluation harness.
"""

from __future__ import annotations

import math
import os
import random
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Self

# Transformers 5 loads optional Triton "hub kernels" by default; Triton has no Windows build.
if sys.platform == "win32":
    os.environ.setdefault("USE_HUB_KERNELS", "NO")

import mlflow
import numpy as np
import torch
from peft import (
    LoraConfig,
    PeftModel,
    TaskType,
    get_peft_model,
    get_peft_model_state_dict,
    prepare_model_for_kbit_training,
    set_peft_model_state_dict,
)
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedTokenizerBase,
    get_cosine_schedule_with_warmup,
)

from fakenews.config import QLoRAConfig
from fakenews.data.shortcuts import neutralize
from fakenews.evaluation.calibration import sigmoid
from fakenews.evaluation.metrics import classification_metrics
from fakenews.evaluation.protocol import FloatArray


def _has_cuda() -> bool:
    """A usable GPU. On Windows is_available() can be True with no visible device."""
    return bool(torch.cuda.is_available() and torch.cuda.device_count() > 0)


def _device() -> torch.device:
    return torch.device("cuda" if _has_cuda() else "cpu")


def _compute_dtype() -> torch.dtype:
    if _has_cuda():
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


class QLoRAClassifier:
    """Classifier protocol implementation backed by a QLoRA-tuned decoder LLM."""

    def __init__(
        self,
        cfg: QLoRAConfig,
        *,
        validation: tuple[Sequence[str], Sequence[int]] | None = None,
        seed: int = 42,
        name: str | None = None,
    ) -> None:
        self.cfg = cfg
        self.validation = validation
        self.seed = seed
        self.name = name or "qlora_" + cfg.base_model.split("/")[-1].lower()
        self.device = _device()
        self.dtype = _compute_dtype()
        self.model: Any = None
        self.tokenizer: PreTrainedTokenizerBase | None = None
        self.stats: dict[str, float] = {}

    # ------------------------------------------------------------------ model setup
    def _base_model_kwargs(self) -> dict[str, Any]:
        """from_pretrained arguments: 2 labels, and 4-bit NF4 + double quantization on GPU."""
        cfg = self.cfg
        kwargs: dict[str, Any] = {"num_labels": 2, "revision": cfg.revision, "dtype": self.dtype}
        if cfg.quantize_4bit:
            if not _has_cuda():
                raise RuntimeError("4-bit QLoRA needs a CUDA GPU; set quantize_4bit: false on CPU")
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",  # 4-bit NormalFloat: levels at normal quantiles
                bnb_4bit_use_double_quant=True,  # also quantize the per-block scale constants
                bnb_4bit_compute_dtype=self.dtype,  # dequantize to bf16 for each matmul
            )
            kwargs["device_map"] = {"": 0}
        return kwargs

    def _load(self) -> None:
        cfg = self.cfg
        tokenizer = AutoTokenizer.from_pretrained(cfg.base_model, revision=cfg.revision)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForSequenceClassification.from_pretrained(
            cfg.base_model, **self._base_model_kwargs()
        )
        # Decoder classifiers read the last non-padding token, so they must know the pad id.
        model.config.pad_token_id = tokenizer.pad_token_id
        if cfg.quantize_4bit:
            model = prepare_model_for_kbit_training(
                model, use_gradient_checkpointing=cfg.gradient_checkpointing
            )
        elif cfg.gradient_checkpointing:
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()
        lora = LoraConfig(
            task_type=TaskType.SEQ_CLS,  # keeps the new "score" head trainable
            r=cfg.lora.r,
            lora_alpha=cfg.lora.alpha,
            lora_dropout=cfg.lora.dropout,
            target_modules=list(cfg.lora.target_modules),
        )
        model = get_peft_model(model, lora)
        if not cfg.quantize_4bit:
            model.to(self.device)
        self.model, self.tokenizer = model, tokenizer
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        self.stats.update({"trainable_params": float(trainable), "total_params": float(total)})

    def _encode(self, texts: Sequence[str]) -> dict[str, torch.Tensor]:
        assert self.tokenizer is not None
        batch = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=self.cfg.max_length,
            return_tensors="pt",
        )
        return {k: v.to(self.device) for k, v in batch.items()}

    # ------------------------------------------------------------------ protocol
    def fit(self, texts: Sequence[str], labels: Sequence[int]) -> Self:
        cfg = self.cfg
        rng = random.Random(self.seed)
        torch.manual_seed(self.seed)
        texts, labels = list(texts), list(labels)
        if cfg.max_train_samples is not None and len(texts) > cfg.max_train_samples:
            keep = sorted(rng.sample(range(len(texts)), cfg.max_train_samples))
            texts, labels = [texts[i] for i in keep], [labels[i] for i in keep]
        if self.model is None:
            self._load()
        model = self.model

        steps_per_epoch = math.ceil(len(texts) / (cfg.batch_size * cfg.grad_accum_steps))
        total_steps = max(1, math.ceil(steps_per_epoch * cfg.epochs))
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            trainable, lr=cfg.learning_rate, weight_decay=cfg.weight_decay
        )
        scheduler = get_cosine_schedule_with_warmup(
            optimizer, int(cfg.warmup_ratio * total_steps), total_steps
        )
        if _has_cuda():
            torch.cuda.reset_peak_memory_stats()

        best_f1, best_state, evals_without_gain = -1.0, None, 0
        step, micro, running_loss, start = 0, 0, 0.0, time.perf_counter()
        order = list(range(len(texts)))
        model.train()
        while step < total_steps:
            rng.shuffle(order)
            for begin in range(0, len(order), cfg.batch_size):
                idx = order[begin : begin + cfg.batch_size]
                batch_texts = [
                    neutralize(texts[i]) if rng.random() < cfg.style_augment_prob else texts[i]
                    for i in idx
                ]
                inputs = self._encode(batch_texts)
                target = torch.tensor([labels[i] for i in idx], device=self.device)
                with torch.autocast(self.device.type, dtype=self.dtype, enabled=self._autocast):
                    loss = model(**inputs, labels=target).loss / cfg.grad_accum_steps
                loss.backward()
                running_loss += loss.item()
                micro += 1
                if micro % cfg.grad_accum_steps:
                    continue
                torch.nn.utils.clip_grad_norm_(trainable, cfg.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % 50 == 0 or step == 1:
                    self._log(
                        {
                            "train_loss": running_loss / max(micro, 1),
                            "lr": scheduler.get_last_lr()[0],
                        },
                        step,
                    )
                    running_loss, micro = 0.0, 0
                if self.validation and (step % cfg.eval_every_steps == 0 or step == total_steps):
                    val = self._validate()
                    self._log({f"val_{k}": v for k, v in val.items()}, step)
                    model.train()
                    if val["macro_f1"] > best_f1:
                        best_f1, evals_without_gain = val["macro_f1"], 0
                        best_state = {
                            k: v.detach().to("cpu", copy=True)
                            for k, v in get_peft_model_state_dict(model).items()
                        }
                    else:
                        evals_without_gain += 1
                    if evals_without_gain >= cfg.early_stopping_patience:
                        total_steps = step  # early stop
                if step >= total_steps:
                    break

        if best_state is not None:
            set_peft_model_state_dict(model, best_state)
        self.stats.update(
            {
                "train_steps": float(step),
                "train_minutes": (time.perf_counter() - start) / 60,
                "best_val_macro_f1": best_f1,
                "train_samples": float(len(texts)),
            }
        )
        if _has_cuda():
            self.stats["peak_gpu_memory_gb"] = torch.cuda.max_memory_allocated() / 2**30
        self._log({k: v for k, v in self.stats.items() if k != "total_params"}, step)
        return self

    @property
    def _autocast(self) -> bool:
        return bool(self.device.type == "cuda")

    def predict_logits(self, texts: Sequence[str]) -> FloatArray:
        """Log-odds of fake per text (uncalibrated; temperature scaling divides these)."""
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("call fit() or load_adapter() first")
        return score_logits(
            self.model,
            self.tokenizer,
            texts,
            max_length=self.cfg.max_length,
            batch_size=self.cfg.eval_batch_size,
            device=self.device,
            dtype=self.dtype,
        )

    def predict_proba(self, texts: Sequence[str]) -> FloatArray:
        return sigmoid(self.predict_logits(texts))

    def params(self) -> dict[str, Any]:
        cfg = self.cfg.model_dump(mode="json")
        return {**cfg, **{k: v for k, v in self.stats.items() if k.endswith("params")}}

    # ------------------------------------------------------------------ helpers
    def _validate(self) -> dict[str, float]:
        assert self.validation is not None
        texts, labels = self.validation
        y = np.asarray(labels, dtype=np.int64)
        m = classification_metrics(y, self.predict_proba(texts))
        return {"macro_f1": m["macro_f1"], "accuracy": m["accuracy"], "pr_auc": m["pr_auc"]}

    @staticmethod
    def _log(metrics: dict[str, float], step: int) -> None:
        if mlflow.active_run() is not None:
            mlflow.log_metrics(metrics, step=step)

    def save_adapter(self, path: Path) -> Path:
        """Save the LoRA adapter, classification head and tokenizer (not the base weights)."""
        assert self.model is not None and self.tokenizer is not None
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        return path

    def load_adapter(self, path: Path) -> Self:
        """Load a saved adapter on top of the (quantized) base model for inference."""
        cfg = self.cfg
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        base = AutoModelForSequenceClassification.from_pretrained(
            cfg.base_model, **self._base_model_kwargs()
        )
        base.config.pad_token_id = self.tokenizer.pad_token_id
        self.model = PeftModel.from_pretrained(base, path)
        if not cfg.quantize_4bit:
            self.model.to(self.device)
        return self
