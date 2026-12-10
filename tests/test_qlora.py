"""QLoRAClassifier on a tiny randomly initialized Qwen2 model, on CPU, without 4-bit.

Runs locally where the training stack is installed; skipped in CI (no torch). Uses the cached
Qwen2.5 tokenizer and skips if it isn't available offline.
"""

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

import numpy as np  # noqa: E402

from fakenews.config import LoraSettings, QLoRAConfig  # noqa: E402
from fakenews.evaluation.protocol import Classifier  # noqa: E402
from fakenews.training.qlora import QLoRAClassifier  # noqa: E402


@pytest.fixture(scope="module")
def tiny_model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            "Qwen/Qwen2.5-1.5B", local_files_only=True
        )
    except OSError:
        pytest.skip("Qwen2.5 tokenizer not cached locally")
    config = transformers.Qwen2Config(
        vocab_size=len(tokenizer),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_labels=2,
        pad_token_id=tokenizer.pad_token_id,
    )
    torch.manual_seed(0)
    model = transformers.Qwen2ForSequenceClassification(config)
    path = tmp_path_factory.mktemp("tiny-qwen2")
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)
    return path


def tiny_config(path: Path, **overrides: object) -> QLoRAConfig:
    values: dict[str, object] = {
        "base_model": str(path),
        "quantize_4bit": False,
        "gradient_checkpointing": False,
        "batch_size": 8,
        "eval_batch_size": 16,
        "epochs": 3,
        "learning_rate": 5e-3,
        "eval_every_steps": 3,
        "max_length": 16,
        "lora": LoraSettings(r=4, alpha=8),
        **overrides,
    }
    return QLoRAConfig.model_validate(values)


TEXTS = [f"calm budget report {i}" for i in range(24)] + [
    f"SHOCKING scandal EXPOSED {i}" for i in range(24)
]
LABELS = [0] * 24 + [1] * 24


def test_fit_predict_save_and_reload(tiny_model_dir: Path, tmp_path: Path) -> None:
    clf = QLoRAClassifier(tiny_config(tiny_model_dir), validation=(TEXTS, LABELS), seed=0)
    assert isinstance(clf, Classifier)
    clf.fit(TEXTS, LABELS)

    p = clf.predict_proba(["calm budget report", "SHOCKING scandal EXPOSED"])
    assert p.shape == (2,) and np.all((p >= 0) & (p <= 1))
    assert p[0] < p[1]  # learned the (trivially separable) toy task
    assert clf.stats["trainable_params"] < clf.stats["total_params"]
    assert clf.stats["best_val_macro_f1"] > 0.5
    assert "lora" in clf.params() and clf.params()["quantize_4bit"] is False

    saved = clf.save_adapter(tmp_path / "adapter")
    assert (saved / "adapter_config.json").is_file()
    reloaded = QLoRAClassifier(tiny_config(tiny_model_dir)).load_adapter(saved)
    np.testing.assert_allclose(reloaded.predict_proba(TEXTS), clf.predict_proba(TEXTS), atol=1e-5)


def test_max_train_samples_and_predict_order(tiny_model_dir: Path) -> None:
    clf = QLoRAClassifier(
        tiny_config(tiny_model_dir, max_train_samples=16, epochs=1, style_augment_prob=1.0),
        seed=0,
    ).fit(TEXTS, LABELS)
    assert clf.stats["train_samples"] == 16
    texts = ["a", "a much much longer headline here", "mid length one"]
    p_all = clf.predict_proba(texts)
    p_one = np.array([clf.predict_proba([t])[0] for t in texts])
    # Length-sorted batching must return results in input order. On GPU (bf16) padding a title
    # inside a batch shifts its probability by ~1e-4, so compare with a bf16-sized tolerance.
    np.testing.assert_allclose(p_all, p_one, atol=1e-3)


def test_predict_before_fit_raises(tiny_model_dir: Path) -> None:
    with pytest.raises(RuntimeError, match="fit"):
        QLoRAClassifier(tiny_config(tiny_model_dir)).predict_proba(["x"])


def test_4bit_requires_gpu(tiny_model_dir: Path) -> None:
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        pytest.skip("GPU present")
    with pytest.raises(RuntimeError, match="CUDA"):
        QLoRAClassifier(tiny_config(tiny_model_dir, quantize_4bit=True)).fit(TEXTS, LABELS)
