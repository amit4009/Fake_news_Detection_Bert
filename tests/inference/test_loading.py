"""Loading a released model end to end on a tiny Qwen2 (CPU, no 4-bit). Skipped without torch."""

from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("peft")

import numpy as np

from fakenews.config import LoraSettings, QLoRAConfig
from fakenews.inference.loading import load_predictor
from fakenews.inference.metadata import ModelMetadata
from fakenews.training.qlora import QLoRAClassifier

TEXTS = [f"calm budget report {i}" for i in range(16)] + [
    f"SHOCKING scandal EXPOSED {i}" for i in range(16)
]
LABELS = [0] * 16 + [1] * 16


@pytest.fixture(scope="module")
def release(tiny_model_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> tuple:
    cfg = QLoRAConfig(
        base_model=str(tiny_model_dir),
        quantize_4bit=False,
        gradient_checkpointing=False,
        batch_size=8,
        epochs=2,
        learning_rate=5e-3,
        max_length=16,
        lora=LoraSettings(r=4, alpha=8),
    )
    clf = QLoRAClassifier(cfg, seed=0).fit(TEXTS, LABELS)
    path = clf.save_adapter(tmp_path_factory.mktemp("release"))
    ModelMetadata(
        model_name="m",
        model_version="1",
        base_model=str(tiny_model_dir),
        quantize_4bit=False,
        max_length=16,
        temperature=2.0,
        data_version="abc",
        split_strategy="random",
        created_at="2026-12-07T00:00:00+00:00",
    ).write(path)
    return clf, path


def test_predictor_matches_classifier_with_temperature(release: tuple) -> None:
    clf, path = release
    predictor = load_predictor(path)  # same device and dtype as the classifier
    np.testing.assert_allclose(predictor.scorer.logits(TEXTS), clf.predict_logits(TEXTS), atol=1e-5)
    expected = 1 / (1 + np.exp(-clf.predict_logits(TEXTS) / 2.0))
    np.testing.assert_allclose([p.p_fake for p in predictor.predict(TEXTS)], expected, atol=1e-5)


def test_logits_and_proba_agree(release: tuple) -> None:
    clf, _ = release
    p = clf.predict_proba(TEXTS)
    np.testing.assert_allclose(p, 1 / (1 + np.exp(-clf.predict_logits(TEXTS))))


def test_truncation_flag_uses_tokenizer(release: tuple) -> None:
    _, path = release
    predictor = load_predictor(path, device="cpu")
    short, long = predictor.predict(["short title", " ".join(["headline"] * 40)])
    assert not short.truncated and long.truncated


def test_merged_model_matches_adapter(release: tuple, tmp_path: Path) -> None:
    import importlib.util
    import sys

    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(
        "merge_adapter", root / "scripts/merge_adapter.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["merge_adapter"] = module
    spec.loader.exec_module(module)

    _, path = release
    meta = module.merge(path, tmp_path / "merged")
    assert meta.format == "merged" and meta.merged_from_nf4 is False
    merged = load_predictor(tmp_path / "merged", device="cpu")
    adapter = load_predictor(path, device="cpu")
    # Merged weights are saved in bf16, so allow bf16-sized differences.
    np.testing.assert_allclose(merged.p_fake(TEXTS), adapter.p_fake(TEXTS), atol=0.02)


def test_adapter_4bit_refuses_cpu(release: tuple, tmp_path: Path) -> None:
    _, path = release
    meta = ModelMetadata.read(path).model_copy(update={"quantize_4bit": True})
    meta.write(path)
    try:
        with pytest.raises(RuntimeError, match="GPU"):
            load_predictor(path, device="cpu")
    finally:
        meta.model_copy(update={"quantize_4bit": False}).write(path)
