"""The serving image has no training stack, so the serving import path must not need it."""

import subprocess
import sys

import pytest

TRAINING_ONLY = ("peft", "bitsandbytes", "mlflow", "sklearn", "matplotlib", "datasets")


def imported_after(statement: str) -> set[str]:
    code = f"import sys; {statement}; print(' '.join(sys.modules))"
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout
    return {name.split(".")[0] for name in out.split()}


def test_api_import_needs_no_training_stack() -> None:
    loaded = imported_after("import fakenews.api.app")
    assert loaded.isdisjoint(TRAINING_ONLY), loaded & set(TRAINING_ONLY)
    assert "torch" not in loaded  # torch loads only when the real model does


def test_merged_loader_needs_no_training_stack() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    loaded = imported_after("from fakenews.inference.loading import load_predictor")
    assert loaded.isdisjoint(TRAINING_ONLY), loaded & set(TRAINING_ONLY)
