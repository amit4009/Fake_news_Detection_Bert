from pathlib import Path

import pytest
from pydantic import ValidationError

from fakenews.config import load_config, parse_overrides
from fakenews.utils import find_project_root

ROOT = find_project_root(Path(__file__).parent)


def test_parse_overrides_builds_nested_dict_with_yaml_values() -> None:
    assert parse_overrides(["qlora.epochs=1", "qlora.lora.r=8", "seed=7", "x.flag=true"]) == {
        "qlora": {"epochs": 1, "lora": {"r": 8}},
        "seed": 7,
        "x": {"flag": True},
    }


@pytest.mark.parametrize("bad", ["no_equals", "=value"])
def test_parse_overrides_rejects_malformed(bad: str) -> None:
    with pytest.raises(ValueError, match=r"section\.key=value"):
        parse_overrides([bad])


def test_qlora_config_extends_base() -> None:
    cfg = load_config(ROOT / "configs" / "qlora_qwen.yaml")
    assert cfg.qlora.base_model == "Qwen/Qwen2.5-1.5B"
    assert cfg.qlora.style_augment_prob == pytest.approx(0.5)
    # inherited from base.yaml
    assert cfg.data.expected_sha256["True.csv"].startswith("ba0844")


def test_small_config_extends_main_config() -> None:
    cfg = load_config(ROOT / "configs" / "qlora_qwen_small.yaml")
    assert cfg.qlora.base_model == "Qwen/Qwen2.5-0.5B"
    assert cfg.qlora.lora.r == 16  # from qlora_qwen.yaml


def test_overrides_win_and_are_validated() -> None:
    cfg = load_config(
        ROOT / "configs" / "qlora_qwen.yaml",
        ["qlora.split_strategy=temporal", "qlora.lora.r=8"],
    )
    assert cfg.qlora.split_strategy == "temporal" and cfg.qlora.lora.r == 8
    with pytest.raises(ValidationError):
        load_config(ROOT / "configs" / "qlora_qwen.yaml", ["qlora.split_strategy=weekly"])
    with pytest.raises(ValidationError):
        load_config(ROOT / "configs" / "qlora_qwen.yaml", ["qlora.learnig_rate=1"])  # typo


def test_extends_chain_in_tmp(tmp_path: Path) -> None:
    (tmp_path / "a.yaml").write_text("seed: 1\neval:\n  threshold: 0.4\n")
    (tmp_path / "b.yaml").write_text("extends: a.yaml\neval:\n  calibration_bins: 10\n")
    cfg = load_config(tmp_path / "b.yaml")
    assert cfg.seed == 1
    assert cfg.eval.threshold == pytest.approx(0.4)
    assert cfg.eval.calibration_bins == 10
