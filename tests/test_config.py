from pathlib import Path

import pytest
from pydantic import ValidationError

from fakenews.config import ProjectConfig, load_config
from fakenews.utils import find_project_root

ROOT = find_project_root(Path(__file__).parent)


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_base_config_loads() -> None:
    cfg = load_config(ROOT / "configs" / "base.yaml")
    assert cfg.seed == 42
    assert cfg.data.text_column == "title"
    assert cfg.data.val_size == pytest.approx(0.15)


def test_empty_file_gives_defaults(tmp_path: Path) -> None:
    assert load_config(write(tmp_path, "")) == ProjectConfig()


def test_unknown_key_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="test_szie"):
        load_config(write(tmp_path, "data:\n  test_szie: 0.2\n"))


@pytest.mark.parametrize("size", [0, -0.1, 0.5, 0.9])
def test_out_of_range_split_size_is_rejected(tmp_path: Path, size: float) -> None:
    with pytest.raises(ValidationError):
        load_config(write(tmp_path, f"data:\n  test_size: {size}\n"))


def test_splits_must_leave_half_for_training(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="at least half"):
        load_config(write(tmp_path, "data:\n  val_size: 0.3\n  test_size: 0.3\n"))


def test_non_mapping_yaml_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="mapping"):
        load_config(write(tmp_path, "- just\n- a list\n"))


def test_paths_resolve_against_root(tmp_path: Path) -> None:
    paths = ProjectConfig().paths.resolve(tmp_path)
    assert paths.raw_dir == tmp_path / "data" / "raw"
    assert paths.reports_dir.is_absolute()


def test_config_is_immutable() -> None:
    cfg = ProjectConfig()
    with pytest.raises(ValidationError):
        cfg.seed = 7  # type: ignore[misc]
