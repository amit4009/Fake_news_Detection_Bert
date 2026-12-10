import random
from pathlib import Path

import numpy as np
import pytest

from fakenews.utils import find_project_root, seed_everything


def draw() -> tuple[float, float]:
    return random.random(), float(np.random.rand())


def test_seed_everything_is_reproducible() -> None:
    seed_everything(123)
    first = draw()
    seed_everything(123)
    assert draw() == first


def test_different_seeds_differ() -> None:
    seed_everything(1)
    a = draw()
    seed_everything(2)
    assert draw() != a


def test_find_project_root_from_subfolder() -> None:
    root = find_project_root(Path(__file__).parent)
    assert (root / "pyproject.toml").is_file()
    assert find_project_root(root / "src" / "fakenews") == root


def test_find_project_root_fails_outside_project(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        find_project_root(tmp_path)
