"""Small shared helpers: reproducible seeding and locating the project root."""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and (if installed) PyTorch so runs are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
    except ImportError:  # CI and serving images may not install torch
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def find_project_root(start: Path | None = None) -> Path:
    """Walk up from ``start`` (default: the current directory) to the folder with pyproject.toml.

    Works from the repo root, from ``notebooks/``, or from any subfolder.
    """
    here = (start or Path.cwd()).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    raise FileNotFoundError(f"No pyproject.toml found in {here} or any parent directory")
