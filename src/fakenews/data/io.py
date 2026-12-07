"""Reading the raw ISOT dataset and verifying it is the expected version."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from fakenews.config import DataConfig

KAGGLE_URL = "https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset"
LABEL_TRUE, LABEL_FAKE = 0, 1


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def verify_raw_files(raw_dir: Path, cfg: DataConfig) -> dict[str, str]:
    """Check the raw CSVs exist and match the expected SHA-256 hashes. Returns the actual hashes."""
    hashes: dict[str, str] = {}
    for name in (cfg.true_file, cfg.fake_file):
        path = raw_dir / name
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} not found. Download True.csv and Fake.csv from {KAGGLE_URL} "
                f"into {raw_dir}."
            )
        hashes[name] = sha256_file(path)
        expected = cfg.expected_sha256.get(name)
        if expected is not None and hashes[name] != expected:
            raise ValueError(
                f"{name} has SHA-256 {hashes[name]}, expected {expected}. "
                "The raw data changed; update data.expected_sha256 only if this is intended."
            )
    return hashes


def load_isot(raw_dir: Path, cfg: DataConfig) -> pd.DataFrame:
    """Load True.csv and Fake.csv into one frame with a numeric label (0 = true, 1 = fake)."""
    frames = []
    for name, label in ((cfg.true_file, LABEL_TRUE), (cfg.fake_file, LABEL_FAKE)):
        frame = pd.read_csv(raw_dir / name)
        frame["label"] = label
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)
