"""Out-of-domain test sets from FakeNewsNet (PolitiFact and GossipCop headlines).

Used only for testing, never for training or model selection. They come from different
publishers and fact-checking sources than ISOT, so a model that learned ISOT's publisher
style rather than content will drop sharply here.

Citation: Shu, K., Mahudeswaran, D., Wang, S., Lee, D., Liu, H. (2018). FakeNewsNet: A Data
Repository with News Content, Social Context and Dynamic Information for Studying Fake News
on Social Media. arXiv:1809.01286.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

from fakenews.data.clean import clean_title, norm_key

BASE_URL = "https://raw.githubusercontent.com/KaiDMML/FakeNewsNet/master/dataset"
LABELS = {"real": 0, "fake": 1}


def download_fakenewsnet(target_dir: Path, sources: tuple[str, ...]) -> list[Path]:
    """Download the FakeNewsNet CSVs that are not already present."""
    target_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for source in sources:
        for kind in LABELS:
            path = target_dir / f"{source}_{kind}.csv"
            if not path.is_file():
                urllib.request.urlretrieve(f"{BASE_URL}/{path.name}", path)
            paths.append(path)
    return paths


def load_ood_source(target_dir: Path, source: str) -> pd.DataFrame:
    """One source's real and fake titles, cleaned and deduplicated, with label 0/1."""
    frames = []
    for kind, label in LABELS.items():
        frame = pd.read_csv(target_dir / f"{source}_{kind}.csv", usecols=["title"])
        frame["label"] = label
        frames.append(frame)
    df = pd.concat(frames, ignore_index=True).dropna(subset=["title"])
    df["title"] = df["title"].map(clean_title)
    df = df[df["title"].str.len() > 0]
    df["key"] = df["title"].map(norm_key)
    conflicting = df.groupby("key")["label"].nunique().loc[lambda s: s > 1].index
    df = df[~df["key"].isin(conflicting)].drop_duplicates("key").reset_index(drop=True)
    df["source"] = source
    return df


def remove_seen(ood: pd.DataFrame, seen_keys: set[str]) -> tuple[pd.DataFrame, int]:
    """Drop OOD titles that also appear in the ISOT data, so the test is truly unseen."""
    mask = ood["key"].isin(seen_keys)
    return ood[~mask].reset_index(drop=True), int(mask.sum())
