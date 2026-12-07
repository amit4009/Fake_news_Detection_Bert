"""Title normalization, date parsing and deduplication."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass

import pandas as pd

_WS = re.compile(r"\s+")
_NON_WORD = re.compile(r"[^\w\s]")


def clean_title(text: object) -> str:
    """Unicode-normalize (NFKC) and collapse whitespace. Keeps case and punctuation."""
    return _WS.sub(" ", unicodedata.normalize("NFKC", str(text))).strip()


def norm_key(text: str) -> str:
    """Duplicate-detection key: lowercase, punctuation removed, whitespace collapsed."""
    return _WS.sub(" ", _NON_WORD.sub("", text.lower())).strip()


def parse_dates(dates: pd.Series) -> pd.Series:
    """Parse the dataset's mixed date formats; unparseable values (e.g. URLs) become NaT."""
    return pd.to_datetime(dates.astype(str).str.strip(), errors="coerce", format="mixed")


@dataclass(frozen=True)
class DedupeStats:
    rows_before: int
    empty_titles: int
    exact_duplicates: int
    conflicting_keys: int
    rows_removed: int
    rows_after: int

    def as_dict(self) -> dict[str, int]:
        return asdict(self)


def clean_and_dedupe(df: pd.DataFrame) -> tuple[pd.DataFrame, DedupeStats]:
    """Clean titles, drop empty ones, and keep one row per normalized title.

    Titles whose key appears with both labels are dropped entirely, since their label is
    ambiguous. Among duplicates, the earliest-dated row is kept, so a temporal split never
    places a later copy of a story in training.
    """
    rows_before = len(df)
    out = df.copy()
    out["title"] = out["title"].map(clean_title)
    empty = out["title"].str.len() == 0
    out = out[~empty]
    out["key"] = out["title"].map(norm_key)
    out["date"] = parse_dates(out["date"]) if "date" in out else pd.NaT

    exact_duplicates = int(out["title"].duplicated().sum())
    labels_per_key = out.groupby("key")["label"].nunique()
    conflicting = labels_per_key[labels_per_key > 1].index
    out = out[~out["key"].isin(conflicting)]
    out = (
        out.sort_values(["date", "key"], na_position="last", kind="stable")
        .drop_duplicates("key", keep="first")
        .reset_index(drop=True)
    )
    stats = DedupeStats(
        rows_before=rows_before,
        empty_titles=int(empty.sum()),
        exact_duplicates=exact_duplicates,
        conflicting_keys=len(conflicting),
        rows_removed=rows_before - len(out),
        rows_after=len(out),
    )
    return out, stats
