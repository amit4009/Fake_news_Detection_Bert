"""Style cues that separate true from fake titles in this dataset, and how to remove them.

These cues (capitals, [Video] tags, curly quotes) say nothing about whether a story is true.
The style-neutralized test set removes them so we can measure how much a model relies on them.
"""

from __future__ import annotations

import re

import pandas as pd

CAPS = re.compile(r"\b[A-Z]{4,}\b")
TAG = re.compile(r"[\[(](?:video|videos|tweet|tweets|image|images|details)[\])]", re.IGNORECASE)
LEAD = re.compile(r"^(?:WATCH|BREAKING)\b", re.IGNORECASE)
_LEAD_STRIP = re.compile(r"^(?:WATCH|BREAKING)\s*:?\s*", re.IGNORECASE)
_WS = re.compile(r"\s+")
ASCII_PUNCT = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2026": "...",
    }
)


def neutralize(title: str) -> str:
    """Remove style cues: tags, leading WATCH/BREAKING, curly quotes and dashes, capitals."""
    title = TAG.sub("", title.translate(ASCII_PUNCT))
    title = _LEAD_STRIP.sub("", title)
    return _WS.sub(" ", title).strip().lower()


def probe_rates(df: pd.DataFrame) -> pd.DataFrame:
    """Percentage of true and fake titles showing each style cue."""
    titles = df["title"]
    probes = pd.DataFrame(
        {
            "ALL-CAPS word (4+ letters)": titles.str.contains(CAPS),
            "Starts with WATCH or BREAKING": titles.str.contains(LEAD),
            "[Video]-style tag": titles.str.contains(TAG),
            "Non-ASCII character": titles.map(lambda t: any(ord(c) > 127 for c in t)),
        }
    )
    rates = probes.groupby(df["label"]).mean().T * 100
    return rates.rename(columns={0: "true %", 1: "fake %"}).round(1)
