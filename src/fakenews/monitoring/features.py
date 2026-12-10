"""Text features logged with every prediction and compared by the drift report.

They are computed at prediction time, so drift on length and style can be measured even when
the deployment stores only a hash of the text. ``upper_share`` tracks the ALL-CAPS style cue
that the original ISOT model learned as a shortcut (Phase 0).
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from fakenews.data.clean import clean_title

_WORD = re.compile(r"\w+", re.UNICODE)

FEATURE_COLUMNS = ("n_chars", "n_words", "upper_share")


@dataclass(frozen=True)
class TextFeatures:
    n_chars: int
    n_words: int
    upper_share: float  # uppercase letters / all letters (0 if there are no letters)


def text_features(text: str) -> TextFeatures:
    cleaned = clean_title(text)
    letters = [c for c in cleaned if c.isalpha()]
    upper = sum(c.isupper() for c in letters)
    return TextFeatures(
        n_chars=len(cleaned),
        n_words=len(_WORD.findall(cleaned)),
        upper_share=upper / len(letters) if letters else 0.0,
    )


def text_hash(text: str) -> str:
    """SHA-256 of the cleaned text: joins repeats and feedback without storing the text."""
    return hashlib.sha256(clean_title(text).encode("utf-8")).hexdigest()


def tokenize(text: str) -> list[str]:
    """Lowercased word tokens, for vocabulary (out-of-vocabulary) drift."""
    return _WORD.findall(clean_title(text).lower())
