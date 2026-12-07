"""Baseline classifiers: the bar every fine-tuned model must clear.

- majority: always predicts the training majority class (the floor)
- regex_caps: "fake if the title has an ALL-CAPS word" (how easy the dataset is)
- tfidf_word_cased / tfidf_word_uncased: word 1-2 grams + logistic regression
- tfidf_char: character 2-5 grams + logistic regression (sees punctuation, e.g. curly quotes)
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Literal, Self

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from fakenews.data.shortcuts import CAPS
from fakenews.evaluation.protocol import Classifier, FloatArray


class MajorityClassifier:
    name = "majority"

    def __init__(self) -> None:
        self.p_fake = 0.0

    def fit(self, texts: Sequence[str], labels: Sequence[int]) -> Self:
        self.p_fake = float(np.mean(labels) >= 0.5)
        return self

    def predict_proba(self, texts: Sequence[str]) -> FloatArray:
        return np.full(len(texts), self.p_fake, dtype=np.float64)

    def params(self) -> dict[str, Any]:
        return {"predicts": "fake" if self.p_fake else "true"}


class RegexCapsClassifier:
    """No learning at all: fake if the title contains a word of 4+ capital letters."""

    name = "regex_caps"

    def fit(self, texts: Sequence[str], labels: Sequence[int]) -> Self:
        return self

    def predict_proba(self, texts: Sequence[str]) -> FloatArray:
        return np.array([float(bool(CAPS.search(t))) for t in texts], dtype=np.float64)

    def params(self) -> dict[str, Any]:
        return {"pattern": CAPS.pattern}


class TfidfLogReg:
    """TF-IDF features + logistic regression."""

    def __init__(
        self,
        name: str,
        analyzer: Literal["word", "char_wb"] = "word",
        ngram_range: tuple[int, int] = (1, 2),
        lowercase: bool = True,
        min_df: int = 2,
        c: float = 4.0,
        seed: int = 42,
    ) -> None:
        self.name = name
        self.analyzer = analyzer
        self.ngram_range = ngram_range
        self.lowercase = lowercase
        self.min_df = min_df
        self.c = c
        self.seed = seed
        self.vectorizer = TfidfVectorizer(
            analyzer=analyzer,
            ngram_range=ngram_range,
            lowercase=lowercase,
            min_df=min_df,
            sublinear_tf=True,
        )
        self.model = LogisticRegression(C=c, max_iter=2000, random_state=seed)

    def fit(self, texts: Sequence[str], labels: Sequence[int]) -> Self:
        self.model.fit(self.vectorizer.fit_transform(texts), np.asarray(labels))
        return self

    def predict_proba(self, texts: Sequence[str]) -> FloatArray:
        proba = self.model.predict_proba(self.vectorizer.transform(texts))[:, 1]
        return np.asarray(proba, dtype=np.float64)

    def params(self) -> dict[str, Any]:
        return {
            "analyzer": self.analyzer,
            "ngram_range": list(self.ngram_range),
            "lowercase": self.lowercase,
            "min_df": self.min_df,
            "C": self.c,
            "vocabulary_size": len(getattr(self.vectorizer, "vocabulary_", {})),
        }


BASELINES: dict[str, Callable[[int], Classifier]] = {
    "majority": lambda seed: MajorityClassifier(),
    "regex_caps": lambda seed: RegexCapsClassifier(),
    "tfidf_word_cased": lambda seed: TfidfLogReg("tfidf_word_cased", lowercase=False, seed=seed),
    "tfidf_word_uncased": lambda seed: TfidfLogReg("tfidf_word_uncased", seed=seed),
    "tfidf_char": lambda seed: TfidfLogReg(
        "tfidf_char", analyzer="char_wb", ngram_range=(2, 5), min_df=3, seed=seed
    ),
}
