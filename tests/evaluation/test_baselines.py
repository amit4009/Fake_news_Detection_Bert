import numpy as np
import pytest

from fakenews.baselines.models import (
    BASELINES,
    MajorityClassifier,
    RegexCapsClassifier,
    TfidfLogReg,
)
from fakenews.evaluation.protocol import Classifier

TRAIN = [f"calm budget report number {i}" for i in range(20)] + [
    f"SHOCKING scandal exposed {i}" for i in range(20)
]
LABELS = [0] * 20 + [1] * 20


@pytest.mark.parametrize("name", sorted(BASELINES))
def test_every_baseline_implements_the_protocol(name: str) -> None:
    clf = BASELINES[name](0)
    assert isinstance(clf, Classifier)
    assert clf.name == name
    p = clf.fit(TRAIN, LABELS).predict_proba(["a new title", "ANOTHER one"])
    assert p.shape == (2,)
    assert np.all((p >= 0) & (p <= 1))
    assert isinstance(clf.params(), dict)


def test_majority_predicts_training_majority() -> None:
    clf = MajorityClassifier().fit(["a", "b", "c"], [1, 1, 0])
    assert clf.predict_proba(["x", "y"]).tolist() == [1.0, 1.0]
    assert clf.params() == {"predicts": "fake"}


def test_regex_flags_all_caps_words() -> None:
    p = RegexCapsClassifier().predict_proba(["Trump SLAMS media", "Senate votes on budget"])
    assert p.tolist() == [1.0, 0.0]


def test_regex_false_positive_on_acronyms() -> None:
    """Known limitation: 4+ letter acronyms look like shouting. Short ones (U.S., EU) don't."""
    p = RegexCapsClassifier().predict_proba(["NATO leaders meet", "EU and U.S. agree"])
    assert p.tolist() == [1.0, 0.0]


def test_tfidf_learns_separable_data() -> None:
    clf = TfidfLogReg("t", lowercase=True, min_df=1).fit(TRAIN, LABELS)
    p = clf.predict_proba(["calm budget report", "shocking scandal exposed"])
    assert p[0] < 0.5 < p[1]
    assert clf.params()["vocabulary_size"] > 0
