"""Drift checks: compare a window of recent predictions with a reference window.

Both windows are prediction-log frames (``store.read_predictions``): text features, ``p_fake``
and ``label`` always; ``text`` when raw text logging was on; ``true_label`` where feedback exists.

Checks, each with a threshold from ``MonitoringConfig``:

* **PSI** (population stability index) of title length, word count, uppercase share and P(fake).
  Bins are reference deciles, so PSI measures how far the current histogram moved.
* **Predicted fake share**: absolute change in the share of "fake" predictions.
* **Out-of-vocabulary rate** (needs text): share of current words never seen in the reference,
  minus the same rate for held-out reference titles, so normal vocabulary churn cancels out.
* **Domain classifier AUC** (needs text): a TF-IDF + logistic regression model is trained, with
  cross-validation, to tell current titles from reference titles. 0.5 means it cannot; values
  near 1 mean the topics or wording changed. This is the "classifier two-sample test".

Live accuracy and macro F1 on the labelled subset are reported but not thresholded: feedback is
sparse and biased towards predictions users disagreed with.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from fakenews.config import MonitoringConfig
from fakenews.monitoring.features import FEATURE_COLUMNS, tokenize

EPS = 1e-4  # floor for empty bins, so log(0) never happens
MAX_DOMAIN_SAMPLES = 5000  # per window, for the domain classifier


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population stability index, with bin edges at the reference quantiles."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    inner = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1]))
    edges = np.concatenate([[-np.inf], inner, [np.inf]])
    ref_share = np.histogram(reference, edges)[0] / len(reference)
    cur_share = np.histogram(current, edges)[0] / len(current)
    ref_share = np.clip(ref_share, EPS, None)
    cur_share = np.clip(cur_share, EPS, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def oov_rate(vocabulary: set[str], texts: pd.Series) -> float:
    """Share of word tokens in ``texts`` that are not in ``vocabulary``."""
    tokens = [t for text in texts for t in tokenize(text)]
    if not tokens:
        return 0.0
    return sum(t not in vocabulary for t in tokens) / len(tokens)


def oov_delta(reference: pd.Series, current: pd.Series, seed: int) -> tuple[float, float, float]:
    """(current OOV, held-out reference OOV, difference), against half the reference vocab."""
    shuffled = reference.sample(frac=1.0, random_state=seed)
    half = len(shuffled) // 2
    vocabulary = {t for text in shuffled.iloc[:half] for t in tokenize(text)}
    base = oov_rate(vocabulary, shuffled.iloc[half:])
    cur = oov_rate(vocabulary, current)
    return cur, base, cur - base


def domain_auc(reference: pd.Series, current: pd.Series, folds: int, seed: int) -> float:
    """Cross-validated ROC-AUC of a classifier that separates current from reference titles."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline

    n = min(len(reference), len(current), MAX_DOMAIN_SAMPLES)  # balanced: AUC is not skewed
    texts = pd.concat(
        [reference.sample(n, random_state=seed), current.sample(n, random_state=seed)]
    ).tolist()
    y = np.r_[np.zeros(n, dtype=int), np.ones(n, dtype=int)]
    # Fitted inside each fold, so the vocabulary never sees the fold it is scored on.
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(max_iter=1000, C=1.0),
    )
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    probs = cross_val_predict(model, texts, y, cv=cv, method="predict_proba")[:, 1]
    return float(roc_auc_score(y, probs))


@dataclass(frozen=True)
class Check:
    name: str
    value: float
    threshold: float
    drifted: bool
    detail: str = ""


@dataclass
class DriftReport:
    n_reference: int
    n_current: int
    enough_data: bool
    checks: list[Check] = field(default_factory=list)
    reference_fake_share: float = float("nan")
    current_fake_share: float = float("nan")
    performance: dict[str, dict[str, float]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @property
    def drifted(self) -> bool:
        return self.enough_data and any(c.drifted for c in self.checks)

    @property
    def drifted_checks(self) -> list[str]:
        return [c.name for c in self.checks if c.drifted]

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        for key in ("reference_fake_share", "current_fake_share"):  # NaN is not valid JSON
            if np.isnan(out[key]):
                out[key] = None
        out["drifted"] = self.drifted
        out["drifted_checks"] = self.drifted_checks
        return out

    def to_markdown(self, title: str = "Drift report") -> str:
        verdict = (
            "not enough data for a verdict"
            if not self.enough_data
            else ("**DRIFT** in " + ", ".join(self.drifted_checks))
            if self.drifted
            else "no drift"
        )
        lines = [
            f"# {title}",
            "",
            f"Verdict: {verdict}.",
            "",
            f"Reference window: {self.n_reference} predictions. "
            f"Current window: {self.n_current} predictions.",
            "",
            "| Check | Value | Threshold | Drifted | Detail |",
            "|---|---|---|---|---|",
        ]
        for c in self.checks:
            mark = "yes" if c.drifted else "no"
            lines.append(f"| {c.name} | {c.value:.3f} | {c.threshold:.3f} | {mark} | {c.detail} |")
        if self.performance:
            lines += [
                "",
                "Accuracy on predictions with feedback labels (not thresholded):",
                "",
                "| Window | Labelled | Accuracy | Macro F1 |",
                "|---|---|---|---|",
            ]
            for window, perf in self.performance.items():
                lines.append(
                    f"| {window} | {int(perf['n_labelled'])} | {perf['accuracy']:.3f} "
                    f"| {perf['macro_f1']:.3f} |"
                )
        if self.notes:
            lines += ["", *[f"- {note}" for note in self.notes]]
        return "\n".join(lines) + "\n"


def _performance(window: pd.DataFrame) -> dict[str, float] | None:
    from fakenews.evaluation.metrics import confusion_counts, macro_f1_from_counts

    if "true_label" not in window:
        return None
    labelled = window.dropna(subset=["true_label"])
    if labelled.empty:
        return None
    y_true = np.asarray(labelled["true_label"] == "fake", dtype=np.int64)
    y_pred = np.asarray(labelled["label"] == "fake", dtype=np.int64)
    # The served label, not p_fake >= 0.5: the deployment's own threshold decided it.
    tn, fp, fn, tp = confusion_counts(y_true, y_pred)
    counts = [np.array([c], dtype=np.float64) for c in (tn, fp, fn, tp)]
    return {
        "n_labelled": float(len(labelled)),
        "accuracy": (tp + tn) / len(labelled),
        "macro_f1": float(macro_f1_from_counts(*counts)[0]),
    }


def _has_text(window: pd.DataFrame) -> bool:
    return "text" in window and bool(window["text"].notna().all()) and len(window) > 0


def compare(
    reference: pd.DataFrame, current: pd.DataFrame, config: MonitoringConfig, seed: int = 42
) -> DriftReport:
    """Run every drift check that the two windows have data for."""
    t = config.thresholds
    report = DriftReport(
        n_reference=len(reference),
        n_current=len(current),
        enough_data=min(len(reference), len(current)) >= config.min_window,
    )
    if not report.enough_data:
        report.notes.append(
            f"Each window needs at least {config.min_window} predictions; checks were skipped."
        )
        return report

    for column in (*FEATURE_COLUMNS, "p_fake"):
        value = psi(reference[column].to_numpy(), current[column].to_numpy(), config.psi_bins)
        detail = f"median {reference[column].median():.3g} -> {current[column].median():.3g}"
        report.checks.append(Check(f"psi_{column}", value, t.psi, value > t.psi, detail))

    report.reference_fake_share = float((reference["label"] == "fake").mean())
    report.current_fake_share = float((current["label"] == "fake").mean())
    delta = report.current_fake_share - report.reference_fake_share
    report.checks.append(
        Check(
            "fake_share_delta",
            abs(delta),
            t.fake_share_delta,
            abs(delta) > t.fake_share_delta,
            f"{report.reference_fake_share:.1%} -> {report.current_fake_share:.1%}",
        )
    )

    if _has_text(reference) and _has_text(current):
        cur, base, diff = oov_delta(reference["text"], current["text"], seed)
        report.checks.append(
            Check(
                "oov_rate_delta",
                diff,
                t.oov_rate_delta,
                diff > t.oov_rate_delta,
                f"{base:.1%} held-out reference -> {cur:.1%} current",
            )
        )
        auc = domain_auc(reference["text"], current["text"], config.domain_cv_folds, seed)
        report.checks.append(
            Check("domain_auc", auc, t.domain_auc, auc > t.domain_auc, "0.5 = indistinguishable")
        )
    else:
        report.notes.append(
            "Raw text was not logged in both windows, so vocabulary and domain-classifier "
            "checks were skipped (feature and score checks still ran)."
        )

    for name, window in (("reference", reference), ("current", current)):
        perf = _performance(window)
        if perf is not None:
            report.performance[name] = perf
    return report
