"""Classification metrics and bootstrap confidence intervals.

The positive class is fake (label 1). Macro F1 is the primary metric because the temporal
test set is heavily imbalanced, where accuracy rewards always predicting "true".
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from fakenews.evaluation.protocol import FloatArray, IntArray


def confusion_counts(y_true: IntArray, y_pred: IntArray) -> tuple[int, int, int, int]:
    """(tn, fp, fn, tp) with fake as the positive class."""
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    return tn, fp, fn, tp


def _f1(tp: FloatArray, fp: FloatArray, fn: FloatArray) -> FloatArray:
    """F1 = 2TP / (2TP + FP + FN), defined as 0 when there are no positives at all."""
    denom = 2 * tp + fp + fn
    return np.divide(2 * tp, denom, out=np.zeros_like(denom, dtype=np.float64), where=denom > 0)


def macro_f1_from_counts(
    tn: FloatArray, fp: FloatArray, fn: FloatArray, tp: FloatArray
) -> FloatArray:
    """Mean of the F1 for fake (positive) and the F1 for true (negatives swapped in)."""
    return (_f1(tp, fp, fn) + _f1(tn, fn, fp)) / 2


def classification_metrics(
    y_true: IntArray, p_fake: FloatArray, threshold: float = 0.5
) -> dict[str, float]:
    """Point metrics for one test set."""
    y_pred = (p_fake >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_counts(y_true, y_pred)

    def f(count: int) -> FloatArray:
        """One-element array, so the vectorized F1 helpers serve point metrics too."""
        return np.array([count], dtype=np.float64)

    both_classes = len(np.unique(y_true)) == 2
    return {
        "n": float(len(y_true)),
        "fake_share": float(np.mean(y_true)),
        "accuracy": (tp + tn) / len(y_true),
        "macro_f1": float(macro_f1_from_counts(f(tn), f(fp), f(fn), f(tp))[0]),
        "f1_fake": float(_f1(f(tp), f(fp), f(fn))[0]),
        "f1_true": float(_f1(f(tn), f(fn), f(fp))[0]),
        "precision_fake": tp / (tp + fp) if tp + fp else 0.0,
        "recall_fake": tp / (tp + fn) if tp + fn else 0.0,
        "recall_true": tn / (tn + fp) if tn + fp else 0.0,
        # Threshold-free ranking metrics; undefined if only one class is present.
        "roc_auc": float(roc_auc_score(y_true, p_fake)) if both_classes else float("nan"),
        "pr_auc": float(average_precision_score(y_true, p_fake)) if both_classes else float("nan"),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
        "tp": float(tp),
    }


def bootstrap_ci(
    y_true: IntArray,
    y_pred: IntArray,
    n_samples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, tuple[float, float]]:
    """Percentile bootstrap CIs for accuracy and macro F1, resampling test rows.

    Vectorized in chunks: each resample is a row of indices into a per-row outcome code
    (0=tn, 1=fp, 2=fn, 3=tp), so memory stays small even for 20k-row test sets.
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    outcome = (2 * y_true + y_pred).astype(np.int8)  # 0=tn, 1=fp, 2=fn, 3=tp
    counts = np.empty((n_samples, 4), dtype=np.float64)
    chunk = max(1, 2_000_000 // max(n, 1))
    for start in range(0, n_samples, chunk):
        stop = min(start + chunk, n_samples)
        sample = outcome[rng.integers(0, n, size=(stop - start, n))]
        counts[start:stop] = np.stack([(sample == k).sum(axis=1) for k in range(4)], axis=1)
    tn, fp, fn, tp = counts.T
    alpha = (1 - confidence) / 2

    def interval(values: FloatArray) -> tuple[float, float]:
        low, high = np.quantile(values, [alpha, 1 - alpha])
        return float(low), float(high)

    return {
        "accuracy": interval((tp + tn) / n),
        "macro_f1": interval(macro_f1_from_counts(tn, fp, fn, tp)),
    }
