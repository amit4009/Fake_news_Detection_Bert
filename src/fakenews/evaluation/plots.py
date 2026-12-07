"""Figures logged with every evaluation run: confusion matrices and reliability diagrams."""

from __future__ import annotations

from collections.abc import Mapping

import matplotlib

matplotlib.use("Agg")  # no display needed; figures are saved to files

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from fakenews.evaluation.calibration import reliability_curve
from fakenews.evaluation.protocol import FloatArray, IntArray

Predictions = Mapping[str, tuple[IntArray, FloatArray]]  # test set -> (y_true, p_fake)


def confusion_grid(model: str, predictions: Predictions, threshold: float = 0.5) -> Figure:
    fig, axes = plt.subplots(1, len(predictions), figsize=(3.2 * len(predictions), 3.2))
    for ax, (name, (y, p)) in zip(np.atleast_1d(axes), predictions.items(), strict=True):
        pred = (p >= threshold).astype(int)
        matrix = np.array([[np.sum((y == t) & (pred == q)) for q in (0, 1)] for t in (0, 1)])
        ax.imshow(matrix, cmap="Blues")
        for (i, j), value in np.ndenumerate(matrix):
            color = "white" if value > matrix.max() / 2 else "black"
            ax.text(j, i, f"{value:,}", ha="center", va="center", color=color)
        ax.set_xticks([0, 1], ["true", "fake"])
        ax.set_yticks([0, 1], ["true", "fake"])
        ax.set_xlabel("predicted")
        ax.set_ylabel("actual")
        ax.set_title(name, fontsize=9)
    fig.suptitle(model)
    fig.tight_layout()
    return fig


def reliability_grid(model: str, predictions: Predictions, n_bins: int = 15) -> Figure:
    fig, axes = plt.subplots(1, len(predictions), figsize=(3.2 * len(predictions), 3.2))
    for ax, (name, (y, p)) in zip(np.atleast_1d(axes), predictions.items(), strict=True):
        curve = reliability_curve(y, p, n_bins)
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
        ax.plot(curve.mean_predicted, curve.observed_rate, marker="o", color="#4C72B0")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("predicted P(fake)")
        ax.set_ylabel("observed fake rate")
        ax.set_title(name, fontsize=9)
    fig.suptitle(f"{model}: calibration (diagonal = perfect)")
    fig.tight_layout()
    return fig
