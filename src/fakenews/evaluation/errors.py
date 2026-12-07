"""Error analysis: the predictions a model was most sure about and still got wrong."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fakenews.evaluation.protocol import FloatArray


def confident_errors(
    df: pd.DataFrame, p_fake: FloatArray, k: int = 50, threshold: float = 0.5
) -> pd.DataFrame:
    """Top-k wrong predictions by confidence in the (wrong) predicted class."""
    pred = (p_fake >= threshold).astype(int)
    confidence = np.where(pred == 1, p_fake, 1 - p_fake)
    out = pd.DataFrame(
        {
            "title": df["title"].to_numpy(),
            "label": df["label"].to_numpy(),
            "predicted": pred,
            "p_fake": p_fake.round(4),
            "confidence": confidence.round(4),
        }
    )
    wrong = out[out["label"] != out["predicted"]]
    return wrong.sort_values("confidence", ascending=False).head(k).reset_index(drop=True)
