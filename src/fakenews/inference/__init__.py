"""Serving-side prediction. Import ``fakenews.inference.loading`` (needs torch) to load models."""

from fakenews.inference.metadata import ModelMetadata
from fakenews.inference.predictor import InvalidInputError, Prediction, Predictor, Scorer

__all__ = ["InvalidInputError", "ModelMetadata", "Prediction", "Predictor", "Scorer"]
