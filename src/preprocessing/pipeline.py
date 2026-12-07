"""Reusable preprocessing pipeline fitted only on its training partition."""

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def make_preprocessor() -> Pipeline:
    """Create a fresh scaler; callers fit it using training rows only."""
    return Pipeline([("scale", StandardScaler())])