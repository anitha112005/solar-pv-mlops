"""Regression metrics used consistently for validation and final testing."""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(actual, predicted) -> dict[str, float]:
    actual_values = np.asarray(actual, dtype=float)
    predicted_values = np.asarray(predicted, dtype=float)
    return {
        "rmse": float(np.sqrt(mean_squared_error(actual_values, predicted_values))),
        "mae": float(mean_absolute_error(actual_values, predicted_values)),
        "r2": float(r2_score(actual_values, predicted_values)),
    }