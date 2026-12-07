"""Leakage-safe feature definitions shared by training and inference."""

from __future__ import annotations

import pandas as pd

from src.data_generation.generate_datasets import FEATURE_COLUMNS


DERIVED_FEATURES = [
    "effective_irradiance",
    "thermal_stress",
    "weather_obstruction",
    "capacity_irradiance",
    "inverter_adjusted_capacity",
    "soiling_shading_interaction",
]
FEATURE_SETS = {
    "base": FEATURE_COLUMNS,
    "physical_effects": FEATURE_COLUMNS
    + ["effective_irradiance", "thermal_stress", "weather_obstruction"],
    "full_engineered": FEATURE_COLUMNS + DERIVED_FEATURES,
}
FEATURE_DESCRIPTIONS = {
    "effective_irradiance": "Irradiance after cloud and shade attenuation.",
    "thermal_stress": "Module temperature above a 25 C reference point.",
    "weather_obstruction": "Combined cloud-cover and shading obstruction.",
    "capacity_irradiance": "Available capacity scaled by forecast irradiance.",
    "inverter_adjusted_capacity": "Capacity weighted by inverter efficiency.",
    "soiling_shading_interaction": "Joint soiling and shading loss indicator.",
}


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return input features and deterministic derivatives; exclude IDs and target."""
    missing = sorted(set(FEATURE_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required input features: {', '.join(missing)}")

    features = frame[FEATURE_COLUMNS].copy()
    features["available_capacity"] = features["available_capacity"].round().astype("int64")
    features["rain_expected"] = features["rain_expected"].astype(float)
    cloud_fraction = features["cloud_cover"] / 100.0
    shade_fraction = features["shading_fraction"] / 100.0
    features["effective_irradiance"] = (
        features["forecast_irradiance"] * (1.0 - cloud_fraction) * (1.0 - shade_fraction)
    )
    features["thermal_stress"] = (features["module_temperature"] - 25.0).clip(lower=0.0)
    features["weather_obstruction"] = cloud_fraction * shade_fraction
    features["capacity_irradiance"] = (
        features["available_capacity"] * features["forecast_irradiance"] / 1100.0
    )
    features["inverter_adjusted_capacity"] = (
        features["available_capacity"] * features["inverter_efficiency"] / 100.0
    )
    features["soiling_shading_interaction"] = (
        features["soiling_index"] * features["shading_fraction"] / 100.0
    )
    return features


def select_feature_set(features: pd.DataFrame, name: str) -> pd.DataFrame:
    """Select a named candidate set, rejecting any identifier/target leakage."""
    if name not in FEATURE_SETS:
        raise ValueError(f"Unknown feature set {name!r}; choose from {sorted(FEATURE_SETS)}")
    selected = FEATURE_SETS[name]
    return features.loc[:, selected].copy()