"""Create reusable engineered feature tables from both raw data versions."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data_generation.generate_datasets import ROOT, TARGET_COLUMN
from src.feature_engineering.features import DERIVED_FEATURES, FEATURE_SETS, engineer_features
from src.feature_store.store import LocalFeatureStore


def materialize_all() -> list[Path]:
    raw_dir = ROOT / "data" / "raw"
    store = LocalFeatureStore(ROOT / "data" / "processed")
    results = []
    tables = {}
    for version in ("v1", "v2"):
        frame = pd.read_csv(raw_dir / f"solar_pv_{version}.csv")
        engineered = engineer_features(frame)
        engineered.insert(0, "record_id", frame["record_id"])
        engineered[TARGET_COLUMN] = frame[TARGET_COLUMN]
        tables[version] = engineered
        results.append(store.materialize(f"engineered_{version}", engineered))

    pooled = pd.concat(
        [tables["v1"].assign(dataset_version="v1"), tables["v2"].assign(dataset_version="v2")],
        ignore_index=True,
    )
    results.append(store.materialize("engineered_pooled", pooled))
    store.write_definitions(
        {
            "derived_features": DERIVED_FEATURES,
            "descriptions": {
                "effective_irradiance": "Forecast irradiance attenuated by cloud and shading fractions.",
                "thermal_stress": "Module temperature above 25 C, clipped at zero.",
                "weather_obstruction": "Cloud-cover fraction multiplied by shading fraction.",
                "capacity_irradiance": "Available capacity multiplied by irradiance and scaled by 1100.",
                "inverter_adjusted_capacity": "Available capacity weighted by inverter efficiency.",
                "soiling_shading_interaction": "Soiling index multiplied by shading percentage and scaled by 100.",
            },
            "candidate_feature_sets": FEATURE_SETS,
            "target_excluded": True,
            "record_id_excluded_from_features": True,
        }
    )
    return results


if __name__ == "__main__":
    for path in materialize_all():
        print(f"Materialized {path}")