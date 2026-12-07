"""Generate the examination's reproducible synthetic solar PV datasets."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = ROOT / "data" / "raw"
FEATURE_COLUMNS = [
    "forecast_irradiance",
    "cloud_cover",
    "module_temperature",
    "soiling_index",
    "inverter_efficiency",
    "available_capacity",
    "shading_fraction",
    "rain_expected",
]
RANGES = {
    "forecast_irradiance": (100.0, 1100.0),
    "cloud_cover": (0.0, 100.0),
    "module_temperature": (20.0, 75.0),
    "soiling_index": (0.0, 25.0),
    "inverter_efficiency": (85.0, 99.0),
    "available_capacity": (100.0, 500.0),
    "shading_fraction": (0.0, 35.0),
    "rain_expected": (0.0, 1.0),
}
TARGET_COLUMN = "solar_output_kw"
DATASET_SPECS = {
    "v1": {"rows": 800, "seed": 42, "regime": "normal"},
    "v2": {"rows": 400, "seed": 43, "regime": "changed_conditions"},
}


def _draw_normalized_inputs(rows: int, rng: np.random.Generator, version: str) -> pd.DataFrame:
    normalized = rng.uniform(0.0, 1.0, size=(rows, len(FEATURE_COLUMNS)))
    draws = pd.DataFrame(normalized, columns=FEATURE_COLUMNS)

    if version == "v2":
        draws["forecast_irradiance"] = rng.uniform(0.0, 0.75, size=rows)
        draws["cloud_cover"] = rng.uniform(0.25, 1.0, size=rows)
        draws["shading_fraction"] = rng.uniform(0.25, 1.0, size=rows)

    draws["rain_expected"] = rng.binomial(1, 0.5, size=rows).astype(float)
    return draws


def generate_dataset(version: str, rows: int, seed: int) -> pd.DataFrame:
    """Return a dataset whose target follows the specified simulation equation."""
    if version not in DATASET_SPECS:
        raise ValueError(f"Unsupported dataset version: {version}")

    rng = np.random.default_rng(seed)
    normalized = _draw_normalized_inputs(rows, rng, version)
    measurements = pd.DataFrame(index=range(rows))
    for column in FEATURE_COLUMNS:
        low, high = RANGES[column]
        mapped = low + normalized[column] * (high - low)
        if column == "available_capacity":
            mapped = mapped.round().astype(int)
        else:
            mapped = mapped.round(2)
        measurements[column] = mapped

    # Recompute normalized values from the values actually persisted to CSV.
    values = {}
    for column in FEATURE_COLUMNS:
        low, high = RANGES[column]
        values[column] = (measurements[column].to_numpy() - low) / (high - low)

    a = values["forecast_irradiance"]
    b = values["cloud_cover"]
    c = values["module_temperature"]
    d = values["soiling_index"]
    e = values["inverter_efficiency"]
    f = values["available_capacity"]
    g = values["shading_fraction"]
    h = values["rain_expected"]
    mean_response = (
        (100 + 400 * f)
        * (1 + 0.9 * a)
        * (1 - 0.4 * b)
        * (1 - 0.2 * c)
        * (1 - 0.25 * d)
        * (0.85 + 0.14 * e)
        * (1 - 0.35 * g)
        * (1 - 0.08 * h)
    )
    noise = rng.normal(0.0, 9.0, size=rows)
    result = measurements.copy()
    result.insert(0, "record_id", [f"{version.upper()}-{index:04d}" for index in range(rows)])
    result[TARGET_COLUMN] = np.maximum(0.0, mean_response + noise).round(4)
    return result


def generate_all(output_dir: Path = RAW_DATA_DIR) -> dict[str, Path]:
    """Generate both datasets and a machine-readable dataset manifest."""
    output_dir.mkdir(parents=True, exist_ok=True)
    generated = {}
    manifest = {}
    for version, spec in DATASET_SPECS.items():
        frame = generate_dataset(version, spec["rows"], spec["seed"])
        path = output_dir / f"solar_pv_{version}.csv"
        frame.to_csv(path, index=False)
        generated[version] = path
        manifest[version] = {
            **spec,
            "path": str(path.relative_to(ROOT)),
            "rows": len(frame),
            "columns": list(frame.columns),
            "rain_probability": 0.50,
            "noise_distribution": "Normal(0, 9^2), independently sampled per row",
        }

    (output_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return generated


if __name__ == "__main__":
    for version, path in generate_all().items():
        print(f"Generated {version.upper()}: {path}")