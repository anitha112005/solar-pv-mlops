"""Generate numerical solar power predictions from an input CSV."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.inference.predictor import load_model_bundle, predict_rows
from src.inference.validation import validate_feature_frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="CSV containing the eight solar PV input features.")
    parser.add_argument("--output", required=True, help="Destination CSV for record_id and prediction.")
    arguments = parser.parse_args()

    source_path = Path(arguments.input)
    if not source_path.is_file():
        parser.error(f"Input CSV does not exist: {source_path}")
    source = pd.read_csv(source_path)
    validated = validate_feature_frame(source)
    model, metadata = load_model_bundle()
    predictions = predict_rows(model, metadata, validated)
    if "record_id" in source.columns:
        record_ids = source["record_id"].astype(str)
    else:
        record_ids = pd.Series([f"RECORD-{index:04d}" for index in range(1, len(source) + 1)])
    result = pd.DataFrame(
        {"record_id": record_ids, "prediction": predictions}
    )
    output_path = Path(arguments.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    print(f"Wrote {len(result)} predictions to {output_path}")


if __name__ == "__main__":
    main()