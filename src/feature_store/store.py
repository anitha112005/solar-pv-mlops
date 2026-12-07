"""A small local CSV feature store for reproducible offline features."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


class LocalFeatureStore:
    """Persist and retrieve named feature tables as versionable CSV files."""

    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def materialize(self, key: str, frame: pd.DataFrame) -> Path:
        if not key.replace("_", "").isalnum():
            raise ValueError("Feature-store keys may contain only letters, numbers, and underscores.")
        path = self.directory / f"{key}.csv"
        frame.to_csv(path, index=False)
        return path

    def read(self, key: str) -> pd.DataFrame:
        path = self.directory / f"{key}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"No materialized feature table found for {key!r}.")
        return pd.read_csv(path)

    def write_definitions(self, definitions: dict, filename: str = "feature_definitions.json") -> Path:
        path = self.directory / filename
        path.write_text(json.dumps(definitions, indent=2), encoding="utf-8")
        return path