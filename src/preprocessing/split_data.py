"""Create reproducible train, validation, and locked test CSV artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
SPLIT_DIR = ROOT / "data" / "splits"
SPLIT_SEED = 21


def split_dataset(frame: pd.DataFrame, seed: int = SPLIT_SEED) -> dict[str, pd.DataFrame]:
    """Split rows 60/20/20 without reusing any row between partitions."""
    train, remainder = train_test_split(frame, test_size=0.40, random_state=seed)
    validation, test = train_test_split(remainder, test_size=0.50, random_state=seed)
    return {"train": train, "validation": validation, "test": test}


def create_all_splits() -> dict[str, dict[str, Path]]:
    """Persist independent V1/V2 splits and aligned pooled partitions."""
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    datasets = {
        version: pd.read_csv(RAW_DIR / f"solar_pv_{version}.csv")
        for version in ("v1", "v2")
    }
    version_partitions = {
        version: split_dataset(frame)
        for version, frame in datasets.items()
    }
    datasets["pooled"] = pd.concat(
        [datasets["v1"].assign(dataset_version="v1"), datasets["v2"].assign(dataset_version="v2")],
        ignore_index=True,
    )
    partitions_by_dataset = {
        **version_partitions,
        "pooled": {
            partition: pd.concat(
                [version_partitions[version][partition].assign(dataset_version=version) for version in ("v1", "v2")],
                ignore_index=True,
            )
            for partition in ("train", "validation", "test")
        },
    }

    paths = {}
    manifest = {"seed": SPLIT_SEED, "fractions": {"train": 0.6, "validation": 0.2, "test": 0.2}, "datasets": {}}
    for name, frame in datasets.items():
        partitions = partitions_by_dataset[name]
        paths[name] = {}
        manifest["datasets"][name] = {"total_rows": len(frame), "partitions": {}}
        for partition, part_frame in partitions.items():
            path = SPLIT_DIR / f"{name}_{partition}.csv"
            part_frame.sort_values("record_id").to_csv(path, index=False)
            paths[name][partition] = path
            manifest["datasets"][name]["partitions"][partition] = {
                "rows": len(part_frame),
                "path": str(path.relative_to(ROOT)),
            }

    (SPLIT_DIR / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return paths


if __name__ == "__main__":
    for dataset, partitions in create_all_splits().items():
        print(f"{dataset}: " + ", ".join(f"{name}={path.name}" for name, path in partitions.items()))