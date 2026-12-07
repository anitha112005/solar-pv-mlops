"""Focused end-to-end checks for the reproducible MLOps workflow."""

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.app import app
from src.data_generation.generate_datasets import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    generate_dataset,
)
from src.feature_engineering.features import DERIVED_FEATURES, engineer_features
from src.feature_store.store import LocalFeatureStore


ROOT = Path(__file__).resolve().parents[1]
client = TestClient(app)


def valid_payload():
    return {
        "forecast_irradiance": 800,
        "cloud_cover": 20,
        "module_temperature": 35,
        "soiling_index": 4,
        "inverter_efficiency": 97,
        "available_capacity": 350,
        "shading_fraction": 5,
        "rain_expected": 0,
    }


def test_datasets_are_seeded_and_follow_required_counts():
    first = generate_dataset("v1", 800, 42)
    second = generate_dataset("v2", 400, 43)
    pd.testing.assert_frame_equal(first, generate_dataset("v1", 800, 42))
    assert len(first) == 800
    assert len(second) == 400
    assert list(first.columns) == ["record_id", *FEATURE_COLUMNS, TARGET_COLUMN]
    assert first["record_id"].is_unique and second["record_id"].is_unique
    assert second["forecast_irradiance"].max() <= 850
    assert second["cloud_cover"].min() >= 25
    assert second["shading_fraction"].min() >= 8.75


def test_split_artifacts_have_expected_sizes_and_no_overlap():
    split_root = ROOT / "data" / "splits"
    manifest = json.loads((split_root / "split_manifest.json").read_text(encoding="utf-8"))
    expected = {"v1": (480, 160, 160), "v2": (240, 80, 80), "pooled": (720, 240, 240)}
    for dataset, expected_sizes in expected.items():
        frames = [
            pd.read_csv(split_root / f"{dataset}_{partition}.csv")
            for partition in ("train", "validation", "test")
        ]
        assert tuple(map(len, frames)) == expected_sizes
        id_sets = [set(frame["record_id"]) for frame in frames]
        assert not (id_sets[0] & id_sets[1] or id_sets[0] & id_sets[2] or id_sets[1] & id_sets[2])
        assert sum(expected_sizes) == manifest["datasets"][dataset]["total_rows"]
    pooled_train_ids = set(pd.read_csv(split_root / "pooled_train.csv")["record_id"])
    for version in ("v1", "v2"):
        version_test_ids = set(pd.read_csv(split_root / f"{version}_test.csv")["record_id"])
        assert not version_test_ids & pooled_train_ids
        for partition in ("train", "validation", "test"):
            own_ids = set(pd.read_csv(split_root / f"{version}_{partition}.csv")["record_id"])
            pooled = pd.read_csv(split_root / f"pooled_{partition}.csv")
            pooled_ids = set(pooled.loc[pooled["dataset_version"] == version, "record_id"])
            assert own_ids == pooled_ids


def test_feature_store_reuses_inference_transform_without_leakage():
    raw = pd.read_csv(ROOT / "data" / "raw" / "solar_pv_v1.csv")
    stored = LocalFeatureStore(ROOT / "data" / "processed").read("engineered_v1")
    direct = engineer_features(raw)
    assert len(DERIVED_FEATURES) >= 5
    assert "record_id" not in direct and TARGET_COLUMN not in direct
    pd.testing.assert_frame_equal(stored[direct.columns], direct, check_dtype=False)


def test_api_health_and_two_valid_predictions():
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["model_loaded"] is True
    first = client.post("/predict", json=valid_payload())
    second_payload = {**valid_payload(), "forecast_irradiance": 500, "cloud_cover": 70}
    second = client.post("/predict", json=second_payload)
    assert first.status_code == second.status_code == 200
    assert first.json()["solar_output_kw"] != second.json()["solar_output_kw"]
    assert first.json()["model_name"] == "SolarPVBestModel"


@pytest.mark.parametrize(
    "updates",
    [
        {"forecast_irradiance": -1},
        {"inverter_efficiency": 100},
        {"rain_expected": 2},
        {"rain_expected": 0.5},
        {"rain_expected": True},
    ],
)
def test_api_rejects_invalid_values(updates):
    response = client.post("/predict", json={**valid_payload(), **updates})
    assert response.status_code == 422


def test_api_rejects_missing_feature():
    payload = valid_payload()
    payload.pop("cloud_cover")
    assert client.post("/predict", json=payload).status_code == 422


def test_predict_cli_writes_predictions_from_csv(tmp_path):
    source_path = tmp_path / "unseen.csv"
    output_path = tmp_path / "predictions.csv"
    source = pd.read_csv(ROOT / "data" / "raw" / "solar_pv_v1.csv").head(2)
    source.to_csv(source_path, index=False)
    result = subprocess.run(
        [sys.executable, str(ROOT / "predict.py"), "--input", str(source_path), "--output", str(output_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    predictions = pd.read_csv(output_path)
    assert list(predictions.columns) == ["record_id", "prediction"]
    assert len(predictions) == 2
    assert predictions["record_id"].tolist() == source["record_id"].tolist()
    assert predictions["prediction"].notna().all()