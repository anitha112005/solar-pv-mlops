"""Train, compare, register, and test the solar PV regression pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from src.data_generation.generate_datasets import ROOT, TARGET_COLUMN
from src.evaluation.metrics import regression_metrics
from src.feature_engineering.features import FEATURE_SETS, engineer_features, select_feature_set
from src.mlflow_config import REGISTERED_MODEL_NAME, configure_mlflow
from src.preprocessing.pipeline import make_preprocessor


SPLIT_DIR = ROOT / "data" / "splits"
REPORT_DIR = ROOT / "reports"
MODEL_DIR = ROOT / "models"


def candidate_estimators():
    """Return required algorithms and small, explicit tuning alternatives."""
    return [
        ("ridge", "ridge_baseline", {"alpha": 1.0}, Ridge(alpha=1.0)),
        (
            "random_forest",
            "rf_120_depth_none",
            {"n_estimators": 120, "max_depth": None},
            RandomForestRegressor(n_estimators=120, max_depth=None, random_state=21, n_jobs=-1),
        ),
        (
            "random_forest",
            "rf_180_depth_12",
            {"n_estimators": 180, "max_depth": 12},
            RandomForestRegressor(n_estimators=180, max_depth=12, random_state=21, n_jobs=-1),
        ),
        (
            "gradient_boosting",
            "gb_default",
            {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 3},
            GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=21),
        ),
        (
            "gradient_boosting",
            "gb_tuned",
            {"n_estimators": 160, "learning_rate": 0.05, "max_depth": 2},
            GradientBoostingRegressor(n_estimators=160, learning_rate=0.05, max_depth=2, random_state=21),
        ),
    ]


def _read_split(dataset: str, partition: str) -> pd.DataFrame:
    return pd.read_csv(SPLIT_DIR / f"{dataset}_{partition}.csv")


def _matrix(frame: pd.DataFrame, feature_set: str) -> pd.DataFrame:
    return select_feature_set(engineer_features(frame), feature_set)


def _pipeline(estimator) -> Pipeline:
    return Pipeline([("preprocessor", make_preprocessor()), ("regressor", estimator)])


def _candidate_record(dataset, feature_set, algorithm, candidate_name, parameters, metrics):
    return {
        "dataset": dataset,
        "feature_set": feature_set,
        "algorithm": algorithm,
        "candidate": candidate_name,
        "parameters": json.dumps(parameters, sort_keys=True),
        "validation_rmse": metrics["rmse"],
        "validation_mae": metrics["mae"],
        "validation_r2": metrics["r2"],
    }


def train_and_evaluate() -> dict:
    """Run validation comparisons, register the pooled winner, then test once."""
    configure_mlflow()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    comparison_rows = []
    fitted_candidates = {}

    for dataset in ("v1", "v2", "pooled"):
        train_frame = _read_split(dataset, "train")
        validation_frame = _read_split(dataset, "validation")
        x_train = {name: _matrix(train_frame, name) for name in FEATURE_SETS}
        x_validation = {name: _matrix(validation_frame, name) for name in FEATURE_SETS}
        y_train = train_frame[TARGET_COLUMN]
        y_validation = validation_frame[TARGET_COLUMN]

        for feature_set in FEATURE_SETS:
            for algorithm, candidate_name, parameters, estimator in candidate_estimators():
                pipeline = _pipeline(estimator)
                pipeline.fit(x_train[feature_set], y_train)
                validation_metrics = regression_metrics(
                    y_validation, pipeline.predict(x_validation[feature_set])
                )
                row = _candidate_record(
                    dataset, feature_set, algorithm, candidate_name, parameters, validation_metrics
                )
                comparison_rows.append(row)
                key = (dataset, feature_set, candidate_name)
                fitted_candidates[key] = (pipeline, parameters)

                with mlflow.start_run(run_name=f"{dataset}-{feature_set}-{candidate_name}"):
                    mlflow.set_tags(
                        {
                            "dataset_versions": "v1,v2" if dataset == "pooled" else dataset,
                            "dataset_scope": dataset,
                            "feature_set": feature_set,
                            "algorithm": algorithm,
                            "evaluation_stage": "validation",
                        }
                    )
                    mlflow.log_params(
                        {"candidate": candidate_name, "feature_set": feature_set, "dataset_scope": dataset, **parameters}
                    )
                    mlflow.log_metrics({f"validation_{key}": value for key, value in validation_metrics.items()})
                    mlflow.log_dict(
                        {"feature_columns": list(x_train[feature_set].columns)}, "feature_spec.json"
                    )

    comparisons = pd.DataFrame(comparison_rows).sort_values(
        ["dataset", "validation_rmse", "validation_mae"]
    )
    comparison_path = REPORT_DIR / "model_comparison.csv"
    comparisons.to_csv(comparison_path, index=False)
    pooled_candidates = comparisons[comparisons["dataset"] == "pooled"]
    best = pooled_candidates.sort_values(["validation_rmse", "validation_mae"]).iloc[0]
    best_key = ("pooled", best["feature_set"], best["candidate"])
    final_model, best_parameters = fitted_candidates[best_key]

    # Selection is complete before any locked test partition is read.
    test_metrics_by_dataset = {}
    for dataset in ("v1", "v2", "pooled"):
        test_frame = _read_split(dataset, "test")
        test_features = _matrix(test_frame, best["feature_set"])
        test_metrics_by_dataset[dataset] = regression_metrics(
            test_frame[TARGET_COLUMN], final_model.predict(test_features)
        )

    train_frame = _read_split("pooled", "train")
    train_features = _matrix(train_frame, best["feature_set"])
    input_example = train_features.head(3)
    signature = infer_signature(input_example, final_model.predict(input_example))
    with mlflow.start_run(run_name="final-registered-model"):
        mlflow.set_tags(
            {
                "dataset_versions": "v1,v2",
                "dataset_scope": "pooled",
                "feature_set": best["feature_set"],
                "algorithm": best["algorithm"],
                "evaluation_stage": "locked_test_after_selection",
                "frozen": "true",
            }
        )
        mlflow.log_params(
            {
                "selected_candidate": best["candidate"],
                "selected_feature_set": best["feature_set"],
                "selection_metric": "pooled validation RMSE",
                **best_parameters,
            }
        )
        mlflow.log_metrics(
            {
                f"pooled_validation_{metric}": float(best[f"validation_{metric}"])
                for metric in ("rmse", "mae", "r2")
            }
        )
        final_test_metrics = {
            f"{dataset}_test_{metric}": value
            for dataset, metrics in test_metrics_by_dataset.items()
            for metric, value in metrics.items()
        }
        mlflow.log_metrics(final_test_metrics)
        mlflow.log_artifact(str(comparison_path), artifact_path="evaluation")
        mlflow.log_dict(test_metrics_by_dataset, "locked_test_metrics.json")
        model_info = mlflow.sklearn.log_model(
            sk_model=final_model,
            name="solar-pv-model",
            registered_model_name=REGISTERED_MODEL_NAME,
            signature=signature,
            input_example=input_example,
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
        final_run_id = mlflow.active_run().info.run_id

    from mlflow.tracking import MlflowClient

    client = MlflowClient()
    model_versions = client.search_model_versions(f"name='{REGISTERED_MODEL_NAME}'")
    registered_version = max(model_versions, key=lambda version: int(version.version))
    registry_uri = f"models:/{REGISTERED_MODEL_NAME}/{registered_version.version}"
    client.update_model_version(
        name=REGISTERED_MODEL_NAME,
        version=registered_version.version,
        description="Validation-selected, frozen solar PV regression pipeline.",
    )

    joblib.dump(final_model, MODEL_DIR / "final_model.joblib")
    metadata = {
        "model_name": REGISTERED_MODEL_NAME,
        "model_version": registered_version.version,
        "model_uri": registry_uri,
        "run_id": final_run_id,
        "feature_set": best["feature_set"],
        "feature_columns": list(train_features.columns),
        "algorithm": best["algorithm"],
        "candidate": best["candidate"],
        "parameters": best_parameters,
        "selection_metric": "pooled validation RMSE",
        "pooled_validation_metrics": {
            metric: float(best[f"validation_{metric}"]) for metric in ("rmse", "mae", "r2")
        },
        "locked_test_metrics": test_metrics_by_dataset,
        "frozen": True,
        "test_evaluated_after_model_selection": True,
    }
    (MODEL_DIR / "model_manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    comparisons.to_json(REPORT_DIR / "model_comparison.json", orient="records", indent=2)
    (REPORT_DIR / "final_evaluation.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"Selected: {best['algorithm']} / {best['candidate']} / {best['feature_set']}")
    print(f"Registered model: {registry_uri}")
    print("Locked-test metrics:")
    for dataset, metrics in test_metrics_by_dataset.items():
        print(f"  {dataset}: {metrics}")
    return metadata


if __name__ == "__main__":
    train_and_evaluate()