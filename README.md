# Estimating Solar PV Power Output Under Variable Weather

Reproducible, end-to-end MLOps implementation for the MLOps Lab Summative Examination. The project creates two synthetic weather/equipment regimes, engineers and stores reusable features, compares regression candidates, registers the validation-selected model in MLflow, evaluates locked test data, and serves real predictions through FastAPI and a CSV command-line interface.

## Quick Start (Windows PowerShell)

Run commands from this project directory. Python 3.10 or later is supported; the implementation has been executed with Python 3.13.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.data_generation.generate_datasets
.\.venv\Scripts\python.exe -m src.preprocessing.split_data
.\.venv\Scripts\python.exe -m src.feature_store.materialize
.\.venv\Scripts\python.exe -m src.training.train
.\.venv\Scripts\python.exe -m scripts.create_submission_report
.\.venv\Scripts\python.exe -m pytest -q
```

The training command fits candidate models on training partitions, compares them on validation partitions, registers the pooled-validation winner, then evaluates the selected model on the locked tests. Running training again creates a new MLflow model version; the submitted frozen version is recorded in `models/model_manifest.json`.

## Data Contract

The eight model inputs and accepted physical ranges are:

| Input | Range |
| --- | ---: |
| `forecast_irradiance` | 100–1100 W/m² |
| `cloud_cover` | 0–100% |
| `module_temperature` | 20–75 °C |
| `soiling_index` | 0–25% |
| `inverter_efficiency` | 85–99% |
| `available_capacity` | 100–500 kW |
| `shading_fraction` | 0–35% |
| `rain_expected` | 0 or 1, Bernoulli(0.5) |

V1 contains 800 rows using seed 42 and independent normalized uniform draws. V2 contains 400 rows using seed 43; normalized irradiance is U(0, 0.75), cloud cover U(0.25, 1), and shading U(0.25, 1). Other distributions remain unchanged. Available capacity is rounded to an integer before normalized values are recomputed. The target uses the examination equation and independent Normal(0, 9²) noise for every row. `record_id` is an identifier only and is never supplied to a model.

Generated raw files are `data/raw/solar_pv_v1.csv` and `data/raw/solar_pv_v2.csv`. Their reproducibility and distribution details are in `data/raw/dataset_manifest.json`.

## Leakage Controls and Modeling

- V1 and V2 are independently split 60/20/20 with seed 21: V1 has 480/160/160 rows; V2 has 240/80/80.
- Pooled partitions are made by combining the corresponding V1/V2 partitions. Thus every version-specific locked-test row is also held out of pooled training and testing remains genuinely unseen.
- A fresh standard-scaling preprocessing pipeline is fitted inside each candidate pipeline using training rows only.
- `engineer_features` is deterministic and shared by training, the feature store, FastAPI, and `predict.py`. It defines six derived features without using the target, ID, latent noise, or full simulation equation.
- Ridge Regression is the baseline. Random Forest and Gradient Boosting include tuned alternatives. Candidate feature sets are `base`, `physical_effects`, and `full_engineered`.
- Model and feature selection use validation RMSE; MAE and R² are logged as secondary metrics. The locked test partitions are evaluated only after selection.

Current executed result (frozen `SolarPVBestModel` version 3): Gradient Boosting (`gb_default`), `full_engineered`, selected by pooled validation RMSE of **19.424 kW**.

| Locked test partition | RMSE (kW) | MAE (kW) | R² |
| --- | ---: | ---: | ---: |
| V1 | 18.465 | 13.119 | 0.9608 |
| V2 | 14.779 | 11.462 | 0.9679 |
| Pooled | 17.324 | 12.566 | 0.9633 |

These are real metrics computed from the saved test records; the project does not hardcode predictions or evaluation results. The complete validation leaderboard is in `reports/model_comparison.csv` and `reports/model_comparison.json`.

## MLflow Tracking and Registration

MLflow uses a local SQLite backend at `mlflow.db`, with model/run artifacts in `mlartifacts/`. The experiment is named `solar-pv-mlops`; the registered model is `SolarPVBestModel`. The selected model is also frozen as `models/final_model.joblib`, with its version, URI, feature columns, run ID, and metrics in `models/model_manifest.json`.

To inspect runs from another terminal:

```powershell
.\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Then open `http://127.0.0.1:5000`. MLflow records candidate parameters, validation metrics, dataset-version tags, feature specifications, comparison artifacts, registered model artifacts, and final locked-test metrics.

## FastAPI Serving

Start the service in one terminal:

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.app:app --host 127.0.0.1 --port 8000
```

The API exposes `GET /health` and `POST /predict`; Swagger and ReDoc pages are disabled. `/predict` requires the eight inputs above and returns `solar_output_kw`, model name, and version. Missing fields, additional fields, out-of-range values, and invalid rain flags receive HTTP 422.

Use the included requests-based demonstration from another terminal (not Swagger):

```powershell
.\.venv\Scripts\python.exe scripts/run_api_demo.py
```

It prints health, two successful real predictions, and the rejection of a negative-irradiance request. Set `API_BASE_URL` to use another local service address.

## CSV Inference

The CLI accepts any CSV containing the eight required features. `record_id` is optional; when absent, sequential identifiers are generated. Other columns (including a target column) are ignored and never enter the model.

```powershell
.\.venv\Scripts\python.exe predict.py --input data/raw/solar_pv_v1.csv --output reports/predictions.csv
```

The output contains only `record_id` and numerical `prediction` in kW. The same registered model, feature engineering, and fitted preprocessing pipeline serve API and CLI inference.

## Tests and CI

Run the local automated checks:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Tests cover data counts/reproducibility, V2 distributions, exact split sizes and cross-version leakage prevention, feature-store reuse and leakage exclusions, valid API predictions, invalid/missing API inputs, and CSV CLI inference on unseen records. `.github/workflows/mlops-ci.yml` regenerates data and splits, materializes features, trains/registers a model, and runs the same tests on pushes, pull requests, and manual dispatch.

## Submission Artifacts

- `data/raw/`: V1/V2 datasets and data-generation manifest.
- `data/splits/`: V1/V2/pooled train, validation, and locked-test CSVs plus manifest.
- `data/processed/`: reusable engineered tables and feature definitions.
- `src/`: data generation, split/preprocessing, feature engineering/store, training, evaluation, and inference modules.
- `mlflow.db`, `mlartifacts/`: local experiment history, model registry, and logged artifacts.
- `models/`: frozen joblib model and registration manifest.
- `api/`, `predict.py`, `scripts/`: REST service, CSV CLI, and requests/PDF automation.
- `tests/`, `.github/workflows/mlops-ci.yml`: automated checks and CI workflow.
- `reports/architecture.mmd`: Mermaid architecture diagram source.
- `reports/solar_pv_final_report.pdf`: final examination report generated from saved evaluation evidence.

The project is intentionally local-first: no cloud account or credentials are required. The parent Desktop Git workspace may contain unrelated files; keep this project scoped to the `mlops` directory when publishing it as its own GitHub repository.