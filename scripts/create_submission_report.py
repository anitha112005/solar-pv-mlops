"""Build the final examination PDF from saved, executed evaluation evidence."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from src.data_generation.generate_datasets import ROOT


def create_report() -> Path:
    manifest_path = ROOT / "models" / "model_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("Train and register a model before generating the submission report.")
    metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
    comparison = pd.read_csv(ROOT / "reports" / "model_comparison.csv")
    dataset_manifest = json.loads(
        (ROOT / "data" / "raw" / "dataset_manifest.json").read_text(encoding="utf-8")
    )
    split_manifest = json.loads(
        (ROOT / "data" / "splits" / "split_manifest.json").read_text(encoding="utf-8")
    )

    output = ROOT / "reports" / "solar_pv_final_report.pdf"
    document = SimpleDocTemplate(
        str(output), pagesize=A4, rightMargin=18 * mm, leftMargin=18 * mm,
        topMargin=16 * mm, bottomMargin=16 * mm,
    )
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="ReportTitle", parent=styles["Title"], alignment=TA_CENTER, textColor=colors.HexColor("#164e63")))
    body = styles["BodyText"]
    story = [
        Paragraph("Estimating Solar PV Power Output Under Variable Weather", styles["ReportTitle"]),
        Paragraph(f"MLOps Lab Summative Examination | Generated {date.today().isoformat()}", styles["Normal"]),
        Spacer(1, 8 * mm),
        Paragraph("Executive Summary", styles["Heading2"]),
        Paragraph(
            "This reproducible project generates two weather/equipment regimes, engineers deterministic "
            "features, compares three regression algorithms, registers a model selected only on pooled "
            "validation RMSE, and serves predictions through a validated FastAPI endpoint.", body
        ),
        Paragraph("Dataset and Split Evidence", styles["Heading2"]),
    ]
    dataset_rows = [["Dataset", "Rows", "Seed", "Regime"]]
    for version, details in dataset_manifest.items():
        dataset_rows.append([version.upper(), str(details["rows"]), str(details["seed"]), details["regime"]])
    dataset_rows.append(["Pooled", "1200", str(split_manifest["seed"]), "V1 + V2"])
    story.append(_table(dataset_rows, [32 * mm, 24 * mm, 24 * mm, 90 * mm]))
    story.extend([
        Spacer(1, 3 * mm),
        Paragraph("Each dataset uses a disjoint 60/20/20 train/validation/locked-test split with seed 21. "
                  "The scaler is part of a pipeline fitted only on its training partition. IDs and target "
                  "values are excluded from model features.", body),
        Paragraph("Model Comparison and Selection", styles["Heading2"]),
        Paragraph("Ridge Regression, Random Forest, and Gradient Boosting were compared across three "
                  "feature sets. Random Forest and Gradient Boosting include tuned alternatives. "
                  "Selection used pooled validation RMSE; the locked test partitions were read only after selection.", body),
    ])
    best_by_dataset = comparison.sort_values("validation_rmse").groupby("dataset", as_index=False).first()
    comparison_rows = [["Dataset", "Best validation model", "Feature set", "RMSE", "MAE", "R2"]]
    for _, row in best_by_dataset.iterrows():
        comparison_rows.append([
            row["dataset"], f"{row['algorithm']} / {row['candidate']}", row["feature_set"],
            f"{row['validation_rmse']:.3f}", f"{row['validation_mae']:.3f}", f"{row['validation_r2']:.4f}",
        ])
    story.append(_table(comparison_rows, [20 * mm, 54 * mm, 36 * mm, 20 * mm, 20 * mm, 20 * mm], font_size=7.5))
    story.extend([
        Spacer(1, 3 * mm),
        Paragraph("Registered Final Model", styles["Heading2"]),
        Paragraph(
            f"{metadata['model_name']} version {metadata['model_version']} ({metadata['algorithm']}, "
            f"{metadata['candidate']}, feature set {metadata['feature_set']}) was frozen at "
            f"{metadata['model_uri']}. Pooled validation RMSE: "
            f"{metadata['pooled_validation_metrics']['rmse']:.3f} kW.", body
        ),
        Paragraph("Locked Test Results", styles["Heading2"]),
    ])
    test_rows = [["Test partition", "RMSE (kW)", "MAE (kW)", "R2"]]
    for dataset, metrics in metadata["locked_test_metrics"].items():
        test_rows.append([dataset, f"{metrics['rmse']:.3f}", f"{metrics['mae']:.3f}", f"{metrics['r2']:.4f}"])
    story.append(_table(test_rows, [50 * mm, 40 * mm, 40 * mm, 40 * mm]))
    story.extend([
        Paragraph("Feature Engineering and Reuse", styles["Heading2"]),
        Paragraph("Six derived features are materialized in a local CSV feature store. The same "
                  "engineer_features function is used for model selection, API requests, and CSV CLI input. "
                  "Feature definitions and engineered V1/V2/pooled tables are saved under data/processed.", body),
        Paragraph("Serving and Automation", styles["Heading2"]),
        Paragraph("FastAPI exposes POST /predict and GET /health. Input validation rejects values outside "
                  "the declared ranges, invalid rain flags, missing fields, and extra fields. GitHub Actions "
                  "rebuilds the datasets, splits, feature tables, model registry entry, and automated tests. "
                  "Two valid predictions and invalid-input rejection are exercised by the API test suite.", body),
        Paragraph("Reproducibility and Evidence", styles["Heading2"]),
        Paragraph("Dataset generation, split manifests, model comparison CSV/JSON, final evaluation JSON, "
                  "the MLflow SQLite registry, MLflow artifacts, frozen joblib model, and this report are "
                  "included in the project workspace.", body),
    ])
    document.build(story)
    return output


def _table(rows, widths, font_size=8.5):
    table = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#164e63")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#a8b8c2")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#edf4f6")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return table


if __name__ == "__main__":
    print(f"Created {create_report()}")