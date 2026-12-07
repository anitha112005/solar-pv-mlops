"""Input validation shared by the FastAPI endpoint and CSV CLI."""

from __future__ import annotations

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from src.data_generation.generate_datasets import FEATURE_COLUMNS


class SolarPVInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    forecast_irradiance: float = Field(ge=100, le=1100)
    cloud_cover: float = Field(ge=0, le=100)
    module_temperature: float = Field(ge=20, le=75)
    soiling_index: float = Field(ge=0, le=25)
    inverter_efficiency: float = Field(ge=85, le=99)
    available_capacity: float = Field(ge=100, le=500)
    shading_fraction: float = Field(ge=0, le=35)
    rain_expected: float

    @field_validator("rain_expected", mode="before")
    @classmethod
    def require_binary_rain(cls, value):
        if isinstance(value, bool) or value not in (0, 1):
            raise ValueError("rain_expected must be exactly 0 or 1.")
        return float(value)


def validate_feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate each row and return only the eight accepted model inputs."""
    missing = sorted(set(FEATURE_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required input features: {', '.join(missing)}")

    validated_rows = []
    for row_number, row in enumerate(frame[FEATURE_COLUMNS].to_dict(orient="records"), start=1):
        values = {key: value.item() if hasattr(value, "item") else value for key, value in row.items()}
        try:
            validated_rows.append(SolarPVInput.model_validate(values).model_dump())
        except ValidationError as error:
            raise ValueError(f"Invalid input on row {row_number}: {error}") from error
    return pd.DataFrame(validated_rows, columns=FEATURE_COLUMNS)