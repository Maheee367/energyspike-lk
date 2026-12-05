
"""Load, clean and validate source electricity data."""

import json
from pathlib import Path

import pandas as pd
import yaml

from src.schemas import (
    MONTHLY_CONSUMPTION_SCHEMA,
    SURVEY_DATES_SCHEMA,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config():
    """Load the central project configuration."""
    with open(
        PROJECT_ROOT / "params.yaml",
        encoding="utf-8",
    ) as file:
        return yaml.safe_load(file)


def find_source_file(raw_dir, filename):
    """Locate exactly one genuine source file."""
    matches = [
        path
        for path in raw_dir.rglob(filename)
        if "__MACOSX" not in path.parts
        and not path.name.startswith("._")
    ]

    if len(matches) != 1:
        raise ValueError(
            f"Expected one {filename}, "
            f"found {len(matches)}"
        )

    return matches[0]


def load_monthly_consumption(raw_dir):
    """Clean and validate monthly consumption."""

    path = find_source_file(
        raw_dir,
        "monthly_consumption.csv",
    )

    df = pd.read_csv(path, dtype="string")

    df.columns = df.columns.str.strip().str.lower()

    df = df.rename(
        columns={"consumption": "consumption_kwh"}
    )

    df = df[
        ["household_id", "month", "consumption_kwh"]
    ].copy()

    df["household_id"] = (
        df["household_id"].str.strip()
    )

    df["month"] = (
        pd.to_datetime(df["month"], errors="raise")
        .dt.to_period("M")
        .dt.to_timestamp()
    )

    raw_values = df["consumption_kwh"]

    cleaned_values = (
        raw_values.str.strip()
        .str.replace(",", "", regex=False)
    )

    numeric_values = pd.to_numeric(
        cleaned_values,
        errors="coerce",
    )

    invalid = (
        raw_values.notna()
        & numeric_values.isna()
    )

    if invalid.any():
        raise ValueError(
            f"Found {invalid.sum()} invalid "
            "consumption values"
        )

    df["consumption_kwh"] = (
        numeric_values.astype("float64")
    )

    df = MONTHLY_CONSUMPTION_SCHEMA.validate(
        df,
        lazy=True,
    )

    return df.sort_values(
        ["household_id", "month"]
    ).reset_index(drop=True)


def load_survey_dates(raw_dir):
    """Load Wave 1 survey availability dates."""

    path = find_source_file(
        raw_dir,
        "survey_dates.csv",
    )

    df = pd.read_csv(path, dtype="string")

    df.columns = df.columns.str.strip().str.lower()

    df = df[
        ["household_id", "wave1"]
    ].rename(
        columns={"wave1": "survey_date"}
    )

    df["household_id"] = (
        df["household_id"].str.strip()
    )

    df["survey_date"] = pd.to_datetime(
        df["survey_date"],
        format="%m/%d/%Y",
        errors="raise",
    )

    return SURVEY_DATES_SCHEMA.validate(
        df,
        lazy=True,
    )


def main():
    config = load_config()

    raw_dir = (
        PROJECT_ROOT / config["data"]["raw_dir"]
    )

    interim_dir = (
        PROJECT_ROOT / config["data"]["interim_dir"]
    )

    interim_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    consumption = load_monthly_consumption(raw_dir)
    survey_dates = load_survey_dates(raw_dir)

    consumption.to_parquet(
        interim_dir / "monthly_consumption.parquet",
        index=False,
    )

    survey_dates.to_parquet(
        interim_dir / "survey_dates.parquet",
        index=False,
    )

    summary = {
        "consumption_records": len(consumption),
        "households": int(
            consumption["household_id"].nunique()
        ),
        "months": int(
            consumption["month"].nunique()
        ),
        "missing_consumption": int(
            consumption["consumption_kwh"]
            .isna()
            .sum()
        ),
        "zero_consumption": int(
            consumption["consumption_kwh"]
            .eq(0)
            .sum()
        ),
        "first_month": str(
            consumption["month"].min().date()
        ),
        "last_month": str(
            consumption["month"].max().date()
        ),
        "survey_records": len(survey_dates),
        "earliest_survey_date": str(
            survey_dates["survey_date"].min().date()
        ),
        "latest_survey_date": str(
            survey_dates["survey_date"].max().date()
        ),
    }

    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(exist_ok=True)

    with open(
        reports_dir / "data_quality.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=2)

    print("DATA PREPARATION COMPLETE")
    print("=" * 60)
    print(json.dumps(summary, indent=2))
    print("\nPandera validation successful.")


if __name__ == "__main__":
    main()
