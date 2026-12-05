
"""Historical feature engineering and surge target construction."""

import json

import numpy as np
import pandas as pd

from src.data import PROJECT_ROOT, load_config


HISTORY_FEATURES = [
    "lag_1",
    "lag_2",
    "lag_3",
    "rolling_mean_3",
    "rolling_std_3",
    "rolling_min_3",
    "rolling_max_3",
    "recent_change",
    "historical_trend",
    "zero_count_3",
    "month_sin",
    "month_cos",
]


def build_historical_features(consumption, config):
    """Construct features using only previous months."""

    df = consumption.sort_values(
        ["household_id", "month"]
    ).copy()

    grouped = df.groupby("household_id")

    for lag in range(1, 4):
        df[f"lag_{lag}"] = (
            grouped["consumption_kwh"].shift(lag)
        )

        df[f"date_lag_{lag}"] = (
            grouped["month"].shift(lag)
        )

    lag_columns = ["lag_1", "lag_2", "lag_3"]

    # Ensure that observations represent consecutive months.
    consecutive = pd.Series(True, index=df.index)

    for lag in range(1, 4):
        expected_date = (
            df["month"] - pd.DateOffset(months=lag)
        )

        consecutive &= (
            df[f"date_lag_{lag}"] == expected_date
        )

    complete_history = (
        df[lag_columns].notna().all(axis=1)
    )

    valid_target = df["consumption_kwh"].notna()

    eligible = (
        consecutive
        & complete_history
        & valid_target
    )

    df = df.loc[eligible].copy()

    df["rolling_mean_3"] = (
        df[lag_columns].mean(axis=1)
    )

    df["rolling_std_3"] = (
        df[lag_columns].std(axis=1, ddof=0)
    )

    df["rolling_min_3"] = (
        df[lag_columns].min(axis=1)
    )

    df["rolling_max_3"] = (
        df[lag_columns].max(axis=1)
    )

    df["recent_change"] = (
        df["lag_1"] - df["lag_2"]
    )

    df["historical_trend"] = (
        df["lag_1"] - df["lag_3"]
    ) / 2

    df["zero_count_3"] = (
        df[lag_columns].eq(0).sum(axis=1)
    )

    calendar_month = df["month"].dt.month

    df["month_sin"] = np.sin(
        2 * np.pi * (calendar_month - 1) / 12
    )

    df["month_cos"] = np.cos(
        2 * np.pi * (calendar_month - 1) / 12
    )

    relative_threshold = config["target"][
        "relative_increase"
    ]

    absolute_threshold = config["target"][
        "absolute_increase_kwh"
    ]

    df["surge_threshold_kwh"] = np.maximum(
        df["rolling_mean_3"] * (1 + relative_threshold),
        df["rolling_mean_3"] + absolute_threshold,
    )

    df["consumption_surge"] = (
        df["consumption_kwh"]
        >= df["surge_threshold_kwh"]
    ).astype(int)

    df = df.rename(
        columns={
            "month": "target_month",
            "consumption_kwh": "actual_consumption_kwh",
        }
    )

    selected_columns = [
        "household_id",
        "target_month",
        *HISTORY_FEATURES,
        "actual_consumption_kwh",
        "surge_threshold_kwh",
        "consumption_surge",
    ]

    return df[selected_columns].reset_index(drop=True)


def assign_splits(df, config):
    """Assign chronological train, validation and test sets."""

    validation_start = pd.Timestamp(
        config["evaluation"]["validation_start"]
    )

    test_start = pd.Timestamp(
        config["evaluation"]["test_start"]
    )

    if validation_start >= test_start:
        raise ValueError("Invalid chronological split dates")

    df = df.copy()

    df["split"] = np.select(
        [
            df["target_month"] < validation_start,
            df["target_month"] < test_start,
        ],
        ["train", "validation"],
        default="test",
    )

    return df


def add_survey_availability(df, survey_dates):
    """Identify whether survey data existed before prediction."""

    df = df.merge(
        survey_dates,
        on="household_id",
        how="left",
        validate="many_to_one",
    )

    # Prediction is made at the start of the target month.
    df["survey_available"] = (
        df["survey_date"].notna()
        & (df["survey_date"] < df["target_month"])
    )

    return df


def main():
    config = load_config()

    if config["features"]["history_months"] != 3:
        raise ValueError(
            "Current feature implementation requires "
            "exactly three historical months"
        )

    interim_dir = (
        PROJECT_ROOT / config["data"]["interim_dir"]
    )

    processed_dir = (
        PROJECT_ROOT / config["data"]["processed_dir"]
    )

    processed_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    consumption = pd.read_parquet(
        interim_dir / "monthly_consumption.parquet"
    )

    survey_dates = pd.read_parquet(
        interim_dir / "survey_dates.parquet"
    )

    features = build_historical_features(
        consumption,
        config,
    )

    features = assign_splits(features, config)

    features = add_survey_availability(
        features,
        survey_dates,
    )

    assert not features.duplicated(
        ["household_id", "target_month"]
    ).any()

    assert features[HISTORY_FEATURES].notna().all().all()

    assert np.isfinite(
        features[HISTORY_FEATURES].to_numpy()
    ).all()

    features.to_parquet(
        processed_dir / "historical_features.parquet",
        index=False,
    )

    development = features[
        features["split"] != "test"
    ]

    survey_eligible = development[
        development["survey_available"]
    ]

    summary = {
        "total_records": len(features),
        "unique_households": int(
            features["household_id"].nunique()
        ),
        "historical_feature_count": len(HISTORY_FEATURES),
        "split_counts": {
            str(key): int(value)
            for key, value in
            features["split"].value_counts().items()
        },
        "development_surge_records": int(
            development["consumption_surge"].sum()
        ),
        "development_surge_rate": float(
            development["consumption_surge"].mean()
        ),
        "survey_available_records": int(
            features["survey_available"].sum()
        ),
        "survey_available_by_split": {
            str(key): int(value)
            for key, value in
            features.groupby("split")[
                "survey_available"
            ].sum().items()
        },
    }

    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(exist_ok=True)

    with open(
        reports_dir / "feature_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=2)

    print("FEATURE ENGINEERING COMPLETE")
    print("=" * 60)
    print(json.dumps(summary, indent=2))

    print("\nDEVELOPMENT CLASS DISTRIBUTION")
    print(
        development.groupby("split")[
            "consumption_surge"
        ].agg(["count", "sum", "mean"])
    )

    print("\nSURVEY-ELIGIBLE DEVELOPMENT RECORDS")
    print(
        survey_eligible.groupby("split")[
            "consumption_surge"
        ].agg(["count", "sum", "mean"])
    )


if __name__ == "__main__":
    main()
