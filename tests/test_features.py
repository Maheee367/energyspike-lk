
"""Tests for historical features and leakage prevention."""

import pandas as pd

from src.features import (
    HISTORY_FEATURES,
    build_historical_features,
    assign_splits,
    add_survey_availability,
)


CONFIG = {
    "target": {
        "relative_increase": 0.30,
        "absolute_increase_kwh": 20.0,
    },
    "evaluation": {
        "validation_start": "2024-05-01",
        "test_start": "2024-08-01",
    },
}


def make_consumption(values, dates=None):
    """Create synthetic household consumption data."""

    if dates is None:
        dates = pd.date_range(
            "2024-01-01",
            periods=len(values),
            freq="MS",
        )

    return pd.DataFrame({
        "household_id": ["H001"] * len(values),
        "month": pd.to_datetime(dates),
        "consumption_kwh": values,
    })


def test_historical_lags():
    data = make_consumption([100, 110, 120, 150])

    result = build_historical_features(data, CONFIG)

    assert len(result) == 1

    row = result.iloc[0]

    assert row["lag_1"] == 120
    assert row["lag_2"] == 110
    assert row["lag_3"] == 100
    assert row["rolling_mean_3"] == 110


def test_surge_positive():
    data = make_consumption([100, 100, 100, 130])

    result = build_historical_features(data, CONFIG)

    assert result.iloc[0]["consumption_surge"] == 1


def test_surge_negative():
    data = make_consumption([100, 100, 100, 129])

    result = build_historical_features(data, CONFIG)

    assert result.iloc[0]["consumption_surge"] == 0


def test_absolute_threshold():
    data = make_consumption([10, 10, 10, 15])

    result = build_historical_features(data, CONFIG)

    assert result.iloc[0]["surge_threshold_kwh"] == 30
    assert result.iloc[0]["consumption_surge"] == 0


def test_zero_consumption_history():
    data = make_consumption([0, 0, 0, 20])

    result = build_historical_features(data, CONFIG)

    assert result.iloc[0]["zero_count_3"] == 3
    assert result.iloc[0]["consumption_surge"] == 1


def test_missing_history_excluded():
    data = make_consumption([100, None, 120, 150])

    result = build_historical_features(data, CONFIG)

    assert result.empty


def test_missing_target_excluded():
    data = make_consumption([100, 110, 120, None])

    result = build_historical_features(data, CONFIG)

    assert result.empty


def test_nonconsecutive_months_excluded():
    data = make_consumption(
        [100, 110, 120, 150],
        [
            "2024-01-01",
            "2024-02-01",
            "2024-04-01",
            "2024-05-01",
        ],
    )

    result = build_historical_features(data, CONFIG)

    assert result.empty


def test_no_target_leakage():
    first = make_consumption([100, 110, 120, 150])
    second = make_consumption([100, 110, 120, 500])

    first_result = build_historical_features(
        first, CONFIG
    )

    second_result = build_historical_features(
        second, CONFIG
    )

    pd.testing.assert_frame_equal(
        first_result[HISTORY_FEATURES],
        second_result[HISTORY_FEATURES],
    )


def test_households_do_not_mix():
    first = make_consumption([100, 110, 120])

    second = make_consumption([500, 600, 700])
    second["household_id"] = "H002"

    data = pd.concat(
        [first, second],
        ignore_index=True,
    )

    result = build_historical_features(data, CONFIG)

    assert result.empty


def test_chronological_splits():
    data = pd.DataFrame({
        "target_month": pd.to_datetime([
            "2024-04-01",
            "2024-05-01",
            "2024-07-01",
            "2024-08-01",
        ])
    })

    result = assign_splits(data, CONFIG)

    assert result["split"].tolist() == [
        "train",
        "validation",
        "validation",
        "test",
    ]


def test_survey_availability():
    data = pd.DataFrame({
        "household_id": ["H001"] * 3,
        "target_month": pd.to_datetime([
            "2024-05-01",
            "2024-06-01",
            "2024-07-01",
        ]),
    })

    survey_dates = pd.DataFrame({
        "household_id": ["H001"],
        "survey_date": pd.to_datetime([
            "2024-06-01"
        ]),
    })

    result = add_survey_availability(
        data,
        survey_dates,
    )

    assert result["survey_available"].tolist() == [
        False,
        False,
        True,
    ]
