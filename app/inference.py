
"""Feature construction and inference for EnergySpike LK."""

import numpy as np
import pandas as pd


FEATURE_NAMES = [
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


def build_inference_features(
    lag_1: float,
    lag_2: float,
    lag_3: float,
    target_month: int,
) -> pd.DataFrame:
    """Construct the production model's historical features."""

    history = np.array(
        [lag_1, lag_2, lag_3],
        dtype=float,
    )

    if not np.isfinite(history).all():
        raise ValueError("Consumption must be finite.")

    if (history < 0).any():
        raise ValueError("Consumption cannot be negative.")

    if not 1 <= target_month <= 12:
        raise ValueError("Invalid target month.")

    angle = 2 * np.pi * (target_month - 1) / 12

    features = {
        "lag_1": lag_1,
        "lag_2": lag_2,
        "lag_3": lag_3,
        "rolling_mean_3": float(history.mean()),
        "rolling_std_3": float(history.std(ddof=0)),
        "rolling_min_3": float(history.min()),
        "rolling_max_3": float(history.max()),
        "recent_change": lag_1 - lag_2,
        "historical_trend": (lag_1 - lag_3) / 2,
        "zero_count_3": int((history == 0).sum()),
        "month_sin": float(np.sin(angle)),
        "month_cos": float(np.cos(angle)),
    }

    return pd.DataFrame([features])[FEATURE_NAMES]


def calculate_surge_threshold(
    historical_average: float,
    relative_increase: float,
    absolute_increase: float,
) -> float:
    """Return the household-specific consumption surge threshold."""

    return float(
        max(
            historical_average * (1 + relative_increase),
            historical_average + absolute_increase,
        )
    )
