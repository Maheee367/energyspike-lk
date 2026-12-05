
"""Data validation schemas for EnergySpike LK."""

import numpy as np
import pandera.pandas as pa
from pandera.pandas import Check, Column, DataFrameSchema


MONTHLY_CONSUMPTION_SCHEMA = DataFrameSchema(
    {
        "household_id": Column(
            str,
            Check.str_length(min_value=1),
            nullable=False,
        ),
        "month": Column(
            pa.DateTime,
            Check(lambda s: s.dt.is_month_start),
            nullable=False,
        ),
        "consumption_kwh": Column(
            float,
            checks=[
                Check.ge(0),
                Check(lambda s: np.isfinite(s)),
            ],
            nullable=True,
        ),
    },
    unique=["household_id", "month"],
    strict=True,
    coerce=True,
)


SURVEY_DATES_SCHEMA = DataFrameSchema(
    {
        "household_id": Column(
            str,
            Check.str_length(min_value=1),
            nullable=False,
            unique=True,
        ),
        "survey_date": Column(
            pa.DateTime,
            nullable=False,
        ),
    },
    strict=True,
    coerce=True,
)
