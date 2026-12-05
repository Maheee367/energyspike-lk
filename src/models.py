
"""Model factory for EnergySpike LK experiments."""

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def build_models(config):
    """Construct configured classification models."""

    settings = config["models"]
    seed = config["project"]["random_state"]

    return {
        "dummy": DummyClassifier(
            strategy="prior",
        ),

        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    **settings["baseline"][
                        "logistic_regression"
                    ],
                    random_state=seed,
                ),
            ),
        ]),

        "decision_tree": DecisionTreeClassifier(
            **settings["baseline"]["decision_tree"],
            random_state=seed,
        ),

        "random_forest": RandomForestClassifier(
            **settings["random_forest"],
            random_state=seed,
        ),

        "gradient_boosting": GradientBoostingClassifier(
            **settings["gradient_boosting"],
            random_state=seed,
        ),

        "catboost": CatBoostClassifier(
            **settings["catboost"],
            random_seed=seed,
        ),

        "lightgbm": LGBMClassifier(
            **settings["lightgbm"],
            random_state=seed,
        ),
    }
