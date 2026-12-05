
"""Centralized MLflow experiment tracking."""

import dagshub
import mlflow

from src.data import load_config


def initialize_tracking():
    """Configure DagsHub-hosted MLflow tracking."""

    config = load_config()
    tracking = config["tracking"]

    dagshub.init(
        repo_owner=tracking["repo_owner"],
        repo_name=tracking["repo_name"],
        mlflow=True,
    )

    mlflow.set_experiment(
        tracking["experiment_name"]
    )

    return mlflow.get_tracking_uri()
