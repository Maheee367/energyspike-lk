
"""Train and serialize the selected EnergySpike model."""

import hashlib
import json

import numpy as np
import pandas as pd

from catboost import CatBoostClassifier

from src.data import PROJECT_ROOT, load_config
from src.features import HISTORY_FEATURES
from src.metrics import evaluate_predictions


def sha256_file(path):
    """Calculate a file fingerprint."""
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def main():

    config = load_config()

    dataset_path = (
        PROJECT_ROOT
        / config["data"]["processed_dir"]
        / "historical_features.parquet"
    )

    selection_path = (
        PROJECT_ROOT
        / "reports"
        / "tuning_selection.json"
    )

    selection = json.loads(
        selection_path.read_text(encoding="utf-8")
    )

    dataset_hash = sha256_file(dataset_path)

    if dataset_hash != selection["dataset_sha256"]:
        raise ValueError(
            "Dataset differs from the tuning dataset."
        )

    if selection["model"] != "catboost":
        raise ValueError(
            "Expected the selected CatBoost model."
        )

    target = config["target"]["name"]

    # Training and validation observations only.
    data = pd.read_parquet(
        dataset_path,
        columns=[
            *HISTORY_FEATURES,
            target,
            "split",
            "target_month",
        ],
        filters=[
            ("split", "in", ["train", "validation"])
        ],
    )

    data = data.sort_values("target_month")

    train = data.loc[data["split"] == "train"]
    validation = data.loc[
        data["split"] == "validation"
    ]

    X_train = train[HISTORY_FEATURES]
    y_train = train[target].astype(int)

    X_val = validation[HISTORY_FEATURES]
    y_val = validation[target].astype(int)

    parameters = json.loads(
        selection["parameters"]
    )

    threshold = float(
        selection["optimized_threshold"]
    )

    model = CatBoostClassifier(**parameters)

    print("Training selected CatBoost model...")

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(
        X_val
    )[:, 1]

    metrics = evaluate_predictions(
        y_val,
        probabilities,
        threshold=threshold,
    )

    # Verify that production training reproduces
    # the model selected during tuning.
    if not np.isclose(
        metrics["average_precision"],
        selection["validation_ap"],
        rtol=0,
        atol=1e-6,
    ):
        raise ValueError(
            "Validation performance does not match "
            "the selected tuning trial."
        )

    if not np.isclose(
        metrics["f1"],
        selection["optimized_validation_metrics"]["f1"],
        rtol=0,
        atol=1e-6,
    ):
        raise ValueError(
            "Validation F1 does not match the "
            "selected model and threshold."
        )

    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(exist_ok=True)

    model_path = models_dir / "model.cbm"

    # Save using CatBoost's native model format.
    model.save_model(str(model_path))

    metadata = {
        "project": config["project"]["name"],
        "model": "catboost",
        "model_version": "1.0.0",
        "model_format": "cbm",
        "selected_trial": selection["trial"],
        "source_mlflow_run_id": (
            selection["mlflow_run_id"]
        ),
        "parameters": parameters,
        "features": HISTORY_FEATURES,
        "target": config["target"],
        "decision_threshold": threshold,
        "training_records": len(train),
        "validation_records": len(validation),
        "training_end": str(
            train["target_month"].max().date()
        ),
        "validation_metrics": metrics,
        "dataset_sha256": dataset_hash,
        "model_sha256": sha256_file(model_path),
    }

    metadata_path = (
        models_dir / "model_metadata.json"
    )

    metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    # Verify serialized model prediction parity.
    loaded_model = CatBoostClassifier()
    loaded_model.load_model(str(model_path))

    restored_probabilities = (
        loaded_model.predict_proba(X_val)[:, 1]
    )

    np.testing.assert_allclose(
        probabilities,
        restored_probabilities,
        rtol=0,
        atol=1e-10,
    )

    print("=" * 65)
    print("PRODUCTION MODEL TRAINING COMPLETE")
    print("=" * 65)

    print(json.dumps(metadata, indent=2))

    print("\nModel saved:", model_path)
    print("Metadata saved:", metadata_path)
    print("Model serialization verification: PASSED")
    print("Final evaluation set not used.")


if __name__ == "__main__":
    main()
