
"""Compare ML models using chronological validation and MLflow."""

import hashlib
import time

import mlflow
import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
)

from src.data import PROJECT_ROOT, load_config
from src.features import HISTORY_FEATURES
from src.metrics import evaluate_predictions
from src.models import build_models
from src.tracking import initialize_tracking


def evaluate_persistence(X, y, config):
    """Evaluate a simple historical consumption forecasting rule."""

    average = X["rolling_mean_3"]

    threshold = np.maximum(
        average * (
            1 + config["target"]["relative_increase"]
        ),
        average + config["target"]["absolute_increase_kwh"],
    )

    # Assume the previous month's consumption persists.
    margin = (X["lag_1"] - threshold).to_numpy()

    predictions = (margin >= 0).astype(float)

    metrics = evaluate_predictions(
        y,
        predictions,
        threshold=0.5,
    )

    # Ranking metrics use the continuous consumption margin.
    metrics["average_precision"] = float(
        average_precision_score(y, margin)
    )

    metrics["roc_auc"] = float(
        roc_auc_score(y, margin)
    )

    # The margin is not a probability.
    metrics.pop("brier_score", None)
    metrics["threshold"] = 0.0

    return metrics


def main():

    config = load_config()

    dataset_path = (
        PROJECT_ROOT
        / config["data"]["processed_dir"]
        / "historical_features.parquet"
    )

    target = config["target"]["name"]

    # Load development observations only.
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

    train = data.loc[
        data["split"] == "train"
    ].copy()

    validation = data.loc[
        data["split"] == "validation"
    ].copy()

    # Verify chronological separation.
    assert len(train) > 0
    assert len(validation) > 0

    assert (
        train["target_month"].max()
        < validation["target_month"].min()
    )

    # Explicit feature selection prevents leakage.
    X_train = train[HISTORY_FEATURES]
    y_train = train[target].astype(int)

    X_val = validation[HISTORY_FEATURES]
    y_val = validation[target].astype(int)

    assert np.isfinite(X_train.to_numpy()).all()
    assert np.isfinite(X_val.to_numpy()).all()

    assert set(y_train.unique()) == {0, 1}
    assert set(y_val.unique()) == {0, 1}

    print("=" * 65)
    print("ENERGYSPIKE LK — MODEL DEVELOPMENT")
    print("=" * 65)

    print("Training observations:", len(X_train))
    print("Validation observations:", len(X_val))
    print("Number of features:", len(HISTORY_FEATURES))

    print(
        "Training positive rate:",
        round(float(y_train.mean()), 4),
    )

    print(
        "Validation positive rate:",
        round(float(y_val.mean()), 4),
    )

    print("\nInitializing MLflow...")

    initialize_tracking()

    dataset_hash = hashlib.sha256(
        dataset_path.read_bytes()
    ).hexdigest()

    models = {
        "persistence_rule": None,
        **build_models(config),
    }

    results = []

    for name, model in models.items():

        print("\n" + "-" * 65)
        print("Evaluating:", name)
        print("-" * 65)

        with mlflow.start_run(run_name=name) as run:

            mlflow.log_params({
                "model_family": name,
                "training_records": len(X_train),
                "validation_records": len(X_val),
                "feature_count": len(HISTORY_FEATURES),
                "dataset_sha256": dataset_hash,
                "project_seed": config["project"]["random_state"],
            })

            start = time.perf_counter()

            if model is None:

                train_metrics = evaluate_persistence(
                    X_train,
                    y_train,
                    config,
                )

                val_metrics = evaluate_persistence(
                    X_val,
                    y_val,
                    config,
                )

                mlflow.log_param(
                    "score_type",
                    "consumption_margin_kwh",
                )

            else:

                model.fit(X_train, y_train)

                train_probabilities = model.predict_proba(
                    X_train
                )[:, 1]

                val_probabilities = model.predict_proba(
                    X_val
                )[:, 1]

                train_metrics = evaluate_predictions(
                    y_train,
                    train_probabilities,
                    threshold=0.5,
                )

                val_metrics = evaluate_predictions(
                    y_val,
                    val_probabilities,
                    threshold=0.5,
                )

                mlflow.log_param(
                    "score_type",
                    "positive_class_probability",
                )

                model_params = {
                    f"model__{key}": str(value)
                    for key, value in model.get_params().items()
                    if isinstance(
                        value,
                        (str, int, float, bool, type(None)),
                    )
                }

                mlflow.log_params(model_params)

            runtime = time.perf_counter() - start

            mlflow.log_metrics({
                f"train_{key}": float(value)
                for key, value in train_metrics.items()
            })

            mlflow.log_metrics({
                f"val_{key}": float(value)
                for key, value in val_metrics.items()
            })

            mlflow.log_metric(
                "runtime_seconds",
                runtime,
            )

            results.append({
                "model": name,
                "train_ap": train_metrics[
                    "average_precision"
                ],
                **val_metrics,
                "runtime_seconds": runtime,
                "mlflow_run_id": run.info.run_id,
            })

            print(
                "Training AP:",
                round(
                    train_metrics["average_precision"],
                    4,
                ),
            )

            print(
                "Validation AP:",
                round(
                    val_metrics["average_precision"],
                    4,
                ),
            )

            print(
                "Validation ROC-AUC:",
                round(
                    val_metrics["roc_auc"],
                    4,
                ),
            )

            print(
                "Validation F1:",
                round(val_metrics["f1"], 4),
            )

    comparison = pd.DataFrame(results)

    comparison["ap_generalization_gap"] = (
        comparison["train_ap"]
        - comparison["average_precision"]
    )

    comparison = comparison.sort_values(
        "average_precision",
        ascending=False,
    ).reset_index(drop=True)

    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(exist_ok=True)

    output_path = (
        reports_dir / "experiment_comparison.csv"
    )

    comparison.to_csv(
        output_path,
        index=False,
    )

    print("\n" + "=" * 65)
    print("VALIDATION MODEL COMPARISON")
    print("=" * 65)

    display_columns = [
        "model",
        "train_ap",
        "average_precision",
        "ap_generalization_gap",
        "roc_auc",
        "precision",
        "recall",
        "f1",
        "runtime_seconds",
    ]

    print(
        comparison[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nResults saved to:", output_path)

    print(
        "\nHighest validation AP:",
        comparison.iloc[0]["model"],
    )

    print(
        "\nFinal evaluation data not used in these experiments."
    )


if __name__ == "__main__":
    main()
