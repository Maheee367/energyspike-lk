
"""Tune advanced ML classifiers using chronological validation."""

import hashlib
import json
import time

import mlflow
import numpy as np
import pandas as pd

from sklearn.metrics import precision_recall_curve

from src.data import PROJECT_ROOT, load_config
from src.features import HISTORY_FEATURES
from src.metrics import evaluate_predictions
from src.models import build_models
from src.tracking import initialize_tracking


SEARCH_SPACES = {
    "catboost": [
        {},
        {
            "depth": 3,
            "iterations": 300,
            "learning_rate": 0.05,
            "l2_leaf_reg": 5,
        },
        {
            "depth": 4,
            "iterations": 300,
            "learning_rate": 0.05,
            "l2_leaf_reg": 5,
        },
        {
            "depth": 4,
            "iterations": 500,
            "learning_rate": 0.03,
            "l2_leaf_reg": 10,
        },
        {
            "depth": 5,
            "iterations": 300,
            "learning_rate": 0.05,
            "l2_leaf_reg": 10,
        },
        {
            "depth": 5,
            "iterations": 500,
            "learning_rate": 0.03,
            "l2_leaf_reg": 15,
        },
        {
            "depth": 6,
            "iterations": 250,
            "learning_rate": 0.03,
            "l2_leaf_reg": 15,
        },
    ],

    "lightgbm": [
        {},
        {
            "num_leaves": 7,
            "max_depth": 3,
            "n_estimators": 300,
            "learning_rate": 0.05,
            "min_child_samples": 100,
            "reg_lambda": 5,
        },
        {
            "num_leaves": 15,
            "max_depth": 4,
            "n_estimators": 300,
            "learning_rate": 0.05,
            "min_child_samples": 100,
            "reg_lambda": 5,
        },
        {
            "num_leaves": 15,
            "max_depth": 4,
            "n_estimators": 500,
            "learning_rate": 0.03,
            "min_child_samples": 200,
            "reg_lambda": 10,
        },
        {
            "num_leaves": 31,
            "max_depth": 5,
            "n_estimators": 250,
            "learning_rate": 0.03,
            "min_child_samples": 200,
            "reg_lambda": 10,
        },
        {
            "num_leaves": 7,
            "max_depth": 3,
            "n_estimators": 500,
            "learning_rate": 0.03,
            "min_child_samples": 50,
            "reg_lambda": 2,
        },
        {
            "num_leaves": 15,
            "max_depth": 5,
            "n_estimators": 200,
            "learning_rate": 0.05,
            "min_child_samples": 150,
            "reg_lambda": 15,
        },
    ],

    "gradient_boosting": [
        {},
        {
            "max_depth": 2,
            "n_estimators": 200,
            "learning_rate": 0.05,
            "min_samples_leaf": 50,
        },
        {
            "max_depth": 3,
            "n_estimators": 300,
            "learning_rate": 0.03,
            "min_samples_leaf": 50,
        },
    ],
}


def find_best_threshold(y_true, probabilities):
    """Find the threshold that maximizes validation F1."""

    precision, recall, thresholds = precision_recall_curve(
        y_true,
        probabilities,
    )

    # The final precision-recall point has no threshold.
    precision = precision[:-1]
    recall = recall[:-1]

    f1_scores = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) > 0,
    )

    best_indices = np.flatnonzero(
        f1_scores == f1_scores.max()
    )

    # Prefer the higher threshold if multiple values tie.
    best_index = best_indices[-1]

    return float(thresholds[best_index])


def main():

    config = load_config()

    dataset_path = (
        PROJECT_ROOT
        / config["data"]["processed_dir"]
        / "historical_features.parquet"
    )

    target = config["target"]["name"]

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

    assert len(train) > 0
    assert len(validation) > 0

    assert (
        train["target_month"].max()
        < validation["target_month"].min()
    )

    X_train = train[HISTORY_FEATURES]
    y_train = train[target].astype(int)

    X_val = validation[HISTORY_FEATURES]
    y_val = validation[target].astype(int)

    initialize_tracking()

    experiment_name = (
        config["tracking"]["experiment_name"]
        + "-tuning"
    )

    mlflow.set_experiment(experiment_name)

    dataset_hash = hashlib.sha256(
        dataset_path.read_bytes()
    ).hexdigest()

    results = []
    best_advanced = None
    best_advanced_model = None

    total_trials = sum(
        len(trials)
        for trials in SEARCH_SPACES.values()
    )

    trial_number = 0

    for family, trials in SEARCH_SPACES.items():

        for index, overrides in enumerate(
            trials, start=1
        ):

            trial_number += 1

            run_name = f"{family}_trial_{index:02d}"

            print(
                f"\n[{trial_number}/{total_trials}] "
                f"{run_name}"
            )

            model = build_models(config)[family]
            model.set_params(**overrides)

            with mlflow.start_run(
                run_name=run_name
            ) as run:

                parameters = {
                    key: value
                    for key, value
                    in model.get_params().items()
                    if isinstance(
                        value,
                        (str, int, float, bool, type(None)),
                    )
                }

                mlflow.log_params({
                    f"model__{key}": str(value)
                    for key, value in parameters.items()
                })

                mlflow.log_params({
                    "model_family": family,
                    "trial": index,
                    "dataset_sha256": dataset_hash,
                    "train_rows": len(train),
                    "validation_rows": len(validation),
                })

                start = time.perf_counter()

                model.fit(X_train, y_train)

                train_prob = model.predict_proba(
                    X_train
                )[:, 1]

                val_prob = model.predict_proba(
                    X_val
                )[:, 1]

                train_metrics = evaluate_predictions(
                    y_train,
                    train_prob,
                    threshold=0.5,
                )

                val_metrics = evaluate_predictions(
                    y_val,
                    val_prob,
                    threshold=0.5,
                )

                runtime = time.perf_counter() - start

                train_ap = train_metrics[
                    "average_precision"
                ]

                val_ap = val_metrics[
                    "average_precision"
                ]

                record = {
                    "model": family,
                    "trial": index,
                    "train_ap": float(train_ap),
                    "validation_ap": float(val_ap),
                    "ap_gap": float(train_ap - val_ap),
                    "validation_roc_auc": float(
                        val_metrics["roc_auc"]
                    ),
                    "validation_f1_at_0_5": float(
                        val_metrics["f1"]
                    ),
                    "runtime_seconds": runtime,
                    "parameters": json.dumps(
                        parameters,
                        sort_keys=True,
                    ),
                    "mlflow_run_id": run.info.run_id,
                }

                results.append(record)

                mlflow.log_metrics({
                    "train_ap": train_ap,
                    "validation_ap": val_ap,
                    "ap_gap": train_ap - val_ap,
                    "validation_roc_auc": (
                        val_metrics["roc_auc"]
                    ),
                    "validation_f1_at_0_5": (
                        val_metrics["f1"]
                    ),
                    "runtime_seconds": runtime,
                })

                print(
                    f"Train AP: {train_ap:.4f} | "
                    f"Validation AP: {val_ap:.4f} | "
                    f"Gap: {train_ap - val_ap:.4f}"
                )

                if family in {"catboost", "lightgbm"}:

                    if (
                        best_advanced is None
                        or val_ap >
                        best_advanced["validation_ap"]
                    ):

                        best_advanced = {
                            **record,
                            "overrides": overrides.copy(),
                        }

                        best_advanced_model = model

    comparison = pd.DataFrame(results)

    comparison = comparison.sort_values(
        "validation_ap",
        ascending=False,
    ).reset_index(drop=True)

    # Optimize the classification threshold only
    # after selecting the advanced model by AP.
    probabilities = (
        best_advanced_model.predict_proba(X_val)[:, 1]
    )

    threshold = find_best_threshold(
        y_val,
        probabilities,
    )

    optimized_metrics = evaluate_predictions(
        y_val,
        probabilities,
        threshold=threshold,
    )

    best_advanced["optimized_threshold"] = threshold
    best_advanced["optimized_validation_metrics"] = (
        optimized_metrics
    )
    best_advanced["dataset_sha256"] = dataset_hash

    reports = PROJECT_ROOT / "reports"
    reports.mkdir(exist_ok=True)

    comparison.to_csv(
        reports / "tuning_results.csv",
        index=False,
    )

    selection_path = (
        reports / "tuning_selection.json"
    )

    selection_path.write_text(
        json.dumps(
            best_advanced,
            indent=2,
        ),
        encoding="utf-8",
    )

    with mlflow.start_run(
        run_name="selected-advanced-model"
    ):

        mlflow.log_params({
            "selected_model": best_advanced["model"],
            "selected_trial": best_advanced["trial"],
            "source_run_id": (
                best_advanced["mlflow_run_id"]
            ),
            "optimized_threshold": threshold,
            "dataset_sha256": dataset_hash,
        })

        mlflow.log_metrics({
            f"validation_{key}": float(value)
            for key, value in optimized_metrics.items()
        })

        mlflow.log_artifact(str(selection_path))

    print("\n" + "=" * 65)
    print("HYPERPARAMETER TUNING RESULTS")
    print("=" * 65)

    print(
        comparison[
            [
                "model",
                "trial",
                "train_ap",
                "validation_ap",
                "ap_gap",
                "validation_roc_auc",
                "validation_f1_at_0_5",
            ]
        ].round(4).to_string(index=False)
    )

    print("\nSELECTED ADVANCED MODEL")

    print(
        json.dumps(
            best_advanced,
            indent=2,
        )
    )

    print(
        "\nFinal evaluation data not used during tuning."
    )


if __name__ == "__main__":
    main()
