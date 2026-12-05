
"""Log and register the final EnergySpike production model."""

import json

import mlflow
import mlflow.catboost
import pandas as pd

from catboost import CatBoostClassifier
from mlflow.models import infer_signature

from src.data import PROJECT_ROOT
from src.tracking import initialize_tracking
from src.train import sha256_file


def main():

    models_dir = PROJECT_ROOT / "models"
    reports_dir = PROJECT_ROOT / "reports"

    model_path = models_dir / "model.cbm"
    metadata_path = models_dir / "model_metadata.json"

    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    evaluation = json.loads(
        (reports_dir / "final_metrics.json")
        .read_text(encoding="utf-8")
    )

    if sha256_file(model_path) != metadata["model_sha256"]:
        raise ValueError("Model fingerprint mismatch.")

    model = CatBoostClassifier()
    model.load_model(str(model_path))

    initialize_tracking()

    mlflow.set_experiment(
        "energyspike-production"
    )

    with mlflow.start_run(
        run_name="energyspike-v1.0.0"
    ) as run:

        mlflow.log_params({
            "model_family": metadata["model"],
            "model_version": metadata["model_version"],
            "decision_threshold": metadata["decision_threshold"],
            "selected_trial": metadata["selected_trial"],
            "dataset_sha256": metadata["dataset_sha256"],
            "model_sha256": metadata["model_sha256"],
            "training_records": metadata["training_records"],
            "evaluation_records": evaluation["evaluation_records"],
            **metadata["parameters"],
        })

        mlflow.set_tag(
            "source_tuning_run",
            metadata["source_mlflow_run_id"],
        )

        mlflow.set_tag(
            "prior_exploratory_exposure",
            "true",
        )

        mlflow.log_metrics({
            f"validation_{key}": float(value)
            for key, value in
            metadata["validation_metrics"].items()
        })

        mlflow.log_metrics({
            f"final_{key}": float(value)
            for key, value in
            evaluation["metrics"].items()
        })

        # Log the exact native production artifacts.
        mlflow.log_artifact(
            str(model_path),
            artifact_path="production",
        )

        mlflow.log_artifact(
            str(metadata_path),
            artifact_path="production",
        )

        for filename in [
            "experiment_comparison.csv",
            "tuning_results.csv",
            "tuning_selection.json",
            "final_metrics.json",
            "test_comparison.csv",
        ]:
            mlflow.log_artifact(
                str(reports_dir / filename),
                artifact_path="reports",
            )

        for filename in [
            "final_confusion_matrix.png",
            "final_pr_curve.png",
            "shap_importance.png",
        ]:
            mlflow.log_artifact(
                str(reports_dir / "figures" / filename),
                artifact_path="figures",
            )

        print("Production artifacts logged successfully.")
        print("MLflow run ID:", run.info.run_id)

        # Synthetic input: no original household record
        # is transmitted as a model example.
        example = pd.DataFrame([{
            "lag_1": 110.0,
            "lag_2": 100.0,
            "lag_3": 90.0,
            "rolling_mean_3": 100.0,
            "rolling_std_3": 8.16496580927726,
            "rolling_min_3": 90.0,
            "rolling_max_3": 110.0,
            "recent_change": 10.0,
            "historical_trend": 10.0,
            "zero_count_3": 0,
            "month_sin": 0.0,
            "month_cos": 1.0,
        }])[metadata["features"]]

        signature = infer_signature(
            example,
            model.predict(example),
        )

        try:
            model_info = mlflow.catboost.log_model(
                model,
                name="model",
                registered_model_name="energyspike-lk",
                signature=signature,
                input_example=example,
                await_registration_for=30,
            )

            print("Registered model:", "energyspike-lk")
            print("Model URI:", model_info.model_uri)

            registration_status = "registered"

        except Exception as error:
            print("Model registry operation failed:", error)
            print(
                "Native model and evaluation artifacts "
                "were already logged successfully."
            )

            registration_status = "registry_failed"

        receipt = {
            "run_id": run.info.run_id,
            "experiment_id": run.info.experiment_id,
            "model_name": "energyspike-lk",
            "model_version": metadata["model_version"],
            "registration_status": registration_status,
            "model_sha256": metadata["model_sha256"],
        }

        (reports_dir / "registration_info.json").write_text(
            json.dumps(receipt, indent=2),
            encoding="utf-8",
        )

    print("Production tracking complete.")


if __name__ == "__main__":
    main()
