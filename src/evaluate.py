
"""Evaluate the frozen production model and comparison models."""

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from catboost import CatBoostClassifier, Pool

from sklearn.metrics import (
    ConfusionMatrixDisplay,
    precision_recall_curve,
)

from src.data import PROJECT_ROOT, load_config
from src.features import HISTORY_FEATURES
from src.metrics import evaluate_predictions
from src.models import build_models
from src.experiments import evaluate_persistence
from src.train import sha256_file
from src.tune import find_best_threshold


def main():

    config = load_config()

    models_dir = PROJECT_ROOT / "models"
    reports_dir = PROJECT_ROOT / "reports"
    figures_dir = reports_dir / "figures"

    figures_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataset_path = (
        PROJECT_ROOT
        / config["data"]["processed_dir"]
        / "historical_features.parquet"
    )

    metadata = json.loads(
        (models_dir / "model_metadata.json")
        .read_text(encoding="utf-8")
    )

    model_path = models_dir / "model.cbm"

    if sha256_file(dataset_path) != metadata["dataset_sha256"]:
        raise ValueError("Dataset fingerprint mismatch.")

    if sha256_file(model_path) != metadata["model_sha256"]:
        raise ValueError("Model fingerprint mismatch.")

    if metadata["features"] != HISTORY_FEATURES:
        raise ValueError("Feature contract mismatch.")

    target = config["target"]["name"]

    data = pd.read_parquet(
        dataset_path,
        columns=[
            *HISTORY_FEATURES,
            target,
            "split",
            "target_month",
        ],
    ).sort_values("target_month")

    train = data.loc[data["split"] == "train"]
    validation = data.loc[
        data["split"] == "validation"
    ]
    test = data.loc[data["split"] == "test"]

    assert (
        train["target_month"].max()
        < validation["target_month"].min()
    )

    assert (
        validation["target_month"].max()
        < test["target_month"].min()
    )

    X_train = train[HISTORY_FEATURES]
    y_train = train[target].astype(int)

    X_val = validation[HISTORY_FEATURES]
    y_val = validation[target].astype(int)

    X_test = test[HISTORY_FEATURES]
    y_test = test[target].astype(int)

    model = CatBoostClassifier()
    model.load_model(str(model_path))

    threshold = metadata["decision_threshold"]

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    final_metrics = evaluate_predictions(
        y_test,
        probabilities,
        threshold=threshold,
    )

    results = [{
        "model": "catboost_optimized",
        "threshold_strategy": "frozen_validation_f1",
        **final_metrics,
    }]

    # Historical persistence reference.
    results.append({
        "model": "persistence_rule",
        "threshold_strategy": "fixed_consumption_margin",
        **evaluate_persistence(
            X_test,
            y_test,
            config,
        ),
    })

    # Compare all original models on identical records.
    # Each probability threshold is chosen using validation,
    # never using final evaluation labels.
    for name, candidate in build_models(config).items():

        print("Evaluating comparison model:", name)

        candidate.fit(X_train, y_train)

        val_prob = candidate.predict_proba(
            X_val
        )[:, 1]

        test_prob = candidate.predict_proba(
            X_test
        )[:, 1]

        baseline_threshold = find_best_threshold(
            y_val,
            val_prob,
        )

        results.append({
            "model": name,
            "threshold_strategy": "validation_f1",
            **evaluate_predictions(
                y_test,
                test_prob,
                threshold=baseline_threshold,
            ),
        })

    comparison = pd.DataFrame(results)

    comparison = comparison.sort_values(
        "average_precision",
        ascending=False,
    )

    comparison.to_csv(
        reports_dir / "test_comparison.csv",
        index=False,
    )

    # Save final model metrics.
    summary = {
        "model": "catboost_optimized",
        "model_version": metadata["model_version"],
        "threshold": threshold,
        "evaluation_records": len(test),
        "positive_records": int(y_test.sum()),
        "positive_rate": float(y_test.mean()),
        "start_date": str(
            test["target_month"].min().date()
        ),
        "end_date": str(
            test["target_month"].max().date()
        ),
        "metrics": final_metrics,
        "limitations": {
            "prior_exploratory_exposure": True,
            "evaluation_type": (
                "Chronological retrospective evaluation"
            ),
        },
    }

    (reports_dir / "final_metrics.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    # 1. Confusion matrix.
    fig, ax = plt.subplots(figsize=(6, 5))

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        display_labels=["No surge", "Surge"],
        cmap="Blues",
        ax=ax,
        colorbar=False,
    )

    ax.set_title("CatBoost — Final Confusion Matrix")

    fig.tight_layout()

    fig.savefig(
        figures_dir / "final_confusion_matrix.png",
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)

    # 2. Precision-recall curve.
    precision, recall, _ = precision_recall_curve(
        y_test,
        probabilities,
    )

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.plot(
        recall,
        precision,
        linewidth=2,
        label=(
            "CatBoost "
            f"(AP = {final_metrics['average_precision']:.3f})"
        ),
    )

    ax.axhline(
        float(y_test.mean()),
        linestyle="--",
        color="gray",
        label="No-skill reference",
    )

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Final Precision-Recall Curve")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        figures_dir / "final_pr_curve.png",
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)

    # 3. Global SHAP feature importance.
    # CatBoost provides native TreeSHAP calculations.
    sample = X_test.sample(
        n=min(1000, len(X_test)),
        random_state=42,
    )

    shap_values = model.get_feature_importance(
        Pool(sample),
        type="ShapValues",
    )[:, :-1]

    importance = pd.Series(
        np.abs(shap_values).mean(axis=0),
        index=HISTORY_FEATURES,
    ).sort_values()

    fig, ax = plt.subplots(figsize=(8, 6))

    importance.plot.barh(
        ax=ax,
        color="#348c91",
    )

    ax.set_xlabel("Mean absolute SHAP value")
    ax.set_title("CatBoost — Global Feature Importance")

    fig.tight_layout()

    fig.savefig(
        figures_dir / "shap_importance.png",
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("\n" + "=" * 65)
    print("FINAL MODEL EVALUATION")
    print("=" * 65)

    print(json.dumps(summary, indent=2))

    print("\nMODEL COMPARISON")

    print(
        comparison[
            [
                "model",
                "average_precision",
                "roc_auc",
                "precision",
                "recall",
                "f1",
                "threshold",
            ]
        ].round(4).to_string(index=False)
    )

    print("\nAll evaluation artifacts saved.")


if __name__ == "__main__":
    main()
