
import os
import json
import hashlib
import joblib
import mlflow
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay
)

from src.config import (
    MODEL_FILE,
    SPLITS_DIR,
    REPORTS_DIR,
    FEATURES,
    TARGET,
    EXPERIMENT_NAME
)


def evaluate_model():

    # Load the previously trained pipeline
    model = joblib.load(MODEL_FILE)

    # Load independent test dataset
    test_file = SPLITS_DIR / "test.csv"
    test_df = pd.read_csv(test_file)

    X_test = test_df[FEATURES]
    y_test = test_df[TARGET]

    # Generate predictions and probabilities
    y_pred = model.predict(X_test)

    positive_index = list(model.classes_).index(1)

    y_prob = model.predict_proba(
        X_test
    )[:, positive_index]

    # Calculate evaluation metrics
    metrics = {
        "test_accuracy": accuracy_score(y_test, y_pred),
        "test_precision": precision_score(
            y_test, y_pred, zero_division=0
        ),
        "test_recall": recall_score(
            y_test, y_pred, zero_division=0
        ),
        "test_f1": f1_score(
            y_test, y_pred, zero_division=0
        ),
        "test_roc_auc": roc_auc_score(y_test, y_prob),
        "test_average_precision": average_precision_score(
            y_test, y_prob
        ),
        "majority_baseline_accuracy": float(
            (y_test == 0).mean()
        )
    }

    metrics = {
        key: float(value)
        for key, value in metrics.items()
    }

    # Confusion matrix
    cm = confusion_matrix(
        y_test, y_pred, labels=[0, 1]
    )

    # Classification report
    report = classification_report(
        y_test,
        y_pred,
        output_dict=True,
        zero_division=0
    )

    print("\nModel evaluation metrics:")

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    print("\nConfusion matrix:")
    print(cm)

    print("\nClassification report:")
    print(classification_report(
        y_test, y_pred, zero_division=0
    ))

    # Create evaluation report directory
    evaluation_dir = REPORTS_DIR / "evaluation"

    evaluation_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save evaluation results
    evaluation_report = {
        "metrics": metrics,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "test_records": len(test_df),
        "model_sha256": hashlib.sha256(
            MODEL_FILE.read_bytes()
        ).hexdigest(),
        "test_data_sha256": hashlib.sha256(
            test_file.read_bytes()
        ).hexdigest()
    }

    report_file = evaluation_dir / "model_evaluation.json"

    report_file.write_text(
        json.dumps(evaluation_report, indent=4),
        encoding="utf-8"
    )

    # Generate confusion matrix plot
    fig, ax = plt.subplots(figsize=(6, 5))

    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Not Purchased", "Purchased"]
    ).plot(ax=ax, cmap="Blues")

    ax.set_title("Random Forest Confusion Matrix")

    fig.savefig(
        evaluation_dir / "confusion_matrix.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    # Generate ROC curve
    fig, ax = plt.subplots(figsize=(6, 5))

    RocCurveDisplay.from_predictions(
        y_test, y_prob, ax=ax
    )

    ax.plot([0, 1], [0, 1], "--", color="gray")

    ax.set_title("Random Forest ROC Curve")

    fig.savefig(
        evaluation_dir / "roc_curve.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    # Generate Precision-Recall curve
    fig, ax = plt.subplots(figsize=(6, 5))

    PrecisionRecallDisplay.from_predictions(
        y_test, y_prob, ax=ax
    )

    ax.set_title("Random Forest Precision-Recall Curve")

    fig.savefig(
        evaluation_dir / "precision_recall_curve.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    # Log evaluation results to MLflow
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(
        run_name="RandomForest_Test_Evaluation"
    ):

        mlflow.set_tag(
            "pipeline_stage", "model_evaluation"
        )

        mlflow.log_param(
            "training_run_id",
            os.environ.get("TRAINING_RUN_ID", "unknown")
        )

        mlflow.log_param(
            "test_records", len(test_df)
        )

        mlflow.log_metrics(metrics)

        mlflow.log_artifacts(
            str(evaluation_dir),
            artifact_path="evaluation"
        )

        print("\nEvaluation MLflow run ID:")
        print(mlflow.active_run().info.run_id)

    print("\nModel evaluation completed successfully")


if __name__ == "__main__":
    evaluate_model()
