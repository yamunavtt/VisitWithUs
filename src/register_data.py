
import mlflow

from src.config import (
    DATA_FILE,
    TARGET,
    EXPERIMENT_NAME,
    REPORTS_DIR
)

from src.validate_data import validate_data


def register_data():

    df, report = validate_data()

    mlflow.set_experiment(EXPERIMENT_NAME)

    dataset = mlflow.data.from_pandas(
        df,
        source=str(DATA_FILE),
        targets=TARGET,
        name="VisitWithUs_Raw_Dataset"
    )

    with mlflow.start_run(run_name="Data_Registration"):

        mlflow.set_tag("pipeline_stage", "data_registration")
        mlflow.set_tag("validation_status", report["status"])

        mlflow.log_param("dataset_name", DATA_FILE.name)
        mlflow.log_param("dataset_sha256", report["sha256"])
        mlflow.log_param("target_variable", TARGET)

        mlflow.log_metrics({
            "total_records": report["rows"],
            "total_columns": report["columns"],
            "missing_values": report["missing_values"],
            "duplicate_rows": report["duplicate_rows"]
        })

        mlflow.log_input(dataset, context="raw")

        mlflow.log_artifact(
            str(REPORTS_DIR / "data_validation.json"),
            artifact_path="data_validation"
        )

        print("Dataset registered successfully")
        print("Run ID:", mlflow.active_run().info.run_id)


if __name__ == "__main__":
    register_data()
