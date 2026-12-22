
import hashlib
import joblib
import mlflow
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    ParameterGrid
)
from sklearn.metrics import (
    make_scorer,
    precision_score,
    recall_score,
    f1_score
)

from src.preprocess import build_preprocessor

from src.config import (
    SPLITS_DIR,
    MODEL_FILE,
    REPORTS_DIR,
    FEATURES,
    TARGET,
    RANDOM_STATE,
    EXPERIMENT_NAME
)


def train_model():

    # Load training dataset only
    train_file = SPLITS_DIR / "train.csv"

    train_df = pd.read_csv(train_file)

    X_train = train_df[FEATURES]
    y_train = train_df[TARGET]

    # Complete preprocessing and classification pipeline
    pipeline = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", RandomForestClassifier(
            random_state=RANDOM_STATE,
            n_jobs=1
        ))
    ])

    # Hyperparameter combinations
    param_grid = {
        "classifier__n_estimators": [100, 200],
        "classifier__max_depth": [10, None],
        "classifier__min_samples_split": [2, 5],
        "classifier__min_samples_leaf": [1, 2],
        "classifier__max_features": ["sqrt", "log2"],
        "classifier__class_weight": [None, "balanced"]
    }

    # Evaluation metrics
    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(
            precision_score, zero_division=0
        ),
        "recall": make_scorer(
            recall_score, zero_division=0
        ),
        "f1": make_scorer(
            f1_score, zero_division=0
        ),
        "roc_auc": "roc_auc",
        "average_precision": "average_precision"
    }

    # Stratified cross-validation
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring=scoring,
        refit="f1",
        cv=cv,
        n_jobs=2,
        verbose=2,
        error_score="raise"
    )

    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(
        run_name="RandomForest_GridSearch"
    ):

        mlflow.log_params({
            "model": "RandomForestClassifier",
            "cv_folds": 5,
            "total_combinations": len(ParameterGrid(param_grid)),
            "selection_metric": "f1",
            "random_state": RANDOM_STATE,
            "training_records": len(X_train),
            "input_features": len(FEATURES),
            "training_data_sha256": hashlib.sha256(
                train_file.read_bytes()
            ).hexdigest()
        })

        # Train and evaluate all combinations
        grid_search.fit(X_train, y_train)

        results = pd.DataFrame(grid_search.cv_results_)

        # Log every hyperparameter combination
        for i, row in results.iterrows():

            with mlflow.start_run(
                run_name=f"RF_Trial_{i + 1:03d}",
                nested=True
            ):

                mlflow.log_params(row["params"])

                for metric in scoring:

                    mlflow.log_metric(
                        f"cv_mean_{metric}",
                        float(row[f"mean_test_{metric}"])
                    )

                    mlflow.log_metric(
                        f"cv_std_{metric}",
                        float(row[f"std_test_{metric}"])
                    )

                mlflow.log_metric(
                    "cv_rank_f1",
                    int(row["rank_test_f1"])
                )

                mlflow.log_metric(
                    "mean_fit_time_seconds",
                    float(row["mean_fit_time"])
                )

        # Record best model details in parent run
        mlflow.log_params(grid_search.best_params_)

        mlflow.log_metric(
            "best_cv_f1",
            grid_search.best_score_
        )

        # Save detailed tuning results
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)

        results_file = REPORTS_DIR / "grid_search_results.csv"

        results.to_csv(results_file, index=False)

        mlflow.log_artifact(str(results_file))

        # Save complete fitted pipeline
        MODEL_FILE.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        joblib.dump(
            grid_search.best_estimator_,
            MODEL_FILE
        )

        mlflow.log_artifact(
            str(MODEL_FILE),
            artifact_path="model"
        )

        print("\nBest parameters:")
        print(grid_search.best_params_)

        print("\nBest cross-validation F1-score:")
        print(grid_search.best_score_)

        print("\nModel saved:", MODEL_FILE)

        print("Parent MLflow run ID:")
        print(mlflow.active_run().info.run_id)

    return grid_search.best_estimator_


if __name__ == "__main__":
    train_model()
