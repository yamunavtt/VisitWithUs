
import hashlib
import io
import json
import pandas as pd

from src.config import (
    DATA_FILE,
    FEATURES,
    TARGET,
    BINARY_FEATURES,
    CATEGORY_MAPPINGS,
    REPORTS_DIR
)


def validate_data():

    raw_bytes = DATA_FILE.read_bytes()
    df = pd.read_csv(io.BytesIO(raw_bytes))

    errors = []
    warnings = []

    required_columns = FEATURES + [TARGET, "CustomerID"]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        errors.append(f"Missing columns: {missing_columns}")

    if df.empty:
        errors.append("Dataset is empty")

    missing_values = int(df.isnull().sum().sum())
    duplicate_rows = int(df.duplicated().sum())

    if missing_values:
        warnings.append("Missing values detected")

    if duplicate_rows:
        warnings.append("Duplicate rows detected")

    # Validate target
    target_distribution = {}

    if TARGET in df.columns:

        if df[TARGET].isna().any():
            errors.append("Missing target values")

        if set(df[TARGET].dropna().unique()) != {0, 1}:
            errors.append("Target must contain both classes 0 and 1")

        target_distribution = {
            str(k): int(v)
            for k, v in df[TARGET].value_counts().items()
        }

    # Validate customer identifiers
    if "CustomerID" in df.columns:

        if df["CustomerID"].isna().any():
            errors.append("Missing customer IDs")

        if df.drop_duplicates()["CustomerID"].duplicated().any():
            errors.append("Conflicting or repeated customer IDs")

    # Validate binary features
    for col in BINARY_FEATURES:
        if col in df.columns:
            if not df[col].dropna().isin([0, 1]).all():
                errors.append(f"Invalid binary values: {col}")

    # Identify non-standard categorical labels
    category_issues = {}

    for col, mapping in CATEGORY_MAPPINGS.items():
        if col in df.columns:

            count = int(
                df[col].astype("string")
                .str.strip()
                .isin(mapping.keys()).sum()
            )

            category_issues[col] = count

            if count:
                warnings.append(
                    f"{col}: {count} labels require standardization"
                )

    status = (
        "FAILED" if errors else
        "PASSED_WITH_WARNINGS" if warnings else
        "PASSED"
    )

    report = {
        "dataset": DATA_FILE.name,
        "sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_values": missing_values,
        "duplicate_rows": duplicate_rows,
        "target_distribution": target_distribution,
        "category_issues": category_issues,
        "status": status,
        "errors": errors,
        "warnings": warnings
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    report_path = REPORTS_DIR / "data_validation.json"

    report_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print(json.dumps(report, indent=4))

    if errors:
        raise ValueError("Dataset validation failed")

    return df, report


if __name__ == "__main__":
    validate_data()
