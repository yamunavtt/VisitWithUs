
import json
import pandas as pd

from src.config import (
    FEATURES,
    TARGET,
    CATEGORICAL_FEATURES,
    CATEGORY_MAPPINGS,
    SPLITS_DIR,
    REPORTS_DIR
)

from src.validate_data import validate_data


def clean_data():

    df, validation_report = validate_data()

    original_rows = len(df)

    # Remove exact duplicate records
    df = df.drop_duplicates().copy()

    # Standardize whitespace and blank values
    for col in CATEGORICAL_FEATURES:

        df[col] = (
            df[col]
            .astype("string")
            .str.strip()
            .replace("", pd.NA)
        )

    # Standardize known categorical inconsistencies
    for col, mapping in CATEGORY_MAPPINGS.items():

        df[col] = df[col].replace(mapping)

    # Retain only model features and target
    df_clean = df[FEATURES + [TARGET]].copy()

    # Create output directory
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    output_file = SPLITS_DIR / "tourism_cleaned.csv"

    df_clean.to_csv(output_file, index=False)

    # Generate cleaning report
    report = {
        "source_dataset_sha256": validation_report["sha256"],
        "original_rows": original_rows,
        "cleaned_rows": len(df_clean),
        "duplicates_removed": original_rows - len(df_clean),
        "remaining_missing_values": int(
            df_clean.isnull().sum().sum()
        ),
        "number_of_features": len(FEATURES),
        "total_columns": len(df_clean.columns),
        "standardized_labels": validation_report["category_issues"]
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    (REPORTS_DIR / "data_cleaning.json").write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print(json.dumps(report, indent=4))
    print("Cleaned dataset saved:", output_file)

    return df_clean


if __name__ == "__main__":
    clean_data()
