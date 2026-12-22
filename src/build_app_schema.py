
import json
import pandas as pd

from src.config import (
    SPLITS_DIR,
    MODEL_FILE,
    FEATURES,
    NUMERICAL_FEATURES
)


def build_app_schema():

    df = pd.read_csv(SPLITS_DIR / "train.csv")

    continuous = [
        "Age",
        "DurationOfPitch",
        "MonthlyIncome"
    ]

    schema = {
        "numeric": {},
        "options": {}
    }

    for col in FEATURES:

        if col in continuous:

            schema["numeric"][col] = {
                "min": float(df[col].min()),
                "max": float(df[col].max()),
                "default": float(df[col].median())
            }

        else:

            schema["options"][col] = sorted(
                df[col].dropna().unique().tolist()
            )

    # Validate existing product-designation relationship
    mapping = (
        df.groupby("Designation")["ProductPitched"]
        .agg(lambda x: sorted(set(x.dropna())))
    )

    if any(len(values) != 1 for values in mapping):
        raise ValueError("Product-designation mapping is not unique")

    schema["designation_product_map"] = {
        key: values[0]
        for key, values in mapping.items()
    }

    schema_file = MODEL_FILE.with_name("app_schema.json")

    schema_file.write_text(
        json.dumps(schema, indent=4),
        encoding="utf-8"
    )

    print("Application schema created:", schema_file)


if __name__ == "__main__":
    build_app_schema()
