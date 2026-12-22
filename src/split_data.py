
import pandas as pd

from sklearn.model_selection import train_test_split

from src.config import (
    SPLITS_DIR,
    TARGET,
    TEST_SIZE,
    RANDOM_STATE
)


def split_data():

    df = pd.read_csv(
        SPLITS_DIR / "tourism_cleaned.csv"
    )

    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df[TARGET]
    )

    train_df.to_csv(
        SPLITS_DIR / "train.csv",
        index=False
    )

    test_df.to_csv(
        SPLITS_DIR / "test.csv",
        index=False
    )

    print("Training dataset:", train_df.shape)
    print("Testing dataset:", test_df.shape)

    print("\nTraining class distribution:")
    print(train_df[TARGET].value_counts(normalize=True))

    print("\nTesting class distribution:")
    print(test_df[TARGET].value_counts(normalize=True))

    print("\nTrain-test split completed successfully")

    return train_df, test_df


if __name__ == "__main__":
    split_data()
