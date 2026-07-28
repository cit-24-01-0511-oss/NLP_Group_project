from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "spam.csv"


def load_dataset() -> pd.DataFrame:
    """Load the SMS dataset using a compatible text encoding."""

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    try:
        dataframe = pd.read_csv(
            DATASET_PATH,
            encoding="utf-8"
        )
    except UnicodeDecodeError:
        dataframe = pd.read_csv(
            DATASET_PATH,
            encoding="latin-1"
        )

    return dataframe


def standardize_columns(
    dataframe: pd.DataFrame
) -> pd.DataFrame:
    """Convert supported column formats into label and message."""

    if {"v1", "v2"}.issubset(dataframe.columns):
        dataframe = dataframe[
            ["v1", "v2"]
        ].copy()

        dataframe.columns = [
            "label",
            "message"
        ]

    elif {"Category", "Message"}.issubset(
        dataframe.columns
    ):
        dataframe = dataframe[
            ["Category", "Message"]
        ].copy()

        dataframe.columns = [
            "label",
            "message"
        ]

    elif {"label", "message"}.issubset(
        dataframe.columns
    ):
        dataframe = dataframe[
            ["label", "message"]
        ].copy()

    else:
        raise ValueError(
            "Unsupported dataset columns: "
            f"{dataframe.columns.tolist()}"
        )

    return dataframe


def main() -> None:
    dataframe = load_dataset()

    print("Dataset path:")
    print(DATASET_PATH)

    print("\nOriginal dataset shape:")
    print(dataframe.shape)

    print("\nOriginal columns:")
    print(dataframe.columns.tolist())

    dataframe = standardize_columns(
        dataframe
    )

    print("\nStandardized columns:")
    print(dataframe.columns.tolist())

    print("\nFirst five records:")
    print(dataframe.head())

    print("\nClass distribution:")
    print(dataframe["label"].value_counts())

    print("\nMissing values:")
    print(dataframe.isnull().sum())

    print("\nDuplicate messages:")
    print(dataframe["message"].duplicated().sum())


if __name__ == "__main__":
    main()
    
