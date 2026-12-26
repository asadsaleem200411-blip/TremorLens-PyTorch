from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "development.csv"

FEATURE_COLUMNS = [
    "geo_x",
    "geo_y",
    "geo_z",
    "magnitude",
    "mag_type",
]

TARGET_COLUMN = "depth_km"
SPLIT_YEAR = 2015


def load_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load and validate the Project 3 development dataset."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)

    required_columns = FEATURE_COLUMNS + [
        TARGET_COLUMN,
        "event_year",
        "event_id",
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Dataset is missing required columns: {missing_columns}"
        )

    if df[required_columns].isnull().any().any():
        raise ValueError("Required dataset columns contain missing values.")

    if not df["event_year"].between(2000, 2017).all():
        raise ValueError("Development dataset contains unexpected years.")

    return df


def prepare_features(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Select model input features and the earthquake depth target."""
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()

    return X, y


def chronological_split(
    df: pd.DataFrame,
    split_year: int = SPLIT_YEAR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Use earlier years for training and later years for validation."""
    train_df = df[df["event_year"] < split_year].copy()
    validation_df = df[df["event_year"] >= split_year].copy()

    if train_df.empty or validation_df.empty:
        raise ValueError("Training or validation partition is empty.")

    if train_df["event_year"].max() >= validation_df["event_year"].min():
        raise ValueError("Chronological split is invalid.")

    if set(train_df["event_id"]) & set(validation_df["event_id"]):
        raise ValueError("Event IDs overlap between partitions.")

    return train_df, validation_df
