import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES = [
    "geo_x",
    "geo_y",
    "geo_z",
    "magnitude",
]

CATEGORICAL_FEATURES = ["mag_type"]


def build_preprocessor() -> ColumnTransformer:
    """Create preprocessing steps for numerical and categorical features."""
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


def fit_preprocessor(
    preprocessor: ColumnTransformer,
    X_train: pd.DataFrame,
) -> np.ndarray:
    """Fit preprocessing on training data and transform it."""
    X_train_processed = preprocessor.fit_transform(X_train)

    return np.asarray(X_train_processed, dtype=np.float32)


def transform_features(
    preprocessor: ColumnTransformer,
    X: pd.DataFrame,
) -> np.ndarray:
    """Transform data using an already fitted preprocessor."""
    X_processed = preprocessor.transform(X)

    return np.asarray(X_processed, dtype=np.float32)
