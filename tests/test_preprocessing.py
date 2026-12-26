import unittest

import numpy as np
import pandas as pd

from src.preprocessing import (
    build_preprocessor,
    fit_preprocessor,
    transform_features,
)


class TestPreprocessing(unittest.TestCase):

    def setUp(self):
        self.X_train = pd.DataFrame({
            "geo_x": [0.1, 0.2, 0.3, 0.4],
            "geo_y": [0.2, 0.3, 0.4, 0.5],
            "geo_z": [0.3, 0.4, 0.5, 0.6],
            "magnitude": [3.0, 4.0, 5.0, 6.0],
            "mag_type": ["mb", "mw", "mb", "mww"],
        })

        self.X_validation = pd.DataFrame({
            "geo_x": [0.5, 0.6],
            "geo_y": [0.6, 0.7],
            "geo_z": [0.7, 0.8],
            "magnitude": [4.5, 5.5],
            "mag_type": ["mb", "unknown_type"],
        })

    def test_preprocessing_output(self):
        preprocessor = build_preprocessor()
        X_train = fit_preprocessor(preprocessor, self.X_train)

        self.assertEqual(X_train.shape[0], 4)
        self.assertEqual(X_train.dtype, np.float32)
        self.assertTrue(np.isfinite(X_train).all())

    def test_validation_uses_same_feature_count(self):
        preprocessor = build_preprocessor()

        X_train = fit_preprocessor(preprocessor, self.X_train)
        X_validation = transform_features(
            preprocessor,
            self.X_validation,
        )

        self.assertEqual(
            X_train.shape[1],
            X_validation.shape[1],
        )

        self.assertEqual(X_validation.shape[0], 2)
        self.assertTrue(np.isfinite(X_validation).all())

    def test_unknown_category_is_supported(self):
        preprocessor = build_preprocessor()
        fit_preprocessor(preprocessor, self.X_train)

        X_validation = transform_features(
            preprocessor,
            self.X_validation,
        )

        self.assertEqual(X_validation.shape[0], 2)


if __name__ == "__main__":
    unittest.main()
