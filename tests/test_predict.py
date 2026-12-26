
import unittest

import numpy as np
import pandas as pd

from src.predict import EarthquakeDepthPredictor


class TestEarthquakeDepthPredictor(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.predictor = EarthquakeDepthPredictor()

    def test_valid_prediction(self):
        prediction = self.predictor.predict(
            latitude=34.05,
            longitude=-118.25,
            magnitude=4.5,
            mag_type="ml",
        )

        self.assertIsInstance(prediction, float)
        self.assertTrue(np.isfinite(prediction))

    def test_prediction_is_reproducible(self):
        first = self.predictor.predict(
            latitude=34.05,
            longitude=-118.25,
            magnitude=4.5,
            mag_type="ml",
        )

        second = self.predictor.predict(
            latitude=34.05,
            longitude=-118.25,
            magnitude=4.5,
            mag_type="ml",
        )

        self.assertAlmostEqual(first, second, places=6)

    def test_prepare_input_has_expected_columns(self):
        features = self.predictor.prepare_input(
            latitude=34.05,
            longitude=-118.25,
            magnitude=4.5,
            mag_type="ml",
        )

        expected_columns = [
            "geo_x",
            "geo_y",
            "geo_z",
            "magnitude",
            "mag_type",
        ]

        self.assertEqual(list(features.columns), expected_columns)
        self.assertEqual(len(features), 1)

    def test_geographic_features_are_unit_sphere_coordinates(self):
        features = self.predictor.prepare_input(
            latitude=34.05,
            longitude=-118.25,
            magnitude=4.5,
            mag_type="ml",
        )

        coordinates = features[
            ["geo_x", "geo_y", "geo_z"]
        ].to_numpy()[0]

        self.assertAlmostEqual(
            float(np.linalg.norm(coordinates)),
            1.0,
            places=10,
        )

    def test_invalid_latitude(self):
        with self.assertRaises(ValueError):
            self.predictor.predict(
                latitude=91,
                longitude=0,
                magnitude=4.5,
                mag_type="ml",
            )

    def test_invalid_longitude(self):
        with self.assertRaises(ValueError):
            self.predictor.predict(
                latitude=0,
                longitude=181,
                magnitude=4.5,
                mag_type="ml",
            )

    def test_non_finite_magnitude(self):
        with self.assertRaises(ValueError):
            self.predictor.predict(
                latitude=0,
                longitude=0,
                magnitude=float("nan"),
                mag_type="ml",
            )

    def test_empty_magnitude_type(self):
        with self.assertRaises(ValueError):
            self.predictor.predict(
                latitude=0,
                longitude=0,
                magnitude=4.5,
                mag_type=" ",
            )

    def test_invalid_prepared_input_type(self):
        with self.assertRaises(ValueError):
            self.predictor.predict_prepared(
                np.array([[1, 2, 3, 4, 5]])
            )

    def test_invalid_prepared_columns(self):
        features = pd.DataFrame(
            [{
                "latitude": 34.05,
                "longitude": -118.25,
                "magnitude": 4.5,
                "mag_type": "ml",
            }]
        )

        with self.assertRaises(ValueError):
            self.predictor.predict_prepared(features)

    def test_multiple_prepared_records_rejected(self):
        features = self.predictor.prepare_input(
            latitude=34.05,
            longitude=-118.25,
            magnitude=4.5,
            mag_type="ml",
        )

        features = pd.concat(
            [features, features],
            ignore_index=True,
        )

        with self.assertRaises(ValueError):
            self.predictor.predict_prepared(features)


if __name__ == "__main__":
    unittest.main()
