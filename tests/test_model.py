import unittest

import torch

from src.model import EarthquakeDepthNet


class TestEarthquakeDepthNet(unittest.TestCase):

    def test_model_output_shape(self):
        model = EarthquakeDepthNet(
            input_size=5,
            hidden_layers=[64, 32],
        )

        sample_input = torch.randn(16, 5)
        predictions = model(sample_input)

        self.assertEqual(predictions.shape, (16, 1))

    def test_model_output_is_finite(self):
        model = EarthquakeDepthNet(input_size=5)

        sample_input = torch.randn(10, 5)
        predictions = model(sample_input)

        self.assertTrue(torch.isfinite(predictions).all().item())

    def test_invalid_input_size(self):
        with self.assertRaises(ValueError):
            EarthquakeDepthNet(input_size=0)


if __name__ == "__main__":
    unittest.main()
