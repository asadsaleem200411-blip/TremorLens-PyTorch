import math
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd

from src.preprocessing import transform_features


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"

ONNX_PATH = MODEL_DIR / "tuned_model.onnx"
PREPROCESSOR_PATH = MODEL_DIR / "tuned_preprocessor.joblib"
SCALER_PATH = MODEL_DIR / "tuned_target_scaler.joblib"


class ONNXEarthquakeDepthPredictor:
    """Load the ONNX model and predict earthquake depth."""

    def __init__(self):
        required_files = [
            ONNX_PATH,
            PREPROCESSOR_PATH,
            SCALER_PATH,
        ]

        for path in required_files:
            if not path.is_file():
                raise FileNotFoundError(
                    f"Required model file not found: {path}"
                )

        self.preprocessor = joblib.load(PREPROCESSOR_PATH)
        self.target_scaler = joblib.load(SCALER_PATH)

        if not hasattr(self.preprocessor, "transform"):
            raise ValueError("Invalid preprocessing artifact.")

        if not hasattr(self.target_scaler, "inverse_transform"):
            raise ValueError("Invalid target scaler artifact.")

        actual_features = getattr(
            self.preprocessor,
            "n_features_in_",
            None,
        )

        if actual_features is not None and actual_features != 5:
            raise ValueError(
                "Preprocessor must accept exactly five input features."
            )

        self.session = ort.InferenceSession(
            str(ONNX_PATH),
            providers=["CPUExecutionProvider"],
        )

        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()

        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError(
                "ONNX model must have exactly one input and one output."
            )

        self.input_name = inputs[0].name
        self.output_name = outputs[0].name

        input_shape = inputs[0].shape

        if (
            len(input_shape) != 2
            or not isinstance(input_shape[1], (int, np.integer))
        ):
            raise ValueError(
                "ONNX model has an unexpected input shape."
            )

        self.expected_model_input_size = int(input_shape[1])

        if self.expected_model_input_size <= 0:
            raise ValueError("Invalid ONNX model input size.")

    @staticmethod
    def prepare_input(
        latitude: float,
        longitude: float,
        magnitude: float,
        mag_type: str,
    ) -> pd.DataFrame:
        """Validate earthquake data and create model features."""

        try:
            latitude, longitude, magnitude = (
                float(latitude),
                float(longitude),
                float(magnitude),
            )
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(
                "Latitude, longitude and magnitude must be valid numbers."
            ) from error

        values = [latitude, longitude, magnitude]

        if not all(math.isfinite(value) for value in values):
            raise ValueError("Input values must be finite numbers.")

        if not -90 <= latitude <= 90:
            raise ValueError("Latitude must be between -90 and 90.")

        if not -180 <= longitude <= 180:
            raise ValueError("Longitude must be between -180 and 180.")

        if not isinstance(mag_type, str) or not mag_type.strip():
            raise ValueError("Magnitude type must be a non-empty string.")

        lat_rad = math.radians(latitude)
        lon_rad = math.radians(longitude)

        return pd.DataFrame([{
            "geo_x": math.cos(lat_rad) * math.cos(lon_rad),
            "geo_y": math.cos(lat_rad) * math.sin(lon_rad),
            "geo_z": math.sin(lat_rad),
            "magnitude": magnitude,
            "mag_type": mag_type.strip(),
        }])

    def predict_prepared(self, features: pd.DataFrame) -> float:
        """Predict depth using already prepared model features."""

        if not isinstance(features, pd.DataFrame):
            raise ValueError(
                "Prepared features must be a pandas DataFrame."
            )

        expected_columns = [
            "geo_x",
            "geo_y",
            "geo_z",
            "magnitude",
            "mag_type",
        ]

        if list(features.columns) != expected_columns:
            raise ValueError(
                "Prepared features have an unexpected column structure."
            )

        if len(features) != 1:
            raise ValueError(
                "Exactly one earthquake record must be provided."
            )

        processed = transform_features(
            self.preprocessor,
            features,
        )

        if processed.ndim != 2:
            raise ValueError(
                "Processed features must be a two-dimensional array."
            )

        if processed.shape != (1, self.expected_model_input_size):
            raise ValueError(
                "Processed feature dimensions do not match the model."
            )

        if not np.isfinite(processed).all():
            raise ValueError(
                "Processed features contain non-finite values."
            )

        prediction_scaled = self.session.run(
            [self.output_name],
            {self.input_name: processed},
        )[0]

        if prediction_scaled.shape != (1, 1):
            raise ValueError(
                "Model returned an unexpected prediction shape."
            )

        if not np.isfinite(prediction_scaled).all():
            raise ValueError(
                "Model produced a non-finite prediction."
            )

        prediction = self.target_scaler.inverse_transform(
            prediction_scaled
        )

        if prediction.shape != (1, 1):
            raise ValueError(
                "Target scaler returned an unexpected prediction shape."
            )

        depth = float(prediction[0, 0])

        if not math.isfinite(depth):
            raise ValueError(
                "Model produced a non-finite depth estimate."
            )

        return depth

    def predict(
        self,
        latitude: float,
        longitude: float,
        magnitude: float,
        mag_type: str,
    ) -> float:
        """Return estimated earthquake depth in kilometres."""

        features = self.prepare_input(
            latitude,
            longitude,
            magnitude,
            mag_type,
        )

        return self.predict_prepared(features)


if __name__ == "__main__":
    predictor = ONNXEarthquakeDepthPredictor()

    estimated_depth = predictor.predict(
        latitude=34.05,
        longitude=-118.25,
        magnitude=4.5,
        mag_type="ml",
    )

    print("TremorLens ONNX Depth Prediction")
    print(f"Estimated depth: {estimated_depth:.2f} km")
    print("Model: Optuna-tuned ONNX neural network")
