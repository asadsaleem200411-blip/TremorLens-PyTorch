from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import onnx
import onnxruntime as ort
import torch

from src.predict import EarthquakeDepthPredictor


OUTPUT_PATH = ROOT / "models" / "tuned_model.onnx"

predictor = EarthquakeDepthPredictor()
predictor.model.eval()

dummy_input = torch.zeros(
    (1, predictor.expected_model_input_size),
    dtype=torch.float32,
)

torch.onnx.export(
    predictor.model,
    dummy_input,
    str(OUTPUT_PATH),
    input_names=["features"],
    output_names=["scaled_depth"],
    dynamic_axes={
        "features": {0: "batch_size"},
        "scaled_depth": {0: "batch_size"},
    },
    opset_version=17,
    dynamo=False,
)

onnx_model = onnx.load(str(OUTPUT_PATH))
onnx.checker.check_model(onnx_model)

session = ort.InferenceSession(
    str(OUTPUT_PATH),
    providers=["CPUExecutionProvider"],
)

test_cases = [
    (34.05, -118.25, 4.5, "ml"),
    (35.68, 139.69, 5.2, "ml"),
    (-33.87, 151.21, 4.8, "ml"),
]

print("\n===== ONNX PREDICTION VALIDATION =====")

for lat, lon, magnitude, mag_type in test_cases:
    features = predictor.prepare_input(
        lat, lon, magnitude, mag_type
    )

    processed = np.asarray(
        predictor.preprocessor.transform(features),
        dtype=np.float32,
    )

    with torch.inference_mode():
        torch_output = predictor.model(
            torch.from_numpy(processed)
        ).numpy()

    onnx_output = session.run(
        ["scaled_depth"],
        {"features": processed},
    )[0]

    torch_depth = float(
        predictor.target_scaler.inverse_transform(torch_output)[0, 0]
    )

    onnx_depth = float(
        predictor.target_scaler.inverse_transform(onnx_output)[0, 0]
    )

    difference = abs(torch_depth - onnx_depth)

    print(
        f"PyTorch: {torch_depth:.8f} km | "
        f"ONNX: {onnx_depth:.8f} km | "
        f"Difference: {difference:.10f} km"
    )

    if not np.allclose(
        torch_output, onnx_output, rtol=1e-5, atol=1e-6
    ):
        raise RuntimeError("ONNX and PyTorch predictions do not match.")

print("\nONNX export and validation successful.")
print(f"ONNX file: {OUTPUT_PATH}")
print(f"File size: {OUTPUT_PATH.stat().st_size / 1024:.2f} KB")
