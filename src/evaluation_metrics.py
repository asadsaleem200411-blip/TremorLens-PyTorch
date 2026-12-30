
"""
TremorLens-PyTorch
Earthquake Depth Evaluation Metrics
"""

import numpy as np


def calculate_metrics(actual, predicted):
    """
    Calculate regression evaluation metrics.

    actual: Actual earthquake depths in kilometres.
    predicted: Predicted earthquake depths in kilometres.
    """

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    if actual.ndim != 1 or predicted.ndim != 1:
        raise ValueError("Inputs must be one-dimensional.")

    if len(actual) == 0 or len(predicted) == 0:
        raise ValueError("Input arrays cannot be empty.")

    if len(actual) != len(predicted):
        raise ValueError(
            "Actual and predicted arrays must have equal lengths."
        )

    if not np.all(np.isfinite(actual)):
        raise ValueError("Actual values must be finite.")

    if not np.all(np.isfinite(predicted)):
        raise ValueError("Predicted values must be finite.")

    errors = actual - predicted

    mae = np.mean(np.abs(errors))
    mse = np.mean(errors ** 2)
    rmse = np.sqrt(mse)

    # R2 is undefined when actual values are constant.
    total_variation = np.sum((actual - np.mean(actual)) ** 2)

    if total_variation == 0:
        r2 = None
    else:
        r2 = 1 - (
            np.sum(errors ** 2) / total_variation
        )

    return {
        "MAE": float(mae),
        "MSE": float(mse),
        "RMSE": float(rmse),
        "R2": None if r2 is None else float(r2)
    }


if __name__ == "__main__":

    actual_depths = [10, 20, 30, 40, 50]

    predicted_depths = [12, 18, 33, 38, 48]

    results = calculate_metrics(
        actual_depths,
        predicted_depths
    )

    print("\nEARTHQUAKE DEPTH EVALUATION")
    print("---------------------------")

    for metric, value in results.items():
        print(f"{metric}: {value}")
