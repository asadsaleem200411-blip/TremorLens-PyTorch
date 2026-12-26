
import json
import random
from pathlib import Path

import joblib
import mlflow
import mlflow.pytorch
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.data import chronological_split, load_dataset, prepare_features
from src.model import EarthquakeDepthNet
from src.preprocessing import (
    build_preprocessor,
    fit_preprocessor,
    transform_features,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "model_config.json"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

EXPERIMENT_NAME = (
    "/Users/asadsaleem200411@gmail.com/TremorLens-PyTorch"
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8-sig") as file:
        return json.load(file)


def train_model() -> tuple[EarthquakeDepthNet, dict]:
    config = load_config()
    training_config = config["training"]

    set_seed(training_config["random_seed"])

    device = torch.device("cpu")

    mlflow.set_tracking_uri("databricks")
    mlflow.set_experiment(EXPERIMENT_NAME)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Load development data only.
    df = load_dataset()

    train_df, validation_df = chronological_split(
        df,
        split_year=config["data"]["split_year"],
    )

    X_train, y_train = prepare_features(train_df)
    X_validation, y_validation = prepare_features(validation_df)

    # Fit preprocessing only on training data.
    preprocessor = build_preprocessor()

    X_train_processed = fit_preprocessor(
        preprocessor,
        X_train,
    )

    X_validation_processed = transform_features(
        preprocessor,
        X_validation,
    )

    # Scale target using training data only.
    target_scaler = StandardScaler()

    y_train_scaled = target_scaler.fit_transform(
        y_train.to_numpy().reshape(-1, 1)
    ).astype(np.float32)

    train_dataset = TensorDataset(
        torch.tensor(X_train_processed, dtype=torch.float32),
        torch.tensor(y_train_scaled, dtype=torch.float32),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=training_config["batch_size"],
        shuffle=True,
    )

    validation_inputs = torch.tensor(
        X_validation_processed,
        dtype=torch.float32,
        device=device,
    )

    model = EarthquakeDepthNet(
        input_size=X_train_processed.shape[1],
        hidden_layers=config["model"]["hidden_layers"],
    ).to(device)

    criterion = nn.L1Loss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=training_config["learning_rate"],
    )

    best_validation_mae = float("inf")
    history = []

    checkpoint_path = MODEL_DIR / "best_model.pt"
    preprocessor_path = MODEL_DIR / "preprocessor.joblib"
    scaler_path = MODEL_DIR / "target_scaler.joblib"

    with mlflow.start_run(
        run_name="pytorch_baseline",
        log_system_metrics=False,
    ) as run:

        mlflow.log_params({
            "model": "EarthquakeDepthNet",
            "hidden_layers": str(config["model"]["hidden_layers"]),
            "activation": config["model"]["activation"],
            "learning_rate": training_config["learning_rate"],
            "batch_size": training_config["batch_size"],
            "epochs": training_config["epochs"],
            "random_seed": training_config["random_seed"],
            "optimizer": "Adam",
            "loss_function": "L1Loss",
            "training_rows": len(train_df),
            "validation_rows": len(validation_df),
            "split_year": config["data"]["split_year"],
            "features": "geo_x,geo_y,geo_z,magnitude,mag_type",
            "target": "depth_km",
            "device": str(device),
        })

        # Training loop.
        for epoch in range(training_config["epochs"]):
            model.train()
            total_loss = 0.0

            for batch_inputs, batch_targets in train_loader:
                optimizer.zero_grad()

                predictions = model(batch_inputs)
                loss = criterion(predictions, batch_targets)

                loss.backward()
                optimizer.step()

                total_loss += loss.item() * len(batch_inputs)

            average_train_loss = (
                total_loss / len(train_dataset)
            )

            # Validation without gradient updates.
            model.eval()

            with torch.no_grad():
                validation_predictions_scaled = (
                    model(validation_inputs).cpu().numpy()
                )

            validation_predictions = (
                target_scaler.inverse_transform(
                    validation_predictions_scaled
                ).ravel()
            )

            validation_mae = float(
                np.mean(
                    np.abs(
                        y_validation.to_numpy()
                        - validation_predictions
                    )
                )
            )

            history.append({
                "epoch": epoch + 1,
                "train_loss_scaled": average_train_loss,
                "validation_mae_km": validation_mae,
            })

            mlflow.log_metric(
                "train_loss_scaled",
                average_train_loss,
                step=epoch + 1,
            )

            mlflow.log_metric(
                "validation_mae_km",
                validation_mae,
                step=epoch + 1,
            )

            print(
                f"Epoch {epoch + 1:02d}/"
                f"{training_config['epochs']} "
                f"| Train Loss: {average_train_loss:.4f} "
                f"| Validation MAE: {validation_mae:.4f} km"
            )

            # Save best validation checkpoint.
            if validation_mae < best_validation_mae:
                best_validation_mae = validation_mae

                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "input_size": X_train_processed.shape[1],
                        "hidden_layers": config["model"]["hidden_layers"],
                        "best_validation_mae_km": best_validation_mae,
                        "random_seed": training_config["random_seed"],
                    },
                    checkpoint_path,
                )

                joblib.dump(preprocessor, preprocessor_path)
                joblib.dump(target_scaler, scaler_path)

        # Restore the best checkpoint, not the last epoch.
        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True,
        )

        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        summary = {
            "run_id": run.info.run_id,
            "experiment_id": run.info.experiment_id,
            "training_rows": len(train_df),
            "validation_rows": len(validation_df),
            "best_validation_mae_km": best_validation_mae,
            "epochs_completed": len(history),
            "final_test_accessed": False,
            "history": history,
        }

        history_path = REPORT_DIR / "training_history.json"

        with open(history_path, "w", encoding="utf-8") as file:
            json.dump(summary, file, indent=4)

        mlflow.log_metric(
            "best_validation_mae_km",
            best_validation_mae,
        )

        mlflow.log_artifact(str(checkpoint_path))
        mlflow.log_artifact(str(preprocessor_path))
        mlflow.log_artifact(str(scaler_path))
        mlflow.log_artifact(str(history_path))

        mlflow.pytorch.log_model(
            pytorch_model=model,
            name="earthquake_depth_model",
            serialization_format="pickle",
        )

        print("\nTraining completed.")
        print(f"Best validation MAE: {best_validation_mae:.4f} km")
        print(f"MLflow Run ID: {run.info.run_id}")
        print(f"Checkpoint: {checkpoint_path}")

    return model, summary


if __name__ == "__main__":
    train_model()
