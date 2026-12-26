
import copy
import json
import random
from pathlib import Path

import joblib
import mlflow
import mlflow.pytorch
import numpy as np
import optuna
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.data import load_dataset, chronological_split, prepare_features
from src.preprocessing import (
    build_preprocessor,
    fit_preprocessor,
    transform_features,
)
from src.model import EarthquakeDepthNet


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "model_config.json"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

EXPERIMENT_NAME = "/Users/asadsaleem200411@gmail.com/TremorLens-PyTorch"
STUDY_NAME = "tremorlens_pytorch_optuna_tuning"

N_TRIALS = 10
MAX_EPOCHS = 50


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8-sig") as file:
        return json.load(file)


def objective(trial, X_train, y_train, X_val, y_val, config, best_states):
    seed = config["training"]["random_seed"]
    set_seed(seed)

    learning_rate = trial.suggest_float(
        "learning_rate", 0.0001, 0.01, log=True
    )
    batch_size = trial.suggest_categorical(
        "batch_size", [128, 256, 512]
    )
    architecture = trial.suggest_categorical(
        "architecture",
        ["32", "64,32", "128,64", "128,64,32"],
    )
    hidden_layers = [int(value) for value in architecture.split(",")]

    preprocessor = build_preprocessor()
    X_train_processed = fit_preprocessor(preprocessor, X_train)
    X_val_processed = transform_features(preprocessor, X_val)

    target_scaler = StandardScaler()
    y_train_scaled = target_scaler.fit_transform(
        np.asarray(y_train).reshape(-1, 1)
    ).astype(np.float32)

    y_val_array = np.asarray(y_val).reshape(-1, 1)

    train_dataset = TensorDataset(
        torch.tensor(X_train_processed, dtype=torch.float32),
        torch.tensor(y_train_scaled, dtype=torch.float32),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
    )

    model = EarthquakeDepthNet(
        input_size=X_train_processed.shape[1],
        hidden_layers=hidden_layers,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )
    loss_function = nn.L1Loss()

    best_val_mae = float("inf")
    best_epoch = 0
    best_state = None

    with mlflow.start_run(
        run_name=f"optuna_trial_{trial.number}",
        nested=True,
    ):
        mlflow.log_params({
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "architecture": architecture,
            "max_epochs": MAX_EPOCHS,
            "seed": seed,
        })

        for epoch in range(MAX_EPOCHS):
            model.train()
            total_loss = 0.0

            for features, targets in train_loader:
                optimizer.zero_grad()
                predictions = model(features)
                loss = loss_function(predictions, targets)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(features)

            average_train_loss = total_loss / len(train_dataset)

            model.eval()
            with torch.no_grad():
                val_predictions_scaled = model(
                    torch.tensor(X_val_processed, dtype=torch.float32)
                ).numpy()

            val_predictions = target_scaler.inverse_transform(
                val_predictions_scaled
            ).ravel()

            val_mae = float(
                np.mean(np.abs(y_val_array.ravel() - val_predictions))
            )

            mlflow.log_metrics({
                "train_loss": average_train_loss,
                "validation_mae_km": val_mae,
            }, step=epoch)

            trial.report(val_mae, step=epoch)

            if val_mae < best_val_mae:
                best_val_mae = val_mae
                best_epoch = epoch + 1
                best_state = copy.deepcopy(model.state_dict())

        best_states[trial.number] = {
            "state_dict": best_state,
            "preprocessor": preprocessor,
            "target_scaler": target_scaler,
            "input_size": X_train_processed.shape[1],
            "hidden_layers": hidden_layers,
            "best_epoch": best_epoch,
        }

        trial.set_user_attr("best_epoch", best_epoch)
        mlflow.log_metric("best_validation_mae_km", best_val_mae)
        mlflow.log_metric("best_epoch", best_epoch)

    return best_val_mae


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    config = load_config()
    seed = config["training"]["random_seed"]
    set_seed(seed)

    mlflow.set_tracking_uri("databricks")
    mlflow.set_experiment(EXPERIMENT_NAME)

    # Only the development dataset is loaded.
    df = load_dataset()
    train_df, val_df = chronological_split(df)

    X_train, y_train = prepare_features(train_df)
    X_val, y_val = prepare_features(val_df)

    best_states = {}

    with mlflow.start_run(run_name="optuna_tuning") as parent_run:
        mlflow.log_params({
            "study_name": STUDY_NAME,
            "number_of_trials": N_TRIALS,
            "maximum_epochs": MAX_EPOCHS,
            "training_rows": len(train_df),
            "validation_rows": len(val_df),
            "final_test_accessed": False,
        })

        study = optuna.create_study(
            direction="minimize",
            study_name=STUDY_NAME,
        )

        study.optimize(
            lambda trial: objective(
                trial,
                X_train,
                y_train,
                X_val,
                y_val,
                config,
                best_states,
            ),
            n_trials=N_TRIALS,
        )

        best_trial = study.best_trial
        best_result = best_states[best_trial.number]

        best_model = EarthquakeDepthNet(
            input_size=best_result["input_size"],
            hidden_layers=best_result["hidden_layers"],
        )
        best_model.load_state_dict(best_result["state_dict"])
        best_model.eval()

        checkpoint = {
            "model_state_dict": best_result["state_dict"],
            "input_size": best_result["input_size"],
            "hidden_layers": best_result["hidden_layers"],
            "best_validation_mae_km": study.best_value,
            "best_epoch": best_result["best_epoch"],
            "best_params": best_trial.params,
        }

        torch.save(
            checkpoint,
            MODEL_DIR / "tuned_best_model.pt",
        )
        joblib.dump(
            best_result["preprocessor"],
            MODEL_DIR / "tuned_preprocessor.joblib",
        )
        joblib.dump(
            best_result["target_scaler"],
            MODEL_DIR / "tuned_target_scaler.joblib",
        )

        history = {
            "study_name": STUDY_NAME,
            "number_of_trials": len(study.trials),
            "best_trial_number": best_trial.number,
            "best_validation_mae_km": study.best_value,
            "best_epoch": best_result["best_epoch"],
            "best_parameters": best_trial.params,
            "training_rows": len(train_df),
            "validation_rows": len(val_df),
            "final_test_accessed": False,
            "trials": [
                {
                    "trial_number": trial.number,
                    "validation_mae_km": trial.value,
                    "parameters": trial.params,
                    "best_epoch": trial.user_attrs.get("best_epoch"),
                    "state": trial.state.name,
                }
                for trial in study.trials
            ],
        }

        history_path = REPORT_DIR / "tuning_history.json"
        history_path.write_text(
            json.dumps(history, indent=4),
            encoding="utf-8-sig",
        )

        mlflow.log_params({
            f"best_{key}": str(value)
            for key, value in best_trial.params.items()
        })
        mlflow.log_metric(
            "best_validation_mae_km",
            study.best_value,
        )
        mlflow.log_metric(
            "best_epoch",
            best_result["best_epoch"],
        )

        mlflow.log_artifact(str(MODEL_DIR / "tuned_best_model.pt"))
        mlflow.log_artifact(
            str(MODEL_DIR / "tuned_preprocessor.joblib")
        )
        mlflow.log_artifact(
            str(MODEL_DIR / "tuned_target_scaler.joblib")
        )
        mlflow.log_artifact(str(history_path))

        mlflow.pytorch.log_model(
            best_model,
            name="tuned_earthquake_depth_model",
            serialization_format="pickle",
        )

        print("\nOPTUNA TUNING COMPLETED")
        print("Trials:", len(study.trials))
        print("Best trial:", best_trial.number)
        print("Best validation MAE:", study.best_value, "km")
        print("Best epoch:", best_result["best_epoch"])
        print("Best parameters:", best_trial.params)
        print("Final test accessed: False")
        print("MLflow run ID:", parent_run.info.run_id)


if __name__ == "__main__":
    main()

