# TremorLens-PyTorch

A PyTorch-based earthquake depth estimation system using spatial features, a feedforward neural network, Optuna hyperparameter tuning, and MLflow experiment tracking.

TremorLens-PyTorch provides a machine learning backend and an interactive React dashboard for estimating earthquake depth from geographic coordinates and magnitude information.

## Project Overview

Earthquake catalogs may contain repeated or default depth values. TremorLens explores machine learning as an additional way to estimate plausible earthquake depth from spatial and magnitude information.

The system uses a PyTorch neural network trained on historical earthquake records. Its prediction pipeline applies the same preprocessing and target scaling used during model development.

**Important:** The model produces an estimated depth. It does not replace or modify the official earthquake depth reported by a seismic authority.

## Key Features

- Earthquake depth estimation using a PyTorch neural network.
- Spatial feature engineering using latitude and longitude.
- Numeric feature scaling and categorical feature encoding.
- Optuna-based hyperparameter optimization.
- MLflow experiment tracking.
- FastAPI backend with interactive API documentation.
- React dashboard with analytical sections.
- Prediction caching and API monitoring.
- Protected cache administration endpoint.

## Technology Stack

| Area | Technologies |
|---|---|
| Machine Learning | PyTorch, scikit-learn |
| Data Processing | NumPy, pandas |
| Hyperparameter Tuning | Optuna |
| Experiment Tracking | MLflow |
| Backend | FastAPI, Uvicorn, Pydantic |
| Frontend | React, Vite, JavaScript |
| Visualization | Recharts |
| Icons | Lucide React |
| Model Persistence | PyTorch checkpoints, joblib |

## Model Architecture

The prediction model is a feedforward neural network implemented with PyTorch.

The tuned architecture contains:

- Input layer: preprocessed feature vector.
- Hidden layer 1: 64 neurons with ReLU activation.
- Hidden layer 2: 32 neurons with ReLU activation.
- Output layer: one continuous earthquake depth estimate.

### Input Features

The model uses five original input features:

| Feature | Description |
|---|---|
| `geo_x` | First Cartesian spatial coordinate |
| `geo_y` | Second Cartesian spatial coordinate |
| `geo_z` | Third Cartesian spatial coordinate |
| `magnitude` | Earthquake magnitude |
| `mag_type` | Magnitude measurement type |

Latitude and longitude are converted into three unit-sphere spatial coordinates:

- `geo_x = cos(latitude) * cos(longitude)`
- `geo_y = cos(latitude) * sin(longitude)`
- `geo_z = sin(latitude)`

Angles are converted to radians before these calculations.

Numeric features are standardized, while `mag_type` is one-hot encoded. Target depth is scaled during training and transformed back into kilometres during prediction.

## Dataset and Evaluation

The project uses earthquake records from the development partition of the TremorLens dataset.

| Partition | Records | Period |
|---|---:|---|
| Training | 100,086 | 2000-2014 |
| Validation | 20,962 | 2015-2017 |
| Final test | 66,932 | 2018-2026 |

The final test partition was kept untouched during training and hyperparameter tuning.

### Model Results

| Experiment | Validation MAE |
|---|---:|
| Baseline PyTorch model | 32.6477 km |
| Optuna-tuned model | 31.7886 km |

The tuned model improved validation MAE by approximately 2.63% compared with the baseline.

### Best Optuna Configuration

| Parameter | Selected value |
|---|---|
| Number of trials | 10 |
| Learning rate | 0.0068304708 |
| Batch size | 512 |
| Hidden layers | `[64, 32]` |
| Best epoch | 49 |
| Best validation MAE | 31.7886 km |

**Evaluation note:** These values are validation results, not final test results. The final test partition has not been accessed for evaluation.

## Project Structure

## Project 3 Training and Tuning Demo

Run both commands from the repository root after installing `requirements-training.txt`. Each run reads the local development dataset at `data/processed/development.csv`; the dataset is not included in this repository. The CSV must contain the model features, `depth_km`, `event_year`, and `event_id`. The scripts use the development records for chronological training and validation and do not access the final test partition.

### Train the baseline model

```powershell
python -m src.train

```text
TremorLens-PyTorch/
├── app.py
├── requirements.txt
├── .env.example
├── configs/
│   └── model_config.json
├── models/
│   ├── best_model.pt
│   ├── preprocessor.joblib
│   ├── target_scaler.joblib
│   ├── tuned_best_model.pt
│   ├── tuned_preprocessor.joblib
│   └── tuned_target_scaler.joblib
├── reports/
│   ├── training_history.json
│   └── tuning_history.json
├── src/
│   ├── cache.py
│   ├── data.py
│   ├── model.py
│   ├── predict.py
│   ├── preprocessing.py
│   ├── train.py
│   └── tune.py
├── tests/
└── frontend/
    ├── public/
    ├── src/
    │   ├── components/
    │   ├── pages/
    │   └── services/
    ├── package.json
    └── package-lock.json
```

The development dataset is intentionally excluded from the public Git repository. Trained model artifacts and experiment reports are included.

## Getting Started

### Prerequisites

- Python 3.14 or a compatible Python environment.
- Node.js and npm.
- Git.

### 1. Clone the Repository

```bash
git clone https://github.com/asadsaleem200411-blip/TremorLens-PyTorch.git
cd TremorLens-PyTorch
```

### 2. Set Up the Python Environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-training.txt
```

### 3. Configure Environment Variables

Use `.env.example` as a reference when configuring the backend environment.

```env
CORS_ORIGINS=http://localhost:3000,http://localhost:5173,http://127.0.0.1:5173
CACHE_ADMIN_TOKEN=replace_with_a_long_random_token
```

`CACHE_ADMIN_TOKEN` is optional. It is required only for the protected cache-clear endpoint.

Never commit real secrets or private environment files.

### 4. Start the Backend

From the project root, with the Python environment activated:

```powershell
uvicorn app:app --reload
```

The API will be available at `http://127.0.0.1:8000`.

Interactive API documentation: `http://127.0.0.1:8000/docs`.

The backend loads the tuned model artifacts when the application starts.

### 5. Start the Frontend

Open another terminal:

```powershell
cd frontend
npm install
```

Create `frontend/.env` with:

```env
VITE_API_URL=http://127.0.0.1:8000/api/v1
```

Start the development server:

```powershell
npm run dev
```

### 6. Validate the Frontend

Run these commands from the `frontend` directory:

```powershell
npm run lint
npm run build
```
### Verify saved model loading and prediction

From the repository root, run:

```powershell
python -m src.predict
```

The predictor reloads the tuned checkpoint and its matching preprocessing artifacts:

- `models/tuned_best_model.pt`
- `models/tuned_preprocessor.joblib`
- `models/tuned_target_scaler.joblib`

A successful run prints an example estimated depth in kilometres.

### Check ONNX export

From the repository root, run:

```powershell
python scripts/export_onnx.py
```

The script exports `models/tuned_model.onnx`, checks the exported model, and compares PyTorch and ONNX predictions for three example inputs. Matching outputs within the script’s numerical tolerance, followed by `ONNX export and validation successful.`, indicate the check passed.

### Run the tests

From the repository root, run:

```powershell
python -m pytest
```

The tests cover data loading and chronological splitting, preprocessing, prediction, model behavior, caching, and API routes.
### Validation results and final test split

The MAE values reported in this README are from the validation split, which is used to compare models and select the best checkpoint during training and tuning. The final test split has not been evaluated, so these results should not be treated as final test performance.

### Check API health and readiness

With the backend running locally, open:

- Health: `http://127.0.0.1:8000/api/v1/health`
- Readiness: `http://127.0.0.1:8000/api/v1/ready`

The health endpoint checks that the API is responding. The readiness endpoint confirms that the application and required model artifacts have loaded and are ready to serve predictions.

### MLflow tracking setup and runs

Both `src/train.py` and `src/tune.py` set the MLflow tracking URI to `databricks` and log runs to the `/Users/asadsaleem200411@gmail.com/TremorLens-PyTorch` experiment. Configure Databricks authentication and access to that experiment before running training or tuning.

After a run completes, open the experiment in the Databricks workspace to review its runs, parameters, and metrics. The scripts also log the generated model and report files as run artifacts. Local summaries remain available in `reports/training_history.json` and `reports/tuning_history.json`.
### Prediction input validation

The prediction request requires `latitude`, `longitude`, `magnitude`, and `mag_type`. Latitude must be from -90 to 90 degrees, longitude from -180 to 180 degrees, numeric values must be finite, and `mag_type` must contain at least one non-whitespace character. Extra fields are rejected.

For example, a request with latitude `95` returns HTTP 422 with a validation detail indicating the value must be less than or equal to 90. A valid request body looks like:

```json
{
  "latitude": 34.05,
  "longitude": -118.25,
  "magnitude": 4.5,
  "mag_type": "ml"
}
```

### Prediction cache

`GET /api/v1/cache/stats` reports the current entry count, capacity, time-to-live, hits, misses, evictions, and expirations. A cache hit means the same latitude, longitude, magnitude, and magnitude type had a non-expired cached prediction, so the model did not need to calculate it again. Entries expire after 300 seconds; the cache holds up to 256 entries.

`POST /api/v1/cache/clear` clears the entries. It requires the `X-Admin-Token` request header to match the backend's `CACHE_ADMIN_TOKEN` environment variable. Without a configured token or a matching header, the endpoint returns HTTP 403.
### Model configuration

`configs/model_config.json` defines the baseline model and training settings:

- `model.hidden_layers` and `model.activation` describe the network architecture.
- `training.learning_rate`, `training.batch_size`, and `training.epochs` configure baseline training.
- `training.random_seed` sets the seed used by training and tuning.
- `data.split_year` sets the chronological training/validation boundary.
- `data.target`, `data.numeric_features`, and `data.categorical_features` identify the target and feature groups.

The baseline training script reads these settings. Tuning uses the configured seed and split, while its trial count, search space, and maximum epochs are defined in `src/tune.py`.

### Chronological training and validation split

The development dataset is divided by `event_year`: records before 2015 are used for training, and records from 2015 onward are used for validation. The boundary comes from `data.split_year` in `configs/model_config.json`. Tuning uses this same training and validation data; it selects hyperparameters by validation MAE. The final test split has not been evaluated.

### Random seed and reproducibility

Set the seed in `training.random_seed` in `configs/model_config.json`. The training and tuning scripts apply it to Python's `random` module, NumPy, and PyTorch. It controls random operations used by training and tuning, such as initialization and shuffled batches. It helps make runs repeatable with the same environment and data, but does not guarantee identical results across every platform or dependency version.
### Keep model artifacts paired

Each checkpoint must be used with the preprocessor and target scaler saved by the same run:

| Model | Checkpoint | Preprocessor | Target scaler |
|---|---|---|---|
| Baseline | `models/best_model.pt` | `models/preprocessor.joblib` | `models/target_scaler.joblib` |
| Tuned | `models/tuned_best_model.pt` | `models/tuned_preprocessor.joblib` | `models/tuned_target_scaler.joblib` |

The Python prediction command loads the tuned set. Do not mix artifacts from different rows or training runs.

### ONNX input and prediction path

`scripts/export_onnx.py` exports the tuned neural network to `models/tuned_model.onnx`. The ONNX model accepts already-preprocessed feature vectors. It does not accept raw latitude, longitude, magnitude, and magnitude type directly.

The Python prediction path accepts those raw values, converts latitude and longitude into spatial features, applies the saved preprocessor, runs the model, and converts the scaled output back to kilometres.

### Troubleshoot missing tuned model files

The Python predictor requires all three tuned files:

- `models/tuned_best_model.pt`
- `models/tuned_preprocessor.joblib`
- `models/tuned_target_scaler.joblib`

If one is missing, check that it exists at the listed path and that all three came from the same tuning run. The predictor raises `FileNotFoundError` with a message beginning `Required model file not found:` and the missing path.
### Configure the cache admin token

For local development, set `CACHE_ADMIN_TOKEN` in the environment before starting the backend. In PowerShell:

```powershell
$env:CACHE_ADMIN_TOKEN = "replace_with_a_long_random_token"
uvicorn app:app --reload
```

Send the same value in the `X-Admin-Token` header when calling `POST /api/v1/cache/clear`. Keep the token private and do not commit it.

### Interpret the training reports

`reports/training_history.json` summarizes the baseline run. Key fields include `run_id` and `experiment_id` for MLflow, `training_rows` and `validation_rows`, `best_validation_mae_km`, `epochs_completed`, and `history`. Each history entry contains the epoch number, scaled training loss, and validation MAE in kilometres. `final_test_accessed` records whether the final test partition was accessed.

`reports/tuning_history.json` summarizes the Optuna run. Key fields include `study_name`, `number_of_trials`, `best_trial_number`, `best_validation_mae_km`, `best_epoch`, `best_parameters`, the training and validation row counts, and `final_test_accessed`. Its `trials` list records each trial's number, validation MAE, parameters, best epoch, and state.
## API Reference

All versioned API endpoints use the `/api/v1` prefix.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/v1/health` | Checks whether the API is running. |
| GET | `/api/v1/ready` | Checks application and model readiness. |
| POST | `/api/v1/predict` | Estimates earthquake depth. |
| GET | `/api/v1/cache/stats` | Returns prediction cache statistics. |
| POST | `/api/v1/cache/clear` | Clears the prediction cache (admin token required). |

### Prediction Request

Send a JSON request to `POST /api/v1/predict`:

```json
{
  "latitude": 34.05,
  "longitude": -118.25,
  "magnitude": 4.5,
  "mag_type": "mw"
}
```

### Prediction Response

Example response:

```json
{
  "estimated_depth_km": 9.59,
  "unit": "km",
  "model": "Optuna-tuned PyTorch neural network",
  "cache": "miss"
}
```

The `cache` field indicates whether the prediction was served from the cache (`hit`) or calculated by the model (`miss`).

### API Administration

The cache-clear endpoint is protected by the `X-Admin-Token` request header. Configure the matching `CACHE_ADMIN_TOKEN` environment variable on the backend.

Legacy endpoint aliases are also available for compatibility, but the versioned `/api/v1` endpoints are the recommended interface.

## Dashboard

The React dashboard provides the following sections:

- **Depth Estimator:** Submit earthquake location and magnitude information to request a depth estimate.
- **Evaluation:** Review model evaluation information.
- **Methodology:** Understand the data preparation and prediction workflow.
- **Model Insights:** Explore model-related insights.
- **Model Performance:** Review training and validation performance.
- **System Monitor:** View API status and prediction cache information.

The frontend communicates with the backend through the `VITE_API_URL` environment variable.

## Model Artifacts

The `models/` directory contains the trained PyTorch checkpoints and preprocessing objects required for prediction.

- `tuned_best_model.pt`: Optuna-tuned neural network checkpoint used by the prediction API.
- `tuned_preprocessor.joblib`: Fitted feature preprocessing pipeline.
- `tuned_target_scaler.joblib`: Fitted target scaler used to convert predictions back to kilometres.
- The non-tuned artifacts are retained for baseline comparison.

Keep the model checkpoint and its matching preprocessing and target-scaling artifacts together. They must come from the same training run.

## Experiment Tracking

Optuna was used to explore neural-network hyperparameters. MLflow is included in the project technology stack for experiment tracking.

Training and tuning history summaries are stored in `reports/`.

## Deployment

The application has two independently deployable parts:

1. **Backend:** FastAPI application started with Uvicorn.
2. **Frontend:** React application built with Vite.

### Backend Deployment Configuration

Configure the following environment variables on the backend hosting platform:

| Variable | Purpose |
|---|---|
| `CORS_ORIGINS` | Comma-separated list of permitted frontend origins. |
| `CACHE_ADMIN_TOKEN` | Optional secret protecting the cache-clear endpoint. |

Ensure that the three tuned model artifacts in `models/` are available to the backend at runtime.

### Frontend Deployment Configuration

Set `VITE_API_URL` to the publicly accessible backend API URL, including the `/api/v1` suffix.

Add the deployed frontend origin to the backend's `CORS_ORIGINS` configuration.

**Note:** The frontend and backend must both be deployed and correctly configured for live predictions to work.

## Limitations

- The model provides an additional machine-learning estimate; it is not an official earthquake measurement.
- Predictions depend on the quality and coverage of the historical training data.
- The reported validation results do not represent final test performance.
- The final test partition has not been accessed for evaluation.
- The development dataset is not distributed in this public repository.
- Model predictions should be interpreted with appropriate scientific caution.

## Reproducibility

The repository includes model checkpoints, fitted preprocessing artifacts, configuration files, and experiment history summaries.

To reproduce model training or tuning, provide the required development dataset locally and install the project dependencies. The dataset is intentionally excluded from Git.

## Project Status

TremorLens-PyTorch includes a trained baseline model, an Optuna-tuned model, a FastAPI prediction backend, and a React dashboard.

## License

No license has been specified for this repository yet.

## Author

**TremorLens-PyTorch**

GitHub: https://github.com/asadsaleem200411-blip/TremorLens-PyTorch
