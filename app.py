
import logging
import os
import secrets
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

from src.cache import PredictionCache
from src.predict import EarthquakeDepthPredictor


# --------------------------------------------------
# LOGGING CONFIGURATION
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)

logger = logging.getLogger("tremorlens.api")


# --------------------------------------------------
# APPLICATION STATE
# --------------------------------------------------

cache = PredictionCache(
    max_entries=256,
    ttl_seconds=300,
)

predictor = None


# --------------------------------------------------
# APPLICATION LIFESPAN
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    global predictor

    logger.info("Loading TremorLens PyTorch model...")

    predictor = EarthquakeDepthPredictor()

    logger.info("PyTorch model loaded successfully.")

    yield

    logger.info("TremorLens API shutting down.")


# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="TremorLens PyTorch API",
    description=(
        "Earthquake depth estimation using an "
        "Optuna-tuned PyTorch neural network."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# --------------------------------------------------
# CORS CONFIGURATION
# --------------------------------------------------

origins = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS",
        (
            "http://localhost:3000,"
            "http://localhost:5173,"
            "http://127.0.0.1:5173"
        ),
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=[
        "Content-Type",
        "X-Request-ID",
        "X-Admin-Token",
    ],
    expose_headers=[
        "X-Request-ID",
        "X-Process-Time-Ms",
    ],
)


# --------------------------------------------------
# REQUEST VALIDATION
# --------------------------------------------------

class PredictionRequest(BaseModel):
    """Validate earthquake information for prediction."""

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
    )

    latitude: float = Field(
        ge=-90,
        le=90,
        allow_inf_nan=False,
        description="Earthquake latitude in degrees.",
        examples=[34.05],
    )

    longitude: float = Field(
        ge=-180,
        le=180,
        allow_inf_nan=False,
        description="Earthquake longitude in degrees.",
        examples=[-118.25],
    )

    magnitude: float = Field(
        allow_inf_nan=False,
        description="Reported earthquake magnitude.",
        examples=[4.5],
    )

    mag_type: str = Field(
        min_length=1,
        description="Magnitude measurement type, such as ml or mw.",
        examples=["ml"],
    )


# --------------------------------------------------
# REQUEST MONITORING MIDDLEWARE
# --------------------------------------------------

@app.middleware("http")
async def request_monitoring(
    request: Request,
    call_next,
):
    request_id = str(uuid.uuid4())
    started = time.perf_counter()

    try:
        response = await call_next(request)

    except Exception:
        elapsed = (
            time.perf_counter() - started
        ) * 1000

        logger.exception(
            "Unhandled request error "
            "request_id=%s path=%s duration_ms=%.2f",
            request_id,
            request.url.path,
            elapsed,
        )

        raise

    elapsed = (
        time.perf_counter() - started
    ) * 1000

    response.headers["X-Request-ID"] = request_id

    response.headers["X-Process-Time-Ms"] = (
        f"{elapsed:.2f}"
    )

    logger.info(
        "request_id=%s method=%s path=%s "
        "status=%s duration_ms=%.2f",
        request_id,
        request.method,
        request.url.path,
        response.status_code,
        elapsed,
    )

    return response


# --------------------------------------------------
# ROOT ENDPOINT
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "name": "TremorLens PyTorch",
        "status": "running",
        "api_version": "v1",
        "documentation": "/docs",
        "health": "/api/v1/health",
        "readiness": "/api/v1/ready",
    }


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/api/v1/health")
@app.get("/health", include_in_schema=False)
def health():
    return {
        "status": "healthy",
        "service": "TremorLens PyTorch API",
    }


# --------------------------------------------------
# READINESS CHECK
# --------------------------------------------------

@app.get("/api/v1/ready")
@app.get("/ready", include_in_schema=False)
def readiness():

    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Prediction model is not ready.",
        )

    return {
        "status": "ready",
        "model_loaded": True,
        "model": (
            "Optuna-tuned PyTorch neural network"
        ),
    }


# --------------------------------------------------
# EARTHQUAKE DEPTH PREDICTION
# --------------------------------------------------

@app.post("/api/v1/predict")
@app.post("/predict", include_in_schema=False)
def predict(request: PredictionRequest):

    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Prediction model is not ready.",
        )

    try:
        # Prepare and validate input only once.
        features = predictor.prepare_input(
            request.latitude,
            request.longitude,
            request.magnitude,
            request.mag_type,
        )

        # Generate cache key.
        key = cache.make_key(
            request.latitude,
            request.longitude,
            request.magnitude,
            request.mag_type,
        )

        # Check cache.
        found, cached_value = cache.get(key)

        if found:
            estimated_depth = cached_value
            cache_status = "hit"

        else:
            # Reuse the already prepared features.
            estimated_depth = predictor.predict_prepared(
                features
            )

            cache.set(
                key,
                estimated_depth,
            )

            cache_status = "miss"

        return {
            "estimated_depth_km": round(
                estimated_depth,
                2,
            ),
            "unit": "km",
            "model": (
                "Optuna-tuned PyTorch neural network"
            ),
            "cache": cache_status,
        }

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error


# --------------------------------------------------
# CACHE STATISTICS
# --------------------------------------------------

@app.get("/api/v1/cache/stats")
@app.get("/cache/stats", include_in_schema=False)
def cache_statistics():

    return {
        "cache": cache.stats(),
    }


# --------------------------------------------------
# SECURE CACHE CLEARING
# --------------------------------------------------

@app.post("/api/v1/cache/clear")
@app.post("/cache/clear", include_in_schema=False)
def clear_cache(
    x_admin_token: str | None = Header(
        default=None,
    ),
):

    configured_token = os.getenv(
        "CACHE_ADMIN_TOKEN"
    )

    if not configured_token:
        raise HTTPException(
            status_code=503,
            detail=(
                "Cache administration is not configured."
            ),
        )

    if (
        not x_admin_token
        or not secrets.compare_digest(
            x_admin_token,
            configured_token,
        )
    ):
        raise HTTPException(
            status_code=403,
            detail="Invalid or missing administrator token.",
        )

    removed = cache.clear()

    return {
        "status": "success",
        "removed_entries": removed,
    }
