from __future__ import annotations

from contextlib import asynccontextmanager
import os
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from backend.inference import discover_checkpoints, engine

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png"}
MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024  # 25 MB


@asynccontextmanager
async def lifespan(_app: FastAPI):
    engine.load_checkpoint()
    yield


app = FastAPI(
    title="RetinaSense Inference API",
    description=(
        "Diabetic retinopathy severity screening inference API powered by the "
        "trained EfficientNet-B1 model and CLAHE preprocessing pipeline."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

raw_origins = os.getenv(
    "RETINASENSE_CORS_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173",
)
cors_origins = [origin.strip() for origin in raw_origins.split(",") if origin.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health_check():
    try:
        return engine.get_status()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Model initialization error: {exc}",
        ) from exc


@app.get("/api/checkpoints")
def list_checkpoints():
    status = engine.get_status()
    return {
        "active_checkpoint": status["checkpoint_name"],
        "checkpoints": discover_checkpoints(),
    }


@app.post("/api/predict")
async def predict(
    file: UploadFile = File(...),
    include_gradcam: bool = Form(True),
    checkpoint: str | None = Form(None),
):
    filename = file.filename or ""
    suffix = Path(filename).suffix.lower()

    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file format. Please upload a JPG, JPEG, or PNG retinal fundus image.",
        )

    if file.content_type and file.content_type.lower() not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported media type '{file.content_type}'. Expected JPG, JPEG, or PNG.",
        )

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")

    if len(image_bytes) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Image file exceeds the 25 MB upload limit.",
        )

    try:
        result = engine.predict(
            image_bytes=image_bytes,
            file_extension=suffix,
            include_gradcam=include_gradcam,
            checkpoint_name=checkpoint.strip() if checkpoint else None,
        )
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Inference failed: {exc}",
        ) from exc
