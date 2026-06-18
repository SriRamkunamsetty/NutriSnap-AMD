"""
NutriSnap AI — FastAPI Inference Server (AMD ROCm)
===================================================
Wraps amd_nutrisnap_engine.py as a REST API so the
existing React/TypeScript front-end can call it in place of
(or alongside) the Gemini Vision API.

Endpoints
---------
POST /analyze          – analyze a single food image
POST /batch            – analyze multiple images
GET  /health           – GPU health + model status
GET  /benchmark        – run latency benchmark
"""

import base64
import io
import logging
from typing import List, Optional

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PIL import Image

from amd_nutrisnap_engine import (
    load_model,
    analyze_food_image_amd,
    batch_analyze,
    benchmark_gpu,
    DEVICE,
)

# ── Setup ─────────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("NutriSnap.API")

app = FastAPI(
    title="NutriSnap AI — AMD ROCm API",
    description="Food recognition & nutrition analysis powered by AMD GPU",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model once at startup
MODEL = None

@app.on_event("startup")
async def startup_event():
    global MODEL
    logger.info("Loading NutriSnap model on AMD GPU...")
    MODEL = load_model()
    logger.info(f"Model ready on {DEVICE}")


# ── Schemas ───────────────────────────────────────────────────────────────────
class AnalyzeRequest(BaseModel):
    image_base64: str          # base64-encoded image (with or without data URI prefix)
    portion_g: Optional[float] = 150.0
    top_k: Optional[int] = 3


class NutritionInfo(BaseModel):
    calories: float
    protein: float
    carbs: float
    fats: float


class AnalyzeResponse(BaseModel):
    food_name: str
    confidence: float
    top_predictions: list
    nutrition: NutritionInfo
    inference_time_ms: float
    device: str
    portion_g: float


class HealthResponse(BaseModel):
    status: str
    device: str
    model_loaded: bool
    rocm_available: bool


# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse, tags=["system"])
async def health_check():
    """Return GPU health and model status."""
    import torch
    return HealthResponse(
        status="ok",
        device=str(DEVICE),
        model_loaded=(MODEL is not None),
        rocm_available=torch.cuda.is_available(),
    )


@app.post("/analyze", response_model=AnalyzeResponse, tags=["inference"])
async def analyze_image(request: AnalyzeRequest):
    """
    Analyze a single food image using AMD GPU.

    Send a base64-encoded image (JPEG / PNG).
    Returns food name, confidence, top-K predictions, and nutrition info.
    """
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet.")

    try:
        # Decode base64 image
        b64 = request.image_base64
        if b64.startswith("data:"):
            _, b64 = b64.split(",", 1)
        img_bytes = base64.b64decode(b64)
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {e}")

    try:
        result = analyze_food_image_amd(
            img,
            MODEL,
            top_k=request.top_k,
            portion_g=request.portion_g,
        )
    except Exception as e:
        logger.error(f"Inference error: {e}")
        raise HTTPException(status_code=500, detail=f"Inference failed: {e}")

    return AnalyzeResponse(
        food_name=result["food_name"],
        confidence=result["confidence"],
        top_predictions=result["top_predictions"],
        nutrition=NutritionInfo(**result["nutrition"]),
        inference_time_ms=result["inference_time_ms"],
        device=result["device"],
        portion_g=result["portion_g"],
    )


@app.post("/analyze/upload", tags=["inference"])
async def analyze_upload(
    file: UploadFile = File(...),
    portion_g: float = Form(150.0),
    top_k: int = Form(3),
):
    """Analyze a food image uploaded as multipart/form-data."""
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet.")

    try:
        contents = await file.read()
        img = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {e}")

    result = analyze_food_image_amd(img, MODEL, top_k=top_k, portion_g=portion_g)
    return result


@app.get("/benchmark", tags=["system"])
async def run_benchmark(n_runs: int = 50):
    """Run GPU latency benchmark and return statistics."""
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet.")
    stats = benchmark_gpu(MODEL, n_warmup=10, n_runs=n_runs)
    return stats


# ── Run directly ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api_server:app", host="0.0.0.0", port=8000, reload=False)
