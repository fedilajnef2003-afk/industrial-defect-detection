"""FastAPI application entry point for Industrial Defect Detection & Localization."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.database import init_db
from backend.routes.api import router as api_router
from backend.services.image_service import UPLOADS_DIR
from ml.data.config import PROJECT_ROOT


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    yield


app = FastAPI(
    title="Industrial Defect Detection & Localization API",
    description=(
        "AI-powered industrial quality inspection backend integrating official Anomalib "
        "PatchCore, PaDiM, and EfficientAD models trained on MVTec AD (Bottle, Screw, Metal Nut)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/uploads", StaticFiles(directory=str(UPLOADS_DIR)), name="uploads")

reports_dir = PROJECT_ROOT / "reports"
reports_dir.mkdir(parents=True, exist_ok=True)
app.mount("/reports", StaticFiles(directory=str(reports_dir)), name="reports")

samples_dir = PROJECT_ROOT / "demo_samples"
samples_dir.mkdir(parents=True, exist_ok=True)
app.mount("/samples", StaticFiles(directory=str(samples_dir)), name="samples")

ml_results_dir = PROJECT_ROOT / "ml" / "results"
ml_results_dir.mkdir(parents=True, exist_ok=True)
app.mount("/ml-results", StaticFiles(directory=str(ml_results_dir)), name="ml-results")

app.include_router(api_router)


@app.get("/", tags=["Root"])
def root() -> dict:
    return {
        "service": "Industrial Defect Detection & Localization API",
        "docs": "/docs",
        "health": "/api/health",
    }
