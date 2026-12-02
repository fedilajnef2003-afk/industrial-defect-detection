"""Pydantic request/response models for all REST endpoints."""

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = Field(..., examples=["ok"])
    device: str = Field(..., examples=["cuda"])
    gpu_name: str = Field(..., examples=["NVIDIA GeForce GTX 1650"])
    cuda_available: bool
    available_checkpoints: int
    loaded_models: List[str]


class CategoryInfo(BaseModel):
    id: str = Field(..., examples=["bottle"])
    label: str = Field(..., examples=["Bottle"])
    train_normal: int
    test_normal: int
    test_defective: int
    defect_types: List[str]
    available_models: List[str]


class CategoriesResponse(BaseModel):
    categories: List[CategoryInfo]


class ModelInfo(BaseModel):
    id: str = Field(..., examples=["patchcore"])
    label: str = Field(..., examples=["PatchCore"])
    architecture: str
    description: str
    available_categories: List[str]
    loaded_categories: List[str]
    macro_metrics: Optional[Dict[str, float]] = None


class ModelsResponse(BaseModel):
    models: List[ModelInfo]


class PredictionResponse(BaseModel):
    inspection_id: Optional[int] = None
    filename: str
    image_url: str
    heatmap_url: Optional[str] = None
    overlay_url: Optional[str] = None
    model: str
    category: str
    prediction: str = Field(..., examples=["Defective"])
    is_defective: bool
    anomaly_score: float
    threshold: float
    pixel_threshold: float
    defect_area_pct: float = 0.0
    defect_region_count: int = 0
    severity: str = "None"
    inference_time_ms: float
    device: str
    original_image: str
    anomaly_heatmap: str
    defect_overlay: str


class SampleImageItem(BaseModel):
    id: str
    label: str
    category: str
    expected: str
    filename: str
    url: str


class SamplesResponse(BaseModel):
    samples: List[SampleImageItem]


class CompareResponse(BaseModel):
    filename: str
    image_url: str
    category: str
    total_time_ms: float
    results: List[PredictionResponse]


class HistoryItem(BaseModel):
    id: int
    created_at: str
    filename: str
    image_url: str
    heatmap_url: Optional[str] = None
    overlay_url: Optional[str] = None
    category: str
    model: str
    prediction: str
    is_defective: bool
    anomaly_score: float
    threshold: float
    defect_area_pct: float = 0.0
    severity: str = "None"
    inference_time_ms: float


class HistorySummary(BaseModel):
    total_inspections: int
    normal_count: int
    defective_count: int
    defect_rate_pct: float
    avg_inference_time_ms: float
    by_category: List[Dict[str, object]]


class HistoryResponse(BaseModel):
    summary: HistorySummary
    items: List[HistoryItem]
