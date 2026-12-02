"""REST API routes for industrial defect detection and model comparison."""

from __future__ import annotations

import json
from typing import Dict, List, Optional

import torch
from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile

from backend.database import get_history_summary, insert_inspection, list_inspections
from backend.schemas.api import (
    CategoriesResponse,
    CategoryInfo,
    CompareResponse,
    HealthResponse,
    HistoryResponse,
    ModelInfo,
    ModelsResponse,
    PredictionResponse,
    SampleImageItem,
    SamplesResponse,
)
from backend.services.image_service import save_data_url_png, validate_and_load_upload
from ml.data.config import PROJECT_ROOT, TARGET_CATEGORIES
from ml.inference.registry import SUPPORTED_MODELS, get_registry

router = APIRouter(prefix="/api", tags=["Industrial Defect Detection"])

MODEL_METADATA = {
    "patchcore": {
        "label": "PatchCore",
        "architecture": "WideResNet50-2 + Greedy Coreset Memory Bank + k-NN",
        "description": "High-accuracy patch-level memory bank anomaly detection with rotation-invariant localization.",
    },
    "padim": {
        "label": "PaDiM",
        "architecture": "ResNet18 + Per-Patch Multivariate Gaussian (Mahalanobis)",
        "description": "Ultra-fast probabilistic patch distribution modeling using Mahalanobis distance.",
    },
    "efficientad": {
        "label": "EfficientAD",
        "architecture": "PDN-Small Student-Teacher + Autoencoder",
        "description": "Compact student-teacher distillation architecture (~31 MB) with fast loading and strong localization.",
    },
}


def _load_json_if_exists(path) -> Optional[dict]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


@router.get("/health", response_model=HealthResponse, summary="Service & GPU health check")
def health() -> HealthResponse:
    registry = get_registry()
    available = sum(1 for item in registry.available_checkpoints() if item["available"])
    return HealthResponse(
        status="ok",
        device=str(registry.preferred_device),
        gpu_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        cuda_available=torch.cuda.is_available(),
        available_checkpoints=available,
        loaded_models=registry.loaded_keys(),
    )


@router.get("/categories", response_model=CategoriesResponse, summary="List supported industrial categories")
def categories() -> CategoriesResponse:
    registry = get_registry()
    ckpts = registry.available_checkpoints()
    val_report = _load_json_if_exists(PROJECT_ROOT / "reports" / "dataset" / "validation_report.json") or {}
    cat_stats = val_report.get("categories", {})

    items: List[CategoryInfo] = []
    for cat in TARGET_CATEGORIES:
        st = cat_stats.get(cat, {})
        avail_models = [c["model"] for c in ckpts if c["category"] == cat and c["available"]]
        items.append(
            CategoryInfo(
                id=cat,
                label=cat.replace("_", " ").title(),
                train_normal=int(st.get("train_normal_count", 0)),
                test_normal=int(st.get("test_normal_count", 0)),
                test_defective=int(st.get("test_defective_count", 0)),
                defect_types=list(st.get("defect_type_counts", {}).keys()),
                available_models=avail_models,
            )
        )
    return CategoriesResponse(categories=items)


@router.get("/models", response_model=ModelsResponse, summary="List supported anomaly detection models")
def models() -> ModelsResponse:
    registry = get_registry()
    ckpts = registry.available_checkpoints()
    summary = _load_json_if_exists(PROJECT_ROOT / "ml" / "results" / "comparison_summary.json") or {}
    macro = summary.get("model_averages", {})

    items: List[ModelInfo] = []
    for model_id in SUPPORTED_MODELS:
        meta = MODEL_METADATA[model_id]
        avail_cats = [c["category"] for c in ckpts if c["model"] == model_id and c["available"]]
        loaded_cats = [c["category"] for c in ckpts if c["model"] == model_id and c["loaded_in_memory"]]
        items.append(
            ModelInfo(
                id=model_id,
                label=meta["label"],
                architecture=meta["architecture"],
                description=meta["description"],
                available_categories=avail_cats,
                loaded_categories=loaded_cats,
                macro_metrics=macro.get(model_id),
            )
        )
    return ModelsResponse(models=items)


@router.post("/predict", response_model=PredictionResponse, summary="Inspect an image with one selected model")
async def predict(
    file: UploadFile = File(..., description="Industrial product image (PNG, JPG, BMP, WEBP, TIFF)"),
    category: str = Form(..., description="Product category: bottle, screw, or metal_nut"),
    model: str = Form(..., description="Model name: patchcore, padim, or efficientad"),
) -> PredictionResponse:
    category_norm = category.lower().strip()
    model_norm = model.lower().strip()

    if category_norm not in TARGET_CATEGORIES:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid category '{category}'. Must be one of: {list(TARGET_CATEGORIES)}",
        )
    if model_norm not in SUPPORTED_MODELS:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid model '{model}'. Must be one of: {list(SUPPORTED_MODELS)}",
        )

    pil_image, filename, image_url = await validate_and_load_upload(file)
    registry = get_registry()
    try:
        result = registry.predict(pil_image=pil_image, category=category_norm, model_name=model_norm)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

    heatmap_url = save_data_url_png(str(result["anomaly_heatmap"]), prefix="hm")
    overlay_url = save_data_url_png(str(result["defect_overlay"]), prefix="ov")

    saved = insert_inspection(
        filename=filename,
        image_url=image_url,
        heatmap_url=heatmap_url,
        overlay_url=overlay_url,
        category=category_norm,
        model_name=model_norm,
        prediction=str(result["prediction"]),
        is_defective=bool(result["is_defective"]),
        anomaly_score=float(result["anomaly_score"]),
        threshold=float(result["threshold"]),
        defect_area_pct=float(result.get("defect_area_pct", 0.0)),
        severity=str(result.get("severity", "None")),
        inference_time_ms=float(result["inference_time_ms"]),
    )

    return PredictionResponse(
        inspection_id=int(saved["id"]),
        filename=filename,
        image_url=image_url,
        heatmap_url=heatmap_url,
        overlay_url=overlay_url,
        **result,
    )


@router.post("/compare", response_model=CompareResponse, summary="Compare PatchCore, PaDiM, and EfficientAD side-by-side")
async def compare(
    file: UploadFile = File(..., description="Industrial product image (PNG, JPG, BMP, WEBP, TIFF)"),
    category: str = Form(..., description="Product category: bottle, screw, or metal_nut"),
) -> CompareResponse:
    category_norm = category.lower().strip()
    if category_norm not in TARGET_CATEGORIES:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid category '{category}'. Must be one of: {list(TARGET_CATEGORIES)}",
        )

    pil_image, filename, image_url = await validate_and_load_upload(file)
    registry = get_registry()
    try:
        comparison = registry.compare_all(pil_image=pil_image, category=category_norm)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Comparison inference failed: {exc}") from exc

    responses: List[PredictionResponse] = []
    for res in comparison["results"]:
        heatmap_url = save_data_url_png(str(res["anomaly_heatmap"]), prefix="hm")
        overlay_url = save_data_url_png(str(res["defect_overlay"]), prefix="ov")
        saved = insert_inspection(
            filename=filename,
            image_url=image_url,
            heatmap_url=heatmap_url,
            overlay_url=overlay_url,
            category=category_norm,
            model_name=str(res["model"]),
            prediction=str(res["prediction"]),
            is_defective=bool(res["is_defective"]),
            anomaly_score=float(res["anomaly_score"]),
            threshold=float(res["threshold"]),
            defect_area_pct=float(res.get("defect_area_pct", 0.0)),
            severity=str(res.get("severity", "None")),
            inference_time_ms=float(res["inference_time_ms"]),
        )
        responses.append(
            PredictionResponse(
                inspection_id=int(saved["id"]),
                filename=filename,
                image_url=image_url,
                heatmap_url=heatmap_url,
                overlay_url=overlay_url,
                **res,
            )
        )

    return CompareResponse(
        filename=filename,
        image_url=image_url,
        category=category_norm,
        total_time_ms=float(comparison["total_time_ms"]),
        results=responses,
    )


@router.get("/samples", response_model=SamplesResponse, summary="List built-in MVTec AD demo sample images")
def samples(category: Optional[str] = Query(default=None)) -> SamplesResponse:
    samples_dir = PROJECT_ROOT / "demo_samples"
    items: List[SampleImageItem] = []
    if samples_dir.exists():
        for path in sorted(samples_dir.glob("*.png")):
            stem = path.stem
            matched_cat = next((c for c in TARGET_CATEGORIES if stem.startswith(f"{c}_")), None)
            if not matched_cat:
                continue
            if category and matched_cat != category.lower().strip():
                continue
            rest = stem[len(matched_cat) + 1 :]
            expected = "Normal" if rest.upper().startswith("NORMAL") else "Defective"
            pretty_defect = (
                rest.replace("DEFECTIVE_", "").replace("NORMAL", "Good Sample").replace("_", " ").title()
            )
            items.append(
                SampleImageItem(
                    id=stem,
                    label=pretty_defect,
                    category=matched_cat,
                    expected=expected,
                    filename=path.name,
                    url=f"/samples/{path.name}",
                )
            )
    return SamplesResponse(samples=items)


@router.get("/metrics", summary="Retrieve real experimental evaluation metrics across all models and categories")
def metrics(
    category: Optional[str] = Query(default=None, description="Optional category filter"),
    model: Optional[str] = Query(default=None, description="Optional model filter"),
) -> Dict[str, object]:
    summary_path = PROJECT_ROOT / "ml" / "results" / "comparison_summary.json"
    summary = _load_json_if_exists(summary_path)
    if summary is None:
        raise HTTPException(
            status_code=404,
            detail="Evaluation metrics not found. Run `python -m ml.evaluation.compare_models` first.",
        )

    results = summary.get("results", [])
    if category:
        cat_norm = category.lower().strip()
        results = [r for r in results if r["category"] == cat_norm]
    if model:
        model_norm = model.lower().strip()
        results = [r for r in results if r["model"] == model_norm]

    return {
        "generated_at_utc": summary.get("generated_at_utc"),
        "models": summary.get("models", list(SUPPORTED_MODELS)),
        "categories": summary.get("categories", list(TARGET_CATEGORIES)),
        "model_averages": summary.get("model_averages", {}),
        "results": results,
    }


@router.get("/history", response_model=HistoryResponse, summary="Retrieve inspection history and dashboard summary")
def history(
    category: Optional[str] = Query(default=None, description="Filter by category: bottle, screw, metal_nut"),
    model: Optional[str] = Query(default=None, description="Filter by model: patchcore, padim, efficientad"),
    prediction: Optional[str] = Query(default=None, description="Filter by prediction: Normal or Defective"),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> HistoryResponse:
    items = list_inspections(
        category=category,
        model=model,
        prediction=prediction,
        limit=limit,
        offset=offset,
    )
    summary = get_history_summary()
    return HistoryResponse(summary=summary, items=items)
