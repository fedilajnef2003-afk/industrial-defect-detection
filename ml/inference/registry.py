"""Thread-safe in-memory Model Registry with GPU LRU caching for 4 GB VRAM safety."""

from __future__ import annotations

import base64
import io
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from ml.data.config import PROJECT_ROOT, TARGET_CATEGORIES
from ml.models.common import get_device, render_anomaly_heatmap, render_defect_overlay
from ml.models.efficientad.pipeline import EfficientADPipeline
from ml.models.padim.pipeline import PaDiMPipeline
from ml.models.patchcore.pipeline import PatchCorePipeline

SUPPORTED_MODELS: Tuple[str, ...] = ("patchcore", "padim", "efficientad")
CHECKPOINTS_ROOT: Path = PROJECT_ROOT / "ml" / "results" / "checkpoints"

MODEL_LOADERS = {
    "patchcore": PatchCorePipeline.load_checkpoint,
    "padim": PaDiMPipeline.load_checkpoint,
    "efficientad": EfficientADPipeline.load_checkpoint,
}


def _rgb_to_data_url(rgb: np.ndarray) -> str:
    """Encode an HWC uint8 RGB numpy array as a PNG base64 data URL."""
    img = Image.fromarray(rgb.astype(np.uint8), mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _move_pipeline(pipeline: Any, device: torch.device) -> None:
    """Move a PatchCore, PaDiM, or EfficientAD pipeline cleanly between GPU and CPU."""
    pipeline.device = device
    if hasattr(pipeline, "module"):
        pipeline.module.to(device)
    elif hasattr(pipeline, "model"):
        pipeline.model.to(device)


class ModelRegistry:
    """Caches trained anomaly detection models in memory with bounded GPU residency.

    - Models are loaded from disk at most once and retained in memory.
    - Up to `max_gpu_models` stay resident on CUDA simultaneously (default 3 so
      `/api/compare` can hold PatchCore + PaDiM + EfficientAD on a 4 GB GPU).
    - Older models are moved to CPU RAM rather than evicted from memory, avoiding
      slow disk reloads while preventing CUDA OOM.
    """

    def __init__(self, max_gpu_models: int = 3) -> None:
        self.preferred_device = get_device(prefer_gpu=True)
        self.max_gpu_models = max_gpu_models
        self._lock = threading.Lock()
        self._models: Dict[Tuple[str, str], Any] = {}
        self._gpu_lru: OrderedDict[Tuple[str, str], None] = OrderedDict()
        self._load_times: Dict[Tuple[str, str], float] = {}

    @staticmethod
    def checkpoint_path(model_name: str, category: str) -> Path:
        return CHECKPOINTS_ROOT / model_name / category / f"{model_name}_{category}.pt"

    def available_checkpoints(self) -> List[Dict[str, object]]:
        items: List[Dict[str, object]] = []
        for model in SUPPORTED_MODELS:
            for category in TARGET_CATEGORIES:
                path = self.checkpoint_path(model, category)
                items.append(
                    {
                        "model": model,
                        "category": category,
                        "available": path.exists(),
                        "loaded_in_memory": (model, category) in self._models,
                        "on_gpu": (model, category) in self._gpu_lru,
                        "checkpoint_size_mb": round(path.stat().st_size / (1024 ** 2), 2) if path.exists() else 0.0,
                    }
                )
        return items

    def loaded_keys(self) -> List[str]:
        with self._lock:
            return [f"{m}:{c}" for (m, c) in self._models.keys()]

    def _ensure_gpu_slot(self, key: Tuple[str, str]) -> None:
        if self.preferred_device.type != "cuda":
            return
        if key in self._gpu_lru:
            self._gpu_lru.move_to_end(key)
            return
        while len(self._gpu_lru) >= self.max_gpu_models:
            evict_key, _ = self._gpu_lru.popitem(last=False)
            if evict_key in self._models:
                _move_pipeline(self._models[evict_key], torch.device("cpu"))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def get_model(self, model_name: str, category: str) -> Any:
        """Return a loaded pipeline ready for inference on the preferred device."""
        model_name = model_name.lower().strip()
        category = category.lower().strip()
        if model_name not in MODEL_LOADERS:
            raise ValueError(f"Unsupported model '{model_name}'. Choose from {SUPPORTED_MODELS}.")
        if category not in TARGET_CATEGORIES:
            raise ValueError(f"Unsupported category '{category}'. Choose from {TARGET_CATEGORIES}.")

        key = (model_name, category)
        with self._lock:
            if key in self._models:
                pipeline = self._models[key]
                if self.preferred_device.type == "cuda" and key not in self._gpu_lru:
                    self._ensure_gpu_slot(key)
                    _move_pipeline(pipeline, self.preferred_device)
                    self._gpu_lru[key] = None
                elif key in self._gpu_lru:
                    self._gpu_lru.move_to_end(key)
                return pipeline

            ckpt = self.checkpoint_path(model_name, category)
            if not ckpt.exists():
                raise FileNotFoundError(
                    f"Trained checkpoint not found for model='{model_name}', category='{category}': {ckpt}"
                )

            self._ensure_gpu_slot(key)
            loader = MODEL_LOADERS[model_name]
            pipeline, load_time_s = loader(ckpt, device=self.preferred_device)
            self._models[key] = pipeline
            self._load_times[key] = load_time_s
            if self.preferred_device.type == "cuda":
                self._gpu_lru[key] = None
            return pipeline

    def predict(
        self,
        pil_image: Image.Image,
        category: str,
        model_name: str,
    ) -> Dict[str, object]:
        """Run single-model inference and render heatmap + defect localization overlay."""
        pipeline = self.get_model(model_name=model_name, category=category)
        rgb_img = pil_image.convert("RGB")

        # Keep visual output crisp & web-friendly (max 512px)
        vis_img = rgb_img.copy()
        vis_img.thumbnail((512, 512), Image.Resampling.LANCZOS)
        vis_rgb = np.asarray(vis_img, dtype=np.uint8)

        with self._lock:
            pred = pipeline.predict_image(rgb_img)

        amap = pred.anomaly_map
        vmax = max(float(np.max(amap)), float(pred.pixel_threshold) * 1.5, 1e-6)
        heatmap_rgb = render_anomaly_heatmap(vis_rgb, amap, vmin=0.0, vmax=vmax, alpha=0.5)
        overlay_rgb = render_defect_overlay(vis_rgb, amap, pixel_threshold=pred.pixel_threshold)

        # Compute real localization statistics from the thresholded anomaly map
        import cv2

        binary_mask = (amap >= pred.pixel_threshold).astype(np.uint8)
        defect_area_pct = round(float(binary_mask.mean() * 100.0), 3)
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        # Filter out 1-pixel noise
        significant_regions = [c for c in contours if cv2.contourArea(c) >= 4.0]
        defect_region_count = len(significant_regions) if pred.is_defective else 0

        if not pred.is_defective:
            severity = "None"
        elif defect_area_pct < 2.0:
            severity = "Minor"
        elif defect_area_pct < 8.0:
            severity = "Moderate"
        else:
            severity = "Severe"

        return {
            "model": pred.model_name,
            "category": pred.category,
            "prediction": pred.prediction,
            "is_defective": pred.is_defective,
            "anomaly_score": round(float(pred.anomaly_score), 6),
            "threshold": round(float(pred.image_threshold), 6),
            "pixel_threshold": round(float(pred.pixel_threshold), 6),
            "defect_area_pct": defect_area_pct,
            "defect_region_count": defect_region_count,
            "severity": severity,
            "inference_time_ms": round(float(pred.inference_time_ms), 3),
            "device": str(pipeline.device),
            "original_image": _rgb_to_data_url(vis_rgb),
            "anomaly_heatmap": _rgb_to_data_url(heatmap_rgb),
            "defect_overlay": _rgb_to_data_url(overlay_rgb),
        }

    def compare_all(self, pil_image: Image.Image, category: str) -> Dict[str, object]:
        """Run PatchCore, PaDiM, and EfficientAD on the exact same image."""
        t0 = time.perf_counter()
        results = [
            self.predict(pil_image=pil_image, category=category, model_name=model)
            for model in SUPPORTED_MODELS
        ]
        total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "category": category,
            "total_time_ms": total_ms,
            "results": results,
        }


_REGISTRY_INSTANCE: Optional[ModelRegistry] = None
_REGISTRY_LOCK = threading.Lock()


def get_registry() -> ModelRegistry:
    """Return process-wide singleton ModelRegistry."""
    global _REGISTRY_INSTANCE
    if _REGISTRY_INSTANCE is None:
        with _REGISTRY_LOCK:
            if _REGISTRY_INSTANCE is None:
                _REGISTRY_INSTANCE = ModelRegistry(max_gpu_models=3)
    return _REGISTRY_INSTANCE
