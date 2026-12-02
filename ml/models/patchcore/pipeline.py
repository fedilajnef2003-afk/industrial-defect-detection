"""PatchCore training, validation, checkpointing, and inference using official Anomalib."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from anomalib.models import Patchcore

from ml.data.config import DEFAULT_IMAGE_SIZE
from ml.data.dataset import build_image_transform
from ml.models.common import calibrate_normal_threshold, collect_environment_info, get_device


@dataclass
class PatchCorePrediction:
    """Single-image prediction output from PatchCore."""

    anomaly_score: float
    anomaly_map: np.ndarray  # HxW float32
    is_defective: bool
    prediction: str  # "Defective" | "Normal"
    image_threshold: float
    pixel_threshold: float
    inference_time_ms: float
    model_name: str = "patchcore"
    category: str = ""


class PatchCorePipeline:
    """Wrapper around Anomalib's official Patchcore (WideResNet50-2 + Coreset Memory Bank)."""

    def __init__(
        self,
        category: str,
        backbone: str = "wide_resnet50_2",
        layers: Tuple[str, ...] = ("layer2", "layer3"),
        coreset_sampling_ratio: float = 0.1,
        num_neighbors: int = 9,
        image_size: int = DEFAULT_IMAGE_SIZE,
        device: Optional[torch.device] = None,
        pre_trained: bool = True,
    ) -> None:
        self.category = category
        self.backbone = backbone
        self.layers = tuple(layers)
        self.coreset_sampling_ratio = coreset_sampling_ratio
        self.num_neighbors = num_neighbors
        self.image_size = image_size
        self.device = device or get_device(prefer_gpu=True)
        self.transform = build_image_transform(image_size)

        self.module = Patchcore(
            backbone=self.backbone,
            layers=self.layers,
            pre_trained=pre_trained,
            coreset_sampling_ratio=self.coreset_sampling_ratio,
            num_neighbors=self.num_neighbors,
            precision="float32",
            pre_processor=False,
            post_processor=False,
            evaluator=False,
            visualizer=False,
        )
        self.module.to(self.device)

        self.image_threshold: float = 0.0
        self.pixel_threshold: float = 0.0
        self.val_calibration: Dict[str, float] = {}
        self.fit_time_seconds: float = 0.0
        self.memory_bank_shape: List[int] = []

    def fit(self, train_loader: DataLoader) -> Dict[str, object]:
        """Extract normal patch features and construct the coreset memory bank."""
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)

        t0 = time.perf_counter()
        self.module.model.train()
        with torch.no_grad():
            for batch in train_loader:
                images = batch["image"].to(self.device, non_blocking=True)
                _ = self.module.model(images)

        # Official Anomalib coreset subsampling
        self.module.fit()
        self.module.model.eval()

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            peak_mem_mb = round(torch.cuda.max_memory_allocated(self.device) / (1024 ** 2), 2)
        else:
            peak_mem_mb = 0.0

        self.fit_time_seconds = round(time.perf_counter() - t0, 3)
        self.memory_bank_shape = list(self.module.model.memory_bank.shape)

        return {
            "fit_time_seconds": self.fit_time_seconds,
            "memory_bank_shape": self.memory_bank_shape,
            "peak_gpu_memory_mb": peak_mem_mb,
            "device": str(self.device),
        }

    def calibrate_thresholds(
        self,
        val_loader: DataLoader,
        std_multiplier: float = 3.0,
    ) -> Dict[str, float]:
        """Run validation on held-out normal images and select thresholds without test leakage."""
        self.module.model.eval()
        val_scores: List[float] = []
        val_maps: List[np.ndarray] = []

        with torch.no_grad():
            for batch in val_loader:
                images = batch["image"].to(self.device, non_blocking=True)
                preds = self.module.model(images)
                scores = preds.pred_score.detach().cpu().numpy().reshape(-1)
                amaps = preds.anomaly_map.detach().cpu().numpy()
                if amaps.ndim == 4:
                    amaps = amaps[:, 0, :, :]
                val_scores.extend(scores.tolist())
                val_maps.append(amaps)

        all_maps = np.concatenate(val_maps, axis=0)
        self.val_calibration = calibrate_normal_threshold(
            val_image_scores=np.array(val_scores, dtype=np.float64),
            val_pixel_scores=all_maps,
            std_multiplier=std_multiplier,
        )
        self.image_threshold = float(self.val_calibration["image_threshold"])
        self.pixel_threshold = float(self.val_calibration["pixel_threshold"])
        return self.val_calibration

    def predict_tensor(self, image_tensor: torch.Tensor) -> Tuple[np.ndarray, np.ndarray, float]:
        """Run inference on a CHW or BCHW normalized tensor, returning (scores, maps, elapsed_ms)."""
        if image_tensor.ndim == 3:
            image_tensor = image_tensor.unsqueeze(0)

        self.module.model.eval()
        x = image_tensor.to(self.device, non_blocking=True)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            preds = self.module.model(x)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        scores = preds.pred_score.detach().cpu().numpy().reshape(-1).astype(np.float32)
        amaps = preds.anomaly_map.detach().cpu().numpy().astype(np.float32)
        if amaps.ndim == 4:
            amaps = amaps[:, 0, :, :]
        return scores, amaps, elapsed_ms

    def predict_image(self, image: Image.Image | Path | str) -> PatchCorePrediction:
        """Run end-to-end single-image inference from a PIL image or file path."""
        if isinstance(image, (str, Path)):
            with Image.open(image) as im:
                pil_img = im.convert("RGB")
        else:
            pil_img = image.convert("RGB")

        tensor = self.transform(pil_img)
        scores, amaps, elapsed_ms = self.predict_tensor(tensor)
        score = float(scores[0])
        is_def = score >= self.image_threshold

        return PatchCorePrediction(
            anomaly_score=round(score, 6),
            anomaly_map=amaps[0],
            is_defective=is_def,
            prediction="Defective" if is_def else "Normal",
            image_threshold=self.image_threshold,
            pixel_threshold=self.pixel_threshold,
            inference_time_ms=round(elapsed_ms, 3),
            model_name="patchcore",
            category=self.category,
        )

    def save_checkpoint(self, checkpoint_path: Path) -> Path:
        """Save model weights, fitted memory bank, config, thresholds, and environment metadata."""
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_name": "patchcore",
            "category": self.category,
            "config": {
                "backbone": self.backbone,
                "layers": list(self.layers),
                "coreset_sampling_ratio": self.coreset_sampling_ratio,
                "num_neighbors": self.num_neighbors,
                "image_size": self.image_size,
            },
            "thresholds": {
                "image_threshold": self.image_threshold,
                "pixel_threshold": self.pixel_threshold,
            },
            "val_calibration": self.val_calibration,
            "fit_time_seconds": self.fit_time_seconds,
            "memory_bank_shape": list(self.module.model.memory_bank.shape),
            "memory_bank": self.module.model.memory_bank.detach().cpu(),
            "model_state_dict": self.module.model.state_dict(),
            "environment": collect_environment_info(),
        }
        torch.save(payload, checkpoint_path)
        return checkpoint_path

    @classmethod
    def load_checkpoint(
        cls,
        checkpoint_path: Path,
        device: Optional[torch.device] = None,
    ) -> Tuple["PatchCorePipeline", float]:
        """Reload a saved PatchCore checkpoint and return (pipeline, load_time_seconds)."""
        t0 = time.perf_counter()
        target_device = device or get_device(prefer_gpu=True)
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

        cfg = ckpt["config"]
        pipeline = cls(
            category=ckpt["category"],
            backbone=cfg["backbone"],
            layers=tuple(cfg["layers"]),
            coreset_sampling_ratio=float(cfg["coreset_sampling_ratio"]),
            num_neighbors=int(cfg["num_neighbors"]),
            image_size=int(cfg["image_size"]),
            device=target_device,
            pre_trained=False,  # weights are loaded directly from checkpoint
        )

        # Resize memory_bank buffer to match saved shape before load_state_dict
        saved_mb = ckpt["memory_bank"]
        pipeline.module.model.memory_bank = saved_mb.clone()
        pipeline.module.model.load_state_dict(ckpt["model_state_dict"], strict=True)
        pipeline.module.to(target_device)
        pipeline.module.model.eval()

        pipeline.image_threshold = float(ckpt["thresholds"]["image_threshold"])
        pipeline.pixel_threshold = float(ckpt["thresholds"]["pixel_threshold"])
        pipeline.val_calibration = ckpt.get("val_calibration", {})
        pipeline.fit_time_seconds = float(ckpt.get("fit_time_seconds", 0.0))
        pipeline.memory_bank_shape = list(pipeline.module.model.memory_bank.shape)

        load_time_s = round(time.perf_counter() - t0, 3)
        return pipeline, load_time_s
