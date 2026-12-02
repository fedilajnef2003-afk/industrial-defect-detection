"""EfficientAD training, validation, checkpointing, and inference using official Anomalib."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from anomalib.models.image.efficient_ad.torch_model import (
    EfficientAdModel,
    EfficientAdModelSize,
    reduce_tensor_elems,
)

from ml.data.config import DEFAULT_IMAGE_SIZE, PROJECT_ROOT
from ml.models.common import calibrate_normal_threshold, collect_environment_info, get_device

PRETRAINED_TEACHER_DIR = (
    PROJECT_ROOT / ".cache" / "anomalib" / "pre_trained" / "efficientad_pretrained_weights"
)


def build_efficientad_transform(image_size: int = DEFAULT_IMAGE_SIZE) -> transforms.Compose:
    """EfficientAD preprocessing: Resize + ToTensor in [0, 1] (no ImageNet normalization)."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size), interpolation=InterpolationMode.BILINEAR),
            transforms.ToTensor(),
        ]
    )


def _make_ood_penalty_batch(
    batch: torch.Tensor,
    rng_aug: transforms.Compose,
) -> torch.Tensor:
    """Generate an out-of-distribution penalty image without leaking any test data.

    Applies strong color distortion, random channel permutation, and patch shuffling to
    an unrelated normal sample so the student cannot trivially generalize to out-of-distribution
    patterns (preserving the official EfficientAD penalty loss term).
    """
    x = batch.detach().clone()
    b, c, h, w = x.shape
    # Patch-shuffle 4x4 grid + strong color jitter + random channel permutation
    grid = 4
    ph, pw = h // grid, w // grid
    patches = x.unfold(2, ph, ph).unfold(3, pw, pw).contiguous().view(b, c, grid * grid, ph, pw)
    perm = torch.randperm(grid * grid, device=x.device)
    patches = patches[:, :, perm, :, :]
    shuffled = (
        patches.view(b, c, grid, grid, ph, pw)
        .permute(0, 1, 2, 4, 3, 5)
        .contiguous()
        .view(b, c, h, w)
    )
    ch_perm = torch.randperm(c, device=x.device)
    shuffled = shuffled[:, ch_perm, :, :]
    shuffled = rng_aug(shuffled.cpu()).to(x.device)
    return shuffled.clamp(0.0, 1.0)


@dataclass
class EfficientADPrediction:
    """Single-image prediction output from EfficientAD."""

    anomaly_score: float
    anomaly_map: np.ndarray  # HxW float32
    is_defective: bool
    prediction: str  # "Defective" | "Normal"
    image_threshold: float
    pixel_threshold: float
    inference_time_ms: float
    model_name: str = "efficientad"
    category: str = ""


class EfficientADPipeline:
    """Wrapper around Anomalib's official EfficientAdModel (Student-Teacher-Autoencoder)."""

    def __init__(
        self,
        category: str,
        model_size: str = "small",
        teacher_out_channels: int = 384,
        padding: bool = False,
        pad_maps: bool = True,
        image_size: int = DEFAULT_IMAGE_SIZE,
        device: Optional[torch.device] = None,
        load_pretrained_teacher: bool = True,
    ) -> None:
        self.category = category
        self.model_size = model_size
        self.teacher_out_channels = teacher_out_channels
        self.padding = padding
        self.pad_maps = pad_maps
        self.image_size = image_size
        self.device = device or get_device(prefer_gpu=True)
        self.transform = build_efficientad_transform(image_size)

        self.model = EfficientAdModel(
            teacher_out_channels=self.teacher_out_channels,
            model_size=EfficientAdModelSize(self.model_size),
            padding=self.padding,
            pad_maps=self.pad_maps,
        ).to(self.device)

        if load_pretrained_teacher:
            teacher_path = PRETRAINED_TEACHER_DIR / f"pretrained_teacher_{self.model_size}.pth"
            if not teacher_path.exists():
                raise FileNotFoundError(
                    f"Pretrained EfficientAD teacher weights not found at: {teacher_path}"
                )
            self.model.teacher.load_state_dict(
                torch.load(teacher_path, map_location=self.device, weights_only=True)
            )
        self.model.teacher.eval()
        for p in self.model.teacher.parameters():
            p.requires_grad = False

        self.image_threshold: float = 0.0
        self.pixel_threshold: float = 0.0
        self.val_calibration: Dict[str, float] = {}
        self.fit_time_seconds: float = 0.0
        self.train_history: Dict[str, object] = {}

    @torch.no_grad()
    def _compute_teacher_mean_std(self, train_loader: DataLoader) -> Dict[str, torch.Tensor]:
        """Compute per-channel mean & std of frozen teacher features on normal training images."""
        self.model.teacher.eval()
        n: Optional[torch.Tensor] = None
        ch_sum: Optional[torch.Tensor] = None
        ch_sum_sq: Optional[torch.Tensor] = None

        for batch in train_loader:
            x = batch["image"].to(self.device, non_blocking=True)
            y = self.model.teacher(x)
            if n is None:
                c = y.shape[1]
                n = torch.zeros((c,), dtype=torch.int64, device=y.device)
                ch_sum = torch.zeros((c,), dtype=torch.float32, device=y.device)
                ch_sum_sq = torch.zeros((c,), dtype=torch.float32, device=y.device)
            n += y[:, 0].numel()
            ch_sum += torch.sum(y, dim=[0, 2, 3])
            ch_sum_sq += torch.sum(y ** 2, dim=[0, 2, 3])

        mean = (ch_sum / n).float()
        std = torch.sqrt(torch.clamp((ch_sum_sq / n) - (mean ** 2), min=1e-12)).float()
        return {"mean": mean[None, :, None, None], "std": std[None, :, None, None]}

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        max_epochs: int = 20,
        lr: float = 1e-4,
        weight_decay: float = 1e-5,
    ) -> Dict[str, object]:
        """Train Student and Autoencoder networks strictly on normal training images."""
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)

        t0 = time.perf_counter()

        # 1. Teacher channel statistics on train_normal
        mean_std = self._compute_teacher_mean_std(train_loader)
        self.model.mean_std.update(mean_std)

        # 2. Optimizer & StepLR matching official Anomalib EfficientAd
        optimizer = torch.optim.Adam(
            list(self.model.student.parameters()) + list(self.model.ae.parameters()),
            lr=lr,
            weight_decay=weight_decay,
        )
        total_steps = max_epochs * len(train_loader)
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=max(1, int(0.95 * total_steps)),
            gamma=0.1,
        )
        ood_aug = transforms.Compose(
            [
                transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.2),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
            ]
        )

        # 3. Training loop (student + autoencoder)
        epoch_losses: List[float] = []
        for epoch in range(1, max_epochs + 1):
            self.model.train()
            self.model.teacher.eval()
            running_loss = 0.0
            steps = 0

            for batch in train_loader:
                x = batch["image"].to(self.device, non_blocking=True)
                x_ood = _make_ood_penalty_batch(x, ood_aug)

                optimizer.zero_grad(set_to_none=True)
                loss_st, loss_ae, loss_stae = self.model(batch=x, batch_imagenet=x_ood)
                loss = loss_st + loss_ae + loss_stae
                loss.backward()
                optimizer.step()
                scheduler.step()

                running_loss += float(loss.item())
                steps += 1

            avg_loss = round(running_loss / max(steps, 1), 4)
            epoch_losses.append(avg_loss)
            if epoch == 1 or epoch % 5 == 0 or epoch == max_epochs:
                print(f"    [EfficientAD | {self.category}] Epoch {epoch:2d}/{max_epochs} | loss={avg_loss:.4f}")

        # 4. Compute map normalization quantiles strictly on val_normal
        self._compute_validation_quantiles(val_loader)
        self.model.eval()

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            peak_mem_mb = round(torch.cuda.max_memory_allocated(self.device) / (1024 ** 2), 2)
        else:
            peak_mem_mb = 0.0

        self.fit_time_seconds = round(time.perf_counter() - t0, 3)
        self.train_history = {
            "max_epochs": max_epochs,
            "total_steps": total_steps,
            "initial_loss": epoch_losses[0] if epoch_losses else 0.0,
            "final_loss": epoch_losses[-1] if epoch_losses else 0.0,
            "epoch_losses": epoch_losses,
        }

        return {
            "fit_time_seconds": self.fit_time_seconds,
            "max_epochs": max_epochs,
            "total_steps": total_steps,
            "final_loss": self.train_history["final_loss"],
            "peak_gpu_memory_mb": peak_mem_mb,
            "device": str(self.device),
        }

    @torch.no_grad()
    def _compute_validation_quantiles(self, val_loader: DataLoader) -> None:
        """Compute qa (90%) and qb (99.5%) quantiles strictly on normal validation maps."""
        self.model.eval()
        maps_st: List[torch.Tensor] = []
        maps_ae: List[torch.Tensor] = []

        for batch in val_loader:
            x = batch["image"].to(self.device, non_blocking=True)
            map_st, map_ae = self.model.get_maps(x, normalize=False)
            maps_st.append(map_st)
            maps_ae.append(map_ae)

        flat_st = reduce_tensor_elems(torch.cat(maps_st, dim=0))
        flat_ae = reduce_tensor_elems(torch.cat(maps_ae, dim=0))
        qa_st = torch.quantile(flat_st, q=0.9).to(self.device)
        qb_st = torch.quantile(flat_st, q=0.995).to(self.device)
        qa_ae = torch.quantile(flat_ae, q=0.9).to(self.device)
        qb_ae = torch.quantile(flat_ae, q=0.995).to(self.device)

        self.model.quantiles.update(
            {"qa_st": qa_st, "qb_st": qb_st, "qa_ae": qa_ae, "qb_ae": qb_ae}
        )

    def calibrate_thresholds(
        self,
        val_loader: DataLoader,
        std_multiplier: float = 3.0,
    ) -> Dict[str, float]:
        """Calibrate image & pixel thresholds strictly on held-out normal validation images."""
        self.model.eval()
        val_scores: List[float] = []
        val_maps: List[np.ndarray] = []

        with torch.no_grad():
            for batch in val_loader:
                x = batch["image"].to(self.device, non_blocking=True)
                preds = self.model(x)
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
        """Run inference on a [0, 1] CHW or BCHW RGB tensor, returning (scores, maps, elapsed_ms)."""
        if image_tensor.ndim == 3:
            image_tensor = image_tensor.unsqueeze(0)

        self.model.eval()
        x = image_tensor.to(self.device, non_blocking=True)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            preds = self.model(x)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        scores = preds.pred_score.detach().cpu().numpy().reshape(-1).astype(np.float32)
        amaps = preds.anomaly_map.detach().cpu().numpy().astype(np.float32)
        if amaps.ndim == 4:
            amaps = amaps[:, 0, :, :]
        return scores, amaps, elapsed_ms

    def predict_image(self, image: Image.Image | Path | str) -> EfficientADPrediction:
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

        return EfficientADPrediction(
            anomaly_score=round(score, 6),
            anomaly_map=amaps[0],
            is_defective=is_def,
            prediction="Defective" if is_def else "Normal",
            image_threshold=self.image_threshold,
            pixel_threshold=self.pixel_threshold,
            inference_time_ms=round(elapsed_ms, 3),
            model_name="efficientad",
            category=self.category,
        )

    def save_checkpoint(self, checkpoint_path: Path) -> Path:
        """Save EfficientAD teacher/student/AE weights, mean_std, quantiles, config, and thresholds."""
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_name": "efficientad",
            "category": self.category,
            "config": {
                "model_size": self.model_size,
                "teacher_out_channels": self.teacher_out_channels,
                "padding": self.padding,
                "pad_maps": self.pad_maps,
                "image_size": self.image_size,
            },
            "thresholds": {
                "image_threshold": self.image_threshold,
                "pixel_threshold": self.pixel_threshold,
            },
            "val_calibration": self.val_calibration,
            "fit_time_seconds": self.fit_time_seconds,
            "train_history": self.train_history,
            "mean_std": {k: v.detach().cpu() for k, v in self.model.mean_std.items()},
            "quantiles": {k: v.detach().cpu() for k, v in self.model.quantiles.items()},
            "model_state_dict": self.model.state_dict(),
            "environment": collect_environment_info(),
        }
        torch.save(payload, checkpoint_path)
        return checkpoint_path

    @classmethod
    def load_checkpoint(
        cls,
        checkpoint_path: Path,
        device: Optional[torch.device] = None,
    ) -> Tuple["EfficientADPipeline", float]:
        """Reload a saved EfficientAD checkpoint and return (pipeline, load_time_seconds)."""
        t0 = time.perf_counter()
        target_device = device or get_device(prefer_gpu=True)
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

        cfg = ckpt["config"]
        pipeline = cls(
            category=ckpt["category"],
            model_size=cfg["model_size"],
            teacher_out_channels=int(cfg["teacher_out_channels"]),
            padding=bool(cfg["padding"]),
            pad_maps=bool(cfg["pad_maps"]),
            image_size=int(cfg["image_size"]),
            device=target_device,
            load_pretrained_teacher=False,
        )

        # Populate mean_std and quantiles before load_state_dict
        pipeline.model.mean_std.update(ckpt["mean_std"])
        pipeline.model.quantiles.update(ckpt["quantiles"])
        pipeline.model.load_state_dict(ckpt["model_state_dict"], strict=True)
        pipeline.model.to(target_device)
        pipeline.model.eval()

        pipeline.image_threshold = float(ckpt["thresholds"]["image_threshold"])
        pipeline.pixel_threshold = float(ckpt["thresholds"]["pixel_threshold"])
        pipeline.val_calibration = ckpt.get("val_calibration", {})
        pipeline.fit_time_seconds = float(ckpt.get("fit_time_seconds", 0.0))
        pipeline.train_history = ckpt.get("train_history", {})

        load_time_s = round(time.perf_counter() - t0, 3)
        return pipeline, load_time_s
