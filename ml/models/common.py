"""Shared training, threshold calibration, evaluation, and visualization utilities."""

from __future__ import annotations

import os
import platform
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HOME", str(_PROJECT_ROOT / ".cache" / "huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("MPLCONFIGDIR", str(_PROJECT_ROOT / ".cache" / "matplotlib"))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def set_global_seed(seed: int = 42) -> None:
    """Set reproducible seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(prefer_gpu: bool = True) -> torch.device:
    """Return CUDA device when available and preferred, else CPU."""
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def collect_environment_info() -> Dict[str, str]:
    """Record exact software and hardware versions for reproducibility."""
    import anomalib
    import torchvision

    info = {
        "python": platform.python_version(),
        "os": f"{platform.system()} {platform.release()}",
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "anomalib": anomalib.__version__,
        "cuda_available": str(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    }
    return info


def calibrate_normal_threshold(
    val_image_scores: np.ndarray,
    val_pixel_scores: Optional[np.ndarray] = None,
    std_multiplier: float = 3.0,
) -> Dict[str, float]:
    """Calibrate image & pixel decision thresholds strictly from held-out normal validation data.

    Never touches test labels or test images. Uses `max(mean + k*std, p99)` on normal validation
    scores so the false positive rate on normal products remains low while keeping genuine defects
    clearly above the decision boundary.
    """
    scores = np.asarray(val_image_scores, dtype=np.float64)
    val_mean = float(np.mean(scores))
    val_std = float(np.std(scores))
    val_min = float(np.min(scores))
    val_max = float(np.max(scores))
    val_p95 = float(np.percentile(scores, 95))
    val_p99 = float(np.percentile(scores, 99))

    image_threshold = float(max(val_mean + std_multiplier * val_std, val_p99))

    result: Dict[str, float] = {
        "method": f"normal_val_max(mean+{std_multiplier}std, p99)",
        "val_mean": round(val_mean, 6),
        "val_std": round(val_std, 6),
        "val_min": round(val_min, 6),
        "val_max": round(val_max, 6),
        "val_p95": round(val_p95, 6),
        "val_p99": round(val_p99, 6),
        "image_threshold": round(image_threshold, 6),
    }

    if val_pixel_scores is not None and val_pixel_scores.size > 0:
        px = np.asarray(val_pixel_scores, dtype=np.float64).ravel()
        px_mean = float(np.mean(px))
        px_std = float(np.std(px))
        px_p995 = float(np.percentile(px, 99.5))
        pixel_threshold = float(max(px_mean + std_multiplier * px_std, px_p995))
        result["pixel_val_mean"] = round(px_mean, 6)
        result["pixel_val_std"] = round(px_std, 6)
        result["pixel_val_p995"] = round(px_p995, 6)
        result["pixel_threshold"] = round(pixel_threshold, 6)
    else:
        result["pixel_threshold"] = result["image_threshold"]

    return result


def compute_image_metrics(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    threshold: float,
) -> Dict[str, object]:
    """Compute image-level AUROC, Precision, Recall, F1, and confusion matrix."""
    y_true = np.asarray(y_true, dtype=np.int32)
    y_scores = np.asarray(y_scores, dtype=np.float64)
    y_pred = (y_scores >= threshold).astype(np.int32)

    auroc = float(roc_auc_score(y_true, y_scores))
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    return {
        "image_auroc": round(auroc, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def compute_pixel_metrics(
    gt_masks: np.ndarray,
    anomaly_maps: np.ndarray,
    pixel_threshold: float,
) -> Dict[str, float]:
    """Compute Pixel AUROC, Pixel Precision, Pixel Recall, Pixel F1, and AUPRO."""
    from anomalib.metrics.aupro import _AUPRO

    gt_bin = (np.asarray(gt_masks) > 0.5).astype(np.int32)
    maps = np.asarray(anomaly_maps, dtype=np.float32)

    pixel_auroc = float(roc_auc_score(gt_bin.ravel(), maps.ravel()))
    px_pred = (maps >= pixel_threshold).astype(np.int32)
    px_precision = float(precision_score(gt_bin.ravel(), px_pred.ravel(), zero_division=0))
    px_recall = float(recall_score(gt_bin.ravel(), px_pred.ravel(), zero_division=0))
    px_f1 = float(f1_score(gt_bin.ravel(), px_pred.ravel(), zero_division=0))

    # AUPRO via official Anomalib tensor metric
    aupro_metric = _AUPRO(fpr_limit=0.3)
    aupro_metric.update(
        torch.from_numpy(maps).float(),
        torch.from_numpy(gt_bin).long(),
    )
    aupro_val = float(aupro_metric.compute().item())

    return {
        "pixel_auroc": round(pixel_auroc, 4),
        "pixel_precision": round(px_precision, 4),
        "pixel_recall": round(px_recall, 4),
        "pixel_f1": round(px_f1, 4),
        "aupro": round(aupro_val, 4),
    }


def render_anomaly_heatmap(
    rgb_image: np.ndarray,
    anomaly_map: np.ndarray,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    alpha: float = 0.5,
) -> np.ndarray:
    """Blend a JET anomaly heatmap onto an RGB uint8 image."""
    h, w = rgb_image.shape[:2]
    amap = cv2.resize(anomaly_map.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    lo = float(np.min(amap)) if vmin is None else float(vmin)
    hi = float(np.max(amap)) if vmax is None else float(vmax)
    denom = max(hi - lo, 1e-8)
    norm = np.clip((amap - lo) / denom, 0.0, 1.0)
    heatmap_bgr = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(rgb_image, 1.0 - alpha, heatmap_rgb, alpha, 0)
    return blended


def render_defect_overlay(
    rgb_image: np.ndarray,
    anomaly_map: np.ndarray,
    pixel_threshold: float,
) -> np.ndarray:
    """Highlight predicted defective regions (> pixel_threshold) with red fill + contour."""
    h, w = rgb_image.shape[:2]
    amap = cv2.resize(anomaly_map.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    binary = (amap >= pixel_threshold).astype(np.uint8)

    overlay = rgb_image.copy()
    mask_bool = binary.astype(bool)
    if mask_bool.any():
        overlay_f = overlay.astype(np.float32)
        overlay_f[mask_bool] = overlay_f[mask_bool] * 0.5 + np.array([239.0, 68.0, 68.0]) * 0.5
        overlay = np.clip(overlay_f, 0, 255).astype(np.uint8)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (255, 255, 0), 2)
    return overlay


def plot_roc_curve(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    auroc: float,
    title: str,
    output_path: Path,
) -> Path:
    """Save image-level ROC curve plot."""
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="#2563EB", lw=2.2, label=f"ROC (AUROC = {auroc:.4f})")
    ax.plot([0, 1], [0, 1], color="#94A3B8", lw=1.2, linestyle="--", label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.grid(True, linestyle="--", alpha=0.5)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_confusion_matrix(
    cm_dict: Dict[str, int],
    title: str,
    output_path: Path,
) -> Path:
    """Save 2x2 confusion matrix plot."""
    mat = np.array([[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]])
    fig, ax = plt.subplots(figsize=(5.2, 4.5))
    im = ax.imshow(mat, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred Normal", "Pred Defective"])
    ax.set_yticklabels(["True Normal", "True Defective"])
    ax.set_title(title)

    thresh = mat.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                str(mat[i, j]),
                ha="center",
                va="center",
                fontsize=14,
                fontweight="bold",
                color="white" if mat[i, j] > thresh else "#0F172A",
            )

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def save_prediction_examples(
    records: List[Dict[str, object]],
    pixel_threshold: float,
    image_threshold: float,
    score_vmax: float,
    title: str,
    output_path: Path,
) -> Path:
    """Save 4-column visual comparison grid: Original | GT Mask | Heatmap | Defect Overlay."""
    n = len(records)
    fig, axes = plt.subplots(n, 4, figsize=(13.5, 3.2 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    for row, rec in enumerate(records):
        with Image.open(rec["image_path"]) as im:
            rgb = np.asarray(im.convert("RGB"))
        amap = rec["anomaly_map"]
        gt_mask = rec["gt_mask"]
        score = float(rec["anomaly_score"])
        pred_label = "DEFECTIVE" if score >= image_threshold else "NORMAL"
        true_label = "DEFECTIVE" if int(rec["label"]) == 1 else "NORMAL"
        defect_type = str(rec["defect_type"])

        heatmap = render_anomaly_heatmap(rgb, amap, vmin=0.0, vmax=score_vmax, alpha=0.5)
        overlay = render_defect_overlay(rgb, amap, pixel_threshold=pixel_threshold)

        axes[row, 0].imshow(rgb)
        axes[row, 0].set_title(f"{defect_type} (True: {true_label})", fontsize=9.5)
        axes[row, 0].axis("off")

        axes[row, 1].imshow(gt_mask, cmap="gray", vmin=0, vmax=1)
        axes[row, 1].set_title("Ground-Truth Mask", fontsize=9.5)
        axes[row, 1].axis("off")

        axes[row, 2].imshow(heatmap)
        axes[row, 2].set_title(f"Anomaly Heatmap (Score: {score:.2f})", fontsize=9.5)
        axes[row, 2].axis("off")

        color = "#DC2626" if pred_label == "DEFECTIVE" else "#059669"
        axes[row, 3].imshow(overlay)
        axes[row, 3].set_title(f"Overlay — Pred: {pred_label}", fontsize=9.5, color=color, fontweight="bold")
        axes[row, 3].axis("off")

    fig.suptitle(title, fontsize=13, fontweight="bold")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)
    return output_path
