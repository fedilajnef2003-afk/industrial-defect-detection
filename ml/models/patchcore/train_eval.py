"""Phase 2 CLI: Fit, calibrate, save/reload, evaluate, and visualize PatchCore."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

from ml.data.config import (
    DATASET_ROOT,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_SEED,
    PROJECT_ROOT,
    SPLITS_MANIFEST_PATH,
)
from ml.data.dataset import MVTecCategoryDataset
from ml.models.common import (
    collect_environment_info,
    compute_image_metrics,
    compute_pixel_metrics,
    get_device,
    plot_confusion_matrix,
    plot_roc_curve,
    save_prediction_examples,
    set_global_seed,
)
from ml.models.patchcore.pipeline import PatchCorePipeline


def run_patchcore(
    category: str,
    backbone: str = "wide_resnet50_2",
    coreset_sampling_ratio: float = 0.1,
    num_neighbors: int = 9,
    image_size: int = DEFAULT_IMAGE_SIZE,
    batch_size: int = 8,
    std_multiplier: float = 3.0,
    seed: int = DEFAULT_SEED,
    eval_only: bool = False,
) -> Dict[str, object]:
    set_global_seed(seed)
    device = get_device(prefer_gpu=True)

    ckpt_dir = PROJECT_ROOT / "ml" / "results" / "checkpoints" / "patchcore" / category
    results_dir = PROJECT_ROOT / "ml" / "results" / "patchcore" / category
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"patchcore_{category}.pt"

    print(f"[PatchCore | {category}] Device: {device} | Backbone: {backbone} | Size: {image_size}x{image_size}")

    # 1. Build datasets strictly respecting train/val/test separation
    train_ds = MVTecCategoryDataset(
        DATASET_ROOT, category, split="train", image_size=image_size, splits_manifest=SPLITS_MANIFEST_PATH
    )
    val_ds = MVTecCategoryDataset(
        DATASET_ROOT, category, split="val", image_size=image_size, splits_manifest=SPLITS_MANIFEST_PATH
    )
    test_ds = MVTecCategoryDataset(DATASET_ROOT, category, split="test", image_size=image_size)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    print(f"[PatchCore | {category}] Samples -> train_normal={len(train_ds)}, val_normal={len(val_ds)}, test={len(test_ds)}")

    if eval_only:
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found for --eval-only: {ckpt_path}")
        ckpt_size_mb = round(ckpt_path.stat().st_size / (1024 ** 2), 2)
        reloaded, load_time_s = PatchCorePipeline.load_checkpoint(ckpt_path, device=device)
        val_cal = reloaded.val_calibration
        fit_info = {
            "fit_time_seconds": reloaded.fit_time_seconds,
            "memory_bank_shape": reloaded.memory_bank_shape,
            "peak_gpu_memory_mb": 0.0,
            "device": str(device),
        }
        print(f"[PatchCore | {category}] Loaded existing checkpoint ({ckpt_size_mb} MB) in {load_time_s}s")
    else:
        # 2. Fit official Anomalib PatchCore on train_normal ONLY
        pipeline = PatchCorePipeline(
            category=category,
            backbone=backbone,
            coreset_sampling_ratio=coreset_sampling_ratio,
            num_neighbors=num_neighbors,
            image_size=image_size,
            device=device,
            pre_trained=True,
        )
        fit_info = pipeline.fit(train_loader)
        print(
            f"[PatchCore | {category}] Fitted in {fit_info['fit_time_seconds']}s | "
            f"memory_bank={fit_info['memory_bank_shape']} | peak_gpu={fit_info['peak_gpu_memory_mb']} MB"
        )

        # 3. Calibrate thresholds on val_normal ONLY (zero test leakage)
        val_cal = pipeline.calibrate_thresholds(val_loader, std_multiplier=std_multiplier)
        print(
            f"[PatchCore | {category}] Validation threshold calibration (normal-only): "
            f"image_thresh={val_cal['image_threshold']:.4f}, pixel_thresh={val_cal['pixel_threshold']:.4f} "
            f"(val mean={val_cal['val_mean']:.4f}, std={val_cal['val_std']:.4f}, max={val_cal['val_max']:.4f})"
        )

        # 4. Save checkpoint and verify clean reload from disk
        pipeline.save_checkpoint(ckpt_path)
        ckpt_size_mb = round(ckpt_path.stat().st_size / (1024 ** 2), 2)
        del pipeline
        if device.type == "cuda":
            torch.cuda.empty_cache()

        reloaded, load_time_s = PatchCorePipeline.load_checkpoint(ckpt_path, device=device)
        print(f"[PatchCore | {category}] Checkpoint saved ({ckpt_size_mb} MB) & reloaded cleanly in {load_time_s}s")

    # 5. Evaluate reloaded checkpoint on full held-out test set (single-image timed inference)
    # Warm-up pass on GPU for accurate inference latency measurement
    if len(test_ds) > 0:
        _ = reloaded.predict_tensor(test_ds[0]["image"])

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    y_true: List[int] = []
    y_scores: List[float] = []
    gt_masks: List[np.ndarray] = []
    anomaly_maps: List[np.ndarray] = []
    inference_times_ms: List[float] = []
    detailed_records: List[Dict[str, object]] = []

    for idx in range(len(test_ds)):
        sample = test_ds[idx]
        scores, amaps, elapsed_ms = reloaded.predict_tensor(sample["image"])
        score = float(scores[0])
        amap = amaps[0]
        gt_mask = sample["mask"].numpy()[0]
        label = int(sample["label"].item())
        pred_label = 1 if score >= reloaded.image_threshold else 0

        y_true.append(label)
        y_scores.append(score)
        gt_masks.append(gt_mask)
        anomaly_maps.append(amap)
        inference_times_ms.append(elapsed_ms)

        detailed_records.append(
            {
                "image_path": sample["image_path"],
                "defect_type": sample["defect_type"],
                "label": label,
                "pred_label": pred_label,
                "anomaly_score": score,
                "inference_time_ms": round(elapsed_ms, 3),
                "gt_mask": gt_mask,
                "anomaly_map": amap,
            }
        )

    eval_peak_gpu_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
        if device.type == "cuda"
        else 0.0
    )

    # 6. Compute real Image-level and Pixel-level metrics
    y_true_arr = np.array(y_true, dtype=np.int32)
    y_scores_arr = np.array(y_scores, dtype=np.float64)
    gt_masks_arr = np.stack(gt_masks, axis=0)
    amaps_arr = np.stack(anomaly_maps, axis=0)

    img_metrics = compute_image_metrics(y_true_arr, y_scores_arr, reloaded.image_threshold)
    px_metrics = compute_pixel_metrics(gt_masks_arr, amaps_arr, reloaded.pixel_threshold)

    perf_metrics = {
        "fit_time_seconds": fit_info["fit_time_seconds"],
        "model_load_time_seconds": load_time_s,
        "avg_inference_time_ms": round(float(np.mean(inference_times_ms)), 3),
        "p95_inference_time_ms": round(float(np.percentile(inference_times_ms, 95)), 3),
        "checkpoint_size_mb": ckpt_size_mb,
        "fit_peak_gpu_memory_mb": fit_info["peak_gpu_memory_mb"],
        "eval_peak_gpu_memory_mb": eval_peak_gpu_mb,
    }

    print(
        f"[PatchCore | {category}] TEST RESULTS -> "
        f"Image AUROC={img_metrics['image_auroc']:.4f} | "
        f"Precision={img_metrics['precision']:.4f} | Recall={img_metrics['recall']:.4f} | F1={img_metrics['f1_score']:.4f} | "
        f"Pixel AUROC={px_metrics['pixel_auroc']:.4f} | AUPRO={px_metrics['aupro']:.4f} | "
        f"Avg Inf={perf_metrics['avg_inference_time_ms']:.2f} ms"
    )

    # 7. Save predictions CSV, metrics JSON, ROC curve, confusion matrix, and sample visuals
    csv_path = results_dir / "predictions.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["image_path", "defect_type", "label", "pred_label", "anomaly_score", "inference_time_ms"],
        )
        writer.writeheader()
        for r in detailed_records:
            writer.writerow({k: r[k] for k in writer.fieldnames})

    plot_roc_curve(
        y_true_arr,
        y_scores_arr,
        img_metrics["image_auroc"],
        f"PatchCore ({category}) — Image-Level ROC Curve",
        results_dir / "roc_curve.png",
    )
    plot_confusion_matrix(
        img_metrics["confusion_matrix"],
        f"PatchCore ({category}) — Confusion Matrix",
        results_dir / "confusion_matrix.png",
    )

    # Select representative examples: 2 normal + 1 from each defect type
    example_records: List[Dict[str, object]] = []
    normal_recs = [r for r in detailed_records if r["label"] == 0]
    example_records.extend(normal_recs[:2])
    seen_defects = set()
    for r in detailed_records:
        if r["label"] == 1 and r["defect_type"] not in seen_defects:
            seen_defects.add(r["defect_type"])
            example_records.append(r)

    score_vmax = float(np.percentile(amaps_arr, 99.5))
    save_prediction_examples(
        records=example_records,
        pixel_threshold=reloaded.pixel_threshold,
        image_threshold=reloaded.image_threshold,
        score_vmax=score_vmax,
        title=f"PatchCore ({category.replace('_', ' ').title()}) — Test Predictions & Anomaly Maps",
        output_path=results_dir / "prediction_examples.png",
    )

    metrics_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": "patchcore",
        "category": category,
        "checkpoint_path": str(ckpt_path),
        "config": {
            "backbone": backbone,
            "layers": ["layer2", "layer3"],
            "coreset_sampling_ratio": coreset_sampling_ratio,
            "num_neighbors": num_neighbors,
            "image_size": image_size,
            "batch_size": batch_size,
            "seed": seed,
            "std_multiplier": std_multiplier,
        },
        "dataset_counts": {
            "train_normal": len(train_ds),
            "val_normal": len(val_ds),
            "test_total": len(test_ds),
            "test_normal": int((y_true_arr == 0).sum()),
            "test_defective": int((y_true_arr == 1).sum()),
        },
        "validation_calibration": val_cal,
        "thresholds": {
            "image_threshold": reloaded.image_threshold,
            "pixel_threshold": reloaded.pixel_threshold,
        },
        "image_metrics": img_metrics,
        "pixel_metrics": px_metrics,
        "performance": perf_metrics,
        "memory_bank_shape": reloaded.memory_bank_shape,
        "environment": collect_environment_info(),
    }

    metrics_path = results_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"[PatchCore | {category}] Saved metrics & visuals to: {results_dir}")
    return metrics_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate Anomalib PatchCore on MVTec AD")
    parser.add_argument("--category", type=str, default="bottle", choices=["bottle", "screw", "metal_nut"])
    parser.add_argument("--backbone", type=str, default="wide_resnet50_2")
    parser.add_argument("--coreset-ratio", type=float, default=0.1)
    parser.add_argument("--num-neighbors", type=int, default=9)
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--std-multiplier", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--eval-only", action="store_true", help="Evaluate an already saved checkpoint")
    args = parser.parse_args()

    run_patchcore(
        category=args.category,
        backbone=args.backbone,
        coreset_sampling_ratio=args.coreset_ratio,
        num_neighbors=args.num_neighbors,
        image_size=args.image_size,
        batch_size=args.batch_size,
        std_multiplier=args.std_multiplier,
        seed=args.seed,
        eval_only=args.eval_only,
    )


if __name__ == "__main__":
    main()
