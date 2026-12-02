"""Phase 3 CLI: Train, calibrate, save/reload, evaluate, and visualize EfficientAD."""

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
from ml.models.efficientad.pipeline import EfficientADPipeline, build_efficientad_transform


def _make_efficientad_dataset(category: str, split: str, image_size: int) -> MVTecCategoryDataset:
    """Use the exact same MVTecCategoryDataset splits, with EfficientAD's [0, 1] transform."""
    ds = MVTecCategoryDataset(
        DATASET_ROOT,
        category,
        split=split,
        image_size=image_size,
        splits_manifest=SPLITS_MANIFEST_PATH if split in {"train", "val"} else None,
    )
    ds.image_transform = build_efficientad_transform(image_size)
    return ds


def run_efficientad(
    category: str,
    model_size: str = "small",
    max_epochs: int = 20,
    lr: float = 1e-4,
    weight_decay: float = 1e-5,
    image_size: int = DEFAULT_IMAGE_SIZE,
    std_multiplier: float = 3.0,
    seed: int = DEFAULT_SEED,
    eval_only: bool = False,
) -> Dict[str, object]:
    set_global_seed(seed)
    device = get_device(prefer_gpu=True)

    ckpt_dir = PROJECT_ROOT / "ml" / "results" / "checkpoints" / "efficientad" / category
    results_dir = PROJECT_ROOT / "ml" / "results" / "efficientad" / category
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"efficientad_{category}.pt"

    print(f"[EfficientAD | {category}] Device: {device} | Size: {model_size} | Epochs: {max_epochs} | Res: {image_size}x{image_size}")

    train_ds = _make_efficientad_dataset(category, "train", image_size)
    val_ds = _make_efficientad_dataset(category, "val", image_size)
    test_ds = _make_efficientad_dataset(category, "test", image_size)

    # EfficientAD paper & Anomalib specify batch_size=1 for training
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=0)
    print(f"[EfficientAD | {category}] Samples -> train_normal={len(train_ds)}, val_normal={len(val_ds)}, test={len(test_ds)}")

    if eval_only:
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found for --eval-only: {ckpt_path}")
        ckpt_size_mb = round(ckpt_path.stat().st_size / (1024 ** 2), 2)
        reloaded, load_time_s = EfficientADPipeline.load_checkpoint(ckpt_path, device=device)
        val_cal = reloaded.val_calibration
        fit_info = {"fit_time_seconds": reloaded.fit_time_seconds, "peak_gpu_memory_mb": 0.0}
        print(f"[EfficientAD | {category}] Loaded existing checkpoint ({ckpt_size_mb} MB) in {load_time_s}s")
    else:
        pipeline = EfficientADPipeline(
            category=category,
            model_size=model_size,
            image_size=image_size,
            device=device,
            load_pretrained_teacher=True,
        )
        fit_info = pipeline.fit(
            train_loader=train_loader,
            val_loader=val_loader,
            max_epochs=max_epochs,
            lr=lr,
            weight_decay=weight_decay,
        )
        print(
            f"[EfficientAD | {category}] Trained in {fit_info['fit_time_seconds']}s | "
            f"final_loss={fit_info['final_loss']} | peak_gpu={fit_info['peak_gpu_memory_mb']} MB"
        )

        val_cal = pipeline.calibrate_thresholds(val_loader, std_multiplier=std_multiplier)
        print(
            f"[EfficientAD | {category}] Validation threshold calibration (normal-only): "
            f"image_thresh={val_cal['image_threshold']:.4f}, pixel_thresh={val_cal['pixel_threshold']:.4f}"
        )

        pipeline.save_checkpoint(ckpt_path)
        ckpt_size_mb = round(ckpt_path.stat().st_size / (1024 ** 2), 2)
        del pipeline
        if device.type == "cuda":
            torch.cuda.empty_cache()

        reloaded, load_time_s = EfficientADPipeline.load_checkpoint(ckpt_path, device=device)
        print(f"[EfficientAD | {category}] Checkpoint saved ({ckpt_size_mb} MB) & reloaded cleanly in {load_time_s}s")

    # Warm-up & timed test evaluation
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
        "fit_peak_gpu_memory_mb": fit_info.get("peak_gpu_memory_mb", 0.0),
        "eval_peak_gpu_memory_mb": eval_peak_gpu_mb,
    }

    print(
        f"[EfficientAD | {category}] TEST RESULTS -> "
        f"Image AUROC={img_metrics['image_auroc']:.4f} | "
        f"Precision={img_metrics['precision']:.4f} | Recall={img_metrics['recall']:.4f} | F1={img_metrics['f1_score']:.4f} | "
        f"Pixel AUROC={px_metrics['pixel_auroc']:.4f} | AUPRO={px_metrics['aupro']:.4f} | "
        f"Avg Inf={perf_metrics['avg_inference_time_ms']:.2f} ms"
    )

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
        f"EfficientAD ({category}) — Image-Level ROC Curve",
        results_dir / "roc_curve.png",
    )
    plot_confusion_matrix(
        img_metrics["confusion_matrix"],
        f"EfficientAD ({category}) — Confusion Matrix",
        results_dir / "confusion_matrix.png",
    )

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
        title=f"EfficientAD ({category.replace('_', ' ').title()}) — Test Predictions & Anomaly Maps",
        output_path=results_dir / "prediction_examples.png",
    )

    metrics_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": "efficientad",
        "category": category,
        "checkpoint_path": str(ckpt_path),
        "config": {
            "model_size": model_size,
            "max_epochs": max_epochs,
            "lr": lr,
            "weight_decay": weight_decay,
            "image_size": image_size,
            "batch_size": 1,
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
        "train_history": reloaded.train_history,
        "environment": collect_environment_info(),
    }

    metrics_path = results_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"[EfficientAD | {category}] Saved metrics & visuals to: {results_dir}")
    return metrics_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate Anomalib EfficientAD on MVTec AD")
    parser.add_argument("--category", type=str, default="bottle", choices=["bottle", "screw", "metal_nut"])
    parser.add_argument("--model-size", type=str, default="small", choices=["small", "medium"])
    parser.add_argument("--max-epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--std-multiplier", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    run_efficientad(
        category=args.category,
        model_size=args.model_size,
        max_epochs=args.max_epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        image_size=args.image_size,
        std_multiplier=args.std_multiplier,
        seed=args.seed,
        eval_only=args.eval_only,
    )


if __name__ == "__main__":
    main()
