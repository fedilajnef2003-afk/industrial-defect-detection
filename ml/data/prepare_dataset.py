"""Phase 1 CLI: Validate MVTec AD dataset, build splits, verify DataLoaders, and generate reports."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

from torch.utils.data import DataLoader

from ml.data.config import (
    DATASET_ROOT,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_SEED,
    DEFAULT_VAL_RATIO,
    REPORTS_DIR,
    SPLITS_MANIFEST_PATH,
    TARGET_CATEGORIES,
)
from ml.data.dataset import MVTecCategoryDataset, create_train_val_splits
from ml.data.validator import CategoryReport, validate_dataset
from ml.data.visualizer import (
    plot_category_distribution,
    plot_category_samples,
    plot_defect_area_distribution,
    plot_defect_breakdown,
    plot_ground_truth_overlays,
)


def _write_markdown_report(
    reports: Dict[str, CategoryReport],
    splits: Dict[str, dict],
    loader_checks: Dict[str, dict],
    output_path: Path,
) -> Path:
    total_train = sum(r.train_normal_count for r in reports.values())
    total_test_norm = sum(r.test_normal_count for r in reports.values())
    total_test_def = sum(r.test_defective_count for r in reports.values())
    total_masks = sum(r.ground_truth_mask_count for r in reports.values())
    total_issues = sum(len(r.issues) for r in reports.values())

    lines = [
        "# MVTec AD Dataset Validation & Analysis Report",
        "",
        f"- **Generated (UTC):** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        f"- **Dataset Root:** `{DATASET_ROOT}`",
        f"- **Target Categories:** `{', '.join(reports.keys())}`",
        f"- **Target Preprocessing Resolution:** `{DEFAULT_IMAGE_SIZE}x{DEFAULT_IMAGE_SIZE}` (ImageNet mean/std normalized)",
        f"- **Overall Integrity Status:** {'PASS (0 issues)' if total_issues == 0 else f'ISSUES FOUND ({total_issues})'}",
        "",
        "## 1. Category Summary",
        "",
        "| Category | Structure Valid | Train Normal | Train Split | Val Split | Test Normal | Test Defective | GT Masks | Defect Types | Resolutions | Modes | Mean Defect Area (%) |",
        "|---|:---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|",
    ]

    for cat, rep in reports.items():
        sp = splits[cat]
        res_str = ", ".join(f"{k} ({v})" for k, v in rep.image_resolutions.items())
        mode_str = ", ".join(f"{k} ({v})" for k, v in rep.image_modes.items())
        lines.append(
            f"| `{cat}` | {'PASS' if rep.structure_valid else 'FAIL'} | {rep.train_normal_count} | "
            f"{len(sp['train_normal'])} | {len(sp['val_normal'])} | {rep.test_normal_count} | "
            f"{rep.test_defective_count} | {rep.ground_truth_mask_count} | {len(rep.defect_type_counts)} | "
            f"{res_str} | {mode_str} | {rep.mean_defect_area_pct:.2f}% |"
        )

    lines.extend(
        [
            f"| **Total** | — | **{total_train}** | — | — | **{total_test_norm}** | **{total_test_def}** | **{total_masks}** | — | — | — | — |",
            "",
            "## 2. Defect Type Breakdown",
            "",
        ]
    )

    for cat, rep in reports.items():
        lines.append(f"### `{cat}`")
        lines.append("| Defect Type | Test Images |")
        lines.append("|---|---:|")
        for defect, count in rep.defect_type_counts.items():
            lines.append(f"| `{defect}` | {count} |")
        lines.append("")

    lines.extend(
        [
            "## 3. Integrity & Corruption Checks",
            "",
            "| Category | Corrupted Files | Missing Masks | Orphan Masks | Dimension Mismatches |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for cat, rep in reports.items():
        lines.append(
            f"| `{cat}` | {len(rep.corrupted_files)} | {len(rep.missing_masks)} | "
            f"{len(rep.orphan_masks)} | {len(rep.dimension_mismatches)} |"
        )

    lines.extend(
        [
            "",
            "## 4. PyTorch DataLoader & Preprocessing Verification",
            "",
            "Every category was tested with `MVTecCategoryDataset` and `torch.utils.data.DataLoader` (resized to "
            f"`{DEFAULT_IMAGE_SIZE}x{DEFAULT_IMAGE_SIZE}`, ImageNet-normalized, binary `{{0, 1}}` masks):",
            "",
            "| Category | Train Batch Shape | Test Batch Shape | Mask Batch Shape | Mask Unique Values |",
            "|---|---|---|---|---|",
        ]
    )
    for cat, chk in loader_checks.items():
        lines.append(
            f"| `{cat}` | `{chk['train_image_shape']}` | `{chk['test_image_shape']}` | "
            f"`{chk['test_mask_shape']}` | `{chk['mask_unique_values']}` |"
        )

    lines.extend(
        [
            "",
            "## 5. Generated Visualizations",
            "",
            "- `category_distribution.png` — Train/Test Normal vs. Defective image counts",
            "- `defect_breakdown.png` — Per-category defect type distribution",
            "- `defect_area_distribution.png` — Ground-truth defect pixel area distribution (%)",
            "- `<category>_samples.png` — Sample images for normal and all defect classes",
            "- `<category>_mask_overlays.png` — Original image, ground-truth binary mask, and localization overlay",
            "",
            "## 6. Data Leakage Prevention Policy",
            "",
            f"- `train/good` is split reproducibly (`seed={DEFAULT_SEED}`, `val_ratio={DEFAULT_VAL_RATIO}`) into `train_normal` and `val_normal` saved in `ml/data/splits.json`.",
            "- `test/` images and `ground_truth/` masks are strictly excluded from training and validation splits.",
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


def run_pipeline(
    dataset_root: Path = DATASET_ROOT,
    reports_dir: Path = REPORTS_DIR,
    image_size: int = DEFAULT_IMAGE_SIZE,
    val_ratio: float = DEFAULT_VAL_RATIO,
    seed: int = DEFAULT_SEED,
) -> None:
    print(f"[Phase 1] Validating MVTec AD dataset at: {dataset_root}")
    reports = validate_dataset(dataset_root, TARGET_CATEGORIES)

    for cat, rep in reports.items():
        status = "PASS" if rep.structure_valid else "FAIL"
        print(
            f"  - {cat:10s} | {status} | train_good={rep.train_normal_count:3d} "
            f"| test_good={rep.test_normal_count:2d} | test_defect={rep.test_defective_count:3d} "
            f"| masks={rep.ground_truth_mask_count:3d} | issues={len(rep.issues)}"
        )

    print(f"[Phase 1] Generating reproducible train/val split manifest (seed={seed}, val_ratio={val_ratio})...")
    splits = create_train_val_splits(
        dataset_root=dataset_root,
        categories=TARGET_CATEGORIES,
        val_ratio=val_ratio,
        seed=seed,
        output_path=SPLITS_MANIFEST_PATH,
    )

    print("[Phase 1] Verifying PyTorch Dataset & DataLoader preprocessing...")
    loader_checks: Dict[str, dict] = {}
    for cat in TARGET_CATEGORIES:
        train_ds = MVTecCategoryDataset(dataset_root, cat, split="train", image_size=image_size, splits_manifest=SPLITS_MANIFEST_PATH)
        test_ds = MVTecCategoryDataset(dataset_root, cat, split="test", image_size=image_size)
        train_batch = next(iter(DataLoader(train_ds, batch_size=4, shuffle=False, num_workers=0)))
        test_batch = next(iter(DataLoader(test_ds, batch_size=4, shuffle=False, num_workers=0)))
        mask_unique = sorted(float(v) for v in test_batch["mask"].unique().tolist())
        loader_checks[cat] = {
            "train_len": len(train_ds),
            "test_len": len(test_ds),
            "train_image_shape": list(train_batch["image"].shape),
            "test_image_shape": list(test_batch["image"].shape),
            "test_mask_shape": list(test_batch["mask"].shape),
            "mask_unique_values": mask_unique,
        }
        print(f"  - {cat:10s} | train_batch={loader_checks[cat]['train_image_shape']} | test_mask_unique={mask_unique}")

    print(f"[Phase 1] Generating distribution graphs & visual grids in {reports_dir}...")
    reports_dir.mkdir(parents=True, exist_ok=True)
    plot_category_distribution(reports, reports_dir / "category_distribution.png")
    plot_defect_breakdown(reports, reports_dir / "defect_breakdown.png")
    plot_defect_area_distribution(reports, reports_dir / "defect_area_distribution.png")
    for cat in TARGET_CATEGORIES:
        plot_category_samples(dataset_root, cat, reports_dir / f"{cat}_samples.png")
        plot_ground_truth_overlays(dataset_root, cat, reports_dir / f"{cat}_mask_overlays.png")

    json_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_root": str(dataset_root),
        "image_size": image_size,
        "seed": seed,
        "val_ratio": val_ratio,
        "categories": {cat: rep.to_dict() for cat, rep in reports.items()},
        "loader_checks": loader_checks,
    }
    json_path = reports_dir / "validation_report.json"
    json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

    md_path = _write_markdown_report(reports, splits, loader_checks, reports_dir / "validation_report.md")
    print(f"[Phase 1] Done! Reports saved to:\n  - {json_path}\n  - {md_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="MVTec AD Phase 1 Dataset Validation & Preparation")
    parser.add_argument("--dataset-root", type=Path, default=DATASET_ROOT)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--val-ratio", type=float, default=DEFAULT_VAL_RATIO)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    run_pipeline(
        dataset_root=args.dataset_root,
        reports_dir=args.reports_dir,
        image_size=args.image_size,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
