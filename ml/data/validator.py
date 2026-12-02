"""MVTec AD structure validation, integrity checks, and dataset statistics."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, UnidentifiedImageError

from ml.data.config import SUPPORTED_IMAGE_EXTENSIONS


@dataclass
class IntegrityIssue:
    """Single dataset validation error or warning."""

    category: str
    severity: str  # "error" | "warning"
    code: str
    path: str
    message: str


@dataclass
class CategoryReport:
    """Validation and statistical summary for a single MVTec AD category."""

    category: str
    exists: bool
    structure_valid: bool
    train_normal_count: int = 0
    test_normal_count: int = 0
    test_defective_count: int = 0
    test_total_count: int = 0
    ground_truth_mask_count: int = 0
    defect_type_counts: Dict[str, int] = field(default_factory=dict)
    image_resolutions: Dict[str, int] = field(default_factory=dict)
    image_modes: Dict[str, int] = field(default_factory=dict)
    mean_defect_area_pct: float = 0.0
    min_defect_area_pct: float = 0.0
    max_defect_area_pct: float = 0.0
    defect_area_pcts: List[float] = field(default_factory=list)
    corrupted_files: List[str] = field(default_factory=list)
    missing_masks: List[str] = field(default_factory=list)
    orphan_masks: List[str] = field(default_factory=list)
    dimension_mismatches: List[str] = field(default_factory=list)
    issues: List[IntegrityIssue] = field(default_factory=list)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["issues"] = [asdict(i) for i in self.issues]
        return data


def _list_image_files(directory: Path) -> List[Path]:
    if not directory.exists() or not directory.is_dir():
        return []
    return sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )


def _inspect_image(path: Path) -> Tuple[Optional[Tuple[int, int]], Optional[str], Optional[str]]:
    """Verify and decode an image file, returning ((width, height), mode, error_msg)."""
    if path.stat().st_size == 0:
        return None, None, "Zero-byte file"
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            img.load()
            return img.size, img.mode, None
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return None, None, str(exc)


def validate_category(dataset_root: Path, category: str) -> CategoryReport:
    """Validate folder layout, image integrity, and ground-truth mask alignment."""
    cat_dir = dataset_root / category
    report = CategoryReport(category=category, exists=cat_dir.exists(), structure_valid=True)

    if not cat_dir.exists():
        report.structure_valid = False
        report.issues.append(
            IntegrityIssue(
                category=category,
                severity="error",
                code="MISSING_CATEGORY",
                path=str(cat_dir),
                message=f"Category directory not found: {cat_dir}",
            )
        )
        return report

    required_dirs = [
        cat_dir / "train" / "good",
        cat_dir / "test" / "good",
        cat_dir / "ground_truth",
    ]
    for req in required_dirs:
        if not req.exists() or not req.is_dir():
            report.structure_valid = False
            report.issues.append(
                IntegrityIssue(
                    category=category,
                    severity="error",
                    code="MISSING_DIRECTORY",
                    path=str(req),
                    message=f"Required MVTec AD directory missing: {req}",
                )
            )

    # Ensure train/ only contains normal ("good") data
    train_dir = cat_dir / "train"
    if train_dir.exists():
        extra_train_dirs = [
            d for d in train_dir.iterdir() if d.is_dir() and d.name != "good"
        ]
        for extra in extra_train_dirs:
            report.structure_valid = False
            report.issues.append(
                IntegrityIssue(
                    category=category,
                    severity="error",
                    code="UNEXPECTED_TRAIN_SUBDIR",
                    path=str(extra),
                    message=f"Unexpected non-normal folder inside train/: {extra.name}",
                )
            )

    # 1. Inspect train/good
    train_good_files = _list_image_files(cat_dir / "train" / "good")
    report.train_normal_count = len(train_good_files)
    if report.train_normal_count == 0:
        report.structure_valid = False
        report.issues.append(
            IntegrityIssue(
                category=category,
                severity="error",
                code="EMPTY_TRAIN_GOOD",
                path=str(cat_dir / "train" / "good"),
                message="No normal training images found in train/good.",
            )
        )

    for img_path in train_good_files:
        size, mode, err = _inspect_image(img_path)
        if err:
            report.corrupted_files.append(str(img_path))
            report.issues.append(
                IntegrityIssue(category, "error", "CORRUPTED_IMAGE", str(img_path), err)
            )
        else:
            res_key = f"{size[0]}x{size[1]}"
            report.image_resolutions[res_key] = report.image_resolutions.get(res_key, 0) + 1
            report.image_modes[mode] = report.image_modes.get(mode, 0) + 1

    # 2. Inspect test/good
    test_good_files = _list_image_files(cat_dir / "test" / "good")
    report.test_normal_count = len(test_good_files)
    for img_path in test_good_files:
        size, mode, err = _inspect_image(img_path)
        if err:
            report.corrupted_files.append(str(img_path))
            report.issues.append(
                IntegrityIssue(category, "error", "CORRUPTED_IMAGE", str(img_path), err)
            )
        else:
            res_key = f"{size[0]}x{size[1]}"
            report.image_resolutions[res_key] = report.image_resolutions.get(res_key, 0) + 1
            report.image_modes[mode] = report.image_modes.get(mode, 0) + 1

    # 3. Inspect test/<defect_type> and align with ground_truth/<defect_type>
    test_dir = cat_dir / "test"
    gt_dir = cat_dir / "ground_truth"
    defect_dirs = sorted(
        d for d in test_dir.iterdir() if d.is_dir() and d.name != "good"
    ) if test_dir.exists() else []

    for defect_dir in defect_dirs:
        defect_name = defect_dir.name
        defect_files = _list_image_files(defect_dir)
        report.defect_type_counts[defect_name] = len(defect_files)
        report.test_defective_count += len(defect_files)

        gt_defect_dir = gt_dir / defect_name
        if not gt_defect_dir.exists():
            report.structure_valid = False
            report.issues.append(
                IntegrityIssue(
                    category,
                    "error",
                    "MISSING_GT_DEFECT_DIR",
                    str(gt_defect_dir),
                    f"Ground-truth directory missing for defect type '{defect_name}'.",
                )
            )
            continue

        expected_mask_names = set()
        for img_path in defect_files:
            img_size, mode, err = _inspect_image(img_path)
            if err:
                report.corrupted_files.append(str(img_path))
                report.issues.append(
                    IntegrityIssue(category, "error", "CORRUPTED_IMAGE", str(img_path), err)
                )
                continue

            res_key = f"{img_size[0]}x{img_size[1]}"
            report.image_resolutions[res_key] = report.image_resolutions.get(res_key, 0) + 1
            report.image_modes[mode] = report.image_modes.get(mode, 0) + 1

            mask_name = f"{img_path.stem}_mask.png"
            expected_mask_names.add(mask_name)
            mask_path = gt_defect_dir / mask_name
            if not mask_path.exists():
                report.missing_masks.append(str(mask_path))
                report.issues.append(
                    IntegrityIssue(
                        category,
                        "error",
                        "MISSING_MASK",
                        str(mask_path),
                        f"Missing ground-truth mask for {img_path.name}",
                    )
                )
                continue

            mask_size, _, mask_err = _inspect_image(mask_path)
            if mask_err:
                report.corrupted_files.append(str(mask_path))
                report.issues.append(
                    IntegrityIssue(category, "error", "CORRUPTED_MASK", str(mask_path), mask_err)
                )
                continue

            report.ground_truth_mask_count += 1
            if mask_size != img_size:
                report.dimension_mismatches.append(f"{img_path.name} ({img_size}) vs {mask_path.name} ({mask_size})")
                report.issues.append(
                    IntegrityIssue(
                        category,
                        "error",
                        "MASK_SIZE_MISMATCH",
                        str(mask_path),
                        f"Mask size {mask_size} does not match image size {img_size}.",
                    )
                )

            with Image.open(mask_path) as m:
                mask_arr = np.asarray(m.convert("L"))
                defect_pct = float((mask_arr > 0).mean() * 100.0)
                report.defect_area_pcts.append(round(defect_pct, 4))

        # Check for orphan masks
        for actual_mask in _list_image_files(gt_defect_dir):
            if actual_mask.name not in expected_mask_names:
                report.orphan_masks.append(str(actual_mask))
                report.issues.append(
                    IntegrityIssue(
                        category,
                        "warning",
                        "ORPHAN_MASK",
                        str(actual_mask),
                        f"Ground-truth mask has no matching test image: {actual_mask.name}",
                    )
                )

    report.test_total_count = report.test_normal_count + report.test_defective_count
    if report.defect_area_pcts:
        report.mean_defect_area_pct = round(float(np.mean(report.defect_area_pcts)), 4)
        report.min_defect_area_pct = round(float(np.min(report.defect_area_pcts)), 4)
        report.max_defect_area_pct = round(float(np.max(report.defect_area_pcts)), 4)

    if report.corrupted_files or report.missing_masks or report.dimension_mismatches:
        report.structure_valid = False

    return report


def validate_dataset(dataset_root: Path, categories: Tuple[str, ...]) -> Dict[str, CategoryReport]:
    """Run full validation across all requested MVTec AD categories."""
    return {cat: validate_category(dataset_root, cat) for cat in categories}
