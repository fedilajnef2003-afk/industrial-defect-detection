"""Shared dataset configuration and constants for MVTec AD."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATASET_ROOT: Path = PROJECT_ROOT / "dataset" / "mvtec_ad"
REPORTS_DIR: Path = PROJECT_ROOT / "reports" / "dataset"
SPLITS_MANIFEST_PATH: Path = PROJECT_ROOT / "ml" / "data" / "splits.json"

TARGET_CATEGORIES: Tuple[str, ...] = ("bottle", "screw", "metal_nut")
SUPPORTED_IMAGE_EXTENSIONS: Tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

DEFAULT_IMAGE_SIZE: int = 256
IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)

DEFAULT_SEED: int = 42
DEFAULT_VAL_RATIO: float = 0.15
