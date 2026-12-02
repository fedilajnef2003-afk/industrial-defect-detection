"""PyTorch Dataset, preprocessing transforms, mask handling, and reproducible splits."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from ml.data.config import (
    DEFAULT_IMAGE_SIZE,
    DEFAULT_SEED,
    DEFAULT_VAL_RATIO,
    IMAGENET_MEAN,
    IMAGENET_STD,
    SUPPORTED_IMAGE_EXTENSIONS,
)


@dataclass(frozen=True)
class SampleRecord:
    """Metadata record for a single MVTec AD sample."""

    image_path: Path
    mask_path: Optional[Path]
    label: int  # 0 = normal (good), 1 = defective
    defect_type: str
    split: str  # "train" | "val" | "test"


def build_image_transform(image_size: int = DEFAULT_IMAGE_SIZE) -> transforms.Compose:
    """Standard image preprocessing: RGB resize + tensor conversion + ImageNet normalization."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size), interpolation=InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_mask_transform(image_size: int = DEFAULT_IMAGE_SIZE) -> transforms.Compose:
    """Binary mask preprocessing: nearest-neighbor resize + binary {0.0, 1.0} tensor."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size), interpolation=InterpolationMode.NEAREST),
            transforms.ToTensor(),
            transforms.Lambda(lambda t: (t > 0.5).float()),
        ]
    )


def denormalize_image(tensor: torch.Tensor) -> np.ndarray:
    """Convert a normalized CHW float tensor back to an HWC uint8 RGB numpy image."""
    mean = torch.tensor(IMAGENET_MEAN, dtype=tensor.dtype, device=tensor.device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=tensor.dtype, device=tensor.device).view(3, 1, 1)
    unnorm = (tensor * std + mean).clamp(0.0, 1.0)
    return (unnorm.permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)


def create_train_val_splits(
    dataset_root: Path,
    categories: Tuple[str, ...],
    val_ratio: float = DEFAULT_VAL_RATIO,
    seed: int = DEFAULT_SEED,
    output_path: Optional[Path] = None,
) -> Dict[str, Dict[str, List[str]]]:
    """Create reproducible train/val splits strictly from train/good (zero test leakage)."""
    rng = random.Random(seed)
    splits: Dict[str, Dict[str, List[str]]] = {}

    for category in categories:
        good_dir = dataset_root / category / "train" / "good"
        images = sorted(
            p for p in good_dir.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        )
        rel_paths = [p.relative_to(dataset_root).as_posix() for p in images]
        shuffled = rel_paths.copy()
        rng.shuffle(shuffled)

        val_count = max(1, int(round(len(shuffled) * val_ratio)))
        val_files = sorted(shuffled[:val_count])
        train_files = sorted(shuffled[val_count:])

        splits[category] = {
            "seed": seed,
            "val_ratio": val_ratio,
            "train_normal": train_files,
            "val_normal": val_files,
        }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(splits, f, indent=2)

    return splits


class MVTecCategoryDataset(Dataset):
    """PyTorch Dataset for a single MVTec AD category respecting train/val/test separation."""

    def __init__(
        self,
        dataset_root: Path,
        category: str,
        split: str = "train",
        image_size: int = DEFAULT_IMAGE_SIZE,
        splits_manifest: Optional[Path] = None,
    ) -> None:
        if split not in {"train", "val", "test", "train_all"}:
            raise ValueError(f"Unsupported split '{split}'. Use train, val, test, or train_all.")

        self.dataset_root = Path(dataset_root)
        self.category = category
        self.split = split
        self.image_size = image_size
        self.image_transform = build_image_transform(image_size)
        self.mask_transform = build_mask_transform(image_size)
        self.samples: List[SampleRecord] = self._load_samples(splits_manifest)

    def _load_samples(self, splits_manifest: Optional[Path]) -> List[SampleRecord]:
        cat_dir = self.dataset_root / self.category
        records: List[SampleRecord] = []

        if self.split in {"train", "val"}:
            if splits_manifest is None or not splits_manifest.exists():
                raise FileNotFoundError(
                    f"Split manifest required for '{self.split}' split: {splits_manifest}"
                )
            with splits_manifest.open("r", encoding="utf-8") as f:
                manifest = json.load(f)
            key = "train_normal" if self.split == "train" else "val_normal"
            for rel_path in manifest[self.category][key]:
                records.append(
                    SampleRecord(
                        image_path=self.dataset_root / rel_path,
                        mask_path=None,
                        label=0,
                        defect_type="good",
                        split=self.split,
                    )
                )
            return records

        if self.split == "train_all":
            good_dir = cat_dir / "train" / "good"
            for img_path in sorted(good_dir.iterdir()):
                if img_path.is_file() and img_path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS:
                    records.append(
                        SampleRecord(
                            image_path=img_path,
                            mask_path=None,
                            label=0,
                            defect_type="good",
                            split="train_all",
                        )
                    )
            return records

        # Test split: good + all defect subdirectories + ground-truth masks
        test_dir = cat_dir / "test"
        gt_dir = cat_dir / "ground_truth"
        for sub_dir in sorted(d for d in test_dir.iterdir() if d.is_dir()):
            defect_type = sub_dir.name
            is_normal = defect_type == "good"
            for img_path in sorted(sub_dir.iterdir()):
                if not img_path.is_file() or img_path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
                    continue
                mask_path = None if is_normal else (gt_dir / defect_type / f"{img_path.stem}_mask.png")
                records.append(
                    SampleRecord(
                        image_path=img_path,
                        mask_path=mask_path,
                        label=0 if is_normal else 1,
                        defect_type=defect_type,
                        split="test",
                    )
                )
        return records

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        record = self.samples[idx]
        with Image.open(record.image_path) as img:
            image_tensor = self.image_transform(img.convert("RGB"))

        if record.mask_path is not None and record.mask_path.exists():
            with Image.open(record.mask_path) as m:
                mask_tensor = self.mask_transform(m.convert("L"))
        else:
            mask_tensor = torch.zeros((1, self.image_size, self.image_size), dtype=torch.float32)

        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "label": torch.tensor(record.label, dtype=torch.long),
            "defect_type": record.defect_type,
            "image_path": str(record.image_path),
            "mask_path": str(record.mask_path) if record.mask_path else "",
        }
