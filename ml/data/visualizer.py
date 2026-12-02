"""Dataset visualization utilities: distribution charts, sample grids, and mask overlays."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from ml.data.config import SUPPORTED_IMAGE_EXTENSIONS
from ml.data.validator import CategoryReport


def _configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#F8FAFC",
            "axes.edgecolor": "#CBD5E1",
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
        }
    )


def plot_category_distribution(reports: Dict[str, CategoryReport], output_path: Path) -> Path:
    """Bar chart comparing Train Normal, Test Normal, and Test Defective counts."""
    _configure_plot_style()
    categories = list(reports.keys())
    train_norm = [reports[c].train_normal_count for c in categories]
    test_norm = [reports[c].test_normal_count for c in categories]
    test_def = [reports[c].test_defective_count for c in categories]

    x = np.arange(len(categories))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9, 5))
    b1 = ax.bar(x - width, train_norm, width, label="Train Normal", color="#2563EB")
    b2 = ax.bar(x, test_norm, width, label="Test Normal", color="#10B981")
    b3 = ax.bar(x + width, test_def, width, label="Test Defective", color="#EF4444")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{int(h)}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    ax.set_title("MVTec AD Image Counts by Category and Split")
    ax.set_ylabel("Number of Images")
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", " ").title() for c in categories])
    ax.legend()
    ax.set_axisbelow(True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_defect_breakdown(reports: Dict[str, CategoryReport], output_path: Path) -> Path:
    """Horizontal bar charts showing defect type counts per category."""
    _configure_plot_style()
    categories = list(reports.keys())
    fig, axes = plt.subplots(1, len(categories), figsize=(5 * len(categories), 4.5))
    if len(categories) == 1:
        axes = [axes]

    palette = ["#EF4444", "#F97316", "#F59E0B", "#8B5CF6", "#EC4899", "#06B6D4"]
    for ax, cat in zip(axes, categories):
        counts = reports[cat].defect_type_counts
        names = list(counts.keys())
        values = list(counts.values())
        y = np.arange(len(names))
        colors = [palette[i % len(palette)] for i in range(len(names))]
        bars = ax.barh(y, values, color=colors)
        ax.set_yticks(y)
        ax.set_yticklabels([n.replace("_", " ") for n in names])
        ax.invert_yaxis()
        ax.set_xlabel("Test Images")
        ax.set_title(f"{cat.replace('_', ' ').title()} Defects")
        ax.set_axisbelow(True)
        for bar, val in zip(bars, values):
            ax.text(val + 0.5, bar.get_y() + bar.get_height() / 2, str(val), va="center", fontsize=9)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_defect_area_distribution(reports: Dict[str, CategoryReport], output_path: Path) -> Path:
    """Boxplot of ground-truth defective pixel area percentage per category."""
    _configure_plot_style()
    categories = list(reports.keys())
    data = [reports[c].defect_area_pcts for c in categories]

    fig, ax = plt.subplots(figsize=(8, 4.8))
    bp = ax.boxplot(
        data,
        tick_labels=[c.replace("_", " ").title() for c in categories],
        patch_artist=True,
        medianprops={"color": "#0F172A", "linewidth": 2},
    )
    colors = ["#3B82F6", "#8B5CF6", "#F97316"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    ax.set_title("Ground-Truth Defect Area (% of Image Pixels)")
    ax.set_ylabel("Defective Pixel Area (%)")
    ax.set_axisbelow(True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def _first_image(directory: Path) -> Path:
    files = sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )
    return files[0]


def plot_category_samples(dataset_root: Path, category: str, output_path: Path) -> Path:
    """Grid showing one normal sample + one sample from every defect type."""
    _configure_plot_style()
    cat_dir = dataset_root / category
    items: List[tuple[str, Path]] = [("Normal (train/good)", _first_image(cat_dir / "train" / "good"))]

    test_dir = cat_dir / "test"
    for d in sorted(p for p in test_dir.iterdir() if p.is_dir() and p.name != "good"):
        items.append((f"Defect: {d.name}", _first_image(d)))

    cols = min(4, len(items))
    rows = int(np.ceil(len(items) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.6 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, (title, img_path) in zip(axes_flat, items):
        with Image.open(img_path) as img:
            ax.imshow(img.convert("RGB"))
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    for ax in axes_flat[len(items):]:
        ax.axis("off")

    fig.suptitle(f"MVTec AD — {category.replace('_', ' ').title()} Sample Images", fontsize=13, fontweight="bold")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)
    return output_path


def plot_ground_truth_overlays(dataset_root: Path, category: str, output_path: Path) -> Path:
    """Side-by-side visualization of defective image, binary GT mask, and red overlay."""
    _configure_plot_style()
    cat_dir = dataset_root / category
    test_dir = cat_dir / "test"
    gt_dir = cat_dir / "ground_truth"

    defect_dirs = sorted(p for p in test_dir.iterdir() if p.is_dir() and p.name != "good")
    n_rows = len(defect_dirs)

    fig, axes = plt.subplots(n_rows, 3, figsize=(10.5, 3.2 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, defect_dir in enumerate(defect_dirs):
        img_path = _first_image(defect_dir)
        mask_path = gt_dir / defect_dir.name / f"{img_path.stem}_mask.png"

        with Image.open(img_path) as im:
            rgb = np.asarray(im.convert("RGB"))
        with Image.open(mask_path) as m:
            mask = (np.asarray(m.convert("L")) > 0)

        overlay = rgb.copy().astype(np.float32)
        overlay[mask] = overlay[mask] * 0.45 + np.array([255.0, 40.0, 40.0]) * 0.55
        overlay = np.clip(overlay, 0, 255).astype(np.uint8)

        axes[row_idx, 0].imshow(rgb)
        axes[row_idx, 0].set_title(f"{defect_dir.name} — Original", fontsize=10)
        axes[row_idx, 0].axis("off")

        axes[row_idx, 1].imshow(mask, cmap="gray")
        axes[row_idx, 1].set_title("Ground-Truth Mask", fontsize=10)
        axes[row_idx, 1].axis("off")

        axes[row_idx, 2].imshow(overlay)
        axes[row_idx, 2].set_title("Defect Localization Overlay", fontsize=10)
        axes[row_idx, 2].axis("off")

    fig.suptitle(
        f"MVTec AD — {category.replace('_', ' ').title()} Ground-Truth Masks & Overlays",
        fontsize=13,
        fontweight="bold",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)
    return output_path
