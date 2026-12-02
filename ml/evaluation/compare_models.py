"""Phase 3 Unified Evaluation & Comparison Report Generator (reads real metrics.json files only)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ml.data.config import PROJECT_ROOT, TARGET_CATEGORIES

MODELS = ("patchcore", "padim", "efficientad")
MODEL_LABELS = {
    "patchcore": "PatchCore",
    "padim": "PaDiM",
    "efficientad": "EfficientAD",
}
MODEL_COLORS = {
    "patchcore": "#2563EB",
    "padim": "#10B981",
    "efficientad": "#F97316",
}


def load_all_metrics(results_root: Path) -> List[Dict[str, object]]:
    """Load real metrics.json files for every (model, category) pair that exists."""
    entries: List[Dict[str, object]] = []
    for model in MODELS:
        for category in TARGET_CATEGORIES:
            path = results_root / model / category / "metrics.json"
            if path.exists():
                data = json.loads(path.read_text(encoding="utf-8"))
                entries.append(data)
    return entries


def _configure_style() -> None:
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


def _plot_grouped_metric(
    lookup: Dict[tuple[str, str], dict],
    metric_getter,
    title: str,
    ylabel: str,
    output_path: Path,
    ylim: tuple[float, float] | None = (0.0, 1.08),
    fmt: str = "{:.3f}",
) -> Path:
    _configure_style()
    categories = list(TARGET_CATEGORIES)
    x = np.arange(len(categories))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    for i, model in enumerate(MODELS):
        vals = [metric_getter(lookup[(model, cat)]) if (model, cat) in lookup else 0.0 for cat in categories]
        bars = ax.bar(
            x + (i - 1) * width,
            vals,
            width,
            label=MODEL_LABELS[model],
            color=MODEL_COLORS[model],
        )
        for bar, v in zip(bars, vals):
            ax.annotate(
                fmt.format(v),
                xy=(bar.get_x() + bar.get_width() / 2, v),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", " ").title() for c in categories])
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.legend()
    ax.set_axisbelow(True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def generate_comparison_report() -> Dict[str, object]:
    results_root = PROJECT_ROOT / "ml" / "results"
    reports_dir = PROJECT_ROOT / "reports" / "evaluation"
    reports_dir.mkdir(parents=True, exist_ok=True)

    entries = load_all_metrics(results_root)
    if not entries:
        raise RuntimeError(f"No metrics.json files found under {results_root}")

    lookup: Dict[tuple[str, str], dict] = {
        (e["model"], e["category"]): e for e in entries
    }

    # Generate comparison charts from real metrics
    _plot_grouped_metric(
        lookup,
        lambda d: d["image_metrics"]["image_auroc"],
        "Image-Level AUROC Comparison Across Categories",
        "Image AUROC",
        reports_dir / "image_auroc_comparison.png",
    )
    _plot_grouped_metric(
        lookup,
        lambda d: d["pixel_metrics"]["pixel_auroc"],
        "Pixel-Level AUROC Comparison Across Categories",
        "Pixel AUROC",
        reports_dir / "pixel_auroc_comparison.png",
    )
    _plot_grouped_metric(
        lookup,
        lambda d: d["pixel_metrics"]["aupro"],
        "AUPRO (Localization Overlap) Comparison Across Categories",
        "AUPRO (FPR <= 0.3)",
        reports_dir / "aupro_comparison.png",
    )
    _plot_grouped_metric(
        lookup,
        lambda d: d["performance"]["avg_inference_time_ms"],
        "Average Single-Image Inference Latency (GPU)",
        "Inference Time (ms)",
        reports_dir / "inference_speed_comparison.png",
        ylim=None,
        fmt="{:.1f}ms",
    )

    # Compute per-model averages across categories
    model_averages: Dict[str, Dict[str, float]] = {}
    for model in MODELS:
        m_entries = [lookup[(model, c)] for c in TARGET_CATEGORIES if (model, c) in lookup]
        if not m_entries:
            continue
        model_averages[model] = {
            "categories_evaluated": len(m_entries),
            "avg_image_auroc": round(float(np.mean([e["image_metrics"]["image_auroc"] for e in m_entries])), 4),
            "avg_precision": round(float(np.mean([e["image_metrics"]["precision"] for e in m_entries])), 4),
            "avg_recall": round(float(np.mean([e["image_metrics"]["recall"] for e in m_entries])), 4),
            "avg_f1_score": round(float(np.mean([e["image_metrics"]["f1_score"] for e in m_entries])), 4),
            "avg_pixel_auroc": round(float(np.mean([e["pixel_metrics"]["pixel_auroc"] for e in m_entries])), 4),
            "avg_aupro": round(float(np.mean([e["pixel_metrics"]["aupro"] for e in m_entries])), 4),
            "avg_inference_time_ms": round(float(np.mean([e["performance"]["avg_inference_time_ms"] for e in m_entries])), 3),
            "avg_model_load_time_s": round(float(np.mean([e["performance"]["model_load_time_seconds"] for e in m_entries])), 3),
            "avg_checkpoint_size_mb": round(float(np.mean([e["performance"]["checkpoint_size_mb"] for e in m_entries])), 2),
        }

    # Write machine-readable comparison summary (consumed by FastAPI /api/metrics in Phase 4)
    summary_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "models": list(MODELS),
        "categories": list(TARGET_CATEGORIES),
        "model_averages": model_averages,
        "results": [
            {
                "model": e["model"],
                "model_label": MODEL_LABELS[e["model"]],
                "category": e["category"],
                "image_auroc": e["image_metrics"]["image_auroc"],
                "precision": e["image_metrics"]["precision"],
                "recall": e["image_metrics"]["recall"],
                "f1_score": e["image_metrics"]["f1_score"],
                "confusion_matrix": e["image_metrics"]["confusion_matrix"],
                "pixel_auroc": e["pixel_metrics"]["pixel_auroc"],
                "pixel_precision": e["pixel_metrics"]["pixel_precision"],
                "pixel_recall": e["pixel_metrics"]["pixel_recall"],
                "pixel_f1": e["pixel_metrics"]["pixel_f1"],
                "aupro": e["pixel_metrics"]["aupro"],
                "avg_inference_time_ms": e["performance"]["avg_inference_time_ms"],
                "model_load_time_seconds": e["performance"]["model_load_time_seconds"],
                "fit_time_seconds": e["performance"]["fit_time_seconds"],
                "checkpoint_size_mb": e["performance"]["checkpoint_size_mb"],
                "eval_peak_gpu_memory_mb": e["performance"]["eval_peak_gpu_memory_mb"],
                "image_threshold": e["thresholds"]["image_threshold"],
                "pixel_threshold": e["thresholds"]["pixel_threshold"],
            }
            for e in entries
        ],
    }

    summary_json_path = results_root / "comparison_summary.json"
    summary_json_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    # Write Markdown evaluation report
    lines = [
        "# Multi-Model Evaluation & Comparison Report",
        "",
        f"- **Generated (UTC):** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        "- **Protocol:** All models trained/fitted strictly on `train_normal`, thresholds calibrated strictly on `val_normal` (zero test leakage), and evaluated on the identical held-out MVTec AD `test` sets.",
        "",
        "## 1. Per-Category Detailed Results",
        "",
        "| Category | Model | Image AUROC | Precision | Recall | F1 | Pixel AUROC | AUPRO | Avg Inf (ms) | Load Time (s) | Ckpt (MB) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for cat in TARGET_CATEGORIES:
        for model in MODELS:
            if (model, cat) not in lookup:
                continue
            d = lookup[(model, cat)]
            im = d["image_metrics"]
            px = d["pixel_metrics"]
            pf = d["performance"]
            lines.append(
                f"| `{cat}` | **{MODEL_LABELS[model]}** | {im['image_auroc']:.4f} | {im['precision']:.4f} | "
                f"{im['recall']:.4f} | {im['f1_score']:.4f} | {px['pixel_auroc']:.4f} | {px['aupro']:.4f} | "
                f"{pf['avg_inference_time_ms']:.2f} | {pf['model_load_time_seconds']:.2f} | {pf['checkpoint_size_mb']:.1f} |"
            )

    lines.extend(
        [
            "",
            "## 2. Macro-Average Performance Across Categories",
            "",
            "| Model | Avg Image AUROC | Avg Precision | Avg Recall | Avg F1 | Avg Pixel AUROC | Avg AUPRO | Avg Inf (ms) | Avg Load (s) | Avg Ckpt (MB) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for model in MODELS:
        if model not in model_averages:
            continue
        a = model_averages[model]
        lines.append(
            f"| **{MODEL_LABELS[model]}** | {a['avg_image_auroc']:.4f} | {a['avg_precision']:.4f} | "
            f"{a['avg_recall']:.4f} | {a['avg_f1_score']:.4f} | {a['avg_pixel_auroc']:.4f} | "
            f"{a['avg_aupro']:.4f} | {a['avg_inference_time_ms']:.2f} | {a['avg_model_load_time_s']:.2f} | "
            f"{a['avg_checkpoint_size_mb']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Generated Charts",
            "",
            "- `reports/evaluation/image_auroc_comparison.png`",
            "- `reports/evaluation/pixel_auroc_comparison.png`",
            "- `reports/evaluation/aupro_comparison.png`",
            "- `reports/evaluation/inference_speed_comparison.png`",
        ]
    )

    md_path = reports_dir / "model_comparison_report.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Evaluation] Saved comparison summary & report:\n  - {summary_json_path}\n  - {md_path}")
    return summary_payload


if __name__ == "__main__":
    generate_comparison_report()
