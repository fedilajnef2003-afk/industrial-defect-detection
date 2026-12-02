"""SQLite persistence layer for inspection history and dashboard analytics."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from ml.data.config import PROJECT_ROOT

DB_PATH: Path = PROJECT_ROOT / "backend" / "inspections.db"


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create the inspections table and safely add new columns if migrating."""
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS inspections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                filename TEXT NOT NULL,
                image_url TEXT NOT NULL,
                category TEXT NOT NULL,
                model_name TEXT NOT NULL,
                prediction TEXT NOT NULL,
                is_defective INTEGER NOT NULL,
                anomaly_score REAL NOT NULL,
                threshold REAL NOT NULL,
                inference_time_ms REAL NOT NULL,
                heatmap_url TEXT,
                overlay_url TEXT,
                defect_area_pct REAL DEFAULT 0.0,
                severity TEXT DEFAULT 'None'
            )
            """
        )
        existing_cols = {
            row["name"] for row in conn.execute("PRAGMA table_info(inspections)").fetchall()
        }
        migrations = [
            ("heatmap_url", "ALTER TABLE inspections ADD COLUMN heatmap_url TEXT"),
            ("overlay_url", "ALTER TABLE inspections ADD COLUMN overlay_url TEXT"),
            ("defect_area_pct", "ALTER TABLE inspections ADD COLUMN defect_area_pct REAL DEFAULT 0.0"),
            ("severity", "ALTER TABLE inspections ADD COLUMN severity TEXT DEFAULT 'None'"),
        ]
        for col, ddl in migrations:
            if col not in existing_cols:
                conn.execute(ddl)
        conn.commit()


def insert_inspection(
    *,
    filename: str,
    image_url: str,
    category: str,
    model_name: str,
    prediction: str,
    is_defective: bool,
    anomaly_score: float,
    threshold: float,
    inference_time_ms: float,
    heatmap_url: Optional[str] = None,
    overlay_url: Optional[str] = None,
    defect_area_pct: float = 0.0,
    severity: str = "None",
) -> Dict[str, object]:
    """Insert a completed inspection record and return it."""
    created_at = datetime.now(timezone.utc).isoformat()
    with _connect() as conn:
        cur = conn.execute(
            """
            INSERT INTO inspections (
                created_at, filename, image_url, category, model_name,
                prediction, is_defective, anomaly_score, threshold, inference_time_ms,
                heatmap_url, overlay_url, defect_area_pct, severity
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                filename,
                image_url,
                category,
                model_name,
                prediction,
                1 if is_defective else 0,
                float(anomaly_score),
                float(threshold),
                float(inference_time_ms),
                heatmap_url,
                overlay_url,
                float(defect_area_pct),
                severity,
            ),
        )
        conn.commit()
        row_id = cur.lastrowid

    return {
        "id": row_id,
        "created_at": created_at,
        "filename": filename,
        "image_url": image_url,
        "heatmap_url": heatmap_url,
        "overlay_url": overlay_url,
        "category": category,
        "model": model_name,
        "prediction": prediction,
        "is_defective": is_defective,
        "anomaly_score": round(float(anomaly_score), 6),
        "threshold": round(float(threshold), 6),
        "defect_area_pct": round(float(defect_area_pct), 3),
        "severity": severity,
        "inference_time_ms": round(float(inference_time_ms), 3),
    }


def list_inspections(
    category: Optional[str] = None,
    model: Optional[str] = None,
    prediction: Optional[str] = None,
    limit: int = 100,
    offset: int = 0,
) -> List[Dict[str, object]]:
    """Query inspection history with optional filters, newest first."""
    clauses: List[str] = []
    params: List[object] = []

    if category:
        clauses.append("category = ?")
        params.append(category.lower().strip())
    if model:
        clauses.append("model_name = ?")
        params.append(model.lower().strip())
    if prediction:
        clauses.append("LOWER(prediction) = ?")
        params.append(prediction.lower().strip())

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"""
        SELECT id, created_at, filename, image_url, heatmap_url, overlay_url,
               category, model_name, prediction, is_defective, anomaly_score,
               threshold, defect_area_pct, severity, inference_time_ms
        FROM inspections
        {where_sql}
        ORDER BY id DESC
        LIMIT ? OFFSET ?
    """
    params.extend([limit, offset])

    with _connect() as conn:
        rows = conn.execute(sql, params).fetchall()

    return [
        {
            "id": r["id"],
            "created_at": r["created_at"],
            "filename": r["filename"],
            "image_url": r["image_url"],
            "heatmap_url": r["heatmap_url"],
            "overlay_url": r["overlay_url"],
            "category": r["category"],
            "model": r["model_name"],
            "prediction": r["prediction"],
            "is_defective": bool(r["is_defective"]),
            "anomaly_score": round(float(r["anomaly_score"]), 6),
            "threshold": round(float(r["threshold"]), 6),
            "defect_area_pct": round(float(r["defect_area_pct"] or 0.0), 3),
            "severity": r["severity"] or "None",
            "inference_time_ms": round(float(r["inference_time_ms"]), 3),
        }
        for r in rows
    ]


def get_history_summary() -> Dict[str, object]:
    """Compute aggregate statistics over all recorded inspections for the Dashboard."""
    with _connect() as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                COALESCE(SUM(CASE WHEN is_defective = 0 THEN 1 ELSE 0 END), 0) AS normal_count,
                COALESCE(SUM(CASE WHEN is_defective = 1 THEN 1 ELSE 0 END), 0) AS defective_count,
                COALESCE(AVG(inference_time_ms), 0.0) AS avg_inference_ms
            FROM inspections
            """
        ).fetchone()

        by_cat_rows = conn.execute(
            """
            SELECT category,
                   COUNT(*) AS total,
                   SUM(CASE WHEN is_defective = 1 THEN 1 ELSE 0 END) AS defective
            FROM inspections
            GROUP BY category
            """
        ).fetchall()

    total = int(row["total"])
    normal = int(row["normal_count"])
    defective = int(row["defective_count"])
    defect_rate = round((defective / total) * 100.0, 2) if total > 0 else 0.0

    return {
        "total_inspections": total,
        "normal_count": normal,
        "defective_count": defective,
        "defect_rate_pct": defect_rate,
        "avg_inference_time_ms": round(float(row["avg_inference_ms"]), 3),
        "by_category": [
            {
                "category": r["category"],
                "total": int(r["total"]),
                "defective": int(r["defective"]),
                "normal": int(r["total"]) - int(r["defective"]),
            }
            for r in by_cat_rows
        ],
    }
