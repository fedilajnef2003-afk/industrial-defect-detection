"""Phase 6 Full-Stack Integration & Edge-Case Verification Suite (via live Vite proxy)."""

from __future__ import annotations

import json
import time

import httpx2 as httpx

from ml.data.config import DATASET_ROOT, PROJECT_ROOT, TARGET_CATEGORIES
from ml.inference.registry import SUPPORTED_MODELS

FRONTEND_BASE = "http://127.0.0.1:5173"

SAMPLE_DEFECT_IMAGES = {
    "bottle": DATASET_ROOT / "bottle" / "test" / "broken_large" / "000.png",
    "screw": DATASET_ROOT / "screw" / "test" / "manipulated_front" / "000.png",
    "metal_nut": DATASET_ROOT / "metal_nut" / "test" / "bent" / "000.png",
}

SAMPLE_NORMAL_IMAGES = {
    "bottle": DATASET_ROOT / "bottle" / "test" / "good" / "000.png",
    "screw": DATASET_ROOT / "screw" / "test" / "good" / "000.png",
    "metal_nut": DATASET_ROOT / "metal_nut" / "test" / "good" / "000.png",
}


def wait_for_stack(timeout_s: float = 40.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            r = httpx.get(f"{FRONTEND_BASE}/api/health", timeout=2.0)
            if r.status_code == 200:
                return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("Frontend -> FastAPI proxy did not become healthy in time.")


def run_integration_suite() -> None:
    wait_for_stack()
    with httpx.Client(base_url=FRONTEND_BASE, timeout=90.0) as client:
        # 1. Verify frontend HTML & Vite -> FastAPI proxy health
        r_html = client.get("/")
        assert r_html.status_code == 200 and "VisionQC" in r_html.text
        health = client.get("/api/health").json()
        assert health["status"] == "ok" and health["available_checkpoints"] == 9
        print(f"[PASS] Frontend HTML + Vite->FastAPI proxy healthy (device={health['device']}, gpu={health['gpu_name']})")

        # 2. Verify /api/metrics matches real metrics.json files on disk (zero hardcoded data)
        api_metrics = client.get("/api/metrics").json()["results"]
        assert len(api_metrics) == 9
        for row in api_metrics:
            disk_path = PROJECT_ROOT / "ml" / "results" / row["model"] / row["category"] / "metrics.json"
            disk_data = json.loads(disk_path.read_text(encoding="utf-8"))
            assert row["image_auroc"] == disk_data["image_metrics"]["image_auroc"]
            assert row["pixel_auroc"] == disk_data["pixel_metrics"]["pixel_auroc"]
            assert row["aupro"] == disk_data["pixel_metrics"]["aupro"]
            assert row["image_threshold"] == disk_data["thresholds"]["image_threshold"]
        print("[PASS] Metrics authenticity verified: all 9 /api/metrics rows match disk metrics.json exactly")

        # 3. Verify all 9 (model, category) checkpoints load, predict, and obey thresholds without OOM
        for cat in TARGET_CATEGORIES:
            img_path = SAMPLE_DEFECT_IMAGES[cat]
            for model in SUPPORTED_MODELS:
                with img_path.open("rb") as f:
                    r = client.post(
                        "/api/predict",
                        files={"file": (f"{cat}_defect.png", f, "image/png")},
                        data={"category": cat, "model": model},
                    )
                assert r.status_code == 200, f"Failed {model}/{cat}: {r.text}"
                d = r.json()
                expected_def = d["anomaly_score"] >= d["threshold"]
                assert d["is_defective"] == expected_def, f"Threshold mismatch for {model}/{cat}"
                assert d["prediction"] == ("Defective" if expected_def else "Normal")
                assert d["anomaly_heatmap"].startswith("data:image/png;base64,")
                assert d["defect_overlay"].startswith("data:image/png;base64,")
                # Verify uploaded image reference is served via Vite proxy /uploads/
                r_img = client.get(d["image_url"])
                assert r_img.status_code == 200 and len(r_img.content) > 100
                print(
                    f"  [PASS] {model:11s} | {cat:9s} -> {d['prediction']:9s} "
                    f"(score={d['anomaly_score']:.3f} vs thresh={d['threshold']:.3f}, {d['inference_time_ms']:.1f}ms)"
                )

        # Verify all 9 models remain cached in RAM without reloading from disk
        health_after = client.get("/api/health").json()
        assert len(health_after["loaded_models"]) == 9
        print(f"[PASS] All 9 models cached in memory (GPU LRU active, zero OOM): {len(health_after['loaded_models'])}/9")

        # 4. Verify /api/compare on a normal Bottle image
        with SAMPLE_NORMAL_IMAGES["bottle"].open("rb") as f:
            r_cmp = client.post(
                "/api/compare",
                files={"file": ("bottle_good_000.png", f, "image/png")},
                data={"category": "bottle"},
            )
        assert r_cmp.status_code == 200
        cmp_data = r_cmp.json()
        assert len(cmp_data["results"]) == 3
        assert all(item["prediction"] == "Normal" for item in cmp_data["results"])
        print(f"[PASS] POST /api/compare (normal bottle) -> all 3 models agreed Normal ({cmp_data['total_time_ms']:.1f}ms)")

        # 5. Edge-case error handling
        # 5a. Empty file -> 400
        r_empty = client.post(
            "/api/predict",
            files={"file": ("empty.png", b"", "image/png")},
            data={"category": "bottle", "model": "patchcore"},
        )
        assert r_empty.status_code == 400

        # 5b. Corrupted PNG bytes -> 400
        r_corrupt = client.post(
            "/api/predict",
            files={"file": ("broken.png", b"not_a_real_png_header", "image/png")},
            data={"category": "bottle", "model": "patchcore"},
        )
        assert r_corrupt.status_code == 400

        # 5c. Oversized file (> 10 MB) -> 413
        r_big = client.post(
            "/api/predict",
            files={"file": ("huge.png", b"\x00" * (10 * 1024 * 1024 + 128), "image/png")},
            data={"category": "bottle", "model": "patchcore"},
        )
        assert r_big.status_code == 413

        # 5d. Invalid model -> 422
        r_bad_model = client.post(
            "/api/predict",
            files={"file": ("test.png", b"123", "image/png")},
            data={"category": "bottle", "model": "unknown_model"},
        )
        assert r_bad_model.status_code == 422

        print("[PASS] All edge cases verified (400 empty, 400 corrupt PNG, 413 >10MB, 422 invalid model)")

        # 6. Verify SQLite history saved all predictions
        hist = client.get("/api/history?limit=50").json()
        assert hist["summary"]["total_inspections"] >= 12
        print(
            f"[PASS] SQLite history persisted cleanly: total={hist['summary']['total_inspections']}, "
            f"normal={hist['summary']['normal_count']}, defective={hist['summary']['defective_count']}"
        )


if __name__ == "__main__":
    run_integration_suite()
