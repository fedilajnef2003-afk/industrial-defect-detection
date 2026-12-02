"""Live HTTP end-to-end verification test suite for the FastAPI backend."""

from __future__ import annotations

import json
import subprocess
import sys
import time

import httpx2 as httpx

from ml.data.config import DATASET_ROOT, PROJECT_ROOT

BASE_URL = "http://127.0.0.1:8000"


def _wait_for_server(timeout_s: float = 40.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            r = httpx.get(f"{BASE_URL}/api/health", timeout=2.0)
            if r.status_code == 200:
                return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("FastAPI server failed to start within timeout.")


def run_tests() -> None:
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8000"],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    try:
        _wait_for_server()
        with httpx.Client(base_url=BASE_URL, timeout=60.0) as client:
            # 1. Swagger UI & OpenAPI schema
            r_docs = client.get("/docs")
            assert r_docs.status_code == 200, f"/docs failed: {r_docs.status_code}"
            r_openapi = client.get("/openapi.json")
            assert r_openapi.status_code == 200
            paths = set(r_openapi.json()["paths"].keys())
            expected_paths = {
                "/api/health",
                "/api/categories",
                "/api/models",
                "/api/predict",
                "/api/compare",
                "/api/metrics",
                "/api/history",
            }
            assert expected_paths.issubset(paths), f"Missing routes: {expected_paths - paths}"
            print("[PASS] Swagger UI (/docs) & OpenAPI schema verified")

            # 2. Health, Categories, Models, Metrics
            health_data = client.get("/api/health").json()
            assert health_data["available_checkpoints"] == 9
            print(f"[PASS] GET /api/health -> device={health_data['device']}, checkpoints={health_data['available_checkpoints']}")

            cats = client.get("/api/categories").json()["categories"]
            assert len(cats) == 3
            print("[PASS] GET /api/categories -> 3 categories returned")

            models = client.get("/api/models").json()["models"]
            assert len(models) == 3
            print("[PASS] GET /api/models -> 3 models returned")

            metrics = client.get("/api/metrics").json()
            assert len(metrics["results"]) == 9
            print("[PASS] GET /api/metrics -> 9 real evaluation records returned")

            # 3. POST /api/predict on real Normal & Defective Bottle images
            good_bottle = DATASET_ROOT / "bottle" / "test" / "good" / "000.png"
            def_bottle = DATASET_ROOT / "bottle" / "test" / "broken_large" / "000.png"

            with good_bottle.open("rb") as f:
                r_pred_norm = client.post(
                    "/api/predict",
                    files={"file": ("good_000.png", f, "image/png")},
                    data={"category": "bottle", "model": "patchcore"},
                )
            assert r_pred_norm.status_code == 200, r_pred_norm.text
            p_norm = r_pred_norm.json()
            assert p_norm["prediction"] == "Normal", p_norm
            assert p_norm["anomaly_heatmap"].startswith("data:image/png;base64,")
            assert p_norm["defect_overlay"].startswith("data:image/png;base64,")
            print(
                f"[PASS] POST /api/predict (normal bottle) -> {p_norm['prediction']} "
                f"(score={p_norm['anomaly_score']:.2f}, thresh={p_norm['threshold']:.2f}, {p_norm['inference_time_ms']:.1f}ms)"
            )

            with def_bottle.open("rb") as f:
                r_pred_def = client.post(
                    "/api/predict",
                    files={"file": ("broken_000.png", f, "image/png")},
                    data={"category": "bottle", "model": "patchcore"},
                )
            assert r_pred_def.status_code == 200, r_pred_def.text
            p_def = r_pred_def.json()
            assert p_def["prediction"] == "Defective", p_def
            print(
                f"[PASS] POST /api/predict (defective bottle) -> {p_def['prediction']} "
                f"(score={p_def['anomaly_score']:.2f}, thresh={p_def['threshold']:.2f}, {p_def['inference_time_ms']:.1f}ms)"
            )

            # Verify model stayed cached in memory
            health_after = client.get("/api/health").json()
            assert "patchcore:bottle" in health_after["loaded_models"]
            print(f"[PASS] Model cached in memory -> loaded_models={health_after['loaded_models']}")

            # 4. POST /api/compare on real defective Metal Nut image
            def_nut = DATASET_ROOT / "metal_nut" / "test" / "bent" / "000.png"
            with def_nut.open("rb") as f:
                r_cmp = client.post(
                    "/api/compare",
                    files={"file": ("bent_000.png", f, "image/png")},
                    data={"category": "metal_nut"},
                )
            assert r_cmp.status_code == 200, r_cmp.text
            cmp_data = r_cmp.json()
            assert len(cmp_data["results"]) == 3
            summary_str = ", ".join(
                f"{item['model']}={item['prediction']}({item['anomaly_score']:.2f}, {item['inference_time_ms']:.1f}ms)"
                for item in cmp_data["results"]
            )
            print(f"[PASS] POST /api/compare (metal_nut bent) -> {summary_str}")

            # 5. GET /api/history with filters
            hist = client.get("/api/history").json()
            assert hist["summary"]["total_inspections"] >= 5
            hist_f = client.get("/api/history?category=metal_nut&model=padim").json()
            assert all(i["category"] == "metal_nut" and i["model"] == "padim" for i in hist_f["items"])
            print(
                f"[PASS] GET /api/history -> total={hist['summary']['total_inspections']}, "
                f"filtered(metal_nut, padim)={len(hist_f['items'])}"
            )

            # 6. Validation & error handling checks
            r_bad_ext = client.post(
                "/api/predict",
                files={"file": ("notes.txt", b"not an image", "text/plain")},
                data={"category": "bottle", "model": "patchcore"},
            )
            assert r_bad_ext.status_code == 400
            r_bad_cat = client.post(
                "/api/predict",
                files={"file": ("test.png", b"123", "image/png")},
                data={"category": "invalid_cat", "model": "patchcore"},
            )
            assert r_bad_cat.status_code == 422
            print("[PASS] Input validation (400 bad file, 422 invalid category) verified")

            # Print example JSON response (truncated base64)
            sample_doc = dict(p_def)
            for k in ("original_image", "anomaly_heatmap", "defect_overlay"):
                sample_doc[k] = sample_doc[k][:55] + "...<base64_png>"
            print("\n=== Example POST /api/predict Response ===")
            print(json.dumps(sample_doc, indent=2))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    run_tests()
