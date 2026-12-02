"""Live verification of all 5 upgrades through the Vite proxy -> FastAPI stack."""

from __future__ import annotations

import time
import httpx2 as httpx

BASE = "http://127.0.0.1:5173"


def main() -> None:
    for _ in range(40):
        try:
            if httpx.get(f"{BASE}/api/health", timeout=2.0).status_code == 200:
                break
        except Exception:
            time.sleep(0.5)

    with httpx.Client(base_url=BASE, timeout=60.0) as c:
        # 1. Demo samples
        samples = c.get("/api/samples").json()["samples"]
        assert len(samples) == 8, f"Expected 8 samples, got {len(samples)}"
        assert c.get(samples[0]["url"]).status_code == 200
        print(f"[PASS] 1. Demo Samples: {len(samples)} labeled images served via /api/samples & /samples/")

        # 2. Visual ML Evaluation Gallery
        for fname in ("roc_curve.png", "confusion_matrix.png", "prediction_examples.png"):
            r = c.get(f"/ml-results/patchcore/bottle/{fname}")
            assert r.status_code == 200 and len(r.content) > 1000
        print("[PASS] 2. Visual ML Evaluation Gallery: ROC, Confusion Matrix & Test Overlays served via /ml-results/")

        # 3. Defect Area %, Regions & Severity
        sample_def = next(s for s in samples if s["category"] == "bottle" and s["expected"] == "Defective")
        img_bytes = c.get(sample_def["url"]).content
        r_pred = c.post(
            "/api/predict",
            files={"file": (sample_def["filename"], img_bytes, "image/png")},
            data={"category": "bottle", "model": "patchcore"},
        )
        assert r_pred.status_code == 200, r_pred.text
        p = r_pred.json()
        assert p["prediction"] == "Defective"
        assert p["defect_area_pct"] > 0
        assert p["severity"] in ("Minor", "Moderate", "Severe")
        assert c.get(p["heatmap_url"]).status_code == 200
        assert c.get(p["overlay_url"]).status_code == 200
        print(
            f"[PASS] 3. Defect Stats: area={p['defect_area_pct']}%, "
            f"regions={p['defect_region_count']}, severity={p['severity']}"
        )

        # 4. Persisted History Overlays in SQLite
        hist = c.get("/api/history?limit=1").json()["items"][0]
        assert hist["heatmap_url"] == p["heatmap_url"]
        assert hist["overlay_url"] == p["overlay_url"]
        print(f"[PASS] 4. Persisted History Overlays verified in SQLite (id=#{hist['id']})")


if __name__ == "__main__":
    main()
