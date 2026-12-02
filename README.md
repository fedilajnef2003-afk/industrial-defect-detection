# AI-Based Industrial Defect Detection and Localization (VisionQC)

A complete university-level industrial visual quality inspection platform built with **PyTorch**, **Anomalib 2.8.0**, **FastAPI**, **SQLite**, and **React + TypeScript + Vite + Tailwind CSS + Recharts**, trained and evaluated on the **MVTec Anomaly Detection (MVTec AD)** benchmark (`bottle`, `screw`, `metal_nut`).

---

## 1. System Architecture

| Layer | Technology | Responsibility |
|---|---|---|
| **Dataset Pipeline (`ml/data/`)** | PyTorch, Pillow, Matplotlib | Structure validation, corrupted/missing-mask checks, ImageNet preprocessing, binary masks, EDA charts, and reproducible 85/15 `train_normal` / `val_normal` split (`ml/data/splits.json`) with **zero test-set leakage** |
| **Deep Learning (`ml/models/`)** | Anomalib 2.8.0, PyTorch CUDA | Official implementations of **PatchCore** (`WideResNet50-2`), **PaDiM** (`ResNet18`), and **EfficientAD** (`PDN-Small` Student-Teacher + Autoencoder) |
| **Evaluation (`ml/evaluation/`)** | scikit-learn, Anomalib `_AUPRO` | Unified test-set benchmark: Image AUROC, Precision, Recall, F1, Pixel AUROC, AUPRO, inference latency, load time, memory usage, comparison tables & charts |
| **Inference & API (`ml/inference/`, `backend/`)** | FastAPI, Uvicorn, OpenCV, SQLite | Thread-safe in-memory `ModelRegistry` with GPU LRU cache (4 GB VRAM safe), upload validation, heatmap & contour overlay rendering, REST API, SQLite inspection history |
| **Web Dashboard (`frontend/`)** | React 19, TypeScript, Vite, Tailwind v4, Recharts, Lucide | 5-page industrial AI dashboard: **Dashboard**, **AI Inspection**, **Model Comparison**, **Inspection History**, **Model Performance** |

---

## 2. Verified Experimental Results (NVIDIA GeForce GTX 1650, 4 GB VRAM)

All 9 models (`3 models × 3 categories`) were trained/fitted strictly on `train_normal`, threshold-calibrated strictly on `val_normal` (`max(mean + 3σ, p99)`), checkpoint-reloaded, and evaluated on the identical held-out MVTec AD test sets:

### Per-Category Results

| Category | Model | Image AUROC | Precision | Recall | F1 | Pixel AUROC | AUPRO | Avg Inf (ms) | Load (s) | Ckpt (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bottle` | **PatchCore** | **1.0000** | 1.0000 | 1.0000 | **1.0000** | **0.9854** | **0.9453** | 61.45 | 2.07 | 308.7 |
| `bottle` | **PaDiM** | 0.9976 | 1.0000 | 0.9365 | 0.9672 | 0.9776 | 0.9220 | **9.78** | 0.57 | 326.3 |
| `bottle` | **EfficientAD** | **1.0000** | 1.0000 | 0.9683 | 0.9839 | 0.9722 | 0.9006 | 57.71 | **0.09** | **30.8** |
| `screw` | **PatchCore** *(1% coreset)* | **0.9522** | 0.9700 | 0.8151 | **0.8858** | **0.9829** | 0.9216 | 23.42 | 3.30 | 127.7 |
| `screw` | **PaDiM** | 0.7518 | 0.9333 | 0.2353 | 0.3758 | 0.9730 | 0.8932 | **9.05** | 0.58 | 326.3 |
| `screw` | **EfficientAD** | 0.8920 | 1.0000 | 0.3109 | 0.4744 | 0.9796 | **0.9394** | 68.64 | **0.13** | **30.8** |
| `metal_nut` | **PatchCore** | **0.9961** | 0.9892 | 0.9892 | **0.9892** | **0.9865** | **0.9406** | 62.28 | 2.17 | 319.5 |
| `metal_nut` | **PaDiM** | 0.9448 | 0.9710 | 0.7204 | 0.8272 | 0.9418 | 0.8553 | **8.81** | 0.66 | 326.3 |
| `metal_nut` | **EfficientAD** | 0.9604 | 0.9877 | 0.8602 | 0.9195 | 0.9216 | 0.7925 | 67.12 | **0.11** | **30.8** |

### Macro-Average Across Categories

| Model | Avg Image AUROC | Avg F1 | Avg Pixel AUROC | Avg AUPRO | Avg Inf (ms) | Avg Load (s) | Avg Ckpt (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **PatchCore** | **0.9828** | **0.9583** | **0.9849** | **0.9358** | 49.05 | 2.51 | 252.0 |
| **PaDiM** | 0.8981 | 0.7234 | 0.9641 | 0.8902 | **9.22** | 0.60 | 326.3 |
| **EfficientAD** | 0.9508 | 0.7926 | 0.9578 | 0.8775 | 64.49 | **0.11** | **30.8** |

---

## 3. Installation & Setup

### Prerequisites
- Python `3.11.x`
- Node.js `20+` and `npm`
- NVIDIA GPU with CUDA 12.x/13.x driver (or CPU fallback)
- Extracted MVTec AD categories (`bottle/`, `screw/`, `metal_nut/`) under `dataset/mvtec_ad/`

### Backend & ML Environment
```powershell
cd C:\Users\sarra\.gemini\antigravity\scratch\industrial-defect-detection
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\pip.exe install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\pip.exe install -r requirements.txt
```

### Frontend Environment
```powershell
cd frontend
npm install
```

---

## 4. Reproducible Pipeline Commands

### Phase 1 — Dataset Validation & EDA Reports
```powershell
.\.venv\Scripts\python.exe -m ml.data.prepare_dataset
```
Outputs: `reports/dataset/validation_report.md`, `validation_report.json`, distribution charts, sample grids, and ground-truth mask overlays.

### Phases 2 & 3 — Model Training, Evaluation & Unified Comparison
```powershell
# PatchCore
.\.venv\Scripts\python.exe -m ml.models.patchcore.train_eval --category bottle
.\.venv\Scripts\python.exe -m ml.models.patchcore.train_eval --category metal_nut
.\.venv\Scripts\python.exe -m ml.models.patchcore.train_eval --category screw --coreset-ratio 0.01

# PaDiM
.\.venv\Scripts\python.exe -m ml.models.padim.train_eval --category bottle
.\.venv\Scripts\python.exe -m ml.models.padim.train_eval --category metal_nut
.\.venv\Scripts\python.exe -m ml.models.padim.train_eval --category screw

# EfficientAD
.\.venv\Scripts\python.exe -m ml.models.efficientad.train_eval --category bottle --max-epochs 20
.\.venv\Scripts\python.exe -m ml.models.efficientad.train_eval --category metal_nut --max-epochs 20
.\.venv\Scripts\python.exe -m ml.models.efficientad.train_eval --category screw --max-epochs 20

# Unified Comparison Report & Charts
.\.venv\Scripts\python.exe -m ml.evaluation.compare_models
```
*(Add `--eval-only` to any training command to re-evaluate an existing saved checkpoint without retraining.)*

---

## 5. Running the Full-Stack Application

Open two PowerShell terminals:

**Terminal 1 — FastAPI Backend:**
```powershell
cd C:\Users\sarra\.gemini\antigravity\scratch\industrial-defect-detection
.\.venv\Scripts\uvicorn.exe backend.main:app --host 127.0.0.1 --port 8000 --reload
```
- Interactive Swagger API docs: **`http://127.0.0.1:8000/docs`**

**Terminal 2 — React Frontend:**
```powershell
cd C:\Users\sarra\.gemini\antigravity\scratch\industrial-defect-detection\frontend
npm run dev -- --host 127.0.0.1 --port 5173
```
- Web Application: **`http://127.0.0.1:5173`**

### Running Automated Verification Suites
```powershell
# Backend API unit & live HTTP tests:
.\.venv\Scripts\python.exe -m backend.test_api

# Full-stack 9-model, Vite proxy, threshold & edge-case integration tests (requires both servers running):
.\.venv\Scripts\python.exe -m backend.test_integration
```

---

## 6. University Presentation & Live Demo Script

1. **Dashboard (`http://127.0.0.1:5173`)**:
   - Point out the sidebar showing live **Backend API Online**, **GTX 1650 GPU**, and **9/9 checkpoints**.
   - Show the live inspection KPIs, real MVTec AD Image AUROC chart, and recent SQLite inspection log.
2. **AI Inspection (Live Normal vs. Defective Demo)**:
   - Select **Bottle** + **PatchCore**.
   - Upload `dataset/mvtec_ad/bottle/test/good/000.png` → click **Analyze Image** → shows **Normal** (`score ≈ 23.76 < threshold 36.59`) with a clean cool heatmap.
   - Upload `dataset/mvtec_ad/bottle/test/broken_large/000.png` → click **Analyze Image** → shows **Defective** (`score ≈ 62.74 > threshold 36.59`) in ~65 ms with pinpoint red heatmap & yellow defect contour overlay. Click **Download Overlay PNG** or **Download JSON Report**.
3. **Model Comparison (3-Way Side-by-Side)**:
   - Select **Metal Nut**, upload `dataset/mvtec_ad/metal_nut/test/bent/000.png` → click **Compare All Models**.
   - Show all three models (**PatchCore**, **PaDiM**, **EfficientAD**) agreeing **Defective**, compare their inference latencies (PaDiM ~7–10 ms vs. PatchCore/EfficientAD ~60–80 ms), and toggle **Anomaly Heatmap / Defect Overlay**.
4. **Inspection History**:
   - Show that every demo inspection was automatically persisted to SQLite with thumbnails; demonstrate filtering by **Category**, **Model**, and **Prediction**.
5. **Model Performance**:
   - Present the real experimental tables & charts: highlight **PatchCore** (best accuracy, **98.28%** avg Image AUROC), **PaDiM** (fastest inference, **9.22 ms**, spatial-alignment trade-off on rotated `screw`), and **EfficientAD** (compact **30.8 MB** checkpoint, **0.11 s** load time, best `screw` **AUPRO 93.94%**).
6. **Swagger UI (`http://127.0.0.1:8000/docs`)**:
   - Briefly show the clean, documented OpenAPI specification behind the dashboard.
