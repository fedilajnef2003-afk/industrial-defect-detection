import { useEffect, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  Columns3,
  Download,
  Expand,
  Gauge,
  Loader2,
  Printer,
  RotateCcw,
  ScanSearch,
  SlidersHorizontal,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { fetchModels, predictImage } from "../api/client";
import { ImageComparisonSlider } from "../components/ImageComparisonSlider";
import { ImageDropzone } from "../components/ImageDropzone";
import { ImageLightbox } from "../components/ImageLightbox";
import { SampleStrip } from "../components/SampleStrip";
import type { ToastKind } from "../components/Toast";
import type { CategoryId, ModelId, ModelInfo, PredictionResponse } from "../types/api";
import { loadPreferences } from "../utils/preferences";

interface InspectPageProps {
  onNotify: (kind: ToastKind, title: string, description?: string) => void;
  onInspectionComplete: () => void;
}

const CATEGORIES: Array<{ id: CategoryId; label: string; desc: string }> = [
  { id: "bottle", label: "Bottle", desc: "Glass rim & contamination" },
  { id: "screw", label: "Screw", desc: "Thread, head & neck" },
  { id: "metal_nut", label: "Metal Nut", desc: "Bent, scratch, flip & color" },
];

const MODEL_FALLBACK: Array<{ id: ModelId; label: string; badge: string }> = [
  { id: "patchcore", label: "PatchCore", badge: "Highest Accuracy" },
  { id: "padim", label: "PaDiM", badge: "Fastest (~9 ms)" },
  { id: "efficientad", label: "EfficientAD", badge: "Compact (31 MB)" },
];

type ViewerMode = "side-by-side" | "slider" | "focus";
type LayerKey = "original_image" | "anomaly_heatmap" | "defect_overlay";

export function InspectPage({ onNotify, onInspectionComplete }: InspectPageProps) {
  const initialPrefs = loadPreferences();
  const [category, setCategory] = useState<CategoryId>(initialPrefs.defaultCategory);
  const [model, setModel] = useState<ModelId>(initialPrefs.defaultModel);
  const [modelMeta, setModelMeta] = useState<ModelInfo[]>([]);
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [progress, setProgress] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<PredictionResponse | null>(null);

  // Interactive CV studio controls
  const [viewerMode, setViewerMode] = useState<ViewerMode>("side-by-side");
  const [sliderTarget, setSliderTarget] = useState<"anomaly_heatmap" | "defect_overlay">(
    "anomaly_heatmap"
  );
  const [focusLayer, setFocusLayer] = useState<LayerKey>("defect_overlay");
  const [focusZoom, setFocusZoom] = useState<number>(1);
  const [lightbox, setLightbox] = useState<{
    src: string;
    title: string;
    filename: string;
  } | null>(null);

  useEffect(() => {
    fetchModels()
      .then(setModelMeta)
      .catch(() => {
        // fallback metadata still works
      });
  }, []);

  useEffect(() => {
    if (!file) {
      setPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const handleAnalyze = async () => {
    if (!file) return;
    setLoading(true);
    setError(null);
    setProgress(18);

    const timer = window.setInterval(() => {
      setProgress((p) => (p !== null && p < 88 ? p + 12 : p));
    }, 180);

    try {
      const res = await predictImage(file, category, model);
      window.clearInterval(timer);
      setProgress(100);
      setResult(res);
      setFocusZoom(1);
      onInspectionComplete();
      onNotify(
        res.is_defective ? "error" : "success",
        `Inspection complete: ${res.prediction}`,
        `${res.model.toUpperCase()} on ${res.category.replace("_", " ")} • Score ${res.anomaly_score.toFixed(3)} (${res.inference_time_ms.toFixed(1)} ms)`
      );
    } catch (err) {
      window.clearInterval(timer);
      const msg = err instanceof Error ? err.message : "Prediction failed.";
      setError(msg);
      onNotify("error", "Inspection failed", msg);
    } finally {
      window.setTimeout(() => setProgress(null), 300);
      setLoading(false);
    }
  };

  const handleDownloadJson = () => {
    if (!result) return;
    const report = {
      inspection_id: result.inspection_id,
      filename: result.filename,
      category: result.category,
      model: result.model,
      prediction: result.prediction,
      is_defective: result.is_defective,
      anomaly_score: result.anomaly_score,
      threshold: result.threshold,
      pixel_threshold: result.pixel_threshold,
      inference_time_ms: result.inference_time_ms,
      device: result.device,
    };
    const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `visionqc_${result.category}_${result.model}_${result.prediction.toLowerCase()}.json`;
    a.click();
    URL.revokeObjectURL(url);
    onNotify("info", "Report downloaded", "Saved inspection metadata JSON.");
  };

  const handleDownloadImage = (src: string, suffix: string) => {
    if (!result) return;
    const a = document.createElement("a");
    a.href = src;
    a.download = `visionqc_${result.category}_${result.model}_${suffix}.png`;
    a.click();
    onNotify("info", "Image downloaded", `Saved ${suffix}.png`);
  };

  // Gauge scale: threshold placed cleanly at 50% of the visual bar
  const gaugeMax = result ? Math.max(result.threshold * 2, result.anomaly_score * 1.1, 1e-6) : 1;
  const scorePct = result ? Math.min(100, (result.anomaly_score / gaugeMax) * 100) : 0;
  const threshPct = result ? Math.min(100, (result.threshold / gaugeMax) * 100) : 50;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-semibold tracking-tight text-slate-900">
          AI Visual Inspection Studio
        </h1>
        <p className="text-sm text-slate-500 mt-0.5">
          Upload a product image, select category & deep learning architecture, and inspect live
          pixel-level anomaly maps.
        </p>
      </div>

      {/* Configuration & Upload Workspace */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 no-print">
        {/* Left: Configuration */}
        <div className="xl:col-span-5 surface-card p-5 space-y-5 flex flex-col justify-between">
          <div className="space-y-5">
            {/* Step 1: Category */}
            <div>
              <div className="flex items-center justify-between mb-2.5">
                <label className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                  1. Product Category
                </label>
                <span className="text-[11px] font-mono text-slate-400">MVTec AD</span>
              </div>
              <div className="grid grid-cols-3 gap-2">
                {CATEGORIES.map((c) => {
                  const active = category === c.id;
                  return (
                    <button
                      key={c.id}
                      type="button"
                      onClick={() => setCategory(c.id)}
                      className={`p-3 rounded-xl border text-left transition-all cursor-pointer ${
                        active
                          ? "border-blue-600 bg-blue-50/70 ring-2 ring-blue-600/15"
                          : "border-slate-200 bg-white hover:border-slate-300 hover:bg-slate-50/70"
                      }`}
                    >
                      <div
                        className={`text-xs font-semibold ${
                          active ? "text-blue-800" : "text-slate-900"
                        }`}
                      >
                        {c.label}
                      </div>
                      <div className="text-[10px] text-slate-500 mt-0.5 leading-snug">
                        {c.desc}
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Step 2: Model */}
            <div>
              <label className="block text-xs font-semibold uppercase tracking-wider text-slate-500 mb-2.5">
                2. Anomaly Detection Model
              </label>
              <div className="space-y-2">
                {MODEL_FALLBACK.map((m) => {
                  const active = model === m.id;
                  const liveInfo = modelMeta.find((x) => x.id === m.id);
                  const auroc = liveInfo?.macro_metrics?.avg_image_auroc;
                  const infMs = liveInfo?.macro_metrics?.avg_inference_time_ms;

                  return (
                    <button
                      key={m.id}
                      type="button"
                      onClick={() => setModel(m.id)}
                      className={`w-full px-3.5 py-2.5 rounded-xl border text-left flex items-center justify-between gap-3 transition-all cursor-pointer ${
                        active
                          ? "border-blue-600 bg-blue-50/70 ring-2 ring-blue-600/15"
                          : "border-slate-200 bg-white hover:border-slate-300 hover:bg-slate-50/70"
                      }`}
                    >
                      <div className="min-w-0">
                        <div className="flex items-center gap-2">
                          <span
                            className={`text-xs font-semibold ${
                              active ? "text-blue-900" : "text-slate-900"
                            }`}
                          >
                            {m.label}
                          </span>
                          <span className="text-[10px] font-medium px-1.5 py-0.5 rounded bg-slate-100 text-slate-600">
                            {m.badge}
                          </span>
                        </div>
                        <div className="text-[11px] text-slate-500 truncate mt-0.5">
                          {liveInfo?.architecture || "Official Anomalib model"}
                        </div>
                      </div>
                      {auroc !== undefined && infMs !== undefined && (
                        <div className="text-right shrink-0">
                          <div className="text-xs font-mono font-semibold text-slate-900">
                            {(auroc * 100).toFixed(1)}%
                          </div>
                          <div className="text-[10px] font-mono text-slate-500">
                            {infMs.toFixed(1)} ms
                          </div>
                        </div>
                      )}
                    </button>
                  );
                })}
              </div>
            </div>
          </div>

          <button
            type="button"
            disabled={!file || loading}
            onClick={handleAnalyze}
            className="w-full inline-flex items-center justify-center gap-2 px-5 py-3 rounded-xl bg-blue-600 text-sm font-semibold text-white hover:bg-blue-700 shadow-sm shadow-blue-600/25 disabled:opacity-50 disabled:cursor-not-allowed transition-all cursor-pointer"
          >
            {loading ? (
              <>
                <Loader2 className="w-4 h-4 animate-spin" />
                Running GPU Inference...
              </>
            ) : (
              <>
                <ScanSearch className="w-4 h-4" />
                Analyze Image
              </>
            )}
          </button>
        </div>

        {/* Right: Image Upload */}
        <div className="xl:col-span-7 surface-card p-5 flex flex-col justify-between gap-4">
          <div>
            <div className="flex items-center justify-between mb-2.5">
              <label className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                3. Product Image Upload
              </label>
              <span className="text-[11px] text-slate-400">
                Real backend inference • Zero simulated overlays
              </span>
            </div>
            <ImageDropzone
              file={file}
              previewUrl={previewUrl}
              onSelect={(f) => {
                setFile(f);
                setError(null);
              }}
              disabled={loading}
              progress={progress}
            />
          </div>

          {error && (
            <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-800 font-medium">
              {error}
            </div>
          )}

          <SampleStrip
            category={category}
            onSelectFile={(f) => {
              setFile(f);
              setError(null);
            }}
            disabled={loading}
          />
        </div>
      </div>

      {/* Prediction Results & Interactive CV Visualization Studio */}
      {result && (
        <div className="space-y-5 animate-page-enter">
          {/* Status & Quantitative Metrics Card */}
          <div className="surface-card p-5">
            <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 pb-5 border-b border-slate-100">
              <div className="flex items-center gap-3.5">
                <div
                  className={`w-11 h-11 rounded-xl flex items-center justify-center shrink-0 ${
                    result.is_defective
                      ? "bg-rose-100 text-rose-600 ring-1 ring-rose-200"
                      : "bg-emerald-100 text-emerald-600 ring-1 ring-emerald-200"
                  }`}
                >
                  {result.is_defective ? (
                    <AlertTriangle className="w-5 h-5" />
                  ) : (
                    <CheckCircle2 className="w-5 h-5" />
                  )}
                </div>
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <span
                      className={`text-base font-semibold ${
                        result.is_defective ? "text-rose-700" : "text-emerald-700"
                      }`}
                    >
                      {result.prediction}
                    </span>
                    <span className="text-[11px] font-medium px-2 py-0.5 rounded-md bg-slate-100 text-slate-700 capitalize">
                      {result.category.replace("_", " ")}
                    </span>
                    <span className="text-[11px] font-mono font-medium px-2 py-0.5 rounded-md bg-blue-50 text-blue-700 uppercase">
                      {result.model}
                    </span>
                    <span className="text-[11px] font-mono px-2 py-0.5 rounded-md bg-slate-100 text-slate-600 uppercase">
                      {result.device}
                    </span>
                  </div>
                  <p className="text-xs text-slate-500 mt-0.5">
                    File: <span className="font-medium text-slate-700">{result.filename}</span> •
                    Inspection ID #{result.inspection_id}
                  </p>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2 no-print">
                <button
                  type="button"
                  onClick={() => handleDownloadImage(result.anomaly_heatmap, "heatmap")}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-200 bg-white text-xs font-medium text-slate-700 hover:bg-slate-50 cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5" />
                  Heatmap PNG
                </button>
                <button
                  type="button"
                  onClick={() => handleDownloadImage(result.defect_overlay, "overlay")}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-200 bg-white text-xs font-medium text-slate-700 hover:bg-slate-50 cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5" />
                  Overlay PNG
                </button>
                <button
                  type="button"
                  onClick={handleDownloadJson}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-200 bg-white text-xs font-medium text-slate-700 hover:bg-slate-50 cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5" />
                  JSON
                </button>
                <button
                  type="button"
                  onClick={() => window.print()}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-900 text-xs font-medium text-white hover:bg-slate-800 cursor-pointer"
                >
                  <Printer className="w-3.5 h-3.5" />
                  Print / PDF Certificate
                </button>
              </div>
            </div>

            {/* Score Gauge + Threshold + Defect Area/Severity + Latency */}
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 pt-5">
              <div className="p-4 rounded-xl bg-slate-50/80 border border-slate-200/70">
                <div className="flex items-center justify-between text-xs text-slate-500">
                  <span className="flex items-center gap-1.5">
                    <Gauge className="w-3.5 h-3.5" />
                    Anomaly Score
                  </span>
                  <span className="text-[11px] font-mono text-slate-400">
                    thresh: {result.threshold.toFixed(3)}
                  </span>
                </div>
                <div className="text-xl font-semibold font-mono text-slate-900 mt-1.5">
                  {result.anomaly_score.toFixed(4)}
                </div>
                {/* Gauge with Threshold Tick */}
                <div className="relative h-2 bg-slate-200 rounded-full mt-3">
                  <div
                    className={`h-full rounded-full transition-all duration-500 ${
                      result.is_defective ? "bg-rose-500" : "bg-emerald-500"
                    }`}
                    style={{ width: `${scorePct}%` }}
                  />
                  <div
                    className="absolute -top-1 bottom-[-4px] w-0.5 bg-slate-900"
                    style={{ left: `${threshPct}%` }}
                    title={`Decision threshold: ${result.threshold.toFixed(4)}`}
                  />
                </div>
              </div>

              <div className="p-4 rounded-xl bg-slate-50/80 border border-slate-200/70">
                <div className="text-xs text-slate-500">Decision Threshold</div>
                <div className="text-xl font-semibold font-mono text-slate-900 mt-1.5">
                  {result.threshold.toFixed(4)}
                </div>
                <div className="text-[11px] text-slate-500 mt-2">
                  Pixel threshold:{" "}
                  <span className="font-mono text-slate-700">
                    {result.pixel_threshold.toFixed(4)}
                  </span>
                </div>
              </div>

              <div className="p-4 rounded-xl bg-slate-50/80 border border-slate-200/70">
                <div className="flex items-center justify-between text-xs text-slate-500">
                  <span>Defect Area & Severity</span>
                  <span
                    className={`px-1.5 py-0.5 rounded text-[10px] font-semibold ${
                      result.severity === "Severe"
                        ? "bg-rose-100 text-rose-700"
                        : result.severity === "Moderate"
                          ? "bg-amber-100 text-amber-800"
                          : result.severity === "Minor"
                            ? "bg-yellow-100 text-yellow-800"
                            : "bg-emerald-100 text-emerald-700"
                    }`}
                  >
                    {result.severity ?? "None"}
                  </span>
                </div>
                <div className="text-xl font-semibold font-mono text-slate-900 mt-1.5">
                  {(result.defect_area_pct ?? 0).toFixed(2)}
                  <span className="text-xs font-normal text-slate-500 ml-0.5">%</span>
                </div>
                <div className="text-[11px] text-slate-500 mt-2">
                  Detected regions:{" "}
                  <span className="font-mono font-semibold text-slate-700">
                    {result.defect_region_count ?? 0}
                  </span>
                </div>
              </div>

              <div className="p-4 rounded-xl bg-slate-50/80 border border-slate-200/70">
                <div className="flex items-center gap-1.5 text-xs text-slate-500">
                  <Clock className="w-3.5 h-3.5" />
                  Inference Time
                </div>
                <div className="text-xl font-semibold font-mono text-slate-900 mt-1.5">
                  {result.inference_time_ms.toFixed(2)}{" "}
                  <span className="text-xs font-normal text-slate-500">ms</span>
                </div>
                <div className="text-[11px] text-slate-500 mt-2">
                  Served from in-memory ModelRegistry
                </div>
              </div>
            </div>
          </div>

          {/* Interactive Visualization Studio */}
          <div className="surface-card p-5 space-y-5">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-4 border-b border-slate-100">
              <div>
                <h2 className="text-sm font-semibold text-slate-900">
                  Computer Vision Localization Studio
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Click any image for full-screen zoom, or use the split-curtain comparison slider.
                </p>
              </div>

              <div className="inline-flex rounded-lg border border-slate-200 bg-slate-50 p-0.5 text-xs self-start sm:self-auto">
                <button
                  type="button"
                  onClick={() => setViewerMode("side-by-side")}
                  className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md font-medium cursor-pointer ${
                    viewerMode === "side-by-side"
                      ? "bg-white text-slate-900 shadow-2xs"
                      : "text-slate-600 hover:text-slate-900"
                  }`}
                >
                  <Columns3 className="w-3.5 h-3.5" />
                  Side-by-Side
                </button>
                <button
                  type="button"
                  onClick={() => setViewerMode("slider")}
                  className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md font-medium cursor-pointer ${
                    viewerMode === "slider"
                      ? "bg-white text-slate-900 shadow-2xs"
                      : "text-slate-600 hover:text-slate-900"
                  }`}
                >
                  <SlidersHorizontal className="w-3.5 h-3.5" />
                  Split Slider
                </button>
                <button
                  type="button"
                  onClick={() => setViewerMode("focus")}
                  className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md font-medium cursor-pointer ${
                    viewerMode === "focus"
                      ? "bg-white text-slate-900 shadow-2xs"
                      : "text-slate-600 hover:text-slate-900"
                  }`}
                >
                  <ZoomIn className="w-3.5 h-3.5" />
                  Zoom Focus
                </button>
              </div>
            </div>

            {viewerMode === "side-by-side" && (
              <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                {(
                  [
                    { key: "original_image", title: "Original Image", suffix: "original" },
                    { key: "anomaly_heatmap", title: "Anomaly Heatmap", suffix: "heatmap" },
                    { key: "defect_overlay", title: "Defect Localization Overlay", suffix: "overlay" },
                  ] as const
                ).map((panel) => (
                  <div
                    key={panel.key}
                    className="group rounded-xl border border-slate-200 bg-slate-50/50 overflow-hidden"
                  >
                    <div className="px-3.5 py-2.5 bg-white border-b border-slate-100 flex items-center justify-between">
                      <span className="text-xs font-semibold text-slate-800">{panel.title}</span>
                      <button
                        type="button"
                        onClick={() =>
                          setLightbox({
                            src: result[panel.key],
                            title: `${panel.title} — ${result.filename}`,
                            filename: `visionqc_${result.category}_${result.model}_${panel.suffix}.png`,
                          })
                        }
                        className="p-1 rounded-md text-slate-400 hover:bg-slate-100 hover:text-slate-800 cursor-pointer"
                        title="Full-screen preview"
                      >
                        <Expand className="w-3.5 h-3.5" />
                      </button>
                    </div>
                    <button
                      type="button"
                      onClick={() =>
                        setLightbox({
                          src: result[panel.key],
                          title: `${panel.title} — ${result.filename}`,
                          filename: `visionqc_${result.category}_${result.model}_${panel.suffix}.png`,
                        })
                      }
                      className="block w-full p-3 cursor-zoom-in"
                    >
                      <img
                        src={result[panel.key]}
                        alt={panel.title}
                        className="w-full aspect-square object-contain rounded-lg bg-slate-950/5"
                      />
                    </button>
                  </div>
                ))}
              </div>
            )}

            {viewerMode === "slider" && (
              <div className="space-y-4">
                <div className="flex items-center justify-center gap-2 text-xs">
                  <span className="text-slate-500">Compare Original against:</span>
                  <button
                    type="button"
                    onClick={() => setSliderTarget("anomaly_heatmap")}
                    className={`px-3 py-1 rounded-lg border font-medium cursor-pointer ${
                      sliderTarget === "anomaly_heatmap"
                        ? "border-blue-600 bg-blue-50 text-blue-700"
                        : "border-slate-200 bg-white text-slate-600"
                    }`}
                  >
                    Anomaly Heatmap
                  </button>
                  <button
                    type="button"
                    onClick={() => setSliderTarget("defect_overlay")}
                    className={`px-3 py-1 rounded-lg border font-medium cursor-pointer ${
                      sliderTarget === "defect_overlay"
                        ? "border-blue-600 bg-blue-50 text-blue-700"
                        : "border-slate-200 bg-white text-slate-600"
                    }`}
                  >
                    Defect Overlay
                  </button>
                </div>
                <ImageComparisonSlider
                  leftSrc={result.original_image}
                  rightSrc={result[sliderTarget]}
                  leftLabel="Original Image"
                  rightLabel={
                    sliderTarget === "anomaly_heatmap" ? "Anomaly Heatmap" : "Defect Overlay"
                  }
                />
              </div>
            )}

            {viewerMode === "focus" && (
              <div className="space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="flex items-center gap-1.5 text-xs">
                    {(
                      [
                        { key: "original_image", label: "Original" },
                        { key: "anomaly_heatmap", label: "Heatmap" },
                        { key: "defect_overlay", label: "Defect Overlay" },
                      ] as const
                    ).map((l) => (
                      <button
                        key={l.key}
                        type="button"
                        onClick={() => setFocusLayer(l.key)}
                        className={`px-3 py-1.5 rounded-lg border font-medium cursor-pointer ${
                          focusLayer === l.key
                            ? "border-blue-600 bg-blue-50 text-blue-700"
                            : "border-slate-200 bg-white text-slate-600 hover:bg-slate-50"
                        }`}
                      >
                        {l.label}
                      </button>
                    ))}
                  </div>

                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() => setFocusZoom((z) => Math.max(1, Number((z - 0.5).toFixed(1))))}
                      disabled={focusZoom <= 1}
                      className="p-1.5 rounded-lg border border-slate-200 bg-white text-slate-600 hover:bg-slate-50 disabled:opacity-40 cursor-pointer"
                    >
                      <ZoomOut className="w-4 h-4" />
                    </button>
                    <span className="text-xs font-mono text-slate-700 w-12 text-center">
                      {Math.round(focusZoom * 100)}%
                    </span>
                    <button
                      type="button"
                      onClick={() => setFocusZoom((z) => Math.min(3, Number((z + 0.5).toFixed(1))))}
                      disabled={focusZoom >= 3}
                      className="p-1.5 rounded-lg border border-slate-200 bg-white text-slate-600 hover:bg-slate-50 disabled:opacity-40 cursor-pointer"
                    >
                      <ZoomIn className="w-4 h-4" />
                    </button>
                    <button
                      type="button"
                      onClick={() => setFocusZoom(1)}
                      className="p-1.5 rounded-lg border border-slate-200 bg-white text-slate-600 hover:bg-slate-50 cursor-pointer"
                    >
                      <RotateCcw className="w-4 h-4" />
                    </button>
                  </div>
                </div>

                <div className="w-full max-w-xl mx-auto aspect-square rounded-xl border border-slate-200 bg-slate-950/5 overflow-auto flex items-center justify-center p-4">
                  <img
                    src={result[focusLayer]}
                    alt="Focused inspection view"
                    style={{ transform: `scale(${focusZoom})`, transformOrigin: "center center" }}
                    className="max-w-full max-h-full object-contain transition-transform duration-150 rounded"
                  />
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {lightbox && (
        <ImageLightbox
          src={lightbox.src}
          title={lightbox.title}
          subtitle={`${result?.category.replace("_", " ")} • ${result?.model.toUpperCase()} • ${result?.prediction}`}
          downloadFilename={lightbox.filename}
          onClose={() => setLightbox(null)}
        />
      )}
    </div>
  );
}
