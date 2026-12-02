import { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  Award,
  CheckCircle2,
  Clock,
  Expand,
  GitCompare,
  Loader2,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { compareImage, fetchMetrics } from "../api/client";
import { ImageDropzone } from "../components/ImageDropzone";
import { ImageLightbox } from "../components/ImageLightbox";
import { SampleStrip } from "../components/SampleStrip";
import type { ToastKind } from "../components/Toast";
import type { CategoryId, CompareResponse, MetricsResponse } from "../types/api";
import { loadPreferences } from "../utils/preferences";

interface ComparePageProps {
  onNotify: (kind: ToastKind, title: string, description?: string) => void;
  onComparisonComplete: () => void;
}

const CATEGORIES: Array<{ id: CategoryId; label: string }> = [
  { id: "bottle", label: "Bottle" },
  { id: "screw", label: "Screw" },
  { id: "metal_nut", label: "Metal Nut" },
];

const MODEL_LABELS: Record<string, string> = {
  patchcore: "PatchCore",
  padim: "PaDiM",
  efficientad: "EfficientAD",
};

const MODEL_COLORS: Record<string, string> = {
  patchcore: "#2563EB",
  padim: "#10B981",
  efficientad: "#F97316",
};

export function ComparePage({ onNotify, onComparisonComplete }: ComparePageProps) {
  const [category, setCategory] = useState<CategoryId>(loadPreferences().defaultCategory);
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [viewMode, setViewMode] = useState<"anomaly_heatmap" | "defect_overlay" | "original_image">(
    "anomaly_heatmap"
  );
  const [loading, setLoading] = useState(false);
  const [progress, setProgress] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [comparison, setComparison] = useState<CompareResponse | null>(null);
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null);
  const [lightbox, setLightbox] = useState<{ src: string; title: string; filename: string } | null>(
    null
  );

  useEffect(() => {
    fetchMetrics().then(setMetrics).catch(() => {});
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

  const handleCompare = async () => {
    if (!file) return;
    setLoading(true);
    setError(null);
    setProgress(15);

    const timer = window.setInterval(() => {
      setProgress((p) => (p !== null && p < 88 ? p + 10 : p));
    }, 220);

    try {
      const res = await compareImage(file, category);
      window.clearInterval(timer);
      setProgress(100);
      setComparison(res);
      onComparisonComplete();
      const defCount = res.results.filter((r) => r.is_defective).length;
      onNotify(
        "success",
        "3-Model comparison complete",
        `${defCount}/3 models flagged Defective on ${category.replace("_", " ")} (${res.total_time_ms.toFixed(1)} ms total)`
      );
    } catch (err) {
      window.clearInterval(timer);
      const msg = err instanceof Error ? err.message : "Comparison failed.";
      setError(msg);
      onNotify("error", "Comparison failed", msg);
    } finally {
      window.setTimeout(() => setProgress(null), 300);
      setLoading(false);
    }
  };

  // Best measured model for the selected category (strictly from real /api/metrics)
  const categoryMetrics = useMemo(
    () => metrics?.results.filter((r) => r.category === category) ?? [],
    [metrics, category]
  );

  const bestAurocModel = useMemo(() => {
    if (categoryMetrics.length === 0) return null;
    return [...categoryMetrics].sort((a, b) => b.image_auroc - a.image_auroc)[0];
  }, [categoryMetrics]);

  const benchmarkChartData = useMemo(() => {
    return categoryMetrics.map((r) => ({
      model: r.model_label,
      "Image AUROC": Number((r.image_auroc * 100).toFixed(2)),
      "Pixel AUROC": Number((r.pixel_auroc * 100).toFixed(2)),
      AUPRO: Number((r.aupro * 100).toFixed(2)),
    }));
  }, [categoryMetrics]);

  const liveLatencyData = useMemo(() => {
    if (!comparison) return [];
    return comparison.results.map((r) => ({
      model: MODEL_LABELS[r.model] || r.model,
      latency: Number(r.inference_time_ms.toFixed(2)),
      color: MODEL_COLORS[r.model] || "#2563EB",
    }));
  }, [comparison]);

  const defectiveVotes = comparison
    ? comparison.results.filter((r) => r.is_defective).length
    : 0;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-semibold tracking-tight text-slate-900">
          3-Model Side-by-Side Comparison
        </h1>
        <p className="text-sm text-slate-500 mt-0.5">
          Evaluate PatchCore, PaDiM, and EfficientAD simultaneously on the exact same product image.
        </p>
      </div>

      {/* Upload + Category Card */}
      <div className="surface-card p-5 space-y-5">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <label className="block text-xs font-semibold uppercase tracking-wider text-slate-500 mb-2">
              Product Category
            </label>
            <div className="inline-flex rounded-xl border border-slate-200 bg-slate-50 p-1 gap-1">
              {CATEGORIES.map((c) => (
                <button
                  key={c.id}
                  type="button"
                  onClick={() => setCategory(c.id)}
                  className={`px-4 py-1.5 rounded-lg text-xs font-semibold transition-all cursor-pointer ${
                    category === c.id
                      ? "bg-white text-blue-700 shadow-2xs ring-1 ring-slate-200"
                      : "text-slate-600 hover:text-slate-900"
                  }`}
                >
                  {c.label}
                </button>
              ))}
            </div>
          </div>

          {bestAurocModel && (
            <div className="inline-flex items-center gap-2 px-3.5 py-2 rounded-xl bg-blue-50/70 border border-blue-200/80 text-xs text-blue-900 self-start sm:self-end">
              <Award className="w-4 h-4 text-blue-600 shrink-0" />
              <span>
                Top benchmark on <strong className="capitalize">{category.replace("_", " ")}</strong>:{" "}
                <strong>{bestAurocModel.model_label}</strong> (
                {(bestAurocModel.image_auroc * 100).toFixed(2)}% Img AUROC)
              </span>
            </div>
          )}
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

        <SampleStrip
          category={category}
          onSelectFile={(f) => {
            setFile(f);
            setError(null);
          }}
          disabled={loading}
        />

        {error && (
          <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-800 font-medium">
            {error}
          </div>
        )}

        <div className="flex justify-end">
          <button
            type="button"
            disabled={!file || loading}
            onClick={handleCompare}
            className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-blue-600 text-sm font-semibold text-white hover:bg-blue-700 shadow-sm shadow-blue-600/20 disabled:opacity-50 disabled:cursor-not-allowed transition-all cursor-pointer"
          >
            {loading ? (
              <>
                <Loader2 className="w-4 h-4 animate-spin" />
                Running PatchCore, PaDiM & EfficientAD...
              </>
            ) : (
              <>
                <GitCompare className="w-4 h-4" />
                Compare All 3 Models
              </>
            )}
          </button>
        </div>
      </div>

      {/* Live Comparison Results */}
      {comparison && (
        <div className="space-y-5 animate-page-enter">
          {/* Consensus & View Switcher */}
          <div className="surface-card px-5 py-3.5 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div className="flex items-center gap-2.5 text-sm">
              <span
                className={`w-2.5 h-2.5 rounded-full ${
                  defectiveVotes === 3
                    ? "bg-rose-500"
                    : defectiveVotes === 0
                      ? "bg-emerald-500"
                      : "bg-amber-500"
                }`}
              />
              <span className="font-semibold text-slate-900">
                {defectiveVotes === 3
                  ? "Unanimous Consensus: Defective (3/3)"
                  : defectiveVotes === 0
                    ? "Unanimous Consensus: Normal (3/3)"
                    : `Mixed Consensus: ${defectiveVotes}/3 Models Flagged Defective`}
              </span>
              <span className="text-xs font-mono text-slate-500">
                • {comparison.total_time_ms.toFixed(1)} ms total
              </span>
            </div>

            <div className="inline-flex rounded-lg border border-slate-200 bg-slate-50 p-0.5 text-xs self-start sm:self-auto">
              {(
                [
                  { id: "anomaly_heatmap", label: "Heatmap" },
                  { id: "defect_overlay", label: "Defect Overlay" },
                  { id: "original_image", label: "Original" },
                ] as const
              ).map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setViewMode(tab.id)}
                  className={`px-3 py-1 rounded-md font-medium cursor-pointer ${
                    viewMode === tab.id
                      ? "bg-white text-slate-900 shadow-2xs"
                      : "text-slate-600 hover:text-slate-900"
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>
          </div>

          {/* 3 Side-by-Side Model Cards */}
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
            {comparison.results.map((item) => {
              const isBest = bestAurocModel?.model === item.model;
              const gaugeMax = Math.max(item.threshold * 2, item.anomaly_score * 1.1, 1e-6);
              const pct = Math.min(100, (item.anomaly_score / gaugeMax) * 100);
              const tPct = Math.min(100, (item.threshold / gaugeMax) * 100);
              return (
                <div
                  key={item.model}
                  className={`surface-card card-interactive overflow-hidden flex flex-col ${
                    isBest ? "ring-1 ring-blue-500/30" : ""
                  }`}
                >
                  <div className="px-4 py-3.5 border-b border-slate-100 flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2 min-w-0">
                      <span
                        className="w-2.5 h-2.5 rounded-full shrink-0"
                        style={{ backgroundColor: MODEL_COLORS[item.model] }}
                      />
                      <span className="text-sm font-semibold text-slate-900 truncate">
                        {MODEL_LABELS[item.model] || item.model}
                      </span>
                      {isBest && (
                        <span className="text-[10px] font-semibold px-1.5 py-0.5 rounded bg-blue-50 text-blue-700 border border-blue-200/70">
                          Top AUROC
                        </span>
                      )}
                    </div>
                    <span
                      className={`inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-[11px] font-semibold shrink-0 ${
                        item.is_defective
                          ? "bg-rose-50 text-rose-700 ring-1 ring-rose-200"
                          : "bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200"
                      }`}
                    >
                      {item.is_defective ? (
                        <AlertTriangle className="w-3 h-3" />
                      ) : (
                        <CheckCircle2 className="w-3 h-3" />
                      )}
                      {item.prediction}
                    </span>
                  </div>

                  {/* Image Preview */}
                  <div className="relative p-4 bg-slate-50/40 group">
                    <button
                      type="button"
                      onClick={() =>
                        setLightbox({
                          src: item[viewMode],
                          title: `${MODEL_LABELS[item.model]} — ${comparison.filename}`,
                          filename: `compare_${item.category}_${item.model}_${viewMode}.png`,
                        })
                      }
                      className="block w-full cursor-zoom-in"
                    >
                      <img
                        src={item[viewMode]}
                        alt={`${item.model} result`}
                        className="w-full aspect-square object-contain rounded-lg bg-slate-950/5 border border-slate-200/70"
                      />
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        setLightbox({
                          src: item[viewMode],
                          title: `${MODEL_LABELS[item.model]} — ${comparison.filename}`,
                          filename: `compare_${item.category}_${item.model}_${viewMode}.png`,
                        })
                      }
                      className="absolute top-6 right-6 p-1.5 rounded-lg bg-slate-900/70 text-white opacity-0 group-hover:opacity-100 transition-opacity cursor-pointer"
                      title="Full-screen preview"
                    >
                      <Expand className="w-3.5 h-3.5" />
                    </button>
                  </div>

                  {/* Score Gauge + Metrics */}
                  <div className="p-4 border-t border-slate-100 space-y-3 mt-auto">
                    <div>
                      <div className="flex items-center justify-between text-[11px] mb-1">
                        <span className="text-slate-500">Score vs. Threshold</span>
                        <span className="font-mono font-semibold text-slate-800">
                          {item.anomaly_score.toFixed(3)} / {item.threshold.toFixed(3)}
                        </span>
                      </div>
                      <div className="relative h-1.5 bg-slate-200 rounded-full">
                        <div
                          className={`h-full rounded-full ${
                            item.is_defective ? "bg-rose-500" : "bg-emerald-500"
                          }`}
                          style={{ width: `${pct}%` }}
                        />
                        <div
                          className="absolute -top-0.5 bottom-[-2px] w-0.5 bg-slate-900"
                          style={{ left: `${tPct}%` }}
                        />
                      </div>
                    </div>

                    <div className="flex items-center justify-between text-xs pt-1 border-t border-slate-100">
                      <span className="text-slate-500">Defect Area / Severity</span>
                      <span className="font-mono font-semibold text-slate-800">
                        {(item.defect_area_pct ?? 0).toFixed(2)}% • {item.severity ?? "None"}
                      </span>
                    </div>

                    <div className="flex items-center justify-between text-xs pt-1 border-t border-slate-100">
                      <span className="text-slate-500 flex items-center gap-1">
                        <Clock className="w-3.5 h-3.5" />
                        Inference Latency
                      </span>
                      <span className="font-mono font-semibold text-slate-900">
                        {item.inference_time_ms.toFixed(2)} ms
                      </span>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>

          {/* Live Latency + Benchmark Charts */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            <div className="surface-card p-5">
              <h3 className="text-sm font-semibold text-slate-900">
                Measured Inference Latency on This Image (ms)
              </h3>
              <p className="text-xs text-slate-500 mt-0.5 mb-4">
                Live GPU timing returned by POST /api/compare
              </p>
              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={liveLatencyData} margin={{ top: 8, right: 16, left: -12, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                    <XAxis dataKey="model" tick={{ fontSize: 12 }} axisLine={false} tickLine={false} />
                    <YAxis unit=" ms" tick={{ fontSize: 11 }} axisLine={false} tickLine={false} />
                    <Tooltip formatter={(v: number) => [`${v.toFixed(2)} ms`, "Latency"]} />
                    <Bar dataKey="latency" radius={[6, 6, 0, 0]} maxBarSize={48}>
                      {liveLatencyData.map((entry) => (
                        <Cell key={entry.model} fill={entry.color} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="surface-card p-5">
              <h3 className="text-sm font-semibold text-slate-900 capitalize">
                Measured Benchmark Metrics — {category.replace("_", " ")} (%)
              </h3>
              <p className="text-xs text-slate-500 mt-0.5 mb-4">
                Actual MVTec AD test-set evaluation results from /api/metrics
              </p>
              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={benchmarkChartData} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                    <XAxis dataKey="model" tick={{ fontSize: 12 }} axisLine={false} tickLine={false} />
                    <YAxis domain={[60, 100]} unit="%" tick={{ fontSize: 11 }} axisLine={false} tickLine={false} />
                    <Tooltip formatter={(v: number) => `${v.toFixed(2)}%`} />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Bar dataKey="Image AUROC" fill="#2563EB" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="Pixel AUROC" fill="#10B981" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="AUPRO" fill="#F97316" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        </div>
      )}

      {lightbox && (
        <ImageLightbox
          src={lightbox.src}
          title={lightbox.title}
          downloadFilename={lightbox.filename}
          onClose={() => setLightbox(null)}
        />
      )}
    </div>
  );
}
