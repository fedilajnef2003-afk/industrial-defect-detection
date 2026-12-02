import { useEffect, useMemo, useState } from "react";
import { Expand, Info } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  PolarAngleAxis,
  PolarGrid,
  PolarRadiusAxis,
  Radar,
  RadarChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { fetchMetrics, fetchModels, resolveAssetUrl } from "../api/client";
import { ImageLightbox } from "../components/ImageLightbox";
import type { CategoryId, MetricsResponse, ModelId, ModelInfo } from "../types/api";

interface PerformancePageProps {
  refreshKey: number;
}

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

const METRIC_GLOSSARY = [
  {
    term: "Image AUROC",
    desc: "Area Under the ROC Curve for image-level Normal vs. Defective classification (threshold-independent).",
  },
  {
    term: "Pixel AUROC",
    desc: "Pixel-level ROC AUC measuring how accurately anomaly heatmaps separate defective pixels from normal background.",
  },
  {
    term: "AUPRO (FPR ≤ 0.3)",
    desc: "Area Under Per-Region Overlap curve — weights small defects (like screw scratches) equally with large defects.",
  },
  {
    term: "Precision / Recall / F1",
    desc: "Binary classification performance at the validation-calibrated normal-only threshold (zero test leakage).",
  },
];

export function PerformancePage({ refreshKey }: PerformancePageProps) {
  const [data, setData] = useState<MetricsResponse | null>(null);
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [selectedCategory, setSelectedCategory] = useState<string>("all");
  const [galleryCategory, setGalleryCategory] = useState<CategoryId>("bottle");
  const [galleryModel, setGalleryModel] = useState<ModelId>("patchcore");
  const [lightbox, setLightbox] = useState<{ src: string; title: string; filename: string } | null>(
    null
  );
  const [showGlossary, setShowGlossary] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    const load = async () => {
      setLoading(true);
      setError(null);
      try {
        const [m, info] = await Promise.all([fetchMetrics(), fetchModels()]);
        if (active) {
          setData(m);
          setModels(info);
        }
      } catch (err) {
        if (active) {
          setError(err instanceof Error ? err.message : "Failed to load evaluation metrics.");
        }
      } finally {
        if (active) setLoading(false);
      }
    };
    load();
    return () => {
      active = false;
    };
  }, [refreshKey]);

  const filteredRows = useMemo(() => {
    if (!data) return [];
    return selectedCategory === "all"
      ? data.results
      : data.results.filter((r) => r.category === selectedCategory);
  }, [data, selectedCategory]);

  const categoryComparisonData = useMemo(() => {
    if (!data) return [];
    return (["bottle", "screw", "metal_nut"] as const).map((cat) => {
      const row: Record<string, string | number> = {
        category: cat.replace("_", " ").replace(/\b\w/g, (c) => c.toUpperCase()),
      };
      for (const m of ["patchcore", "padim", "efficientad"]) {
        const rec = data.results.find((r) => r.category === cat && r.model === m);
        row[MODEL_LABELS[m]] = rec ? Number((rec.image_auroc * 100).toFixed(2)) : 0;
      }
      return row;
    });
  }, [data]);

  const auproComparisonData = useMemo(() => {
    if (!data) return [];
    return (["bottle", "screw", "metal_nut"] as const).map((cat) => {
      const row: Record<string, string | number> = {
        category: cat.replace("_", " ").replace(/\b\w/g, (c) => c.toUpperCase()),
      };
      for (const m of ["patchcore", "padim", "efficientad"]) {
        const rec = data.results.find((r) => r.category === cat && r.model === m);
        row[MODEL_LABELS[m]] = rec ? Number((rec.aupro * 100).toFixed(2)) : 0;
      }
      return row;
    });
  }, [data]);

  const speedComparisonData = useMemo(() => {
    if (!data) return [];
    return (["bottle", "screw", "metal_nut"] as const).map((cat) => {
      const row: Record<string, string | number> = {
        category: cat.replace("_", " ").replace(/\b\w/g, (c) => c.toUpperCase()),
      };
      for (const m of ["patchcore", "padim", "efficientad"]) {
        const rec = data.results.find((r) => r.category === cat && r.model === m);
        row[MODEL_LABELS[m]] = rec ? Number(rec.avg_inference_time_ms.toFixed(2)) : 0;
      }
      return row;
    });
  }, [data]);

  // Multi-metric radar chart (all percentages 0-100)
  const radarData = useMemo(() => {
    if (!data) return [];
    const avg = data.model_averages;
    return [
      {
        metric: "Img AUROC",
        PatchCore: Number(((avg.patchcore?.avg_image_auroc ?? 0) * 100).toFixed(1)),
        PaDiM: Number(((avg.padim?.avg_image_auroc ?? 0) * 100).toFixed(1)),
        EfficientAD: Number(((avg.efficientad?.avg_image_auroc ?? 0) * 100).toFixed(1)),
      },
      {
        metric: "Px AUROC",
        PatchCore: Number(((avg.patchcore?.avg_pixel_auroc ?? 0) * 100).toFixed(1)),
        PaDiM: Number(((avg.padim?.avg_pixel_auroc ?? 0) * 100).toFixed(1)),
        EfficientAD: Number(((avg.efficientad?.avg_pixel_auroc ?? 0) * 100).toFixed(1)),
      },
      {
        metric: "AUPRO",
        PatchCore: Number(((avg.patchcore?.avg_aupro ?? 0) * 100).toFixed(1)),
        PaDiM: Number(((avg.padim?.avg_aupro ?? 0) * 100).toFixed(1)),
        EfficientAD: Number(((avg.efficientad?.avg_aupro ?? 0) * 100).toFixed(1)),
      },
      {
        metric: "Precision",
        PatchCore: Number(((avg.patchcore?.avg_precision ?? 0) * 100).toFixed(1)),
        PaDiM: Number(((avg.padim?.avg_precision ?? 0) * 100).toFixed(1)),
        EfficientAD: Number(((avg.efficientad?.avg_precision ?? 0) * 100).toFixed(1)),
      },
      {
        metric: "F1-Score",
        PatchCore: Number(((avg.patchcore?.avg_f1_score ?? 0) * 100).toFixed(1)),
        PaDiM: Number(((avg.padim?.avg_f1_score ?? 0) * 100).toFixed(1)),
        EfficientAD: Number(((avg.efficientad?.avg_f1_score ?? 0) * 100).toFixed(1)),
      },
    ];
  }, [data]);

  if (loading) {
    return (
      <div className="space-y-6">
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {[1, 2, 3].map((i) => (
            <div key={i} className="h-44 rounded-xl skeleton" />
          ))}
        </div>
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
          <div className="h-72 rounded-xl skeleton" />
          <div className="h-72 rounded-xl skeleton" />
        </div>
      </div>
    );
  }

  if (error || !data) {
    return (
      <div className="surface-card p-5 border-rose-200 bg-rose-50 text-sm text-rose-800">
        {error || "No experimental metrics found."}
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-slate-900">
            ML Model Performance Analytics
          </h1>
          <p className="text-sm text-slate-500 mt-0.5">
            Real test-set experimental evaluation across Bottle, Screw, and Metal Nut (zero test-set
            leakage).
          </p>
        </div>

        <div className="flex items-center gap-2 self-start sm:self-auto">
          <button
            type="button"
            onClick={() => setShowGlossary((s) => !s)}
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg border border-slate-200 bg-white text-xs font-medium text-slate-700 hover:bg-slate-50 cursor-pointer"
          >
            <Info className="w-3.5 h-3.5 text-blue-600" />
            Metric Definitions
          </button>
          <select
            value={selectedCategory}
            onChange={(e) => setSelectedCategory(e.target.value)}
            className="px-3 py-2 rounded-lg border border-slate-200 bg-white text-xs font-semibold text-slate-700"
          >
            <option value="all">All Categories (9 Runs)</option>
            <option value="bottle">Bottle</option>
            <option value="screw">Screw</option>
            <option value="metal_nut">Metal Nut</option>
          </select>
        </div>
      </div>

      {/* Collapsible Metric Explanations */}
      {showGlossary && (
        <div className="surface-card p-4 bg-blue-50/40 border-blue-200/80 grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4 animate-page-enter">
          {METRIC_GLOSSARY.map((g) => (
            <div key={g.term}>
              <div className="text-xs font-semibold text-slate-900">{g.term}</div>
              <p className="text-[11px] text-slate-600 mt-1 leading-relaxed">{g.desc}</p>
            </div>
          ))}
        </div>
      )}

      {/* Architecture & Macro-Average Cards */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {(["patchcore", "padim", "efficientad"] as const).map((m) => {
          const avg = data.model_averages[m];
          const info = models.find((x) => x.id === m);
          if (!avg) return null;
          return (
            <div key={m} className="surface-card card-interactive p-5 space-y-4">
              <div className="flex items-start justify-between gap-2">
                <div>
                  <div className="flex items-center gap-2">
                    <span
                      className="w-2.5 h-2.5 rounded-full"
                      style={{ backgroundColor: MODEL_COLORS[m] }}
                    />
                    <h2 className="text-sm font-semibold text-slate-900">{MODEL_LABELS[m]}</h2>
                  </div>
                  <p className="text-[11px] text-slate-500 mt-1">
                    {info?.architecture || "Official Anomalib model"}
                  </p>
                </div>
                <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-slate-100 text-slate-700 shrink-0">
                  {avg.avg_checkpoint_size_mb.toFixed(1)} MB
                </span>
              </div>

              <div className="grid grid-cols-3 gap-2.5 pt-3 border-t border-slate-100 text-xs">
                <div>
                  <span className="text-[10px] uppercase tracking-wider text-slate-400 block">
                    Img AUROC
                  </span>
                  <span className="text-sm font-semibold font-mono text-slate-900">
                    {(avg.avg_image_auroc * 100).toFixed(2)}%
                  </span>
                </div>
                <div>
                  <span className="text-[10px] uppercase tracking-wider text-slate-400 block">
                    Px AUROC
                  </span>
                  <span className="text-sm font-semibold font-mono text-slate-900">
                    {(avg.avg_pixel_auroc * 100).toFixed(2)}%
                  </span>
                </div>
                <div>
                  <span className="text-[10px] uppercase tracking-wider text-slate-400 block">
                    AUPRO
                  </span>
                  <span className="text-sm font-semibold font-mono text-slate-900">
                    {(avg.avg_aupro * 100).toFixed(2)}%
                  </span>
                </div>
                <div>
                  <span className="text-[10px] uppercase tracking-wider text-slate-400 block">
                    F1-Score
                  </span>
                  <span className="font-mono font-medium text-slate-700">
                    {(avg.avg_f1_score * 100).toFixed(2)}%
                  </span>
                </div>
                <div>
                  <span className="text-[10px] uppercase tracking-wider text-slate-400 block">
                    Inference
                  </span>
                  <span className="font-mono font-medium text-slate-700">
                    {avg.avg_inference_time_ms.toFixed(1)} ms
                  </span>
                </div>
                <div>
                  <span className="text-[10px] uppercase tracking-wider text-slate-400 block">
                    Load Time
                  </span>
                  <span className="font-mono font-medium text-slate-700">
                    {avg.avg_model_load_time_s.toFixed(2)} s
                  </span>
                </div>
              </div>
            </div>
          );
        })}
      </div>

      {/* Charts Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="surface-card p-5">
          <h3 className="text-sm font-semibold text-slate-900">Image-Level AUROC by Category (%)</h3>
          <p className="text-xs text-slate-500 mt-0.5 mb-4">Higher is better</p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={categoryComparisonData} margin={{ top: 6, right: 12, left: -12, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                <XAxis dataKey="category" tick={{ fontSize: 12 }} axisLine={false} tickLine={false} />
                <YAxis domain={[60, 100]} unit="%" tick={{ fontSize: 11 }} axisLine={false} tickLine={false} />
                <Tooltip formatter={(v: number) => `${v.toFixed(2)}%`} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Bar dataKey="PatchCore" fill="#2563EB" radius={[4, 4, 0, 0]} />
                <Bar dataKey="PaDiM" fill="#10B981" radius={[4, 4, 0, 0]} />
                <Bar dataKey="EfficientAD" fill="#F97316" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="surface-card p-5">
          <h3 className="text-sm font-semibold text-slate-900">
            Multi-Metric Model Profile (Macro Average %)
          </h3>
          <p className="text-xs text-slate-500 mt-0.5 mb-4">
            Holistic comparison across 5 evaluation dimensions
          </p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <RadarChart data={radarData}>
                <PolarGrid stroke="#E2E8F0" />
                <PolarAngleAxis dataKey="metric" tick={{ fontSize: 11, fill: "#475569" }} />
                <PolarRadiusAxis domain={[50, 100]} tick={{ fontSize: 10 }} />
                <Tooltip formatter={(v: number) => `${v}%`} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Radar name="PatchCore" dataKey="PatchCore" stroke="#2563EB" fill="#2563EB" fillOpacity={0.18} />
                <Radar name="PaDiM" dataKey="PaDiM" stroke="#10B981" fill="#10B981" fillOpacity={0.14} />
                <Radar name="EfficientAD" dataKey="EfficientAD" stroke="#F97316" fill="#F97316" fillOpacity={0.14} />
              </RadarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="surface-card p-5">
          <h3 className="text-sm font-semibold text-slate-900">AUPRO Localization Overlap (%)</h3>
          <p className="text-xs text-slate-500 mt-0.5 mb-4">Per-region overlap up to FPR 0.3</p>
          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={auproComparisonData} margin={{ top: 6, right: 12, left: -12, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                <XAxis dataKey="category" tick={{ fontSize: 12 }} axisLine={false} tickLine={false} />
                <YAxis domain={[60, 100]} unit="%" tick={{ fontSize: 11 }} axisLine={false} tickLine={false} />
                <Tooltip formatter={(v: number) => `${v.toFixed(2)}%`} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Bar dataKey="PatchCore" fill="#2563EB" radius={[4, 4, 0, 0]} />
                <Bar dataKey="PaDiM" fill="#10B981" radius={[4, 4, 0, 0]} />
                <Bar dataKey="EfficientAD" fill="#F97316" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="surface-card p-5">
          <h3 className="text-sm font-semibold text-slate-900">
            Average Inference Latency by Category (ms, GPU)
          </h3>
          <p className="text-xs text-slate-500 mt-0.5 mb-4">Lower is faster</p>
          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={speedComparisonData} margin={{ top: 6, right: 12, left: -12, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                <XAxis dataKey="category" tick={{ fontSize: 12 }} axisLine={false} tickLine={false} />
                <YAxis unit=" ms" tick={{ fontSize: 11 }} axisLine={false} tickLine={false} />
                <Tooltip formatter={(v: number) => `${v.toFixed(2)} ms`} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Bar dataKey="PatchCore" fill="#2563EB" radius={[4, 4, 0, 0]} />
                <Bar dataKey="PaDiM" fill="#10B981" radius={[4, 4, 0, 0]} />
                <Bar dataKey="EfficientAD" fill="#F97316" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Detailed Experimental Table */}
      <div className="surface-card overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-100 flex items-center justify-between">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              Complete Experimental Benchmark Table
            </h3>
            <p className="text-xs text-slate-500">
              Including Confusion Matrix (TN / FP / FN / TP) and GPU peak memory
            </p>
          </div>
          <span className="text-[11px] font-mono text-slate-400">
            {filteredRows.length} experiments
          </span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50/90 text-slate-500 uppercase tracking-wider text-[11px] border-b border-slate-200/80">
              <tr>
                <th className="px-4 py-3">Category</th>
                <th className="px-4 py-3">Model</th>
                <th className="px-3 py-3 text-right">Img AUROC</th>
                <th className="px-3 py-3 text-right">Precision</th>
                <th className="px-3 py-3 text-right">Recall</th>
                <th className="px-3 py-3 text-right">F1</th>
                <th className="px-3 py-3 text-right">Px AUROC</th>
                <th className="px-3 py-3 text-right">AUPRO</th>
                <th className="px-3 py-3 text-center">CM (TN/FP/FN/TP)</th>
                <th className="px-3 py-3 text-right">Inf (ms)</th>
                <th className="px-4 py-3 text-right">Ckpt (MB)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {filteredRows.map((r) => (
                <tr key={`${r.category}-${r.model}`} className="hover:bg-slate-50/80">
                  <td className="px-4 py-3 capitalize font-medium text-slate-800">
                    {r.category.replace("_", " ")}
                  </td>
                  <td className="px-4 py-3 font-semibold text-slate-900">{r.model_label}</td>
                  <td className="px-3 py-3 text-right font-mono font-semibold text-slate-900">
                    {(r.image_auroc * 100).toFixed(2)}%
                  </td>
                  <td className="px-3 py-3 text-right font-mono">
                    {(r.precision * 100).toFixed(2)}%
                  </td>
                  <td className="px-3 py-3 text-right font-mono">
                    {(r.recall * 100).toFixed(2)}%
                  </td>
                  <td className="px-3 py-3 text-right font-mono">
                    {(r.f1_score * 100).toFixed(2)}%
                  </td>
                  <td className="px-3 py-3 text-right font-mono">
                    {(r.pixel_auroc * 100).toFixed(2)}%
                  </td>
                  <td className="px-3 py-3 text-right font-mono">
                    {(r.aupro * 100).toFixed(2)}%
                  </td>
                  <td className="px-3 py-3 text-center font-mono text-[11px] text-slate-600">
                    {r.confusion_matrix.tn}/{r.confusion_matrix.fp}/{r.confusion_matrix.fn}/
                    {r.confusion_matrix.tp}
                  </td>
                  <td className="px-3 py-3 text-right font-mono">
                    {r.avg_inference_time_ms.toFixed(1)}
                  </td>
                  <td className="px-4 py-3 text-right font-mono text-slate-500">
                    {r.checkpoint_size_mb.toFixed(1)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Visual ML Evaluation Gallery (Real ROC Curve, Confusion Matrix & Test Overlays) */}
      <div className="surface-card p-5 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-3 border-b border-slate-100">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              Visual Evaluation Diagnostics (ROC Curve, Confusion Matrix & Test Predictions)
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Inspect actual plots generated during Phase 3 evaluation — click any figure to zoom.
            </p>
          </div>
          <div className="flex items-center gap-2 self-start sm:self-auto">
            <select
              value={galleryCategory}
              onChange={(e) => setGalleryCategory(e.target.value as CategoryId)}
              className="px-3 py-1.5 rounded-lg border border-slate-200 bg-white text-xs font-medium text-slate-700"
            >
              <option value="bottle">Bottle</option>
              <option value="screw">Screw</option>
              <option value="metal_nut">Metal Nut</option>
            </select>
            <select
              value={galleryModel}
              onChange={(e) => setGalleryModel(e.target.value as ModelId)}
              className="px-3 py-1.5 rounded-lg border border-slate-200 bg-white text-xs font-medium text-slate-700"
            >
              <option value="patchcore">PatchCore</option>
              <option value="padim">PaDiM</option>
              <option value="efficientad">EfficientAD</option>
            </select>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {(
            [
              {
                file: "roc_curve.png",
                title: "Image-Level ROC Curve",
              },
              {
                file: "confusion_matrix.png",
                title: "Confusion Matrix",
              },
              {
                file: "prediction_examples.png",
                title: "Test Sample Predictions & Overlays",
              },
            ] as const
          ).map((art) => {
            const url = resolveAssetUrl(`/ml-results/${galleryModel}/${galleryCategory}/${art.file}`);
            return (
              <div
                key={art.file}
                className="rounded-xl border border-slate-200 bg-slate-50/40 overflow-hidden group"
              >
                <div className="px-3.5 py-2.5 bg-white border-b border-slate-100 flex items-center justify-between">
                  <span className="text-xs font-semibold text-slate-800">{art.title}</span>
                  <button
                    type="button"
                    onClick={() =>
                      setLightbox({
                        src: url,
                        title: `${MODEL_LABELS[galleryModel]} (${galleryCategory}) — ${art.title}`,
                        filename: `${galleryModel}_${galleryCategory}_${art.file}`,
                      })
                    }
                    className="p-1 rounded-md text-slate-400 hover:bg-slate-100 hover:text-slate-800 cursor-pointer"
                  >
                    <Expand className="w-3.5 h-3.5" />
                  </button>
                </div>
                <button
                  type="button"
                  onClick={() =>
                    setLightbox({
                      src: url,
                      title: `${MODEL_LABELS[galleryModel]} (${galleryCategory}) — ${art.title}`,
                      filename: `${galleryModel}_${galleryCategory}_${art.file}`,
                    })
                  }
                  className="block w-full p-3 cursor-zoom-in"
                >
                  <img
                    src={url}
                    alt={art.title}
                    className="w-full h-56 object-contain rounded-lg bg-white border border-slate-100"
                  />
                </button>
              </div>
            );
          })}
        </div>
      </div>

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
