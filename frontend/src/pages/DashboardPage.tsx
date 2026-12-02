import { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  ArrowUpRight,
  Calendar,
  CheckCircle2,
  Clock,
  Eye,
  Layers,
  X,
} from "lucide-react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { fetchHistory, fetchMetrics, resolveAssetUrl } from "../api/client";
import type { PageId } from "../components/Layout";
import type { HistoryItem, HistoryResponse, MetricsResponse } from "../types/api";

interface DashboardPageProps {
  refreshKey: number;
  onNavigate: (page: PageId) => void;
}

const MODEL_NAMES: Record<string, string> = {
  patchcore: "PatchCore",
  padim: "PaDiM",
  efficientad: "EfficientAD",
};

const MODEL_ACCENTS: Record<string, string> = {
  patchcore: "#2563EB",
  padim: "#10B981",
  efficientad: "#F97316",
};

export function DashboardPage({ refreshKey, onNavigate }: DashboardPageProps) {
  const [history, setHistory] = useState<HistoryResponse | null>(null);
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null);
  const [chartMetric, setChartMetric] = useState<"image_auroc" | "pixel_auroc" | "aupro">(
    "image_auroc"
  );
  const [selectedItem, setSelectedItem] = useState<HistoryItem | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    const load = async () => {
      setLoading(true);
      setError(null);
      try {
        const [h, m] = await Promise.all([fetchHistory({ limit: 100 }), fetchMetrics()]);
        if (active) {
          setHistory(h);
          setMetrics(m);
        }
      } catch (err) {
        if (active) {
          setError(err instanceof Error ? err.message : "Failed to load dashboard data.");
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

  const todayLabel = useMemo(
    () =>
      new Intl.DateTimeFormat("en-US", {
        weekday: "long",
        month: "short",
        day: "numeric",
        year: "numeric",
      }).format(new Date()),
    []
  );

  // Category performance comparison chart data
  const categoryChartData = useMemo(() => {
    if (!metrics) return [];
    return (["bottle", "screw", "metal_nut"] as const).map((cat) => {
      const row: Record<string, string | number> = {
        category: cat.replace("_", " ").replace(/\b\w/g, (c) => c.toUpperCase()),
      };
      for (const m of ["patchcore", "padim", "efficientad"]) {
        const rec = metrics.results.find((r) => r.category === cat && r.model === m);
        row[MODEL_NAMES[m]] = rec ? Number((rec[chartMetric] * 100).toFixed(2)) : 0;
      }
      return row;
    });
  }, [metrics, chartMetric]);

  // Speed comparison chart data
  const speedChartData = useMemo(() => {
    if (!metrics) return [];
    return (["patchcore", "padim", "efficientad"] as const).map((m) => ({
      model: MODEL_NAMES[m],
      latency: Number((metrics.model_averages[m]?.avg_inference_time_ms ?? 0).toFixed(2)),
      fill: MODEL_ACCENTS[m],
    }));
  }, [metrics]);

  // Inspection activity timeline grouped by minute/hour bucket from real history
  const activityData = useMemo(() => {
    if (!history || history.items.length === 0) return [];
    const buckets = new Map<string, { label: string; normal: number; defective: number; total: number }>();
    const ordered = [...history.items].reverse();
    for (const item of ordered) {
      const dt = new Date(item.created_at);
      const label = `${dt.getHours().toString().padStart(2, "0")}:${dt
        .getMinutes()
        .toString()
        .padStart(2, "0")}`;
      const existing = buckets.get(label) ?? { label, normal: 0, defective: 0, total: 0 };
      if (item.is_defective) existing.defective += 1;
      else existing.normal += 1;
      existing.total += 1;
      buckets.set(label, existing);
    }
    return Array.from(buckets.values()).slice(-12);
  }, [history]);

  // Normal vs Defective pie chart data
  const distributionData = useMemo(() => {
    const s = history?.summary;
    if (!s || s.total_inspections === 0) return [];
    return [
      { name: "Normal", value: s.normal_count, color: "#10B981" },
      { name: "Defective", value: s.defective_count, color: "#EF4444" },
    ];
  }, [history]);

  if (loading) {
    return (
      <div className="space-y-6">
        <div className="h-24 rounded-xl skeleton" />
        <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
          {[1, 2, 3, 4].map((i) => (
            <div key={i} className="h-28 rounded-xl skeleton" />
          ))}
        </div>
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
          <div className="lg:col-span-2 h-80 rounded-xl skeleton" />
          <div className="h-80 rounded-xl skeleton" />
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="surface-card p-6 border-rose-200 bg-rose-50/70 text-sm text-rose-800">
        <div className="font-semibold">Unable to load dashboard data</div>
        <p className="text-xs text-rose-700 mt-1">{error}</p>
      </div>
    );
  }

  const summary = history?.summary;
  const recentRows = history?.items.slice(0, 6) ?? [];
  const normalRatePct =
    summary && summary.total_inspections > 0
      ? ((summary.normal_count / summary.total_inspections) * 100).toFixed(1)
      : "0.0";

  return (
    <div className="space-y-6">
      {/* A. Welcome Header */}
      <section className="surface-card p-5 sm:p-6 bg-gradient-to-r from-white via-white to-blue-50/50 flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div className="space-y-1">
          <div className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-500">
            <Calendar className="w-3.5 h-3.5 text-blue-600" />
            <span>{todayLabel}</span>
          </div>
          <h1 className="text-lg sm:text-xl font-semibold tracking-tight text-slate-900">
            Industrial Quality Inspection Overview
          </h1>
          <p className="text-xs sm:text-sm text-slate-500 max-w-2xl">
            Monitor real-time defect detection performance across PatchCore, PaDiM, and EfficientAD
            on Bottle, Screw, and Metal Nut production lines.
          </p>
        </div>
        <div className="flex items-center gap-2.5 shrink-0">
          <button
            type="button"
            onClick={() => onNavigate("compare")}
            className="px-3.5 py-2 rounded-lg border border-slate-200 bg-white text-xs font-semibold text-slate-700 hover:bg-slate-50 transition-colors cursor-pointer"
          >
            Compare Models
          </button>
          <button
            type="button"
            onClick={() => onNavigate("inspect")}
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-blue-600 text-xs font-semibold text-white hover:bg-blue-700 shadow-xs shadow-blue-600/20 transition-colors cursor-pointer"
          >
            New Inspection
            <ArrowUpRight className="w-3.5 h-3.5" />
          </button>
        </div>
      </section>

      {/* B. KPI Statistics */}
      <section className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <div className="surface-card card-interactive p-5 relative overflow-hidden">
          <div className="absolute top-0 inset-x-0 h-0.5 bg-gradient-to-r from-blue-500 to-blue-600" />
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-500">Total Inspections</span>
            <div className="w-8 h-8 rounded-lg bg-blue-50 text-blue-600 flex items-center justify-center">
              <Layers className="w-4 h-4" />
            </div>
          </div>
          <div className="mt-3 flex items-baseline gap-2">
            <span className="text-2xl font-semibold tracking-tight text-slate-900 font-mono">
              {summary?.total_inspections ?? 0}
            </span>
            <span className="text-[11px] text-slate-400">logged in SQLite</span>
          </div>
          <p className="text-xs text-slate-500 mt-1.5">
            Across {summary?.by_category.length ?? 0} inspected product categories
          </p>
        </div>

        <div className="surface-card card-interactive p-5 relative overflow-hidden">
          <div className="absolute top-0 inset-x-0 h-0.5 bg-gradient-to-r from-emerald-500 to-emerald-600" />
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-500">Normal Products</span>
            <div className="w-8 h-8 rounded-lg bg-emerald-50 text-emerald-600 flex items-center justify-center">
              <CheckCircle2 className="w-4 h-4" />
            </div>
          </div>
          <div className="mt-3 flex items-baseline gap-2">
            <span className="text-2xl font-semibold tracking-tight text-emerald-700 font-mono">
              {summary?.normal_count ?? 0}
            </span>
            <span className="text-[11px] font-medium text-emerald-700 bg-emerald-50 px-1.5 py-0.5 rounded">
              {normalRatePct}% pass
            </span>
          </div>
          <p className="text-xs text-slate-500 mt-1.5">Below normal-calibrated anomaly threshold</p>
        </div>

        <div className="surface-card card-interactive p-5 relative overflow-hidden">
          <div className="absolute top-0 inset-x-0 h-0.5 bg-gradient-to-r from-rose-500 to-rose-600" />
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-500">Defective Products</span>
            <div className="w-8 h-8 rounded-lg bg-rose-50 text-rose-600 flex items-center justify-center">
              <AlertTriangle className="w-4 h-4" />
            </div>
          </div>
          <div className="mt-3 flex items-baseline gap-2">
            <span className="text-2xl font-semibold tracking-tight text-rose-700 font-mono">
              {summary?.defective_count ?? 0}
            </span>
            <span className="text-[11px] font-medium text-rose-700 bg-rose-50 px-1.5 py-0.5 rounded">
              {summary?.defect_rate_pct.toFixed(1) ?? "0.0"}% rate
            </span>
          </div>
          <p className="text-xs text-slate-500 mt-1.5">Anomalous regions localized on heatmap</p>
        </div>

        <div className="surface-card card-interactive p-5 relative overflow-hidden">
          <div className="absolute top-0 inset-x-0 h-0.5 bg-gradient-to-r from-amber-500 to-orange-500" />
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-500">Avg Inference Time</span>
            <div className="w-8 h-8 rounded-lg bg-amber-50 text-amber-600 flex items-center justify-center">
              <Clock className="w-4 h-4" />
            </div>
          </div>
          <div className="mt-3 flex items-baseline gap-1.5">
            <span className="text-2xl font-semibold tracking-tight text-slate-900 font-mono">
              {summary ? summary.avg_inference_time_ms.toFixed(1) : "0.0"}
            </span>
            <span className="text-xs font-mono text-slate-500">ms</span>
          </div>
          <p className="text-xs text-slate-500 mt-1.5">Measured live on cached GPU models</p>
        </div>
      </section>

      {/* C. Advanced Data Visualizations — Row 1 */}
      <section className="grid grid-cols-1 lg:grid-cols-3 gap-5">
        {/* Category Performance Chart */}
        <div className="lg:col-span-2 surface-card p-5">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 mb-4">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                Category Performance Comparison (%)
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Measured MVTec AD test-set scores across all three deep learning architectures
              </p>
            </div>
            <div className="inline-flex rounded-lg border border-slate-200 bg-slate-50 p-0.5 text-[11px] self-start sm:self-auto">
              {(
                [
                  { id: "image_auroc", label: "Img AUROC" },
                  { id: "pixel_auroc", label: "Px AUROC" },
                  { id: "aupro", label: "AUPRO" },
                ] as const
              ).map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setChartMetric(tab.id)}
                  className={`px-2.5 py-1 rounded-md font-medium transition-colors cursor-pointer ${
                    chartMetric === tab.id
                      ? "bg-white text-slate-900 shadow-2xs"
                      : "text-slate-500 hover:text-slate-800"
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>
          </div>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={categoryChartData} margin={{ top: 8, right: 12, left: -8, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                <XAxis dataKey="category" tick={{ fontSize: 12, fill: "#475569" }} axisLine={false} tickLine={false} />
                <YAxis domain={[60, 100]} unit="%" tick={{ fontSize: 11, fill: "#64748B" }} axisLine={false} tickLine={false} />
                <Tooltip
                  formatter={(v: number) => [`${v.toFixed(2)}%`, ""]}
                  contentStyle={{
                    borderRadius: 10,
                    border: "1px solid #E2E8F0",
                    fontSize: 12,
                    boxShadow: "0 8px 20px rgba(15,23,42,0.08)",
                  }}
                />
                <Legend wrapperStyle={{ fontSize: 12, paddingTop: 8 }} />
                <Bar dataKey="PatchCore" fill="#2563EB" radius={[5, 5, 0, 0]} maxBarSize={36} />
                <Bar dataKey="PaDiM" fill="#10B981" radius={[5, 5, 0, 0]} maxBarSize={36} />
                <Bar dataKey="EfficientAD" fill="#F97316" radius={[5, 5, 0, 0]} maxBarSize={36} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Normal vs Defective Donut */}
        <div className="surface-card p-5 flex flex-col">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">Inspection Distribution</h2>
            <p className="text-xs text-slate-500 mt-0.5">Normal vs. Defective breakdown</p>
          </div>
          {distributionData.length > 0 ? (
            <div className="flex-1 flex flex-col items-center justify-center">
              <div className="h-52 w-full relative">
                <ResponsiveContainer width="100%" height="100%">
                  <PieChart>
                    <Pie
                      data={distributionData}
                      dataKey="value"
                      nameKey="name"
                      cx="50%"
                      cy="50%"
                      innerRadius={56}
                      outerRadius={80}
                      paddingAngle={3}
                    >
                      {distributionData.map((entry) => (
                        <Cell key={entry.name} fill={entry.color} />
                      ))}
                    </Pie>
                    <Tooltip
                      contentStyle={{
                        borderRadius: 10,
                        border: "1px solid #E2E8F0",
                        fontSize: 12,
                      }}
                    />
                  </PieChart>
                </ResponsiveContainer>
                <div className="absolute inset-0 flex flex-col items-center justify-center pointer-events-none">
                  <span className="text-xl font-semibold font-mono text-slate-900">
                    {summary?.total_inspections}
                  </span>
                  <span className="text-[11px] text-slate-400">Total</span>
                </div>
              </div>
              <div className="flex items-center justify-center gap-5 text-xs mt-1">
                {distributionData.map((d) => (
                  <div key={d.name} className="flex items-center gap-1.5">
                    <span
                      className="w-2.5 h-2.5 rounded-full"
                      style={{ backgroundColor: d.color }}
                    />
                    <span className="text-slate-600">{d.name}:</span>
                    <span className="font-mono font-semibold text-slate-900">{d.value}</span>
                  </div>
                ))}
              </div>
            </div>
          ) : (
            <div className="flex-1 flex items-center justify-center text-xs text-slate-400 text-center px-4">
              Run your first inspection to visualize Normal vs. Defective distribution.
            </div>
          )}
        </div>
      </section>

      {/* C. Advanced Data Visualizations — Row 2 */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        {/* Inspection Activity Over Time */}
        <div className="surface-card p-5">
          <div className="mb-4">
            <h2 className="text-sm font-semibold text-slate-900">Inspection Activity Over Time</h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Recorded Normal & Defective inspections grouped by time bucket
            </p>
          </div>
          {activityData.length > 0 ? (
            <div className="h-52">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={activityData} margin={{ top: 6, right: 10, left: -16, bottom: 0 }}>
                  <defs>
                    <linearGradient id="gradDef" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#EF4444" stopOpacity={0.25} />
                      <stop offset="95%" stopColor="#EF4444" stopOpacity={0} />
                    </linearGradient>
                    <linearGradient id="gradNorm" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#10B981" stopOpacity={0.25} />
                      <stop offset="95%" stopColor="#10B981" stopOpacity={0} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                  <XAxis dataKey="label" tick={{ fontSize: 11, fill: "#64748B" }} axisLine={false} tickLine={false} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: "#64748B" }} axisLine={false} tickLine={false} />
                  <Tooltip
                    contentStyle={{
                      borderRadius: 10,
                      border: "1px solid #E2E8F0",
                      fontSize: 12,
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  <Area
                    type="monotone"
                    dataKey="normal"
                    name="Normal"
                    stroke="#10B981"
                    strokeWidth={2}
                    fill="url(#gradNorm)"
                  />
                  <Area
                    type="monotone"
                    dataKey="defective"
                    name="Defective"
                    stroke="#EF4444"
                    strokeWidth={2}
                    fill="url(#gradDef)"
                  />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="h-52 flex items-center justify-center text-xs text-slate-400">
              No inspection activity logged yet.
            </div>
          )}
        </div>

        {/* Model Inference Speed Comparison */}
        <div className="surface-card p-5">
          <div className="mb-4">
            <h2 className="text-sm font-semibold text-slate-900">
              Model Inference Latency Comparison (GPU)
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Macro-average single-image inference time in milliseconds (lower is faster)
            </p>
          </div>
          <div className="h-52">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={speedChartData}
                layout="vertical"
                margin={{ top: 4, right: 24, left: 12, bottom: 0 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" horizontal={false} />
                <XAxis type="number" unit=" ms" tick={{ fontSize: 11, fill: "#64748B" }} axisLine={false} tickLine={false} />
                <YAxis
                  type="category"
                  dataKey="model"
                  width={84}
                  tick={{ fontSize: 12, fill: "#334155", fontWeight: 500 }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip
                  formatter={(v: number) => [`${v.toFixed(2)} ms`, "Avg Latency"]}
                  contentStyle={{
                    borderRadius: 10,
                    border: "1px solid #E2E8F0",
                    fontSize: 12,
                  }}
                />
                <Bar dataKey="latency" radius={[0, 6, 6, 0]} barSize={26}>
                  {speedChartData.map((entry) => (
                    <Cell key={entry.model} fill={entry.fill} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </section>

      {/* D. Model Performance Overview Panels */}
      <section className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {(["patchcore", "padim", "efficientad"] as const).map((m) => {
          const avg = metrics?.model_averages[m];
          if (!avg) return null;
          const color = MODEL_ACCENTS[m];
          const bars = [
            { label: "Image AUROC", val: avg.avg_image_auroc * 100 },
            { label: "Pixel AUROC", val: avg.avg_pixel_auroc * 100 },
            { label: "AUPRO", val: avg.avg_aupro * 100 },
          ];
          return (
            <div key={m} className="surface-card card-interactive p-5">
              <div className="flex items-center justify-between mb-4">
                <div className="flex items-center gap-2">
                  <span className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: color }} />
                  <h3 className="text-sm font-semibold text-slate-900">{MODEL_NAMES[m]}</h3>
                </div>
                <span className="text-xs font-mono text-slate-600 bg-slate-100 px-2 py-0.5 rounded-md">
                  {avg.avg_inference_time_ms.toFixed(1)} ms
                </span>
              </div>
              <div className="space-y-3">
                {bars.map((b) => (
                  <div key={b.label} className="space-y-1">
                    <div className="flex items-center justify-between text-xs">
                      <span className="text-slate-500">{b.label}</span>
                      <span className="font-mono font-semibold text-slate-900">
                        {b.val.toFixed(2)}%
                      </span>
                    </div>
                    <div className="h-1.5 bg-slate-100 rounded-full overflow-hidden">
                      <div
                        className="h-full rounded-full transition-all duration-500"
                        style={{ width: `${Math.min(100, b.val)}%`, backgroundColor: color }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          );
        })}
      </section>

      {/* E. Recent Inspections */}
      <section className="surface-card overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-100 flex items-center justify-between">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">Recent Inspections</h2>
            <p className="text-xs text-slate-500">Latest real-time predictions persisted in SQLite</p>
          </div>
          <button
            type="button"
            onClick={() => onNavigate("history")}
            className="text-xs font-semibold text-blue-600 hover:text-blue-700 cursor-pointer"
          >
            View All History
          </button>
        </div>

        {recentRows.length > 0 ? (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50/80 text-slate-500 uppercase tracking-wider text-[11px] border-b border-slate-200/80">
                <tr>
                  <th className="px-5 py-3">Product</th>
                  <th className="px-4 py-3">Category</th>
                  <th className="px-4 py-3">Model</th>
                  <th className="px-4 py-3">Status</th>
                  <th className="px-4 py-3 text-right">Anomaly Score</th>
                  <th className="px-4 py-3 text-right">Latency</th>
                  <th className="px-4 py-3 text-right">Date</th>
                  <th className="px-5 py-3 text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {recentRows.map((item) => (
                  <tr key={item.id} className="hover:bg-slate-50/80 transition-colors">
                    <td className="px-5 py-3">
                      <div className="flex items-center gap-3">
                        <img
                          src={resolveAssetUrl(item.image_url)}
                          alt={item.filename}
                          className="w-9 h-9 rounded-lg object-cover border border-slate-200 bg-slate-100 shrink-0"
                        />
                        <span className="font-medium text-slate-900 truncate max-w-[160px]">
                          {item.filename}
                        </span>
                      </div>
                    </td>
                    <td className="px-4 py-3 capitalize text-slate-700">
                      {item.category.replace("_", " ")}
                    </td>
                    <td className="px-4 py-3 font-medium text-slate-700">
                      {MODEL_NAMES[item.model] || item.model}
                    </td>
                    <td className="px-4 py-3">
                      <span
                        className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[11px] font-semibold ${
                          item.is_defective
                            ? "bg-rose-50 text-rose-700 ring-1 ring-rose-200"
                            : "bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200"
                        }`}
                      >
                        <span
                          className={`w-1.5 h-1.5 rounded-full ${
                            item.is_defective ? "bg-rose-500" : "bg-emerald-500"
                          }`}
                        />
                        {item.prediction}
                      </span>
                    </td>
                    <td className="px-4 py-3 text-right font-mono text-slate-800">
                      {item.anomaly_score.toFixed(3)}
                    </td>
                    <td className="px-4 py-3 text-right font-mono text-slate-500">
                      {item.inference_time_ms.toFixed(1)} ms
                    </td>
                    <td className="px-4 py-3 text-right text-slate-500 whitespace-nowrap">
                      {new Date(item.created_at).toLocaleString()}
                    </td>
                    <td className="px-5 py-3 text-right">
                      <button
                        type="button"
                        onClick={() => setSelectedItem(item)}
                        className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md border border-slate-200 bg-white text-[11px] font-medium text-slate-700 hover:bg-slate-50 cursor-pointer"
                      >
                        <Eye className="w-3 h-3" />
                        Details
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="p-10 text-center text-sm text-slate-500">
            No inspections logged yet. Run your first inspection in AI Inspection.
          </div>
        )}
      </section>

      {/* Details Modal */}
      {selectedItem && (
        <div
          className="fixed inset-0 z-50 bg-slate-950/60 backdrop-blur-xs flex items-center justify-center p-4"
          onClick={() => setSelectedItem(null)}
        >
          <div
            className="bg-white rounded-2xl border border-slate-200 max-w-md w-full overflow-hidden shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="px-5 py-4 border-b border-slate-100 flex items-center justify-between">
              <div>
                <div className="text-sm font-semibold text-slate-900">
                  Inspection #{selectedItem.id}
                </div>
                <div className="text-xs text-slate-500 truncate max-w-[260px]">
                  {selectedItem.filename}
                </div>
              </div>
              <button
                type="button"
                onClick={() => setSelectedItem(null)}
                className="p-1.5 rounded-lg text-slate-400 hover:bg-slate-100 hover:text-slate-700 cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="p-5 space-y-4">
              <img
                src={resolveAssetUrl(selectedItem.image_url)}
                alt={selectedItem.filename}
                className="w-full h-56 object-contain rounded-xl bg-slate-950/5 border border-slate-200"
              />
              <div className="grid grid-cols-2 gap-3 text-xs">
                <div className="p-3 rounded-lg bg-slate-50 border border-slate-100">
                  <span className="text-slate-400 block">Status</span>
                  <span
                    className={`font-semibold ${
                      selectedItem.is_defective ? "text-rose-700" : "text-emerald-700"
                    }`}
                  >
                    {selectedItem.prediction}
                  </span>
                </div>
                <div className="p-3 rounded-lg bg-slate-50 border border-slate-100">
                  <span className="text-slate-400 block">Category & Model</span>
                  <span className="font-semibold text-slate-800 capitalize">
                    {selectedItem.category.replace("_", " ")} • {selectedItem.model}
                  </span>
                </div>
                <div className="p-3 rounded-lg bg-slate-50 border border-slate-100">
                  <span className="text-slate-400 block">Anomaly Score / Threshold</span>
                  <span className="font-mono font-semibold text-slate-900">
                    {selectedItem.anomaly_score.toFixed(4)} / {selectedItem.threshold.toFixed(4)}
                  </span>
                </div>
                <div className="p-3 rounded-lg bg-slate-50 border border-slate-100">
                  <span className="text-slate-400 block">Inference Latency</span>
                  <span className="font-mono font-semibold text-slate-900">
                    {selectedItem.inference_time_ms.toFixed(2)} ms
                  </span>
                </div>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
