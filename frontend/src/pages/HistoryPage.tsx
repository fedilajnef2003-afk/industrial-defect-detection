import { useEffect, useMemo, useState } from "react";
import {
  ArrowDown,
  ArrowUp,
  ArrowUpDown,
  ChevronLeft,
  ChevronRight,
  Download,
  Eye,
  Search,
  X,
} from "lucide-react";
import { fetchHistory, resolveAssetUrl } from "../api/client";
import type { ToastKind } from "../components/Toast";
import type { HistoryItem } from "../types/api";
import { loadPreferences } from "../utils/preferences";

interface HistoryPageProps {
  refreshKey: number;
  initialSearch?: string;
  onNotify: (kind: ToastKind, title: string, description?: string) => void;
}

const MODEL_LABELS: Record<string, string> = {
  patchcore: "PatchCore",
  padim: "PaDiM",
  efficientad: "EfficientAD",
};

type SortField = "id" | "anomaly_score" | "inference_time_ms" | "created_at";
type DateRange = "all" | "today" | "7d";

export function HistoryPage({
  refreshKey,
  initialSearch = "",
  onNotify,
}: HistoryPageProps) {
  const [search, setSearch] = useState(initialSearch);
  const [category, setCategory] = useState<string>("");
  const [model, setModel] = useState<string>("");
  const [prediction, setPrediction] = useState<string>("");
  const [dateRange, setDateRange] = useState<DateRange>("all");
  const [sortField, setSortField] = useState<SortField>("id");
  const [sortDir, setSortDir] = useState<"asc" | "desc">("desc");
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(10);

  const [items, setItems] = useState<HistoryItem[]>([]);
  const [selected, setSelected] = useState<HistoryItem | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const compact = loadPreferences().compactTables;

  useEffect(() => {
    if (initialSearch) setSearch(initialSearch);
  }, [initialSearch]);

  useEffect(() => {
    let active = true;
    const load = async () => {
      setLoading(true);
      setError(null);
      try {
        const res = await fetchHistory({
          category: category || undefined,
          model: model || undefined,
          prediction: prediction || undefined,
          limit: 500,
        });
        if (active) setItems(res.items);
      } catch (err) {
        if (active) {
          setError(err instanceof Error ? err.message : "Failed to load inspection history.");
        }
      } finally {
        if (active) setLoading(false);
      }
    };
    load();
    return () => {
      active = false;
    };
  }, [category, model, prediction, refreshKey]);

  const filteredAndSorted = useMemo(() => {
    const now = Date.now();
    const startOfToday = new Date();
    startOfToday.setHours(0, 0, 0, 0);
    const q = search.trim().toLowerCase();

    const filtered = items.filter((item) => {
      if (q) {
        const hay = `${item.filename} ${item.category} ${item.model} ${item.prediction}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      if (dateRange === "today") {
        if (new Date(item.created_at).getTime() < startOfToday.getTime()) return false;
      } else if (dateRange === "7d") {
        if (now - new Date(item.created_at).getTime() > 7 * 24 * 3600 * 1000) return false;
      }
      return true;
    });

    const sorted = [...filtered].sort((a, b) => {
      let cmp = 0;
      if (sortField === "id") cmp = a.id - b.id;
      else if (sortField === "anomaly_score") cmp = a.anomaly_score - b.anomaly_score;
      else if (sortField === "inference_time_ms") cmp = a.inference_time_ms - b.inference_time_ms;
      else cmp = new Date(a.created_at).getTime() - new Date(b.created_at).getTime();
      return sortDir === "asc" ? cmp : -cmp;
    });

    return sorted;
  }, [items, search, dateRange, sortField, sortDir]);

  useEffect(() => {
    setPage(1);
  }, [search, category, model, prediction, dateRange, pageSize]);

  const totalPages = Math.max(1, Math.ceil(filteredAndSorted.length / pageSize));
  const paginated = filteredAndSorted.slice((page - 1) * pageSize, page * pageSize);

  const toggleSort = (field: SortField) => {
    if (sortField === field) {
      setSortDir((d) => (d === "asc" ? "desc" : "asc"));
    } else {
      setSortField(field);
      setSortDir("desc");
    }
  };

  const renderSortIcon = (field: SortField) => {
    if (sortField !== field) return <ArrowUpDown className="w-3 h-3 opacity-40" />;
    return sortDir === "asc" ? (
      <ArrowUp className="w-3 h-3 text-blue-600" />
    ) : (
      <ArrowDown className="w-3 h-3 text-blue-600" />
    );
  };

  const handleExportCsv = () => {
    if (filteredAndSorted.length === 0) return;
    const header = [
      "id",
      "created_at",
      "filename",
      "category",
      "model",
      "prediction",
      "anomaly_score",
      "threshold",
      "inference_time_ms",
    ];
    const rows = filteredAndSorted.map((r) =>
      [
        r.id,
        r.created_at,
        `"${r.filename.replace(/"/g, '""')}"`,
        r.category,
        r.model,
        r.prediction,
        r.anomaly_score,
        r.threshold,
        r.inference_time_ms,
      ].join(",")
    );
    const csv = [header.join(","), ...rows].join("\n");
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `visionqc_history_${new Date().toISOString().slice(0, 10)}.csv`;
    a.click();
    URL.revokeObjectURL(url);
    onNotify("info", "History exported", `Exported ${filteredAndSorted.length} records to CSV.`);
  };

  const hasFilters = Boolean(search || category || model || prediction || dateRange !== "all");

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-slate-900">
            Inspection Audit History
          </h1>
          <p className="text-sm text-slate-500 mt-0.5">
            Search, filter, sort, and audit every inspection stored in SQLite.
          </p>
        </div>
        <button
          type="button"
          disabled={filteredAndSorted.length === 0}
          onClick={handleExportCsv}
          className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg border border-slate-200 bg-white text-xs font-semibold text-slate-700 hover:bg-slate-50 disabled:opacity-40 self-start sm:self-auto cursor-pointer"
        >
          <Download className="w-3.5 h-3.5" />
          Export CSV ({filteredAndSorted.length})
        </button>
      </div>

      {/* Filter Bar */}
      <div className="surface-card p-4 flex flex-wrap items-center gap-2.5">
        <div className="relative flex-1 min-w-[200px]">
          <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search filename, category, model..."
            className="w-full pl-8 pr-3 py-1.5 rounded-lg border border-slate-200 bg-slate-50/70 text-xs text-slate-800 placeholder:text-slate-400 focus:outline-none focus:bg-white focus:border-blue-500 focus:ring-2 focus:ring-blue-500/15"
          />
        </div>

        <select
          value={category}
          onChange={(e) => setCategory(e.target.value)}
          className="px-3 py-1.5 rounded-lg border border-slate-200 bg-white text-xs font-medium text-slate-700"
        >
          <option value="">All Categories</option>
          <option value="bottle">Bottle</option>
          <option value="screw">Screw</option>
          <option value="metal_nut">Metal Nut</option>
        </select>

        <select
          value={model}
          onChange={(e) => setModel(e.target.value)}
          className="px-3 py-1.5 rounded-lg border border-slate-200 bg-white text-xs font-medium text-slate-700"
        >
          <option value="">All Models</option>
          <option value="patchcore">PatchCore</option>
          <option value="padim">PaDiM</option>
          <option value="efficientad">EfficientAD</option>
        </select>

        <select
          value={prediction}
          onChange={(e) => setPrediction(e.target.value)}
          className="px-3 py-1.5 rounded-lg border border-slate-200 bg-white text-xs font-medium text-slate-700"
        >
          <option value="">All Statuses</option>
          <option value="Normal">Normal</option>
          <option value="Defective">Defective</option>
        </select>

        <select
          value={dateRange}
          onChange={(e) => setDateRange(e.target.value as DateRange)}
          className="px-3 py-1.5 rounded-lg border border-slate-200 bg-white text-xs font-medium text-slate-700"
        >
          <option value="all">All Dates</option>
          <option value="today">Today</option>
          <option value="7d">Last 7 Days</option>
        </select>

        {hasFilters && (
          <button
            type="button"
            onClick={() => {
              setSearch("");
              setCategory("");
              setModel("");
              setPrediction("");
              setDateRange("all");
            }}
            className="text-xs font-semibold text-blue-600 hover:text-blue-700 px-2 cursor-pointer"
          >
            Reset
          </button>
        )}
      </div>

      {error && (
        <div className="surface-card p-4 border-rose-200 bg-rose-50 text-xs text-rose-700">
          {error}
        </div>
      )}

      {/* Table Card */}
      <div className="surface-card overflow-hidden">
        {loading ? (
          <div className="p-5 space-y-3">
            {[1, 2, 3, 4, 5].map((i) => (
              <div key={i} className="h-12 rounded-lg skeleton" />
            ))}
          </div>
        ) : paginated.length === 0 ? (
          <div className="py-16 px-4 text-center">
            <p className="text-sm font-medium text-slate-700">No matching inspection records</p>
            <p className="text-xs text-slate-500 mt-1">
              Try adjusting your search or filter criteria, or run a new inspection.
            </p>
          </div>
        ) : (
          <>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-50/90 text-slate-500 uppercase tracking-wider text-[11px] border-b border-slate-200/80">
                  <tr>
                    <th className="px-5 py-3">
                      <button
                        type="button"
                        onClick={() => toggleSort("id")}
                        className="inline-flex items-center gap-1 cursor-pointer hover:text-slate-800"
                      >
                        ID {renderSortIcon("id")}
                      </button>
                    </th>
                    <th className="px-4 py-3">Product Image</th>
                    <th className="px-4 py-3">Category</th>
                    <th className="px-4 py-3">Model</th>
                    <th className="px-4 py-3">Prediction</th>
                    <th className="px-4 py-3 text-right">
                      <button
                        type="button"
                        onClick={() => toggleSort("anomaly_score")}
                        className="inline-flex items-center gap-1 cursor-pointer hover:text-slate-800"
                      >
                        Score {renderSortIcon("anomaly_score")}
                      </button>
                    </th>
                    <th className="px-4 py-3 text-right">
                      <button
                        type="button"
                        onClick={() => toggleSort("inference_time_ms")}
                        className="inline-flex items-center gap-1 cursor-pointer hover:text-slate-800"
                      >
                        Latency {renderSortIcon("inference_time_ms")}
                      </button>
                    </th>
                    <th className="px-4 py-3 text-right">
                      <button
                        type="button"
                        onClick={() => toggleSort("created_at")}
                        className="inline-flex items-center gap-1 cursor-pointer hover:text-slate-800"
                      >
                        Date {renderSortIcon("created_at")}
                      </button>
                    </th>
                    <th className="px-5 py-3 text-right">Details</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {paginated.map((item) => (
                    <tr key={item.id} className="hover:bg-slate-50/80 transition-colors">
                      <td className={`px-5 ${compact ? "py-2" : "py-3"} font-mono text-slate-400`}>
                        #{item.id}
                      </td>
                      <td className={`px-4 ${compact ? "py-2" : "py-3"}`}>
                        <div className="flex items-center gap-2.5">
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
                      <td className={`px-4 ${compact ? "py-2" : "py-3"} capitalize text-slate-700`}>
                        {item.category.replace("_", " ")}
                      </td>
                      <td className={`px-4 ${compact ? "py-2" : "py-3"} font-medium text-slate-800`}>
                        {MODEL_LABELS[item.model] || item.model}
                      </td>
                      <td className={`px-4 ${compact ? "py-2" : "py-3"}`}>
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
                      <td
                        className={`px-4 ${compact ? "py-2" : "py-3"} text-right font-mono font-semibold text-slate-900`}
                      >
                        {item.anomaly_score.toFixed(4)}
                      </td>
                      <td
                        className={`px-4 ${compact ? "py-2" : "py-3"} text-right font-mono text-slate-600`}
                      >
                        {item.inference_time_ms.toFixed(1)} ms
                      </td>
                      <td
                        className={`px-4 ${compact ? "py-2" : "py-3"} text-right text-slate-500 whitespace-nowrap`}
                      >
                        {new Date(item.created_at).toLocaleString()}
                      </td>
                      <td className={`px-5 ${compact ? "py-2" : "py-3"} text-right`}>
                        <button
                          type="button"
                          onClick={() => setSelected(item)}
                          className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md border border-slate-200 bg-white text-[11px] font-medium text-slate-700 hover:bg-slate-50 cursor-pointer"
                        >
                          <Eye className="w-3 h-3" />
                          Inspect
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {/* Pagination Footer */}
            <div className="px-5 py-3 border-t border-slate-100 bg-slate-50/50 flex flex-col sm:flex-row sm:items-center justify-between gap-3 text-xs text-slate-500">
              <div className="flex items-center gap-2">
                <span>
                  Showing{" "}
                  <strong className="text-slate-800">
                    {(page - 1) * pageSize + 1}–{Math.min(page * pageSize, filteredAndSorted.length)}
                  </strong>{" "}
                  of <strong className="text-slate-800">{filteredAndSorted.length}</strong>
                </span>
                <select
                  value={pageSize}
                  onChange={(e) => setPageSize(Number(e.target.value))}
                  className="ml-2 px-2 py-1 rounded border border-slate-200 bg-white text-xs text-slate-700"
                >
                  <option value={10}>10 / page</option>
                  <option value={25}>25 / page</option>
                  <option value={50}>50 / page</option>
                </select>
              </div>

              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  disabled={page <= 1}
                  onClick={() => setPage((p) => Math.max(1, p - 1))}
                  className="p-1.5 rounded-lg border border-slate-200 bg-white text-slate-600 hover:bg-slate-50 disabled:opacity-40 cursor-pointer"
                >
                  <ChevronLeft className="w-3.5 h-3.5" />
                </button>
                <span className="px-2 font-mono text-slate-700">
                  Page {page} / {totalPages}
                </span>
                <button
                  type="button"
                  disabled={page >= totalPages}
                  onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                  className="p-1.5 rounded-lg border border-slate-200 bg-white text-slate-600 hover:bg-slate-50 disabled:opacity-40 cursor-pointer"
                >
                  <ChevronRight className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>
          </>
        )}
      </div>

      {/* Inspection Details Modal */}
      {selected && (
        <div
          className="fixed inset-0 z-50 bg-slate-950/60 backdrop-blur-xs flex items-center justify-center p-4"
          onClick={() => setSelected(null)}
        >
          <div
            className="bg-white rounded-2xl border border-slate-200 max-w-3xl w-full overflow-hidden shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="px-5 py-4 border-b border-slate-100 flex items-center justify-between">
              <div className="min-w-0">
                <div className="text-sm font-semibold text-slate-900">
                  Inspection Record #{selected.id}
                </div>
                <div className="text-xs text-slate-500 truncate">{selected.filename}</div>
              </div>
              <button
                type="button"
                onClick={() => setSelected(null)}
                className="p-1.5 rounded-lg text-slate-400 hover:bg-slate-100 hover:text-slate-700 cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="p-5 space-y-4">
              {selected.heatmap_url && selected.overlay_url ? (
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                  <div>
                    <div className="text-[11px] font-semibold text-slate-600 mb-1.5">Original</div>
                    <img
                      src={resolveAssetUrl(selected.image_url)}
                      alt={selected.filename}
                      className="w-full aspect-square object-contain rounded-xl bg-slate-950/5 border border-slate-200"
                    />
                  </div>
                  <div>
                    <div className="text-[11px] font-semibold text-slate-600 mb-1.5">
                      Anomaly Heatmap
                    </div>
                    <img
                      src={resolveAssetUrl(selected.heatmap_url)}
                      alt="Persisted anomaly heatmap"
                      className="w-full aspect-square object-contain rounded-xl bg-slate-950/5 border border-slate-200"
                    />
                  </div>
                  <div>
                    <div className="text-[11px] font-semibold text-slate-600 mb-1.5">
                      Defect Overlay
                    </div>
                    <img
                      src={resolveAssetUrl(selected.overlay_url)}
                      alt="Persisted defect overlay"
                      className="w-full aspect-square object-contain rounded-xl bg-slate-950/5 border border-slate-200"
                    />
                  </div>
                </div>
              ) : (
                <img
                  src={resolveAssetUrl(selected.image_url)}
                  alt={selected.filename}
                  className="w-full h-64 object-contain rounded-xl bg-slate-950/5 border border-slate-200"
                />
              )}
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 text-xs">
                <div className="p-3 rounded-xl bg-slate-50 border border-slate-100">
                  <span className="text-slate-400 block">Prediction Status</span>
                  <span
                    className={`font-semibold text-sm ${
                      selected.is_defective ? "text-rose-700" : "text-emerald-700"
                    }`}
                  >
                    {selected.prediction}
                  </span>
                </div>
                <div className="p-3 rounded-xl bg-slate-50 border border-slate-100">
                  <span className="text-slate-400 block">Category • Model</span>
                  <span className="font-semibold text-sm text-slate-900 capitalize">
                    {selected.category.replace("_", " ")} • {MODEL_LABELS[selected.model]}
                  </span>
                </div>
                <div className="p-3 rounded-xl bg-slate-50 border border-slate-100">
                  <span className="text-slate-400 block">Defect Area • Severity</span>
                  <span className="font-mono font-semibold text-slate-900">
                    {(selected.defect_area_pct ?? 0).toFixed(2)}% • {selected.severity ?? "None"}
                  </span>
                </div>
                <div className="p-3 rounded-xl bg-slate-50 border border-slate-100">
                  <span className="text-slate-400 block">Anomaly Score vs. Threshold</span>
                  <span className="font-mono font-semibold text-slate-900">
                    {selected.anomaly_score.toFixed(4)} / {selected.threshold.toFixed(4)}
                  </span>
                </div>
                <div className="p-3 rounded-xl bg-slate-50 border border-slate-100">
                  <span className="text-slate-400 block">Inference Duration</span>
                  <span className="font-mono font-semibold text-slate-900">
                    {selected.inference_time_ms.toFixed(2)} ms
                  </span>
                </div>
                <div className="p-3 rounded-xl bg-slate-50 border border-slate-100">
                  <span className="text-slate-400 block">Recorded</span>
                  <span className="font-mono text-slate-700">
                    {new Date(selected.created_at).toLocaleString()}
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
