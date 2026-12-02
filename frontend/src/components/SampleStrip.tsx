import { useEffect, useState } from "react";
import { Loader2, Sparkles } from "lucide-react";
import { fetchSamples, loadSampleAsFile, resolveAssetUrl } from "../api/client";
import type { CategoryId, SampleImageItem } from "../types/api";

interface SampleStripProps {
  category: CategoryId;
  onSelectFile: (file: File) => void;
  disabled?: boolean;
}

export function SampleStrip({ category, onSelectFile, disabled = false }: SampleStripProps) {
  const [samples, setSamples] = useState<SampleImageItem[]>([]);
  const [loadingId, setLoadingId] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    fetchSamples(category)
      .then((list) => {
        if (active) setSamples(list);
      })
      .catch(() => {
        if (active) setSamples([]);
      });
    return () => {
      active = false;
    };
  }, [category]);

  if (samples.length === 0) return null;

  const handlePick = async (s: SampleImageItem) => {
    setLoadingId(s.id);
    try {
      const file = await loadSampleAsFile(s);
      onSelectFile(file);
    } finally {
      setLoadingId(null);
    }
  };

  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between">
        <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-500">
          <Sparkles className="w-3.5 h-3.5 text-blue-600" />
          Quick Demo Samples ({category.replace("_", " ")})
        </span>
        <span className="text-[11px] text-slate-400">1-click load for live testing</span>
      </div>
      <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
        {samples.map((s) => (
          <button
            key={s.id}
            type="button"
            disabled={disabled || loadingId !== null}
            onClick={() => handlePick(s)}
            className="flex items-center gap-2.5 p-2 rounded-xl border border-slate-200 bg-white hover:border-blue-400 hover:bg-blue-50/30 transition-all text-left disabled:opacity-50 cursor-pointer"
          >
            <img
              src={resolveAssetUrl(s.url)}
              alt={s.label}
              className="w-10 h-10 rounded-lg object-cover border border-slate-200 bg-slate-100 shrink-0"
            />
            <div className="min-w-0 flex-1">
              <div className="text-xs font-semibold text-slate-800 truncate">{s.label}</div>
              <span
                className={`inline-block mt-0.5 text-[10px] font-semibold px-1.5 py-0.2 rounded ${
                  s.expected === "Defective"
                    ? "bg-rose-50 text-rose-700"
                    : "bg-emerald-50 text-emerald-700"
                }`}
              >
                {loadingId === s.id ? (
                  <span className="inline-flex items-center gap-1">
                    <Loader2 className="w-2.5 h-2.5 animate-spin" /> Loading
                  </span>
                ) : (
                  s.expected
                )}
              </span>
            </div>
          </button>
        ))}
      </div>
    </div>
  );
}
