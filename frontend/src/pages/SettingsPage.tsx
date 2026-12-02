import { useState } from "react";
import { Check, Cpu, Database, Server, Sliders } from "lucide-react";
import type { ToastKind } from "../components/Toast";
import type { CategoryId, HealthResponse, ModelId } from "../types/api";
import { loadPreferences, savePreferences, type UserPreferences } from "../utils/preferences";

interface SettingsPageProps {
  health: HealthResponse | null;
  onNotify: (kind: ToastKind, title: string, description?: string) => void;
}

export function SettingsPage({ health, onNotify }: SettingsPageProps) {
  const [prefs, setPrefs] = useState<UserPreferences>(loadPreferences);

  const handleSave = () => {
    savePreferences(prefs);
    onNotify(
      "success",
      "Preferences saved",
      "Default category, model, and table density updated locally."
    );
  };

  return (
    <div className="space-y-6 max-w-4xl">
      <div>
        <h1 className="text-xl font-semibold tracking-tight text-slate-900">
          Platform Settings & Diagnostics
        </h1>
        <p className="text-sm text-slate-500 mt-0.5">
          Configure workspace defaults and monitor the live FastAPI + PyTorch inference engine.
        </p>
      </div>

      {/* Inspection Defaults */}
      <div className="surface-card p-6 space-y-5">
        <div className="flex items-center gap-2.5 pb-3 border-b border-slate-100">
          <Sliders className="w-4 h-4 text-blue-600" />
          <h2 className="text-sm font-semibold text-slate-900">Inspection Workspace Defaults</h2>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1.5">
              Default Product Category
            </label>
            <select
              value={prefs.defaultCategory}
              onChange={(e) =>
                setPrefs({ ...prefs, defaultCategory: e.target.value as CategoryId })
              }
              className="w-full px-3 py-2 rounded-lg border border-slate-200 bg-white text-sm text-slate-800"
            >
              <option value="bottle">Bottle</option>
              <option value="screw">Screw</option>
              <option value="metal_nut">Metal Nut</option>
            </select>
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1.5">
              Default Anomaly Detection Model
            </label>
            <select
              value={prefs.defaultModel}
              onChange={(e) => setPrefs({ ...prefs, defaultModel: e.target.value as ModelId })}
              className="w-full px-3 py-2 rounded-lg border border-slate-200 bg-white text-sm text-slate-800"
            >
              <option value="patchcore">PatchCore (Highest Accuracy)</option>
              <option value="padim">PaDiM (Fastest Latency)</option>
              <option value="efficientad">EfficientAD (Compact 31 MB)</option>
            </select>
          </div>
        </div>

        <label className="flex items-center justify-between p-3.5 rounded-xl bg-slate-50 border border-slate-200/80 cursor-pointer">
          <div>
            <div className="text-xs font-semibold text-slate-800">Compact History Table Rows</div>
            <div className="text-[11px] text-slate-500 mt-0.5">
              Display more inspection records per screen in Inspection History
            </div>
          </div>
          <input
            type="checkbox"
            checked={prefs.compactTables}
            onChange={(e) => setPrefs({ ...prefs, compactTables: e.target.checked })}
            className="w-4 h-4 accent-blue-600 rounded cursor-pointer"
          />
        </label>

        <div className="flex justify-end">
          <button
            type="button"
            onClick={handleSave}
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-blue-600 text-xs font-semibold text-white hover:bg-blue-700 cursor-pointer"
          >
            <Check className="w-3.5 h-3.5" />
            Save Preferences
          </button>
        </div>
      </div>

      {/* Live Engine Diagnostics */}
      <div className="surface-card p-6 space-y-4">
        <div className="flex items-center gap-2.5 pb-3 border-b border-slate-100">
          <Server className="w-4 h-4 text-blue-600" />
          <h2 className="text-sm font-semibold text-slate-900">Live Backend & Hardware Status</h2>
        </div>

        {health ? (
          <div className="space-y-4">
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
              <div className="p-3.5 rounded-xl bg-slate-50 border border-slate-200/70">
                <div className="text-slate-400 flex items-center gap-1.5">
                  <Cpu className="w-3.5 h-3.5" />
                  Compute Device
                </div>
                <div className="font-semibold text-slate-900 mt-1">{health.gpu_name}</div>
                <div className="text-[11px] font-mono text-emerald-600 mt-0.5">
                  CUDA: {health.cuda_available ? "Enabled" : "CPU Fallback"}
                </div>
              </div>

              <div className="p-3.5 rounded-xl bg-slate-50 border border-slate-200/70">
                <div className="text-slate-400 flex items-center gap-1.5">
                  <Database className="w-3.5 h-3.5" />
                  Trained Checkpoints
                </div>
                <div className="font-semibold font-mono text-slate-900 mt-1">
                  {health.available_checkpoints} / 9 Ready
                </div>
                <div className="text-[11px] text-slate-500 mt-0.5">
                  3 models × 3 MVTec AD categories
                </div>
              </div>

              <div className="p-3.5 rounded-xl bg-slate-50 border border-slate-200/70">
                <div className="text-slate-400">In-Memory Model Cache</div>
                <div className="font-semibold font-mono text-slate-900 mt-1">
                  {health.loaded_models.length} Loaded
                </div>
                <div className="text-[11px] text-slate-500 mt-0.5">GPU LRU residency active</div>
              </div>
            </div>

            {health.loaded_models.length > 0 && (
              <div>
                <div className="text-xs font-medium text-slate-600 mb-2">
                  Currently Cached Models in Memory
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {health.loaded_models.map((k) => (
                    <span
                      key={k}
                      className="px-2.5 py-1 rounded-md bg-blue-50 border border-blue-200/70 text-[11px] font-mono font-medium text-blue-800"
                    >
                      {k}
                    </span>
                  ))}
                </div>
              </div>
            )}
          </div>
        ) : (
          <div className="p-4 rounded-xl bg-rose-50 border border-rose-200 text-xs text-rose-700">
            Backend API is currently unreachable. Start FastAPI on{" "}
            <code className="font-mono">http://127.0.0.1:8000</code>.
          </div>
        )}
      </div>
    </div>
  );
}
