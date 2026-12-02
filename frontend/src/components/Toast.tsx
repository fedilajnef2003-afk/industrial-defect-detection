import { AlertCircle, CheckCircle2, Info, X } from "lucide-react";

export type ToastKind = "success" | "error" | "info";

export interface ToastMessage {
  id: number;
  kind: ToastKind;
  title: string;
  description?: string;
}

interface ToastContainerProps {
  toasts: ToastMessage[];
  onDismiss: (id: number) => void;
}

export function ToastContainer({ toasts, onDismiss }: ToastContainerProps) {
  if (toasts.length === 0) return null;

  return (
    <div className="fixed bottom-5 right-5 z-50 flex flex-col gap-2.5 max-w-sm w-full pointer-events-none px-4 sm:px-0">
      {toasts.map((t) => {
        const Icon =
          t.kind === "success" ? CheckCircle2 : t.kind === "error" ? AlertCircle : Info;
        const accent =
          t.kind === "success"
            ? "border-emerald-200 bg-white text-slate-900"
            : t.kind === "error"
              ? "border-rose-200 bg-white text-slate-900"
              : "border-blue-200 bg-white text-slate-900";
        const iconColor =
          t.kind === "success"
            ? "text-emerald-600"
            : t.kind === "error"
              ? "text-rose-600"
              : "text-blue-600";

        return (
          <div
            key={t.id}
            className={`pointer-events-auto animate-toast-in rounded-xl border p-3.5 shadow-lg shadow-slate-900/10 flex items-start gap-3 ${accent}`}
          >
            <Icon className={`w-4.5 h-4.5 shrink-0 mt-0.5 ${iconColor}`} />
            <div className="flex-1 min-w-0">
              <div className="text-xs font-semibold text-slate-900">{t.title}</div>
              {t.description && (
                <div className="text-xs text-slate-500 mt-0.5 leading-relaxed">
                  {t.description}
                </div>
              )}
            </div>
            <button
              type="button"
              onClick={() => onDismiss(t.id)}
              className="text-slate-400 hover:text-slate-600 p-0.5 rounded cursor-pointer"
              aria-label="Dismiss notification"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        );
      })}
    </div>
  );
}
