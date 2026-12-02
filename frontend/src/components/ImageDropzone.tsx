import { useRef, useState } from "react";
import { FileImage, RefreshCw, Upload, X } from "lucide-react";

interface ImageDropzoneProps {
  file: File | null;
  previewUrl: string | null;
  onSelect: (file: File | null) => void;
  disabled?: boolean;
  progress?: number | null;
}

export function ImageDropzone({
  file,
  previewUrl,
  onSelect,
  disabled = false,
  progress = null,
}: ImageDropzoneProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);

  const handleFiles = (files: FileList | null) => {
    if (!files || files.length === 0) return;
    onSelect(files[0]);
  };

  return (
    <div
      onDragOver={(e) => {
        e.preventDefault();
        if (!disabled) setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        if (!disabled) handleFiles(e.dataTransfer.files);
      }}
      className={`relative rounded-xl border-2 border-dashed transition-all duration-150 ${
        dragging
          ? "border-blue-500 bg-blue-50/70 ring-4 ring-blue-500/10"
          : file
            ? "border-slate-200 bg-slate-50/60"
            : "border-slate-300 bg-slate-50/40 hover:border-blue-400 hover:bg-blue-50/20"
      } ${disabled ? "opacity-75 pointer-events-none" : ""}`}
    >
      <input
        ref={inputRef}
        type="file"
        accept="image/png,image/jpeg,image/bmp,image/webp,image/tiff"
        className="hidden"
        onChange={(e) => handleFiles(e.target.files)}
      />

      {previewUrl && file ? (
        <div className="p-4 flex flex-col sm:flex-row items-center gap-4">
          <div className="relative w-28 h-28 rounded-lg bg-slate-950/5 border border-slate-200 overflow-hidden shrink-0 flex items-center justify-center p-1">
            <img
              src={previewUrl}
              alt="Selected industrial product"
              className="w-full h-full object-contain rounded"
            />
          </div>
          <div className="flex-1 min-w-0 text-center sm:text-left w-full">
            <div className="flex items-center justify-center sm:justify-start gap-2">
              <FileImage className="w-4 h-4 text-blue-600 shrink-0" />
              <p className="text-sm font-semibold text-slate-900 truncate">{file.name}</p>
            </div>
            <p className="text-xs text-slate-500 mt-1">
              {(file.size / 1024).toFixed(1)} KB • {file.type || "image"} • Ready for AI inference
            </p>

            {progress !== null && (
              <div className="mt-2.5 space-y-1">
                <div className="flex items-center justify-between text-[11px] text-slate-500">
                  <span>Processing image on backend...</span>
                  <span className="font-mono font-medium text-blue-600">{progress}%</span>
                </div>
                <div className="w-full h-1.5 bg-slate-200 rounded-full overflow-hidden">
                  <div
                    className="h-full bg-blue-600 rounded-full transition-all duration-200"
                    style={{ width: `${progress}%` }}
                  />
                </div>
              </div>
            )}

            <div className="mt-3 flex items-center justify-center sm:justify-start gap-2">
              <button
                type="button"
                onClick={() => inputRef.current?.click()}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg border border-slate-200 bg-white text-slate-700 hover:bg-slate-50 shadow-2xs cursor-pointer"
              >
                <RefreshCw className="w-3.5 h-3.5" />
                Replace
              </button>
              <button
                type="button"
                onClick={() => {
                  onSelect(null);
                  if (inputRef.current) inputRef.current.value = "";
                }}
                className="inline-flex items-center gap-1 px-3 py-1.5 text-xs font-medium rounded-lg border border-rose-200 bg-rose-50 text-rose-700 hover:bg-rose-100 cursor-pointer"
              >
                <X className="w-3.5 h-3.5" />
                Remove
              </button>
            </div>
          </div>
        </div>
      ) : (
        <button
          type="button"
          onClick={() => inputRef.current?.click()}
          className="w-full py-10 px-6 flex flex-col items-center justify-center text-center cursor-pointer group"
        >
          <div className="w-12 h-12 rounded-xl bg-white border border-slate-200 flex items-center justify-center mb-3.5 shadow-xs group-hover:border-blue-300 group-hover:bg-blue-50/50 transition-colors">
            <Upload className="w-5 h-5 text-slate-600 group-hover:text-blue-600 transition-colors" />
          </div>
          <p className="text-sm font-semibold text-slate-800">
            Drop an industrial product image here, or{" "}
            <span className="text-blue-600 underline decoration-blue-600/40 underline-offset-2">
              browse files
            </span>
          </p>
          <p className="text-xs text-slate-500 mt-1.5">
            Upload a top-down inspection image matching the selected product category
          </p>
          <div className="flex flex-wrap items-center justify-center gap-1.5 mt-3.5">
            {["PNG", "JPG", "BMP", "WEBP", "TIFF", "Max 10 MB"].map((tag) => (
              <span
                key={tag}
                className="px-2 py-0.5 rounded bg-white border border-slate-200 text-[10px] font-mono font-medium text-slate-500"
              >
                {tag}
              </span>
            ))}
          </div>
        </button>
      )}
    </div>
  );
}
