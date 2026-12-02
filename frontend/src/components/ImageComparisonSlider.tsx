import { useState } from "react";
import { MoveHorizontal } from "lucide-react";

interface ImageComparisonSliderProps {
  leftSrc: string;
  rightSrc: string;
  leftLabel: string;
  rightLabel: string;
}

export function ImageComparisonSlider({
  leftSrc,
  rightSrc,
  leftLabel,
  rightLabel,
}: ImageComparisonSliderProps) {
  const [position, setPosition] = useState(50);

  return (
    <div className="space-y-3">
      <div className="relative w-full max-w-xl mx-auto aspect-square rounded-xl overflow-hidden bg-slate-950 border border-slate-200 select-none">
        {/* Right (Underlay) Image */}
        <img
          src={rightSrc}
          alt={rightLabel}
          className="absolute inset-0 w-full h-full object-contain pointer-events-none"
        />

        {/* Left (Clipped Overlay) Image */}
        <div
          className="absolute inset-0 overflow-hidden pointer-events-none"
          style={{ clipPath: `inset(0 ${100 - position}% 0 0)` }}
        >
          <img
            src={leftSrc}
            alt={leftLabel}
            className="w-full h-full object-contain"
          />
        </div>

        {/* Vertical Divider */}
        <div
          className="absolute top-0 bottom-0 w-0.5 bg-white shadow-[0_0_8px_rgba(0,0,0,0.6)] pointer-events-none"
          style={{ left: `${position}%` }}
        >
          <div className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-8 h-8 rounded-full bg-white text-slate-900 shadow-md flex items-center justify-center border border-slate-200">
            <MoveHorizontal className="w-4 h-4" />
          </div>
        </div>

        {/* Labels */}
        <span className="absolute top-3 left-3 px-2.5 py-1 rounded-md bg-slate-900/75 text-white text-[11px] font-medium backdrop-blur-xs pointer-events-none">
          {leftLabel}
        </span>
        <span className="absolute top-3 right-3 px-2.5 py-1 rounded-md bg-blue-600/85 text-white text-[11px] font-medium backdrop-blur-xs pointer-events-none">
          {rightLabel}
        </span>

        {/* Invisible Range Input for smooth mouse + touch + keyboard control */}
        <input
          type="range"
          min={0}
          max={100}
          value={position}
          onChange={(e) => setPosition(Number(e.target.value))}
          aria-label="Image comparison split slider"
          className="absolute inset-0 w-full h-full opacity-0 cursor-ew-resize z-10"
        />
      </div>

      <div className="flex items-center justify-center gap-3 text-xs text-slate-500">
        <span>Drag left or right to compare</span>
        <span className="font-mono text-slate-700 bg-slate-100 px-2 py-0.5 rounded">
          {position}%
        </span>
      </div>
    </div>
  );
}
