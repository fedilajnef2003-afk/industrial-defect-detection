export type CategoryId = "bottle" | "screw" | "metal_nut";
export type ModelId = "patchcore" | "padim" | "efficientad";

export interface HealthResponse {
  status: string;
  device: string;
  gpu_name: string;
  cuda_available: boolean;
  available_checkpoints: number;
  loaded_models: string[];
}

export interface CategoryInfo {
  id: CategoryId;
  label: string;
  train_normal: number;
  test_normal: number;
  test_defective: number;
  defect_types: string[];
  available_models: ModelId[];
}

export interface ModelInfo {
  id: ModelId;
  label: string;
  architecture: string;
  description: string;
  available_categories: CategoryId[];
  loaded_categories: CategoryId[];
  macro_metrics?: Record<string, number> | null;
}

export interface PredictionResponse {
  inspection_id?: number | null;
  filename: string;
  image_url: string;
  heatmap_url?: string | null;
  overlay_url?: string | null;
  model: ModelId;
  category: CategoryId;
  prediction: "Normal" | "Defective";
  is_defective: boolean;
  anomaly_score: number;
  threshold: number;
  pixel_threshold: number;
  defect_area_pct?: number;
  defect_region_count?: number;
  severity?: "None" | "Minor" | "Moderate" | "Severe" | string;
  inference_time_ms: number;
  device: string;
  original_image: string;
  anomaly_heatmap: string;
  defect_overlay: string;
}

export interface SampleImageItem {
  id: string;
  label: string;
  category: CategoryId;
  expected: "Normal" | "Defective";
  filename: string;
  url: string;
}

export interface CompareResponse {
  filename: string;
  image_url: string;
  category: CategoryId;
  total_time_ms: number;
  results: PredictionResponse[];
}

export interface HistoryItem {
  id: number;
  created_at: string;
  filename: string;
  image_url: string;
  heatmap_url?: string | null;
  overlay_url?: string | null;
  category: CategoryId;
  model: ModelId;
  prediction: "Normal" | "Defective";
  is_defective: boolean;
  anomaly_score: number;
  threshold: number;
  defect_area_pct?: number;
  severity?: string;
  inference_time_ms: number;
}

export interface HistorySummary {
  total_inspections: number;
  normal_count: number;
  defective_count: number;
  defect_rate_pct: number;
  avg_inference_time_ms: number;
  by_category: Array<{
    category: string;
    total: number;
    defective: number;
    normal: number;
  }>;
}

export interface HistoryResponse {
  summary: HistorySummary;
  items: HistoryItem[];
}

export interface MetricRecord {
  model: ModelId;
  model_label: string;
  category: CategoryId;
  image_auroc: number;
  precision: number;
  recall: number;
  f1_score: number;
  confusion_matrix: { tn: number; fp: number; fn: number; tp: number };
  pixel_auroc: number;
  pixel_precision: number;
  pixel_recall: number;
  pixel_f1: number;
  aupro: number;
  avg_inference_time_ms: number;
  model_load_time_seconds: number;
  fit_time_seconds: number;
  checkpoint_size_mb: number;
  eval_peak_gpu_memory_mb: number;
  image_threshold: number;
  pixel_threshold: number;
}

export interface MetricsResponse {
  generated_at_utc: string;
  models: ModelId[];
  categories: CategoryId[];
  model_averages: Record<
    string,
    {
      categories_evaluated: number;
      avg_image_auroc: number;
      avg_precision: number;
      avg_recall: number;
      avg_f1_score: number;
      avg_pixel_auroc: number;
      avg_aupro: number;
      avg_inference_time_ms: number;
      avg_model_load_time_s: number;
      avg_checkpoint_size_mb: number;
    }
  >;
  results: MetricRecord[];
}
