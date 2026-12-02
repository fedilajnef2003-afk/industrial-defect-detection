import type {
  CategoryId,
  CategoryInfo,
  CompareResponse,
  HealthResponse,
  HistoryResponse,
  MetricsResponse,
  ModelId,
  ModelInfo,
  PredictionResponse,
  SampleImageItem,
} from "../types/api";

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "";

async function handleResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      if (typeof err?.detail === "string") {
        detail = err.detail;
      } else if (Array.isArray(err?.detail) && err.detail[0]?.msg) {
        detail = err.detail[0].msg;
      }
    } catch {
      // keep default HTTP status message
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export function resolveAssetUrl(path: string): string {
  if (!path) return "";
  if (path.startsWith("data:") || path.startsWith("http://") || path.startsWith("https://")) {
    return path;
  }
  return `${API_BASE}${path}`;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE}/api/health`);
  return handleResponse<HealthResponse>(res);
}

export async function fetchCategories(): Promise<CategoryInfo[]> {
  const res = await fetch(`${API_BASE}/api/categories`);
  const data = await handleResponse<{ categories: CategoryInfo[] }>(res);
  return data.categories;
}

export async function fetchModels(): Promise<ModelInfo[]> {
  const res = await fetch(`${API_BASE}/api/models`);
  const data = await handleResponse<{ models: ModelInfo[] }>(res);
  return data.models;
}

export async function fetchMetrics(params?: {
  category?: string;
  model?: string;
}): Promise<MetricsResponse> {
  const qs = new URLSearchParams();
  if (params?.category) qs.set("category", params.category);
  if (params?.model) qs.set("model", params.model);
  const suffix = qs.toString() ? `?${qs.toString()}` : "";
  const res = await fetch(`${API_BASE}/api/metrics${suffix}`);
  return handleResponse<MetricsResponse>(res);
}

export async function fetchHistory(params?: {
  category?: string;
  model?: string;
  prediction?: string;
  limit?: number;
}): Promise<HistoryResponse> {
  const qs = new URLSearchParams();
  if (params?.category) qs.set("category", params.category);
  if (params?.model) qs.set("model", params.model);
  if (params?.prediction) qs.set("prediction", params.prediction);
  if (params?.limit) qs.set("limit", String(params.limit));
  const suffix = qs.toString() ? `?${qs.toString()}` : "";
  const res = await fetch(`${API_BASE}/api/history${suffix}`);
  return handleResponse<HistoryResponse>(res);
}

export async function predictImage(
  file: File,
  category: CategoryId,
  model: ModelId
): Promise<PredictionResponse> {
  const form = new FormData();
  form.append("file", file);
  form.append("category", category);
  form.append("model", model);

  const res = await fetch(`${API_BASE}/api/predict`, {
    method: "POST",
    body: form,
  });
  return handleResponse<PredictionResponse>(res);
}

export async function compareImage(
  file: File,
  category: CategoryId
): Promise<CompareResponse> {
  const form = new FormData();
  form.append("file", file);
  form.append("category", category);

  const res = await fetch(`${API_BASE}/api/compare`, {
    method: "POST",
    body: form,
  });
  return handleResponse<CompareResponse>(res);
}

export async function fetchSamples(category?: CategoryId): Promise<SampleImageItem[]> {
  const qs = category ? `?category=${encodeURIComponent(category)}` : "";
  const res = await fetch(`${API_BASE}/api/samples${qs}`);
  const data = await handleResponse<{ samples: SampleImageItem[] }>(res);
  return data.samples;
}

export async function loadSampleAsFile(sample: SampleImageItem): Promise<File> {
  const res = await fetch(resolveAssetUrl(sample.url));
  if (!res.ok) throw new Error(`Could not load sample image (${res.status})`);
  const blob = await res.blob();
  return new File([blob], sample.filename, { type: blob.type || "image/png" });
}
