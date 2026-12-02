import type { CategoryId, ModelId } from "../types/api";

export interface UserPreferences {
  defaultCategory: CategoryId;
  defaultModel: ModelId;
  compactTables: boolean;
}

const STORAGE_KEY = "visionqc_preferences_v1";

const DEFAULTS: UserPreferences = {
  defaultCategory: "bottle",
  defaultModel: "patchcore",
  compactTables: false,
};

export function loadPreferences(): UserPreferences {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return DEFAULTS;
    const parsed = JSON.parse(raw) as Partial<UserPreferences>;
    return {
      defaultCategory: parsed.defaultCategory ?? DEFAULTS.defaultCategory,
      defaultModel: parsed.defaultModel ?? DEFAULTS.defaultModel,
      compactTables: Boolean(parsed.compactTables),
    };
  } catch {
    return DEFAULTS;
  }
}

export function savePreferences(prefs: UserPreferences): void {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(prefs));
  } catch {
    // ignore storage quota errors
  }
}
