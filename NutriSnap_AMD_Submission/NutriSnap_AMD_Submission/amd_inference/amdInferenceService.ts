/**
 * NutriSnap AI — AMD ROCm Inference Service
 * ==========================================
 * Drop-in companion to geminiService.ts that routes food-image
 * analysis to the local AMD GPU FastAPI server instead of (or as
 * a fallback from) the Gemini Vision API.
 *
 * Usage
 * -----
 * 1.  Add VITE_AMD_API_URL=http://localhost:8000 to your .env file.
 * 2.  Import analyzeWithAMD and call it with a base64 image string.
 * 3.  The returned NutritionResult is compatible with the existing
 *     ResultScreen component.
 *
 * The amdHealthCheck() helper can be called at app startup to decide
 * whether the AMD path is available and set a context flag accordingly.
 */

// ── Types ────────────────────────────────────────────────────────────────────

export interface NutritionResult {
  foodName:      string;
  calories:      number;
  protein:       number;
  carbs:         number;
  fats:          number;
  confidence:    number;
  device:        string;   // e.g. "cuda:0" confirms AMD GPU usage
  latencyMs:     number;
  topPredictions: Array<{ label: string; confidence: number }>;
}

export interface HealthStatus {
  status:         string;   // "ok" | "error"
  device:         string;
  modelLoaded:    boolean;
  rocmAvailable:  boolean;
}

export interface BenchmarkResult {
  mean_ms:   number;
  std_ms:    number;
  p50_ms:    number;
  p95_ms:    number;
  p99_ms:    number;
  min_ms:    number;
  max_ms:    number;
  n_runs:    number;
  device:    string;
}

// ── Config ───────────────────────────────────────────────────────────────────

const AMD_API_URL: string =
  (import.meta as any).env?.VITE_AMD_API_URL ?? "http://localhost:8000";

const DEFAULT_PORTION_G = 150;
const DEFAULT_TOP_K     = 3;
const REQUEST_TIMEOUT   = 10_000; // 10 s

// ── Helpers ───────────────────────────────────────────────────────────────────

/**
 * Convert a File or Blob to a base64 data URI.
 */
export async function fileToBase64(file: File | Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload  = () => resolve(reader.result as string);
    reader.onerror = () => reject(new Error("FileReader failed"));
    reader.readAsDataURL(file);
  });
}

/**
 * Fetch wrapper with timeout support.
 */
async function fetchWithTimeout(
  url: string,
  options: RequestInit,
  timeoutMs = REQUEST_TIMEOUT
): Promise<Response> {
  const controller = new AbortController();
  const id = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(url, { ...options, signal: controller.signal });
    return res;
  } finally {
    clearTimeout(id);
  }
}

// ── Public API ────────────────────────────────────────────────────────────────

/**
 * Check whether the AMD inference server is reachable and healthy.
 * Call this at app startup to decide whether to enable the AMD path.
 */
export async function amdHealthCheck(): Promise<HealthStatus | null> {
  try {
    const res = await fetchWithTimeout(`${AMD_API_URL}/health`, { method: "GET" }, 3_000);
    if (!res.ok) return null;
    const data = await res.json();
    return {
      status:        data.status,
      device:        data.device,
      modelLoaded:   data.model_loaded,
      rocmAvailable: data.rocm_available,
    };
  } catch {
    return null;
  }
}

/**
 * Analyze a food image using the AMD ROCm GPU inference server.
 *
 * @param imageBase64 - base64-encoded image string or data URI (JPEG / PNG)
 * @param portionG    - assumed portion weight in grams (default 150 g)
 * @param topK        - number of top food predictions to return (default 3)
 * @returns           - NutritionResult compatible with ResultScreen
 */
export async function analyzeWithAMD(
  imageBase64: string,
  portionG: number = DEFAULT_PORTION_G,
  topK: number = DEFAULT_TOP_K
): Promise<NutritionResult> {
  const response = await fetchWithTimeout(
    `${AMD_API_URL}/analyze`,
    {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify({
        image_base64: imageBase64,
        portion_g:    portionG,
        top_k:        topK,
      }),
    }
  );

  if (!response.ok) {
    const err = await response.text().catch(() => response.statusText);
    throw new Error(`AMD inference server error (${response.status}): ${err}`);
  }

  const data = await response.json();

  return {
    foodName:       data.food_name,
    calories:       data.nutrition.calories,
    protein:        data.nutrition.protein,
    carbs:          data.nutrition.carbs,
    fats:           data.nutrition.fats,
    confidence:     data.confidence,
    device:         data.device,
    latencyMs:      data.inference_time_ms,
    topPredictions: data.top_predictions ?? [],
  };
}

/**
 * Analyze a food image from a File or Blob object.
 * Convenience wrapper around analyzeWithAMD.
 */
export async function analyzeFileWithAMD(
  file: File | Blob,
  portionG: number = DEFAULT_PORTION_G
): Promise<NutritionResult> {
  const base64 = await fileToBase64(file);
  return analyzeWithAMD(base64, portionG);
}

/**
 * Run the server-side GPU latency benchmark.
 * Useful for displaying AMD GPU stats in an admin/debug UI.
 */
export async function runAMDBenchmark(nRuns = 50): Promise<BenchmarkResult> {
  const res = await fetchWithTimeout(
    `${AMD_API_URL}/benchmark?n_runs=${nRuns}`,
    { method: "GET" }
  );
  if (!res.ok) throw new Error(`Benchmark failed: ${res.status}`);
  return res.json();
}

/**
 * Hybrid analyzer: tries AMD GPU first; falls back to the provided
 * fallbackFn (e.g. analyzeWithGemini) if AMD is unavailable or throws.
 */
export async function analyzeHybrid(
  imageBase64: string,
  fallbackFn: (img: string) => Promise<NutritionResult>,
  portionG = DEFAULT_PORTION_G
): Promise<NutritionResult & { source: "amd" | "gemini" }> {
  try {
    const result = await analyzeWithAMD(imageBase64, portionG);
    return { ...result, source: "amd" };
  } catch (amdErr) {
    console.warn("[NutriSnap] AMD inference unavailable, falling back to Gemini:", amdErr);
    const result = await fallbackFn(imageBase64);
    return { ...result, source: "gemini" };
  }
}
