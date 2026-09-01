import type {
  AnalysisHistoryItem,
  AnalysisResponse,
  FeedbackPayload,
  HealthResponse,
  ModelInfoResponse,
  VersionResponse
} from "../types/api";

const rawBaseUrl = import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8000/api";
const apiBaseUrl = rawBaseUrl.replace(/\/$/, "");
const originBaseUrl = apiBaseUrl.replace(/\/api$/, "");

async function expectJson<T>(response: Response): Promise<T> {
  if (!response.ok) {
    const payload = await response.json().catch(() => ({ detail: "Request failed." }));
    throw new Error(payload.detail ?? "Request failed.");
  }
  return response.json() as Promise<T>;
}

export function resolveAssetUrl(path: string | null | undefined): string | null {
  if (!path) {
    return null;
  }
  if (path.startsWith("http://") || path.startsWith("https://")) {
    return path;
  }
  return `${originBaseUrl}${path}`;
}

export async function getHealth(): Promise<HealthResponse> {
  const response = await fetch(`${apiBaseUrl}/health`);
  return expectJson<HealthResponse>(response);
}

export async function getVersion(): Promise<VersionResponse> {
  const response = await fetch(`${apiBaseUrl}/version`);
  return expectJson<VersionResponse>(response);
}

export async function getModelInfo(): Promise<ModelInfoResponse> {
  const response = await fetch(`${apiBaseUrl}/model-info`);
  return expectJson<ModelInfoResponse>(response);
}

export async function getHistory(): Promise<AnalysisHistoryItem[]> {
  const response = await fetch(`${apiBaseUrl}/history`);
  return expectJson<AnalysisHistoryItem[]>(response);
}

export async function analyzeImage(file: File): Promise<AnalysisResponse> {
  const formData = new FormData();
  formData.append("file", file);
  const response = await fetch(`${apiBaseUrl}/analyze`, {
    method: "POST",
    body: formData
  });
  return expectJson<AnalysisResponse>(response);
}

export async function submitFeedback(payload: FeedbackPayload): Promise<void> {
  const response = await fetch(`${apiBaseUrl}/feedback`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json"
    },
    body: JSON.stringify(payload)
  });
  await expectJson(response);
}

