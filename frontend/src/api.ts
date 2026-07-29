// api.ts - the only file that knows the backend's URL and endpoint
// shapes. Every component calls these functions instead of calling
// fetch() directly, so if the backend URL or response shape ever
// changes, there is exactly one file to update.

import type { HistoryItem, PredictResponse } from "./types";

const API_BASE = "http://localhost:8000";

export async function predictEmail(
  subject: string,
  body: string,
): Promise<PredictResponse> {
  const response = await fetch(`${API_BASE}/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ subject, body }),
  });

  if (!response.ok) {
    const errorBody = await response.json().catch(() => null);
    throw new Error(errorBody?.detail ?? `Request failed with status ${response.status}`);
  }

  return response.json();
}

export async function fetchHistory(limit = 20): Promise<HistoryItem[]> {
  const response = await fetch(`${API_BASE}/history?limit=${limit}`);

  if (!response.ok) {
    throw new Error(`Request failed with status ${response.status}`);
  }

  return response.json();
}
