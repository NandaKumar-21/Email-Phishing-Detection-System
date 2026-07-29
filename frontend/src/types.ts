// Shared TypeScript types for the whole frontend. Kept in one file so
// the shape of a "prediction" is defined exactly once and every
// component/API call agrees on it.

export type PredictionClass = "ham" | "spam" | "phishing";

export interface PredictResponse {
  prediction: PredictionClass;
  confidence: number;
  probabilities: Record<PredictionClass, number>;
}

export interface HistoryItem {
  id: number;
  subject: string;
  email: string;
  prediction: PredictionClass;
  confidence: number;
  timestamp: string;
}
