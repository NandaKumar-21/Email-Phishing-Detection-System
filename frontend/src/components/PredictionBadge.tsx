import type { PredictionClass } from "../types";

// Maps each class to a distinct color so the result is recognizable at
// a glance, without reading the text - green reads as safe, amber as
// caution, red as danger, matching common security-tool conventions.
const STYLES: Record<PredictionClass, string> = {
  ham: "bg-green-100 text-green-800 border-green-300 dark:bg-green-900/40 dark:text-green-300 dark:border-green-700",
  spam: "bg-amber-100 text-amber-800 border-amber-300 dark:bg-amber-900/40 dark:text-amber-300 dark:border-amber-700",
  phishing: "bg-red-100 text-red-800 border-red-300 dark:bg-red-900/40 dark:text-red-300 dark:border-red-700",
};

const LABELS: Record<PredictionClass, string> = {
  ham: "Legitimate (Ham)",
  spam: "Spam",
  phishing: "Phishing",
};

interface Props {
  prediction: PredictionClass;
}

export default function PredictionBadge({ prediction }: Props) {
  return (
    <span
      className={`inline-flex items-center rounded-full border px-4 py-1.5 text-sm font-semibold ${STYLES[prediction]}`}
    >
      {LABELS[prediction]}
    </span>
  );
}
