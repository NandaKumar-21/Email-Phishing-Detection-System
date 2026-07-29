import type { PredictResponse, PredictionClass } from "../types";
import PredictionBadge from "./PredictionBadge";
import ConfidenceBar from "./ConfidenceBar";

const BAR_COLORS: Record<PredictionClass, string> = {
  ham: "bg-green-500",
  spam: "bg-amber-500",
  phishing: "bg-red-500",
};

interface Props {
  result: PredictResponse;
}

// Shows the outcome of one prediction: the badge, the overall
// confidence, and a bar per class so the user can see how close the
// model was to a different verdict (e.g. 55% spam vs 45% phishing is a
// very different situation than 99% spam).
export default function ResultCard({ result }: Props) {
  const classOrder: PredictionClass[] = ["phishing", "spam", "ham"];

  return (
    <div className="rounded-xl border border-gray-200 bg-white p-6 shadow-sm dark:border-gray-700 dark:bg-gray-800">
      <div className="mb-4 flex items-center justify-between">
        <h2 className="text-lg font-semibold text-gray-900 dark:text-gray-100">
          Prediction Result
        </h2>
        <PredictionBadge prediction={result.prediction} />
      </div>

      <ConfidenceBar
        label="Confidence"
        value={result.confidence}
        colorClass={BAR_COLORS[result.prediction]}
      />

      <div className="mt-5 space-y-3">
        <h3 className="text-sm font-medium text-gray-500 dark:text-gray-400">
          Class probabilities
        </h3>
        {classOrder.map((cls) => (
          <ConfidenceBar
            key={cls}
            label={cls}
            value={result.probabilities[cls] ?? 0}
            colorClass={BAR_COLORS[cls]}
          />
        ))}
      </div>
    </div>
  );
}
