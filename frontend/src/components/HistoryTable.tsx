import type { HistoryItem } from "../types";
import PredictionBadge from "./PredictionBadge";

interface Props {
  history: HistoryItem[];
}

// Renders past predictions as a table. Purely presentational - it takes
// the list it's given and displays it, all fetching/state lives in App.
export default function HistoryTable({ history }: Props) {
  if (history.length === 0) {
    return (
      <p className="text-sm text-gray-500 dark:text-gray-400">
        No predictions yet. Submit an email above to see it appear here.
      </p>
    );
  }

  return (
    <div className="overflow-x-auto rounded-xl border border-gray-200 dark:border-gray-700">
      <table className="min-w-full divide-y divide-gray-200 text-sm dark:divide-gray-700">
        <thead className="bg-gray-50 dark:bg-gray-800">
          <tr>
            <th className="px-4 py-2 text-left font-medium text-gray-500 dark:text-gray-400">
              Subject
            </th>
            <th className="px-4 py-2 text-left font-medium text-gray-500 dark:text-gray-400">
              Prediction
            </th>
            <th className="px-4 py-2 text-left font-medium text-gray-500 dark:text-gray-400">
              Confidence
            </th>
            <th className="px-4 py-2 text-left font-medium text-gray-500 dark:text-gray-400">
              Time
            </th>
          </tr>
        </thead>
        <tbody className="divide-y divide-gray-200 bg-white dark:divide-gray-700 dark:bg-gray-900">
          {history.map((item) => (
            <tr key={item.id}>
              <td className="max-w-xs truncate px-4 py-2 text-gray-900 dark:text-gray-100">
                {item.subject || <span className="text-gray-400">(no subject)</span>}
              </td>
              <td className="px-4 py-2">
                <PredictionBadge prediction={item.prediction} />
              </td>
              <td className="px-4 py-2 text-gray-700 dark:text-gray-300">
                {Math.round(item.confidence * 100)}%
              </td>
              <td className="px-4 py-2 text-gray-500 dark:text-gray-400">
                {new Date(item.timestamp).toLocaleString()}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
