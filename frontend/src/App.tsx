import { useEffect, useState } from "react";
import EmailForm from "./components/EmailForm";
import ResultCard from "./components/ResultCard";
import HistoryTable from "./components/HistoryTable";
import { fetchHistory, predictEmail } from "./api";
import type { HistoryItem, PredictResponse } from "./types";

function App() {
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Load prediction history once when the page first mounts, so a
  // returning user immediately sees past results instead of an empty
  // table until they submit something new.
  useEffect(() => {
    fetchHistory().catch(() => {
      // The backend may not be running yet on first load - fail
      // silently here, the table just shows "no predictions yet".
    }).then((data) => {
      if (data) setHistory(data);
    });
  }, []);

  async function handleSubmit(subject: string, body: string) {
    setLoading(true);
    setError(null);
    try {
      const prediction = await predictEmail(subject, body);
      setResult(prediction);
      const updatedHistory = await fetchHistory();
      setHistory(updatedHistory);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Something went wrong");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="min-h-screen bg-gray-50 dark:bg-gray-950">
      <header className="border-b border-gray-200 bg-white dark:border-gray-800 dark:bg-gray-900">
        <div className="mx-auto max-w-4xl px-4 py-5">
          <h1 className="text-xl font-bold text-gray-900 dark:text-gray-100">
            AI Email Spam &amp; Phishing Detection
          </h1>
          <p className="text-sm text-gray-500 dark:text-gray-400">
            Paste an email below to classify it as Ham, Spam, or Phishing.
          </p>
        </div>
      </header>

      <main className="mx-auto max-w-4xl space-y-6 px-4 py-8">
        <EmailForm onSubmit={handleSubmit} loading={loading} />

        {error && (
          <div className="rounded-lg border border-red-300 bg-red-50 px-4 py-3 text-sm text-red-800 dark:border-red-700 dark:bg-red-900/30 dark:text-red-300">
            {error}
          </div>
        )}

        {result && <ResultCard result={result} />}

        <section>
          <h2 className="mb-3 text-lg font-semibold text-gray-900 dark:text-gray-100">
            Prediction History
          </h2>
          <HistoryTable history={history} />
        </section>
      </main>
    </div>
  );
}

export default App;
