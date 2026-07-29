import { useState } from "react";

interface Props {
  onSubmit: (subject: string, body: string) => void;
  loading: boolean;
}

// Controlled form for the subject + body inputs. Keeps its own input
// state internally and only reports upward (via onSubmit) once the user
// actually submits, so the parent (App) does not re-render on every
// keystroke.
export default function EmailForm({ onSubmit, loading }: Props) {
  const [subject, setSubject] = useState("");
  const [body, setBody] = useState("");

  function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    onSubmit(subject, body);
  }

  return (
    <form
      onSubmit={handleSubmit}
      className="rounded-xl border border-gray-200 bg-white p-6 shadow-sm dark:border-gray-700 dark:bg-gray-800"
    >
      <div className="mb-4">
        <label
          htmlFor="subject"
          className="mb-1 block text-sm font-medium text-gray-700 dark:text-gray-300"
        >
          Subject
        </label>
        <input
          id="subject"
          type="text"
          value={subject}
          onChange={(e) => setSubject(e.target.value)}
          placeholder="e.g. Urgent: verify your account"
          className="w-full rounded-lg border border-gray-300 px-3 py-2 text-gray-900 focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-200 dark:border-gray-600 dark:bg-gray-900 dark:text-gray-100"
        />
      </div>

      <div className="mb-4">
        <label
          htmlFor="body"
          className="mb-1 block text-sm font-medium text-gray-700 dark:text-gray-300"
        >
          Email body
        </label>
        <textarea
          id="body"
          value={body}
          onChange={(e) => setBody(e.target.value)}
          required
          rows={10}
          placeholder="Paste the full email content here..."
          className="w-full resize-y rounded-lg border border-gray-300 px-3 py-2 text-gray-900 focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-200 dark:border-gray-600 dark:bg-gray-900 dark:text-gray-100"
        />
      </div>

      <button
        type="submit"
        disabled={loading || body.trim().length === 0}
        className="w-full rounded-lg bg-indigo-600 px-4 py-2.5 font-semibold text-white transition-colors hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-50"
      >
        {loading ? "Analyzing..." : "Predict"}
      </button>
    </form>
  );
}
