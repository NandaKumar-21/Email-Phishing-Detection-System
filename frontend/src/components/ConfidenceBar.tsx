interface Props {
  label: string;
  value: number; // 0 to 1
  colorClass: string;
}

// A single labeled progress bar. Reused once per class (ham/spam/
// phishing) inside ResultCard, and once for the overall confidence -
// kept generic (label/value/color as props) instead of writing three
// near-identical bars by hand.
export default function ConfidenceBar({ label, value, colorClass }: Props) {
  const percent = Math.round(value * 100);

  return (
    <div className="w-full">
      <div className="mb-1 flex justify-between text-sm text-gray-600 dark:text-gray-300">
        <span className="capitalize">{label}</span>
        <span>{percent}%</span>
      </div>
      <div className="h-2.5 w-full rounded-full bg-gray-200 dark:bg-gray-700">
        <div
          className={`h-2.5 rounded-full ${colorClass} transition-all duration-500`}
          style={{ width: `${percent}%` }}
        />
      </div>
    </div>
  );
}
