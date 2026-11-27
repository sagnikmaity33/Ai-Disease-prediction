import type { Metrics } from "../types/api"

function fmt(v?: number | null): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—"
  return v.toFixed(4)
}

export function MetricCards({ metrics }: { metrics?: Metrics | null }) {
  const entries: [string, number | null | undefined][] = [
    ["Accuracy", metrics?.accuracy],
    ["Precision", metrics?.precision],
    ["Recall", metrics?.recall],
    ["F1", metrics?.f1],
    ["ROC-AUC", metrics?.roc_auc],
    ["PR-AUC", metrics?.pr_auc],
    ["Specificity", metrics?.specificity],
    ["Brier", metrics?.brier_score],
  ]
  return (
    <div className="metric-grid">
      {entries.map(([label, value]) => (
        <div key={label} className="metric-card">
          <div className="metric-label">{label}</div>
          <div className="metric-value">{fmt(value)}</div>
        </div>
      ))}
    </div>
  )
}
