import { useState } from "react"
import { AsyncState } from "../components/AsyncState"
import { JsonBlock } from "../components/JsonBlock"
import { useAsync } from "../hooks/useAsync"
import { createPrediction, listPredictions } from "../services/api"
import type { PredictionResponse } from "../types/api"

const DEFAULT_FEATURES = `{
  "age": 55,
  "bmi": 28.4,
  "glucose": 120,
  "blood_pressure": 80
}`

export function PredictionsView() {
  const history = useAsync(listPredictions, [])
  const [featuresText, setFeaturesText] = useState(DEFAULT_FEATURES)
  const [modelVersion, setModelVersion] = useState("")
  const [includeAgent, setIncludeAgent] = useState(false)
  const [submitting, setSubmitting] = useState(false)
  const [submitError, setSubmitError] = useState<unknown>(null)
  const [result, setResult] = useState<PredictionResponse | null>(null)

  async function submit(e: React.FormEvent) {
    e.preventDefault()
    setSubmitError(null)
    setResult(null)
    let features: Record<string, number>
    try {
      const parsed = JSON.parse(featuresText) as unknown
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) throw new Error("Features must be a JSON object")
      features = Object.fromEntries(Object.entries(parsed as Record<string, unknown>).map(([k, v]) => {
        const n = Number(v)
        if (!Number.isFinite(n)) throw new Error(`Feature '${k}' must be numeric`)
        return [k, n]
      }))
      if (Object.keys(features).length === 0) throw new Error("At least one feature is required")
    } catch (err) {
      setSubmitError(err)
      return
    }
    setSubmitting(true)
    try {
      const res = await createPrediction({
        features,
        model_version: modelVersion.trim() || null,
        include_agent_report: includeAgent,
      })
      setResult(res)
      void history.reload().catch(() => undefined)
    } catch (err) {
      setSubmitError(err)
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div className="view">
      <h2>Predictions</h2>
      <p className="muted">Experimental output only. Not diagnostic. Human review required for any decision support.</p>

      <div className="grid-2">
        <section className="panel">
          <h3>Request prediction</h3>
          <form onSubmit={(e) => void submit(e)} className="form">
            <label>Features (JSON object, numeric values)
              <textarea value={featuresText} onChange={(e) => setFeaturesText(e.target.value)} rows={10} className="input mono" />
            </label>
            <label>Model version (optional)
              <input value={modelVersion} onChange={(e) => setModelVersion(e.target.value)} className="input" placeholder="latest/default if empty" />
            </label>
            <label className="check"><input type="checkbox" checked={includeAgent} onChange={(e) => setIncludeAgent(e.target.checked)} /> Include agent report</label>
            <button className="btn primary" type="submit" disabled={submitting}>{submitting ? "Submitting…" : "Predict"}</button>
          </form>
          <AsyncState loading={false} error={submitError} empty={false}>{null}</AsyncState>
          {result && (
            <div className="result">
              <h4>Result</h4>
              <dl className="kv">
                <dt>Prediction ID</dt><dd className="mono">{result.prediction_id}</dd>
                <dt>Model version</dt><dd>{result.model_version}</dd>
                <dt>Risk probability</dt><dd>{(result.risk_probability * 100).toFixed(2)}%</dd>
                <dt>Predicted</dt><dd>{result.predicted_label} ({result.predicted_class})</dd>
                <dt>Experimental</dt><dd>{String(result.experimental)}</dd>
              </dl>
              {result.limitations.length > 0 && <><h5>Limitations</h5><ul>{result.limitations.map((l, i) => <li key={i}>{l}</li>)}</ul></>}
              {result.explanation && <><h5>Explanation ({result.explanation.method})</h5><JsonBlock value={result.explanation.contributions.slice(0, 10)} /></>}
              {result.decision_support_report && <><h5>Decision support report</h5><JsonBlock value={result.decision_support_report} /></>}
            </div>
          )}
        </section>

        <section className="panel">
          <h3>Prediction history</h3>
          <AsyncState loading={history.loading} error={history.error} empty={(history.data?.length ?? 0) === 0} emptyMessage="No predictions recorded.">
            <table className="table compact">
              <thead><tr><th>ID</th><th>Model</th><th>Risk</th><th>Class</th><th>Created</th></tr></thead>
              <tbody>
                {history.data?.map((p) => (
                  <tr key={p.id}>
                    <td className="mono">{p.id.slice(0, 8)}</td>
                    <td>{p.model_version}</td>
                    <td>{(p.risk_probability * 100).toFixed(1)}%</td>
                    <td>{p.predicted_class}</td>
                    <td>{new Date(p.created_at).toLocaleString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </AsyncState>
        </section>
      </div>
    </div>
  )
}
