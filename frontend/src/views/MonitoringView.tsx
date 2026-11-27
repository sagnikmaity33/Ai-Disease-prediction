import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts"
import { AsyncState } from "../components/AsyncState"
import { JsonBlock } from "../components/JsonBlock"
import { useAsync } from "../hooks/useAsync"
import { getMonitoringReport } from "../services/api"

export function MonitoringView() {
  const report = useAsync(getMonitoringReport, [])

  const driftData = (report.data?.drift ?? []).map((d) => ({ feature: d.feature, psi: d.psi, threshold: d.threshold }))

  return (
    <div className="view">
      <h2>Monitoring</h2>
      <p className="muted">Drift and performance signals are observational. No automatic retraining or model promotion.</p>
      <AsyncState loading={report.loading} error={report.error} empty={!report.data} emptyMessage="No monitoring report available.">
        {report.data && (
          <>
            <section className="panel">
              <h3>Summary</h3>
              <dl className="kv">
                <dt>Generated</dt><dd>{new Date(report.data.generated_at).toLocaleString()}</dd>
                <dt>Experiments</dt><dd>{report.data.experiment_ids.length}</dd>
                <dt>Drift signals</dt><dd>{report.data.drift.length}</dd>
                <dt>Recommendations</dt><dd>{report.data.recommendations.length}</dd>
              </dl>
              {report.data.limitations.length > 0 && <><h4>Limitations</h4><ul>{report.data.limitations.map((l, i) => <li key={i}>{l}</li>)}</ul></>}
            </section>

            {driftData.length > 0 && (
              <section className="panel">
                <h3>Drift (PSI)</h3>
                <div className="chart-wrap">
                  <ResponsiveContainer width="100%" height={280}>
                    <BarChart data={driftData}>
                      <CartesianGrid strokeDasharray="3 3" />
                      <XAxis dataKey="feature" />
                      <YAxis />
                      <Tooltip />
                      <Legend />
                      <Bar dataKey="psi" fill="#dc2626" name="PSI" />
                      <Bar dataKey="threshold" fill="#94a3b8" name="Threshold" />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                <table className="table compact">
                  <thead><tr><th>Feature</th><th>PSI</th><th>Threshold</th><th>Drifted</th><th>Window</th></tr></thead>
                  <tbody>
                    {report.data.drift.map((d) => (
                      <tr key={d.feature}>
                        <td>{d.feature}</td><td>{d.psi.toFixed(4)}</td><td>{d.threshold.toFixed(4)}</td>
                        <td><span className={`badge ${d.drifted ? "badge-failed" : "badge-completed"}`}>{d.drifted ? "yes" : "no"}</span></td>
                        <td>{d.reference_window} → {d.current_window}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </section>
            )}

            <section className="panel">
              <h3>Recommendations</h3>
              {report.data.recommendations.length === 0 ? <p className="muted">No recommendations.</p> : <JsonBlock value={report.data.recommendations} />}
            </section>

            <section className="panel">
              <h3>Performance history</h3>
              {report.data.performance_history.length === 0 ? <p className="muted">No performance history.</p> : <JsonBlock value={report.data.performance_history} />}
            </section>
          </>
        )}
      </AsyncState>
    </div>
  )
}
