import { useState } from "react"
import { Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts"
import { AsyncState } from "../components/AsyncState"
import { MetricCards } from "../components/MetricCards"
import { useAsync } from "../hooks/useAsync"
import { getExperimentMetrics, listExperiments } from "../services/api"
import type { ExperimentMetrics } from "../types/api"

export function ExperimentsView() {
  const experiments = useAsync(listExperiments, [])
  const [selected, setSelected] = useState<string | null>(null)
  const [metrics, setMetrics] = useState<ExperimentMetrics | null>(null)
  const [mLoading, setMLoading] = useState(false)
  const [mError, setMError] = useState<unknown>(null)

  async function loadMetrics(id: string) {
    setSelected(id)
    setMLoading(true)
    setMError(null)
    setMetrics(null)
    try {
      setMetrics(await getExperimentMetrics(id))
    } catch (e) {
      setMError(e)
    } finally {
      setMLoading(false)
    }
  }

  const roundData = (metrics?.round_history ?? []).map((r) => ({
    round: r.round_number,
    loss: r.global_loss ?? null,
    accuracy: r.global_metrics?.accuracy ?? null,
    f1: r.global_metrics?.f1 ?? null,
  }))

  const clientData = (metrics?.client_metrics ?? []).map((c) => ({
    client: c.client_id,
    accuracy: c.metrics.accuracy ?? 0,
    f1: c.metrics.f1 ?? 0,
    recall: c.metrics.recall ?? 0,
  }))

  return (
    <div className="view">
      <h2>Experiments</h2>
      <AsyncState loading={experiments.loading} error={experiments.error} empty={(experiments.data?.length ?? 0) === 0} emptyMessage="No experiments found. Run training via API when available.">
        <table className="table">
          <thead><tr><th>Name</th><th>Status</th><th>Strategy</th><th>Dataset</th><th>Created</th><th></th></tr></thead>
          <tbody>
            {experiments.data?.map((e) => (
              <tr key={e.id} className={selected === e.id ? "selected" : ""}>
                <td>{e.name}</td>
                <td><span className={`badge badge-${e.status}`}>{e.status}</span></td>
                <td>{e.partition_strategy}</td>
                <td className="mono">{e.dataset_id.slice(0, 8)}</td>
                <td>{new Date(e.created_at).toLocaleString()}</td>
                <td><button className="btn" onClick={() => void loadMetrics(e.id)}>Metrics</button></td>
              </tr>
            ))}
          </tbody>
        </table>
      </AsyncState>

      {selected && (
        <section className="panel">
          <h3>Experiment metrics: {selected}</h3>
          <AsyncState loading={mLoading} error={mError} empty={!metrics} emptyMessage="No metrics available.">
            {metrics && (
              <>
                <h4>Global metrics</h4>
                <MetricCards metrics={metrics.global_metrics} />

                {roundData.length > 0 && (
                  <>
                    <h4>Round history</h4>
                    <div className="chart-wrap">
                      <ResponsiveContainer width="100%" height={280}>
                        <LineChart data={roundData}>
                          <CartesianGrid strokeDasharray="3 3" />
                          <XAxis dataKey="round" />
                          <YAxis />
                          <Tooltip />
                          <Legend />
                          <Line type="monotone" dataKey="accuracy" stroke="#2563eb" name="Accuracy" />
                          <Line type="monotone" dataKey="f1" stroke="#16a34a" name="F1" />
                          <Line type="monotone" dataKey="loss" stroke="#dc2626" name="Loss" />
                        </LineChart>
                      </ResponsiveContainer>
                    </div>
                  </>
                )}

                {clientData.length > 0 && (
                  <>
                    <h4>Client metrics</h4>
                    <div className="chart-wrap">
                      <ResponsiveContainer width="100%" height={280}>
                        <BarChart data={clientData}>
                          <CartesianGrid strokeDasharray="3 3" />
                          <XAxis dataKey="client" />
                          <YAxis />
                          <Tooltip />
                          <Legend />
                          <Bar dataKey="accuracy" fill="#2563eb" name="Accuracy" />
                          <Bar dataKey="f1" fill="#16a34a" name="F1" />
                          <Bar dataKey="recall" fill="#f59e0b" name="Recall" />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </>
                )}

                {metrics.comparisons.length > 0 && (
                  <>
                    <h4>Model comparisons</h4>
                    <table className="table compact">
                      <thead><tr><th>Role</th><th>Population</th><th>Accuracy</th><th>F1</th><th>ROC-AUC</th></tr></thead>
                      <tbody>
                        {metrics.comparisons.map((c) => (
                          <tr key={c.id}>
                            <td>{c.role}</td><td>{c.population}</td>
                            <td>{c.metrics.accuracy?.toFixed(4) ?? "—"}</td>
                            <td>{c.metrics.f1?.toFixed(4) ?? "—"}</td>
                            <td>{c.metrics.roc_auc?.toFixed(4) ?? "—"}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </>
                )}
              </>
            )}
          </AsyncState>
        </section>
      )}
    </div>
  )
}
