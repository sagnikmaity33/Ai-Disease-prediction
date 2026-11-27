import { AsyncState } from "../components/AsyncState"
import { useAsync } from "../hooks/useAsync"
import { listTrainingRuns } from "../services/api"

export function TrainingView() {
  const runs = useAsync(listTrainingRuns, [])

  return (
    <div className="view">
      <h2>Training</h2>
      <p className="muted">Training is started via API. This view shows live status from <code>/api/v1/training</code>.</p>
      <AsyncState loading={runs.loading} error={runs.error} empty={(runs.data?.length ?? 0) === 0} emptyMessage="No training runs reported by backend.">
        <table className="table">
          <thead><tr><th>Training ID</th><th>Status</th><th>Progress</th><th>Round</th><th>Message</th><th>Updated</th></tr></thead>
          <tbody>
            {runs.data?.map((r) => (
              <tr key={r.training_id}>
                <td className="mono">{r.training_id}</td>
                <td><span className={`badge badge-${r.status}`}>{r.status}</span></td>
                <td>
                  <div className="progress"><div className="progress-bar" style={{ width: `${Math.round(r.progress * 100)}%` }} /></div>
                  <span className="muted">{Math.round(r.progress * 100)}%</span>
                </td>
                <td>{r.current_round}/{r.total_rounds}</td>
                <td>{r.message}</td>
                <td>{new Date(r.updated_at).toLocaleString()}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </AsyncState>
    </div>
  )
}
