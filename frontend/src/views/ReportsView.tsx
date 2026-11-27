import { useState } from "react"
import { AsyncState } from "../components/AsyncState"
import { JsonBlock } from "../components/JsonBlock"
import { useAsync } from "../hooks/useAsync"
import { getReport, listReports } from "../services/api"
import type { ReportRecord } from "../types/api"

export function ReportsView() {
  const reports = useAsync(listReports, [])
  const [selected, setSelected] = useState<ReportRecord | null>(null)
  const [detailLoading, setDetailLoading] = useState(false)
  const [detailError, setDetailError] = useState<unknown>(null)

  async function open(id: string) {
    setDetailLoading(true)
    setDetailError(null)
    try {
      setSelected(await getReport(id))
    } catch (e) {
      setDetailError(e)
    } finally {
      setDetailLoading(false)
    }
  }

  return (
    <div className="view">
      <h2>Reports</h2>
      <AsyncState loading={reports.loading} error={reports.error} empty={(reports.data?.length ?? 0) === 0} emptyMessage="No reports available. Agent/reviewer reports appear here when generated.">
        <table className="table">
          <thead><tr><th>ID</th><th>Type</th><th>Experiment</th><th>Created</th><th></th></tr></thead>
          <tbody>
            {reports.data?.map((r) => (
              <tr key={r.id}>
                <td className="mono">{r.id.slice(0, 8)}</td>
                <td><span className="badge">{r.report_type}</span></td>
                <td className="mono">{r.experiment_id.slice(0, 8)}</td>
                <td>{new Date(r.created_at).toLocaleString()}</td>
                <td><button className="btn" onClick={() => void open(r.id)}>View</button></td>
              </tr>
            ))}
          </tbody>
        </table>
      </AsyncState>

      {(detailLoading || detailError || selected) && (
        <section className="panel">
          <h3>Report detail</h3>
          <AsyncState loading={detailLoading} error={detailError} empty={!selected} emptyMessage="Select a report.">
            {selected && (
              <>
                <dl className="kv">
                  <dt>ID</dt><dd className="mono">{selected.id}</dd>
                  <dt>Type</dt><dd>{selected.report_type}</dd>
                  <dt>Experiment</dt><dd className="mono">{selected.experiment_id}</dd>
                  <dt>Created</dt><dd>{new Date(selected.created_at).toLocaleString()}</dd>
                </dl>
                <JsonBlock value={selected.content} />
              </>
            )}
          </AsyncState>
        </section>
      )}
    </div>
  )
}
