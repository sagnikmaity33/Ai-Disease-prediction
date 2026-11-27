import { useState } from "react"
import { AsyncState } from "../components/AsyncState"
import { JsonBlock } from "../components/JsonBlock"
import { useAsync } from "../hooks/useAsync"
import { getDatasetPartitions, getDatasetQuality, listDatasets } from "../services/api"
import type { DataQualityReport, PartitionMetadata } from "../types/api"

export function DatasetsView() {
  const datasets = useAsync(listDatasets, [])
  const [selected, setSelected] = useState<string | null>(null)
  const [quality, setQuality] = useState<DataQualityReport | null>(null)
  const [partitions, setPartitions] = useState<PartitionMetadata | null>(null)
  const [detailLoading, setDetailLoading] = useState(false)
  const [detailError, setDetailError] = useState<unknown>(null)

  async function loadDetails(id: string) {
    setSelected(id)
    setDetailLoading(true)
    setDetailError(null)
    setQuality(null)
    setPartitions(null)
    try {
      const [q, p] = await Promise.allSettled([getDatasetQuality(id), getDatasetPartitions(id)])
      if (q.status === "fulfilled") setQuality(q.value)
      if (p.status === "fulfilled") setPartitions(p.value)
      if (q.status === "rejected" && p.status === "rejected") setDetailError(q.reason)
      else if (q.status === "rejected") setDetailError(q.reason)
      else if (p.status === "rejected") setDetailError(p.reason)
    } finally {
      setDetailLoading(false)
    }
  }

  return (
    <div className="view">
      <h2>Datasets</h2>
      <AsyncState loading={datasets.loading} error={datasets.error} empty={(datasets.data?.length ?? 0) === 0} emptyMessage="No datasets registered. Register via API when backend endpoints are available.">
        <table className="table">
          <thead><tr><th>Name</th><th>Status</th><th>Rows</th><th>Features</th><th>Target</th><th>Created</th><th></th></tr></thead>
          <tbody>
            {datasets.data?.map((d) => (
              <tr key={d.id} className={selected === d.id ? "selected" : ""}>
                <td>{d.name}</td>
                <td><span className={`badge badge-${d.status}`}>{d.status}</span></td>
                <td>{d.row_count}</td>
                <td>{d.feature_count}</td>
                <td>{d.target_column}</td>
                <td>{new Date(d.created_at).toLocaleString()}</td>
                <td><button className="btn" onClick={() => void loadDetails(d.id)}>Inspect</button></td>
              </tr>
            ))}
          </tbody>
        </table>
      </AsyncState>

      {selected && (
        <section className="panel">
          <h3>Dataset details: {selected}</h3>
          <AsyncState loading={detailLoading} error={detailError} empty={!quality && !partitions} emptyMessage="No quality or partition details returned.">
            <div className="grid-2">
              <div>
                <h4>Quality report</h4>
                {quality ? (
                  <>
                    <dl className="kv">
                      <dt>Schema valid</dt><dd>{String(quality.schema_valid)}</dd>
                      <dt>Rows</dt><dd>{quality.row_count}</dd>
                      <dt>Missing</dt><dd>{quality.missing_values_total}</dd>
                      <dt>Invalid</dt><dd>{quality.invalid_values_total}</dd>
                      <dt>Duplicates</dt><dd>{quality.duplicates}</dd>
                    </dl>
                    {quality.findings.length > 0 ? <JsonBlock value={quality.findings} /> : <p className="muted">No findings.</p>}
                  </>
                ) : <p className="muted">Quality endpoint unavailable or not implemented.</p>}
              </div>
              <div>
                <h4>Partitions</h4>
                {partitions ? (
                  <>
                    <dl className="kv">
                      <dt>Strategy</dt><dd>{partitions.strategy}</dd>
                      <dt>Seed</dt><dd>{partitions.seed}</dd>
                      <dt>Held-out</dt><dd>{partitions.held_out_samples}</dd>
                    </dl>
                    <table className="table compact">
                      <thead><tr><th>Client</th><th>Samples</th><th>Classes</th></tr></thead>
                      <tbody>
                        {partitions.clients.map((c) => (
                          <tr key={c.client_id}><td>{c.name}</td><td>{c.samples}</td><td>{JSON.stringify(c.class_distribution)}</td></tr>
                        ))}
                      </tbody>
                    </table>
                  </>
                ) : <p className="muted">Partition endpoint unavailable or not implemented.</p>}
              </div>
            </div>
          </AsyncState>
        </section>
      )}
    </div>
  )
}
