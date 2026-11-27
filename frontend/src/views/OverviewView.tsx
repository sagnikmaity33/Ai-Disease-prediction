import { AsyncState } from "../components/AsyncState"
import { useAsync } from "../hooks/useAsync"
import { getHealth, listDatasets, listExperiments, listReports, listTrainingRuns } from "../services/api"

export function OverviewView() {
  const health = useAsync(getHealth, [])
  const datasets = useAsync(listDatasets, [])
  const experiments = useAsync(listExperiments, [])
  const training = useAsync(listTrainingRuns, [])
  const reports = useAsync(listReports, [])

  return (
    <div className="view">
      <h2>Overview</h2>
      <p className="muted">Experimental prototype. Not diagnostic. Dashboard reads live data from <code>/api/v1</code>.</p>

      <section className="panel">
        <h3>Backend health</h3>
        <AsyncState loading={health.loading} error={health.error} empty={!health.data} emptyMessage="No health response.">
          {health.data && (
            <dl className="kv">
              <dt>Status</dt><dd>{health.data.status}</dd>
              <dt>App</dt><dd>{health.data.app_name} v{health.data.version}</dd>
              <dt>Database</dt><dd>{health.data.database}</dd>
              <dt>Timestamp</dt><dd>{health.data.timestamp}</dd>
            </dl>
          )}
        </AsyncState>
      </section>

      <div className="grid-2">
        <section className="panel">
          <h3>Datasets</h3>
          <AsyncState loading={datasets.loading} error={datasets.error} empty={(datasets.data?.length ?? 0) === 0} emptyMessage="No datasets registered.">
            <div className="stat">{datasets.data?.length ?? 0}</div>
            <div className="muted">registered datasets</div>
          </AsyncState>
        </section>
        <section className="panel">
          <h3>Experiments</h3>
          <AsyncState loading={experiments.loading} error={experiments.error} empty={(experiments.data?.length ?? 0) === 0} emptyMessage="No experiments.">
            <div className="stat">{experiments.data?.length ?? 0}</div>
            <div className="muted">experiments</div>
          </AsyncState>
        </section>
        <section className="panel">
          <h3>Training runs</h3>
          <AsyncState loading={training.loading} error={training.error} empty={(training.data?.length ?? 0) === 0} emptyMessage="No training runs.">
            <div className="stat">{training.data?.length ?? 0}</div>
            <div className="muted">training records</div>
          </AsyncState>
        </section>
        <section className="panel">
          <h3>Reports</h3>
          <AsyncState loading={reports.loading} error={reports.error} empty={(reports.data?.length ?? 0) === 0} emptyMessage="No reports.">
            <div className="stat">{reports.data?.length ?? 0}</div>
            <div className="muted">generated reports</div>
          </AsyncState>
        </section>
      </div>
    </div>
  )
}
