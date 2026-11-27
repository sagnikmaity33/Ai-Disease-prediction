import { useEffect, useState } from "react"
import { getHealth } from "./services/api"
import type { HealthResponse } from "./types/api"

export default function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    let active = true
    getHealth()
      .then((data) => {
        if (active) setHealth(data)
      })
      .catch((reason: unknown) => {
        if (active) setError(reason instanceof Error ? reason.message : "Backend unavailable")
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [])

  return (
    <main style={{ fontFamily: "system-ui", padding: "2rem", maxWidth: "900px", margin: "0 auto" }}>
      <h1>FedMed-AI</h1>
      <p>Federated disease prediction with agentic AI — experimental prototype, not diagnostic.</p>
      <section aria-live="polite">
        <h2>Backend health</h2>
        {loading && <p>Loading…</p>}
        {error && <p role="alert">Error: {error}</p>}
        {health && (
          <dl>
            <dt>Status</dt>
            <dd>{health.status}</dd>
            <dt>Application</dt>
            <dd>{health.app_name}</dd>
            <dt>Version</dt>
            <dd>{health.version}</dd>
            <dt>Database</dt>
            <dd>{health.database}</dd>
            <dt>Last checked</dt>
            <dd>{health.timestamp}</dd>
          </dl>
        )}
      </section>
    </main>
  )
}
