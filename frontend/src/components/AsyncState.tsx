import { getErrorMessage, isNotFound, isUnavailable } from "../services/api"

interface Props {
  loading: boolean
  error: unknown
  empty?: boolean
  emptyMessage?: string
  children: React.ReactNode
}

export function AsyncState({ loading, error, empty, emptyMessage = "No data available.", children }: Props) {
  if (loading) return <div className="state state-loading" role="status">Loading…</div>
  if (error) {
    const msg = getErrorMessage(error)
    const tone = isUnavailable(error) ? "unavailable" : isNotFound(error) ? "notfound" : "error"
    const label = tone === "unavailable" ? "API unavailable" : tone === "notfound" ? "Not implemented" : "Error"
    return (
      <div className={`state state-${tone}`} role="alert">
        <strong>{label}:</strong> {msg}
      </div>
    )
  }
  if (empty) return <div className="state state-empty">{emptyMessage}</div>
  return <>{children}</>
}
