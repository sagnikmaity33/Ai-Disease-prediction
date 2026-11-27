import { useCallback, useEffect, useState } from "react"

export function useAsync<T>(fn: () => Promise<T>, deps: unknown[] = [], immediate = true) {
  const [data, setData] = useState<T | null>(null)
  const [loading, setLoading] = useState(immediate)
  const [error, setError] = useState<unknown>(null)

  const run = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      const result = await fn()
      setData(result)
      return result
    } catch (e) {
      setError(e)
      setData(null)
      throw e
    } finally {
      setLoading(false)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps)

  useEffect(() => {
    if (immediate) {
      void run().catch(() => undefined)
    }
  }, [immediate, run])

  return { data, loading, error, reload: run, setData }
}
