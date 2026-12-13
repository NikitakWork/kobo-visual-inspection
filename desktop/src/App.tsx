import { useCallback, useEffect, useState } from 'react'
import { Layout } from './components/Layout'
import {
  HealthResponse,
  InspectionRecord,
  ModelInfoResponse,
  koboHealth,
  koboModelInfo,
} from './services/api'

const HEALTH_POLL_MS = 15000

export default function App(): JSX.Element {
  const [view, setView] = useState<string>('inspect')
  const [history, setHistory] = useState<InspectionRecord[]>([])
  const [selectedImagePath, setSelectedImagePath] = useState<string | null>(null)
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [modelInfo, setModelInfo] = useState<ModelInfoResponse | null>(null)
  const [healthError, setHealthError] = useState<string | null>(null)

  const refreshHealth = useCallback(async (signal?: AbortSignal) => {
    try {
      const h = await koboHealth(signal)
      if (!signal?.aborted) {
        setHealth(h)
        setHealthError(null)
        if (h.model_loaded) {
          try {
            const info = await koboModelInfo(signal)
            if (!signal?.aborted) {
              setModelInfo(info)
            }
          } catch {
            // Keep previous modelInfo if transient error occurs
          }
        }
      }
    } catch (err) {
      if (signal?.aborted) return
      setHealth(null)
      setModelInfo(null)
      setHealthError(err instanceof Error ? err.message : String(err))
    }
  }, [])

  useEffect(() => {
    const controller = new AbortController()
    void refreshHealth(controller.signal)
    const timer = window.setInterval(() => {
      void refreshHealth(controller.signal)
    }, HEALTH_POLL_MS)
    return () => {
      controller.abort()
      window.clearInterval(timer)
    }
  }, [refreshHealth])

  const handleInspectionComplete = useCallback((record: InspectionRecord) => {
    setHistory((prev) => [...prev.slice(-49), record])
  }, [])

  const handleSelectFileForInspect = useCallback((filePath: string) => {
    setSelectedImagePath(filePath)
    setView('inspect')
  }, [])

  const handleConsumeInitialFile = useCallback(() => {
    setSelectedImagePath(null)
  }, [])

  return (
    <Layout
      view={view}
      onNavigate={setView}
      health={health}
      modelInfo={modelInfo}
      healthError={healthError}
      history={history}
      onInspectionComplete={handleInspectionComplete}
      selectedImagePath={selectedImagePath}
      onConsumeInitialFile={handleConsumeInitialFile}
      onSelectFileForInspect={handleSelectFileForInspect}
    />
  )
}
