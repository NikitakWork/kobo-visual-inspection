import { useCallback, useEffect, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { open } from '@tauri-apps/plugin-dialog'
import { readFile } from '@tauri-apps/plugin-fs'
import {
  Upload,
  Image as ImageIcon,
  Play,
  Square,
  AlertCircle,
  CheckCircle2,
  XCircle,
  Clock,
  Layers,
} from 'lucide-react'
import {
  koboInspectImage,
  koboInspectFile,
  koboFetchAsset,
  InspectResponse,
  InspectionRecord,
  ModelInfoResponse,
  Visualizations,
  AnomalyRegion,
  isApiError,
  KoboApiError,
  isTauri,
  base64Encode,
} from '@/services/api'

type ViewMode = 'overlay' | 'heatmap' | 'mask'

const VISUALIZATION_KEYS: Record<ViewMode, keyof Visualizations> = {
  overlay: 'overlay_url',
  heatmap: 'heatmap_url',
  mask: 'mask_url',
}

interface QuickSample {
  id: string
  label: string
  sublabel: string
  url: string
  fileName: string
  expected: 'OK' | 'NG'
}

const QUICK_SAMPLES: QuickSample[] = [
  {
    id: 'ok-normal',
    label: 'OK · Normal Bottle',
    sublabel: 'good/000.png',
    url: '/samples/ok_bottle_000.png',
    fileName: 'bottle_good_000.png',
    expected: 'OK',
  },
  {
    id: 'ng-broken',
    label: 'NG · Broken Large',
    sublabel: 'broken_large/000.png',
    url: '/samples/ng_broken_large_000.png',
    fileName: 'bottle_broken_large_000.png',
    expected: 'NG',
  },
  {
    id: 'ng-contam',
    label: 'NG · Contamination',
    sublabel: 'contamination/000.png',
    url: '/samples/ng_contamination_000.png',
    fileName: 'bottle_contamination_000.png',
    expected: 'NG',
  },
]

interface SelectedFile {
  path: string
  name: string
  preview: string
  fileObj?: File
}

interface InspectViewProps {
  initialFilePath?: string | null
  onConsumeInitialFile?: () => void
  onInspectionComplete?: (record: InspectionRecord) => void
  history?: InspectionRecord[]
  modelInfo?: ModelInfoResponse | null
}

export const InspectView = ({
  initialFilePath,
  onConsumeInitialFile,
  onInspectionComplete,
  history = [],
  modelInfo = null,
}: InspectViewProps = {}): JSX.Element => {
  const { t } = useTranslation()
  const [selectedFile, setSelectedFile] = useState<SelectedFile | null>(null)
  const [activeSampleId, setActiveSampleId] = useState<string | null>(null)
  const [result, setResult] = useState<InspectResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [assetWarning, setAssetWarning] = useState<string | null>(null)
  const [thresholdOverride, setThresholdOverride] = useState<string>('')
  const [useCalibrated, setUseCalibrated] = useState(true)
  const [viewMode, setViewMode] = useState<ViewMode>('overlay')
  const [assetUrls, setAssetUrls] = useState<Record<ViewMode, string>>({} as Record<ViewMode, string>)

  const abortRef = useRef<AbortController | null>(null)
  const runIdRef = useRef(0)
  const fileInputRef = useRef<HTMLInputElement>(null)

  /* ---------------------------------------------------------------- */
  // Threshold calculation
  /* ---------------------------------------------------------------- */

  const trimmedThreshold = thresholdOverride.trim()
  const parsedThreshold = trimmedThreshold === '' ? null : Number(trimmedThreshold)
  const effectiveThreshold =
    !useCalibrated && parsedThreshold !== null && Number.isFinite(parsedThreshold) && parsedThreshold >= 0
      ? parsedThreshold
      : null

  /* ---------------------------------------------------------------- */
  // Core inspection runner
  /* ---------------------------------------------------------------- */

  const executeInspection = useCallback(
    async (target: SelectedFile) => {
      abortRef.current?.abort()
      const controller = new AbortController()
      abortRef.current = controller
      const runId = ++runIdRef.current

      setLoading(true)
      setError(null)
      setAssetWarning(null)
      setResult(null)
      setAssetUrls({} as Record<ViewMode, string>)

      try {
        const res = target.fileObj
          ? await koboInspectFile(target.fileObj, effectiveThreshold, controller.signal)
          : await koboInspectImage(target.path, effectiveThreshold, controller.signal)

        if (controller.signal.aborted || runId !== runIdRef.current) {
          return
        }
        setResult(res)
        onInspectionComplete?.({
          id: res.inspection_id,
          fileName: target.name,
          score: res.anomaly_score,
          threshold: res.threshold,
          isAnomalous: res.is_anomalous,
          inferenceMs: res.inference_ms,
          timestamp: new Date().toISOString(),
        })

        const fetched: Record<ViewMode, string> = {} as Record<ViewMode, string>
        await Promise.all(
          (['overlay', 'heatmap', 'mask'] as ViewMode[]).map(async (mode) => {
            const url = res.visualizations[VISUALIZATION_KEYS[mode]]
            try {
              fetched[mode] = await koboFetchAsset(url, controller.signal)
            } catch (err) {
              if (controller.signal.aborted || runId !== runIdRef.current) return
              setAssetWarning(
                `Failed to load ${mode} visualization: ${err instanceof Error ? err.message : String(err)}`,
              )
            }
          }),
        )
        if (!controller.signal.aborted && runId === runIdRef.current) {
          setAssetUrls(fetched)
        }
      } catch (err) {
        if (controller.signal.aborted || (err instanceof KoboApiError && err.code === 'aborted')) {
          setError(t('inspect.aborted', { defaultValue: 'Inspection aborted.' }))
        } else if (isApiError(err)) {
          setError(err.message)
        } else if (err instanceof Error && err.name === 'AbortError') {
          setError(t('inspect.aborted', { defaultValue: 'Inspection aborted.' }))
        } else {
          setError(String(err))
        }
      } finally {
        if (runId === runIdRef.current) {
          setLoading(false)
          abortRef.current = null
        }
      }
    },
    [effectiveThreshold, onInspectionComplete, t],
  )

  const runInspection = useCallback(async () => {
    if (!selectedFile || loading) return
    await executeInspection(selectedFile)
  }, [selectedFile, loading, executeInspection])

  const cancelInspection = useCallback(() => {
    runIdRef.current += 1
    abortRef.current?.abort()
    abortRef.current = null
    setLoading(false)
    setResult(null)
    setError(t('inspect.aborted', { defaultValue: 'Inspection aborted.' }))
  }, [t])

  /* ---------------------------------------------------------------- */
  // File selection & Quick Samples
  /* ---------------------------------------------------------------- */

  const readFileAsDataUrl = useCallback(async (path: string): Promise<string> => {
    if (isTauri()) {
      const bytes = await readFile(path)
      const ext = path.slice(path.lastIndexOf('.')).toLowerCase()
      const mime =
        ext === '.jpg' || ext === '.jpeg'
          ? 'image/jpeg'
          : ext === '.png'
            ? 'image/png'
            : ext === '.bmp'
              ? 'image/bmp'
              : ext === '.tif' || ext === '.tiff'
                ? 'image/tiff'
                : 'image/png'
      return `data:${mime};base64,${base64Encode(bytes)}`
    }
    throw new Error('File path preview requires the Tauri desktop window.')
  }, [])

  const loadFileFromPath = useCallback(
    async (filePath: string): Promise<void> => {
      setActiveSampleId(null)
      setError(null)
      setAssetWarning(null)
      setResult(null)
      setAssetUrls({} as Record<ViewMode, string>)
      const preview = await readFileAsDataUrl(filePath)
      const name = filePath.split(/[/\\]/).pop() ?? filePath
      setSelectedFile({ path: filePath, name, preview })
    },
    [readFileAsDataUrl],
  )

  const loadBrowserFile = useCallback(async (file: File): Promise<SelectedFile> => {
    setActiveSampleId(null)
    setError(null)
    setAssetWarning(null)
    setResult(null)
    setAssetUrls({} as Record<ViewMode, string>)
    const preview = await new Promise<string>((resolve, reject) => {
      const reader = new FileReader()
      reader.onload = () => resolve(String(reader.result ?? ''))
      reader.onerror = () => reject(reader.error ?? new Error('Cannot read file'))
      reader.readAsDataURL(file)
    })
    const loaded: SelectedFile = { path: file.name, name: file.name, preview, fileObj: file }
    setSelectedFile(loaded)
    return loaded
  }, [])

  const handleQuickSample = useCallback(
    async (sample: QuickSample) => {
      setActiveSampleId(sample.id)
      setError(null)
      setAssetWarning(null)
      try {
        const res = await fetch(sample.url)
        if (!res.ok) {
          throw new Error(`Sample not found: ${sample.url} (HTTP ${res.status})`)
        }
        const blob = await res.blob()
        const file = new File([blob], sample.fileName, { type: blob.type || 'image/png' })
        const preview = await new Promise<string>((resolve, reject) => {
          const reader = new FileReader()
          reader.onload = () => resolve(String(reader.result ?? ''))
          reader.onerror = () => reject(reader.error ?? new Error('Cannot read sample'))
          reader.readAsDataURL(file)
        })
        const target: SelectedFile = { path: sample.url, name: sample.fileName, preview, fileObj: file }
        setSelectedFile(target)
        await executeInspection(target)
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err))
      }
    },
    [executeInspection],
  )

  useEffect(() => {
    if (!initialFilePath) return
    void loadFileFromPath(initialFilePath)
      .catch((err) => {
        setError(isApiError(err) ? err.message : String(err))
      })
      .finally(() => {
        onConsumeInitialFile?.()
      })
  }, [initialFilePath, loadFileFromPath, onConsumeInitialFile])

  const handleBrowse = useCallback(async () => {
    try {
      if (isTauri()) {
        const selection = await open({
          multiple: false,
          directory: false,
          filters: [
            { name: 'Images', extensions: ['png', 'jpg', 'jpeg', 'bmp', 'tif', 'tiff'] },
            { name: 'All files', extensions: ['*'] },
          ],
        })
        if (selection === null || Array.isArray(selection)) return
        await loadFileFromPath(selection)
        return
      }
      fileInputRef.current?.click()
    } catch (err) {
      setError(isApiError(err) ? err.message : String(err))
    }
  }, [loadFileFromPath])

  const handleBrowserFileChange = useCallback(
    async (e: React.ChangeEvent<HTMLInputElement>) => {
      const file = e.target.files?.[0]
      e.target.value = ''
      if (!file) return
      try {
        const loaded = await loadBrowserFile(file)
        await executeInspection(loaded)
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err))
      }
    },
    [loadBrowserFile, executeInspection],
  )

  /* ---------------------------------------------------------------- */
  // Drag & drop
  /* ---------------------------------------------------------------- */

  const dropRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const el = dropRef.current
    if (!el) return
    const onDragOver = (e: DragEvent) => {
      e.preventDefault()
      if (!e.dataTransfer) return
      e.dataTransfer.dropEffect = 'copy'
    }
    const onDragLeave = (e: DragEvent) => e.preventDefault()
    const onDrop = async (e: DragEvent) => {
      e.preventDefault()
      const file = e.dataTransfer?.files[0]
      if (!file) return
      try {
        if (isTauri()) {
          const droppedFile = file as File & { path?: string }
          const path = droppedFile.path ?? droppedFile.webkitRelativePath ?? ''
          if (path) {
            await loadFileFromPath(path)
          } else {
            const loaded = await loadBrowserFile(file)
            await executeInspection(loaded)
          }
        } else {
          const loaded = await loadBrowserFile(file)
          await executeInspection(loaded)
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err))
      }
    }
    el.addEventListener('dragover', onDragOver)
    el.addEventListener('dragleave', onDragLeave)
    el.addEventListener('drop', onDrop)
    return () => {
      el.removeEventListener('dragover', onDragOver)
      el.removeEventListener('dragleave', onDragLeave)
      el.removeEventListener('drop', onDrop)
    }
  }, [loadBrowserFile, loadFileFromPath, executeInspection])

  /* ---------------------------------------------------------------- */
  // Derived display values
  /* ---------------------------------------------------------------- */

  const isAnomalous = result?.is_anomalous ?? false
  const score = result?.anomaly_score ?? 0
  const activeThreshold = result?.threshold ?? effectiveThreshold ?? modelInfo?.threshold ?? 20.5
  const regions = result?.regions ?? []

  // Threshold scale bar geometry
  const scaleMax = Math.max(activeThreshold * 2.0, score * 1.15, 1)
  const thresholdPct = Math.min(Math.max((activeThreshold / scaleMax) * 100, 5), 95)
  const scorePct = result ? Math.min(Math.max((score / scaleMax) * 100, 1), 100) : 0

  const recentHistory = [...history].reverse().slice(0, 6)
  const okCount = history.filter((h) => !h.isAnomalous).length
  const ngCount = history.filter((h) => h.isAnomalous).length

  return (
    <div className="space-y-4">
      <input
        ref={fileInputRef}
        type="file"
        accept=".png,.jpg,.jpeg,.bmp,.tif,.tiff,image/*"
        className="hidden"
        onChange={handleBrowserFileChange}
      />

      {/* Error banner */}
      {error && (
        <div className="border border-industrial-danger/50 bg-industrial-danger/10 px-4 py-2.5 flex items-center gap-3">
          <AlertCircle className="h-4 w-4 text-industrial-danger shrink-0" aria-hidden="true" />
          <div className="flex-1 text-xs font-mono">
            <span className="font-bold text-industrial-danger uppercase mr-2">{t('common.error', { defaultValue: 'Error' })}:</span>
            <span className="text-industrial-ink">{error}</span>
          </div>
          <button
            type="button"
            onClick={() => setError(null)}
            className="text-[10px] font-mono text-industrial-ink-muted hover:text-industrial-ink uppercase"
          >
            {t('common.close', { defaultValue: 'Close' })}
          </button>
        </div>
      )}

      {/* Non-fatal visualization warning */}
      {assetWarning && (
        <div className="border border-industrial-warn/50 bg-industrial-warn/10 px-4 py-2 text-[11px] font-mono text-industrial-warn">
          {assetWarning}
        </div>
      )}

      {/* Main Workstation Grid: Left Controls (320px) + Right Stage */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
        {/* LEFT RAIL: Upload, Quick Samples, Threshold, Recent History */}
        <div className="lg:col-span-4 xl:col-span-3 space-y-4">
          {/* Input & Quick Samples */}
          <div className="panel">
            <div className="panel-header">
              <span className="panel-title">{t('inspect.input_source', { defaultValue: 'Input & Test Samples' })}</span>
              <button
                type="button"
                onClick={handleBrowse}
                disabled={loading}
                className="text-[10px] font-mono text-industrial-accent hover:text-industrial-accent-hover uppercase font-bold"
              >
                + {t('inspect.upload', { defaultValue: 'Browse' })}
              </button>
            </div>
            <div className="panel-body space-y-3">
              {/* Drop zone */}
              <div
                ref={dropRef}
                className={`drop-zone ${loading ? 'opacity-50 pointer-events-none' : ''}`}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => e.key === 'Enter' && handleBrowse()}
                onClick={handleBrowse}
              >
                <Upload className="h-5 w-5 text-industrial-ink-muted mb-1.5" aria-hidden="true" />
                <p className="text-[11px] font-mono text-industrial-ink">
                  {t('inspect.drop', { defaultValue: 'Drop image or click to browse' })}
                </p>
                <p className="text-[9px] text-industrial-ink-muted mt-0.5">
                  PNG, JPG, BMP, TIFF · max 10 MB
                </p>
              </div>

              {/* Quick Test Samples */}
              <div className="space-y-1.5">
                <div className="text-[10px] font-mono text-industrial-ink-muted uppercase tracking-wider">
                  {t('inspect.quick_samples', { defaultValue: 'Quick Samples (MVTec bottle)' })}
                </div>
                <div className="space-y-1.5">
                  {QUICK_SAMPLES.map((sample) => {
                    const isActive = activeSampleId === sample.id
                    const isOk = sample.expected === 'OK'
                    return (
                      <button
                        key={sample.id}
                        type="button"
                        disabled={loading}
                        onClick={() => void handleQuickSample(sample)}
                        className={`w-full flex items-center justify-between px-3 py-2 border text-left transition-colors ${
                          isActive
                            ? 'border-industrial-accent bg-industrial-accent/10 text-industrial-ink'
                            : 'border-industrial-border bg-industrial-bg hover:border-industrial-ink-muted/60 hover:bg-industrial-elevated text-industrial-ink'
                        } ${loading ? 'opacity-50 pointer-events-none' : ''}`}
                      >
                        <div className="flex items-center gap-2 min-w-0">
                          <span
                            className={`h-2 w-2 shrink-0 ${isOk ? 'bg-industrial-ok' : 'bg-industrial-danger'}`}
                            aria-hidden="true"
                          />
                          <div className="min-w-0">
                            <div className="text-[11px] font-mono font-bold truncate">{sample.label}</div>
                            <div className="text-[9px] font-mono text-industrial-ink-muted truncate">{sample.sublabel}</div>
                          </div>
                        </div>
                        <span className="text-[9px] font-mono uppercase text-industrial-ink-muted shrink-0 ml-2">
                          {isActive && loading ? 'RUN…' : 'INSPECT'}
                        </span>
                      </button>
                    )
                  })}
                </div>
              </div>
            </div>
          </div>

          {/* Threshold & Run Control */}
          <div className="panel">
            <div className="panel-header">
              <span className="panel-title">{t('inspect.threshold', { defaultValue: 'Decision Threshold' })}</span>
              <button
                type="button"
                onClick={() => {
                  setUseCalibrated(true)
                  setThresholdOverride('')
                }}
                className="text-[10px] font-mono text-industrial-accent hover:text-industrial-accent-hover underline"
              >
                {t('inspect.use_calibrated', { defaultValue: 'Calibrated' })}
              </button>
            </div>
            <div className="panel-body space-y-3">
              <div className="relative">
                <input
                  type="number"
                  step="0.01"
                  min="0"
                  value={thresholdOverride}
                  onChange={(e) => {
                    const val = e.target.value
                    setThresholdOverride(val)
                    setUseCalibrated(val.trim() === '')
                  }}
                  disabled={loading}
                  className="input pl-8"
                  placeholder={`${activeThreshold.toFixed(4)} (calibrated)`}
                />
                <span className="absolute left-3 top-1/2 -translate-y-1/2 text-[11px] font-mono text-industrial-ink-muted">
                  τ
                </span>
              </div>

              <button
                type="button"
                onClick={loading ? cancelInspection : runInspection}
                disabled={!selectedFile}
                className={`w-full btn ${loading ? 'btn-danger' : 'btn-primary'}`}
              >
                {loading ? (
                  <>
                    <Square className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>{t('inspect.running', { defaultValue: 'Running inference…' })}</span>
                  </>
                ) : (
                  <>
                    <Play className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>{t('inspect.run', { defaultValue: 'Run Inspection' })}</span>
                  </>
                )}
              </button>
            </div>
          </div>

          {/* Recent Inspections */}
          <div className="panel">
            <div className="panel-header">
              <span className="panel-title flex items-center gap-1.5">
                <Clock className="h-3.5 w-3.5 text-industrial-ink-muted" aria-hidden="true" />
                {t('inspect.recent_history', { defaultValue: 'Recent Inspections' })}
              </span>
              <span className="text-[10px] font-mono text-industrial-ink-muted">
                <span className="text-industrial-ok font-bold">{okCount}</span>
                {' / '}
                <span className="text-industrial-danger font-bold">{ngCount}</span>
              </span>
            </div>
            <div className="panel-body p-0">
              {recentHistory.length === 0 ? (
                <div className="px-4 py-5 text-center text-[10px] font-mono text-industrial-ink-muted">
                  {t('metrics.no_data', { defaultValue: 'No inspection data yet' })}
                </div>
              ) : (
                <div className="divide-y divide-industrial-border/60">
                  {recentHistory.map((item) => (
                    <div key={item.id} className="px-3 py-2 flex items-center justify-between gap-2 text-[11px] font-mono">
                      <div className="flex items-center gap-2 min-w-0">
                        <span
                          className={`px-1.5 py-0.5 text-[9px] font-bold border ${
                            item.isAnomalous ? 'badge-anomaly' : 'badge-ok'
                          }`}
                        >
                          {item.isAnomalous ? 'NG' : 'OK'}
                        </span>
                        <span className="truncate text-industrial-ink" title={item.fileName}>
                          {item.fileName}
                        </span>
                      </div>
                      <div className="text-right shrink-0 mono-digit">
                        <span className="text-industrial-ink font-bold">{item.score.toFixed(2)}</span>
                        <span className="text-industrial-ink-muted text-[9px] ml-1.5">{item.inferenceMs.toFixed(0)}ms</span>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>

        {/* RIGHT STAGE: Verdict Banner + Threshold Scale + Side-by-Side Comparison */}
        <div className="lg:col-span-8 xl:col-span-9 space-y-4">
          {/* Verdict & Threshold Scale Strip */}
          <div className="panel">
            <div className="panel-body">
              {result ? (
                <div className="space-y-4">
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
                    {/* Big OK / NG Verdict Stamp */}
                    <div className="flex items-center gap-4">
                      <div
                        className={`px-5 py-2.5 border-2 flex items-center gap-3 ${
                          isAnomalous
                            ? 'border-industrial-danger bg-industrial-danger/15 text-industrial-danger'
                            : 'border-industrial-ok bg-industrial-ok/15 text-industrial-ok'
                        }`}
                      >
                        {isAnomalous ? (
                          <XCircle className="h-7 w-7 shrink-0" aria-hidden="true" />
                        ) : (
                          <CheckCircle2 className="h-7 w-7 shrink-0" aria-hidden="true" />
                        )}
                        <div>
                          <div className="text-2xl font-mono font-black leading-none tracking-tight">
                            {isAnomalous ? 'NG' : 'OK'}
                          </div>
                          <div className="text-[10px] font-mono uppercase tracking-wider mt-0.5">
                            {isAnomalous
                              ? t('inspect.anomalous', { defaultValue: 'ANOMALY DETECTED' })
                              : t('inspect.normal', { defaultValue: 'PASS · NORMAL' })}
                          </div>
                        </div>
                      </div>

                      <div className="space-y-0.5">
                        <div className="text-[10px] font-mono text-industrial-ink-muted uppercase">
                          {t('inspect.anomaly_score', { defaultValue: 'Anomaly Score' })}
                        </div>
                        <div className="flex items-baseline gap-2">
                          <span
                            className={`text-2xl font-mono font-bold mono-digit ${
                              isAnomalous ? 'text-industrial-danger' : 'text-industrial-ok'
                            }`}
                          >
                            {score.toFixed(3)}
                          </span>
                          <span className="text-xs font-mono text-industrial-ink-muted mono-digit">
                            / τ {activeThreshold.toFixed(3)}
                          </span>
                        </div>
                      </div>
                    </div>

                    {/* Telemetry pills */}
                    <div className="flex flex-wrap items-center gap-4 text-xs font-mono">
                      <div className="border border-industrial-border bg-industrial-bg px-3 py-1.5">
                        <div className="text-[9px] text-industrial-ink-muted uppercase">
                          {t('inspect.inference_ms', { defaultValue: 'Inference' })}
                        </div>
                        <div className="font-bold text-industrial-ink mono-digit">
                          {result.inference_ms.toFixed(1)} ms
                        </div>
                      </div>
                      <div className="border border-industrial-border bg-industrial-bg px-3 py-1.5">
                        <div className="text-[9px] text-industrial-ink-muted uppercase">
                          {t('inspect.regions', { defaultValue: 'Regions' })}
                        </div>
                        <div className="font-bold text-industrial-ink mono-digit">{regions.length}</div>
                      </div>
                      <div className="border border-industrial-border bg-industrial-bg px-3 py-1.5">
                        <div className="text-[9px] text-industrial-ink-muted uppercase">
                          {t('dashboard.category', { defaultValue: 'Category' })}
                        </div>
                        <div className="font-bold text-industrial-ink uppercase">{result.product_category}</div>
                      </div>
                    </div>
                  </div>

                  {/* Visual Threshold Gauge Bar */}
                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between text-[10px] font-mono text-industrial-ink-muted">
                      <span>0.00</span>
                      <span>
                        τ = {activeThreshold.toFixed(2)} ({isAnomalous ? `+${(score - activeThreshold).toFixed(2)} over` : `${(activeThreshold - score).toFixed(2)} margin`})
                      </span>
                      <span>{scaleMax.toFixed(1)}</span>
                    </div>
                    <div className="relative h-3 w-full bg-industrial-bg border border-industrial-border overflow-hidden">
                      {/* OK / NG background zones */}
                      <div
                        className="absolute inset-y-0 left-0 bg-industrial-ok/10"
                        style={{ width: `${thresholdPct}%` }}
                      />
                      <div
                        className="absolute inset-y-0 right-0 bg-industrial-danger/10"
                        style={{ left: `${thresholdPct}%` }}
                      />
                      {/* Score fill bar */}
                      <div
                        className={`absolute inset-y-0 left-0 transition-all duration-200 ${
                          isAnomalous ? 'bg-industrial-danger' : 'bg-industrial-ok'
                        }`}
                        style={{ width: `${scorePct}%` }}
                      />
                      {/* Threshold marker */}
                      <div
                        className="absolute inset-y-0 w-0.5 bg-industrial-ink z-10"
                        style={{ left: `${thresholdPct}%` }}
                        title={`Threshold τ = ${activeThreshold.toFixed(4)}`}
                      />
                    </div>
                  </div>
                </div>
              ) : (
                <div className="flex items-center justify-between py-2">
                  <div className="flex items-center gap-3">
                    <div className="px-4 py-2 border border-industrial-border bg-industrial-bg text-sm font-mono font-bold text-industrial-ink-muted">
                      {loading ? 'SCAN…' : 'READY'}
                    </div>
                    <div>
                      <div className="text-xs font-mono font-bold text-industrial-ink">
                        {loading
                          ? t('inspect.running', { defaultValue: 'Running PatchCore inference…' })
                          : t('inspect.ready_prompt', {
                              defaultValue: 'Select a Quick Sample on the left or upload an image to inspect.',
                            })}
                      </div>
                      <div className="text-[10px] font-mono text-industrial-ink-muted mt-0.5">
                        Calibrated threshold τ = {activeThreshold.toFixed(4)} · Side-by-side comparison ready
                      </div>
                    </div>
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* Side-by-Side Comparison: Original | Defect Visualization */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {/* Left: Original Image */}
            <div className="panel flex flex-col">
              <div className="panel-header">
                <span className="panel-title">{t('inspect.original', { defaultValue: 'Original' })}</span>
                <span className="text-[10px] font-mono text-industrial-ink-muted truncate max-w-[200px]">
                  {selectedFile ? selectedFile.name : '—'}
                </span>
              </div>
              <div className="p-3 flex-1">
                <div className="image-frame aspect-square max-h-[420px] w-full">
                  {selectedFile ? (
                    <img
                      src={selectedFile.preview}
                      alt={selectedFile.name}
                      className="w-full h-full object-contain"
                    />
                  ) : (
                    <div className="flex flex-col items-center justify-center text-center p-6 text-industrial-ink-muted">
                      <ImageIcon className="h-10 w-10 mb-2 opacity-50" aria-hidden="true" />
                      <span className="text-xs font-mono">
                        {t('inspect.no_image', { defaultValue: 'No image selected' })}
                      </span>
                    </div>
                  )}
                </div>
              </div>
            </div>

            {/* Right: Defect Heatmap / Overlay / Mask */}
            <div className="panel flex flex-col">
              <div className="panel-header">
                <span className="panel-title">
                  {t('inspect.defect_map', { defaultValue: 'Defect Map' })}
                </span>
                <div className="flex items-center gap-1">
                  {(['overlay', 'heatmap', 'mask'] as ViewMode[]).map((mode) => (
                    <button
                      key={mode}
                      type="button"
                      onClick={() => setViewMode(mode)}
                      aria-pressed={viewMode === mode}
                      className={`px-2 py-0.5 text-[10px] font-mono uppercase border transition-colors ${
                        viewMode === mode
                          ? 'bg-industrial-accent text-industrial-bg border-industrial-accent font-bold'
                          : 'bg-industrial-bg border-industrial-border text-industrial-ink-muted hover:text-industrial-ink'
                      }`}
                    >
                      {mode}
                    </button>
                  ))}
                </div>
              </div>
              <div className="p-3 flex-1">
                <div className="image-frame aspect-square max-h-[420px] w-full">
                  {assetUrls[viewMode] ? (
                    <img
                      src={assetUrls[viewMode]}
                      alt={`${viewMode} visualization`}
                      className="w-full h-full object-contain"
                    />
                  ) : (
                    <div className="flex flex-col items-center justify-center text-center p-6 text-industrial-ink-muted">
                      <Layers className="h-10 w-10 mb-2 opacity-50" aria-hidden="true" />
                      <span className="text-xs font-mono">
                        {loading
                          ? t('inspect.running', { defaultValue: 'Generating heatmap…' })
                          : t('inspect.awaiting_result', { defaultValue: 'Run inspection to view heatmap' })}
                      </span>
                    </div>
                  )}
                </div>
              </div>
            </div>
          </div>

          {/* Detected Anomaly Regions (if any) */}
          {result && regions.length > 0 && (
            <div className="panel">
              <div className="panel-header">
                <span className="panel-title">
                  {t('inspect.regions', { defaultValue: 'Detected Anomaly Regions' })} ({regions.length})
                </span>
                <span className="text-[10px] font-mono text-industrial-ink-muted">
                  {result.defect_type}
                </span>
              </div>
              <div className="panel-body py-2.5">
                <div className="flex flex-wrap gap-2">
                  {regions.map((r: AnomalyRegion, i: number) => (
                    <div
                      key={i}
                      className="px-2.5 py-1.5 border border-industrial-border bg-industrial-bg text-[11px] font-mono flex items-center gap-2"
                    >
                      <span className="text-industrial-ink-muted">#{i + 1}</span>
                      <span className="mono-digit text-industrial-ink">
                        ({r.x}, {r.y}) {r.width}×{r.height}px
                      </span>
                      <span className="mono-digit text-industrial-accent font-bold">
                        score {r.score.toFixed(2)}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
