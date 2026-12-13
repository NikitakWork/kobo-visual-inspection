import { useEffect, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Activity, Database, Cpu, Layers, ShieldAlert } from 'lucide-react'
import { koboHealth, koboModelInfo, isApiError, KoboApiError } from '@/services/api'
import { MetricsChart } from './MetricsChart'
import type { InspectionRecord, ModelInfoResponse } from '@/services/api'

interface StatCardProps {
  title: string
  value: string | number
  delta?: string
  icon: React.ElementType
  accent?: 'orange' | 'ok' | 'muted'
}

const StatCard = ({ title, value, delta, icon: Icon, accent = 'orange' }: StatCardProps): JSX.Element => {
  const accentClass =
    accent === 'ok' ? 'text-industrial-ok border-industrial-ok/20' :
    accent === 'muted' ? 'text-industrial-ink-muted border-industrial-border' :
    'text-industrial-accent border-industrial-accent/20'
  return (
    <div className="metric">
      <div className="flex items-center justify-between mb-2">
        <div className={`w-8 h-8 rounded-xs flex items-center justify-center border ${accentClass}`}>
          <Icon className="h-4 w-4" aria-hidden="true" />
        </div>
        {delta && <span className="metric-delta text-industrial-accent">{delta}</span>}
      </div>
      <div className="metric-value">{value}</div>
      <div className="metric-label">{title}</div>
    </div>
  )
}

interface DashboardProps {
  history?: InspectionRecord[]
}

export const Dashboard = ({ history = [] }: DashboardProps): JSX.Element => {
  const { t } = useTranslation()
  const [health, setHealth] = useState<{ status: string; model_loaded: boolean } | null>(null)
  const [info, setInfo] = useState<ModelInfoResponse | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    let mounted = true
    const load = async () => {
      try {
        const [h, m] = await Promise.all([koboHealth(), koboModelInfo()])
        if (mounted) {
          setHealth(h)
          setInfo(m)
          setError(null)
        }
      } catch (err) {
        if (!mounted) return
        if (isApiError(err)) {
          setError((err as Error).message)
        } else if (err instanceof KoboApiError) {
          setError((err as Error).message)
        } else {
          setError(String(err))
        }
      } finally {
        if (mounted) setLoading(false)
      }
    }
    void load()
    return () => { mounted = false }
  }, [])

  if (loading) {
    return (
      <div className="panel panel-body flex flex-col items-center justify-center h-64">
        <span className="pulse-dot mr-2" aria-hidden="true" />
        <span className="text-xs font-mono text-industrial-ink">{t('common.loading', { defaultValue: 'Loading…' })}</span>
      </div>
    )
  }

  if (error) {
    return (
      <div className="panel panel-body flex flex-col items-center justify-center text-center p-10">
        <ShieldAlert className="h-10 w-10 text-industrial-danger mb-3" aria-hidden="true" />
        <h3 className="text-sm font-mono font-bold text-industrial-ink mb-1">{t('common.error', { defaultValue: 'Error' })}</h3>
        <p className="text-xs text-industrial-ink-muted mb-4">{error}</p>
        <button
          type="button"
          onClick={() => window.location.reload()}
          className="btn btn-ghost"
        >
          {t('common.retry', { defaultValue: 'Retry' })}
        </button>
      </div>
    )
  }

  const threshold = info?.threshold ?? 0
  const memShape = info?.memory_bank_shape ?? [0, 0]

  const totalInspections = history.length
  const okCount = history.filter((item) => !item.isAnomalous).length
  const ngCount = history.filter((item) => item.isAnomalous).length
  const passRate = totalInspections > 0 ? `${((okCount / totalInspections) * 100).toFixed(0)}%` : '—'

  const scores = history.map((item) => item.score)
  const labels = history.map((item, idx) => `#${idx + 1} ${item.fileName}`)
  const avgLatencyMs =
    history.length > 0
      ? history.reduce((acc, item) => acc + item.inferenceMs, 0) / history.length
      : null

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        <div>
          <h2 className="text-sm font-mono font-bold text-industrial-ink tracking-tighter uppercase mb-1">
            {t('dashboard.title', { defaultValue: 'Dashboard' })}
          </h2>
          <p className="text-xs text-industrial-ink-muted">
            {t('dashboard.subtitle', { defaultValue: 'Model performance, memory bank status and inference metrics' })}
          </p>
        </div>
        <div className="flex items-center gap-3 px-3 py-1.5 rounded-xs border border-industrial-border bg-industrial-bg">
          <span className={`h-1.5 w-1.5 rounded-full ${health?.model_loaded ? 'bg-industrial-ok' : 'bg-industrial-danger'}`} aria-hidden="true" />
          <span className="text-xs font-mono">
            {health?.model_loaded ? t('status.model_loaded') : t('status.model_not_loaded')}
          </span>
        </div>
      </div>

      {/* Metrics grid */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <StatCard
          title={t('metrics.inspections', { defaultValue: 'Inspections' })}
          value={totalInspections}
          delta="Session total"
          icon={Activity}
          accent="muted"
        />
        <StatCard
          title="Pass Rate (OK)"
          value={passRate}
          delta={`${okCount} OK`}
          icon={Activity}
          accent="ok"
        />
        <StatCard
          title="Defects (NG)"
          value={ngCount}
          delta={totalInspections > 0 ? `${((ngCount / totalInspections) * 100).toFixed(0)}% rate` : '—'}
          icon={ShieldAlert}
          accent={ngCount > 0 ? 'orange' : 'muted'}
        />
        <StatCard
          title={t('dashboard.inference_latency', { defaultValue: 'Avg Latency' })}
          value={avgLatencyMs !== null ? `${avgLatencyMs.toFixed(1)} ms` : '—'}
          delta={info?.onnx_export ? 'ONNX CPU' : 'PyTorch'}
          icon={Cpu}
          accent="muted"
        />
        <StatCard
          title={t('dashboard.threshold')}
          value={threshold.toFixed(4)}
          delta={t('dashboard.calibrated', { defaultValue: 'Calibrated' })}
          icon={Layers}
          accent="orange"
        />
        <StatCard
          title={t('dashboard.memory_bank')}
          value={`${memShape[0].toLocaleString()} × ${memShape[1].toLocaleString()}`}
          delta={t('dashboard.samples_features', { defaultValue: 'Samples × features' })}
          icon={Database}
          accent="muted"
        />
        <StatCard
          title={t('dashboard.category')}
          value={info?.category ?? '—'}
          delta={info?.model ?? 'patchcore'}
          icon={Cpu}
          accent="muted"
        />
        <StatCard
          title={t('dashboard.backend', { defaultValue: 'Backbone' })}
          value={info?.backbone ?? 'resnet50'}
          delta={`${info?.image_size ?? 256}px`}
          icon={Layers}
          accent="muted"
        />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Memory bank status panel */}
        <div className="panel panel-body">
          <div className="panel-header">
            <Database className="h-4 w-4 text-industrial-accent" aria-hidden="true" />
            <span className="panel-title">{t('dashboard.memory_bank_title', { defaultValue: 'Memory Bank Status' })}</span>
          </div>
          <div className="space-y-3 pt-1">
            <div className="flex items-center justify-between text-xs font-mono">
              <span className="text-industrial-ink-muted">{t('dashboard.category')}</span>
              <span className="text-industrial-ink">{info?.category ?? '—'}</span>
            </div>
            <div className="flex items-center justify-between text-xs font-mono">
              <span className="text-industrial-ink-muted">{t('dashboard.shape')}</span>
              <span className="text-industrial-ink mono-digit">{memShape[0].toLocaleString()} × {memShape[1].toLocaleString()}</span>
            </div>
            <div className="flex items-center justify-between text-xs font-mono">
              <span className="text-industrial-ink-muted">{t('dashboard.device')}</span>
              <span className="text-industrial-ink">{info?.device ?? 'cpu'}</span>
            </div>
            <div className="flex items-center justify-between text-xs font-mono">
              <span className="text-industrial-ink-muted">{t('dashboard.backend')}</span>
              <span className="text-industrial-ink">{info?.onnx_export ? 'ONNX (CPU)' : 'PyTorch fallback'}</span>
            </div>
            <div className="flex items-center justify-between text-xs font-mono">
              <span className="text-industrial-ink-muted">{t('dashboard.threshold')}</span>
              <span className="text-industrial-ink mono-digit">{info?.threshold?.toFixed(4) ?? '—'}</span>
            </div>
            <div className="pt-3 border-t border-industrial-border/50">
              <span className="text-[10px] font-mono text-industrial-ink-muted">
                {t('dashboard.inference_latency')}:{' '}
                <span className="text-industrial-ink mono-digit">
                  {avgLatencyMs !== null ? `${avgLatencyMs.toFixed(1)} ms` : '—'}
                </span>
              </span>
            </div>
          </div>
        </div>

        {/* Metrics chart */}
        <div className="panel panel-body">
          <div className="panel-header">
            <Activity className="h-4 w-4 text-industrial-accent" aria-hidden="true" />
            <span className="panel-title">{t('metrics.title', { defaultValue: 'Metrics History' })}</span>
          </div>
          <MetricsChart scores={scores} labels={labels} threshold={threshold} />
        </div>
      </div>
    </div>
  )
}
