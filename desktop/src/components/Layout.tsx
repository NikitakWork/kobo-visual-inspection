import { useTranslation } from 'react-i18next'
import { LayoutDashboard, ScanEye, FolderOpen, Cpu } from 'lucide-react'
import { Dashboard } from './Dashboard'
import { InspectView } from './InspectView'
import { FileBrowser } from './FileBrowser'
import { LanguageSwitcher } from './LanguageSwitcher'
import type { HealthResponse, InspectionRecord, ModelInfoResponse } from '@/services/api'

const navLabels: Record<string, string> = {
  inspect: 'nav.inspect',
  dashboard: 'nav.dashboard',
  files: 'nav.files',
}

type NavItem = { to: string; label: string; icon: React.ElementType }

const NAV: NavItem[] = [
  { to: 'inspect', label: 'Inspect', icon: ScanEye },
  { to: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
  { to: 'files', label: 'File Browser', icon: FolderOpen },
]

type LayoutProps = {
  view: string
  onNavigate: (to: string) => void
  health: HealthResponse | null
  modelInfo: ModelInfoResponse | null
  healthError: string | null
  history: InspectionRecord[]
  onInspectionComplete: (record: InspectionRecord) => void
  selectedImagePath: string | null
  onConsumeInitialFile: () => void
  onSelectFileForInspect: (filePath: string) => void
}

export const Layout = ({
  view,
  onNavigate,
  health,
  modelInfo,
  healthError,
  history,
  onInspectionComplete,
  selectedImagePath,
  onConsumeInitialFile,
  onSelectFileForInspect,
}: LayoutProps): JSX.Element => {
  const { t } = useTranslation()

  const apiHealthy = health?.status === 'ok' && health.model_loaded
  const apiDegraded = health !== null && !apiHealthy
  const statusDotClass = apiHealthy
    ? 'bg-industrial-ok'
    : apiDegraded
      ? 'bg-industrial-warn'
      : 'bg-industrial-danger'
  const statusLabel = apiHealthy
    ? t('status.api_ok', { defaultValue: 'API OK' })
    : apiDegraded
      ? t('status.degraded', { defaultValue: 'Degraded' })
      : t('status.api_offline', { defaultValue: 'API Offline' })
  const statusTitle = health?.load_error ?? healthError ?? undefined

  const activeCategory = modelInfo?.category ?? health?.category ?? 'bottle'
  const activeBackbone = modelInfo?.backbone ?? 'WideResNet50'
  const activeModel = modelInfo?.model ? 'PatchCore' : 'PatchCore'
  const inferenceBackend = modelInfo?.onnx_export ? 'ONNX CPU' : 'local inference'
  const modelBadgeText = `${activeModel} / ${activeBackbone} · category: ${activeCategory} · ${inferenceBackend}`

  return (
    <div className="flex h-screen overflow-hidden bg-industrial-bg text-industrial-ink">
      {/* Sidebar */}
      <aside className="w-52 border-r border-industrial-border bg-industrial-surface flex flex-col shrink-0">
        <div className="flex items-center gap-2.5 px-4 py-4 border-b border-industrial-border">
          <img
            src="/favicon.svg"
            alt="KŌBO"
            className="w-7 h-7 shrink-0"
          />
          <div className="min-w-0">
            <div className="text-xs font-mono font-bold text-industrial-ink tracking-wider uppercase">KŌBO</div>
            <div className="text-[9px] font-mono text-industrial-ink-muted uppercase tracking-wider truncate">
              QC Vision Station
            </div>
          </div>
        </div>

        <nav className="flex-1 px-2.5 py-3 space-y-1 overflow-y-auto">
          {NAV.map((item) => {
            const Icon = item.icon
            const active = view === item.to
            return (
              <button
                key={item.to}
                type="button"
                onClick={() => onNavigate(item.to)}
                className={`flex w-full items-center gap-2.5 px-3 py-2 text-xs font-mono transition-colors border-l-2 ${
                  active
                    ? 'bg-industrial-elevated text-industrial-accent border-l-industrial-accent font-bold'
                    : 'text-industrial-ink-muted border-l-transparent hover:bg-industrial-elevated/50 hover:text-industrial-ink'
                }`}
              >
                <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
                <span className="truncate">{t(navLabels[item.to], { defaultValue: item.label })}</span>
              </button>
            )
          })}
        </nav>

        <div className="px-3.5 py-3 border-t border-industrial-border space-y-1.5">
          <div className="flex items-center gap-2 text-[10px] font-mono text-industrial-ink-muted">
            <Cpu className="h-3.5 w-3.5 text-industrial-accent shrink-0" aria-hidden="true" />
            <span className="truncate">{activeModel} · {activeCategory}</span>
          </div>
          <div className="text-[9px] font-mono text-industrial-ink-muted/80 truncate">
            {modelInfo ? `τ = ${modelInfo.threshold.toFixed(4)} · ${modelInfo.image_size}px` : 'Local Station · Tauri 2.0'}
          </div>
        </div>
      </aside>

      {/* Main content */}
      <main className="flex-1 flex flex-col overflow-hidden min-w-0">
        <header className="border-b border-industrial-border bg-industrial-surface px-5 py-3 flex items-center justify-between gap-4 shrink-0">
          <div className="flex items-center gap-3 min-w-0">
            <h1 className="text-xs font-mono font-bold text-industrial-ink tracking-wider uppercase shrink-0">
              KŌBO · Visual Inspection
            </h1>
            <span className="w-px h-3.5 bg-industrial-border hidden sm:block" aria-hidden="true" />
            <div className="hidden md:flex items-center gap-2 px-2.5 py-1 border border-industrial-border bg-industrial-bg text-[10px] font-mono text-industrial-ink-muted truncate">
              <span className="h-1.5 w-1.5 bg-industrial-accent shrink-0" aria-hidden="true" />
              <span className="truncate">{modelBadgeText}</span>
            </div>
          </div>

          <div className="flex items-center gap-2.5 shrink-0">
            <div
              className="flex items-center gap-2 px-2.5 py-1 border border-industrial-border bg-industrial-bg text-[10px] font-mono text-industrial-ink"
              title={statusTitle}
            >
              <span className={`h-2 w-2 ${statusDotClass}`} aria-hidden="true" />
              <span id="api-status" aria-live="polite" className="uppercase tracking-wider font-semibold">
                {statusLabel}
              </span>
            </div>
            <LanguageSwitcher />
          </div>
        </header>

        <div className="flex-1 overflow-y-auto p-4 md:p-5">
          {view === 'inspect' && (
            <InspectView
              initialFilePath={selectedImagePath}
              onConsumeInitialFile={onConsumeInitialFile}
              onInspectionComplete={onInspectionComplete}
              history={history}
              modelInfo={modelInfo}
            />
          )}
          {view === 'dashboard' && <Dashboard history={history} />}
          {view === 'files' && <FileBrowser onSelectImage={onSelectFileForInspect} />}
        </div>
      </main>
    </div>
  )
}
