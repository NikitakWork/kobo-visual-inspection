import { useCallback, useEffect, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { ChevronUp, Folder, Image as FileText, RefreshCw } from 'lucide-react'
import { koboDefaultDir, koboReadDir, isTauri, FileEntry } from '@/services/api'

type FileBrowserProps = {
  initialPath?: string
  onSelectImage?: (filePath: string) => void
}

const IMAGE_EXTENSIONS = ['.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff']

const getParentDir = (currentPath: string): string | null => {
  if (!currentPath) return null
  const isWindowsDrive = /^[a-zA-Z]:[\\/]?$/.test(currentPath)
  if (currentPath === '/' || isWindowsDrive) return null
  const trimmed = currentPath.replace(/[\\/]+$/, '')
  const sepIdx = Math.max(trimmed.lastIndexOf('/'), trimmed.lastIndexOf('\\'))
  if (sepIdx < 0) return null
  if (sepIdx === 0) return '/'
  const parent = trimmed.slice(0, sepIdx)
  if (/^[a-zA-Z]:$/.test(parent)) return `${parent}\\`
  return parent
}

export const FileBrowser = ({ initialPath, onSelectImage }: FileBrowserProps = {}): JSX.Element => {
  const { t } = useTranslation()
  const [dirPath, setDirPath] = useState<string>(initialPath ?? '')
  const [entries, setEntries] = useState<FileEntry[]>([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const loadDir = useCallback(async (path: string) => {
    if (!path) return
    setLoading(true)
    setError(null)
    try {
      const items = await koboReadDir(path)
      setDirPath(path)
      // Directories first, then files sorted by name.
      items.sort((a: FileEntry, b: FileEntry) => {
        if (a.is_directory && !b.is_directory) return -1
        if (!a.is_directory && b.is_directory) return 1
        return a.name.localeCompare(b.name)
      })
      setEntries(items)
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    let active = true
    const init = async () => {
      const configured = initialPath || import.meta.env.VITE_KOBO_TEST_IMAGES_DIR || ''
      if (configured) {
        if (active) await loadDir(configured)
        return
      }
      if (!isTauri()) {
        if (active) {
          setError(t('file_browser.tauri_required', { defaultValue: 'File browser requires the Tauri desktop window.' }))
        }
        return
      }
      try {
        const fallbackDir = await koboDefaultDir()
        if (active && fallbackDir) {
          await loadDir(fallbackDir)
        }
      } catch (err) {
        if (active) setError(err instanceof Error ? err.message : String(err))
      }
    }
    void init()
    return () => { active = false }
  }, [initialPath, loadDir, t])

  const parentDir = getParentDir(dirPath)

  const formatSize = (bytes: number | null): string => {
    if (bytes === null || bytes < 0) return '—'
    if (bytes < 1024) return `${bytes} B`
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
  }

  const handleEntryActivate = (entry: FileEntry, isImage: boolean) => {
    if (entry.is_directory) {
      void loadDir(entry.path)
    } else if (isImage && onSelectImage) {
      onSelectImage(entry.path)
    }
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-3">
        <div>
          <h2 className="text-xs font-mono font-bold text-industrial-ink tracking-tighter uppercase mb-1">
            {t('file_browser.title', { defaultValue: 'File Browser' })}
          </h2>
          <p className="text-[10px] text-industrial-ink-muted truncate max-w-md" title={dirPath || '(none)'}>
            {dirPath || `${t('file_browser.path', { defaultValue: 'Path' })}: —`}
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => (parentDir ? void loadDir(parentDir) : null)}
            disabled={loading || !parentDir}
            className="btn btn-ghost"
          >
            <ChevronUp className="h-3.5 w-3.5" aria-hidden="true" />
            <span className="hidden md:inline">{t('file_browser.up', { defaultValue: 'Parent' })}</span>
          </button>
          <button
            type="button"
            onClick={() => (dirPath ? void loadDir(dirPath) : null)}
            disabled={loading || !dirPath}
            className="btn btn-ghost"
          >
            <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-xs border border-industrial-danger/30 bg-industrial-danger/5 p-3 flex items-center gap-3">
          <span className="text-industrial-danger text-[10px] font-mono">{error}</span>
        </div>
      )}

      <div className="panel panel-body overflow-x-auto">
        {loading && (
          <div className="flex flex-col items-center justify-center py-10">
            <span className="pulse-dot mr-2" aria-hidden="true" />
            <span className="text-xs font-mono text-industrial-ink">{t('common.loading', { defaultValue: 'Loading…' })}</span>
          </div>
        )}
        {!loading && entries.length === 0 && !error && (
          <div className="flex flex-col items-center justify-center py-10 text-center">
            <Folder className="h-10 w-10 text-industrial-ink-muted mb-3" aria-hidden="true" />
            <p className="text-[10px] text-industrial-ink-muted">{t('file_browser.empty', { defaultValue: 'Empty directory' })}</p>
          </div>
        )}
        {!loading && entries.length > 0 && (
          <table className="table">
            <thead>
              <tr>
                <th>{t('common.select', { defaultValue: 'Name' })}</th>
                <th className="text-right">{t('file_browser.type', { defaultValue: 'Type' })}</th>
                <th className="text-right w-24">{t('file_browser.size', { defaultValue: 'Size' })}</th>
                <th className="text-right w-32">{t('file_browser.modified', { defaultValue: 'Modified' })}</th>
              </tr>
            </thead>
            <tbody>
              {entries.map((entry) => {
                const isImage = !entry.is_directory && IMAGE_EXTENSIONS.some((ext) => entry.name.toLowerCase().endsWith(ext))
                const interactive = entry.is_directory || isImage
                return (
                  <tr
                    key={entry.path}
                    tabIndex={interactive ? 0 : undefined}
                    onClick={() => handleEntryActivate(entry, isImage)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' || e.key === ' ') {
                        e.preventDefault()
                        handleEntryActivate(entry, isImage)
                      }
                    }}
                    className={`hover:bg-industrial-bg/20 transition-colors ${interactive ? 'cursor-pointer' : 'opacity-60'}`}
                  >
                    <td className="flex items-center gap-2 text-industrial-ink font-mono">
                      {entry.is_directory ? (
                        <Folder className="h-3.5 w-3.5 text-industrial-accent" aria-hidden="true" />
                      ) : (
                        <FileText className="h-3.5 w-3.5 text-industrial-ink-muted" aria-hidden="true" />
                      )}
                      <span className={isImage ? 'text-industrial-accent' : 'text-industrial-ink-muted'} title={entry.path}>
                        {entry.is_directory ? entry.name : entry.name.replace(/^.*[\\/]/, '')}
                      </span>
                    </td>
                    <td className="text-right text-[10px] text-industrial-ink-muted font-mono">
                      {entry.is_directory ? 'dir' : isImage ? 'image' : 'file'}
                    </td>
                    <td className="text-right text-[10px] text-industrial-ink-muted font-mono mono-digit">
                      {formatSize(entry.size)}
                    </td>
                    <td className="text-right text-[10px] text-industrial-ink-muted font-mono">
                      {entry.modified ?? '—'}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        )}
      </div>
    </div>
  )
}
