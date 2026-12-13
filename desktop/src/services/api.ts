import { invoke, isTauri as tauriIsTauri } from '@tauri-apps/api/core'

/* ------------------------------------------------------------------ */
/* API contract types (mirror the KOBO FastAPI server)                 */
/* ------------------------------------------------------------------ */

export interface HealthResponse {
  status: 'ok' | 'degraded'
  model_loaded: boolean
  category: string
  model_version: string
  load_error: string | null
}

export interface ModelInfoResponse {
  model_version: string
  category: string
  model: string
  backbone: string | null
  layers: string[] | null
  image_size: number
  threshold: number
  threshold_source: string
  memory_bank_shape: [number, number] | null
  device: string
  onnx_export: boolean
  trained_at: string | null
}

export interface AnomalyRegion {
  x: number
  y: number
  width: number
  height: number
  score: number
}

export interface Visualizations {
  heatmap_url: string
  overlay_url: string
  mask_url: string
}

export interface InspectResponse {
  inspection_id: string
  status: 'completed' | 'failed'
  is_anomalous: boolean
  anomaly_score: number
  threshold: number
  product_category: string
  defect_type: string
  defect_type_source: string
  regions: AnomalyRegion[]
  visualizations: Visualizations
  inference_ms: number
  model_version: string
}

export interface FileEntry {
  name: string
  path: string
  is_directory: boolean
  size: number | null
  modified: string | null
}

export interface InspectionRecord {
  id: string
  fileName: string
  score: number
  threshold: number
  isAnomalous: boolean
  inferenceMs: number
  timestamp: string
}

/* ------------------------------------------------------------------ */
/* Errors                                                              */
/* ------------------------------------------------------------------ */

export class KoboApiError extends Error {
  constructor(public code: string, message: string, public status?: number) {
    super(message)
    this.name = 'KoboApiError'
  }
}

export const isApiError = (err: unknown): err is KoboApiError => err instanceof KoboApiError

const toKoboError = (err: unknown): KoboApiError => {
  if (err instanceof KoboApiError) return err
  if (err instanceof Error) {
    if (err.name === 'AbortError') {
      return new KoboApiError('aborted', err.message)
    }
    return new KoboApiError('unknown', err.message)
  }
  return new KoboApiError('unknown', String(err))
}

/* ------------------------------------------------------------------ */
/* Environment detection                                              */
/* ------------------------------------------------------------------ */

const API_BASE = (import.meta.env.VITE_KOBO_API_BASE || 'http://127.0.0.1:8000').replace(/\/+$/, '')

/** True when running inside a Tauri window (invoke available). */
export const isTauri = (): boolean => tauriIsTauri()

const normalizeAssetUrl = (url: string): string => (url.startsWith('/') ? `${API_BASE}${url}` : url)

const fetchJson = async <T>(path: string, init?: RequestInit): Promise<T> => {
  const res = await fetch(`${API_BASE}${path}`, init)
  if (!res.ok) {
    throw new KoboApiError('http_error', `HTTP ${res.status}`, res.status)
  }
  return res.json() as Promise<T>
}

/** Base64 encode without spreading bytes into function arguments (no stack limit). */
export const base64Encode = (bytes: Uint8Array): string => {
  const chunkSize = 4096
  let binary = ''
  for (let i = 0; i < bytes.length; i += chunkSize) {
    const end = Math.min(i + chunkSize, bytes.length)
    let chunk = ''
    for (let j = i; j < end; j++) {
      chunk += String.fromCharCode(bytes[j])
    }
    binary += chunk
  }
  return btoa(binary)
}

/* ------------------------------------------------------------------ */
/* API calls (Tauri invoke with direct-fetch fallback outside Tauri)   */
/* ------------------------------------------------------------------ */

export const koboHealth = async (signal?: AbortSignal): Promise<HealthResponse> => {
  try {
    if (isTauri()) {
      return await invoke<HealthResponse>('health')
    }
    const res = await fetch(`${API_BASE}/health`, { signal })
    if (!res.ok && res.status !== 503) {
      throw new KoboApiError('http_error', `HTTP ${res.status}`, res.status)
    }
    return (await res.json()) as HealthResponse
  } catch (err) {
    throw toKoboError(err)
  }
}

export const koboModelInfo = async (signal?: AbortSignal): Promise<ModelInfoResponse> => {
  try {
    if (isTauri()) {
      return await invoke<ModelInfoResponse>('model_info')
    }
    return await fetchJson<ModelInfoResponse>('/v1/model-info', { signal })
  } catch (err) {
    throw toKoboError(err)
  }
}

const buildInspectPath = (threshold?: number | null): string => {
  if (threshold !== undefined && threshold !== null && Number.isFinite(threshold) && threshold >= 0) {
    return `/v1/inspect?threshold=${encodeURIComponent(String(threshold))}`
  }
  return '/v1/inspect'
}

export const koboInspectImage = async (
  filePath: string,
  threshold?: number | null,
  signal?: AbortSignal,
): Promise<InspectResponse> => {
  try {
    if (signal?.aborted) {
      throw new KoboApiError('aborted', 'Inspection aborted.')
    }
    if (isTauri()) {
      const validThreshold =
        threshold !== undefined && threshold !== null && Number.isFinite(threshold) && threshold >= 0
          ? threshold
          : null
      const result = await invoke<InspectResponse>('inspect_image', {
        filePath,
        threshold: validThreshold,
      })
      if (signal?.aborted) {
        throw new KoboApiError('aborted', 'Inspection aborted.')
      }
      return result
    }
    throw new KoboApiError('no_tauri', 'Path inspection requires the Tauri desktop window.', 400)
  } catch (err) {
    throw toKoboError(err)
  }
}

export const koboInspectFile = async (
  file: File,
  threshold?: number | null,
  signal?: AbortSignal,
): Promise<InspectResponse> => {
  try {
    const formData = new FormData()
    formData.append('file', file, file.name)
    const res = await fetch(`${API_BASE}${buildInspectPath(threshold)}`, {
      method: 'POST',
      body: formData,
      signal,
    })
    if (!res.ok) {
      let detail = `HTTP ${res.status}`
      try {
        const body = (await res.json()) as { detail?: string }
        if (body.detail) detail = body.detail
      } catch {
        // ignore non-JSON error bodies
      }
      throw new KoboApiError('http_error', detail, res.status)
    }
    return (await res.json()) as InspectResponse
  } catch (err) {
    throw toKoboError(err)
  }
}

export const koboFetchAsset = async (url: string, signal?: AbortSignal): Promise<string> => {
  try {
    if (!url) {
      throw new KoboApiError('invalid_url', 'Empty asset URL')
    }
    const resolved = normalizeAssetUrl(url)
    if (isTauri()) {
      const base64 = await invoke<string>('fetch_asset', { url: resolved })
      return base64.startsWith('data:') ? base64 : `data:image/png;base64,${base64}`
    }
    // Non-Tauri fallback: only allow fetching from the configured local API server.
    let target: URL
    let base: URL
    try {
      target = new URL(resolved)
      base = new URL(API_BASE)
    } catch {
      throw new KoboApiError('invalid_url', `Invalid asset URL: ${url}`)
    }
    if (target.origin !== base.origin) {
      throw new KoboApiError(
        'blocked_url',
        `Asset fetch blocked: ${target.origin} does not match ${base.origin}`,
      )
    }
    const res = await fetch(resolved, { signal })
    if (!res.ok) throw new KoboApiError('http_error', `HTTP ${res.status}`, res.status)
    const bytes = await res.arrayBuffer()
    return `data:image/png;base64,${base64Encode(new Uint8Array(bytes))}`
  } catch (err) {
    throw toKoboError(err)
  }
}

export const koboReadDir = async (dirPath: string): Promise<FileEntry[]> => {
  try {
    if (isTauri()) {
      return await invoke<FileEntry[]>('read_dir', { dirPath })
    }
    throw new KoboApiError('no_tauri', 'File browser requires the Tauri desktop window.', 400)
  } catch (err) {
    throw toKoboError(err)
  }
}

export const koboDefaultDir = async (): Promise<string> => {
  try {
    if (isTauri()) {
      return await invoke<string>('default_dir')
    }
    throw new KoboApiError('no_tauri', 'Default directory requires the Tauri desktop window.', 400)
  } catch (err) {
    throw toKoboError(err)
  }
}
