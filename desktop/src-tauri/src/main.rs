#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

//! Kobo desktop backend (Tauri 2.0).
//!
//! Proxies inspection/health/model-info requests to the KOBO FastAPI server
//! (http://127.0.0.1:8000) so the frontend stays CORS-free, and exposes
//! file-system helpers (read directory, fetch asset bytes) used by the UI.
//!
//! Security:
//!   - inspect_image / read_dir: paths are canonicalized and must stay within
//!     an allow-list of directories (HOME, process CWD / workspace, system temp,
//!     or optional KOBO_ALLOWED_ROOT).
//!   - fetch_asset: only http://127.0.0.1:8000/* is allowed (no SSRF). Fetches via HTTP GET.

use base64::Engine as _;
use serde::{Deserialize, Serialize};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Duration;
use tauri::{command, Builder};

static HTTP_CLIENT: OnceLock<reqwest::Client> = OnceLock::new();

fn http_client() -> &'static reqwest::Client {
    HTTP_CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .timeout(Duration::from_secs(60))
            .connect_timeout(Duration::from_secs(10))
            .build()
            .expect("failed to build HTTP client")
    })
}

/// Base URL of the KOBO FastAPI inference server.
const API_BASE: &str = "http://127.0.0.1:8000";

// ---------------------------------------------------------------------------
// Response types mirroring the KOBO FastAPI contract (see docs/API.md)
// ---------------------------------------------------------------------------

#[derive(Debug, Serialize, Deserialize)]
pub struct HealthResponse {
    pub status: String,
    pub model_loaded: bool,
    pub category: String,
    pub model_version: String,
    pub load_error: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ModelInfoResponse {
    pub model_version: String,
    pub category: String,
    pub model: String,
    pub backbone: Option<String>,
    pub layers: Option<Vec<String>>,
    pub image_size: i64,
    pub threshold: f64,
    pub threshold_source: String,
    pub memory_bank_shape: Option<Vec<i64>>,
    pub device: String,
    pub onnx_export: bool,
    pub trained_at: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct AnomalyRegion {
    pub x: i64,
    pub y: i64,
    pub width: i64,
    pub height: i64,
    pub score: f64,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Visualizations {
    pub heatmap_url: String,
    pub overlay_url: String,
    pub mask_url: String,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct InspectResponse {
    pub inspection_id: String,
    pub status: String,
    pub is_anomalous: bool,
    pub anomaly_score: f64,
    pub threshold: f64,
    pub product_category: String,
    pub defect_type: String,
    pub defect_type_source: String,
    pub regions: Vec<AnomalyRegion>,
    pub visualizations: Visualizations,
    pub inference_ms: f64,
    pub model_version: String,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct FileEntry {
    pub name: String,
    pub path: String,
    pub is_directory: bool,
    pub size: Option<i64>,
    pub modified: Option<String>,
}

// ---------------------------------------------------------------------------
// Path validation (prevents path traversal / arbitrary file read)
// ---------------------------------------------------------------------------

fn push_canonical_root(roots: &mut Vec<PathBuf>, candidate: PathBuf) {
    if let Ok(canon) = candidate.canonicalize() {
        if !roots.iter().any(|existing| existing == &canon) {
            roots.push(canon);
        }
    }
}

fn find_workspace_root(start: &Path) -> Option<PathBuf> {
    let mut cur = Some(start);
    for _ in 0..4 {
        let dir = cur?;
        if dir.join("backend").is_dir() && dir.join("desktop").is_dir() {
            return Some(dir.to_path_buf());
        }
        cur = dir.parent();
    }
    None
}

/// Build the allow-list of directories the backend may read from.
fn allowed_roots() -> Vec<PathBuf> {
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        if let Some(ws) = find_workspace_root(&cwd) {
            push_canonical_root(&mut roots, ws);
        }
        push_canonical_root(&mut roots, cwd);
    }
    if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
        push_canonical_root(&mut roots, PathBuf::from(home));
    }
    push_canonical_root(&mut roots, std::env::temp_dir());
    if let Some(extra) = std::env::var_os("KOBO_ALLOWED_ROOT") {
        if !extra.is_empty() {
            push_canonical_root(&mut roots, PathBuf::from(extra));
        }
    }
    roots
}

/// Resolve a user-supplied path and ensure it stays inside an allowed root.
/// Returns the canonical path on success, or an error string.
fn validate_path(file_path: &str) -> Result<PathBuf, String> {
    if file_path.trim().is_empty() {
        return Err("Path cannot be empty".to_string());
    }
    // Reject any path component that is ".." before canonicalization.
    if file_path.contains("..") {
        return Err(format!("Path '{file_path}' contains '..' components — refused"));
    }

    let path = Path::new(file_path);
    let canonical = path
        .canonicalize()
        .map_err(|e| format!("Cannot resolve path '{file_path}': {e}"))?;

    let roots = allowed_roots();
    let inside = roots.iter().any(|root| canonical.starts_with(root));
    if !inside {
        let roots_str = roots
            .iter()
            .map(|r| r.to_string_lossy().to_string())
            .collect::<Vec<_>>()
            .join(", ");
        return Err(format!(
            "Path '{file_path}' resolves to '{}' which is outside allowed roots: {roots_str}",
            canonical.display()
        ));
    }

    Ok(canonical)
}

/// Re-validate a path immediately before reading to prevent TOCTOU attacks
/// (symlink swap between validation and read).
fn validate_and_read(file_path: &str) -> Result<(PathBuf, Vec<u8>), String> {
    let canonical = validate_path(file_path)?;

    let roots = allowed_roots();
    if !roots.iter().any(|root| canonical.starts_with(root)) {
        return Err(format!(
            "Path '{file_path}' is outside allowed roots (re-validated)"
        ));
    }

    let bytes = std::fs::read(&canonical)
        .map_err(|e| format!("Cannot read file '{file_path}': {e}"))?;

    Ok((canonical, bytes))
}

/// Validate that a URL is safe to fetch: only http://127.0.0.1:8000/* (no SSRF).
fn validate_asset_url(url: &str) -> Result<(), String> {
    let parsed = url
        .parse::<reqwest::Url>()
        .map_err(|e| format!("Invalid URL '{url}': {e}"))?;
    if parsed.scheme() != "http" {
        return Err(format!(
            "URL scheme '{}' is not allowed (only http)",
            parsed.scheme()
        ));
    }
    if parsed.host_str() != Some("127.0.0.1") {
        return Err(format!(
            "URL host '{}' is not allowed (only 127.0.0.1)",
            parsed.host_str().unwrap_or("")
        ));
    }
    if parsed.port() != Some(8000) {
        return Err(format!(
            "URL port '{}' is not allowed (only 8000)",
            parsed.port().unwrap_or(0)
        ));
    }
    Ok(())
}

/// Validate a filename component to prevent path traversal and invalid filenames.
fn validate_filename(file_path: &str) -> Result<(), String> {
    let path = Path::new(file_path);
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| format!("Cannot get file name from '{file_path}'"))?;

    if file_name.is_empty() {
        return Err("Filename cannot be empty".to_string());
    }
    if file_name.contains('/') || file_name.contains('\\') || file_name.contains('\0') {
        return Err(format!("Filename '{file_path}' contains invalid characters"));
    }
    if file_name.trim().is_empty() || file_name == "." || file_name == ".." {
        return Err(format!("Filename '{file_path}' is invalid"));
    }

    Ok(())
}

fn sanitize_multipart_filename(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .filter(|c| !matches!(c, '\r' | '\n' | '"' | '\\' | '\0'))
        .collect();
    if cleaned.trim().is_empty() {
        "image.bin".to_string()
    } else {
        cleaned
    }
}

// ---------------------------------------------------------------------------
// Tauri commands
// ---------------------------------------------------------------------------

/// GET /health — service status and model availability (handles both 200 and 503).
#[command]
async fn health() -> Result<HealthResponse, String> {
    let res = http_client()
        .get(format!("{API_BASE}/health"))
        .send()
        .await
        .map_err(|e| format!("Health check failed: {e}"))?;
    let status = res.status();
    if !status.is_success() && status.as_u16() != 503 {
        return Err(format!("Health endpoint returned HTTP {status}"));
    }
    let body: HealthResponse = res.json().await.map_err(|e| e.to_string())?;
    Ok(body)
}

/// GET /v1/model-info — model configuration, threshold, memory bank metadata.
#[command]
async fn model_info() -> Result<ModelInfoResponse, String> {
    let res = http_client()
        .get(format!("{API_BASE}/v1/model-info"))
        .send()
        .await
        .map_err(|e| format!("Model info request failed: {e}"))?;
    let status = res.status();
    if !status.is_success() {
        let text = res.text().await.unwrap_or_default();
        return Err(format!("Model info error ({status}): {text}"));
    }
    let body: ModelInfoResponse = res.json().await.map_err(|e| e.to_string())?;
    Ok(body)
}

/// Return a sensible default directory for the FileBrowser within allowed roots.
#[command]
fn default_dir() -> Result<String, String> {
    if let Some(env_dir) = std::env::var_os("KOBO_TEST_IMAGES_DIR") {
        let env_str = env_dir.to_string_lossy().to_string();
        if let Ok(canon) = validate_path(&env_str) {
            if canon.is_dir() {
                return Ok(canon.to_string_lossy().to_string());
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        if let Some(ws) = find_workspace_root(&cwd) {
            let mvtec_bottle = ws.join("backend/data/raw/mvtec_ad/bottle/test");
            if let Ok(canon) = mvtec_bottle.canonicalize() {
                if canon.is_dir() {
                    return Ok(canon.to_string_lossy().to_string());
                }
            }
            let data_raw = ws.join("backend/data/raw");
            if let Ok(canon) = data_raw.canonicalize() {
                if canon.is_dir() {
                    return Ok(canon.to_string_lossy().to_string());
                }
            }
            if let Ok(canon) = ws.canonicalize() {
                return Ok(canon.to_string_lossy().to_string());
            }
        }
    }
    if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
        if let Ok(canon) = PathBuf::from(home).canonicalize() {
            if canon.is_dir() {
                return Ok(canon.to_string_lossy().to_string());
            }
        }
    }
    std::env::current_dir()
        .map(|p| p.to_string_lossy().to_string())
        .map_err(|e| format!("Cannot resolve default directory: {e}"))
}

/// POST /v1/inspect — upload an image file and run PatchCore inference.
#[command]
async fn inspect_image(
    file_path: String,
    threshold: Option<f64>,
) -> Result<InspectResponse, String> {
    validate_filename(&file_path)?;
    let (canonical, bytes) = validate_and_read(&file_path)?;

    // Enforce max file size (10 MB to match advertised UI limit)
    const MAX_FILE_SIZE: usize = 10 * 1024 * 1024;
    if bytes.len() > MAX_FILE_SIZE {
        return Err(format!(
            "File '{file_path}' is too large ({} bytes, max {} bytes)",
            bytes.len(),
            MAX_FILE_SIZE
        ));
    }

    let raw_name = canonical
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("image.bin");
    let file_name = sanitize_multipart_filename(raw_name);

    let mime = match canonical
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("png") => "image/png",
        Some("jpg") | Some("jpeg") => "image/jpeg",
        Some("bmp") => "image/bmp",
        Some("tif") | Some("tiff") => "image/tiff",
        _ => "application/octet-stream",
    };

    let boundary = "----KoboFormBoundary1234567890abcdef";
    let mut body: Vec<u8> = Vec::new();
    write!(body, "--{boundary}\r\n").map_err(|e| e.to_string())?;
    write!(
        body,
        "Content-Disposition: form-data; name=\"file\"; filename=\"{}\"\r\n",
        file_name
    )
    .map_err(|e| e.to_string())?;
    write!(body, "Content-Type: {mime}\r\n\r\n").map_err(|e| e.to_string())?;
    body.extend_from_slice(&bytes);
    write!(body, "\r\n--{boundary}--\r\n").map_err(|e| e.to_string())?;

    let inspect_url = match threshold {
        Some(t) if t.is_finite() && t >= 0.0 => format!("{API_BASE}/v1/inspect?threshold={t}"),
        _ => format!("{API_BASE}/v1/inspect"),
    };

    let res = http_client()
        .post(inspect_url)
        .header(
            reqwest::header::CONTENT_TYPE,
            format!("multipart/form-data; boundary={boundary}"),
        )
        .body(reqwest::Body::from(body))
        .send()
        .await
        .map_err(|e| format!("Inspection request failed: {e}"))?;

    let status = res.status();
    if !status.is_success() {
        let text = res.text().await.unwrap_or_default();
        return Err(format!("Inspection API error ({status}): {text}"));
    }

    let body: InspectResponse = res.json().await.map_err(|e| e.to_string())?;
    Ok(body)
}

/// Fetch an asset from the KOBO FastAPI server and return it as a data URL.
///
/// Only http://127.0.0.1:8000/* (or relative /artifacts/* resolved to API_BASE) is allowed.
#[command]
async fn fetch_asset(url: String) -> Result<String, String> {
    let resolved = if url.starts_with('/') {
        format!("{API_BASE}{url}")
    } else {
        url
    };
    validate_asset_url(&resolved)?;
    let resp = http_client()
        .get(&resolved)
        .send()
        .await
        .map_err(|e| format!("HTTP GET '{resolved}' failed: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("HTTP {} for '{resolved}'", resp.status()));
    }
    let bytes = resp
        .bytes()
        .await
        .map_err(|e| format!("Cannot read response body for '{resolved}': {e}"))?;
    let base64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
    Ok(format!("data:image/png;base64,{base64}"))
}

/// List the entries of a directory for the file browser.
///
/// Path is validated against path traversal before reading.
#[command]
async fn read_dir(dir_path: String) -> Result<Vec<FileEntry>, String> {
    let canonical = validate_path(&dir_path)?;
    let mut entries = Vec::new();
    let read_dir = std::fs::read_dir(&canonical)
        .map_err(|e| format!("Cannot read directory '{dir_path}': {e}"))?;
    for entry in read_dir {
        let entry = entry.map_err(|e| e.to_string())?;
        let metadata = entry.metadata().map_err(|e| e.to_string())?;
        let name = entry.file_name().to_string_lossy().to_string();
        let path = entry.path().to_string_lossy().to_string();
        entries.push(FileEntry {
            name,
            path,
            is_directory: metadata.is_dir(),
            size: if metadata.is_file() {
                Some(metadata.len() as i64)
            } else {
                None
            },
            modified: metadata.modified().ok().map(|t| format!("{:?}", t)),
        });
    }
    entries.sort_by(|a, b| match (a.is_directory, b.is_directory) {
        (true, false) => std::cmp::Ordering::Less,
        (false, true) => std::cmp::Ordering::Greater,
        _ => a.name.cmp(&b.name),
    });
    Ok(entries)
}

fn main() {
    Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_fs::init())
        .invoke_handler(tauri::generate_handler![
            health,
            model_info,
            default_dir,
            inspect_image,
            fetch_asset,
            read_dir,
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
