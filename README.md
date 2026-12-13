# KŌBO — Industrial Visual Inspection

Unsupervised visual anomaly detection for manufacturing quality control. KŌBO trains only on normal part images using PatchCore, runs local CPU inference via ONNX Runtime, and presents `OK` / `NG` verdicts with pixel-level defect heatmaps in a Tauri desktop workstation.

![Demo](docs/demo.gif)

**[Watch Full HD Demo (1080p60 MP4)](https://github.com/NikitakWork/kobo-visual-inspection/releases/download/v1.0.0/kobo-visual-inspection-demo.mp4)** · [Desktop Preview](docs/preview.png)

---

## Key Capabilities

- **Instant `OK` / `NG` Verdict & Threshold Gauge**: Displays the anomaly score against the calibrated decision threshold (`τ`) with margin/overage calculation and optional runtime threshold override.
- **Side-by-Side Defect Localization**: Compares `Original | Defect Map` with one-click switching between `Overlay`, `Heatmap`, and binary `Mask` views plus connected-component region coordinates.
- **One-Click Test Samples & File Inspection**: Bundled MVTec AD `bottle` samples (`good`, `broken_large`, `contamination`) alongside drag-and-drop and native file dialog upload.
- **Local CPU Inference (ONNX Runtime)**: Runs ResNet50 feature extraction in ONNX (`CPUExecutionProvider`) and nearest-neighbor memory bank scoring in NumPy/OpenCV with no GPU or cloud dependency.
- **Session Telemetry & Multi-Language UI**: Tracks recent inspections (`OK / NG` tally), pass rate, and inference latency across English, Russian, and Japanese interfaces.

---

## Architecture & Tech Stack

```mermaid
flowchart LR
    A["Desktop UI (Tauri 2.0 + React)"] -->|"POST /v1/inspect"| B["FastAPI Server (127.0.0.1:8000)"]
    B --> C["ONNX Runtime (ResNet50)"]
    C --> D["Memory Bank (.npy) + NN Scoring"]
    D --> E["OpenCV Heatmap / Overlay / Mask"]
    E -->|"JSON + /artifacts/*.png"| A
```

- **Backend (`backend/`)**: Python 3.12, FastAPI, Uvicorn, ONNX Runtime, OpenCV, NumPy, PyTorch / Anomalib (training & export), `uv`.
- **Desktop (`desktop/`)**: Tauri 2.0 (Rust), React 18, TypeScript, Tailwind CSS, Vite, `i18next`.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full layout and endpoint table.

---

## Quick Start

### 1. Download Pretrained Artifacts (`bottle`)

Download `kobo-bottle-artifacts.tar.gz` from [Release v1.0.0](https://github.com/NikitakWork/kobo-visual-inspection/releases/tag/v1.0.0) and extract it into `backend/artifacts/`:

```bash
mkdir -p backend/artifacts
curl -L -o /tmp/kobo-bottle-artifacts.tar.gz \
  https://github.com/NikitakWork/kobo-visual-inspection/releases/download/v1.0.0/kobo-bottle-artifacts.tar.gz
tar -xzf /tmp/kobo-bottle-artifacts.tar.gz -C backend/artifacts
```

### 2. Start the FastAPI Inference Backend

```bash
cd backend
uv sync
uv run uvicorn kobo.api.server:app --host 127.0.0.1 --port 8000
```

Verify readiness: `curl http://127.0.0.1:8000/health`

### 3. Start the Tauri Desktop Workstation

```bash
cd desktop
npm install
npm run tauri dev
```

*(For web-only preview without the native Tauri window, run `npm run dev` and open `http://localhost:5174`.)*

---

## Scope & Engineering Notes

- **Current Model Scope**: Trained and calibrated on a single MVTec AD category (`bottle`, `256×256` input, `resnet50` `layer2` + `layer3`, memory bank `19353 × 1536`, calibrated threshold `τ = 20.5000`).
- **Deterministic Pipeline**: Anomaly scoring and region extraction are purely geometric/statistical (PatchCore memory bank + connected components) — no generative AI or LLM is used in the inspection loop.
- **Prototype Boundaries**: Designed as a local single-station workstation (`127.0.0.1:8000`); API authentication, multi-camera PLC triggers, and semantic defect classification (`defect_type` returns `unknown_anomaly` for `NG` parts) are not implemented.
