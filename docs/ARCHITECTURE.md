# Architecture Overview

## Repository Layout

```text
kobo-visual-inspection/
├── backend/                  # Python FastAPI + PatchCore ONNX inference service
│   ├── configs/              # Model, inference, and dataset YAML configs
│   ├── scripts/              # Dataset download, evaluation, and benchmark scripts
│   ├── src/kobo/
│   │   ├── api/server.py     # FastAPI app (/health, /v1/model-info, /v1/inspect, /artifacts/*)
│   │   ├── inference/        # PatchcorePredictor (ONNX Runtime + NumPy NN scoring)
│   │   ├── preprocessing/    # Image normalization, heatmap, overlay, and mask generation
│   │   ├── evaluation/       # AUROC / F1 / threshold calibration metrics
│   │   └── training/         # Anomalib PatchCore training & ONNX export
│   ├── tests/                # Unit & integration test suite (38 tests)
│   └── pyproject.toml        # Python 3.12 dependencies (uv)
├── desktop/                  # Tauri 2.0 + React + TypeScript desktop workstation
│   ├── public/samples/       # Bundled MVTec AD bottle test samples (OK & NG)
│   ├── src/components/       # InspectView, Dashboard, FileBrowser, Layout
│   ├── src/services/api.ts   # Tauri IPC + HTTP fallback client
│   └── src-tauri/src/main.rs # Rust Tauri proxy & path-validated file commands
└── docs/
    ├── ARCHITECTURE.md
    ├── demo.gif
    └── preview.png
```

## Key API Endpoints & Tauri Commands

| Layer | Endpoint / Command | Purpose |
| :--- | :--- | :--- |
| FastAPI | `GET /health` | Service readiness and model load status |
| FastAPI | `GET /v1/model-info` | Active model, backbone, calibrated threshold `τ`, memory bank shape |
| FastAPI | `POST /v1/inspect` | Multipart image upload → `OK`/`NG` verdict, score, regions, visualization URLs |
| FastAPI | `GET /artifacts/{id}/{file}` | Serves generated `overlay.png`, `heatmap.png`, and `mask.png` |
| Tauri IPC | `inspect_image`, `health`, `model_info`, `fetch_asset` | Local Rust proxy to `127.0.0.1:8000` with allow-listed path validation |

## Data Flow

1. Operator selects a quick sample or uploads an image in `desktop/`.
2. Tauri / browser sends the image to `POST /v1/inspect` on `127.0.0.1:8000`.
3. `PatchcorePredictor` extracts `layer2` + `layer3` features via ONNX Runtime (`resnet50`, `256×256`), computes nearest-neighbor distances against `memory_bank.npy`, and compares the image-level score against threshold `τ`.
4. OpenCV postprocessing generates `overlay.png`, `heatmap.png`, `mask.png`, and connected-component bounding boxes.
5. `InspectView` renders the `OK` / `NG` verdict, threshold gauge, and side-by-side `Original | Defect Map` comparison.
