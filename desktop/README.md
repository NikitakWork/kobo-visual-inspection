# KŌBO — Industrial Visual Inspection Desktop Client

Desktop workstation UI for KŌBO PatchCore anomaly detection, built with Tauri 2.0, React, TypeScript, and Tailwind CSS.

## Features

- **Industrial Inspection Workstation**: High-contrast dark-graphite UI with instant `OK` / `NG` verdict, anomaly score, and threshold gauge (`τ`)
- **Quick Test Samples**: One-click inspection on bundled MVTec AD `bottle` samples (`good`, `broken_large`, `contamination`)
- **Side-by-Side Comparison**: `Original | Defect Map` viewports with `Overlay`, `Heatmap`, and `Mask` modes plus detected region coordinates
- **Threshold Calibration**: Override calibrated decision threshold or reset to model default
- **Session Telemetry & History**: Recent inspection log (`OK / NG`) and live latency/pass-rate dashboard
- **Multi-language Support**: English, Russian, Japanese

## Prerequisites

- Rust toolchain (`cargo`)
- Node.js 18+
- KŌBO FastAPI backend running on `http://127.0.0.1:8000`

## Running Locally (Backend + Desktop)

Terminal 1 — start the FastAPI inference server:
```bash
cd kobo-industrial-visual-inspection
.venv/bin/python -m uvicorn kobo.api.server:app --host 127.0.0.1 --port 8000
```

Terminal 2 — start the Tauri Desktop app (Vite runs on `http://localhost:5174`):
```bash
cd apps/kobo-desktop
npm install
npm run tauri dev
```

## Production Build

```bash
cd apps/kobo-desktop
npm run build
npm run tauri build
```

## License

MIT License — see [LICENSE](LICENSE).
