"""KŌБО Production API — FastAPI.

Endpoints:
  GET  /health                    — состояние сервиса и доступности модели.
  GET  /v1/model-info             — информация о модели, версии, категории, конфиге.
  POST /v1/inspect                — загрузка изображения -> результат инспекции.
  GET  /artifacts/{path:path}     — отдача сгенерированных визуализаций.

Модель загружается ОДИН РАЗ при старте сервиса (не на каждый запрос).
"""

from __future__ import annotations

import logging
import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from kobo.inference.predictor import InferenceResult, PatchcorePredictor
from kobo.preprocessing.pipeline import (
    make_heatmap,
    make_mask_visualization,
    make_overlay,
)

logger = logging.getLogger("kobo.api")

# ---------- Конфигурация ----------
PROJECT_ROOT = Path(__file__).resolve().parents[3]
ARTIFACTS_ROOT = Path(os.environ.get("KOBO_ARTIFACTS_ROOT", str(PROJECT_ROOT / "artifacts")))
VISUALIZATIONS_DIR = ARTIFACTS_ROOT / "metadata" / "visualizations"
CATEGORY = os.environ.get("KOBO_CATEGORY", "bottle")
IMAGE_SIZE = int(os.environ.get("KOBO_IMAGE_SIZE", "256"))
THRESHOLD = (
    float(os.environ.get("KOBO_THRESHOLD", "0")) if os.environ.get("KOBO_THRESHOLD") else None
)
MAX_FILE_SIZE_BYTES = int(os.environ.get("KOBO_MAX_FILE_SIZE", "10485760"))  # 10 MB
VIS_TTL_SECONDS = int(os.environ.get("KOBO_VIS_TTL_SECONDS", "3600"))
VIS_MAX_DIRS = int(os.environ.get("KOBO_VIS_MAX_DIRS", "200"))
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

DEFAULT_CORS_ORIGINS = [
    "http://localhost:5174",
    "http://127.0.0.1:5174",
    "tauri://localhost",
    "http://tauri.localhost",
]
_extra_origins = [
    o.strip() for o in os.environ.get("KOBO_CORS_ORIGINS", "").split(",") if o.strip()
]
CORS_ORIGINS = list(dict.fromkeys([*DEFAULT_CORS_ORIGINS, *_extra_origins]))

MODEL_VERSION = "1.0.0"

# ---------- Глобальное состояние (загружается при старте) ----------
predictor: PatchcorePredictor | None = None
model_loaded = False
load_error: str | None = None


def _init_predictor() -> None:
    global predictor, model_loaded, load_error
    try:
        predictor = PatchcorePredictor(
            category=CATEGORY,
            artifacts_root=str(ARTIFACTS_ROOT),
            image_size=IMAGE_SIZE,
            threshold=THRESHOLD,
            use_onnx=True,
        )
        model_loaded = True
        load_error = None
        logger.info(
            "Модель загружена при старте: категория=%s, порог=%s", CATEGORY, predictor.threshold
        )
    except Exception as exc:  # noqa: BLE001
        load_error = str(exc)
        model_loaded = False
        logger.exception("Не удалось загрузить модель при старте: %s", exc)


# ---------- FastAPI приложение ----------
app = FastAPI(
    title="KŌBО — Industrial Visual Inspection API",
    description="REST API для обнаружения аномалий на производственных изображениях.",
    version=MODEL_VERSION,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

# Загружаем модель при импорте модуля (старте сервиса).
_init_predictor()

# Каталог визуализаций.
VISUALIZATIONS_DIR.mkdir(parents=True, exist_ok=True)


def _safe_artifact_path(requested: str) -> Path:
    """Вернуть безопасный путь к артефакту внутри VISUALIZATIONS_DIR."""
    vis_root = VISUALIZATIONS_DIR.resolve()
    candidate = (VISUALIZATIONS_DIR / Path(requested)).resolve()
    if vis_root not in candidate.parents and candidate != vis_root:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Запрошенный путь выходит за пределы каталога артефактов.",
        )
    return candidate


@app.get("/artifacts/{path:path}")
async def get_artifact(path: str) -> FileResponse:
    file_path = _safe_artifact_path(path)
    if not file_path.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Артефакт не найден.")
    return FileResponse(file_path)


# ---------- Вспомогательные ----------
def _validate_upload(file: UploadFile) -> None:
    if not file.filename:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Имя файла пустое.")
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Неподдерживаемое расширение '{ext}'. Допустимы: {sorted(ALLOWED_EXTENSIONS)}",
        )


async def _read_and_validate(file: UploadFile) -> np.ndarray:
    """Прочитать файл, проверить размер и декодировать в RGB."""
    content = await file.read()
    if len(content) == 0:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Пустой файл.")
    if len(content) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Файл слишком большой ({len(content)} байт, лимит {MAX_FILE_SIZE_BYTES} байт).",
        )

    import cv2

    nparr = np.frombuffer(content, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Не удалось декодировать изображение.",
        )
    max_pixels = int(os.environ.get("KOBO_MAX_PIXELS", "16777216"))  # 4096x4096 по умолчанию
    if img.shape[0] * img.shape[1] > max_pixels:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Изображение слишком большое: {img.shape[1]}x{img.shape[0]}, максимум {max_pixels} пикселей.",
        )
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img_rgb


def _cleanup_old_visualizations(exclude_id: str | None = None) -> None:
    """Удалить устаревшие каталоги визуализаций по TTL и лимиту количества."""
    if not VISUALIZATIONS_DIR.exists():
        return
    now = time.time()
    dirs: list[tuple[float, Path]] = []
    for entry in VISUALIZATIONS_DIR.iterdir():
        if not entry.is_dir():
            continue
        if exclude_id is not None and entry.name == exclude_id:
            continue
        try:
            mtime = entry.stat().st_mtime
        except OSError:
            continue
        if VIS_TTL_SECONDS > 0 and (now - mtime) > VIS_TTL_SECONDS:
            shutil.rmtree(entry, ignore_errors=True)
        else:
            dirs.append((mtime, entry))

    if VIS_MAX_DIRS > 0 and len(dirs) > VIS_MAX_DIRS:
        dirs.sort(key=lambda item: item[0])
        excess = len(dirs) - VIS_MAX_DIRS
        for _mtime, old_dir in dirs[:excess]:
            shutil.rmtree(old_dir, ignore_errors=True)


def _save_visualization(
    inspection_id: str,
    original_rgb: np.ndarray,
    result: InferenceResult,
) -> dict[str, str]:
    """Сохранить heatmap, overlay, mask и вернуть URL."""
    _cleanup_old_visualizations(exclude_id=inspection_id)

    out_dir = VISUALIZATIONS_DIR / inspection_id
    out_dir.mkdir(parents=True, exist_ok=True)

    heatmap = make_heatmap(result.anomaly_map)
    overlay = make_overlay(original_rgb, result.anomaly_map)
    mask_vis = make_mask_visualization(result.binary_mask)

    heatmap_path = out_dir / "heatmap.png"
    overlay_path = out_dir / "overlay.png"
    mask_path = out_dir / "mask.png"

    import cv2

    cv2.imwrite(str(heatmap_path), cv2.cvtColor(heatmap, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(overlay_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(mask_path), mask_vis)

    return {
        "heatmap_url": f"/artifacts/{inspection_id}/heatmap.png",
        "overlay_url": f"/artifacts/{inspection_id}/overlay.png",
        "mask_url": f"/artifacts/{inspection_id}/mask.png",
    }


def _result_to_regions(result: InferenceResult) -> list[dict[str, Any]]:
    return [
        {"x": r.x, "y": r.y, "width": r.width, "height": r.height, "score": r.score}
        for r in result.regions
    ]


# ---------- Endpoints ----------
@app.get("/health", tags=["Service"])
def health() -> JSONResponse:
    payload = {
        "status": "ok" if model_loaded else "degraded",
        "model_loaded": model_loaded,
        "category": CATEGORY,
        "model_version": MODEL_VERSION,
        "load_error": load_error,
    }
    code = status.HTTP_200_OK if model_loaded else status.HTTP_503_SERVICE_UNAVAILABLE
    return JSONResponse(status_code=code, content=payload)


@app.get("/v1/model-info", tags=["Service"])
def model_info() -> dict[str, Any]:
    if not model_loaded or predictor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Модель не загружена."
        )
    metadata = predictor.metadata
    return {
        "model_version": MODEL_VERSION,
        "category": CATEGORY,
        "model": metadata.get("model", "patchcore"),
        "backbone": metadata.get("backbone"),
        "layers": metadata.get("layers"),
        "image_size": metadata.get("image_size", IMAGE_SIZE),
        "threshold": predictor.threshold,
        "threshold_source": metadata.get("threshold_method", "val_percentile"),
        "memory_bank_shape": metadata.get("memory_bank_shape"),
        "device": "cpu",
        "onnx_export": bool(metadata.get("onnx_path")),
        "trained_at": metadata.get("trained_at"),
    }


@app.post("/v1/inspect", tags=["Inspection"])
async def inspect(
    file: UploadFile = File(...),
    threshold: float | None = Query(default=None, ge=0.0),
) -> JSONResponse:
    if not model_loaded or predictor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Модель не загружена. Проверьте /health.",
        )

    _validate_upload(file)
    img_rgb = await _read_and_validate(file)

    inspection_id = str(uuid.uuid4())
    t0 = time.perf_counter()

    try:
        result = predictor.predict_from_array(img_rgb, threshold=threshold)
        inference_ms = (time.perf_counter() - t0) * 1000.0

        # Дефектный тип: пока без семантического классификатора -> unknown_anomaly.
        defect_type = "unknown_anomaly" if result.is_anomalous else "normal"
        defect_type_source = "not_classified"

        vis = _save_visualization(inspection_id, img_rgb, result)

        response = {
            "inspection_id": inspection_id,
            "status": "completed",
            "is_anomalous": result.is_anomalous,
            "anomaly_score": round(float(result.anomaly_score), 6),
            "threshold": round(float(result.threshold), 6),
            "product_category": CATEGORY,
            "defect_type": defect_type,
            "defect_type_source": defect_type_source,
            "regions": _result_to_regions(result),
            "visualizations": vis,
            "inference_ms": round(inference_ms, 2),
            "model_version": MODEL_VERSION,
        }
        return JSONResponse(content=response)

    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.exception("Ошибка инференса: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Внутренняя ошибка сервера при инференсе",
        )


def main() -> None:
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
