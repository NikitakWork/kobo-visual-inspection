"""KŌБО — демонстрационный интерфейс (Streamlit).

Запуск:
    streamlit run demo/streamlit_app.py
"""

from __future__ import annotations

import base64
import io
from pathlib import Path

import streamlit as st
import numpy as np
import cv2
from PIL import Image

# Добавляем корень проекта в путь, чтобы импортировать kobo.
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kobo.inference.predictor import PatchcorePredictor

ARTIFACTS_ROOT = "artifacts"
CATEGORY = "bottle"
IMAGE_SIZE = 256

st.set_page_config(page_title="KŌBО — Industrial Visual Inspection", layout="wide")

st.title("KŌBО — Industrial Visual Inspection")
st.caption("Unsupervised anomaly detection (PatchCore) · CPU inference · OpenCV preprocessing")


@st.cache_resource(show_spinner="Загрузка модели...")
def load_predictor():
    try:
        return PatchcorePredictor(
            category=CATEGORY,
            artifacts_root=ARTIFACTS_ROOT,
            image_size=IMAGE_SIZE,
            use_onnx=True,
        )
    except Exception as exc:  # noqa: BLE001
        st.error(f"Не удалось загрузить модель: {exc}")
        st.info(
            "Сначала запустите обучение: `uv run python src/kobo/training/train.py --category bottle`"
        )
        return None


predictor = load_predictor()

uploaded = st.file_uploader(
    "Загрузите изображение продукции (PNG, JPG, BMP, TIFF)",
    type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
)

col1, col2 = st.columns(2)

if uploaded is not None and predictor is not None:
    # Читаем файл.
    file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if img is None:
        st.error("Не удалось декодировать изображение.")
        st.stop()
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Сохраняем во временный файл для predictor.
    import tempfile

    tmp_dir = Path(tempfile.gettempdir()) / "kobo_demo"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = tmp_dir / f"demo_{uploaded.name}"
    cv2.imwrite(str(tmp_path), cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))

    result = predictor.predict(str(tmp_path))

    # Левая колонка — исходное.
    with col1:
        st.subheader("Исходное изображение")
        st.image(img_rgb, use_container_width=True)
        st.write(f"Размер: {img_rgb.shape[1]} x {img_rgb.shape[0]} px")

    # Правая колонка — результаты.
    with col2:
        st.subheader("Результат инспекции")
        if result.is_anomalous:
            st.error(f"🚨 DEFEKT — аномальный образец")
        else:
            st.success("✅ OK — нормальный образец")
        st.metric("Anomaly score", f"{result.anomaly_score:.4f}")
        st.metric("Порог", f"{result.threshold:.4f}")
        st.write(f"Найдено регионов: {len(result.regions)}")
        for i, r in enumerate(result.regions[:5], 1):
            st.write(f"{i}. x={r.x}, y={r.y}, w={r.width}, h={r.height}, score={r.score:.3f}")

    # Визуализации.
    st.subheader("Визуализация")
    from kobo.preprocessing.pipeline import make_heatmap, make_overlay, make_mask_visualization

    heatmap = make_heatmap(result.anomaly_map)
    overlay = make_overlay(img_rgb, result.anomaly_map)
    mask_vis = make_mask_visualization(result.binary_mask)

    v1, v2, v3 = st.columns(3)
    with v1:
        st.image(heatmap, caption="Anomaly heatmap", use_container_width=True)
    with v2:
        st.image(overlay, caption="Overlay", use_container_width=True)
    with v3:
        st.image(mask_vis, caption="Segmentation mask", use_container_width=True)

elif uploaded is not None and predictor is None:
    st.warning("Модель не загружена. Обучите модель или проверьте артефакты.")

else:
    st.info("Загрузите изображение для запуска инспекции.")

st.divider()
st.caption(
    "KŌБО — Industrial Visual Inspection System. "
    "Дефектный тип отображается как 'unknown_anomaly', так как модель обучалась "
    "только на нормальных образцах (без семантической классификации дефектов)."
)
