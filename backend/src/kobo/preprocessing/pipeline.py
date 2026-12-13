"""Предобработка изображений для KŌБО.

Ответственность:
  * загрузка и валидация входных файлов;
  * цветовое преобразование BGR <-> RGB;
  * ресайз и нормализация под вход модели;
  * подготовка тензора (CHW, float32, 0..1);
  * обратное отображение карты аномалий в координаты исходного изображения;
  * генерация визуализаций (heatmap, overlay, mask).

Все операции детерминированы при фиксированном размере и параметрах.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

logger = logging.getLogger("kobo.preprocessing")

# Поддерживаемые расширения изображений.
SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


class ImageValidationError(ValueError):
    """Входной файл не прошел валидацию (не изображение, битый, неверный формат)."""


@dataclass(frozen=True)
class ImageMeta:
    """Метаданные исходного изображения."""

    path: str
    width: int
    height: int
    channels: int
    size_bytes: int


@dataclass(frozen=True)
class PreprocessedImage:
    """Результат предобработки."""

    tensor: np.ndarray  # (C, H, W) float32 в диапазоне 0..1, нормализованное
    original: np.ndarray  # (H, W, C) uint8 RGB — исходное изображение
    meta: ImageMeta
    input_size: int  # размер, под который ресайзилось для модели


@dataclass(frozen=True)
class AnomalyRegion:
    """Обнаруженная аномальная область."""

    x: int
    y: int
    width: int
    height: int
    score: float


@dataclass(frozen=True)
class InferenceResult:
    """Итоговый результат инспекции одного изображения."""

    is_anomalous: bool
    anomaly_score: float
    threshold: float
    anomaly_map: np.ndarray  # (H, W) float32 в координатах исходного изображения
    binary_mask: np.ndarray  # (H, W) uint8 {0, 255}
    regions: list[AnomalyRegion]
    original_size: tuple[int, int]  # (width, height)


def validate_image_file(path: str | Path, max_file_size_bytes: int | None = None) -> ImageMeta:
    """Проверить, что путь указывает на валидное изображение.

    Проверяются: существование файла, допустимое расширение, размер,
    возможность декодирования OpenCV и непустота кадра.
    """
    path = Path(path)
    if not path.exists():
        raise ImageValidationError(f"Файл не найден: {path}")
    if not path.is_file():
        raise ImageValidationError(f"Путь не является файлом: {path}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ImageValidationError(
            f"Неподдерживаемое расширение '{ext}'. Допустимы: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    size_bytes = path.stat().st_size
    if max_file_size_bytes is not None and size_bytes > max_file_size_bytes:
        raise ImageValidationError(
            f"Файл слишком большой: {size_bytes} байт (лимит {max_file_size_bytes} байт)"
        )
    if size_bytes == 0:
        raise ImageValidationError(f"Пустой файл: {path}")

    # Пробная декодировка заголовка — отсекаем битые файлы без полной загрузки.
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ImageValidationError(f"Не удалось декодировать изображение: {path}")
    if img.size == 0:
        raise ImageValidationError(f"Изображение пустое после декодирования: {path}")

    if len(img.shape) == 2:
        height, width = img.shape
        channels = 1
    else:
        height, width, channels = img.shape

    return ImageMeta(
        path=str(path.resolve()),
        width=int(width),
        height=int(height),
        channels=int(channels),
        size_bytes=int(size_bytes),
    )


def load_image(
    path: str | Path, max_file_size_bytes: int | None = None
) -> tuple[np.ndarray, ImageMeta]:
    """Загрузить изображение и вернуть (RGB uint8, метаданные).

    OpenCV читает в BGR — сразу конвертируем в RGB, чтобы исключить ошибки каналов.
    """
    meta = validate_image_file(path, max_file_size_bytes)
    img_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ImageValidationError(f"Не удалось загрузить изображение: {path}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return img_rgb, meta


def _interpolation(name: str) -> int:
    table = {
        "nearest": cv2.INTER_NEAREST,
        "bilinear": cv2.INTER_LINEAR,
        "bicubic": cv2.INTER_CUBIC,
        "area": cv2.INTER_AREA,
    }
    if name not in table:
        raise ValueError(f"Неизвестная интерполяция: {name}")
    return table[name]


def resize_image(
    image: np.ndarray,
    size: int,
    interpolation: Literal["nearest", "bilinear", "bicubic", "area"] = "bilinear",
) -> np.ndarray:
    """Ресайз изображения в квадрат size x size (для подачи на вход модели)."""
    interp = _interpolation(interpolation)
    return cv2.resize(image, (size, size), interpolation=interp)


def normalize_image(image: np.ndarray, mean: list[float], std: list[float]) -> np.ndarray:
    """Нормализация в диапазон 0..1 со средним/стандартным отклонением каналов.

    Ожидается RGB uint8. Возвращает float32 (H, W, C).
    """
    img = image.astype(np.float32) / 255.0
    # Гарантируем 3-канальное RGB (защита от grayscale/RGBA входов)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    return (img - mean_arr) / std_arr


def to_tensor(image: np.ndarray) -> np.ndarray:
    """(H, W, C) float32 -> (C, H, W) float32."""
    return np.transpose(image, (2, 0, 1)).astype(np.float32)


class PreprocessingPipeline:
    """Конвейер предобработки: файл -> тензор для модели."""

    def __init__(
        self,
        image_size: int = 256,
        mean: list[float] | None = None,
        std: list[float] | None = None,
        interpolation: str = "bilinear",
        max_file_size_bytes: int | None = None,
    ) -> None:
        self.image_size = int(image_size)
        self.mean = list(mean) if mean is not None else [0.485, 0.456, 0.406]
        self.std = list(std) if std is not None else [0.229, 0.224, 0.225]
        self.interpolation = interpolation
        self.max_file_size_bytes = max_file_size_bytes
        logger.info(
            "PreprocessingPipeline: size=%s mean=%s std=%s interp=%s",
            self.image_size,
            self.mean,
            self.std,
            self.interpolation,
        )

    def run(self, path: str | Path) -> PreprocessedImage:
        img_rgb, meta = load_image(path, self.max_file_size_bytes)
        original = img_rgb
        resized = resize_image(img_rgb, self.image_size, self.interpolation)
        normalized = normalize_image(resized, self.mean, self.std)
        tensor = to_tensor(normalized)
        return PreprocessedImage(
            tensor=tensor,
            original=original,
            meta=meta,
            input_size=self.image_size,
        )

    def run_array(self, image_rgb: np.ndarray, meta: ImageMeta | None = None) -> PreprocessedImage:
        """То же, но из уже загруженного RGB/grayscale-массива (для API/демо)."""
        original = image_rgb
        resized = resize_image(image_rgb, self.image_size, self.interpolation)
        normalized = normalize_image(resized, self.mean, self.std)
        tensor = to_tensor(normalized)
        if meta is None:
            if original.ndim == 2:
                h, w = original.shape[:2]
                c = 1
            else:
                h, w, c = original.shape
            meta = ImageMeta(
                path="<array>",
                width=int(w),
                height=int(h),
                channels=int(c),
                size_bytes=-1,
            )
        return PreprocessedImage(
            tensor=tensor, original=original, meta=meta, input_size=self.image_size
        )


def resize_anomaly_map(anomaly_map: np.ndarray, target_size: tuple[int, int]) -> np.ndarray:
    """Восстановить карту аномалий в координаты исходного изображения.

    anomaly_map — (h, w) float32 (обычно размер выхода модели).
    target_size — (width, height) исходного изображения.
    Возвращает (height, width) float32.
    """
    width, height = int(target_size[0]), int(target_size[1])
    return cv2.resize(anomaly_map, (width, height), interpolation=cv2.INTER_LINEAR)


def threshold_map(anomaly_map: np.ndarray, threshold: float) -> np.ndarray:
    """Бинаризация карты аномалий: > threshold -> 255, иначе 0."""
    binary = (anomaly_map > threshold).astype(np.uint8) * 255
    return binary


def find_regions(
    binary_mask: np.ndarray,
    min_area: int = 20,
    top_k: int = 10,
    anomaly_map: np.ndarray | None = None,
) -> list[AnomalyRegion]:
    """Выделитьnected-компоненты на бинарной маске и вернуть регионы с скором.

    Координаты в системе исходного изображения (пиксели).
    """
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary_mask, connectivity=8
    )
    regions: list[AnomalyRegion] = []
    for label in range(1, num_labels):
        x, y, w, h, area = stats[label]
        if area < min_area:
            continue
        # Скор региона = максимум карты аномалий внутри компоненты.
        if anomaly_map is not None:
            comp_mask = labels == label
            region_score = float(np.max(anomaly_map[comp_mask])) if comp_mask.any() else 0.0
        else:
            region_score = float(area)
        regions.append(
            AnomalyRegion(x=int(x), y=int(y), width=int(w), height=int(h), score=region_score)
        )
    regions.sort(key=lambda r: r.score, reverse=True)
    return regions[:top_k]


def make_heatmap(anomaly_map: np.ndarray) -> np.ndarray:
    """Цветовая карта аномалий (uint8 RGB) для визуализации."""
    # Нормализуем 0..1 для стабильной палитры.
    am = anomaly_map.astype(np.float32)
    am_min, am_max = float(am.min()), float(am.max())
    if am_max - am_min > 1e-6:
        am = (am - am_min) / (am_max - am_min)
    else:
        am = np.zeros_like(am)
    am_uint8 = (am * 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(am_uint8, cv2.COLORMAP_JET)  # BGR
    heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    return heatmap_rgb


def make_overlay(
    original_rgb: np.ndarray,
    anomaly_map: np.ndarray,
    alpha: float = 0.5,
) -> np.ndarray:
    """Наложение heatmap на исходное изображение."""
    heatmap = make_heatmap(anomaly_map)
    heatmap = cv2.resize(
        heatmap, (original_rgb.shape[1], original_rgb.shape[0]), interpolation=cv2.INTER_LINEAR
    )
    overlay = cv2.addWeighted(original_rgb, 1.0 - alpha, heatmap, alpha, 0)
    return overlay


def make_mask_visualization(binary_mask: np.ndarray) -> np.ndarray:
    """Бинарная маска в виде RGB-изображения (белый = аномалия)."""
    mask_rgb = cv2.cvtColor(binary_mask, cv2.COLOR_GRAY2RGB)
    return mask_rgb
