"""Оценка качества модели anomaly detection.

Метрики:
  * Image-level: AUROC, Precision, Recall, F1 (при зафиксированном пороге).
  * Pixel-level: AUROC, Precision, Recall, F1 (при зафиксированном пороге).

Порог определяется на ВАЛИДАЦИОННОЙ выборке (нормальные образы), НЕ на тестовой.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    confusion_matrix,
)

logger = logging.getLogger("kobo.evaluation")


@dataclass
class ImageLevelMetrics:
    image_auroc: float | None
    precision: float | None
    recall: float | None
    f1: float | None
    threshold: float
    n_normal: int
    n_anomalous: int


@dataclass
class PixelLevelMetrics:
    pixel_auroc: float | None
    precision: float | None
    recall: float | None
    f1: float | None
    threshold: float
    n_normal_pixels: int
    n_anomalous_pixels: int


@dataclass
class CategoryReport:
    category: str
    image_level: ImageLevelMetrics
    pixel_level: PixelLevelMetrics | None
    confusion_matrix: list[list[int]] | None


def _safe_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    """AUROC, если в выборке присутствуют оба класса."""
    if len(np.unique(y_true)) < 2:
        return None
    try:
        return float(roc_auc_score(y_true, y_score))
    except ValueError:
        return None


def compute_image_level(
    y_true: np.ndarray,  # 0 = норма, 1 = аномалия
    y_score: np.ndarray,  # anomaly score (чем выше, тем более аномально)
    threshold: float,
) -> ImageLevelMetrics:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=np.float64)

    auroc = _safe_auroc(y_true, y_score)

    y_pred = (y_score > threshold).astype(int)
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else None
    recall = tp / (tp + fn) if (tp + fn) > 0 else None
    f1 = None
    if precision is not None and recall is not None and (precision + recall) > 0:
        f1 = 2 * precision * recall / (precision + recall)

    n_normal = int(np.sum(y_true == 0))
    n_anomalous = int(np.sum(y_true == 1))

    return ImageLevelMetrics(
        image_auroc=auroc,
        precision=precision,
        recall=recall,
        f1=f1,
        threshold=threshold,
        n_normal=n_normal,
        n_anomalous=n_anomalous,
    )


def compute_pixel_level(
    y_true: np.ndarray,  # (H, W) {0,1} ground-truth маска
    y_score: np.ndarray,  # (H, W) anomaly score карта
    threshold: float,
) -> PixelLevelMetrics:
    y_true = np.asarray(y_true).astype(int).ravel()
    y_score = np.asarray(y_score, dtype=np.float64).ravel()

    auroc = _safe_auroc(y_true, y_score)

    y_pred = (y_score > threshold).astype(int)
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else None
    recall = tp / (tp + fn) if (tp + fn) > 0 else None
    f1 = None
    if precision is not None and recall is not None and (precision + recall) > 0:
        f1 = 2 * precision * recall / (precision + recall)

    n_normal_pixels = int(np.sum(y_true == 0))
    n_anomalous_pixels = int(np.sum(y_true == 1))

    return PixelLevelMetrics(
        pixel_auroc=auroc,
        precision=precision,
        recall=recall,
        f1=f1,
        threshold=threshold,
        n_normal_pixels=n_normal_pixels,
        n_anomalous_pixels=n_anomalous_pixels,
    )


def calibrate_threshold(
    val_scores: np.ndarray,  # scores на нормальных валидационных образах
    target_fpr_percent: float = 5.0,
) -> float:
    """Порог как перцентиль скоров на нормальных образах (валидация, не тест)."""
    val_scores = np.asarray(val_scores, dtype=np.float64)
    if len(val_scores) == 0:
        return 0.0
    return float(np.percentile(val_scores, 100.0 - target_fpr_percent))


def aggregate_reports(reports: list[CategoryReport]) -> dict[str, Any]:
    """Агрегированные метрики по всем категориям (средние, где есть данные)."""

    def avg(field):
        vals = [
            getattr(r.image_level, field)
            for r in reports
            if getattr(r.image_level, field) is not None
        ]
        return float(np.mean(vals)) if vals else None

    image_auroc = avg("image_auroc")
    precision = avg("precision")
    recall = avg("recall")
    f1 = avg("f1")

    pixel_auroc = None
    pix_vals = [
        r.pixel_level.pixel_auroc
        for r in reports
        if r.pixel_level is not None and r.pixel_level.pixel_auroc is not None
    ]
    if pix_vals:
        pixel_auroc = float(np.mean(pix_vals))

    return {
        "n_categories": len(reports),
        "image_auroc": image_auroc,
        "image_precision": precision,
        "image_recall": recall,
        "image_f1": f1,
        "pixel_auroc": pixel_auroc,
    }


def confusion_matrix_from_report(y_true: np.ndarray, y_pred: np.ndarray) -> list[list[int]]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return cm.tolist()
