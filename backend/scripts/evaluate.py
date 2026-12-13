#!/usr/bin/env python3
"""Оценка качества модели на тестовой выборке MVTec AD.

Загружает артефакты обучения (порог, memory bank, ONNX feature extractor),
прогоняет все тестовые изображения (нормальные + дефектные), считает:
  * image-level: AUROC, Precision, Recall, F1
  * pixel-level: AUROC, Precision, Recall, F1 (если есть ground-truth маски)

Порог берется из метаданных обучения (калиброван на валидации, не на тесте).
Сохраняет таблицы метрик, confusion matrix, ROC/PR кривые и визуальные примеры
(TP, TN, FP, FN) в reports/.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from kobo.inference.predictor import PatchcorePredictor, load_artifacts
from kobo.evaluation.metrics import (
    compute_image_level,
    compute_pixel_level,
    calibrate_threshold,
    aggregate_reports,
    CategoryReport,
    ImageLevelMetrics,
    PixelLevelMetrics,
    confusion_matrix_from_report,
)

logger = logging.getLogger("kobo.evaluate")


def list_test_samples(dataset_root: str | Path, category: str) -> list[dict[str, Any]]:
    """Собрать все тестовые образцы с метками и путями к ground-truth маскам."""
    root = Path(dataset_root) / category / "test"
    samples: list[dict[str, Any]] = []
    for defect_dir in sorted([d for d in root.iterdir() if d.is_dir()]):
        defect_name = defect_dir.name
        is_anomalous = defect_name != "good"
        for img_path in sorted(defect_dir.iterdir()):
            if not img_path.is_file():
                continue
            sample = {
                "image_path": str(img_path),
                "defect_type": defect_name,
                "is_anomalous": bool(is_anomalous),
                "label": 1 if is_anomalous else 0,
            }
            # ground truth маска (только для дефектных). Имя: {stem}_mask.png
            gt_root = Path(dataset_root) / category / "ground_truth" / defect_name
            stem = Path(img_path).stem
            gt_path = gt_root / f"{stem}_mask.png"
            if gt_path.exists():
                sample["gt_path"] = str(gt_path)
            samples.append(sample)
    return samples


def ensure_rgb(img_bgr: np.ndarray) -> np.ndarray:
    if len(img_bgr.shape) == 2:
        return cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2RGB)
    if img_bgr.shape[2] == 3:
        return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return img_bgr


def plot_roc_pr(y_true, y_score, out_prefix: Path, category: str) -> None:
    """Построить ROC и PR кривые."""
    from sklearn.metrics import roc_curve, precision_recall_curve, auc

    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=np.float64)

    if len(np.unique(y_true)) < 2:
        logger.warning("Недостаточно классов для ROC/PR в категории %s", category)
        return

    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)

    precision, recall, _ = precision_recall_curve(y_true, y_score)
    pr_auc = auc(recall, precision)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(fpr, tpr, label=f"AUROC = {roc_auc:.3f}")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title(f"ROC — {category}")
    axes[0].legend(loc="lower right")
    axes[0].grid(alpha=0.3)

    axes[1].plot(recall, precision, label=f"AUPRC = {pr_auc:.3f}")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title(f"Precision-Recall — {category}")
    axes[1].legend(loc="lower left")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_prefix / f"roc_pr_{category}.png"), dpi=150)
    plt.close(fig)


def save_visualization_sample(
    report_dir: Path,
    category: str,
    sample: dict[str, Any],
    result,
    tag: str,
) -> None:
    """Сохранить один визуальный пример: оригинал, heatmap, overlay, mask."""
    sample_dir = report_dir / "visualizations" / category / tag
    sample_dir.mkdir(parents=True, exist_ok=True)

    img = cv2.imread(sample["image_path"])
    img_rgb = ensure_rgb(img)

    from kobo.preprocessing.pipeline import make_heatmap, make_overlay, make_mask_visualization

    heatmap = make_heatmap(result.anomaly_map)
    overlay = make_overlay(img_rgb, result.anomaly_map)
    mask_vis = make_mask_visualization(result.binary_mask)

    cv2.imwrite(str(sample_dir / "original.png"), cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(sample_dir / "heatmap.png"), cv2.cvtColor(heatmap, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(sample_dir / "overlay.png"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(sample_dir / "mask.png"), mask_vis)

    with open(sample_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "defect_type": sample["defect_type"],
                "is_anomalous": sample["is_anomalous"],
                "predicted_anomalous": result.is_anomalous,
                "anomaly_score": result.anomaly_score,
                "threshold": result.threshold,
                "tag": tag,
                "n_regions": len(result.regions),
            },
            f,
            indent=2,
            ensure_ascii=False,
        )


def evaluate(
    category: str,
    dataset_root: str | Path,
    artifacts_root: str | Path = "artifacts",
    reports_root: str | Path = "reports",
    max_visuals_per_tag: int = 5,
) -> dict[str, Any]:
    dataset_root = Path(dataset_root)
    reports_root = Path(reports_root)

    predictor = PatchcorePredictor(
        category=category,
        artifacts_root=artifacts_root,
        image_size=int(predictor_image_size(category, dataset_root)),
    )
    threshold = predictor.threshold

    samples = list_test_samples(dataset_root, category)
    logger.info("Тестовых образцов: %d (категория %s)", len(samples), category)

    y_true: list[int] = []
    y_score: list[float] = []
    y_pred: list[int] = []

    pixel_y_true: list[np.ndarray] = []
    pixel_y_score: list[np.ndarray] = []

    # Коллекция примеров по тегам.
    examples: dict[str, list[dict[str, Any]]] = {"TP": [], "TN": [], "FP": [], "FN": []}

    for s in samples:
        result = predictor.predict(s["image_path"])
        score = result.anomaly_score
        pred = 1 if result.is_anomalous else 0
        label = s["label"]

        y_true.append(label)
        y_score.append(score)
        y_pred.append(pred)

        # Тег примера.
        if label == 1 and pred == 1:
            tag = "TP"
        elif label == 0 and pred == 0:
            tag = "TN"
        elif label == 0 and pred == 1:
            tag = "FP"
        else:
            tag = "FN"

        if len(examples[tag]) < max_visuals_per_tag:
            examples[tag].append({**s, "result": result})

        # Пиксельные метрики.
        # Дефектные образы: загружаем GT маску. Нормальные образы: нулевая маска (фон).
        if "gt_path" in s:
            gt = cv2.imread(s["gt_path"], cv2.IMREAD_GRAYSCALE)
            gt_bin = (gt > 0).astype(np.uint8)
        else:
            # Нормальный образец без GT — вся маска фон (0).
            gt_bin = np.zeros(result.anomaly_map.shape[:2], dtype=np.uint8)
        # Привести размер карты аномалий к GT.
        am = result.anomaly_map
        if am.shape != gt_bin.shape:
            am = cv2.resize(am, (gt_bin.shape[1], gt_bin.shape[0]), interpolation=cv2.INTER_LINEAR)
        pixel_y_true.append(gt_bin.ravel())
        pixel_y_score.append(am.ravel())

    y_true_arr = np.asarray(y_true)
    y_score_arr = np.asarray(y_score)
    y_pred_arr = np.asarray(y_pred)

    # Image-level метрики.
    image_metrics = compute_image_level(y_true_arr, y_score_arr, threshold)
    cm = confusion_matrix_from_report(y_true_arr, y_pred_arr)

    # Pixel-level метрики.
    pixel_metrics: PixelLevelMetrics | None = None
    if pixel_y_true:
        y_t = np.concatenate(pixel_y_true)
        y_s = np.concatenate(pixel_y_score)
        pixel_metrics = compute_pixel_level(y_t, y_s, threshold)

    report = CategoryReport(
        category=category,
        image_level=image_metrics,
        pixel_level=pixel_metrics,
        confusion_matrix=cm,
    )

    # Сохранить ROC/PR кривые.
    plot_roc_pr(y_true_arr, y_score_arr, reports_root / "metrics", category)

    # Сохранить визуальные примеры.
    for tag, items in examples.items():
        for item in items:
            save_visualization_sample(reports_root, category, item, item["result"], tag)

    # Сохранить JSON-отчёт по категории.
    cat_dir = reports_root / "metrics" / category
    cat_dir.mkdir(parents=True, exist_ok=True)
    report_dict = {
        "category": category,
        "image_level": {
            "image_auroc": image_metrics.image_auroc,
            "precision": image_metrics.precision,
            "recall": image_metrics.recall,
            "f1": image_metrics.f1,
            "threshold": image_metrics.threshold,
            "n_normal": image_metrics.n_normal,
            "n_anomalous": image_metrics.n_anomalous,
        },
        "pixel_level": None,
        "confusion_matrix": cm,
    }
    if pixel_metrics is not None:
        report_dict["pixel_level"] = {
            "pixel_auroc": pixel_metrics.pixel_auroc,
            "precision": pixel_metrics.precision,
            "recall": pixel_metrics.recall,
            "f1": pixel_metrics.f1,
            "threshold": pixel_metrics.threshold,
            "n_normal_pixels": pixel_metrics.n_normal_pixels,
            "n_anomalous_pixels": pixel_metrics.n_anomalous_pixels,
        }

    with open(cat_dir / "report.json", "w", encoding="utf-8") as f:
        json.dump(report_dict, f, indent=2, ensure_ascii=False)

    logger.info(
        "Категория %s: image AUROC=%s precision=%s recall=%s f1=%s | "
        "pixel AUROC=%s precision=%s recall=%s f1=%s",
        category,
        image_metrics.image_auroc,
        image_metrics.precision,
        image_metrics.recall,
        image_metrics.f1,
        pixel_metrics.pixel_auroc if pixel_metrics else None,
        pixel_metrics.precision if pixel_metrics else None,
        pixel_metrics.recall if pixel_metrics else None,
        pixel_metrics.f1 if pixel_metrics else None,
    )

    return report_dict


def predictor_image_size(category: str, dataset_root: str | Path) -> int:
    """Прочитать image_size из метаданных обучения."""
    metadata_path = Path(artifacts_root_for_size(category)) if False else None
    # Прочитаем из конфига датасета.
    import yaml as _yaml

    cfg_path = Path("configs/dataset.yaml")
    if cfg_path.exists():
        with open(cfg_path) as f:
            return int(_yaml.safe_load(f)["dataset"]["image_size"])
    return 256


def artifacts_root_for_size(category: str) -> str:
    return "artifacts"


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )

    import argparse

    parser = argparse.ArgumentParser(description="Оценка модели на тестовой выборке")
    parser.add_argument("--category", default="bottle")
    parser.add_argument("--dataset-config", default="configs/dataset.yaml")
    parser.add_argument("--artifacts-root", default="artifacts")
    parser.add_argument("--reports-root", default="reports")
    args = parser.parse_args()

    with open(args.dataset_config) as f:
        dataset_cfg = yaml.safe_load(f)

    category = args.category or dataset_cfg["dataset"]["category"]
    dataset_root = dataset_cfg["dataset"]["root"]

    evaluate(
        category=category,
        dataset_root=dataset_root,
        artifacts_root=args.artifacts_root,
        reports_root=args.reports_root,
    )


if __name__ == "__main__":
    main()
