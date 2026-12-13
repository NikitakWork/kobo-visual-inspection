#!/usr/bin/env python3
"""Performance Benchmark для KŌБО.

Сравнивает:
  1. PyTorch CPU inference (бэкбон через PatchcoreModel).
  2. ONNX Runtime CPU inference (feature extractor + CPU postprocessing).

Измеряет: mean latency, median (p50), p95, throughput,
время preprocessing, feature extraction, anomaly scoring, postprocessing.
Обязательный warm-up. batch size = 1.

Все измерения на одинаковых входных изображениях и одинаковых условиях.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
import yaml

from anomalib.models.image.patchcore.torch_model import PatchcoreModel

from kobo.inference.predictor import compute_patchcore_scores, load_artifacts
from kobo.preprocessing.pipeline import (
    PreprocessingPipeline,
    find_regions,
    resize_anomaly_map,
    threshold_map,
)

logger = logging.getLogger("kobo.benchmark")


def percentile(sorted_vals, p):
    return float(np.percentile(sorted_vals, p))


class TorchBackend:
    """PyTorch CPU бэкбон + memory bank postprocessing на CPU."""

    def __init__(self, artifacts, image_size, nn_k, metadata, device="cpu"):
        layers = metadata.get("layers", ["layer2", "layer3"])
        backbone = metadata.get("backbone", "resnet50")
        self.model = PatchcoreModel(
            layers=layers, backbone=backbone, pre_trained=True, num_neighbors=nn_k
        )
        if artifacts.checkpoint_path is not None:
            state = torch.load(
                str(artifacts.checkpoint_path), map_location="cpu", weights_only=True
            )
            self.model.load_state_dict(state)
        self.model.eval()
        self.memory_bank = np.load(artifacts.memory_bank_path).astype(np.float32)
        self.nn_k = int(nn_k)
        self.threshold = float(metadata.get("threshold", 0.0) or 0.0)
        self.preprocess = PreprocessingPipeline(image_size=image_size)

    def preprocess_time(self, image_path):
        t0 = time.perf_counter()
        pp = self.preprocess.run(image_path)
        t1 = time.perf_counter()
        return pp, (t1 - t0)

    def run(self, image_path):
        pp, t_pre = self.preprocess_time(image_path)
        tensor = pp.tensor[np.newaxis, ...]
        batch = torch.from_numpy(tensor)

        # Feature extraction.
        t0 = time.perf_counter()
        with torch.no_grad():
            features = self.model.feature_extractor(batch)
            pooler = self.model.feature_pooler
            layers = self.model.layers
            embeddings = [pooler(features[layers[0]])]
            for layer in layers[1:]:
                emb = pooler(features[layer])
                emb = torch.nn.functional.interpolate(
                    emb,
                    size=embeddings[0].shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
                embeddings.append(emb)
            embedding_4d = torch.cat(embeddings, dim=1).detach().cpu().numpy().astype(np.float32)
        t1 = time.perf_counter()
        feat_time = t1 - t0

        b, channels, p_h, p_w = embedding_4d.shape
        embedding_2d = embedding_4d.transpose(0, 2, 3, 1).reshape(b * p_h * p_w, channels)

        # Anomaly scoring (NN search + PatchCore reweighting).
        t0 = time.perf_counter()
        patch_scores, _locations, anomaly_score = compute_patchcore_scores(
            embedding_2d, self.memory_bank, nn_k=self.nn_k
        )
        t1 = time.perf_counter()
        score_time = t1 - t0

        # Postprocessing (resize map to original size).
        h, w = pp.original.shape[:2]
        patch_map = patch_scores.reshape(p_h, p_w)
        t0 = time.perf_counter()
        anomaly_map = resize_anomaly_map(patch_map, (w, h))
        binary_mask = threshold_map(anomaly_map, self.threshold)
        regions = find_regions(binary_mask, min_area=20, top_k=10, anomaly_map=anomaly_map)
        t1 = time.perf_counter()
        post_time = t1 - t0

        total = t_pre + feat_time + score_time + post_time
        return {
            "total_s": total,
            "preprocess_s": t_pre,
            "feature_extraction_s": feat_time,
            "anomaly_scoring_s": score_time,
            "postprocessing_s": post_time,
            "anomaly_score": anomaly_score,
            "n_regions": len(regions),
        }


class OnnxBackend:
    """ONNX Runtime CPU бэкбон + CPU postprocessing."""

    def __init__(self, artifacts, image_size, nn_k, threshold: float = 0.0):
        self.session = ort.InferenceSession(
            str(artifacts.onnx_path), providers=["CPUExecutionProvider"]
        )
        self.memory_bank = np.load(artifacts.memory_bank_path).astype(np.float32)
        self.nn_k = int(nn_k)
        self.threshold = float(threshold)
        self.preprocess = PreprocessingPipeline(image_size=image_size)

    def run(self, image_path):
        pp, t_pre = self._preprocess(image_path)
        tensor = pp.tensor[np.newaxis, ...].astype(np.float32)

        # Feature extraction via ONNX.
        t0 = time.perf_counter()
        ort_out = self.session.run(None, {"input": tensor})[0]  # (1, C, H, W)
        t1 = time.perf_counter()
        feat_time = t1 - t0

        batch, channels, p_h, p_w = ort_out.shape
        embedding_2d = (
            ort_out.transpose(0, 2, 3, 1)
            .reshape(batch * p_h * p_w, channels)
            .astype(np.float32)
        )

        # Anomaly scoring.
        t0 = time.perf_counter()
        patch_scores, _locations, anomaly_score = compute_patchcore_scores(
            embedding_2d, self.memory_bank, nn_k=self.nn_k
        )
        t1 = time.perf_counter()
        score_time = t1 - t0

        # Postprocessing.
        h, w = pp.original.shape[:2]
        patch_map = patch_scores.reshape(p_h, p_w)
        t0 = time.perf_counter()
        anomaly_map = resize_anomaly_map(patch_map, (w, h))
        binary_mask = threshold_map(anomaly_map, self.threshold)
        regions = find_regions(binary_mask, min_area=20, top_k=10, anomaly_map=anomaly_map)
        t1 = time.perf_counter()
        post_time = t1 - t0

        total = t_pre + feat_time + score_time + post_time
        return {
            "total_s": total,
            "preprocess_s": t_pre,
            "feature_extraction_s": feat_time,
            "anomaly_scoring_s": score_time,
            "postprocessing_s": post_time,
            "anomaly_score": anomaly_score,
            "n_regions": len(regions),
        }

    def _preprocess(self, image_path):
        t0 = time.perf_counter()
        pp = self.preprocess.run(image_path)
        t1 = time.perf_counter()
        return pp, (t1 - t0)


def benchmark(backend, image_paths, warmup=5, repeats=20):
    """Запустить бенчмарк, вернуть статистику по этапам."""
    # Warm-up.
    for p in image_paths[: min(warmup, len(image_paths))]:
        backend.run(p)

    keys = [
        "total_s",
        "preprocess_s",
        "feature_extraction_s",
        "anomaly_scoring_s",
        "postprocessing_s",
    ]
    timings: dict[str, list[float]] = {k: [] for k in keys}

    for p in image_paths[:repeats]:
        res = backend.run(p)
        for k in keys:
            timings[k].append(res[k])

    stats = {}
    for k in keys:
        arr = np.asarray(timings[k])
        stats[k] = {
            "mean_s": float(np.mean(arr)),
            "median_s": float(np.median(arr)),
            "p50_s": float(np.percentile(arr, 50)),
            "p95_s": float(np.percentile(arr, 95)),
            "min_s": float(np.min(arr)),
            "max_s": float(np.max(arr)),
            "std_s": float(np.std(arr)),
        }
    # Throughput (images/sec) по общему времени.
    total_mean = stats["total_s"]["mean_s"]
    stats["throughput_img_per_s"] = float(1.0 / total_mean) if total_mean > 0 else 0.0
    stats["n_samples"] = repeats
    return stats


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    parser = argparse.ArgumentParser(description="Benchmark PyTorch CPU vs ONNX Runtime CPU")
    parser.add_argument("--category", default="bottle")
    parser.add_argument("--dataset-config", default="configs/dataset.yaml")
    parser.add_argument("--artifacts-root", default="artifacts")
    parser.add_argument("--reports-root", default="reports")
    parser.add_argument("--samples", type=int, default=20, help="число изображений для замера")
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()

    with open(args.dataset_config) as f:
        dataset_cfg = yaml.safe_load(f)
    category = args.category or dataset_cfg["dataset"]["category"]
    dataset_root = Path(dataset_cfg["dataset"]["root"])
    image_size = int(dataset_cfg["dataset"]["image_size"])

    artifacts = load_artifacts(category, args.artifacts_root)
    with open(artifacts.metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    nn_k = int(metadata.get("nn_k", 3))
    threshold = float(metadata.get("threshold", 0.0) or 0.0)

    # Тестовые изображения.
    test_dir = dataset_root / category / "test"
    image_paths = sorted(
        [p for d in test_dir.iterdir() if d.is_dir() for p in d.iterdir() if p.is_file()]
    )
    if not image_paths:
        raise SystemExit(f"Нет тестовых изображений в {test_dir}")
    image_paths = image_paths[: args.samples]
    logger.info("Бенчмарк на %d изображениях (категория %s)", len(image_paths), category)

    reports_root = Path(args.reports_root)
    reports_root.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {
        "category": category,
        "n_samples": len(image_paths),
        "image_size": image_size,
        "device": "cpu",
        "warmup": args.warmup,
        "comparisons": {},
    }

    # ONNX.
    if artifacts.onnx_path.exists():
        logger.info("=== ONNX Runtime CPU ===")
        onnx_backend = OnnxBackend(artifacts, image_size, nn_k, threshold=threshold)
        results["comparisons"]["onnx_runtime_cpu"] = benchmark(
            onnx_backend, image_paths, warmup=args.warmup, repeats=args.samples
        )
        logger.info(
            "ONNX total mean: %.4f s | p50: %.4f s | p95: %.4f s | throughput: %.2f img/s",
            results["comparisons"]["onnx_runtime_cpu"]["total_s"]["mean_s"],
            results["comparisons"]["onnx_runtime_cpu"]["total_s"]["p50_s"],
            results["comparisons"]["onnx_runtime_cpu"]["total_s"]["p95_s"],
            results["comparisons"]["onnx_runtime_cpu"]["throughput_img_per_s"],
        )
    else:
        logger.warning("ONNX-файл не найден: %s", artifacts.onnx_path)

    # PyTorch CPU.
    logger.info("=== PyTorch CPU ===")
    torch_backend = TorchBackend(artifacts, image_size, nn_k, metadata, device="cpu")
    results["comparisons"]["pytorch_cpu"] = benchmark(
        torch_backend, image_paths, warmup=args.warmup, repeats=args.samples
    )
    logger.info(
        "PyTorch total mean: %.4f s | p50: %.4f s | p95: %.4f s | throughput: %.2f img/s",
        results["comparisons"]["pytorch_cpu"]["total_s"]["mean_s"],
        results["comparisons"]["pytorch_cpu"]["total_s"]["p50_s"],
        results["comparisons"]["pytorch_cpu"]["total_s"]["p95_s"],
        results["comparisons"]["pytorch_cpu"]["throughput_img_per_s"],
    )

    # Сводка сравнения.
    if "onnx_runtime_cpu" in results["comparisons"] and "pytorch_cpu" in results["comparisons"]:
        ot = results["comparisons"]["onnx_runtime_cpu"]["total_s"]["mean_s"]
        pt = results["comparisons"]["pytorch_cpu"]["total_s"]["mean_s"]
        results["summary"] = {
            "onnx_mean_s": ot,
            "pytorch_mean_s": pt,
            "speedup_pytorch_over_onnx": pt / ot if ot > 0 else None,
            "onnx_p50_s": results["comparisons"]["onnx_runtime_cpu"]["total_s"]["p50_s"],
            "pytorch_p50_s": results["comparisons"]["pytorch_cpu"]["total_s"]["p50_s"],
            "onnx_p95_s": results["comparisons"]["onnx_runtime_cpu"]["total_s"]["p95_s"],
            "pytorch_p95_s": results["comparisons"]["pytorch_cpu"]["total_s"]["p95_s"],
        }

    out_path = reports_root / "benchmarks" / f"benchmark_{category}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    logger.info("Результаты бенчмарка сохранены: %s", out_path)
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
