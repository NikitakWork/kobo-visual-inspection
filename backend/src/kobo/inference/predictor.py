"""Инференс KŌБО: загрузка обученной модели и детекция аномалий на одном изображении.

Архитектура инференса (граница ONNX документирована):
  1. Feature extractor (бэкбон) — ONNX через onnxruntime CPUExecutionProvider.
  2. Memory bank (numpy) — хранится вне ONNX.
  3. Nearest-neighbor search (euclidean distance) — CPU numpy.
  4. Anomaly scoring + anomaly map — CPU numpy (согласовано с Anomalib PatchCore).
  5. Postprocessing (threshold, connected components, regions) — OpenCV.

При исходной реализации без ONNX можно использовать прямой PyTorch-бэкбон.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch

from kobo.preprocessing.pipeline import (
    PreprocessedImage,
    PreprocessingPipeline,
    resize_anomaly_map,
    threshold_map,
    find_regions,
    InferenceResult,
)

logger = logging.getLogger("kobo.inference")


def compute_patchcore_scores(
    embedding_2d: np.ndarray,
    memory_bank: np.ndarray,
    nn_k: int = 3,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute patch scores, nearest neighbor indices, and PatchCore image score.

    Matches `anomalib.models.image.patchcore.torch_model.PatchcoreModel.compute_anomaly_score`:
    - patch_scores[i] = Euclidean distance from patch i to its 1st nearest neighbor in memory_bank.
    - When nn_k <= 1 (or memory_bank has <= 1 prototype), image score is max(patch_scores).
    - Otherwise, reweight max(patch_scores) using softmax over distances to the k support
      neighbors around the winning prototype (Roth et al., CVPR 2022).
    """
    m = np.asarray(memory_bank, dtype=np.float32)
    if m.ndim != 2 or m.shape[0] == 0:
        raise ValueError("Memory bank is empty or not 2D; cannot compute anomaly scores.")

    q = np.asarray(embedding_2d, dtype=np.float32)
    if q.ndim != 2 or q.shape[0] == 0:
        raise ValueError("Query embedding is empty or not 2D; cannot compute anomaly scores.")

    q_norm = np.sum(q**2, axis=1, keepdims=True)
    m_norm = np.sum(m**2, axis=1, keepdims=True).T
    dist_sq = np.maximum(q_norm + m_norm - 2.0 * (q @ m.T), 0.0)
    dist = np.sqrt(dist_sq)  # (N, M)

    locations = np.argmin(dist, axis=1)
    patch_scores = dist[np.arange(dist.shape[0]), locations]

    k = min(int(nn_k), m.shape[0])
    if k <= 1 or m.shape[0] <= 1:
        anomaly_score = float(np.max(patch_scores))
        return patch_scores, locations, anomaly_score

    max_patch_idx = int(np.argmax(patch_scores))
    max_score = float(patch_scores[max_patch_idx])
    nn_index = int(locations[max_patch_idx])
    nn_sample = m[nn_index : nn_index + 1]  # (1, D)

    support_dist_sq = np.maximum(np.sum((m - nn_sample) ** 2, axis=1), 0.0)
    idx_k = np.argpartition(support_dist_sq, kth=k - 1)[:k]
    support_indices = idx_k[np.argsort(support_dist_sq[idx_k])]

    max_patch_feat = q[max_patch_idx : max_patch_idx + 1]  # (1, D)
    d_support = np.sqrt(np.maximum(np.sum((m[support_indices] - max_patch_feat) ** 2, axis=1), 0.0))

    shifted = d_support - np.max(d_support)
    exp_d = np.exp(shifted)
    probs = exp_d / np.sum(exp_d)
    weight = float(1.0 - probs[0])
    anomaly_score = weight * max_score
    return patch_scores, locations, float(anomaly_score)


@dataclass(frozen=True)
class ModelArtifacts:
    """Пути к артефактам обученной модели."""

    category: str
    metadata_path: Path
    memory_bank_path: Path
    onnx_path: Path
    checkpoint_path: Path | None


def load_artifacts(category: str, artifacts_root: str | Path = "artifacts") -> ModelArtifacts:
    """Найти артефакты обученной модели для категории."""
    root = Path(artifacts_root)
    metadata_path = root / "metadata" / category / "metadata.json"
    memory_bank_path = root / "metadata" / category / "memory_bank.npy"
    onnx_path = root / "onnx" / category / "feature_extractor.onnx"
    ckpt_path = root / "checkpoints" / category / "patchcore" / "model.pt"

    if not metadata_path.exists():
        raise FileNotFoundError(f"Метаданные не найдены: {metadata_path}")
    if not memory_bank_path.exists():
        raise FileNotFoundError(f"Memory bank не найден: {memory_bank_path}")

    with open(metadata_path, "r", encoding="utf-8") as f:
        _ = json.load(f)

    return ModelArtifacts(
        category=category,
        metadata_path=metadata_path,
        memory_bank_path=memory_bank_path,
        onnx_path=onnx_path,
        checkpoint_path=ckpt_path if ckpt_path.exists() else None,
    )


class PatchcorePredictor:
    """Предсказатель PatchCore: feature extractor (ONNX) + memory bank (CPU)."""

    def __init__(
        self,
        category: str,
        artifacts_root: str | Path = "artifacts",
        image_size: int = 256,
        threshold: float | None = None,
        nn_k: int | None = None,
        device: str = "cpu",
        use_onnx: bool = True,
    ) -> None:
        self.category = category
        self.image_size = int(image_size)
        self.device = device
        self.use_onnx = bool(use_onnx)

        artifacts = load_artifacts(category, artifacts_root)
        self.artifacts = artifacts

        with open(artifacts.metadata_path, "r", encoding="utf-8") as f:
            self.metadata: dict[str, Any] = json.load(f)

        self.nn_k = int(nn_k if nn_k is not None else self.metadata.get("nn_k", 3))

        # Memory bank (numpy, float32) — вне ONNX.
        self.memory_bank = np.load(artifacts.memory_bank_path).astype(np.float32)
        if self.memory_bank.ndim != 2 or self.memory_bank.shape[0] == 0:
            raise ValueError(
                f"Некорректный memory bank ({artifacts.memory_bank_path}): shape={self.memory_bank.shape}"
            )
        logger.info("Memory bank загружен: %s", self.memory_bank.shape)

        # Порог: из аргумента, иначе из метаданных обучения, иначе 0.0.
        if threshold is not None:
            self.threshold = float(threshold)
        else:
            self.threshold = float(self.metadata.get("threshold", 0.0) or 0.0)
        logger.info("Порог аномалии: %s", self.threshold)

        # ONNX-сессия (feature extractor).
        self.session: ort.InferenceSession | None = None
        if use_onnx and artifacts.onnx_path.exists():
            self.session = ort.InferenceSession(
                str(artifacts.onnx_path), providers=["CPUExecutionProvider"]
            )
            logger.info("ONNX-сессия загружена: %s", artifacts.onnx_path)
        elif use_onnx:
            logger.warning(
                "ONNX-файл не найден (%s), буду использовать PyTorch бэкбон", artifacts.onnx_path
            )

        # PyTorch бэкбон (fallback, если ONNX недоступен).
        self.torch_backbone = None
        if not use_onnx or self.session is None:
            self._load_torch_backbone(artifacts)

        # Предобработка.
        ds_cfg = self.metadata.get("dataset", {})
        mean = ds_cfg.get("normalize", {}).get("mean", [0.485, 0.456, 0.406])
        std = ds_cfg.get("normalize", {}).get("std", [0.229, 0.224, 0.225])
        interp = ds_cfg.get("interpolation", "bilinear")
        self.preprocess = PreprocessingPipeline(
            image_size=image_size,
            mean=mean,
            std=std,
            interpolation=interp,
        )

    def _load_torch_backbone(self, artifacts: ModelArtifacts) -> None:
        """Загрузить PyTorch бэкбон из state_dict (fallback без ONNX)."""
        from anomalib.models.image.patchcore.torch_model import PatchcoreModel

        layers = self.metadata.get("layers", ["layer2", "layer3"])
        backbone = self.metadata.get("backbone", "resnet50")
        model = PatchcoreModel(
            layers=layers, backbone=backbone, pre_trained=True, num_neighbors=self.nn_k
        )
        if artifacts.checkpoint_path is not None:
            state = torch.load(
                str(artifacts.checkpoint_path), map_location="cpu", weights_only=True
            )
            model.load_state_dict(state)
        model.eval()
        self.torch_backbone = model.to(self.device)
        logger.info("PyTorch бэкбон загружен (fallback)")

    def _extract_embedding_onnx(self, tensor: np.ndarray) -> np.ndarray:
        """Feature extractor через ONNX Runtime. Возвращает (1, C, H', W')."""
        assert self.session is not None
        ort_out = self.session.run(None, {"input": tensor.astype(np.float32)})[0]
        return ort_out

    def _extract_embedding_torch(self, tensor: np.ndarray) -> np.ndarray:
        """Feature extractor через PyTorch. Возвращает 4D numpy (1, C, H', W')."""
        assert self.torch_backbone is not None
        with torch.no_grad():
            batch = torch.from_numpy(tensor.astype(np.float32)).to(self.device)
            features = self.torch_backbone.feature_extractor(batch)
            pooler = self.torch_backbone.feature_pooler
            embeddings = [pooler(features[self.torch_backbone.layers[0]])]
            for layer in self.torch_backbone.layers[1:]:
                emb = pooler(features[layer])
                emb = torch.nn.functional.interpolate(
                    emb, size=embeddings[0].shape[-2:], mode="bilinear", align_corners=False
                )
                embeddings.append(emb)
            embedding = torch.cat(embeddings, dim=1)
            return embedding.detach().cpu().numpy().astype(np.float32)

    def _anomaly_score_from_embedding(
        self, embedding_2d: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Ближайшие соседи + PatchCore weighted anomaly score + карта патчей."""
        return compute_patchcore_scores(embedding_2d, self.memory_bank, nn_k=self.nn_k)

    def _predict_preprocessed(
        self,
        pp: PreprocessedImage,
        threshold: float | None = None,
    ) -> InferenceResult:
        original = pp.original
        h, w = original.shape[:2]
        tensor = pp.tensor[np.newaxis, ...]  # (1, C, H, W)

        if self.use_onnx and self.session is not None:
            embedding_4d = self._extract_embedding_onnx(tensor)
        else:
            embedding_4d = self._extract_embedding_torch(tensor)

        # (B, C, H', W') -> transpose(0, 2, 3, 1) -> reshape(B * H' * W', C)
        batch, channels, p_h, p_w = embedding_4d.shape
        embedding_2d = (
            embedding_4d.transpose(0, 2, 3, 1)
            .reshape(batch * p_h * p_w, channels)
            .astype(np.float32)
        )

        patch_scores, _locations, anomaly_score = self._anomaly_score_from_embedding(embedding_2d)

        effective_threshold = self.threshold if threshold is None else float(threshold)
        patch_map = patch_scores.reshape(p_h, p_w)
        anomaly_map = resize_anomaly_map(patch_map, (w, h))  # (H, W) float32
        binary_mask = threshold_map(anomaly_map, effective_threshold)  # (H, W) uint8 {0,255}
        is_anomalous = bool(anomaly_score > effective_threshold)

        regions = find_regions(
            binary_mask,
            min_area=int(self.metadata.get("min_region_area", 20)),
            top_k=int(self.metadata.get("top_k_regions", 10)),
            anomaly_map=anomaly_map,
        )

        return InferenceResult(
            is_anomalous=is_anomalous,
            anomaly_score=anomaly_score,
            threshold=effective_threshold,
            anomaly_map=anomaly_map,
            binary_mask=binary_mask,
            regions=regions,
            original_size=(w, h),
        )

    def predict(self, image_path: str | Path, threshold: float | None = None) -> InferenceResult:
        """Запустить инспекцию одного изображения с диска."""
        pp = self.preprocess.run(str(image_path))
        return self._predict_preprocessed(pp, threshold=threshold)

    def predict_from_array(
        self, image_rgb: np.ndarray, threshold: float | None = None
    ) -> InferenceResult:
        """Запустить инспекцию из уже загруженного RGB-массива (без чтения с диска)."""
        pp = self.preprocess.run_array(image_rgb)
        return self._predict_preprocessed(pp, threshold=threshold)
