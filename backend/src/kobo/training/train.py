#!/usr/bin/env python3
"""Обучение модели anomaly detection (PatchCore) через Anomalib.

Обучается ИСКЛЮЧИТЕЛЬНО на нормальных изображениях (unsupervised).
После обучения сохраняются:
  * чекпоинт Anomalib (artifacts/checkpoints/<cat>/<model>/)
  * ONNX-экспорт feature extractor'а (artifacts/onnx/<cat>/feature_extractor.onnx)
  * memory bank + порог + метаданные (artifacts/metadata/<cat>/)

Граница ONNX (документируется явно):
  * feature extractor (бэкбон) -> ONNX
  * memory bank + nearest-neighbor search + anomaly scoring + postprocessing -> CPU (numpy/scipy)
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import yaml

from anomalib.data import MVTecAD
from anomalib.engine import Engine
from anomalib.models import Patchcore

from kobo.inference.predictor import compute_patchcore_scores

logger = logging.getLogger("kobo.training")


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class FeatureExtractorWrapper(nn.Module):
    """Обёртка над бэкбоном для единого ONNX-выхода (конкатенированный эмбеддинг).

    Принимает (B, 3, H, W), возвращает (B, C, H', W') — такой же эмбеддинг, который
    PatchCore подаёт в поиск ближайших соседей. Все операции поддерживаются ONNX.
    """

    def __init__(self, feature_extractor: nn.Module, layers: list[str], pool: nn.Module) -> None:
        super().__init__()
        self.feature_extractor = feature_extractor
        self.layers = layers
        self.pool = pool
        # фиксируем режим оценки — нет обратного прохода при экспорте/инференсе
        self.feature_extractor.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.feature_extractor(x)  # dict[layer] -> tensor
        embeddings = [self.pool(features[self.layers[0]])]
        for layer in self.layers[1:]:
            layer_embedding = self.pool(features[layer])
            layer_embedding = torch.nn.functional.interpolate(
                layer_embedding, size=embeddings[0].shape[-2:], mode="bilinear", align_corners=False
            )
            embeddings.append(layer_embedding)
        return torch.cat(embeddings, dim=1)


def export_feature_extractor_to_onnx(
    feature_extractor: nn.Module,
    layers: list[str],
    image_size: int,
    onnx_path: str | Path,
    device: str = "cpu",
) -> None:
    """Экспортировать feature extractor в ONNX и проверить граф."""
    import onnx
    import onnxruntime as ort

    onnx_path = Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    pool = torch.nn.AvgPool2d(3, 1, 1)
    wrapper = FeatureExtractorWrapper(feature_extractor, layers, pool).to(device)
    wrapper.eval()

    dummy = torch.randn(1, 3, image_size, image_size, device=device)

    # PyTorch reference output
    with torch.no_grad():
        pt_out = wrapper(dummy)

    torch.onnx.export(
        wrapper,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["embedding"],
        dynamic_axes={"input": {0: "batch"}, "embedding": {0: "batch"}},
        opset_version=17,
    )
    logger.info("ONNX exported: %s", onnx_path)

    # Проверка графа
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    logger.info(
        "ONNX graph valid (opset %s)",
        onnx_model.opset_import[0].version if onnx_model.opset_import else "?",
    )

    # Численная сверка PyTorch vs ONNX Runtime
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = session.run(None, {"input": dummy.cpu().numpy()})[0]
    pt_np = pt_out.cpu().numpy()
    diff = float(np.max(np.abs(pt_np - ort_out)))
    logger.info("PyTorch vs ONNX max abs diff: %.2e", diff)
    if diff > 1e-4:
        logger.warning("Большое расхождение PyTorch/ONNX: %.2e", diff)


def _collect_val_image_paths(
    datamodule: MVTecAD,
    dataset_root: Path,
    category: str,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> list[Path]:
    """Собрать пути к валидационным нормальным изображениям (без утечки test/good)."""
    try:
        datamodule.setup("validate")
        val_samples = getattr(getattr(datamodule, "val_data", None), "samples", None)
        if val_samples is not None and "image_path" in val_samples:
            paths = [Path(p) for p in val_samples["image_path"].tolist()]
            if paths:
                return sorted(paths)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Не удалось извлечь val_data из datamodule (%s), используем детерминированный сплит train/good", exc)

    train_good = dataset_root / category / "train" / "good"
    if not train_good.is_dir():
        return []
    all_normal = sorted([p for p in train_good.iterdir() if p.is_file()])
    if not all_normal:
        return []
    rng = np.random.default_rng(seed)
    n_val = max(1, int(round(len(all_normal) * val_ratio)))
    indices = np.sort(rng.choice(len(all_normal), size=min(n_val, len(all_normal)), replace=False))
    return [all_normal[int(i)] for i in indices]


def _relative_artifact_path(path: Path, base_dir: Path) -> str:
    """Вернуть относительный POSIX-путь относительно base_dir, если возможно."""
    try:
        return path.resolve().relative_to(base_dir.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def train_model(
    category: str,
    dataset_root: str | Path,
    image_size: int,
    backbone: str,
    layers: list[str],
    coreset_ratio: float,
    nn_k: int,
    batch_size: int,
    seed: int,
    checkpoint_dir: str | Path,
    onnx_dir: str | Path,
    metadata_dir: str | Path,
    device: str = "cpu",
) -> dict[str, Any]:
    """Обучить PatchCore и сохранить артефакты."""
    dataset_root = Path(dataset_root)
    checkpoint_dir = Path(checkpoint_dir)
    onnx_dir = Path(onnx_dir)
    metadata_dir = Path(metadata_dir)

    cat_checkpoint_dir = checkpoint_dir / category / "patchcore"
    cat_onnx_dir = onnx_dir / category
    cat_metadata_dir = metadata_dir / category
    for d in (cat_checkpoint_dir, cat_onnx_dir, cat_metadata_dir):
        d.mkdir(parents=True, exist_ok=True)

    # --- Датасет: только нормальные для обучения, val сплит из train/good (без утечки test) ---
    val_split_ratio = 0.1
    datamodule = MVTecAD(
        root=str(dataset_root),
        category=category,
        train_batch_size=batch_size,
        eval_batch_size=batch_size,
        num_workers=0,
        test_split_mode="from_dir",
        val_split_mode="from_train",
        val_split_ratio=val_split_ratio,
        seed=seed,
    )

    # --- Модель PatchCore ---
    model = Patchcore(
        backbone=backbone,
        layers=tuple(layers),
        pre_trained=True,
        coreset_sampling_ratio=coreset_ratio,
        num_neighbors=nn_k,
    )

    engine = Engine()
    logger.info("Начало обучения PatchCore (категория %s)...", category)
    engine.fit(datamodule=datamodule, model=model)
    logger.info("Обучение завершено.")

    # --- Извлечь обученные компоненты ---
    patchcore_model = model.model  # PatchcoreModel (torch nn.Module)
    patchcore_model.eval()

    memory_bank = patchcore_model.memory_bank.detach().cpu().numpy().astype(np.float32)
    logger.info("Memory bank: shape=%s dtype=%s", memory_bank.shape, memory_bank.dtype)

    # --- Калибровка порога тем же скорингом, что и в PatchcorePredictor ---
    val_fpr = 5.0
    val_paths = _collect_val_image_paths(
        datamodule,
        dataset_root,
        category,
        val_ratio=val_split_ratio,
        seed=seed,
    )
    threshold = _calibrate_threshold(
        patchcore_model,
        memory_bank=memory_bank,
        nn_k=nn_k,
        val_image_paths=val_paths,
        image_size=image_size,
        target_fpr_percent=val_fpr,
        device=device,
    )
    logger.info("Калиброванный порог (val FPR=%s%%): %s", val_fpr, threshold)

    # --- Сохранить веса бэкбона (state_dict) ---
    ckpt_path = cat_checkpoint_dir / "model.pt"
    torch.save(patchcore_model.state_dict(), str(ckpt_path))
    logger.info("Веса модели сохранены: %s", ckpt_path)

    # --- Экспорт feature extractor в ONNX ---
    onnx_path = cat_onnx_dir / "feature_extractor.onnx"
    export_feature_extractor_to_onnx(
        patchcore_model.feature_extractor,
        layers=list(layers),
        image_size=image_size,
        onnx_path=onnx_path,
        device=device,
    )

    # --- Сохранить memory bank ---
    memory_bank_path = cat_metadata_dir / "memory_bank.npy"
    np.save(memory_bank_path, memory_bank)
    logger.info("Memory bank сохранён: %s", memory_bank_path)

    # --- Метаданные (относительные пути от корня проекта) ---
    project_root = Path.cwd()
    metadata = {
        "category": category,
        "model": "patchcore",
        "backbone": backbone,
        "layers": layers,
        "image_size": image_size,
        "coreset_sampling_ratio": coreset_ratio,
        "nn_k": nn_k,
        "threshold": threshold,
        "threshold_method": f"val_percentile_{val_fpr}%_fpr",
        "memory_bank_shape": list(memory_bank.shape),
        "memory_bank_path": _relative_artifact_path(memory_bank_path, project_root),
        "onnx_path": _relative_artifact_path(onnx_path, project_root),
        "checkpoint_path": _relative_artifact_path(ckpt_path, project_root),
        "trained_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "device": device,
        "dataset_root": _relative_artifact_path(dataset_root, project_root),
    }
    metadata_path = cat_metadata_dir / "metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    logger.info("Метаданные сохранены: %s", metadata_path)

    return metadata


def _calibrate_threshold(
    patchcore_model: nn.Module,
    memory_bank: np.ndarray,
    nn_k: int,
    val_image_paths: list[Path],
    image_size: int,
    target_fpr_percent: float,
    device: str,
) -> float:
    """Порог аномалии как перцентиль скоров на нормальных валидационных образах.

    Использует тот же pipeline предобработки, feature extraction и `compute_patchcore_scores`,
    что и `PatchcorePredictor`, исключая расхождение между обучением и инференсом.
    """
    from kobo.preprocessing.pipeline import PreprocessingPipeline

    if not val_image_paths:
        logger.warning("Валидационная выборка пуста, порог = 0.0")
        return 0.0

    preprocess = PreprocessingPipeline(image_size=image_size)
    patchcore_model.eval()
    scores: list[float] = []
    with torch.no_grad():
        for p in val_image_paths:
            pp = preprocess.run(str(p))
            batch = torch.from_numpy(pp.tensor).unsqueeze(0).to(device)
            features = patchcore_model.feature_extractor(batch)
            pooler = patchcore_model.feature_pooler
            embeddings = [pooler(features[patchcore_model.layers[0]])]
            for layer in patchcore_model.layers[1:]:
                emb = pooler(features[layer])
                emb = torch.nn.functional.interpolate(
                    emb, size=embeddings[0].shape[-2:], mode="bilinear", align_corners=False
                )
                embeddings.append(emb)
            embedding_4d = torch.cat(embeddings, dim=1).detach().cpu().numpy().astype(np.float32)
            b, c, p_h, p_w = embedding_4d.shape
            embedding_2d = embedding_4d.transpose(0, 2, 3, 1).reshape(b * p_h * p_w, c)
            _patch_scores, _locations, score = compute_patchcore_scores(
                embedding_2d, memory_bank, nn_k=nn_k
            )
            scores.append(score)

    scores_arr = np.asarray(scores, dtype=np.float32)
    threshold = float(np.percentile(scores_arr, 100.0 - target_fpr_percent))
    logger.info(
        "Val scores: n=%d min=%.4f max=%.4f median=%.4f -> threshold=%.4f",
        len(scores_arr),
        float(scores_arr.min()),
        float(scores_arr.max()),
        float(np.median(scores_arr)),
        threshold,
    )
    return threshold


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )

    import argparse

    parser = argparse.ArgumentParser(description="Обучить PatchCore через Anomalib")
    parser.add_argument("--category", default="bottle")
    parser.add_argument("--dataset-config", default="configs/dataset.yaml")
    parser.add_argument("--model-config", default="configs/model.yaml")
    args = parser.parse_args()

    dataset_cfg = load_yaml(args.dataset_config)
    model_cfg = load_yaml(args.model_config)

    category = args.category or dataset_cfg["dataset"]["category"]
    image_size = int(dataset_cfg["dataset"]["image_size"])

    train_model(
        category=category,
        dataset_root=dataset_cfg["dataset"]["root"],
        image_size=image_size,
        backbone=model_cfg["model"]["backbone"],
        layers=list(model_cfg["model"]["layers"]),
        coreset_ratio=float(model_cfg["model"]["coreset_sampling_ratio"]),
        nn_k=int(model_cfg["model"]["nn_k"]),
        batch_size=int(model_cfg["train"]["batch_size"]),
        seed=int(model_cfg["train"]["seed"]),
        checkpoint_dir=model_cfg["train"]["checkpoint_dir"],
        onnx_dir=model_cfg["train"]["export_dir"],
        metadata_dir=model_cfg["train"]["metadata_dir"],
        device=model_cfg["model"].get("device", "cpu"),
    )


if __name__ == "__main__":
    main()
