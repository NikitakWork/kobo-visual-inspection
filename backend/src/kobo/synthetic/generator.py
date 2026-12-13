"""Генерация синтетических дефектов для тестирования и вспомогательного обучения.

Типы дефектов:
  * scratch — линейная царапина (тёмная/светлая полоса со шумом).
  * random_texture — локальная случайная текстура (шум/зерно).
  * color_deviation — локальное отклонение цвета.
  * hole — небольшое отверстие (тёмное пятно с мягкими краями).
  * contamination — пятно загрязнения (размытое цветное пятно).
  * copy_paste — копирование фрагмента из другой области того же изображения.

Для каждого сгенерированного изображения сохраняется:
  * модифицированное изображение (с дефектом);
  * segmentation mask (uint8, 0/255);
  * параметры генерации (JSON).

Явно помечается, что это СИНТЕТИЧЕСКИЕ классы — они не доказывают способность
распознавать реальные производственные дефекты.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

logger = logging.getLogger("kobo.synthetic")

DefectType = Literal[
    "scratch", "random_texture", "color_deviation", "hole", "contamination", "copy_paste"
]


@dataclass
class DefectParams:
    defect_type: DefectType
    severity: float  # 0..1, интенсивность дефекта
    location: tuple[int, int]  # (x, y) центр дефекта
    size: tuple[int, int]  # (w, h) размер области дефекта
    seed: int
    image_size: tuple[int, int]  # (w, h) исходного изображения
    # Дополнительные специфичные параметры.
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "DefectParams":
        return cls(**d)


class SyntheticDefectGenerator:
    """Генератор искусственных дефектов на нормальных изображениях."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

    def generate(
        self,
        image_rgb: np.ndarray,
        defect_type: DefectType,
        severity: float = 0.5,
        location: tuple[int, int] | None = None,
        size: tuple[int, int] | None = None,
        seed: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, DefectParams]:
        """Вернуть (modified_image, binary_mask, params).

        modified_image — RGB uint8 с дефектом.
        binary_mask — (H, W) uint8 {0, 255} область дефекта.
        """
        rng = np.random.default_rng(self.seed if seed is None else seed)
        h, w = image_rgb.shape[:2]

        if size is None:
            sz = max(20, int(min(w, h) * 0.15 * (0.5 + severity)))
            size = (sz, sz)

        dw, dh = size
        dw = max(1, min(int(dw), w))
        dh = max(1, min(int(dh), h))

        if location is None:
            # случайное место, отступая от краёв с учётом малых изображений.
            margin = min(30, max(0, min(w, h) // 2 - 1))
            low_x = margin
            high_x = max(low_x + 1, w - margin)
            low_y = margin
            high_y = max(low_y + 1, h - margin)
            x = int(rng.integers(low_x, high_x))
            y = int(rng.integers(low_y, high_y))
            location = (x, y)

        x, y = location
        x = max(0, min(int(x) - dw // 2, w - dw))
        y = max(0, min(int(y) - dh // 2, h - dh))

        mask = np.zeros((h, w), dtype=np.uint8)
        modified = image_rgb.copy()
        params = DefectParams(
            defect_type=defect_type,
            severity=float(np.clip(severity, 0.0, 1.0)),
            location=(x, y),
            size=(dw, dh),
            seed=int(rng.integers(0, 10**6)),
            image_size=(w, h),
        )

        if defect_type == "scratch":
            modified, mask = self._scratch(modified, mask, x, y, dw, dh, rng, severity, params)
        elif defect_type == "random_texture":
            modified, mask = self._random_texture(
                modified, mask, x, y, dw, dh, rng, severity, params
            )
        elif defect_type == "color_deviation":
            modified, mask = self._color_deviation(
                modified, mask, x, y, dw, dh, rng, severity, params
            )
        elif defect_type == "hole":
            modified, mask = self._hole(modified, mask, x, y, dw, dh, rng, severity, params)
        elif defect_type == "contamination":
            modified, mask = self._contamination(
                modified, mask, x, y, dw, dh, rng, severity, params
            )
        elif defect_type == "copy_paste":
            modified, mask = self._copy_paste(
                modified, mask, image_rgb, x, y, dw, dh, rng, severity, params
            )
        else:
            raise ValueError(f"Неизвестный тип дефекта: {defect_type}")

        mask = (mask > 0).astype(np.uint8) * 255
        return modified, mask, params

    # ----- отдельные симуляторы -----

    def _scratch(self, img, mask, x, y, dw, dh, rng, severity, params):
        # Линейная царапина: тёмная/светлая полоса с шумом, вдоль случайного угла.
        angle = float(rng.uniform(0, np.pi))
        length = int(max(dw, dh) * 0.8)
        cx, cy = x + dw // 2, y + dh // 2
        x2 = int(cx + length * np.cos(angle) / 2)
        y2 = int(cy + length * np.sin(angle) / 2)
        x1 = int(cx - length * np.cos(angle) / 2)
        y1 = int(cy - length * np.sin(angle) / 2)

        thickness = max(2, int(4 * severity))
        line_mask = np.zeros_like(mask, dtype=np.uint8)
        cv2.line(line_mask, (x1, y1), (x2, y2), color=255, thickness=thickness)
        mask = np.maximum(mask, line_mask)

        # цвет царапины: случайно светлая или тёмная, применяется строго по маске линии.
        bright = bool(rng.random() < 0.5)
        base = img[y : y + dh, x : x + dw].astype(np.float32)
        if bright:
            add = rng.normal(loc=60 * severity, scale=20, size=base.shape).astype(np.float32)
        else:
            add = -rng.normal(loc=60 * severity, scale=20, size=base.shape).astype(np.float32)
        # шум вдоль царапины.
        add += rng.normal(loc=0, scale=15 * severity, size=base.shape).astype(np.float32)
        patch = np.clip(base + add, 0, 255).astype(np.uint8)
        roi_mask = line_mask[y : y + dh, x : x + dw] > 0
        img[y : y + dh, x : x + dw][roi_mask] = patch[roi_mask]
        params.extra = {"angle": angle, "bright": bright, "thickness": thickness}
        return img, mask

    def _random_texture(self, img, mask, x, y, dw, dh, rng, severity, params):
        patch = img[y : y + dh, x : x + dw].astype(np.float32)
        noise = rng.normal(loc=0, scale=35 * severity, size=patch.shape).astype(np.float32)
        patch = np.clip(patch + noise, 0, 255).astype(np.uint8)
        img[y : y + dh, x : x + dw] = patch
        mask[y : y + dh, x : x + dw] = 255
        params.extra = {"noise_scale": float(35 * severity)}
        return img, mask

    def _color_deviation(self, img, mask, x, y, dw, dh, rng, severity, params):
        patch = img[y : y + dh, x : x + dw].astype(np.float32)
        shift = rng.uniform(-60, 60, size=(3,)).astype(np.float32) * severity
        patch = np.clip(patch + shift.reshape(1, 1, 3), 0, 255).astype(np.uint8)
        img[y : y + dh, x : x + dw] = patch
        mask[y : y + dh, x : x + dw] = 255
        params.extra = {"shift": shift.tolist()}
        return img, mask

    def _hole(self, img, mask, x, y, dw, dh, rng, severity, params):
        h, w = img.shape[:2]
        cx, cy = x + dw // 2, y + dh // 2
        radius = int(min(dw, dh) * 0.4 * (0.3 + 0.7 * severity))
        yy, xx = np.ogrid[:h, :w]
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        hole_mask = (dist <= radius).astype(np.uint8) * 255
        # тёмное отверстие с мягкими краями (размытие).
        hole_mask = cv2.GaussianBlur(hole_mask, (0, 0), sigmaX=max(1, radius // 4))
        factor = (1.0 - hole_mask / 255.0 * (0.6 + 0.4 * severity)).reshape(h, w, 1)
        img = np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)
        mask = np.maximum(mask, hole_mask)
        params.extra = {"radius": radius, "cx": cx, "cy": cy}
        return img, mask

    def _contamination(self, img, mask, x, y, dw, dh, rng, severity, params):
        cx, cy = x + dw // 2, y + dh // 2
        radius = int(min(dw, dh) * 0.5 * severity)
        yy, yy_ = np.ogrid[: img.shape[0], : img.shape[1]]
        dist = np.sqrt((yy_ - cx) ** 2 + (yy - cy) ** 2)
        spot = np.clip(1.0 - dist / max(radius, 1), 0, 1)
        spot = (
            cv2.GaussianBlur(
                (spot * 255).astype(np.uint8), (0, 0), sigmaX=max(1, radius // 3)
            ).astype(np.float32)
            / 255.0
        )
        color = rng.uniform(30, 200, size=(3,)).astype(np.float32)
        patch = img[y : y + dh, x : x + dw].astype(np.float32)
        s = spot[y : y + dh, x : x + dw]  # (dh, dw)
        patch = patch * (1 - s.reshape(dh, dw, 1) * severity) + color.reshape(1, 1, 3) * (
            s.reshape(dh, dw, 1) * severity
        )
        img[y : y + dh, x : x + dw] = np.clip(patch, 0, 255).astype(np.uint8)
        mask[y : y + dh, x : x + dw] = np.maximum(
            mask[y : y + dh, x : x + dw], (s > 0.3).astype(np.uint8) * 255
        )
        params.extra = {"radius": radius, "color": color.tolist()}
        return img, mask

    def _copy_paste(self, img, mask, source_img, x, y, dw, dh, rng, severity, params):
        # Копируем фрагмент из случайного места того же изображения.
        h, w = source_img.shape[:2]
        src_x = int(rng.integers(0, max(1, w - dw)))
        src_y = int(rng.integers(0, max(1, h - dh)))
        patch = source_img[src_y : src_y + dh, src_x : src_x + dw].copy()
        # лёгкое смещение цвета, чтобы вставка выглядела как дефект.
        shift = rng.uniform(-20, 20, size=(3,)).astype(np.float32) * severity
        patch = np.clip(patch.astype(np.float32) + shift.reshape(1, 1, 3), 0, 255).astype(np.uint8)
        img[y : y + dh, x : x + dw] = patch
        mask[y : y + dh, x : x + dw] = 255
        params.extra = {"src_x": src_x, "src_y": src_y}
        return img, mask


def save_defect(
    output_dir: str | Path,
    image_name: str,
    modified_image: np.ndarray,
    mask: np.ndarray,
    params: DefectParams,
) -> dict[str, Path]:
    """Сохранить модифицированное изображение, маску и параметры."""
    out = Path(output_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    (out / "params").mkdir(parents=True, exist_ok=True)

    img_path = out / "images" / f"{image_name}.png"
    mask_path = out / "masks" / f"{image_name}.png"
    params_path = out / "params" / f"{image_name}.json"

    # RGB -> BGR для OpenCV.
    cv2.imwrite(str(img_path), cv2.cvtColor(modified_image, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(mask_path), mask)
    with open(params_path, "w", encoding="utf-8") as f:
        json.dump(params.to_dict(), f, indent=2, ensure_ascii=False)

    return {"image": img_path, "mask": mask_path, "params": params_path}
