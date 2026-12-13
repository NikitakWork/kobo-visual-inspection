#!/usr/bin/env python3
"""Unit tests for KŌБО preprocessing and synthetic modules."""

import pytest
import numpy as np
import cv2
from pathlib import Path

from kobo.preprocessing.pipeline import (
    validate_image_file,
    load_image,
    resize_image,
    normalize_image,
    to_tensor,
    PreprocessingPipeline,
    threshold_map,
    find_regions,
    resize_anomaly_map,
    AnomalyRegion,
    InferenceResult,
)
from kobo.synthetic.generator import SyntheticDefectGenerator, DefectParams


class TestImageValidation:
    """Тесты валидации изображений."""

    def test_valid_png(self, tmp_path):
        img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        path = tmp_path / "test.png"
        cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        meta = validate_image_file(str(path))
        assert meta.width == 100
        assert meta.height == 100
        assert meta.channels == 3

    def test_missing_file(self):
        with pytest.raises(ValueError, match="Файл не найден"):
            validate_image_file("/nonexistent/path.png")

    def test_unsupported_extension(self, tmp_path):
        path = tmp_path / "test.xyz"
        path.write_text("dummy")
        with pytest.raises(ValueError, match="Неподдерживаемое расширение"):
            validate_image_file(str(path))

    def test_empty_file(self, tmp_path):
        path = tmp_path / "empty.png"
        path.touch()
        with pytest.raises(ValueError, match="Пустой файл"):
            validate_image_file(str(path))


class TestLoadImage:
    """Тесты загрузки и конвертации BGR->RGB."""

    def test_bgr_to_rgb(self, tmp_path):
        # Создаём изображение с известным цветом (красный в RGB)
        img_rgb = np.zeros((50, 50, 3), dtype=np.uint8)
        img_rgb[:, :, 0] = 255  # Red channel
        path = tmp_path / "red.png"
        cv2.imwrite(str(path), cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))

        loaded, meta = load_image(str(path))
        assert loaded.shape == (50, 50, 3)
        # Красный должен остаться красным после BGR->RGB
        assert loaded[0, 0, 0] == 255
        assert loaded[0, 0, 1] == 0
        assert loaded[0, 0, 2] == 0


class TestResizeNormalize:
    """Тесты ресайза и нормализации."""

    def test_resize_to_square(self):
        img = np.random.randint(0, 255, (200, 150, 3), dtype=np.uint8)
        resized = resize_image(img, 64, "bilinear")
        assert resized.shape == (64, 64, 3)

    def test_normalize_range(self):
        img = np.full((32, 32, 3), 128, dtype=np.uint8)
        norm = normalize_image(img, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        # (128/255 - 0.5)/0.5 ≈ 0
        assert abs(norm[0, 0, 0]) < 0.02

    def test_to_tensor_chw(self):
        img = np.random.rand(32, 32, 3).astype(np.float32)
        tensor = to_tensor(img)
        assert tensor.shape == (3, 32, 32)


class TestPreprocessingPipeline:
    """Тесты полного конвейера."""

    def test_run_from_file(self, tmp_path):
        img = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
        path = tmp_path / "test.png"
        cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

        pipe = PreprocessingPipeline(image_size=224)
        result = pipe.run(str(path))
        assert result.tensor.shape == (3, 224, 224)
        assert result.original.shape == (200, 200, 3)
        assert result.meta.width == 200

    def test_run_from_array(self):
        img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        pipe = PreprocessingPipeline(image_size=64)
        from kobo.preprocessing.pipeline import ImageMeta

        meta = ImageMeta(path="<array>", width=100, height=100, channels=3, size_bytes=-1)
        result = pipe.run_array(img, meta)
        assert result.tensor.shape == (3, 64, 64)

    def test_run_from_array_grayscale_2d(self):
        img = np.random.randint(0, 255, (80, 90), dtype=np.uint8)
        pipe = PreprocessingPipeline(image_size=64)
        result = pipe.run_array(img)
        assert result.tensor.shape == (3, 64, 64)
        assert result.meta.width == 90
        assert result.meta.height == 80
        assert result.meta.channels == 1


class TestAnomalyMapProcessing:
    """Тесты обработки карты аномалий."""

    def test_resize_anomaly_map(self):
        am = np.random.rand(16, 16).astype(np.float32)
        resized = resize_anomaly_map(am, (100, 80))
        assert resized.shape == (80, 100)

    def test_threshold_map(self):
        am = np.array([[0.1, 0.9], [0.5, 0.4]], dtype=np.float32)
        binary = threshold_map(am, 0.5)
        assert binary.shape == (2, 2)
        assert binary[0, 0] == 0
        assert binary[0, 1] == 255
        assert binary[1, 0] == 0
        assert binary[1, 1] == 0

    def test_find_regions_simple(self):
        mask = np.zeros((100, 100), dtype=np.uint8)
        cv2.rectangle(mask, (10, 10), (30, 30), 255, -1)
        cv2.rectangle(mask, (50, 50), (70, 70), 255, -1)

        am = np.zeros((100, 100), dtype=np.float32)
        am[10:30, 10:30] = 0.9
        am[50:70, 50:70] = 0.6

        regions = find_regions(mask, min_area=50, top_k=5, anomaly_map=am)
        assert len(regions) == 2
        # Первый регион — с большим score
        assert regions[0].score > regions[1].score


class TestSyntheticDefects:
    """Тесты генерации синтетических дефектов."""

    def setup_method(self):
        self.gen = SyntheticDefectGenerator(seed=42)
        self.img = np.ones((200, 200, 3), dtype=np.uint8) * 128

    def test_scratch(self):
        mod, mask, params = self.gen.generate(self.img, "scratch", severity=0.5)
        assert mod.shape == self.img.shape
        assert mask.shape == self.img.shape[:2]
        assert params.defect_type == "scratch"
        assert np.any(mask > 0)
        # Pixels outside the binary mask must remain identical to the input image.
        outside = mask == 0
        assert np.array_equal(mod[outside], self.img[outside])

    def test_small_image_bounds(self):
        small_img = np.ones((40, 40, 3), dtype=np.uint8) * 128
        for defect_type in (
            "scratch",
            "random_texture",
            "color_deviation",
            "hole",
            "contamination",
            "copy_paste",
        ):
            mod, mask, _params = self.gen.generate(small_img, defect_type, severity=0.5)
            assert mod.shape == small_img.shape
            assert mask.shape == small_img.shape[:2]

    def test_random_texture(self):
        mod, mask, params = self.gen.generate(self.img, "random_texture", severity=0.5)
        assert params.defect_type == "random_texture"
        assert np.any(mask > 0)

    def test_color_deviation(self):
        mod, mask, params = self.gen.generate(self.img, "color_deviation", severity=0.5)
        assert params.defect_type == "color_deviation"
        assert np.any(mask > 0)

    def test_hole(self):
        mod, mask, params = self.gen.generate(self.img, "hole", severity=0.5)
        assert params.defect_type == "hole"
        assert np.any(mask > 0)

    def test_contamination(self):
        mod, mask, params = self.gen.generate(self.img, "contamination", severity=0.5)
        assert params.defect_type == "contamination"
        assert np.any(mask > 0)

    def test_copy_paste(self):
        mod, mask, params = self.gen.generate(self.img, "copy_paste", severity=0.5)
        assert params.defect_type == "copy_paste"
        assert np.any(mask > 0)

    def test_params_serialization(self):
        _, _, params = self.gen.generate(self.img, "scratch", severity=0.3, location=(50, 50))
        d = params.to_dict()
        assert d["defect_type"] == "scratch"
        assert d["severity"] == 0.3
        # Location may be clamped to stay within image boundaries.
        assert d["location"][0] >= 0 and d["location"][1] >= 0
        restored = DefectParams.from_dict(d)
        assert restored.defect_type == "scratch"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
