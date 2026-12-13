#!/usr/bin/env python3
"""Integration tests for KŌБО inference, evaluation, and API."""

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from kobo.evaluation.metrics import (
    _safe_auroc,
    calibrate_threshold,
    compute_image_level,
    compute_pixel_level,
)
from kobo.inference.predictor import (
    PatchcorePredictor,
    compute_patchcore_scores,
    load_artifacts,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_ROOT = PROJECT_ROOT / "artifacts"
DATA_ROOT = PROJECT_ROOT / "data/raw/mvtec_ad"


class TestPredictorIntegration:
    """Интеграционные тесты предиктора (требуют обученные артефакты)."""

    @pytest.fixture(scope="class")
    def predictor(self):
        """Загрузить предиктор, если артефакты есть."""
        try:
            p = PatchcorePredictor(
                category="bottle",
                artifacts_root=ARTIFACTS_ROOT,
                image_size=256,
                use_onnx=True,
            )
            return p
        except Exception:
            pytest.skip("Артефакты обучения не найдены")

    def test_predict_normal(self, predictor):
        result = predictor.predict(DATA_ROOT / "bottle/test/good/000.png")
        assert result.anomaly_map.shape == (900, 900)
        assert isinstance(result.is_anomalous, bool)
        assert isinstance(result.anomaly_score, float)
        assert result.threshold > 0
        assert result.threshold == pytest.approx(predictor.metadata["threshold"], rel=1e-5)
        assert result.is_anomalous is False

    def test_predict_defect(self, predictor):
        result = predictor.predict(DATA_ROOT / "bottle/test/broken_large/000.png")
        assert result.is_anomalous is True
        assert result.anomaly_score > result.threshold
        assert len(result.regions) >= 1
        for r in result.regions:
            assert r.x >= 0 and r.y >= 0
            assert r.width > 0 and r.height > 0
            assert r.score >= 0

    def test_consistent_scores(self, predictor):
        """Повторный вызов на том же изображении даёт одинаковый результат."""
        path = DATA_ROOT / "bottle/test/good/000.png"
        r1 = predictor.predict(path)
        r2 = predictor.predict(path)
        assert abs(r1.anomaly_score - r2.anomaly_score) < 1e-5

    def test_pytorch_fallback_parity(self, predictor):
        """Резервная ветка PyTorch работает и согласуется с ONNX."""
        pt_predictor = PatchcorePredictor(
            category="bottle",
            artifacts_root=ARTIFACTS_ROOT,
            image_size=256,
            use_onnx=False,
        )
        path = DATA_ROOT / "bottle/test/broken_large/000.png"
        onnx_res = predictor.predict(path)
        pt_res = pt_predictor.predict(path)
        assert abs(onnx_res.anomaly_score - pt_res.anomaly_score) < 1e-3
        assert pt_res.is_anomalous == onnx_res.is_anomalous


class TestPatchcoreScoring:
    """Тесты функции скоринга PatchCore."""

    def test_empty_memory_bank_raises(self):
        emb = np.ones((4, 8), dtype=np.float32)
        empty_mb = np.zeros((0, 8), dtype=np.float32)
        with pytest.raises(ValueError, match="empty"):
            compute_patchcore_scores(emb, empty_mb, nn_k=3)

    def test_reweighted_score_matches_patchcore_formula(self):
        mb = np.array([[0.0, 0.0], [1.0, 0.0], [5.0, 0.0]], dtype=np.float32)
        q = np.array([[0.1, 0.0], [3.0, 0.0]], dtype=np.float32)
        patch_scores, locations, img_score = compute_patchcore_scores(q, mb, nn_k=3)
        assert locations.tolist() == [0, 1]
        assert patch_scores[1] == pytest.approx(2.0, abs=1e-5)
        # Support neighbors of prototype [1,0] are [1,0], [0,0], [5,0] -> distances from [3,0]: [2, 3, 2]
        d = np.array([2.0, 3.0, 2.0])
        probs = np.exp(d - d.max()) / np.sum(np.exp(d - d.max()))
        expected = (1.0 - probs[0]) * 2.0
        assert img_score == pytest.approx(expected, abs=1e-5)


class TestMetrics:
    """Тесты метрик оценки."""

    def test_safe_auroc_both_classes(self):
        y_true = np.array([0, 0, 1, 1])
        y_score = np.array([0.1, 0.2, 0.8, 0.9])
        auc = _safe_auroc(y_true, y_score)
        assert auc is not None
        assert 0 <= auc <= 1

    def test_safe_auroc_single_class(self):
        y_true = np.array([0, 0, 0])
        y_score = np.array([0.1, 0.2, 0.3])
        auc = _safe_auroc(y_true, y_score)
        assert auc is None

    def test_compute_image_level_perfect(self):
        y_true = np.array([0, 0, 1, 1])
        y_score = np.array([0.1, 0.2, 0.8, 0.9])
        metrics = compute_image_level(y_true, y_score, threshold=0.5)
        assert metrics.image_auroc == pytest.approx(1.0, abs=0.01)
        assert metrics.precision == 1.0
        assert metrics.recall == 1.0
        assert metrics.f1 == 1.0

    def test_compute_image_level_all_normal(self):
        y_true = np.array([0, 0, 0])
        y_score = np.array([0.1, 0.2, 0.3])
        metrics = compute_image_level(y_true, y_score, threshold=0.5)
        assert metrics.precision is None or metrics.precision == 0.0

    def test_compute_pixel_level(self):
        y_true = np.zeros((10, 10), dtype=int)
        y_true[3:7, 3:7] = 1
        y_score = np.zeros((10, 10), dtype=float)
        y_score[3:7, 3:7] = 0.9
        metrics = compute_pixel_level(y_true.ravel(), y_score.ravel(), threshold=0.5)
        assert metrics.pixel_auroc is not None
        assert metrics.pixel_auroc > 0.9

    def test_calibrate_threshold(self):
        val_scores = np.array([10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0])
        thresh = calibrate_threshold(val_scores, target_fpr_percent=20.0)
        # 20% FPR -> 80th percentile (numpy uses linear interpolation)
        assert thresh == pytest.approx(19.6, abs=0.1)


class TestArtifactsLoading:
    """Тесты загрузки артефактов."""

    def test_load_artifacts_exist(self):
        artifacts = load_artifacts("bottle", ARTIFACTS_ROOT)
        assert artifacts.category == "bottle"
        assert artifacts.memory_bank_path.exists()
        assert artifacts.onnx_path.exists()

    def test_memory_bank_shape(self):
        import json

        artifacts = load_artifacts("bottle", ARTIFACTS_ROOT)
        with open(artifacts.metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        mb = np.load(artifacts.memory_bank_path)
        assert mb.ndim == 2 and mb.shape[0] > 0 and mb.shape[1] == 1536
        assert list(mb.shape) == metadata["memory_bank_shape"]
        assert mb.dtype == np.float32


class TestAPIContracts:
    """Тесты контрактов API и HTTP-эндпоинтов."""

    @pytest.fixture(scope="class")
    def predictor(self):
        try:
            p = PatchcorePredictor(
                category="bottle",
                artifacts_root=ARTIFACTS_ROOT,
                image_size=256,
                use_onnx=True,
            )
            return p
        except Exception:
            pytest.skip("Артефакты обучения не найдены")

    def test_inspect_response_schema(self, predictor):
        result = predictor.predict(DATA_ROOT / "bottle/test/good/000.png")

        assert hasattr(result, "is_anomalous")
        assert hasattr(result, "anomaly_score")
        assert hasattr(result, "threshold")
        assert hasattr(result, "anomaly_map")
        assert hasattr(result, "binary_mask")
        assert hasattr(result, "regions")
        assert hasattr(result, "original_size")

        for r in result.regions:
            assert hasattr(r, "x")
            assert hasattr(r, "y")
            assert hasattr(r, "width")
            assert hasattr(r, "height")
            assert hasattr(r, "score")

    def test_fastapi_endpoints_cors_and_threshold(self):
        from kobo.api import server as api_server

        client = TestClient(api_server.app)

        # /health contract
        h = client.get("/health")
        assert h.status_code == 200
        h_json = h.json()
        assert h_json["status"] == "ok"
        assert h_json["model_loaded"] is True
        assert h_json["load_error"] is None

        # Degraded /health returns 503 with load_error
        orig_loaded = api_server.model_loaded
        orig_err = api_server.load_error
        try:
            api_server.model_loaded = False
            api_server.load_error = "simulated failure"
            h_deg = client.get("/health")
            assert h_deg.status_code == 503
            assert h_deg.json()["status"] == "degraded"
            assert h_deg.json()["load_error"] == "simulated failure"
        finally:
            api_server.model_loaded = orig_loaded
            api_server.load_error = orig_err

        # CORS preflight
        opt = client.options(
            "/v1/inspect",
            headers={
                "Origin": "http://localhost:5174",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert opt.status_code == 200
        assert opt.headers.get("access-control-allow-origin") == "http://localhost:5174"

        # Empty filename -> 400
        bad = client.post("/v1/inspect", files={"file": ("", b"abc", "image/png")})
        assert bad.status_code in (400, 422)

        # Real inspection + threshold override + artifact fetch + path traversal guard
        img_path = DATA_ROOT / "bottle/test/broken_large/000.png"
        with open(img_path, "rb") as f:
            resp_default = client.post(
                "/v1/inspect", files={"file": ("000.png", f, "image/png")}
            )
        assert resp_default.status_code == 200
        data_default = resp_default.json()
        assert data_default["is_anomalous"] is True

        with open(img_path, "rb") as f:
            resp_high = client.post(
                "/v1/inspect?threshold=100.0",
                files={"file": ("000.png", f, "image/png")},
            )
        assert resp_high.status_code == 200
        data_high = resp_high.json()
        assert data_high["threshold"] == pytest.approx(100.0)
        assert data_high["is_anomalous"] is False

        heatmap_url = data_default["visualizations"]["heatmap_url"]
        art = client.get(heatmap_url)
        assert art.status_code == 200
        assert art.headers["content-type"].startswith("image/png")

        trav = client.get("/artifacts/../../etc/passwd")
        assert trav.status_code in (403, 404)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
