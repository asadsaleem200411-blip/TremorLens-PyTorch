
import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import app, cache


class TestTremorLensAPI(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client_context = TestClient(app)
        cls.client = cls.client_context.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client_context.__exit__(None, None, None)

    def setUp(self):
        cache.clear()

    # --------------------------------------------------
    # HEALTH AND READINESS
    # --------------------------------------------------

    def test_health_endpoint(self):
        response = self.client.get("/api/v1/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["status"],
            "healthy",
        )

    def test_readiness_endpoint(self):
        response = self.client.get("/api/v1/ready")

        self.assertEqual(response.status_code, 200)
        self.assertTrue(
            response.json()["model_loaded"]
        )

    # --------------------------------------------------
    # PREDICTION
    # --------------------------------------------------

    def test_prediction_and_cache_hit(self):
        payload = {
            "latitude": 34.05,
            "longitude": -118.25,
            "magnitude": 4.5,
            "mag_type": "ml",
        }

        first = self.client.post(
            "/api/v1/predict",
            json=payload,
        )

        second = self.client.post(
            "/api/v1/predict",
            json=payload,
        )

        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 200)

        self.assertEqual(
            first.json()["cache"],
            "miss",
        )

        self.assertEqual(
            second.json()["cache"],
            "hit",
        )

        self.assertEqual(
            first.json()["estimated_depth_km"],
            second.json()["estimated_depth_km"],
        )

    # --------------------------------------------------
    # REQUEST VALIDATION
    # --------------------------------------------------

    def test_invalid_coordinates(self):
        payload = {
            "latitude": 95,
            "longitude": 10,
            "magnitude": 4.5,
            "mag_type": "ml",
        }

        response = self.client.post(
            "/api/v1/predict",
            json=payload,
        )

        self.assertEqual(response.status_code, 422)

    def test_unexpected_request_field_rejected(self):
        payload = {
            "latitude": 34.05,
            "longitude": -118.25,
            "magnitude": 4.5,
            "mag_type": "ml",
            "unexpected_field": "invalid",
        }

        response = self.client.post(
            "/api/v1/predict",
            json=payload,
        )

        self.assertEqual(response.status_code, 422)

    def test_empty_magnitude_type_rejected(self):
        payload = {
            "latitude": 34.05,
            "longitude": -118.25,
            "magnitude": 4.5,
            "mag_type": "",
        }

        response = self.client.post(
            "/api/v1/predict",
            json=payload,
        )

        self.assertEqual(response.status_code, 422)

    def test_whitespace_magnitude_type_rejected(self):
        payload = {
            "latitude": 34.05,
            "longitude": -118.25,
            "magnitude": 4.5,
            "mag_type": "   ",
        }

        response = self.client.post(
            "/api/v1/predict",
            json=payload,
        )

        self.assertEqual(response.status_code, 422)

    # --------------------------------------------------
    # REQUEST MONITORING
    # --------------------------------------------------

    def test_request_monitoring_headers(self):
        response = self.client.get(
            "/api/v1/health"
        )

        self.assertEqual(response.status_code, 200)

        self.assertTrue(
            response.headers.get("X-Request-ID")
        )

        self.assertTrue(
            response.headers.get("X-Process-Time-Ms")
        )

    # --------------------------------------------------
    # CACHE STATISTICS
    # --------------------------------------------------

    def test_cache_statistics(self):
        response = self.client.get(
            "/api/v1/cache/stats"
        )

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.json()["cache"]["max_entries"],
            256,
        )

    # --------------------------------------------------
    # CACHE ADMINISTRATION SECURITY
    # --------------------------------------------------

    def test_cache_clear_requires_configuration(self):
        with patch.dict(
            os.environ,
            {},
            clear=True,
        ):
            response = self.client.post(
                "/api/v1/cache/clear"
            )

        self.assertEqual(response.status_code, 503)

    def test_cache_clear_rejects_invalid_token(self):
        with patch.dict(
            os.environ,
            {"CACHE_ADMIN_TOKEN": "test-secret"},
        ):
            response = self.client.post(
                "/api/v1/cache/clear",
                headers={
                    "X-Admin-Token": "wrong-token"
                },
            )

        self.assertEqual(response.status_code, 403)

    def test_cache_clear_accepts_valid_token(self):
        cache.set("test-entry", 10)

        with patch.dict(
            os.environ,
            {"CACHE_ADMIN_TOKEN": "test-secret"},
        ):
            response = self.client.post(
                "/api/v1/cache/clear",
                headers={
                    "X-Admin-Token": "test-secret"
                },
            )

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.json()["removed_entries"],
            1,
        )


if __name__ == "__main__":
    unittest.main()
