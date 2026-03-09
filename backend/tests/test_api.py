import os
import unittest

from agri_api import create_app


class ApiSmokeTests(unittest.TestCase):
    def setUp(self):
        os.environ["GEMINI_API_KEY"] = ""
        os.environ["OPENWEATHER_API_KEY"] = ""
        self.app = create_app().test_client()

    def test_health_ok(self):
        response = self.app.get("/api/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json().get("status"), "ok")

    def test_analytics_summary_shape(self):
        response = self.app.get("/api/analytics/summary")
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertIn("total_predictions", payload)
        self.assertIn("monthly_trend", payload)

    def test_predict_requires_image(self):
        response = self.app.post("/api/predict", data={})
        self.assertEqual(response.status_code, 400)

    def test_chat_rejects_non_agriculture_query(self):
        response = self.app.post("/api/chat", json={"message": "Write me a song about traffic"})
        self.assertEqual(response.status_code, 200)
        self.assertIn("agriculture", response.get_json().get("response", "").lower())

    def test_weather_requires_key(self):
        response = self.app.get("/api/weather?city=Vijayawada")
        self.assertEqual(response.status_code, 500)


if __name__ == "__main__":
    unittest.main()
