import requests
from flask import Blueprint, current_app, jsonify, request

weather_bp = Blueprint("weather", __name__)


@weather_bp.get("/weather")
def weather_route():
    city = request.args.get("city", "Vijayawada")
    api_key = current_app.config.get("OPENWEATHER_API_KEY", "")

    if not api_key:
        return jsonify({"error": "OPENWEATHER_API_KEY is not configured"}), 500

    url = "https://api.openweathermap.org/data/2.5/weather"
    resp = requests.get(
        url,
        params={"q": city, "appid": api_key, "units": "metric"},
        timeout=15,
    )

    try:
        payload = resp.json()
    except Exception:
        payload = {"error": "Invalid response from weather provider"}

    return jsonify(payload), resp.status_code
