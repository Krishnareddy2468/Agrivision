from flask import Blueprint, current_app, jsonify, request

from agri_api.services.media_service import predict_media
from agri_api.services.plant_service import predict_plant

predict_bp = Blueprint("predict", __name__)


@predict_bp.post("/predict")
def predict_plant_route():
    if "image" not in request.files:
        return jsonify({"error": "No image provided"}), 400

    try:
        result = predict_plant(request.files["image"], current_app.config["PLANT_MODEL_PATH"])
        return jsonify(result)
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 500
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Prediction failed: {exc}"}), 500


@predict_bp.post("/predict-media")
def predict_media_route():
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    try:
        result = predict_media(request.files["file"], current_app.config["MEDIA_MODEL_PATH"])
        return jsonify(result)
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 500
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Media prediction failed: {exc}"}), 500
