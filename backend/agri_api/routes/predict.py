from flask import Blueprint, current_app, jsonify, request

from agri_api.services.analytics_service import record_prediction_event
from agri_api.services.media_service import get_media_model_status, predict_media
from agri_api.services.plant_service import get_plant_model_status, predict_plant

predict_bp = Blueprint("predict", __name__)


@predict_bp.post("/predict")
def predict_plant_route():
    if "image" not in request.files:
        return jsonify({"error": "No image provided"}), 400

    try:
        result = predict_plant(
            request.files["image"],
            current_app.config["PLANT_MODEL_PATH"],
            current_app.config["PLANT_MODEL_BLOB"],
            current_app.config["PLANT_MIN_CONFIDENCE"],
        )
        record_prediction_event("image", result.get("prediction", "unknown"), result.get("confidence"))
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
        result = predict_media(
            request.files["file"],
            current_app.config["MEDIA_MODEL_PATH"],
            current_app.config["MEDIA_MODEL_BLOB"],
        )
        record_prediction_event("media", result.get("prediction", "unknown"))
        return jsonify(result)
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 500
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Media prediction failed: {exc}"}), 500


@predict_bp.get("/model-status")
def model_status_route():
    try_load = request.args.get("load", "false").lower() in {"1", "true", "yes"}
    plant = get_plant_model_status(
        current_app.config["PLANT_MODEL_PATH"],
        current_app.config["PLANT_MODEL_BLOB"],
        try_load=try_load,
    )
    media = get_media_model_status(
        current_app.config["MEDIA_MODEL_PATH"],
        current_app.config["MEDIA_MODEL_BLOB"],
        try_load=try_load,
    )

    status_code = 200 if plant["exists"] and media["exists"] else 500
    return (
        jsonify(
            {
                "overall": "ok" if status_code == 200 else "missing_model_file",
                "plant_model": plant,
                "media_model": media,
            }
        ),
        status_code,
    )
