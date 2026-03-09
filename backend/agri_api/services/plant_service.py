from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from agri_api.constants import HEALTH_SUGGESTIONS, LABELS
from agri_api.services.model_bootstrap import ensure_model_file

_plant_model: Any = None


def _resolve_model_path(model_path: str) -> Path:
    path = Path(model_path)
    if path.is_absolute():
        return path
    return Path(__file__).resolve().parents[2] / model_path


def get_plant_model_status(model_path: str, model_blob: str, try_load: bool = False) -> dict[str, Any]:
    model_file = _resolve_model_path(model_path)
    status: dict[str, Any] = {
        "path": str(model_file),
        "exists": model_file.exists(),
        "loaded": _plant_model is not None,
    }

    if try_load and status["exists"] and not status["loaded"]:
        try:
            load_plant_model(model_path, model_blob)
            status["loaded"] = True
        except Exception as exc:
            status["load_error"] = str(exc)

    status["labels_count"] = len(LABELS)
    return status


def load_plant_model(model_path: str, model_blob: str) -> Any:
    global _plant_model
    if _plant_model is not None:
        return _plant_model

    model_file = _resolve_model_path(model_path)
    model_file = ensure_model_file(model_file, model_blob)

    import tensorflow as tf  # Lazy import because this is heavy.

    _plant_model = tf.keras.models.load_model(str(model_file), compile=False)
    return _plant_model


def preprocess_image(file_storage) -> np.ndarray:
    img = Image.open(file_storage)
    # Match Keras generator behavior while handling phone EXIF rotations.
    img = ImageOps.exif_transpose(img).convert("RGB")
    img = img.resize((224, 224), resample=Image.Resampling.NEAREST)
    img_array = np.array(img) / 255.0
    return np.expand_dims(img_array, axis=0)


def predict_plant(
    file_storage,
    model_path: str,
    model_blob: str,
    min_confidence: float,
) -> dict[str, Any]:
    model = load_plant_model(model_path, model_blob)
    img_array = preprocess_image(file_storage)

    predictions = model.predict(img_array, verbose=0)
    if predictions.shape[1] != len(LABELS):
        raise ValueError("Mismatch between model output and labels")

    scores = predictions[0]
    predicted_index = int(np.argmax(scores))
    predicted_class = LABELS[predicted_index]
    confidence = float(scores[predicted_index])
    suggestion = HEALTH_SUGGESTIONS.get(predicted_class, "No specific advice available.")
    uncertain = confidence * 100 < min_confidence

    top_indices = np.argsort(scores)[::-1][:3]
    top_predictions = [
        {"label": LABELS[int(index)], "confidence": round(float(scores[int(index)]) * 100, 2)}
        for index in top_indices
    ]

    if uncertain:
        return {
            "prediction": "Uncertain",
            "best_match": predicted_class,
            "confidence": round(confidence * 100, 2),
            "suggestion": (
                "Model is not confident enough for a reliable diagnosis. Capture a single affected leaf in daylight "
                "with plain background and re-upload."
            ),
            "uncertain": True,
            "top_predictions": top_predictions,
            "note": "Low-confidence prediction. Result should not be used as final diagnosis.",
        }

    return {
        "prediction": predicted_class,
        "best_match": predicted_class,
        "confidence": round(confidence * 100, 2),
        "suggestion": suggestion,
        "uncertain": False,
        "top_predictions": top_predictions,
        "note": "",
    }
