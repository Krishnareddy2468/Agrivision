from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from agri_api.constants import HEALTH_SUGGESTIONS, LABELS

_plant_model: Any = None


def _resolve_model_path(model_path: str) -> Path:
    path = Path(model_path)
    if path.is_absolute():
        return path
    return Path(__file__).resolve().parents[2] / model_path


def load_plant_model(model_path: str) -> Any:
    global _plant_model
    if _plant_model is not None:
        return _plant_model

    model_file = _resolve_model_path(model_path)
    if not model_file.exists():
        raise FileNotFoundError(f"Plant model not found at: {model_file}")

    import tensorflow as tf  # Lazy import because this is heavy.

    _plant_model = tf.keras.models.load_model(str(model_file), compile=False)
    return _plant_model


def preprocess_image(file_storage) -> np.ndarray:
    img = Image.open(file_storage).convert("RGB")
    img = img.resize((224, 224))
    img_array = np.array(img) / 255.0
    return np.expand_dims(img_array, axis=0)


def predict_plant(file_storage, model_path: str) -> dict[str, Any]:
    model = load_plant_model(model_path)
    img_array = preprocess_image(file_storage)

    predictions = model.predict(img_array)
    if predictions.shape[1] != len(LABELS):
        raise ValueError("Mismatch between model output and labels")

    predicted_class = LABELS[int(np.argmax(predictions[0]))]
    confidence = float(np.max(predictions[0]))
    suggestion = HEALTH_SUGGESTIONS.get(predicted_class, "No specific advice available.")

    return {
        "prediction": predicted_class,
        "confidence": round(confidence * 100, 2),
        "suggestion": suggestion,
    }
