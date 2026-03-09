from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from agri_api.services.model_bootstrap import ensure_model_file

_media_model: Any = None


def _resolve_model_path(model_path: str) -> Path:
    path = Path(model_path)
    if path.is_absolute():
        return path
    return Path(__file__).resolve().parents[2] / model_path


def get_media_model_status(model_path: str, model_blob: str, try_load: bool = False) -> dict[str, Any]:
    model_file = _resolve_model_path(model_path)
    status: dict[str, Any] = {
        "path": str(model_file),
        "exists": model_file.exists(),
        "loaded": _media_model is not None,
    }

    if try_load and status["exists"] and not status["loaded"]:
        try:
            load_media_model(model_path, model_blob)
            status["loaded"] = True
        except Exception as exc:
            status["load_error"] = str(exc)

    return status


def load_media_model(model_path: str, model_blob: str) -> Any:
    global _media_model
    if _media_model is not None:
        return _media_model

    model_file = _resolve_model_path(model_path)
    model_file = ensure_model_file(model_file, model_blob)

    from ultralytics import YOLO  # Lazy import because this is heavy.

    _media_model = YOLO(str(model_file))
    return _media_model


def _predict_image(file_storage, model) -> dict:
    image = Image.open(file_storage).convert("RGB")
    results = model(np.array(image))
    count = len(results[0].boxes)
    return {"prediction": f"Detected {count} coconuts", "count": count, "type": "image"}


def _predict_video(file_storage, model) -> dict:
    suffix = Path(file_storage.filename or "upload.mp4").suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        file_storage.save(temp_file.name)
        temp_video_path = temp_file.name

    try:
        cap = cv2.VideoCapture(temp_video_path)
        total_count = 0
        frame_count = 0
        frame_interval = 30

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            if frame_count % frame_interval == 0:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = model(frame_rgb)
                total_count += len(results[0].boxes)

        cap.release()
        return {
            "prediction": f"Total detected coconuts: {total_count}",
            "count": total_count,
            "processed_frames": frame_count,
            "type": "video",
        }
    finally:
        if os.path.exists(temp_video_path):
            os.remove(temp_video_path)


def predict_media(file_storage, model_path: str, model_blob: str) -> dict:
    model = load_media_model(model_path, model_blob)
    filename = (file_storage.filename or "").lower()

    if filename.endswith((".png", ".jpg", ".jpeg")):
        return _predict_image(file_storage, model)

    if filename.endswith((".mp4", ".avi", ".mov", ".mkv")):
        return _predict_video(file_storage, model)

    raise ValueError("Unsupported file type")
