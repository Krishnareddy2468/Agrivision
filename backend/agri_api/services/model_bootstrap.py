from __future__ import annotations

import os
from pathlib import Path


def ensure_model_file(local_path: Path, blob_name: str) -> Path:
    """Ensure a model file exists locally; optionally download from GCS if configured."""
    if local_path.exists():
        return local_path

    bucket = os.getenv("MODEL_GCS_BUCKET", "").strip()
    if not bucket:
        raise FileNotFoundError(f"Model not found at: {local_path}")

    # Imported lazily so local users without this dependency are unaffected unless GCS bootstrapping is enabled.
    from google.cloud import storage

    local_path.parent.mkdir(parents=True, exist_ok=True)

    client = storage.Client()
    storage_bucket = client.bucket(bucket)
    blob = storage_bucket.blob(blob_name)
    if not blob.exists(client):
        raise FileNotFoundError(f"GCS model object not found: gs://{bucket}/{blob_name}")

    blob.download_to_filename(str(local_path))
    return local_path
