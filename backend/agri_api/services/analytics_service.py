from __future__ import annotations

from collections import Counter, deque
from datetime import datetime, timezone
from typing import Any

# Keep a bounded in-memory history. This is sufficient for local use and simple dashboards.
_events: deque[dict[str, Any]] = deque(maxlen=500)


def record_prediction_event(source: str, prediction: str, confidence: float | None = None) -> None:
    _events.append(
        {
            "source": source,
            "prediction": prediction,
            "confidence": confidence,
            "created_at": datetime.now(timezone.utc),
        }
    )


def get_analytics_summary() -> dict[str, Any]:
    now = datetime.now(timezone.utc)

    if not _events:
        return {
            "generated_at": now.isoformat(),
            "total_predictions": 0,
            "avg_confidence": None,
            "top_prediction": None,
            "source_breakdown": {"image": 0, "media": 0},
            "monthly_trend": {
                "labels": ["Jan", "Feb", "Mar", "Apr", "May", "Jun"],
                "counts": [0, 0, 0, 0, 0, 0],
            },
        }

    confidences = [event["confidence"] for event in _events if event.get("confidence") is not None]
    avg_confidence = round(sum(confidences) / len(confidences), 2) if confidences else None

    predictions = Counter(event["prediction"] for event in _events)
    sources = Counter(event["source"] for event in _events)

    month_labels: list[str] = []
    month_keys: list[tuple[int, int]] = []
    for offset in range(5, -1, -1):
        year = now.year
        month = now.month - offset
        while month <= 0:
            month += 12
            year -= 1
        month_keys.append((year, month))
        month_labels.append(datetime(year, month, 1, tzinfo=timezone.utc).strftime("%b"))

    month_counts = {key: 0 for key in month_keys}
    for event in _events:
        created = event["created_at"]
        key = (created.year, created.month)
        if key in month_counts:
            month_counts[key] += 1

    return {
        "generated_at": now.isoformat(),
        "total_predictions": len(_events),
        "avg_confidence": avg_confidence,
        "top_prediction": predictions.most_common(1)[0][0],
        "source_breakdown": {
            "image": sources.get("image", 0),
            "media": sources.get("media", 0),
        },
        "monthly_trend": {
            "labels": month_labels,
            "counts": [month_counts[key] for key in month_keys],
        },
    }
