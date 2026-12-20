"""Structured prediction logging (no PII/request bodies) and in-memory metrics."""

from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np

LOG_PATH = Path("logs/predictions.jsonl")


class MetricsTracker:
    """Tracks counters, last-100 cancel-flag gauge, latency distribution, and JSONL logs."""

    def __init__(self, log_path: Path = LOG_PATH) -> None:
        self.log_path = log_path
        self.total_predictions = 0
        self.total_errors = 0
        self.recent_cancel_flags: deque[int] = deque(maxlen=100)
        self.latencies_ms: list[float] = []

    def record_error(self) -> None:
        self.total_errors += 1

    def record_prediction(
        self,
        endpoint: str,
        model_version: str,
        prediction: float | int | bool,
        confidence: float,
        latency_ms: float,
        cancel_flag: bool | None = None,
    ) -> dict:
        self.total_predictions += 1
        self.latencies_ms.append(float(latency_ms))
        if cancel_flag is not None:
            self.recent_cancel_flags.append(int(bool(cancel_flag)))

        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_version": model_version,
            "endpoint": endpoint,
            "prediction": prediction,
            "confidence": round(float(confidence), 6),
            "latency_ms": round(float(latency_ms), 3),
        }
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        return entry

    def summary(self) -> dict:
        arr = np.array(self.latencies_ms, dtype=float) if self.latencies_ms else np.array([0.0])
        p50, p95, p99 = np.percentile(arr, [50, 95, 99])
        gauge = (
            sum(self.recent_cancel_flags) / len(self.recent_cancel_flags)
            if self.recent_cancel_flags
            else 0.0
        )
        return {
            "total_predictions": self.total_predictions,
            "total_errors": self.total_errors,
            "cancel_flag_rate_last_100": round(float(gauge), 4),
            "latency_p50_ms": round(float(p50), 3),
            "latency_p95_ms": round(float(p95), 3),
            "latency_p99_ms": round(float(p99), 3),
        }
