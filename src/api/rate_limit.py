"""Prosty limit żądań POST /predict/ na adres IP (okno 60 s)."""

from __future__ import annotations

import threading
import time

from fastapi import HTTPException, Request

from utils.config import get_settings

_lock = threading.Lock()
_timestamps: dict[str, list[float]] = {}


def clear_predict_rate_limits() -> None:
    """Do testów — zeruje liczniki limitu."""
    with _lock:
        _timestamps.clear()


def _prune_window(now: float, stamps: list[float], window_sec: float) -> list[float]:
    return [t for t in stamps if now - t < window_sec]


def check_predict_rate_limit(request: Request) -> None:
    limit = get_settings().api_predict_rate_limit_per_minute
    if limit <= 0:
        return
    client = request.client
    ip = client.host if client else "unknown"
    now = time.monotonic()
    window = 60.0
    with _lock:
        stamps = _timestamps.get(ip, [])
        stamps = _prune_window(now, stamps, window)
        if len(stamps) >= limit:
            raise HTTPException(
                status_code=429,
                detail="Zbyt wiele żądań. Spróbuj ponownie za chwilę.",
            )
        stamps.append(now)
        _timestamps[ip] = stamps
