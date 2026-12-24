"""Lightweight, thread-safe pipeline metrics (no external monitoring framework)."""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any

from .frame import Frame


class Metrics:
    """Collects counters, FPS and latency measurements using monotonic clocks."""

    def __init__(self, fps_window_seconds: float = 2.0) -> None:
        self._lock = threading.Lock()
        self._start_ns = time.monotonic_ns()
        self._fps_window_ns = int(fps_window_seconds * 1e9)
        self._received_times: deque[int] = deque()
        self._processed_times: deque[int] = deque()
        self._frames_received = 0
        self._frames_processed = 0
        self._frames_dropped = 0
        self._last_sequence: int | None = None
        self._connected = False
        self._transport_latency_ms: float | None = None
        self._transport_latency_sum_ms = 0.0
        self._transport_latency_count = 0
        self._classification_latency_ms: float | None = None
        self._classification_latency_sum_ms = 0.0
        self._classification_latency_count = 0

    @staticmethod
    def _prune_and_rate(times: deque[int], now_ns: int, window_ns: int) -> float:
        cutoff = now_ns - window_ns
        while times and times[0] < cutoff:
            times.popleft()
        if len(times) < 2:
            return 0.0
        span = times[-1] - times[0]
        if span <= 0:
            return 0.0
        return (len(times) - 1) * 1e9 / span

    def record_received(self, frame: Frame, now_ns: int | None = None) -> None:
        now = time.monotonic_ns() if now_ns is None else now_ns
        latency_ms = (now - frame.timestamp_ns) / 1e6
        with self._lock:
            self._frames_received += 1
            self._received_times.append(now)
            if self._last_sequence is not None:
                if frame.sequence > self._last_sequence + 1:
                    self._frames_dropped += frame.sequence - self._last_sequence - 1
                # A sequence reset means the daemon restarted; do not count a drop.
            self._last_sequence = frame.sequence
            self._transport_latency_ms = latency_ms
            self._transport_latency_sum_ms += latency_ms
            self._transport_latency_count += 1

    def record_processed(self, latency_ns: int, now_ns: int | None = None) -> None:
        now = time.monotonic_ns() if now_ns is None else now_ns
        latency_ms = latency_ns / 1e6
        with self._lock:
            self._frames_processed += 1
            self._processed_times.append(now)
            self._classification_latency_ms = latency_ms
            self._classification_latency_sum_ms += latency_ms
            self._classification_latency_count += 1

    def record_dropped(self, count: int = 1) -> None:
        if count <= 0:
            return
        with self._lock:
            self._frames_dropped += count

    def set_connected(self, connected: bool) -> None:
        with self._lock:
            self._connected = connected

    def snapshot(self) -> dict[str, Any]:
        now = time.monotonic_ns()
        with self._lock:
            transport_avg = (
                self._transport_latency_sum_ms / self._transport_latency_count
                if self._transport_latency_count
                else None
            )
            classification_avg = (
                self._classification_latency_sum_ms / self._classification_latency_count
                if self._classification_latency_count
                else None
            )
            return {
                "frames_received": self._frames_received,
                "frames_processed": self._frames_processed,
                "frames_dropped": self._frames_dropped,
                "receive_fps": self._prune_and_rate(self._received_times, now, self._fps_window_ns),
                "processing_fps": self._prune_and_rate(
                    self._processed_times, now, self._fps_window_ns
                ),
                "transport_latency_ms": self._transport_latency_ms,
                "transport_latency_avg_ms": transport_avg,
                "classification_latency_ms": self._classification_latency_ms,
                "classification_latency_avg_ms": classification_avg,
                "connected": self._connected,
                "last_sequence": self._last_sequence,
                "uptime_s": (now - self._start_ns) / 1e9,
            }
