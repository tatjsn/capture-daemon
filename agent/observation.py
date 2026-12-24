"""Agent-facing observation interface independent of the capture source."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Protocol

from classifier.interface import StateClassifier
from classifier.result import ClassificationResult
from pipeline.frame import Frame
from pipeline.metrics import Metrics
from pipeline.preprocessing import Preprocessor
from pipeline.state_detector import StateChange, StateDetector

logger = logging.getLogger(__name__)


class FrameSource(Protocol):
    """Minimal frame source protocol; FrameClient satisfies it."""

    @property
    def connected(self) -> bool: ...

    def get_latest_frame(self) -> Frame | None: ...

    def wait_for_next_frame(
        self, after_sequence: int | None = None, timeout: float | None = None
    ) -> Frame | None: ...


class ObservationPipeline:
    """Runs capture frames through preprocessing, classification and detection.

    The external agent only interacts with this class; it never needs to know
    whether frames came from ScreenCaptureKit, a test source or another
    capture implementation.
    """

    def __init__(
        self,
        source: FrameSource,
        preprocessor: Preprocessor,
        classifier: StateClassifier,
        detector: StateDetector | None = None,
        metrics: Metrics | None = None,
        poll_timeout: float = 0.25,
    ) -> None:
        self.source = source
        self.preprocessor = preprocessor
        self.classifier = classifier
        self.detector = detector or StateDetector()
        self.metrics = metrics
        self.poll_timeout = poll_timeout

        self._cond = threading.Condition()
        self._latest_result: ClassificationResult | None = None
        self._result_count = 0
        self._last_error: str | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> "ObservationPipeline":
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name="observation-pipeline", daemon=True
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)
        self._thread = None

    close = stop

    def __enter__(self) -> "ObservationPipeline":
        return self.start()

    def __exit__(self, *exc_info: object) -> None:
        self.stop()

    # -- state accessors ---------------------------------------------------
    @property
    def latest_result(self) -> ClassificationResult | None:
        with self._cond:
            return self._latest_result

    def get_latest_result(self) -> ClassificationResult | None:
        return self.latest_result

    @property
    def latest_state(self) -> str | None:
        with self._cond:
            return self._latest_result.state if self._latest_result is not None else None

    @property
    def latest_state_change(self) -> StateChange | None:
        return self.detector.last_change

    @property
    def change_count(self) -> int:
        return self.detector.change_count

    @property
    def last_error(self) -> str | None:
        with self._cond:
            return self._last_error

    def metrics_snapshot(self) -> dict[str, Any]:
        if self.metrics is None:
            return {}
        return self.metrics.snapshot()

    # -- blocking APIs -----------------------------------------------------
    def wait_for_next_result(
        self,
        after_sequence: int | None = None,
        timeout: float | None = 1.0,
    ) -> ClassificationResult | None:
        """Wait for the next classification result.

        With ``after_sequence``, returns the latest result whose sequence
        differs from that value. Without it, waits for a result arriving after
        the call. Returns None on timeout.
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            if after_sequence is None:
                target_count = self._result_count + 1
                while self._result_count < target_count:
                    remaining = self._remaining(deadline)
                    if remaining is not None and remaining <= 0:
                        return None
                    self._cond.wait(remaining)
                return self._latest_result

            start_count = self._result_count
            while True:
                result = self._latest_result
                if result is not None and result.sequence != after_sequence:
                    return result
                if result is not None and self._result_count > start_count:
                    return result
                remaining = self._remaining(deadline)
                if remaining is not None and remaining <= 0:
                    return None
                self._cond.wait(remaining)

    def wait_for_state_change(
        self,
        after_change_count: int | None = None,
        timeout: float | None = 1.0,
    ) -> StateChange | None:
        """Wait for the next state change event, or None on timeout."""
        return self.detector.wait_for_change(
            after_change_count=after_change_count, timeout=timeout
        )

    @staticmethod
    def _remaining(deadline: float | None) -> float | None:
        if deadline is None:
            return None
        return max(0.0, deadline - time.monotonic())

    # -- worker ------------------------------------------------------------
    def _run(self) -> None:
        last_sequence: int | None = None
        while not self._stop.is_set():
            try:
                frame = self.source.wait_for_next_frame(
                    after_sequence=last_sequence, timeout=self.poll_timeout
                )
            except Exception as exc:
                with self._cond:
                    self._last_error = f"frame source error: {exc}"
                logger.exception("frame source error")
                time.sleep(0.1)
                continue
            if frame is None:
                continue
            last_sequence = frame.sequence
            try:
                processed = self.preprocessor.process(frame)
                started_ns = time.monotonic_ns()
                result = self.classifier.predict(processed)
                latency_ns = time.monotonic_ns() - started_ns
                if self.metrics is not None:
                    self.metrics.record_processed(latency_ns)
                self.detector.process(result)
                with self._cond:
                    self._latest_result = result
                    self._result_count += 1
                    self._last_error = None
                    self._cond.notify_all()
            except Exception as exc:
                with self._cond:
                    self._last_error = f"pipeline error: {exc}"
                logger.exception("failed to process frame %s", frame.sequence)
