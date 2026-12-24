"""State change detection over classification results."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

from classifier.result import ClassificationResult


@dataclass(frozen=True)
class StateChange:
    previous_state: str | None
    new_state: str
    confidence: float | None
    sequence: int
    timestamp_ns: int


class StateDetector:
    """Tracks the current state and emits events only on real transitions.

    Results with ``state is None`` (for example from PlaceholderClassifier)
    are ignored and never produce state changes.
    """

    def __init__(self, confidence_threshold: float = 0.0, emit_initial: bool = True) -> None:
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1")
        self.confidence_threshold = confidence_threshold
        self.emit_initial = emit_initial

        self._cond = threading.Condition()
        self._current_state: str | None = None
        self._current_confidence: float | None = None
        self._current_sequence: int | None = None
        self._current_timestamp_ns: int | None = None
        self._change_count = 0
        self._last_change: StateChange | None = None

    @property
    def current_state(self) -> str | None:
        with self._cond:
            return self._current_state

    @property
    def current_confidence(self) -> float | None:
        with self._cond:
            return self._current_confidence

    @property
    def current_sequence(self) -> int | None:
        with self._cond:
            return self._current_sequence

    @property
    def current_timestamp_ns(self) -> int | None:
        with self._cond:
            return self._current_timestamp_ns

    @property
    def change_count(self) -> int:
        with self._cond:
            return self._change_count

    @property
    def last_change(self) -> StateChange | None:
        with self._cond:
            return self._last_change

    def process(self, result: ClassificationResult) -> StateChange | None:
        with self._cond:
            state = result.state
            if state is None:
                # Classification unavailable (e.g. placeholder); ignore.
                return None
            if self.confidence_threshold > 0.0:
                if result.confidence is None or result.confidence < self.confidence_threshold:
                    return None

            previous_state = self._current_state
            self._current_confidence = result.confidence
            self._current_sequence = result.sequence
            self._current_timestamp_ns = result.timestamp_ns

            if state == previous_state:
                return None

            self._current_state = state
            if previous_state is None and not self.emit_initial:
                return None

            change = StateChange(
                previous_state=previous_state,
                new_state=state,
                confidence=result.confidence,
                sequence=result.sequence,
                timestamp_ns=result.timestamp_ns,
            )
            self._change_count += 1
            self._last_change = change
            self._cond.notify_all()
            return change

    def wait_for_change(
        self,
        after_change_count: int | None = None,
        timeout: float | None = None,
    ) -> StateChange | None:
        """Wait for a state change event.

        If ``after_change_count`` is given, return immediately when a change
        has occurred after that count. Otherwise wait for the next change.
        Returns None on timeout.
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            target = (
                self._change_count + 1
                if after_change_count is None
                else after_change_count + 1
            )
            while self._change_count < target:
                remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
                if remaining is not None and remaining <= 0:
                    return None
                self._cond.wait(remaining)
            return self._last_change

    def reset(self) -> None:
        with self._cond:
            self._current_state = None
            self._current_confidence = None
            self._current_sequence = None
            self._current_timestamp_ns = None
            self._change_count = 0
            self._last_change = None
