from __future__ import annotations

import threading
import time

from agent.observation import ObservationPipeline
from classifier.interface import StateClassifier
from classifier.placeholder import PlaceholderClassifier
from classifier.result import ClassificationResult
from pipeline.client import FrameClient
from pipeline.frame import Frame
from pipeline.metrics import Metrics
from pipeline.preprocessing import PreprocessConfig, Preprocessor
from pipeline.state_detector import StateDetector
from pipeline.test_source import UnixFrameServer, run_test_source

from conftest import make_frame, wait_until


class ManualFrameSource:
    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._latest: Frame | None = None
        self._arrival = 0
        self.connected = True

    def push(self, frame: Frame) -> None:
        with self._cond:
            self._latest = frame
            self._arrival += 1
            self._cond.notify_all()

    def get_latest_frame(self) -> Frame | None:
        with self._cond:
            return self._latest

    def wait_for_next_frame(self, after_sequence=None, timeout=None):
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            if after_sequence is None:
                target = self._arrival + 1
                while self._arrival < target:
                    remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
                    if remaining is not None and remaining <= 0:
                        return None
                    self._cond.wait(remaining)
                return self._latest
            while True:
                latest = self._latest
                if latest is not None and latest.sequence != after_sequence:
                    return latest
                remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
                if remaining is not None and remaining <= 0:
                    return None
                self._cond.wait(remaining)


class ScriptedClassifier(StateClassifier):
    def __init__(self, states):
        self._states = list(states)
        self._lock = threading.Lock()

    def predict(self, frame: Frame) -> ClassificationResult:
        with self._lock:
            state, confidence = self._states.pop(0)
        return ClassificationResult(
            state=state,
            confidence=confidence,
            sequence=frame.sequence,
            timestamp_ns=frame.timestamp_ns,
        )


def test_observation_pipeline_with_placeholder_and_agent_api():
    source = ManualFrameSource()
    metrics = Metrics()
    pipeline = ObservationPipeline(
        source,
        Preprocessor(PreprocessConfig(width=8, height=6)),
        PlaceholderClassifier(),
        StateDetector(),
        metrics,
    )
    assert pipeline.latest_result is None
    pipeline.start()
    try:
        source.push(make_frame(sequence=1, width=16, height=12, pixel_format="BGRA"))
        result = pipeline.wait_for_next_result(timeout=2.0)
        assert result is not None
        assert result.state is None
        assert result.confidence is None
        assert result.sequence == 1
        assert pipeline.latest_state is None
        assert pipeline.get_latest_result() == result
        assert pipeline.wait_for_state_change(timeout=0.1) is None

        assert pipeline.wait_for_next_result(after_sequence=1, timeout=0.1) is None
        source.push(make_frame(sequence=2, width=16, height=12, pixel_format="BGRA"))
        result2 = pipeline.wait_for_next_result(after_sequence=1, timeout=2.0)
        assert result2 is not None and result2.sequence == 2
        assert wait_until(lambda: metrics.snapshot()["frames_processed"] >= 2)
        snapshot = pipeline.metrics_snapshot()
        assert snapshot["frames_processed"] >= 2
        assert snapshot["classification_latency_ms"] is not None
    finally:
        pipeline.stop()


def test_observation_pipeline_detects_state_changes_without_fake_events():
    source = ManualFrameSource()
    classifier = ScriptedClassifier(
        [("menu", 0.9), ("menu", 0.95), ("playing", 0.8), ("playing", 0.85)]
    )
    pipeline = ObservationPipeline(source, Preprocessor(), classifier, StateDetector())
    pipeline.start()
    try:
        source.push(make_frame(sequence=1))
        first = pipeline.wait_for_next_result(timeout=2.0)
        assert first is not None and first.state == "menu"
        change1 = pipeline.wait_for_state_change(after_change_count=0, timeout=2.0)
        assert change1 is not None
        assert change1.previous_state is None and change1.new_state == "menu"
        assert change1.sequence == 1
        assert pipeline.latest_state == "menu"

        source.push(make_frame(sequence=2))
        second = pipeline.wait_for_next_result(after_sequence=1, timeout=2.0)
        assert second is not None and second.sequence == 2
        assert pipeline.wait_for_state_change(after_change_count=1, timeout=0.1) is None

        source.push(make_frame(sequence=3))
        third = pipeline.wait_for_next_result(after_sequence=2, timeout=2.0)
        assert third is not None and third.state == "playing"
        change2 = pipeline.wait_for_state_change(after_change_count=1, timeout=2.0)
        assert change2 is not None
        assert change2.previous_state == "menu" and change2.new_state == "playing"
        assert change2.sequence == 3
        assert pipeline.latest_state == "playing"
        assert pipeline.latest_state_change == change2
    finally:
        pipeline.stop()


def test_end_to_end_with_test_frame_source(socket_path):
    stop_event = threading.Event()
    thread = threading.Thread(
        target=run_test_source,
        kwargs=dict(
            socket_path=socket_path,
            width=64,
            height=48,
            fps=30.0,
            pixel_format="BGRA",
            log_interval=10.0,
            stop_event=stop_event,
        ),
        daemon=True,
    )
    thread.start()
    metrics = Metrics()
    client = FrameClient(socket_path, metrics=metrics, reconnect_interval=0.05)
    pipeline = ObservationPipeline(
        client,
        Preprocessor(PreprocessConfig(width=32, height=24)),
        PlaceholderClassifier(),
        StateDetector(),
        metrics,
    )
    try:
        client.start()
        assert wait_until(lambda: client.connected, timeout=2.0)
        pipeline.start()
        result = pipeline.wait_for_next_result(timeout=3.0)
        assert result is not None
        assert result.state is None
        assert result.sequence >= 0
        assert pipeline.latest_state is None
        assert pipeline.wait_for_state_change(timeout=0.1) is None
        latest = client.get_latest_frame()
        assert latest is not None
        assert latest.width == 64 and latest.height == 48 and latest.pixel_format == "BGRA"
        snapshot = metrics.snapshot()
        assert snapshot["frames_received"] >= 1
        assert snapshot["frames_processed"] >= 1
        assert snapshot["connected"] is True
    finally:
        pipeline.stop()
        client.close()
        stop_event.set()
        thread.join(timeout=2.0)
