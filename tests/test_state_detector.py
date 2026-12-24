from __future__ import annotations

import time

import pytest

from classifier.result import ClassificationResult
from pipeline.state_detector import StateChange, StateDetector


def _result(state, confidence=0.9, sequence=1, timestamp_ns=100):
    return ClassificationResult(
        state=state, confidence=confidence, sequence=sequence, timestamp_ns=timestamp_ns
    )


def test_placeholder_state_is_ignored_and_never_emits_fake_changes():
    detector = StateDetector()
    for i in range(5):
        assert detector.process(_result(None, None, sequence=i, timestamp_ns=100 + i)) is None
    assert detector.current_state is None
    assert detector.change_count == 0
    assert detector.last_change is None
    assert detector.wait_for_change(timeout=0.05) is None


def test_transitions_ignore_repeats_and_preserve_metadata():
    detector = StateDetector()
    first = detector.process(_result("menu", 0.9, sequence=1, timestamp_ns=1000))
    assert isinstance(first, StateChange)
    assert first.previous_state is None
    assert first.new_state == "menu"
    assert first.confidence == 0.9
    assert first.sequence == 1
    assert first.timestamp_ns == 1000

    assert detector.process(_result("menu", 0.95, sequence=2, timestamp_ns=2000)) is None
    assert detector.change_count == 1
    # Latest metadata for the current state is still refreshed.
    assert detector.current_sequence == 2
    assert detector.current_timestamp_ns == 2000

    second = detector.process(_result("playing", 0.8, sequence=3, timestamp_ns=3000))
    assert second is not None
    assert second.previous_state == "menu"
    assert second.new_state == "playing"
    assert second.sequence == 3
    assert detector.current_state == "playing"
    assert detector.change_count == 2

    # Placeholder/unavailable result does not clear or emit anything.
    assert detector.process(_result(None, None, sequence=4, timestamp_ns=4000)) is None
    assert detector.current_state == "playing"
    assert detector.change_count == 2


def test_confidence_threshold_filters_low_confidence_and_missing_confidence():
    detector = StateDetector(confidence_threshold=0.7)
    assert detector.process(_result("a", 0.69, sequence=1)) is None
    assert detector.process(_result("a", None, sequence=2)) is None
    assert detector.current_state is None
    assert detector.process(_result("a", 0.7, sequence=3)) is not None
    # Lower-confidence state change is ignored.
    assert detector.process(_result("b", 0.5, sequence=4)) is None
    assert detector.current_state == "a"
    assert detector.process(_result("b", 0.8, sequence=5)) is not None
    assert detector.current_state == "b"


def test_emit_initial_false_uses_first_state_as_baseline():
    detector = StateDetector(emit_initial=False)
    assert detector.process(_result("a", 0.9, sequence=1)) is None
    assert detector.current_state == "a"
    assert detector.change_count == 0
    change = detector.process(_result("b", 0.9, sequence=2))
    assert change is not None and change.previous_state == "a" and change.new_state == "b"


def test_wait_for_change_wakes_on_transition_and_respects_counts():
    detector = StateDetector()
    assert detector.wait_for_change(timeout=0.05) is None

    import threading

    def later():
        time.sleep(0.05)
        detector.process(_result("a", 0.9, sequence=1))

    thread = threading.Thread(target=later)
    thread.start()
    change = detector.wait_for_change(timeout=1.0)
    thread.join()
    assert change is not None and change.new_state == "a"
    assert detector.wait_for_change(after_change_count=detector.change_count, timeout=0.05) is None
    detector.process(_result("b", 0.9, sequence=2))
    latest = detector.wait_for_change(after_change_count=0, timeout=0.05)
    assert latest is not None and latest.new_state == "b"


def test_invalid_threshold_rejected():
    with pytest.raises(ValueError):
        StateDetector(confidence_threshold=1.5)
