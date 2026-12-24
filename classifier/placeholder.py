"""Default classifier used until a trained model is available."""

from __future__ import annotations

from pipeline.frame import Frame

from .interface import StateClassifier
from .result import ClassificationResult


class PlaceholderClassifier(StateClassifier):
    """Does not classify anything.

    Returns ``state=None`` and ``confidence=None`` while preserving frame
    sequence and timestamp. ``available`` is False to make it explicit that
    classification is unavailable.
    """

    available = False

    def predict(self, frame: Frame) -> ClassificationResult:
        return ClassificationResult(
            state=None,
            confidence=None,
            sequence=frame.sequence,
            timestamp_ns=frame.timestamp_ns,
        )
