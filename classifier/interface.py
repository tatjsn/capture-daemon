"""Generic state classifier interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

from pipeline.frame import Frame

from .result import ClassificationResult


class StateClassifier(ABC):
    """Accepts a (preprocessed) frame and returns a ClassificationResult.

    Implementations must preserve the frame's sequence and timestamp.
    """

    @abstractmethod
    def predict(self, frame: Frame) -> ClassificationResult:
        raise NotImplementedError
