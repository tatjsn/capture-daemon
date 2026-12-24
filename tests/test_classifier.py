from __future__ import annotations

import sys

import numpy as np
import pytest

from classifier.fastai_classifier import FastaiClassifier
from classifier.interface import StateClassifier
from classifier.placeholder import PlaceholderClassifier
from classifier.result import ClassificationResult
from pipeline.preprocessing import PreprocessConfig, Preprocessor

from conftest import make_frame


def test_placeholder_classifier_preserves_metadata_and_indicates_unavailable():
    frame = make_frame(sequence=12, timestamp_ns=3456)
    classifier = PlaceholderClassifier()
    result = classifier.predict(frame)
    assert isinstance(result, ClassificationResult)
    assert result.state is None
    assert result.confidence is None
    assert result.sequence == 12
    assert result.timestamp_ns == 3456
    assert PlaceholderClassifier.available is False


def test_state_classifier_interface_requires_predict():
    with pytest.raises(TypeError):
        StateClassifier()  # type: ignore[abstract]

    class Dummy(StateClassifier):
        def predict(self, frame):
            return super().predict(frame)

    with pytest.raises(NotImplementedError):
        Dummy().predict(make_frame())


def test_classification_result_validation():
    result = ClassificationResult(state="idle", confidence=0.75, sequence=1, timestamp_ns=2)
    assert result.state == "idle" and result.confidence == 0.75
    with pytest.raises(ValueError):
        ClassificationResult(state="x", confidence=1.5, sequence=0, timestamp_ns=0)
    with pytest.raises(ValueError):
        ClassificationResult(state="x", confidence=-0.1, sequence=0, timestamp_ns=0)
    with pytest.raises(ValueError):
        ClassificationResult(state="x", confidence=0.5, sequence=-1, timestamp_ns=0)


def test_fastai_classifier_imports_without_fastai_or_torch():
    # Importing the module must not require fastai/PyTorch; they are lazy.
    assert "classifier.fastai_classifier" in sys.modules
    classifier = FastaiClassifier()
    assert classifier.available is False


def test_fastai_classifier_prediction_without_model_raises_not_implemented():
    classifier = FastaiClassifier()
    frame = make_frame(sequence=3, timestamp_ns=9)
    with pytest.raises(NotImplementedError, match="no loaded model"):
        classifier.predict(frame)
    with pytest.raises(NotImplementedError, match="no model path"):
        classifier.load_model()
    with pytest.raises(FileNotFoundError):
        classifier.load_model("/nonexistent/model.pkl")


def test_fastai_classifier_maps_learner_output_preserving_metadata():
    class FakeLearner:
        def predict(self, image):
            assert image.size == (2, 2)
            return ("state_b", 1, np.array([0.25, 0.75]))

    classifier = FastaiClassifier()
    classifier._learner = FakeLearner()
    assert classifier.available is True
    frame = make_frame(sequence=4, width=2, height=2, pixel_format="RGB", timestamp_ns=88)
    preprocessed = Preprocessor(PreprocessConfig(width=2, height=2)).process(frame)
    result = classifier.predict(preprocessed)
    assert result.state == "state_b"
    assert result.confidence == pytest.approx(0.75)
    assert result.sequence == 4
    assert result.timestamp_ns == 88
