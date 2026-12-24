"""Skeleton adapter for a future fastai learner.

fastai/PyTorch imports are intentionally lazy (inside ``load_model``) so the
rest of the pipeline runs without those dependencies installed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pipeline.frame import Frame

from .interface import StateClassifier
from .result import ClassificationResult


class FastaiClassifier(StateClassifier):
    """Loads an exported fastai learner and maps its predictions to results.

    No model is bundled, downloaded, trained or assumed to exist. Call
    ``load_model(path)`` with an exported learner (e.g. ``model.pkl``) before
    calling ``predict``. The learner's own vocabulary supplies the state labels.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        device: str | None = None,
    ) -> None:
        self.model_path = Path(model_path) if model_path is not None else None
        self.device = device
        self._learner: Any = None

    @property
    def available(self) -> bool:
        return self._learner is not None

    def load_model(self, model_path: str | Path | None = None) -> None:
        """Load an exported fastai learner from ``model_path``."""
        path = Path(model_path) if model_path is not None else self.model_path
        if path is None:
            raise NotImplementedError(
                "FastaiClassifier has no model path configured. Pass the path to "
                "an exported fastai learner to FastaiClassifier(model_path=...) "
                "or load_model(path) after training a model."
            )
        if not path.exists():
            raise FileNotFoundError(
                f"fastai model file not found: {path}. "
                "FastaiClassifier does not create, download or train models."
            )
        try:
            from fastai.learner import load_learner
        except ImportError as exc:
            raise ImportError(
                "fastai/PyTorch is not installed. Install fastai in the environment "
                "where the classifier runs; capture and the placeholder classifier "
                "do not require it."
            ) from exc

        learner = load_learner(str(path))
        if self.device is not None:
            model = getattr(learner, "model", None)
            if model is not None and hasattr(model, "to"):
                model.to(self.device)
        self._learner = learner
        self.model_path = path

    def predict(self, frame: Frame) -> ClassificationResult:
        """Predict with the loaded learner, preserving frame metadata."""
        if self._learner is None:
            raise NotImplementedError(
                "FastaiClassifier has no loaded model. Train a model, export it, "
                "and call load_model(path) before requesting predictions."
            )

        # fastai's standard vision learner expects a PIL image in the same
        # color order/dimensions used for training. Frames arriving here are
        # expected to be preprocessed accordingly (typically RGB).
        from PIL import Image

        image = frame.image
        if image.ndim == 2:
            pil_image = Image.fromarray(image).convert("RGB")
        elif image.shape[2] == 3:
            pil_image = Image.fromarray(image)
        elif image.shape[2] == 4:
            pil_image = Image.fromarray(image[:, :, :3])
        else:
            raise ValueError(f"unsupported preprocessed image shape: {image.shape}")

        prediction = self._learner.predict(pil_image)
        category, class_index, probabilities = prediction
        state = str(category)
        confidence: float | None = None
        if probabilities is not None:
            confidence = float(probabilities[int(class_index)])
        return ClassificationResult(
            state=state,
            confidence=confidence,
            sequence=frame.sequence,
            timestamp_ns=frame.timestamp_ns,
        )
