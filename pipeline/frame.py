"""In-memory frame representation shared by transport, preprocessing and classifiers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PIXEL_FORMAT_CHANNELS: dict[str, int] = {
    "BGRA": 4,
    "RGBA": 4,
    "RGB": 3,
    "BGR": 3,
    "GRAY": 1,
}


@dataclass
class Frame:
    """A single captured or preprocessed frame.

    ``timestamp_ns`` is a monotonic timestamp from the capture host's clock
    (on macOS, the same clock domain as Python's ``time.monotonic_ns()``).
    """

    sequence: int
    timestamp_ns: int
    width: int
    height: int
    pixel_format: str
    image: np.ndarray

    def __post_init__(self) -> None:
        if self.sequence < 0:
            raise ValueError("sequence must be non-negative")
        if self.timestamp_ns < 0:
            raise ValueError("timestamp_ns must be non-negative")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("width and height must be positive")
        if self.pixel_format not in PIXEL_FORMAT_CHANNELS:
            raise ValueError(f"unsupported pixel_format: {self.pixel_format!r}")
        if not isinstance(self.image, np.ndarray):
            raise TypeError("image must be a numpy.ndarray")
        expected_channels = PIXEL_FORMAT_CHANNELS[self.pixel_format]
        expected_shape = (self.height, self.width) if expected_channels == 1 else (
            self.height,
            self.width,
            expected_channels,
        )
        if self.image.shape != expected_shape:
            raise ValueError(
                f"image shape {self.image.shape} does not match {self.pixel_format} "
                f"{self.width}x{self.height}; expected {expected_shape}"
            )
