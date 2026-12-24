"""Configurable, minimal frame preprocessing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from .frame import Frame


@dataclass(frozen=True)
class PreprocessConfig:
    """Configuration for :class:`Preprocessor`.

    width/height must be set together or both left as None (no resize).
    color_order is the desired output channel order ("RGB" or "BGR") when not
    producing grayscale output. roi is ``(x, y, width, height)`` in source
    pixels.
    """

    width: int | None = None
    height: int | None = None
    color_order: str = "RGB"
    grayscale: bool = False
    roi: tuple[int, int, int, int] | None = None

    def __post_init__(self) -> None:
        if (self.width is None) != (self.height is None):
            raise ValueError("width and height must both be set or both be None")
        if self.width is not None and (self.width <= 0 or self.height <= 0):
            raise ValueError("width and height must be positive")
        if self.color_order not in ("RGB", "BGR"):
            raise ValueError("color_order must be 'RGB' or 'BGR'")
        if self.roi is not None:
            x, y, w, h = self.roi
            if x < 0 or y < 0 or w <= 0 or h <= 0:
                raise ValueError("roi must be (x>=0, y>=0, width>0, height>0)")


class Preprocessor:
    """Applies ROI crop, color conversion, optional grayscale and resize."""

    def __init__(self, config: PreprocessConfig | None = None) -> None:
        self.config = config or PreprocessConfig()

    def process(self, frame: Frame) -> Frame:
        image = frame.image
        height, width = frame.height, frame.width

        if self.config.roi is not None:
            x, y, w, h = self.config.roi
            if x + w > width or y + h > height:
                raise ValueError(
                    f"roi {self.config.roi} exceeds frame bounds {width}x{height}"
                )
            image = image[y : y + h, x : x + w]

        # 1. Convert source pixel format to canonical RGB (or grayscale).
        rgb = self._to_rgb(image, frame.pixel_format)
        out_height, out_width = rgb.shape[:2]

        if self.config.grayscale:
            gray = np.asarray(Image.fromarray(rgb).convert("L"), dtype=np.uint8)
            out = gray
            pixel_format = "GRAY"
        else:
            if self.config.color_order == "BGR":
                out = np.ascontiguousarray(rgb[:, :, ::-1])
                pixel_format = "BGR"
            else:
                out = np.ascontiguousarray(rgb)
                pixel_format = "RGB"

        # 2. Optional resize to configured dimensions.
        if self.config.width is not None and self.config.height is not None:
            if (out_width, out_height) != (self.config.width, self.config.height):
                pil_image = Image.fromarray(out)
                pil_image = pil_image.resize(
                    (self.config.width, self.config.height), Image.Resampling.BILINEAR
                )
                out = np.asarray(pil_image, dtype=np.uint8)
                out_width, out_height = self.config.width, self.config.height

        out = np.ascontiguousarray(out, dtype=np.uint8)
        return Frame(
            sequence=frame.sequence,
            timestamp_ns=frame.timestamp_ns,
            width=out_width,
            height=out_height,
            pixel_format=pixel_format,
            image=out,
        )

    __call__ = process

    @staticmethod
    def _to_rgb(image: np.ndarray, pixel_format: str) -> np.ndarray:
        if pixel_format == "RGB":
            return image
        if pixel_format == "BGR":
            return image[:, :, ::-1]
        if pixel_format == "RGBA":
            return image[:, :, :3]
        if pixel_format == "BGRA":
            return image[:, :, 2::-1]  # BGR -> RGB, drop alpha
        if pixel_format == "GRAY":
            # Replicate luminance into three channels so output is always 3-channel.
            return np.repeat(image[:, :, None], 3, axis=2)
        raise ValueError(f"unsupported pixel format: {pixel_format!r}")
