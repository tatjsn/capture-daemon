from __future__ import annotations

import numpy as np
import pytest

from pipeline.frame import Frame
from pipeline.preprocessing import PreprocessConfig, Preprocessor


def _frame(image: np.ndarray, pixel_format: str, sequence: int = 9, timestamp_ns: int = 1234) -> Frame:
    height, width = image.shape[:2]
    return Frame(
        sequence=sequence,
        timestamp_ns=timestamp_ns,
        width=width,
        height=height,
        pixel_format=pixel_format,
        image=image,
    )


def test_bgra_to_rgb_conversion_and_metadata_preserved():
    # One BGRA pixel: B=10, G=20, R=30, A=255
    image = np.array([[[10, 20, 30, 255]]], dtype=np.uint8)
    frame = _frame(image, "BGRA", sequence=5, timestamp_ns=777)
    result = Preprocessor(PreprocessConfig(color_order="RGB")).process(frame)
    assert result.sequence == 5
    assert result.timestamp_ns == 777
    assert result.width == 1 and result.height == 1
    assert result.pixel_format == "RGB"
    np.testing.assert_array_equal(result.image, np.array([[[30, 20, 10]]], dtype=np.uint8))


def test_rgba_drops_alpha_and_bgr_order_conversion():
    rgba = np.array([[[1, 2, 3, 4], [5, 6, 7, 8]]], dtype=np.uint8)
    rgb = Preprocessor(PreprocessConfig(color_order="RGB")).process(_frame(rgba, "RGBA"))
    np.testing.assert_array_equal(rgb.image, np.array([[[1, 2, 3], [5, 6, 7]]], dtype=np.uint8))

    bgr = Preprocessor(PreprocessConfig(color_order="BGR")).process(rgb)
    assert bgr.pixel_format == "BGR"
    np.testing.assert_array_equal(bgr.image, np.array([[[3, 2, 1], [7, 6, 5]]], dtype=np.uint8))

    back = Preprocessor(PreprocessConfig(color_order="RGB")).process(bgr)
    np.testing.assert_array_equal(back.image, rgb.image)


def test_grayscale_is_optional_and_handles_gray_input():
    rgb = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255]]], dtype=np.uint8)
    color_result = Preprocessor(PreprocessConfig(color_order="RGB")).process(_frame(rgb, "RGB"))
    assert color_result.image.shape == (1, 3, 3)
    assert color_result.pixel_format == "RGB"

    gray_result = Preprocessor(PreprocessConfig(grayscale=True)).process(_frame(rgb, "RGB"))
    assert gray_result.image.shape == (1, 3)
    assert gray_result.pixel_format == "GRAY"
    assert gray_result.image.dtype == np.uint8
    # Red should be brighter than blue under standard luminance conversion.
    assert gray_result.image[0, 0] > gray_result.image[0, 2]

    gray_input = np.array([[[42], [99]]], dtype=np.uint8).reshape(1, 2)
    colorized = Preprocessor(PreprocessConfig(color_order="RGB")).process(_frame(gray_input, "GRAY"))
    assert colorized.image.shape == (1, 2, 3)
    np.testing.assert_array_equal(colorized.image[0, 0], [42, 42, 42])


def test_roi_crop_and_resize_dimensions():
    image = np.arange(6 * 8 * 3, dtype=np.uint32).reshape(6, 8, 3)
    image = (image % 256).astype(np.uint8)
    frame = _frame(image, "RGB")

    cropped = Preprocessor(PreprocessConfig(roi=(2, 1, 4, 3))).process(frame)
    assert cropped.width == 4 and cropped.height == 3
    np.testing.assert_array_equal(cropped.image, image[1:4, 2:6])

    resized = Preprocessor(PreprocessConfig(width=16, height=9)).process(frame)
    assert resized.width == 16 and resized.height == 9
    assert resized.image.shape == (9, 16, 3)
    assert resized.pixel_format == "RGB"

    combined = Preprocessor(
        PreprocessConfig(width=10, height=5, roi=(1, 1, 5, 4), grayscale=True)
    ).process(frame)
    assert combined.width == 10 and combined.height == 5
    assert combined.image.shape == (5, 10)
    assert combined.pixel_format == "GRAY"

    unchanged = Preprocessor().process(frame)
    assert unchanged.width == 8 and unchanged.height == 6
    np.testing.assert_array_equal(unchanged.image, image)


def test_invalid_preprocess_config_and_roi_bounds():
    with pytest.raises(ValueError):
        PreprocessConfig(width=10)
    with pytest.raises(ValueError):
        PreprocessConfig(height=10)
    with pytest.raises(ValueError):
        PreprocessConfig(width=0, height=10)
    with pytest.raises(ValueError):
        PreprocessConfig(color_order="HSV")
    with pytest.raises(ValueError):
        PreprocessConfig(roi=(-1, 0, 2, 2))

    frame = _frame(np.zeros((4, 4, 3), dtype=np.uint8), "RGB")
    with pytest.raises(ValueError):
        Preprocessor(PreprocessConfig(roi=(3, 3, 2, 2))).process(frame)
