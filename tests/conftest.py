from __future__ import annotations

import os
import shutil
import tempfile
import time

import numpy as np
import pytest

from pipeline.frame import PIXEL_FORMAT_CHANNELS, Frame


def make_frame(
    sequence: int = 0,
    width: int = 4,
    height: int = 3,
    pixel_format: str = "RGB",
    timestamp_ns: int | None = None,
) -> Frame:
    channels = PIXEL_FORMAT_CHANNELS[pixel_format]
    shape = (height, width) if channels == 1 else (height, width, channels)
    image = (
        (np.arange(height * width * channels, dtype=np.uint32).reshape(shape) + sequence * 17)
        % 256
    ).astype(np.uint8)
    ts = 1_000_000_000 + sequence * 1_000_000 if timestamp_ns is None else timestamp_ns
    return Frame(
        sequence=sequence,
        timestamp_ns=ts,
        width=width,
        height=height,
        pixel_format=pixel_format,
        image=image,
    )


def wait_until(predicate, timeout: float = 2.0, interval: float = 0.01) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return bool(predicate())


@pytest.fixture
def socket_path():
    directory = tempfile.mkdtemp(prefix="capture-test-", dir="/tmp")
    path = os.path.join(directory, "capture.sock")
    yield path
    shutil.rmtree(directory, ignore_errors=True)
