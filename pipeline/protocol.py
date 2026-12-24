"""Binary frame wire protocol shared with the Swift capture daemon.

See ``capture/protocol/README.md`` for the full specification.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .frame import Frame

MAGIC = b"CAPF"
VERSION = 1
HEADER_FORMAT = "<4sBBHQQIIII"
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)  # 40 bytes
FLAGS_NONE = 0

# wire code -> (pixel_format name, bytes per pixel)
PIXEL_FORMATS: dict[int, tuple[str, int]] = {
    1: ("BGRA", 4),
    2: ("RGBA", 4),
    3: ("RGB", 3),
    4: ("BGR", 3),
    5: ("GRAY", 1),
}
PIXEL_FORMAT_CODES: dict[str, int] = {
    name: code for code, (name, _) in PIXEL_FORMATS.items()
}


class ProtocolError(ValueError):
    """Raised when a stream contains an invalid or malformed frame."""


@dataclass(frozen=True)
class FrameHeader:
    version: int
    pixel_format: str
    pixel_format_code: int
    sequence: int
    timestamp_ns: int
    width: int
    height: int
    payload_length: int
    flags: int


def _validate_dimensions(width: int, height: int, payload_length: int, pixel_format_code: int) -> str:
    if pixel_format_code not in PIXEL_FORMATS:
        raise ProtocolError(f"unknown pixel format code: {pixel_format_code}")
    pixel_format, bytes_per_pixel = PIXEL_FORMATS[pixel_format_code]
    if width <= 0 or height <= 0:
        raise ProtocolError(f"invalid frame dimensions: {width}x{height}")
    expected = width * height * bytes_per_pixel
    if payload_length != expected:
        raise ProtocolError(
            f"payload length {payload_length} does not match {width}x{height} "
            f"{pixel_format} (expected {expected})"
        )
    return pixel_format


def encode_header(
    *,
    sequence: int,
    timestamp_ns: int,
    width: int,
    height: int,
    pixel_format: str,
    payload_length: int,
    flags: int = FLAGS_NONE,
) -> bytes:
    if pixel_format not in PIXEL_FORMAT_CODES:
        raise ValueError(f"unsupported pixel format: {pixel_format!r}")
    code = PIXEL_FORMAT_CODES[pixel_format]
    _validate_dimensions(width, height, payload_length, code)
    if not (0 <= sequence < 2**64):
        raise ValueError("sequence out of uint64 range")
    if not (0 <= timestamp_ns < 2**64):
        raise ValueError("timestamp_ns out of uint64 range")
    return struct.pack(
        HEADER_FORMAT,
        MAGIC,
        VERSION,
        code,
        HEADER_SIZE,
        sequence,
        timestamp_ns,
        width,
        height,
        payload_length,
        flags,
    )


def encode_frame(frame: Frame) -> bytes:
    """Encode a frame into a single header + payload wire message."""
    image = np.ascontiguousarray(frame.image, dtype=np.uint8)
    expected_shape = (frame.height, frame.width, 4) if frame.pixel_format in ("BGRA", "RGBA") else (
        (frame.height, frame.width, 3)
        if frame.pixel_format in ("RGB", "BGR")
        else (frame.height, frame.width)
    )
    if image.shape != expected_shape:
        raise ValueError(f"image shape {image.shape} does not match {frame.pixel_format} frame")
    payload = image.tobytes()
    header = encode_header(
        sequence=frame.sequence,
        timestamp_ns=frame.timestamp_ns,
        width=frame.width,
        height=frame.height,
        pixel_format=frame.pixel_format,
        payload_length=len(payload),
    )
    return header + payload


def decode_header(header: bytes | bytearray | memoryview) -> FrameHeader:
    if len(header) != HEADER_SIZE:
        raise ProtocolError(f"expected {HEADER_SIZE}-byte header, got {len(header)}")
    magic, version, code, header_length, sequence, timestamp_ns, width, height, payload_length, flags = (
        struct.unpack(HEADER_FORMAT, header)
    )
    if magic != MAGIC:
        raise ProtocolError(f"invalid magic: {magic!r}")
    if version != VERSION:
        raise ProtocolError(f"unsupported protocol version: {version}")
    if header_length != HEADER_SIZE:
        raise ProtocolError(f"unexpected header length: {header_length}")
    pixel_format = _validate_dimensions(width, height, payload_length, code)
    return FrameHeader(
        version=version,
        pixel_format=pixel_format,
        pixel_format_code=code,
        sequence=sequence,
        timestamp_ns=timestamp_ns,
        width=width,
        height=height,
        payload_length=payload_length,
        flags=flags,
    )


def _decode_payload(header: FrameHeader, payload: bytes) -> Frame:
    channels = PIXEL_FORMATS[header.pixel_format_code][1]
    shape = (header.height, header.width) if channels == 1 else (
        header.height,
        header.width,
        channels,
    )
    # np.frombuffer avoids an extra copy; the resulting array is read-only.
    image = np.frombuffer(payload, dtype=np.uint8).reshape(shape)
    return Frame(
        sequence=header.sequence,
        timestamp_ns=header.timestamp_ns,
        width=header.width,
        height=header.height,
        pixel_format=header.pixel_format,
        image=image,
    )


def decode_frame(data: bytes | bytearray | memoryview) -> Frame:
    """Decode exactly one frame from a complete wire message."""
    view = memoryview(data)
    if len(view) < HEADER_SIZE:
        raise ProtocolError(f"incomplete header: {len(view)} of {HEADER_SIZE} bytes")
    header = decode_header(view[:HEADER_SIZE])
    total = HEADER_SIZE + header.payload_length
    if len(view) != total:
        raise ProtocolError(f"frame length mismatch: got {len(view)} bytes, expected {total}")
    return _decode_payload(header, bytes(view[HEADER_SIZE:]))


class FrameDecoder:
    """Incremental decoder tolerant of arbitrary socket read chunking."""

    def __init__(self) -> None:
        self._buffer = bytearray()

    @property
    def buffered_bytes(self) -> int:
        return len(self._buffer)

    def feed(self, data: bytes | bytearray | memoryview) -> list[Frame]:
        """Append bytes and return every complete frame now available."""
        if data:
            self._buffer.extend(data)
        frames: list[Frame] = []
        while len(self._buffer) >= HEADER_SIZE:
            header = decode_header(self._buffer[:HEADER_SIZE])
            total = HEADER_SIZE + header.payload_length
            if len(self._buffer) < total:
                break
            payload = bytes(self._buffer[HEADER_SIZE:total])
            del self._buffer[:total]
            frames.append(_decode_payload(header, payload))
        return frames

    def reset(self) -> None:
        self._buffer.clear()


def iter_frames(chunks: Iterable[bytes]) -> Iterable[Frame]:
    """Convenience helper to decode frames from an iterable of byte chunks."""
    decoder = FrameDecoder()
    for chunk in chunks:
        yield from decoder.feed(chunk)
