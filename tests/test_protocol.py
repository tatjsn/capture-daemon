from __future__ import annotations

import struct

import numpy as np
import pytest

from pipeline.frame import Frame
from pipeline.protocol import (
    HEADER_FORMAT,
    HEADER_SIZE,
    MAGIC,
    VERSION,
    FrameDecoder,
    ProtocolError,
    decode_frame,
    decode_header,
    encode_frame,
    encode_header,
    iter_frames,
)

from conftest import make_frame


@pytest.mark.parametrize("pixel_format", ["BGRA", "RGBA", "RGB", "BGR", "GRAY"])
def test_encode_decode_roundtrip_preserves_metadata_and_pixels(pixel_format):
    frame = make_frame(sequence=42, width=5, height=4, pixel_format=pixel_format, timestamp_ns=123456789)
    encoded = encode_frame(frame)
    assert len(encoded) == HEADER_SIZE + frame.image.nbytes

    decoded = decode_frame(encoded)
    assert decoded.sequence == 42
    assert decoded.timestamp_ns == 123456789
    assert decoded.width == 5
    assert decoded.height == 4
    assert decoded.pixel_format == pixel_format
    np.testing.assert_array_equal(decoded.image, frame.image)


def test_header_matches_documented_binary_layout():
    frame = make_frame(sequence=7, width=3, height=2, pixel_format="BGRA", timestamp_ns=99)
    data = encode_frame(frame)
    assert data[:4] == MAGIC == b"CAPF"
    fields = struct.unpack(HEADER_FORMAT, data[:HEADER_SIZE])
    magic, version, code, header_length, sequence, timestamp_ns, width, height, payload_len, flags = fields
    assert magic == MAGIC
    assert version == VERSION == 1
    assert code == 1  # BGRA
    assert header_length == HEADER_SIZE == 40
    assert sequence == 7
    assert timestamp_ns == 99
    assert width == 3
    assert height == 2
    assert payload_len == 3 * 2 * 4
    assert flags == 0


def test_decoder_handles_partial_reads_byte_by_byte():
    frames = [
        make_frame(sequence=i, width=3 + i, height=2, pixel_format=fmt)
        for i, fmt in enumerate(["BGRA", "RGB", "GRAY"])
    ]
    stream = b"".join(encode_frame(f) for f in frames)
    decoder = FrameDecoder()
    decoded = []
    for byte in stream:
        decoded.extend(decoder.feed(bytes([byte])))
    assert decoder.buffered_bytes == 0
    assert [f.sequence for f in decoded] == [0, 1, 2]
    assert [f.pixel_format for f in decoded] == ["BGRA", "RGB", "GRAY"]
    for expected, actual in zip(frames, decoded):
        np.testing.assert_array_equal(actual.image, expected.image)


def test_decoder_handles_arbitrary_chunks_and_multiple_frames_per_chunk():
    frames = [make_frame(sequence=i, pixel_format="RGB") for i in range(5)]
    stream = b"".join(encode_frame(f) for f in frames)
    chunk_sizes = [1, 17, 40, 2, 100, 7]
    decoder = FrameDecoder()
    decoded = []
    offset = 0
    i = 0
    while offset < len(stream):
        size = chunk_sizes[i % len(chunk_sizes)]
        i += 1
        decoded.extend(decoder.feed(stream[offset : offset + size]))
        offset += size
    assert [f.sequence for f in decoded] == [0, 1, 2, 3, 4]
    assert decoder.buffered_bytes == 0


def test_iter_frames_helper():
    frames = [make_frame(sequence=i) for i in range(3)]
    stream = b"".join(encode_frame(f) for f in frames)
    chunks = [stream[i : i + 13] for i in range(0, len(stream), 13)]
    assert [f.sequence for f in iter_frames(chunks)] == [0, 1, 2]


@pytest.mark.parametrize(
    "mutate",
    [
        lambda data: b"XXXX" + data[4:],
        lambda data: data[:4] + b"\x02" + data[5:],
        lambda data: data[:6] + struct.pack("<H", 39) + data[8:],
        lambda data: data[:5] + b"\x09" + data[6:],
        lambda data: data[:32] + struct.pack("<I", 1) + data[36:],
    ],
)
def test_invalid_headers_raise_protocol_error(mutate):
    data = encode_frame(make_frame())
    with pytest.raises(ProtocolError):
        decode_frame(mutate(data))
    decoder = FrameDecoder()
    with pytest.raises(ProtocolError):
        decoder.feed(mutate(data))


def test_decode_frame_rejects_truncated_and_trailing_data():
    data = encode_frame(make_frame())
    with pytest.raises(ProtocolError):
        decode_frame(data[:-1])
    with pytest.raises(ProtocolError):
        decode_frame(data + b"x")
    with pytest.raises(ProtocolError):
        decode_frame(data[:10])


def test_encode_rejects_mismatched_shape():
    frame = make_frame(width=4, height=3, pixel_format="RGB")
    frame.image = frame.image[:, :, :2]
    with pytest.raises(ValueError):
        encode_frame(frame)


def test_frame_validation():
    with pytest.raises(ValueError):
        Frame(sequence=-1, timestamp_ns=0, width=1, height=1, pixel_format="GRAY", image=np.zeros((1, 1), dtype=np.uint8))
    with pytest.raises(ValueError):
        Frame(sequence=0, timestamp_ns=0, width=2, height=1, pixel_format="RGB", image=np.zeros((1, 1, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        Frame(sequence=0, timestamp_ns=0, width=1, height=1, pixel_format="NOPE", image=np.zeros((1, 1), dtype=np.uint8))


def test_encode_header_validates_fields():
    with pytest.raises(ValueError):
        encode_header(sequence=0, timestamp_ns=0, width=2, height=2, pixel_format="RGB", payload_length=1)
    with pytest.raises(ValueError):
        encode_header(sequence=0, timestamp_ns=0, width=2, height=2, pixel_format="BAD", payload_length=12)
    header = encode_header(sequence=1, timestamp_ns=2, width=2, height=2, pixel_format="RGB", payload_length=12)
    parsed = decode_header(header)
    assert parsed.width == 2 and parsed.height == 2 and parsed.sequence == 1
