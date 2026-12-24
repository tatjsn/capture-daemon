from __future__ import annotations

import socket
import threading
import time

import numpy as np
import pytest

from pipeline.client import FrameClient
from pipeline.metrics import Metrics
from pipeline.protocol import FrameDecoder, encode_frame
from pipeline.test_source import UnixFrameServer, generate_test_frame

from conftest import make_frame, wait_until


def _connect_ready(client: FrameClient, server: UnixFrameServer, timeout: float = 2.0) -> None:
    assert wait_until(lambda: client.connected and server.connected_clients > 0, timeout=timeout)


def test_client_receives_frames_metadata_and_wait_api(socket_path):
    server = UnixFrameServer(socket_path).start()
    metrics = Metrics()
    client = FrameClient(socket_path, metrics=metrics).start()
    try:
        _connect_ready(client, server)
        assert client.get_latest_frame() is None

        frame1 = make_frame(sequence=1, width=8, height=6, pixel_format="RGB", timestamp_ns=time.monotonic_ns())
        server.publish(frame1)
        received = client.wait_for_next_frame(timeout=2.0)
        assert received is not None
        assert received.sequence == 1
        assert received.timestamp_ns == frame1.timestamp_ns
        assert received.width == 8 and received.height == 6
        assert received.pixel_format == "RGB"
        np.testing.assert_array_equal(received.image, frame1.image)

        latest = client.get_latest_frame()
        assert latest is not None and latest.sequence == 1
        assert client.wait_for_next_frame(after_sequence=1, timeout=0.1) is None

        frame2 = make_frame(sequence=2, width=8, height=6, pixel_format="RGB", timestamp_ns=time.monotonic_ns())
        server.publish(frame2)
        received2 = client.wait_for_next_frame(after_sequence=1, timeout=2.0)
        assert received2 is not None and received2.sequence == 2

        # after_sequence=None waits for a fresh arrival.
        timer = threading.Timer(
            0.1,
            lambda: server.publish(
                make_frame(sequence=3, timestamp_ns=time.monotonic_ns())
            ),
        )
        timer.start()
        started = time.monotonic()
        received3 = client.wait_for_next_frame(timeout=2.0)
        elapsed = time.monotonic() - started
        timer.join()
        assert received3 is not None and received3.sequence == 3
        assert elapsed >= 0.05

        snapshot = metrics.snapshot()
        assert snapshot["frames_received"] == 3
        assert snapshot["connected"] is True
        assert snapshot["last_sequence"] == 3
        assert snapshot["transport_latency_ms"] is not None
    finally:
        client.close()
        server.stop()


def test_client_handles_partial_socket_reads(socket_path):
    frame = make_frame(sequence=11, width=6, height=4, pixel_format="BGRA", timestamp_ns=time.monotonic_ns())
    encoded = encode_frame(frame)
    server_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server_sock.bind(socket_path)
    server_sock.listen(1)

    def serve():
        conn, _ = server_sock.accept()
        try:
            for i in range(0, len(encoded), 3):
                conn.sendall(encoded[i : i + 3])
                time.sleep(0.0005)
            time.sleep(0.2)
        finally:
            conn.close()
            server_sock.close()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    client = FrameClient(socket_path).start()
    try:
        received = client.wait_for_next_frame(timeout=3.0)
        assert received is not None
        assert received.sequence == 11
        assert received.pixel_format == "BGRA"
        np.testing.assert_array_equal(received.image, frame.image)
    finally:
        client.close()
        thread.join(timeout=2.0)


def test_client_latest_frame_wins_over_stale_frames(socket_path):
    server = UnixFrameServer(socket_path).start()
    client = FrameClient(socket_path).start()
    try:
        _connect_ready(client, server)
        server.publish(make_frame(sequence=1, timestamp_ns=time.monotonic_ns()))
        first = client.wait_for_next_frame(timeout=2.0)
        assert first is not None and first.sequence == 1

        for sequence in range(2, 21):
            server.publish(make_frame(sequence=sequence, timestamp_ns=time.monotonic_ns()))
        assert wait_until(
            lambda: (f := client.get_latest_frame()) is not None and f.sequence == 20,
            timeout=2.0,
        )
        latest = client.get_latest_frame()
        assert latest is not None and latest.sequence == 20
        # No queued backlog: after consuming the latest, nothing stale appears.
        assert client.wait_for_next_frame(after_sequence=20, timeout=0.15) is None
    finally:
        client.close()
        server.stop()


def test_server_drops_unconsumed_pending_frames_latest_wins(socket_path):
    server = UnixFrameServer(socket_path).start()
    raw = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        raw.connect(socket_path)
        assert wait_until(lambda: server.connected_clients == 1)
        # Do not read from the socket while publishing several large frames.
        for sequence in range(1, 5):
            server.publish(
                generate_test_frame(sequence, width=320, height=240, pixel_format="BGRA")
            )
        assert wait_until(lambda: server.stats()["dropped_frames"] >= 1, timeout=2.0)

        # Drain the socket; the final frame delivered must be the newest one.
        raw.settimeout(2.0)
        decoder = FrameDecoder()
        frames = []
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            try:
                chunk = raw.recv(65536)
            except socket.timeout:
                break
            if not chunk:
                break
            frames.extend(decoder.feed(chunk))
            if frames and frames[-1].sequence == 4:
                break
        assert frames, "expected at least one delivered frame"
        assert frames[-1].sequence == 4
        stats = server.stats()
        assert stats["captured_frames"] == 4
        assert stats["dropped_frames"] >= 1
    finally:
        raw.close()
        server.stop()


def test_client_reconnects_after_daemon_restart_including_sequence_reset(socket_path):
    server = UnixFrameServer(socket_path).start()
    client = FrameClient(socket_path, reconnect_interval=0.05).start()
    try:
        _connect_ready(client, server)
        ts1 = time.monotonic_ns()
        server.publish(make_frame(sequence=1, timestamp_ns=ts1))
        first = client.wait_for_next_frame(timeout=2.0)
        assert first is not None and first.sequence == 1 and first.timestamp_ns == ts1

        server.stop()
        assert wait_until(lambda: not client.connected, timeout=2.0)

        server = UnixFrameServer(socket_path).start()
        assert wait_until(lambda: client.connected and server.connected_clients > 0, timeout=2.0)
        ts2 = time.monotonic_ns()
        server.publish(make_frame(sequence=1, timestamp_ns=ts2))
        restarted = client.wait_for_next_frame(after_sequence=1, timeout=2.0)
        assert restarted is not None
        assert restarted.sequence == 1
        assert restarted.timestamp_ns == ts2
        assert restarted.timestamp_ns != ts1
    finally:
        client.close()
        server.stop()


def test_client_records_sequence_gaps_as_dropped_frames(socket_path):
    server_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server_sock.bind(socket_path)
    server_sock.listen(1)

    def serve():
        conn, _ = server_sock.accept()
        try:
            for sequence in (1, 4, 5):
                conn.sendall(
                    encode_frame(make_frame(sequence=sequence, timestamp_ns=time.monotonic_ns()))
                )
                time.sleep(0.01)
            time.sleep(0.2)
        finally:
            conn.close()
            server_sock.close()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    metrics = Metrics()
    client = FrameClient(socket_path, metrics=metrics).start()
    try:
        assert wait_until(
            lambda: (f := client.get_latest_frame()) is not None and f.sequence == 5,
            timeout=2.0,
        )
        snapshot = metrics.snapshot()
        assert snapshot["frames_received"] == 3
        assert snapshot["frames_dropped"] == 2  # sequences 2 and 3 missing
        assert snapshot["connected"] is True
    finally:
        client.close()
        thread.join(timeout=2.0)


def test_client_connect_failure_exposes_status_and_stop_is_clean(socket_path):
    client = FrameClient(socket_path, reconnect_interval=0.05).start()
    assert wait_until(lambda: client.last_error is not None, timeout=1.0)
    assert client.connected is False
    client.close()
    assert client.connected is False
