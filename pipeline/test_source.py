"""Synthetic frame source for running and testing the pipeline without macOS capture.

The server implements the same Unix-socket wire protocol as the Swift daemon
and uses a latest-frame-wins pending slot per client.
"""

from __future__ import annotations

import argparse
import logging
import select
import socket
import threading
import time
from typing import Any

import numpy as np

from .frame import Frame
from .protocol import encode_frame

logger = logging.getLogger(__name__)


def generate_test_frame(
    sequence: int,
    width: int = 640,
    height: int = 360,
    pixel_format: str = "BGRA",
    timestamp_ns: int | None = None,
) -> Frame:
    """Create a deterministic moving test pattern (infrastructure testing only)."""
    y = np.arange(height, dtype=np.int32)[:, None]
    x = np.arange(width, dtype=np.int32)[None, :]
    red = np.broadcast_to((x + sequence * 3) % 256, (height, width)).astype(np.uint8).copy()
    green = np.broadcast_to((y + sequence * 2) % 256, (height, width)).astype(np.uint8).copy()
    blue = np.full((height, width), (sequence * 7) % 256, dtype=np.uint8)
    # Moving bright square so frames are visibly different.
    box = min(width, height) // 8
    bx = (sequence * 5) % max(1, width - box + 1)
    by = (sequence * 3) % max(1, height - box + 1)
    red[by : by + box, bx : bx + box] = 255
    green[by : by + box, bx : bx + box] = 255
    blue[by : by + box, bx : bx + box] = 255

    if pixel_format == "RGB":
        image = np.stack([red, green, blue], axis=2)
    elif pixel_format == "BGR":
        image = np.stack([blue, green, red], axis=2)
    elif pixel_format == "RGBA":
        alpha = np.full((height, width), 255, dtype=np.uint8)
        image = np.stack([red, green, blue, alpha], axis=2)
    elif pixel_format == "BGRA":
        alpha = np.full((height, width), 255, dtype=np.uint8)
        image = np.stack([blue, green, red, alpha], axis=2)
    elif pixel_format == "GRAY":
        image = ((red.astype(np.uint16) + green + blue) // 3).astype(np.uint8)
    else:
        raise ValueError(f"unsupported pixel format: {pixel_format!r}")

    image = np.ascontiguousarray(image, dtype=np.uint8)
    return Frame(
        sequence=sequence,
        timestamp_ns=time.monotonic_ns() if timestamp_ns is None else timestamp_ns,
        width=width,
        height=height,
        pixel_format=pixel_format,
        image=image,
    )


class _ServerStats:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._start_ns = time.monotonic_ns()
        self.captured_frames = 0
        self.delivered_frames = 0
        self.dropped_frames = 0

    def captured(self) -> None:
        with self._lock:
            self.captured_frames += 1

    def delivered(self) -> None:
        with self._lock:
            self.delivered_frames += 1

    def dropped(self, count: int = 1) -> None:
        with self._lock:
            self.dropped_frames += count

    def snapshot(self, connected_clients: int) -> dict[str, Any]:
        elapsed_s = max(1e-9, (time.monotonic_ns() - self._start_ns) / 1e9)
        with self._lock:
            return {
                "captured_frames": self.captured_frames,
                "delivered_frames": self.delivered_frames,
                "dropped_frames": self.dropped_frames,
                "capture_fps": self.captured_frames / elapsed_s,
                "connected_clients": connected_clients,
            }


class _ClientConnection:
    def __init__(
        self,
        sock: socket.socket,
        stats: _ServerStats,
        on_closed: Any,
    ) -> None:
        self._sock = sock
        self._stats = stats
        self._on_closed = on_closed
        self._cond = threading.Condition()
        self._pending: bytes | None = None
        self._closed = False
        self._thread = threading.Thread(
            target=self._writer_loop, name="test-source-writer", daemon=True
        )

    def start(self) -> None:
        self._thread.start()

    def enqueue(self, payload: bytes) -> None:
        with self._cond:
            if self._closed:
                return
            if self._pending is not None:
                # Previous frame was not sent yet: discard it (latest wins).
                self._stats.dropped()
            self._pending = payload
            self._cond.notify_all()

    def close(self) -> None:
        with self._cond:
            if self._closed:
                return
            self._closed = True
            self._pending = None
            self._cond.notify_all()
        try:
            self._sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self._sock.close()
        except OSError:
            pass

    def join(self, timeout: float = 1.0) -> None:
        self._thread.join(timeout=timeout)

    def _writer_loop(self) -> None:
        try:
            while True:
                with self._cond:
                    while self._pending is None and not self._closed:
                        self._cond.wait()
                    if self._closed:
                        return
                    payload = self._pending
                    self._pending = None
                try:
                    self._sock.sendall(payload)
                except OSError:
                    return
                self._stats.delivered()
        finally:
            self.close()
            self._on_closed(self)


class UnixFrameServer:
    """Minimal Unix-socket frame broadcaster (test source / test fixture)."""

    def __init__(self, socket_path: str, send_timeout: float = 1.0) -> None:
        self.socket_path = str(socket_path)
        self.send_timeout = send_timeout
        self._stats = _ServerStats()
        self._lock = threading.Lock()
        self._clients: list[_ClientConnection] = []
        self._stop = threading.Event()
        self._listen_sock: socket.socket | None = None
        self._accept_thread: threading.Thread | None = None

    def start(self) -> "UnixFrameServer":
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.bind(self.socket_path)
        sock.listen(8)
        sock.settimeout(0.2)
        self._listen_sock = sock
        self._stop.clear()
        self._accept_thread = threading.Thread(
            target=self._accept_loop, name="test-source-accept", daemon=True
        )
        self._accept_thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._listen_sock is not None:
            try:
                self._listen_sock.close()
            except OSError:
                pass
        with self._lock:
            clients = list(self._clients)
            self._clients.clear()
        for client in clients:
            client.close()
        for client in clients:
            client.join(timeout=1.0)
        if self._accept_thread is not None and self._accept_thread is not threading.current_thread():
            self._accept_thread.join(timeout=1.0)
        self._accept_thread = None
        self._listen_sock = None
        try:
            import os

            os.unlink(self.socket_path)
        except FileNotFoundError:
            pass
        except OSError:
            pass

    def publish(self, frame: Frame) -> None:
        payload = encode_frame(frame)
        self._stats.captured()
        with self._lock:
            clients = list(self._clients)
        if not clients:
            self._stats.dropped()
            return
        for client in clients:
            client.enqueue(payload)

    @property
    def connected_clients(self) -> int:
        with self._lock:
            return len(self._clients)

    def stats(self) -> dict[str, Any]:
        return self._stats.snapshot(self.connected_clients)

    def _accept_loop(self) -> None:
        sock = self._listen_sock
        assert sock is not None
        while not self._stop.is_set():
            try:
                readable, _, _ = select.select([sock], [], [], 0.2)
            except (OSError, ValueError):
                break
            if not readable:
                continue
            try:
                conn, _ = sock.accept()
            except OSError:
                if self._stop.is_set():
                    break
                continue
            conn.settimeout(self.send_timeout)
            client = _ClientConnection(conn, self._stats, self._remove_client)
            with self._lock:
                self._clients.append(client)
            client.start()

    def _remove_client(self, client: _ClientConnection) -> None:
        with self._lock:
            if client in self._clients:
                self._clients.remove(client)


def run_test_source(
    socket_path: str,
    *,
    width: int = 640,
    height: int = 360,
    fps: float = 10.0,
    pixel_format: str = "BGRA",
    duration: float | None = None,
    log_interval: float = 5.0,
    stop_event: threading.Event | None = None,
) -> None:
    if fps <= 0:
        raise ValueError("fps must be positive")
    server = UnixFrameServer(socket_path).start()
    stop = stop_event or threading.Event()
    period = 1.0 / fps
    next_deadline = time.monotonic()
    start_time = time.monotonic()
    last_log = start_time
    sequence = 0
    logger.info(
        "test frame source listening on %s (%dx%d, %.1f fps, %s)",
        socket_path,
        width,
        height,
        fps,
        pixel_format,
    )
    try:
        while not stop.is_set():
            if duration is not None and time.monotonic() - start_time >= duration:
                break
            now = time.monotonic()
            if now < next_deadline:
                time.sleep(min(next_deadline - now, 0.1))
                continue
            frame = generate_test_frame(sequence, width, height, pixel_format)
            server.publish(frame)
            sequence += 1
            next_deadline += period
            if next_deadline < time.monotonic():
                next_deadline = time.monotonic()
            if time.monotonic() - last_log >= log_interval:
                last_log = time.monotonic()
                logger.info("test source stats: %s", server.stats())
    finally:
        server.stop()
        logger.info("test source stopped: %s", server.stats())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Synthetic Unix-socket frame source")
    parser.add_argument("--socket", default="/tmp/capture-daemon.sock")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument(
        "--pixel-format",
        choices=["BGRA", "RGBA", "RGB", "BGR", "GRAY"],
        default="BGRA",
    )
    parser.add_argument("--duration", type=float, default=None, help="Stop after N seconds")
    parser.add_argument("--log-interval", type=float, default=5.0)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        run_test_source(
            args.socket,
            width=args.width,
            height=args.height,
            fps=args.fps,
            pixel_format=args.pixel_format,
            duration=args.duration,
            log_interval=args.log_interval,
        )
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
