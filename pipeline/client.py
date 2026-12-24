"""Unix-socket frame consumer with latest-frame-wins buffering and auto-reconnect."""

from __future__ import annotations

import logging
import socket
import threading
import time
from pathlib import Path

from .frame import Frame
from .metrics import Metrics
from .protocol import FrameDecoder

logger = logging.getLogger(__name__)

DEFAULT_SOCKET_PATH = "/tmp/capture-daemon.sock"


class FrameClient:
    """Connects to the capture daemon and exposes the latest frame.

    Only the most recently received frame is retained; older unread frames are
    overwritten. A background thread owns the socket and reconnects if the
    daemon stops, restarts, or the connection drops.
    """

    def __init__(
        self,
        socket_path: str = DEFAULT_SOCKET_PATH,
        *,
        reconnect_interval: float = 0.25,
        connect_timeout: float = 1.0,
        metrics: Metrics | None = None,
        recv_size: int = 65536,
    ) -> None:
        self.socket_path = str(socket_path)
        self.reconnect_interval = reconnect_interval
        self.connect_timeout = connect_timeout
        self.metrics = metrics
        self.recv_size = recv_size

        self._cond = threading.Condition()
        self._latest: Frame | None = None
        self._latest_generation = 0
        self._connection_generation = 0
        self._arrival_count = 0
        self._last_observed_key: tuple[int, int, int] | None = None
        self._connected = False
        self._last_error: str | None = None
        self._sock: socket.socket | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> "FrameClient":
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="frame-client", daemon=True)
        self._thread.start()
        return self

    def close(self) -> None:
        self._stop.set()
        with self._cond:
            sock = self._sock
            self._sock = None
            self._cond.notify_all()
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)
        self._thread = None
        self._set_connected(False)

    stop = close

    def __enter__(self) -> "FrameClient":
        return self.start()

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # -- status ------------------------------------------------------------
    @property
    def connected(self) -> bool:
        with self._cond:
            return self._connected

    @property
    def last_error(self) -> str | None:
        with self._cond:
            return self._last_error

    # -- frame API ---------------------------------------------------------
    def get_latest_frame(self) -> Frame | None:
        """Return the most recently received frame, or None if none yet."""
        with self._cond:
            frame = self._latest
            if frame is not None:
                self._last_observed_key = (
                    frame.sequence,
                    frame.timestamp_ns,
                    self._latest_generation,
                )
            return frame

    def wait_for_next_frame(
        self,
        after_sequence: int | None = None,
        timeout: float | None = None,
    ) -> Frame | None:
        """Block until a frame newer than ``after_sequence`` is available.

        If ``after_sequence`` is None, waits for the next frame arrival after
        the call. Returns None on timeout (or if the client is closed).
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            if after_sequence is None:
                target_arrival = self._arrival_count + 1
                while self._arrival_count < target_arrival:
                    if self._stop.is_set():
                        return None
                    remaining = self._remaining(deadline)
                    if remaining is not None and remaining <= 0:
                        return None
                    self._cond.wait(remaining)
                frame = self._latest
                if frame is not None:
                    self._last_observed_key = (
                        frame.sequence,
                        frame.timestamp_ns,
                        self._latest_generation,
                    )
                return frame

            start_arrival = self._arrival_count
            while True:
                latest = self._latest
                if latest is not None:
                    generation = self._latest_generation
                    key = (latest.sequence, latest.timestamp_ns, generation)
                    is_new = latest.sequence != after_sequence
                    if not is_new and self._last_observed_key is not None:
                        # A restarted daemon may reuse a sequence number. A
                        # frame from a newer connection (or with a new
                        # timestamp) is still new.
                        if generation > self._last_observed_key[2] or (
                            latest.timestamp_ns != self._last_observed_key[1]
                        ):
                            is_new = True
                    if not is_new and self._arrival_count > start_arrival:
                        is_new = True
                    if is_new:
                        self._last_observed_key = key
                        return latest
                if self._stop.is_set():
                    return None
                remaining = self._remaining(deadline)
                if remaining is not None and remaining <= 0:
                    return None
                self._cond.wait(remaining)

    @staticmethod
    def _remaining(deadline: float | None) -> float | None:
        if deadline is None:
            return None
        return max(0.0, deadline - time.monotonic())

    # -- internals ---------------------------------------------------------
    def _set_connected(self, connected: bool) -> None:
        with self._cond:
            self._connected = connected
            self._cond.notify_all()
        if self.metrics is not None:
            self.metrics.set_connected(connected)

    def _record_error(self, message: str) -> None:
        with self._cond:
            self._last_error = message

    def _connect(self) -> socket.socket:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.connect_timeout)
        try:
            sock.connect(self.socket_path)
            sock.settimeout(None)
        except OSError:
            sock.close()
            raise
        return sock

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                sock = self._connect()
            except OSError as exc:
                self._record_error(f"connect failed: {exc}")
                if not self._stop.is_set():
                    logger.debug("waiting for capture daemon at %s: %s", self.socket_path, exc)
                self._stop.wait(self.reconnect_interval)
                continue

            with self._cond:
                self._sock = sock
                self._connection_generation += 1
                self._connected = True
                self._last_error = None
                self._cond.notify_all()
            if self.metrics is not None:
                self.metrics.set_connected(True)
            logger.info("connected to capture daemon at %s", self.socket_path)

            decoder = FrameDecoder()
            reason = "disconnected"
            try:
                while not self._stop.is_set():
                    chunk = sock.recv(self.recv_size)
                    if not chunk:
                        reason = "daemon closed connection"
                        break
                    for frame in decoder.feed(chunk):
                        now_ns = time.monotonic_ns()
                        with self._cond:
                            self._latest = frame
                            self._latest_generation = self._connection_generation
                            self._arrival_count += 1
                            self._cond.notify_all()
                        if self.metrics is not None:
                            self.metrics.record_received(frame, now_ns)
            except OSError as exc:
                reason = str(exc)
            except Exception as exc:  # malformed stream: drop connection and resync
                reason = f"protocol error: {exc}"
            finally:
                try:
                    sock.close()
                except OSError:
                    pass
                with self._cond:
                    if self._sock is sock:
                        self._sock = None
                    self._connected = False
                    self._cond.notify_all()
                if self.metrics is not None:
                    self.metrics.set_connected(False)
                if not self._stop.is_set():
                    self._record_error(reason)
                    logger.warning(
                        "capture daemon connection lost (%s); reconnecting to %s",
                        reason,
                        self.socket_path,
                    )

            if not self._stop.is_set():
                self._stop.wait(self.reconnect_interval)
