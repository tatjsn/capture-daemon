# Capture → Python frame transport protocol (v1)

The Swift `CaptureDaemon` listens on a Unix domain stream socket
(`AF_UNIX`, `SOCK_STREAM`) and pushes captured frames to every connected
client. Python's `FrameClient` and the synthetic test source
(`pipeline/test_source.py`) implement the same protocol.

- Default socket path: `/tmp/capture-daemon.sock` (configurable with `--socket`).
- The daemon is the server; Python consumers connect as clients.
- No client requests are needed: frames are pushed as they are captured.
- The socket path must fit in `sockaddr_un.sun_path` (at most 103 bytes).

## Framing

Each frame is one message consisting of a fixed 40-byte header followed by
`payload_length` bytes of raw pixel data. All multi-byte integers are
**little-endian**. There is no padding between header and payload and no
message delimiter.

### Header (40 bytes)

| Offset | Size | Type    | Field           | Notes |
|-------:|-----:|---------|-----------------|-------|
| 0      | 4    | bytes   | `magic`         | ASCII `CAPF` (`0x43 0x41 0x50 0x46`) |
| 4      | 1    | uint8   | `version`       | `1` |
| 5      | 1    | uint8   | `pixel_format`  | See pixel format table |
| 6      | 2    | uint16  | `header_length` | Always `40` |
| 8      | 8    | uint64  | `sequence`      | Frame sequence number, incremented per captured frame |
| 16     | 8    | uint64  | `timestamp_ns`  | Monotonic capture timestamp in nanoseconds |
| 24     | 4    | uint32  | `width`         | Frame width in pixels |
| 28     | 4    | uint32  | `height`        | Frame height in pixels |
| 32     | 4    | uint32  | `payload_length`| Bytes of pixel data following the header |
| 36     | 4    | uint32  | `flags`         | Reserved; currently `0` |

Python struct format: `"<4sBBHQQIIII"` (40 bytes).

### Pixel formats

| Code | Name   | Bytes/pixel | Payload layout |
|-----:|--------|------------:|----------------|
| 1    | `BGRA` | 4           | Row-major, tightly packed, top-left origin. Swift daemon output. |
| 2    | `RGBA` | 4           | Row-major, tightly packed |
| 3    | `RGB`  | 3           | Row-major, tightly packed |
| 4    | `BGR`  | 3           | Row-major, tightly packed |
| 5    | `GRAY` | 1           | Row-major, one byte per pixel |

`payload_length` must equal `width * height * bytes_per_pixel`. There is no
row padding on the wire; the Swift daemon strips `CVPixelBuffer` row padding
when copying the frame.

In Python the payload becomes a NumPy `uint8` array shaped
`(height, width, channels)` (or `(height, width)` for `GRAY`), exposed through
`Frame.pixel_format` as the name string (`"BGRA"`, etc.).

### Timestamps

`timestamp_ns` is taken from the capture host's monotonic clock
(`DispatchTime.now().uptimeNanoseconds` on macOS), which is the same clock
domain as Python's `time.monotonic_ns()` on the same host. This allows the
consumer to estimate transport latency as `time.monotonic_ns() -
frame.timestamp_ns`.

### Sequence numbers

`sequence` starts at 1 in the Swift daemon and increments for each captured
frame. It resets when the daemon restarts. `FrameClient` treats a frame as new
when its sequence differs from the previous sequence, when its timestamp
changes, or when it arrives on a new connection (handling restarts that reuse
a sequence number).

## Reading frames robustly

Stream sockets may deliver a frame in arbitrary chunks (including a single
byte at a time), and multiple frames may arrive in one `recv()`. Consumers
must:

1. Buffer incoming bytes.
2. Wait until at least 40 bytes are available, then decode and validate the
   header.
3. Wait until `40 + payload_length` bytes are buffered.
4. Consume exactly that many bytes as one frame and repeat.

`pipeline.protocol.FrameDecoder` implements this incremental state machine.
Malformed headers (bad magic/version/format, length mismatch) raise
`ProtocolError`; `FrameClient` closes that connection and reconnects rather
than trying to resynchronise a corrupt stream.

## Delivery semantics: latest frame wins

There is no unbounded FIFO queue anywhere in the pipeline:

- **Swift daemon:** each connected client has a single pending-frame slot
  protected by a condition variable. Publishing a new frame overwrites any
  unconsumed pending frame (and increments the dropped counter). Each client
  has its own writer thread so one slow client does not block others; a
  client whose send times out or fails is disconnected.
- **Python test source:** mirrors the same per-client pending-slot behaviour.
- **Python consumer:** `FrameClient` keeps only the latest received frame.
  `get_latest_frame()` is non-blocking; `wait_for_next_frame()` blocks for a
  new frame and returns the newest one available, discarding stale frames.

If no clients are connected, the Swift daemon counts captured frames as
dropped. If multiple clients are connected, `delivered` counts per-client
deliveries.

## Connection lifecycle and reconnects

- Clients may connect and disconnect at any time; the daemon accepts new
  connections continuously.
- On disconnect, EOF, send error/timeout, or protocol error, `FrameClient`
  marks `connected = False`, closes the socket, retries connecting every
  `reconnect_interval` seconds (default 0.25 s), and resumes receiving from
  the restarted daemon.
- The daemon removes stale socket files on startup and on clean shutdown
  (`SIGINT`/`SIGTERM`).
- ScreenCaptureKit only emits new samples when window content changes. To keep
  delivery continuous at the configured maximum FPS, the daemon re-publishes
  the most recent image with a fresh `sequence` and `timestamp_ns` when no
  fresh sample has arrived within the frame interval. This keeps the latest
  frame fresh for consumers even when the target window is static.

## Observability

The Swift daemon logs periodic stats to stderr:
`captured`, `delivered`, `dropped`, `capture_fps`, and connected clients.
The Python `Metrics` object records received/processed/dropped counts,
receive/processing FPS, transport latency, classification latency, and socket
connection status.
