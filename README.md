# Realtime macOS Screen Capture → State Classification Pipeline

Minimal, modular scaffolding for capturing one macOS application window,
transporting frames over a Unix socket to Python, preprocessing them, passing
them through a replaceable state-classifier interface, and exposing
classification results / state changes to an agent.

**No model is trained, downloaded, or invented here.** There is no dataset,
no weights, and no defined class labels. `PlaceholderClassifier` is the
default and returns `state=None`; `FastaiClassifier` is a skeleton ready for a
future exported fastai learner.

## Architecture

```text
macOS Application Window
        |
        v
ScreenCaptureKit (Swift, capture/swift)
        |
        v
Frame Acquisition (single window, configurable size/FPS)
        |
        v
Latest Frame Slot per client (latest-frame-wins, no FIFO backlog)
        |
        v
Frame Transport (Unix domain socket, binary framing)
        |
        v
Python Frame Consumer (pipeline/client.py)
        |
        v
Preprocessing (pipeline/preprocessing.py)
        |
        v
StateClassifier interface (classifier/interface.py)
        |
        +---- PlaceholderClassifier (classifier/placeholder.py)
        |
        +---- FastaiClassifier skeleton (classifier/fastai_classifier.py)
        |
        v
State Change Detection (pipeline/state_detector.py)
        |
        v
Agent / Observation Interface (agent/observation.py)
```

Capture is independent from classification. The agent only talks to
`ObservationPipeline`, so the frame source could be replaced without changing
the agent or classifier code.

## Project layout

```text
capture/
  swift/
    Package.swift
    Sources/CaptureDaemon/
      main.swift             CLI, signals, stats logging, shutdown
      CaptureSession.swift   ScreenCaptureKit window selection + capture
      FrameServer.swift      Unix socket server, per-client latest-frame slots
      WireProtocol.swift     binary header encoding, monotonic clock, logging
      Stats.swift            captured/delivered/dropped/FPS counters
  protocol/
    README.md                wire protocol specification
classifier/
  interface.py               StateClassifier ABC
  placeholder.py             PlaceholderClassifier (state=None)
  fastai_classifier.py       lazy fastai adapter skeleton
  result.py                  ClassificationResult
pipeline/
  frame.py                   Frame value object
  protocol.py                encode/decode + incremental FrameDecoder
  client.py                  FrameClient with latest-frame-wins + reconnect
  preprocessing.py           configurable resize/color/grayscale/ROI
  state_detector.py          StateDetector + StateChange events
  metrics.py                 lightweight metrics
  test_source.py             synthetic Unix-socket frame source
  demo.py                    end-to-end CLI demo
agent/
  observation.py             ObservationPipeline agent interface
tests/                       infrastructure tests (no trained model needed)
```

## Requirements

- macOS 13+ with ScreenCaptureKit (Swift 5.9+ toolchain, Xcode command line
  tools)
- Python 3.10+ with `numpy` and `pillow` (`pytest` for tests)
- `fastai`/PyTorch are **optional** and only imported lazily by
  `FastaiClassifier.load_model`.

## Python setup

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

Run the tests:

```bash
.venv/bin/python -m pytest
```

## Run without ScreenCaptureKit (synthetic frame source)

This exercises the real Unix socket transport, client, preprocessing,
placeholder classifier, state detector, agent interface and metrics.

Terminal 1 — synthetic source (same wire protocol as the Swift daemon):

```bash
.venv/bin/python -m pipeline.test_source \
  --socket /tmp/capture-daemon.sock \
  --width 640 --height 360 --fps 10
```

Terminal 2 — pipeline demo (placeholder classifier):

```bash
.venv/bin/python -m pipeline.demo \
  --socket /tmp/capture-daemon.sock \
  --classifier placeholder \
  --width 224 --height 224
```

The demo logs `state=None confidence=None`, periodic metrics (received /
processed / dropped frames, FPS, transport latency, classification latency,
connection status) and never emits fake state changes. Stop either process
with `Ctrl+C`; the client keeps reconnecting if the source restarts.

## Build and run the macOS capture daemon

```bash
cd capture/swift
swift build -c release
```

List capturable windows (requires Screen Recording permission):

```bash
.build/release/CaptureDaemon list
```

Output lines look like:

```text
id=1234 app="Safari" bundle="com.apple.Safari" title="Example" size=1440x900
```

Run the daemon against a window by bundle id (optionally exact title):

```bash
.build/release/CaptureDaemon run \
  --bundle-id com.apple.Safari \
  --title "Example" \
  --width 640 --height 360 --fps 30 \
  --socket /tmp/capture-daemon.sock
```

Defaults: `--width 640 --height 360 --fps 30 --socket
/tmp/capture-daemon.sock --log-interval 5`. If several windows match the
bundle id (and optional title), the largest one is selected. `--duration N`
stops automatically after N seconds.

In another terminal, run the Python consumer/pipeline against it:

```bash
.venv/bin/python -m pipeline.demo --socket /tmp/capture-daemon.sock
```

The Swift daemon logs captured/delivered/dropped frame counts, capture FPS and
connected clients to stderr every `--log-interval` seconds. It stops cleanly on
`SIGINT`/`SIGTERM`, removes its socket file, and shuts down if the target
window disappears or the stream stops with an error.

### macOS permissions

ScreenCaptureKit requires Screen Recording permission. On first run macOS may
prompt; if it does not (or the CLI was denied), enable the executable's parent
terminal app (or the built binary) under **System Settings → Privacy &
Security → Screen & System Audio Recording**, then rerun. `CaptureDaemon`
checks `CGPreflightScreenCaptureAccess()` and requests access if needed.

## Configuration summary

- **Capture (Swift):** bundle id, optional exact window title, output
  width/height, maximum FPS (`SCStreamConfiguration.minimumFrameInterval`),
  socket path, stats log interval, optional duration.
- **Transport:** Unix socket path, binary protocol v1 documented in
  [`capture/protocol/README.md`](capture/protocol/README.md). Latest-frame-wins
  at the daemon, test source, and Python client.
- **Preprocessing (`PreprocessConfig`):** target `width`/`height` (both or
  neither), `color_order` (`"RGB"` or `"BGR"`), optional `grayscale`, optional
  `roi=(x, y, width, height)`. Input formats `BGRA`, `RGBA`, `RGB`, `BGR`,
  `GRAY` are normalized. Output is a new `Frame` with the same `sequence` and
  `timestamp_ns`.
- **State detection (`StateDetector`):** `confidence_threshold` (0–1,
  default 0), `emit_initial` (default True). Results with `state=None` are
  ignored and never emit events.
- **Agent (`ObservationPipeline`):**
  - `wait_for_next_result(after_sequence=None, timeout=1.0)`
  - `wait_for_state_change(after_change_count=None, timeout=1.0)`
  - `latest_result` / `get_latest_result()`
  - `latest_state`, `latest_state_change`, `change_count`
  - `metrics_snapshot()`

## Python API examples

```python
from pipeline.client import FrameClient

client = FrameClient("/tmp/capture-daemon.sock").start()
frame = client.wait_for_next_frame(timeout=1.0)
# frame.sequence, frame.timestamp_ns, frame.width, frame.height,
# frame.pixel_format, frame.image (numpy uint8)
```

```python
from agent.observation import ObservationPipeline
from classifier.placeholder import PlaceholderClassifier
from pipeline.client import FrameClient
from pipeline.metrics import Metrics
from pipeline.preprocessing import PreprocessConfig, Preprocessor
from pipeline.state_detector import StateDetector

metrics = Metrics()
client = FrameClient("/tmp/capture-daemon.sock", metrics=metrics).start()
pipeline = ObservationPipeline(
    client,
    Preprocessor(PreprocessConfig(width=224, height=224, color_order="RGB")),
    PlaceholderClassifier(),
    StateDetector(),
    metrics,
).start()

result = pipeline.wait_for_next_result(timeout=1.0)   # ClassificationResult
change = pipeline.wait_for_state_change(timeout=1.0)   # StateChange or None
state = pipeline.latest_state                          # None for placeholder
```

## Observability

- **Swift daemon stderr:** captured frames, delivered frames, dropped frames,
  capture FPS, connected clients, connection/disconnection and error logs.
- **Python `Metrics`:** `frames_received`, `frames_processed`,
  `frames_dropped` (estimated from sequence gaps), `receive_fps`,
  `processing_fps`, `transport_latency_ms` (last + average),
  `classification_latency_ms` (last + average), `connected`, `last_sequence`,
  `uptime_s`.
- **Socket status:** `FrameClient.connected` and `FrameClient.last_error`.

## Tests

```bash
.venv/bin/python -m pytest
```

Covered without any trained model: protocol encode/decode and header layout,
partial socket reads (byte-by-byte and socket chunks), sequence handling,
latest-frame-wins on both server and client, client disconnect/reconnect
(including daemon restart with reset sequence), preprocessing operations,
placeholder classifier, result validation, fastai skeleton error paths,
state-change detection/confidence thresholds/placeholder handling, agent
observation API, and end-to-end operation with the synthetic Unix-socket frame
source.

## Troubleshooting

- **Permission denied / no windows listed:** grant Screen Recording permission
  to Terminal (or the executable) in System Settings, then restart Terminal.
- **`No matching window found`:** run `CaptureDaemon list` and use the exact
  `bundle=` value; window titles may be empty for some windows.
- **Socket path error / bind failed:** ensure the path is ≤103 bytes and its
  directory exists; a stale socket is unlinked on startup. Use e.g.
  `/tmp/capture-daemon.sock`.
- **Client keeps reconnecting:** the daemon is not running or the socket path
  differs. Check `FrameClient.last_error` / logs.
- **`FastaiClassifier` raises `NotImplementedError`:** expected until a trained
  exported learner is supplied via `load_model(path)`.
- **`ImportError: fastai/PyTorch is not installed`:** only `FastaiClassifier`
  needs fastai; install it later in the environment that runs the trained
  model. Capture and placeholder paths do not require it.
- **Transport latency looks wrong/negative:** capture and consumer must run on
  the same host and use the same monotonic clock domain (the Swift daemon uses
  `DispatchTime.now().uptimeNanoseconds`, matching Python
  `time.monotonic_ns()`).
- **`CGS_REQUIRE_INIT` / capture aborts:** ScreenCaptureKit needs a logged-in
  GUI/WindowServer session. The daemon calls `CGMainDisplayID()` first to
  initialize CoreGraphics in a plain CLI process; running over SSH/headless
  without a desktop session is not supported.
- **Static window still produces frames:** ScreenCaptureKit only sends samples
  on change; the daemon's frame timer re-publishes the latest image at the
  configured FPS with a new sequence/timestamp so consumers receive
  continuous frames.

## Adding a dataset and training a fastai model later

1. **Collect labelled frames.** Run the pipeline with `PlaceholderClassifier`
   or a logging consumer, save frames (or `frame.image`) together with labels
   you define yourself — the pipeline intentionally ships no labels or
   dataset.
2. **Train with fastai.** Build a fastai `ImageDataLoaders` / `DataBlock`
   dataset using the same preprocessing contract your runtime will use
   (output dimensions, RGB vs BGR, grayscale, ROI, any normalization).
   Training code/dependencies can live outside this scaffolding or in a
   separate training module; nothing in capture or transport changes.
3. **Export the learner.** Use fastai's `learner.export("model.pkl")` (which
   saves architecture/weights/vocabulary; no download is needed at runtime).
4. **Load it at runtime:**
   ```python
   from classifier.fastai_classifier import FastaiClassifier
   classifier = FastaiClassifier(model_path="model.pkl")
   classifier.load_model()  # lazy-imports fastai; raises clear errors if missing
   ```
   The learner's own vocabulary supplies state names; `FastaiClassifier`
   preserves `sequence` and `timestamp_ns` in its `ClassificationResult`.

## Plugging the trained model in without changing capture or transport

Keep the same `FrameClient` → `Preprocessor` → `StateClassifier` →
`StateDetector` → `ObservationPipeline` graph and swap only the classifier:

```python
from classifier.fastai_classifier import FastaiClassifier
from pipeline.preprocessing import PreprocessConfig, Preprocessor

classifier = FastaiClassifier(model_path="model.pkl")
classifier.load_model()

pipeline = ObservationPipeline(
    client,
    Preprocessor(PreprocessConfig(width=224, height=224, color_order="RGB")),
    classifier,
    StateDetector(confidence_threshold=0.6),
    metrics,
).start()
```

Or from the CLI:

```bash
.venv/bin/python -m pipeline.demo --classifier fastai --model-path model.pkl
```

Capture (Swift ScreenCaptureKit), the Unix socket protocol, `FrameClient`,
preprocessing, state change detection and the agent interface remain
unchanged. Ensure `PreprocessConfig` matches the transforms used for training
and that the chosen classifier outputs the labels defined in your dataset.

## What is working vs. placeholder

**Working:** ScreenCaptureKit single-window capture daemon with configurable
resolution/FPS, window enumeration/selection, window-disappearance and error
handling, clean shutdown; latest-frame-wins Unix socket transport with
documented binary framing; Python client with partial-read-safe decoding,
latest-frame retrieval, blocking next-frame wait, metadata preservation and
automatic reconnect; preprocessing (ROI, BGRA/RGBA/BGR/RGB/gray conversion,
optional grayscale, resize); placeholder classifier; classifier interface and
lazy fastai skeleton; state change detection with confidence thresholds and
placeholder handling; agent observation interface; lightweight metrics and
logging; synthetic frame source; automated infrastructure tests.

**Placeholder / not implemented:** actual classification (returns `state=None`,
`confidence=None`), fastai model loading/prediction until a model file and
fastai/PyTorch are supplied, training/data collection/labels, and any
game-specific or LLM integration.
