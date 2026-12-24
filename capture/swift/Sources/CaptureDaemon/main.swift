import CoreGraphics
import Foundation

struct RunOptions {
    var bundleID: String = ""
    var title: String? = nil
    var width: Int = 640
    var height: Int = 360
    var fps: Int = 30
    var socketPath: String = "/tmp/capture-daemon.sock"
    var logInterval: Double = 5.0
    var duration: Double? = nil
}

let usage = """
Usage:
  CaptureDaemon list
  CaptureDaemon run --bundle-id <bundle-id> [options]

Run options:
  --bundle-id <id>       Target application bundle identifier (required)
  --title <title>        Optional exact window title
  --width <px>           Output width (default 640)
  --height <px>          Output height (default 360)
  --fps <fps>            Maximum capture FPS (default 30)
  --socket <path>        Unix socket path (default /tmp/capture-daemon.sock)
  --log-interval <sec>   Stats logging interval (default 5)
  --duration <sec>       Optional automatic stop after N seconds
  -h, --help             Show this help
"""

enum ParseOutcome {
    case success(RunOptions)
    case failure(String)
    case help
}

func parseRunOptions(_ arguments: [String]) -> ParseOutcome {
    var options = RunOptions()
    var index = 0
    while index < arguments.count {
        let argument = arguments[index]
        if argument == "-h" || argument == "--help" {
            return .help
        }
        guard argument.hasPrefix("--") else {
            return .failure("unexpected argument: \(argument)")
        }
        let key: String
        let value: String
        if let equalsIndex = argument.firstIndex(of: "=") {
            key = String(argument[..<equalsIndex])
            value = String(argument[argument.index(after: equalsIndex)...])
            index += 1
        } else {
            key = argument
            guard index + 1 < arguments.count else {
                return .failure("missing value for \(key)")
            }
            value = arguments[index + 1]
            index += 2
        }

        switch key {
        case "--bundle-id":
            options.bundleID = value
        case "--title":
            options.title = value
        case "--width":
            guard let width = Int(value), width > 0 else {
                return .failure("--width must be a positive integer")
            }
            options.width = width
        case "--height":
            guard let height = Int(value), height > 0 else {
                return .failure("--height must be a positive integer")
            }
            options.height = height
        case "--fps":
            guard let fps = Int(value), fps > 0, fps <= 240 else {
                return .failure("--fps must be an integer between 1 and 240")
            }
            options.fps = fps
        case "--socket":
            options.socketPath = value
        case "--log-interval":
            guard let interval = Double(value), interval > 0 else {
                return .failure("--log-interval must be a positive number")
            }
            options.logInterval = interval
        case "--duration":
            guard let duration = Double(value), duration > 0 else {
                return .failure("--duration must be a positive number")
            }
            options.duration = duration
        default:
            return .failure("unknown option: \(key)")
        }
    }
    guard !options.bundleID.isEmpty else {
        return .failure("--bundle-id is required for run")
    }
    return .success(options)
}

final class ShutdownCoordinator {
    let session: CaptureSession
    let server: FrameServer
    let stats: CaptureStats
    let stopSemaphore = DispatchSemaphore(value: 0)
    private let lock = NSLock()
    private var stopped = false
    var exitCode: Int32 = 0

    init(session: CaptureSession, server: FrameServer, stats: CaptureStats) {
        self.session = session
        self.server = server
        self.stats = stats
    }

    func requestStop(reason: String?, code: Int32 = 0) {
        lock.lock()
        if stopped {
            lock.unlock()
            return
        }
        stopped = true
        lock.unlock()

        if let reason = reason {
            Logger.info(reason)
        }
        session.stop()
        let connected = server.connectedClients
        server.stop()
        let snapshot = stats.snapshot(connectedClients: connected)
        Logger.info(
            String(
                format: "shutdown stats: captured=%llu delivered=%llu dropped=%llu capture_fps=%.1f",
                snapshot.capturedFrames,
                snapshot.deliveredFrames,
                snapshot.droppedFrames,
                snapshot.captureFPS
            )
        )
        exitCode = code
        stopSemaphore.signal()
    }
}

func ensureScreenRecordingPermission() -> Bool {
    // A plain CLI has no AppKit/WindowServer connection. ScreenCaptureKit's
    // window-filter path aborts with CGS_REQUIRE_INIT unless CoreGraphics has
    // been initialized first; CGMainDisplayID() establishes that connection.
    _ = CGMainDisplayID()
    if CGPreflightScreenCaptureAccess() {
        return true
    }
    if CGRequestScreenCaptureAccess() {
        return true
    }
    Logger.error(
        "Screen Recording permission is required. Enable it for Terminal/this executable in "
            + "System Settings > Privacy & Security > Screen & System Audio Recording, then rerun."
    )
    return false
}

func runListCommand() -> Int32 {
    guard ensureScreenRecordingPermission() else { return 1 }
    do {
        let windows = try CaptureSession.listWindows()
        if windows.isEmpty {
            Logger.info("No capturable windows found.")
        }
        for summary in windows {
            print(
                "id=\(summary.window.windowID) app=\"\(summary.appName)\" "
                    + "bundle=\"\(summary.bundleID)\" title=\"\(summary.title)\" "
                    + "size=\(summary.width)x\(summary.height)"
            )
        }
        return 0
    } catch {
        Logger.error("failed to list windows: \(error)")
        return 1
    }
}

func runCaptureCommand(_ options: RunOptions) -> Int32 {
    let stats = CaptureStats()
    let server = FrameServer(socketPath: options.socketPath, stats: stats)
    Logger.info("starting frame server on \(options.socketPath)")
    do {
        try server.start()
    } catch {
        Logger.error("failed to start frame server: \(error)")
        return 1
    }

    let session = CaptureSession(options: options, server: server)
    let coordinator = ShutdownCoordinator(session: session, server: server, stats: stats)
    session.onStopRequested = { error in
        if let error = error {
            Logger.error(error.localizedDescription)
        }
        coordinator.requestStop(reason: "stopping capture daemon", code: error == nil ? 0 : 1)
    }

    do {
        try session.start()
    } catch {
        Logger.error("failed to start capture: \(error)")
        coordinator.requestStop(reason: nil, code: 1)
        _ = coordinator.stopSemaphore.wait(timeout: .now() + 2.0)
        return 1
    }

    // Signals for clean shutdown.
    signal(SIGINT, SIG_IGN)
    signal(SIGTERM, SIG_IGN)
    let signalQueue = DispatchQueue(label: "capture.signals")
    var signalSources: [DispatchSourceSignal] = []
    for signalNumber in [SIGINT, SIGTERM] {
        let source = DispatchSource.makeSignalSource(signal: signalNumber, queue: signalQueue)
        source.setEventHandler {
            coordinator.requestStop(reason: "received signal \(signalNumber)", code: 0)
        }
        source.resume()
        signalSources.append(source)
    }

    // Periodic observability log.
    let statsQueue = DispatchQueue(label: "capture.stats")
    let statsTimer = DispatchSource.makeTimerSource(queue: statsQueue)
    statsTimer.schedule(deadline: .now() + options.logInterval, repeating: options.logInterval)
    statsTimer.setEventHandler {
        let snapshot = stats.snapshot(connectedClients: server.connectedClients)
        Logger.info(
            String(
                format: "stats: captured=%llu delivered=%llu dropped=%llu capture_fps=%.1f clients=%d",
                snapshot.capturedFrames,
                snapshot.deliveredFrames,
                snapshot.droppedFrames,
                snapshot.captureFPS,
                snapshot.connectedClients
            )
        )
    }
    statsTimer.resume()

    var durationTimer: DispatchSourceTimer?
    if let duration = options.duration {
        let timer = DispatchSource.makeTimerSource(queue: signalQueue)
        timer.schedule(deadline: .now() + duration)
        timer.setEventHandler {
            coordinator.requestStop(reason: "duration elapsed", code: 0)
        }
        timer.resume()
        durationTimer = timer
    }

    coordinator.stopSemaphore.wait()
    statsTimer.cancel()
    durationTimer?.cancel()
    for source in signalSources {
        source.cancel()
    }
    return coordinator.exitCode
}

func main() -> Int32 {
    let arguments = Array(CommandLine.arguments.dropFirst())
    guard let command = arguments.first else {
        print(usage)
        return 1
    }
    if command == "-h" || command == "--help" || command == "help" {
        print(usage)
        return 0
    }
    if command == "list" {
        if arguments.count > 1 {
            Logger.error("unexpected arguments for list")
            return 1
        }
        return runListCommand()
    }
    if command == "run" {
        switch parseRunOptions(Array(arguments.dropFirst())) {
        case .success(let options):
            return runCaptureCommand(options)
        case .failure(let message):
            Logger.error(message)
            print(usage)
            return 1
        case .help:
            print(usage)
            return 0
        }
    }
    Logger.error("unknown command: \(command)")
    print(usage)
    return 1
}

exit(main())
