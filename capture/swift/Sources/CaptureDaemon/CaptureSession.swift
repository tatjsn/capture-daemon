import CoreGraphics
import CoreMedia
import CoreVideo
import Foundation
import ScreenCaptureKit

enum CaptureError: Error, CustomStringConvertible {
    case permissionDenied
    case windowNotFound(bundleID: String, title: String?)
    case shareableContentFailed(String)
    case streamStartFailed(String)
    case streamOutputFailed(String)

    var description: String {
        switch self {
        case .permissionDenied:
            return "Screen Recording permission is required (System Settings > Privacy & Security > Screen & System Audio Recording)."
        case .windowNotFound(let bundleID, let title):
            if let title = title {
                return "No matching window found for bundle id '\(bundleID)' and title '\(title)'."
            }
            return "No matching window found for bundle id '\(bundleID)'."
        case .shareableContentFailed(let detail):
            return "Failed to enumerate shareable content: \(detail)"
        case .streamStartFailed(let detail):
            return "Failed to start capture stream: \(detail)"
        case .streamOutputFailed(let detail):
            return "Capture stream error: \(detail)"
        }
    }
}

struct WindowSummary {
    let window: SCWindow
    let appName: String
    let bundleID: String
    let title: String
    let width: Int
    let height: Int
}

final class CaptureSession: NSObject, SCStreamOutput, SCStreamDelegate {
    let options: RunOptions
    let server: FrameServer
    var onStopRequested: ((Error?) -> Void)?

    private let sampleQueue = DispatchQueue(label: "capture.samples", qos: .userInteractive)
    private let monitorQueue = DispatchQueue(label: "capture.window-monitor", qos: .utility)
    private let stateLock = NSLock()
    private var stream: SCStream?
    private var shareableContent: SCShareableContent?
    private var monitorTimer: DispatchSourceTimer?
    private var frameTimer: DispatchSourceTimer?
    private var targetWindowID: CGWindowID?
    private var sequence: UInt64 = 0
    private var stopped = false
    private var monitorCheckInFlight = false
    // Accessed only from the serial sampleQueue.
    private var cachedPayload: Data?
    private var cachedWidth: UInt32 = 0
    private var cachedHeight: UInt32 = 0
    private var lastPublishNs: UInt64 = 0

    init(options: RunOptions, server: FrameServer) {
        self.options = options
        self.server = server
    }

    // MARK: - Window enumeration

    private static func fetchShareableContent() throws -> SCShareableContent {
        let semaphore = DispatchSemaphore(value: 0)
        var fetchedContent: SCShareableContent?
        var fetchError: Error?
        SCShareableContent.getExcludingDesktopWindows(false, onScreenWindowsOnly: true) {
            content, error in
            fetchedContent = content
            fetchError = error
            semaphore.signal()
        }
        semaphore.wait()
        if let error = fetchError {
            throw CaptureError.shareableContentFailed(error.localizedDescription)
        }
        guard let content = fetchedContent else {
            throw CaptureError.shareableContentFailed("empty response")
        }
        return content
    }

    static func listWindows() throws -> [WindowSummary] {
        let content = try fetchShareableContent()
        var summaries: [WindowSummary] = []
        for window in content.windows {
            guard let application = window.owningApplication else { continue }
            let frame = window.frame
            guard frame.width > 0, frame.height > 0 else { continue }
            summaries.append(
                WindowSummary(
                    window: window,
                    appName: application.applicationName,
                    bundleID: application.bundleIdentifier,
                    title: window.title ?? "",
                    width: Int(frame.width),
                    height: Int(frame.height)
                )
            )
        }
        summaries.sort {
            if $0.appName != $1.appName { return $0.appName < $1.appName }
            if $0.title != $1.title { return $0.title < $1.title }
            return $0.window.windowID < $1.window.windowID
        }
        return summaries
    }

    private static func findWindow(
        bundleID: String, title: String?
    ) throws -> (SCShareableContent, SCWindow) {
        let content = try fetchShareableContent()
        let candidates = content.windows.filter { window in
            guard let application = window.owningApplication else { return false }
            guard application.bundleIdentifier == bundleID else { return false }
            if let title = title, window.title != title { return false }
            return window.frame.width > 0 && window.frame.height > 0
        }
        guard let window = candidates.max(by: { lhs, rhs in
            (lhs.frame.width * lhs.frame.height) < (rhs.frame.width * rhs.frame.height)
        }) else {
            throw CaptureError.windowNotFound(bundleID: bundleID, title: title)
        }
        return (content, window)
    }

    // MARK: - Capture lifecycle

    func start() throws {
        // Ensure CoreGraphics/WindowServer is initialized before creating an
        // SCContentFilter (prevents CGS_REQUIRE_INIT abort in plain CLIs).
        _ = CGMainDisplayID()
        guard CGPreflightScreenCaptureAccess() || CGRequestScreenCaptureAccess() else {
            throw CaptureError.permissionDenied
        }

        let (content, window) = try Self.findWindow(bundleID: options.bundleID, title: options.title)
        stateLock.lock()
        self.shareableContent = content
        stateLock.unlock()
        let filter = SCContentFilter(desktopIndependentWindow: window)

        let configuration = SCStreamConfiguration()
        configuration.width = options.width
        configuration.height = options.height
        configuration.minimumFrameInterval = CMTime(
            value: 1, timescale: CMTimeScale(options.fps)
        )
        configuration.pixelFormat = kCVPixelFormatType_32BGRA
        configuration.queueDepth = 1
        configuration.showsCursor = false
        configuration.capturesAudio = false

        let stream = SCStream(filter: filter, configuration: configuration, delegate: self)
        try stream.addStreamOutput(self, type: .screen, sampleHandlerQueue: sampleQueue)
        stateLock.lock()
        self.stream = stream
        self.targetWindowID = window.windowID
        stateLock.unlock()

        try Self.startCapture(stream)
        startWindowMonitor()
        startFrameTimer()
        let appName = window.owningApplication?.applicationName ?? "?"
        Logger.info(
            "capturing window id=\(window.windowID) app=\"\(appName)\" bundle=\"\(options.bundleID)\" "
                + "title=\"\(window.title ?? "")\" -> \(options.width)x\(options.height) @ \(options.fps) fps, "
                + "socket=\(options.socketPath)"
        )
    }

    func stop() {
        stateLock.lock()
        if stopped {
            stateLock.unlock()
            return
        }
        stopped = true
        let activeStream = stream
        stream = nil
        let timer = monitorTimer
        monitorTimer = nil
        let timerForFrames = frameTimer
        frameTimer = nil
        stateLock.unlock()

        timer?.cancel()
        timerForFrames?.cancel()
        if let activeStream = activeStream {
            Self.stopCapture(activeStream)
        }
    }

    private static func startCapture(_ stream: SCStream) throws {
        let semaphore = DispatchSemaphore(value: 0)
        var startError: Error?
        stream.startCapture { error in
            startError = error
            semaphore.signal()
        }
        semaphore.wait()
        if let error = startError {
            throw CaptureError.streamStartFailed(error.localizedDescription)
        }
    }

    private static func stopCapture(_ stream: SCStream) {
        let semaphore = DispatchSemaphore(value: 0)
        stream.stopCapture { _ in
            semaphore.signal()
        }
        _ = semaphore.wait(timeout: .now() + 2.0)
    }

    private func startWindowMonitor() {
        let timer = DispatchSource.makeTimerSource(queue: monitorQueue)
        timer.schedule(deadline: .now() + 2.0, repeating: 2.0)
        timer.setEventHandler { [weak self] in
            self?.checkTargetWindowExists()
        }
        stateLock.lock()
        monitorTimer = timer
        stateLock.unlock()
        timer.resume()
    }

    private func startFrameTimer() {
        let intervalNs = max(1, 1_000_000_000 / UInt64(max(1, options.fps)))
        let timer = DispatchSource.makeTimerSource(queue: sampleQueue)
        timer.schedule(
            deadline: .now() + .nanoseconds(Int(intervalNs)),
            repeating: .nanoseconds(Int(intervalNs)),
            leeway: .milliseconds(1)
        )
        timer.setEventHandler { [weak self] in
            self?.emitCachedFrameIfDue()
        }
        stateLock.lock()
        frameTimer = timer
        stateLock.unlock()
        timer.resume()
    }

    /// ScreenCaptureKit only produces a new sample when window content changes.
    /// When no fresh sample arrives within the frame interval, re-publish the
    /// last captured image with a new sequence/timestamp so frame delivery
    /// remains continuous at the configured maximum FPS.
    private func emitCachedFrameIfDue() {
        stateLock.lock()
        let isStopped = stopped
        stateLock.unlock()
        if isStopped { return }
        guard let payload = cachedPayload, cachedWidth > 0, cachedHeight > 0 else { return }
        let intervalNs = max(1, 1_000_000_000 / UInt64(max(1, options.fps)))
        let toleranceNs = min(intervalNs / 4, 5_000_000)
        let now = monotonicNs()
        if lastPublishNs == 0 || now + toleranceNs >= lastPublishNs + intervalNs {
            publishFrame(width: cachedWidth, height: cachedHeight, payload: payload)
        }
    }

    private func checkTargetWindowExists() {
        stateLock.lock()
        if stopped || monitorCheckInFlight {
            stateLock.unlock()
            return
        }
        guard let targetID = targetWindowID else {
            stateLock.unlock()
            return
        }
        monitorCheckInFlight = true
        stateLock.unlock()

        SCShareableContent.getExcludingDesktopWindows(false, onScreenWindowsOnly: true) {
            [weak self] content, error in
            guard let self = self else { return }
            var disappeared = false
            if let content = content {
                disappeared = !content.windows.contains { $0.windowID == targetID }
            } else if error != nil {
                // Transient enumeration failure: check again next tick.
                disappeared = false
            }
            self.stateLock.lock()
            self.monitorCheckInFlight = false
            let isStopped = self.stopped
            self.stateLock.unlock()
            if disappeared && !isStopped {
                Logger.error("target window disappeared (id=\(targetID)); stopping capture")
                self.onStopRequested?(
                    CaptureError.windowNotFound(bundleID: self.options.bundleID, title: self.options.title)
                )
            }
        }
    }

    // MARK: - SCStreamOutput

    func stream(
        _ stream: SCStream,
        didOutputSampleBuffer sampleBuffer: CMSampleBuffer,
        of type: SCStreamOutputType
    ) {
        guard type == .screen else { return }

        stateLock.lock()
        let isStopped = stopped
        stateLock.unlock()
        if isStopped { return }

        var frameStatus: SCFrameStatus?
        if let attachments = CMSampleBufferGetSampleAttachmentsArray(
            sampleBuffer, createIfNecessary: false
        ) as? [[SCStreamFrameInfo: Any]],
            let attachment = attachments.first,
            let rawStatus = attachment[.status] as? Int,
            let status = SCFrameStatus(rawValue: rawStatus)
        {
            frameStatus = status
            switch status {
            case .complete, .started, .idle:
                break
            case .blank, .suspended, .stopped:
                cachedPayload = nil
                return
            @unknown default:
                break
            }
        }

        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else {
            // ScreenCaptureKit sends idle notifications without a new image
            // when the window content has not changed. Re-publish the last
            // captured image with a fresh sequence/timestamp so delivery stays
            // continuous at the configured capture cadence.
            if frameStatus == .idle, let payload = cachedPayload, cachedWidth > 0, cachedHeight > 0 {
                publishFrame(width: cachedWidth, height: cachedHeight, payload: payload)
            }
            return
        }

        // For idle frames with a buffer, reuse the cached payload rather than
        // copying an identical image again.
        if frameStatus == .idle, let payload = cachedPayload, cachedWidth > 0, cachedHeight > 0 {
            publishFrame(width: cachedWidth, height: cachedHeight, payload: payload)
            return
        }

        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        guard let baseAddress = CVPixelBufferGetBaseAddress(pixelBuffer) else { return }

        let rowBytes = width * 4
        var payload = Data(count: rowBytes * height)
        payload.withUnsafeMutableBytes { destination in
            guard let destinationBase = destination.baseAddress else { return }
            for row in 0..<height {
                memcpy(
                    destinationBase.advanced(by: row * rowBytes),
                    baseAddress.advanced(by: row * bytesPerRow),
                    rowBytes
                )
            }
        }

        cachedPayload = payload
        cachedWidth = UInt32(width)
        cachedHeight = UInt32(height)
        publishFrame(width: UInt32(width), height: UInt32(height), payload: payload)
    }

    private func publishFrame(width: UInt32, height: UInt32, payload: Data) {
        let timestampNs = monotonicNs()
        stateLock.lock()
        if stopped {
            stateLock.unlock()
            return
        }
        sequence += 1
        let frameSequence = sequence
        lastPublishNs = timestampNs
        stateLock.unlock()

        let frame = CapturedFrame(
            sequence: frameSequence,
            timestampNs: timestampNs,
            width: width,
            height: height,
            pixelFormat: PixelFormatCode.bgra.rawValue,
            payload: payload
        )
        server.publish(frame)
    }

    // MARK: - SCStreamDelegate

    func stream(_ stream: SCStream, didStopWithError error: Error) {
        Logger.error("capture stream stopped: \(error.localizedDescription)")
        onStopRequested?(CaptureError.streamOutputFailed(error.localizedDescription))
    }
}
