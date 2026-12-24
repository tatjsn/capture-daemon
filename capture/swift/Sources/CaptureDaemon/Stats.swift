import Foundation

struct StatsSnapshot {
    let capturedFrames: UInt64
    let deliveredFrames: UInt64
    let droppedFrames: UInt64
    let captureFPS: Double
    let connectedClients: Int
}

final class CaptureStats {
    private let lock = NSLock()
    private let startNs: UInt64 = monotonicNs()
    private var capturedFrames: UInt64 = 0
    private var deliveredFrames: UInt64 = 0
    private var droppedFrames: UInt64 = 0

    func recordCaptured() {
        lock.lock()
        capturedFrames += 1
        lock.unlock()
    }

    func recordDelivered() {
        lock.lock()
        deliveredFrames += 1
        lock.unlock()
    }

    func recordDropped(_ count: UInt64 = 1) {
        lock.lock()
        droppedFrames += count
        lock.unlock()
    }

    func snapshot(connectedClients: Int) -> StatsSnapshot {
        let elapsed = max(1e-9, Double(monotonicNs() - startNs) / 1e9)
        lock.lock()
        let captured = capturedFrames
        let delivered = deliveredFrames
        let dropped = droppedFrames
        lock.unlock()
        return StatsSnapshot(
            capturedFrames: captured,
            deliveredFrames: delivered,
            droppedFrames: dropped,
            captureFPS: Double(captured) / elapsed,
            connectedClients: connectedClients
        )
    }
}
