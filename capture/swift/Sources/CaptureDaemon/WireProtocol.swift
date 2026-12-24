import Foundation

/// Monotonic host clock matching Python's `time.monotonic_ns()` on macOS.
func monotonicNs() -> UInt64 {
    return DispatchTime.now().uptimeNanoseconds
}

enum PixelFormatCode: UInt8 {
    case bgra = 1
}

struct CapturedFrame {
    let sequence: UInt64
    let timestampNs: UInt64
    let width: UInt32
    let height: UInt32
    let pixelFormat: UInt8
    let payload: Data
}

/// Binary wire protocol; see capture/protocol/README.md.
enum WireProtocol {
    static let magic: [UInt8] = [0x43, 0x41, 0x50, 0x46] // "CAPF"
    static let version: UInt8 = 1
    static let headerSize: Int = 40

    static func encodeHeader(for frame: CapturedFrame) -> Data {
        var data = Data(capacity: headerSize)
        data.append(contentsOf: magic)
        data.append(version)
        data.append(frame.pixelFormat)
        appendUInt16(&data, UInt16(headerSize))
        appendUInt64(&data, frame.sequence)
        appendUInt64(&data, frame.timestampNs)
        appendUInt32(&data, frame.width)
        appendUInt32(&data, frame.height)
        appendUInt32(&data, UInt32(frame.payload.count))
        appendUInt32(&data, 0) // flags
        return data
    }

    private static func appendUInt16(_ data: inout Data, _ value: UInt16) {
        data.append(UInt8(value & 0xff))
        data.append(UInt8((value >> 8) & 0xff))
    }

    private static func appendUInt32(_ data: inout Data, _ value: UInt32) {
        data.append(UInt8(value & 0xff))
        data.append(UInt8((value >> 8) & 0xff))
        data.append(UInt8((value >> 16) & 0xff))
        data.append(UInt8((value >> 24) & 0xff))
    }

    private static func appendUInt64(_ data: inout Data, _ value: UInt64) {
        for shift in stride(from: 0, to: 64, by: 8) {
            data.append(UInt8((value >> UInt64(shift)) & 0xff))
        }
    }
}

final class Logger {
    private static let lock = NSLock()

    static func info(_ message: String) {
        write(level: "INFO", message: message)
    }

    static func error(_ message: String) {
        write(level: "ERROR", message: message)
    }

    private static func write(level: String, message: String) {
        lock.lock()
        defer { lock.unlock() }
        let timestamp = String(format: "%.3f", Date().timeIntervalSince1970)
        let line = "[\(timestamp)] \(level) \(message)\n"
        if let data = line.data(using: .utf8) {
            FileHandle.standardError.write(data)
        }
    }
}
