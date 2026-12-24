import Darwin
import Foundation

enum FrameServerError: Error, CustomStringConvertible {
    case socketFailed(String)
    case pathTooLong(Int)
    case bindFailed(String)
    case listenFailed(String)

    var description: String {
        switch self {
        case .socketFailed(let detail): return "socket() failed: \(detail)"
        case .pathTooLong(let length): return "socket path too long (\(length) bytes, max 103)"
        case .bindFailed(let detail): return "bind() failed: \(detail)"
        case .listenFailed(let detail): return "listen() failed: \(detail)"
        }
    }
}

/// One connected consumer. Holds at most one pending frame (latest wins).
final class ClientConnection {
    let fd: Int32
    private let stats: CaptureStats
    private let onClosed: (Int32) -> Void
    private let condition = NSCondition()
    private var pendingFrame: CapturedFrame?
    private var closed = false
    private var writerThread: Thread?

    init(fd: Int32, stats: CaptureStats, onClosed: @escaping (Int32) -> Void) {
        self.fd = fd
        self.stats = stats
        self.onClosed = onClosed
    }

    func start() {
        let thread = Thread(target: self, selector: #selector(writerMain), object: nil)
        thread.name = "client-writer-\(fd)"
        writerThread = thread
        thread.start()
    }

    func enqueue(_ frame: CapturedFrame) {
        condition.lock()
        if closed {
            condition.unlock()
            return
        }
        if pendingFrame != nil {
            // Consumer has not taken the previous frame yet: discard it.
            stats.recordDropped()
        }
        pendingFrame = frame
        condition.signal()
        condition.unlock()
    }

    /// Ask the writer thread to exit and unblock any in-flight send.
    func close() {
        condition.lock()
        if closed {
            condition.unlock()
            return
        }
        closed = true
        pendingFrame = nil
        condition.broadcast()
        condition.unlock()
        _ = Darwin.shutdown(fd, SHUT_RDWR)
    }

    func join(timeout: TimeInterval = 1.0) {
        let deadline = Date().addingTimeInterval(timeout)
        while writerThread?.isFinished == false && Date() < deadline {
            usleep(5_000)
        }
    }

    @objc private func writerMain() {
        writerLoop()
    }

    private func writerLoop() {
        defer {
            _ = Darwin.close(fd)
            onClosed(fd)
        }
        while true {
            condition.lock()
            while pendingFrame == nil && !closed {
                condition.wait()
            }
            if closed {
                condition.unlock()
                return
            }
            let frame = pendingFrame!
            pendingFrame = nil
            condition.unlock()

            if !sendFrame(frame) {
                condition.lock()
                closed = true
                pendingFrame = nil
                condition.unlock()
                return
            }
            stats.recordDelivered()
        }
    }

    private func sendFrame(_ frame: CapturedFrame) -> Bool {
        let header = WireProtocol.encodeHeader(for: frame)
        guard sendAll(header) else { return false }
        guard sendAll(frame.payload) else { return false }
        return true
    }

    private func sendAll(_ data: Data) -> Bool {
        return data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> Bool in
            guard let base = raw.baseAddress else { return true }
            var sent = 0
            let total = raw.count
            while sent < total {
                let result = Darwin.send(fd, base.advanced(by: sent), total - sent, 0)
                if result < 0 {
                    if errno == EINTR { continue }
                    return false
                }
                if result == 0 { return false }
                sent += result
            }
            return true
        }
    }
}

/// Unix-domain socket server that pushes latest frames to connected clients.
final class FrameServer {
    let socketPath: String
    let stats: CaptureStats
    private let lock = NSLock()
    private var listenFD: Int32 = -1
    private var running = false
    private var clients: [Int32: ClientConnection] = [:]
    private var acceptThread: Thread?

    init(socketPath: String, stats: CaptureStats) {
        self.socketPath = socketPath
        self.stats = stats
    }

    var connectedClients: Int {
        lock.lock()
        defer { lock.unlock() }
        return clients.count
    }

    func start() throws {
        unlink(socketPath)

        let fd = Darwin.socket(AF_UNIX, SOCK_STREAM, 0)
        guard fd >= 0 else {
            throw FrameServerError.socketFailed(String(cString: strerror(errno)))
        }

        var address = sockaddr_un()
        address.sun_family = sa_family_t(AF_UNIX)
        let pathBytes = Array(socketPath.utf8)
        let maxPathLength = MemoryLayout.size(ofValue: address.sun_path) - 1
        guard pathBytes.count <= maxPathLength else {
            _ = Darwin.close(fd)
            throw FrameServerError.pathTooLong(pathBytes.count)
        }
        withUnsafeMutablePointer(to: &address.sun_path) { pointer in
            pointer.withMemoryRebound(to: CChar.self, capacity: maxPathLength + 1) { destination in
                for (index, byte) in pathBytes.enumerated() {
                    destination[index] = CChar(bitPattern: byte)
                }
                destination[pathBytes.count] = 0
            }
        }

        let bindResult = withUnsafePointer(to: &address) { pointer -> Int32 in
            pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) { sockaddrPointer in
                Darwin.bind(fd, sockaddrPointer, socklen_t(MemoryLayout<sockaddr_un>.size))
            }
        }
        guard bindResult == 0 else {
            let detail = String(cString: strerror(errno))
            _ = Darwin.close(fd)
            throw FrameServerError.bindFailed(detail)
        }

        guard Darwin.listen(fd, 8) == 0 else {
            let detail = String(cString: strerror(errno))
            _ = Darwin.close(fd)
            unlink(socketPath)
            throw FrameServerError.listenFailed(detail)
        }

        lock.lock()
        listenFD = fd
        running = true
        let thread = Thread(target: self, selector: #selector(acceptMain), object: nil)
        thread.name = "frame-server-accept"
        acceptThread = thread
        lock.unlock()
        thread.start()
    }

    func stop() {
        lock.lock()
        if !running {
            lock.unlock()
            return
        }
        running = false
        let fd = listenFD
        listenFD = -1
        let activeClients = Array(clients.values)
        clients.removeAll()
        let thread = acceptThread
        acceptThread = nil
        lock.unlock()

        if fd >= 0 {
            _ = Darwin.shutdown(fd, SHUT_RDWR)
            _ = Darwin.close(fd)
        }
        for client in activeClients {
            client.close()
        }
        for client in activeClients {
            client.join(timeout: 1.0)
        }
        let deadline = Date().addingTimeInterval(1.0)
        while thread?.isFinished == false && Date() < deadline {
            usleep(5_000)
        }
        unlink(socketPath)
    }

    /// Publish a newly captured frame; overwrites any unconsumed pending frame.
    func publish(_ frame: CapturedFrame) {
        stats.recordCaptured()
        lock.lock()
        let activeClients = Array(clients.values)
        lock.unlock()
        if activeClients.isEmpty {
            stats.recordDropped()
            return
        }
        for client in activeClients {
            client.enqueue(frame)
        }
    }

    @objc private func acceptMain() {
        acceptLoop()
    }

    private func acceptLoop() {
        while true {
            lock.lock()
            let fd = listenFD
            let isRunning = running
            lock.unlock()
            if !isRunning || fd < 0 { break }

            var descriptor = pollfd(fd: fd, events: Int16(POLLIN), revents: 0)
            let pollResult = poll(&descriptor, 1, 200)
            if pollResult < 0 {
                if errno == EINTR { continue }
                break
            }
            if pollResult == 0 { continue }
            if (descriptor.revents & Int16(POLLIN)) == 0 {
                if (descriptor.revents & Int16(POLLERR | POLLHUP | POLLNVAL)) != 0 {
                    break
                }
                continue
            }

            let clientFD = Darwin.accept(fd, nil, nil)
            if clientFD < 0 {
                if errno == EINTR { continue }
                lock.lock()
                let stillRunning = running
                lock.unlock()
                if !stillRunning { break }
                continue
            }
            configureClientSocket(clientFD)

            lock.lock()
            if !running {
                lock.unlock()
                _ = Darwin.close(clientFD)
                break
            }
            let client = ClientConnection(fd: clientFD, stats: stats) { [weak self] closedFD in
                self?.removeClient(fd: closedFD)
            }
            clients[clientFD] = client
            let count = clients.count
            lock.unlock()

            client.start()
            Logger.info("client connected fd=\(clientFD) clients=\(count)")
        }
    }

    private func configureClientSocket(_ fd: Int32) {
        var one: Int32 = 1
        _ = Darwin.setsockopt(
            fd, SOL_SOCKET, SO_NOSIGPIPE, &one, socklen_t(MemoryLayout<Int32>.size)
        )
        var timeout = timeval(tv_sec: 1, tv_usec: 0)
        _ = Darwin.setsockopt(
            fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, socklen_t(MemoryLayout<timeval>.size)
        )
    }

    private func removeClient(fd: Int32) {
        lock.lock()
        clients.removeValue(forKey: fd)
        let count = clients.count
        lock.unlock()
        Logger.info("client disconnected fd=\(fd) clients=\(count)")
    }
}
