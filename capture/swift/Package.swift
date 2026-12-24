// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "CaptureDaemon",
    platforms: [
        .macOS(.v13),
    ],
    targets: [
        .executableTarget(
            name: "CaptureDaemon",
            path: "Sources/CaptureDaemon"
        ),
    ]
)
