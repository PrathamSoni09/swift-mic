// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "SwiftMicPrototype",
    platforms: [
        .macOS(.v14)
    ],
    products: [
        .executable(name: "swift-mic-proto", targets: ["SwiftMicPrototype"]),
        .executable(name: "swift-mic-mlx", targets: ["SwiftMicMLX"]),
        .executable(name: "swift-mic-daemon", targets: ["SwiftMicDaemon"])
    ],
    dependencies: [
        .package(path: "Vendor/mlx-swift")
    ],
    targets: [
        .binaryTarget(
            name: "SherpaOnnxMacOS",
            path: "Vendor/sherpa-onnx.xcframework"
        ),
        .binaryTarget(
            name: "OnnxruntimeMacOS",
            path: "Vendor/onnxruntime.xcframework"
        ),
        .target(
            name: "SherpaOnnx",
            dependencies: [
                "SherpaOnnxMacOS",
                "OnnxruntimeMacOS"
            ],
            path: "Sources/SherpaOnnx",
            sources: ["SherpaOnnx.swift"],
            linkerSettings: [
                .linkedLibrary("c++")
            ]
        ),
        .target(
            name: "CRingBuffer",
            path: "Sources/CRingBuffer",
            publicHeadersPath: "include"
        ),
        .target(
            name: "CAudioBridge",
            dependencies: ["CRingBuffer"],
            path: "Sources/CAudioBridge",
            publicHeadersPath: "include",
            linkerSettings: [
                .linkedFramework("AudioToolbox"),
                .linkedFramework("CoreAudio")
            ]
        ),
        .target(
            name: "SwiftMicCore",
            dependencies: ["CRingBuffer", "CAudioBridge"],
            path: "Sources/SwiftMicCore",
            linkerSettings: [
                .linkedFramework("AVFoundation"),
                .linkedFramework("CoreAudio"),
                .linkedFramework("AudioToolbox"),
                .linkedFramework("CoreMedia"),
                .linkedFramework("CoreVideo"),
                .linkedFramework("Accelerate")
            ]
        ),
        .target(
            name: "VoxLockMLX",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift")
            ],
            path: "Sources/VoxLockMLX"
        ),
        .executableTarget(
            name: "SwiftMicPrototype",
            dependencies: [
                "SwiftMicCore",
                "SherpaOnnx"
            ],
            path: "Sources/SwiftMicPrototype"
        ),
        .executableTarget(
            name: "SwiftMicMLX",
            dependencies: [
                "SwiftMicCore",
                "VoxLockMLX",
                .product(name: "MLX", package: "mlx-swift")
            ],
            path: "Sources/SwiftMicMLX"
        ),
        .executableTarget(
            name: "SwiftMicDaemon",
            dependencies: [
                "SwiftMicCore",
                "VoxLockMLX",
                .product(name: "MLX", package: "mlx-swift")
            ],
            path: "Sources/SwiftMicDaemon"
        ),
        .testTarget(
            name: "SwiftMicCoreTests",
            dependencies: ["SwiftMicCore", "CAudioBridge"],
            path: "Tests/SwiftMicCoreTests"
        )
    ]
)
