// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "FathomMac",
    platforms: [.macOS(.v15)],
    products: [
        .executable(name: "fathom-runtime", targets: ["FathomRuntime"]),
        .executable(name: "FathomApp", targets: ["FathomApp"]),
    ],
    targets: [
        .executableTarget(
            name: "FathomRuntime",
            path: "Sources/FathomRuntime",
            linkerSettings: [
                .linkedFramework("CoreML"),
                .linkedFramework("Vision"),
                .linkedFramework("PDFKit"),
                .linkedFramework("AppKit"),
                .linkedFramework("CoreGraphics"),
                .linkedFramework("Accelerate"),
            ]
        ),
        .executableTarget(
            name: "FathomApp",
            path: "Sources/FathomApp",
            linkerSettings: [
                .linkedFramework("SwiftUI"),
                .linkedFramework("AppKit"),
                .linkedFramework("Carbon"),
                .linkedFramework("QuickLookUI"),
            ]
        ),
    ]
)
