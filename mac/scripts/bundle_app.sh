#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
APP_DIR="$ROOT/build/Fathom.app"
CONTENTS="$APP_DIR/Contents"
MACOS="$CONTENTS/MacOS"

echo "Building Fathom Rust core engine (release)..."
(cd "$ROOT/engine" && cargo build --release)

echo "Building Fathom macOS SwiftUI app & CoreML ANE runtime (release)..."
(cd "$ROOT/mac" && swift build -c release)

rm -rf "$APP_DIR"
mkdir -p "$MACOS" "$CONTENTS/Resources"

cp "$ROOT/mac/.build/release/FathomApp" "$MACOS/FathomApp"
cp "$ROOT/mac/.build/release/fathom-runtime" "$MACOS/fathom-runtime"
cp "$ROOT/engine/target/release/fathom" "$MACOS/fathom"

cat > "$CONTENTS/Info.plist" << 'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleExecutable</key>
    <string>FathomApp</string>
    <key>CFBundleIdentifier</key>
    <string>org.yujieteo.fathom</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>Fathom</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>0.1.0</string>
    <key>CFBundleVersion</key>
    <string>1</string>
    <key>LSMinimumSystemVersion</key>
    <string>15.0</string>
    <key>LSUIElement</key>
    <true/>
    <key>NSHighResolutionCapable</key>
    <true/>
</dict>
</plist>
EOF

echo "Bundled native macOS app at: $APP_DIR"
