import AppKit
import Carbon
import Foundation
import QuickLookUI
import SwiftUI

// MARK: - Models matching Fathom Rust Daemon JSON

struct ScoreBreakdown: Codable, Hashable {
    let dense_cosine: Double?
    let dense_ref_z: Double?
    let dense_prob: Double
    let bm25f_raw: Double
    let bm25f_prob: Double
    let symbol_def_boost: Double
    let reranker_prob: Double?
    let fused_prob: Double
}

struct SearchResultItem: Codable, Identifiable, Hashable {
    let file_id: Int64
    let segment_id: Int64
    let path: String
    let file_kind: String
    let modality: String
    let segment_kind: String
    let loc: Double?
    let loc_end: Double?
    let focus_line: Int?
    let title: String
    let excerpt: String
    let score: Double
    let breakdown: ScoreBreakdown
    let mtime: Double
    let size: Int64

    var id: Int64 { segment_id }

    var fileName: String {
        URL(fileURLWithPath: path).lastPathComponent
    }

    var locationLabel: String {
        if let line = focus_line { return "L\(line)" }
        guard let loc else { return "" }
        switch file_kind {
        case "pdf": return "p.\(Int(loc))"
        case "video", "audio":
            let total = Int(loc)
            return String(format: "%d:%02d", total / 60, total % 60)
        case "code": return "L\(Int(loc))"
        default: return ""
        }
    }
}

struct SearchResponsePayload: Codable {
    let query: String
    let abstained: Bool
    let top_confidence: Double
    let abstention_threshold: Double
    let latency_ms: Double
    let hits: [SearchResultItem]
}

struct DaemonEnvelope<T: Codable>: Codable {
    let ok: Bool
    let data: T?
    let error: String?
}

struct StatusPayload: Codable {
    let files_total: Int64
    let files_done: Int64
    let segments_active: Int64
    let symbols_total: Int64
    let model_fingerprint: String
    let resident_mmap_bytes: Int64
}

// MARK: - Unix Domain Socket Client

final class FathomSocketClient: @unchecked Sendable {
    let socketPath: String

    init(socketPath: String? = nil) {
        if let p = socketPath {
            self.socketPath = p
        } else {
            let home = FileManager.default.homeDirectoryForCurrentUser.path
            self.socketPath = "\(home)/Library/Application Support/Fathom/fathom.sock"
        }
    }

    private func sendRaw(_ json: String) throws -> Data {
        let fd = Darwin.socket(AF_UNIX, SOCK_STREAM, 0)
        guard fd >= 0 else {
            throw NSError(domain: "FathomSocket", code: 1, userInfo: [NSLocalizedDescriptionKey: "socket() failed"])
        }
        defer { Darwin.close(fd) }

        var addr = sockaddr_un()
        addr.sun_family = sa_family_t(AF_UNIX)
        let bytes = Array(socketPath.utf8)
        guard bytes.count < MemoryLayout.size(ofValue: addr.sun_path) else {
            throw NSError(domain: "FathomSocket", code: 2, userInfo: [NSLocalizedDescriptionKey: "socket path too long"])
        }
        withUnsafeMutablePointer(to: &addr.sun_path) { ptr in
            ptr.withMemoryRebound(to: CChar.self, capacity: bytes.count + 1) { dst in
                for i in 0..<bytes.count { dst[i] = CChar(bitPattern: bytes[i]) }
                dst[bytes.count] = 0
            }
        }
        let addrLen = socklen_t(MemoryLayout<sockaddr_un>.size)
        let rc = withUnsafePointer(to: &addr) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sa in
                Darwin.connect(fd, sa, addrLen)
            }
        }
        guard rc == 0 else {
            throw NSError(domain: "FathomSocket", code: 3, userInfo: [
                NSLocalizedDescriptionKey: "Fathom daemon not running at \(socketPath). Run `fathom serve` or click Start Daemon.",
            ])
        }

        let payload = (json + "\n").data(using: .utf8)!
        _ = payload.withUnsafeBytes { Darwin.write(fd, $0.baseAddress!, payload.count) }

        var out = Data()
        var buf = [UInt8](repeating: 0, count: 8192)
        while true {
            let n = Darwin.read(fd, &buf, buf.count)
            if n <= 0 { break }
            out.append(buf, count: n)
            if out.contains(0x0A) { break }
        }
        return out
    }

    func search(query: String, kind: String?, limit: Int = 20) throws -> SearchResponsePayload {
        var req: [String: Any] = ["op": "search", "query": query, "limit": limit]
        if let kind, kind != "all" { req["kinds"] = [kind] }
        let data = try JSONSerialization.data(withJSONObject: req)
        let raw = try sendRaw(String(data: data, encoding: .utf8)!)
        let env = try JSONDecoder().decode(DaemonEnvelope<SearchResponsePayload>.self, from: raw)
        guard env.ok, let payload = env.data else {
            throw NSError(domain: "FathomSocket", code: 4, userInfo: [
                NSLocalizedDescriptionKey: env.error ?? "Search failed",
            ])
        }
        return payload
    }

    func status() throws -> StatusPayload {
        let raw = try sendRaw(#"{"op":"status"}"#)
        let env = try JSONDecoder().decode(DaemonEnvelope<StatusPayload>.self, from: raw)
        guard env.ok, let payload = env.data else {
            throw NSError(domain: "FathomSocket", code: 5, userInfo: [
                NSLocalizedDescriptionKey: env.error ?? "Status failed",
            ])
        }
        return payload
    }

    func indexFolder(_ path: String) throws {
        let req: [String: Any] = ["op": "index_folder", "path": path]
        let data = try JSONSerialization.data(withJSONObject: req)
        _ = try sendRaw(String(data: data, encoding: .utf8)!)
    }
}

// MARK: - Deep-Link Opener (PDF page, Video/Audio timestamp, Code editor line)

enum DeepLinkOpener {
    static func open(_ hit: SearchResultItem) {
        let url = URL(fileURLWithPath: hit.path)
        switch hit.file_kind {
        case "code":
            let line = hit.focus_line ?? Int(hit.loc ?? 1)
            for (tool, args) in [
                ("/usr/local/bin/zed", ["\(hit.path):\(line)"]),
                ("/opt/homebrew/bin/zed", ["\(hit.path):\(line)"]),
                ("/usr/local/bin/code", ["-g", "\(hit.path):\(line)"]),
                ("/usr/local/bin/cursor", ["-g", "\(hit.path):\(line)"]),
            ] {
                if FileManager.default.isExecutableFile(atPath: tool) {
                    let p = Process()
                    p.executableURL = URL(fileURLWithPath: tool)
                    p.arguments = args
                    try? p.run()
                    return
                }
            }
            NSWorkspace.shared.open(url)
        case "video", "audio":
            let sec = hit.loc ?? 0
            if FileManager.default.isExecutableFile(atPath: "/opt/homebrew/bin/mpv") {
                let p = Process()
                p.executableURL = URL(fileURLWithPath: "/opt/homebrew/bin/mpv")
                p.arguments = ["--start=\(sec)", hit.path]
                try? p.run()
                return
            }
            // Seek QuickTime Player to the matched timestamp via AppleScript.
            let escaped = hit.path.replacingOccurrences(of: "\"", with: "\\\"")
            let script = """
            tell application "QuickTime Player"
                activate
                set doc to open POSIX file "\(escaped)"
                set current time of doc to \(sec)
                play doc
            end tell
            """
            if let asObj = NSAppleScript(source: script) {
                var err: NSDictionary?
                asObj.executeAndReturnError(&err)
                if err == nil { return }
            }
            NSWorkspace.shared.open(url)
        case "pdf":
            NSWorkspace.shared.open(url)
        default:
            NSWorkspace.shared.open(url)
        }
    }

    static func revealInFinder(_ hit: SearchResultItem) {
        NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: hit.path)])
    }
}

// MARK: - ViewModel & SwiftUI Search Panel

@MainActor
final class SearchViewModel: ObservableObject {
    @Published var query: String = ""
    @Published var selectedKind: String = "all"
    @Published var results: [SearchResultItem] = []
    @Published var selectedIndex: Int = 0
    @Published var showInspector: Bool = false
    @Published var abstained: Bool = false
    @Published var topConfidence: Double = 0
    @Published var latencyMs: Double = 0
    @Published var errorMessage: String? = nil
    @Published var statusText: String = "Daemon offline"

    private let client = FathomSocketClient()
    private var debounceTask: Task<Void, Never>?

    let kindTabs: [(String, String)] = [
        ("all", "All"),
        ("pdf", "PDF"),
        ("image", "Image"),
        ("screenshot", "Shot"),
        ("video", "Video"),
        ("audio", "Audio"),
        ("code", "Code"),
        ("document", "Doc"),
    ]

    func scheduleSearch() {
        debounceTask?.cancel()
        let q = query.trimmingCharacters(in: .whitespacesAndNewlines)
        if q.isEmpty {
            results = []
            abstained = false
            errorMessage = nil
            return
        }
        let kind = selectedKind
        let client = self.client
        debounceTask = Task {
            try? await Task.sleep(nanoseconds: 75_000_000)
            guard !Task.isCancelled else { return }
            let outcome: Result<SearchResponsePayload, Error> = await Task.detached {
                Result { try client.search(query: q, kind: kind, limit: 20) }
            }.value
            guard !Task.isCancelled else { return }
            switch outcome {
            case .success(let resp):
                self.results = resp.hits
                self.selectedIndex = 0
                self.abstained = resp.abstained
                self.topConfidence = resp.top_confidence
                self.latencyMs = resp.latency_ms
                self.errorMessage = nil
            case .failure(let err):
                self.errorMessage = err.localizedDescription
            }
        }
    }

    func refreshStatus() {
        let client = self.client
        Task.detached {
            if let st = try? client.status() {
                let mb = Double(st.resident_mmap_bytes) / (1024.0 * 1024.0)
                let summary = "\(st.files_done) files · \(st.segments_active) segs · \(String(format: "%.1f", mb)) MB mmap"
                await MainActor.run { self.statusText = summary }
            }
        }
    }

    func indexFolder(_ path: String) {
        let client = self.client
        Task.detached {
            try? client.indexFolder(path)
            await MainActor.run { self.refreshStatus() }
        }
    }

    var selectedHit: SearchResultItem? {
        guard results.indices.contains(selectedIndex) else { return nil }
        return results[selectedIndex]
    }
}

struct SearchPanelView: View {
    @ObservedObject var vm: SearchViewModel
    var onDismiss: () -> Void
    var onQuickLook: (URL) -> Void

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 10) {
                Image(systemName: "magnifyingglass")
                    .font(.system(size: 18, weight: .medium))
                    .foregroundColor(.secondary)
                TextField("Search photos, PDFs, audio, videos, code…", text: $vm.query)
                    .textFieldStyle(.plain)
                    .font(.system(size: 18))
                    .onChange(of: vm.query) { _, _ in vm.scheduleSearch() }
                    .onSubmit {
                        if let hit = vm.selectedHit {
                            DeepLinkOpener.open(hit)
                            onDismiss()
                        }
                    }
                if vm.latencyMs > 0 {
                    Text(String(format: "%.1f ms", vm.latencyMs))
                        .font(.caption.monospacedDigit())
                        .foregroundColor(.secondary)
                }
                Button(action: { vm.showInspector.toggle() }) {
                    Image(systemName: vm.showInspector ? "chart.bar.fill" : "chart.bar")
                        .help("Toggle Score Decomposition Inspector (⌘I)")
                }
                .buttonStyle(.borderless)
                .keyboardShortcut("i", modifiers: .command)
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 12)

            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 6) {
                    ForEach(vm.kindTabs, id: \.0) { (key, label) in
                        Button(label) {
                            vm.selectedKind = key
                            vm.scheduleSearch()
                        }
                        .buttonStyle(.plain)
                        .font(.caption.weight(vm.selectedKind == key ? .semibold : .regular))
                        .padding(.horizontal, 10)
                        .padding(.vertical, 4)
                        .background(vm.selectedKind == key ? Color.accentColor.opacity(0.2) : Color.secondary.opacity(0.1))
                        .clipShape(Capsule())
                    }
                }
                .padding(.horizontal, 16)
                .padding(.bottom, 8)
            }

            Divider()

            if let err = vm.errorMessage {
                Text(err)
                    .font(.callout)
                    .foregroundColor(.orange)
                    .padding(20)
            } else if vm.abstained && !vm.query.isEmpty {
                VStack(spacing: 6) {
                    Text("No confident match")
                        .font(.headline)
                    Text(String(format: "Calibrated confidence %.0f%% is below abstention floor", vm.topConfidence * 100))
                        .font(.caption)
                        .foregroundColor(.secondary)
                }
                .padding(28)
            } else {
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 2) {
                        ForEach(Array(vm.results.enumerated()), id: \.element.id) { idx, hit in
                            ResultRow(hit: hit, isSelected: idx == vm.selectedIndex, showInspector: vm.showInspector)
                                .onTapGesture(count: 2) {
                                    DeepLinkOpener.open(hit)
                                    onDismiss()
                                }
                                .onTapGesture {
                                    vm.selectedIndex = idx
                                }
                        }
                    }
                    .padding(6)
                }
                .frame(maxHeight: 380)
            }

            Divider()
            HStack {
                Text(vm.statusText).font(.caption2).foregroundColor(.secondary)
                Spacer()
                Text("↩ Open · Space Quick Look · ⌘I Inspector · Esc Close")
                    .font(.caption2)
                    .foregroundColor(.secondary)
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 6)
        }
        .frame(width: 680)
        .background(.ultraThinMaterial)
        .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
        .onKeyPress(.downArrow) {
            if !vm.results.isEmpty { vm.selectedIndex = min(vm.selectedIndex + 1, vm.results.count - 1) }
            return .handled
        }
        .onKeyPress(.upArrow) {
            if !vm.results.isEmpty { vm.selectedIndex = max(vm.selectedIndex - 1, 0) }
            return .handled
        }
        .onKeyPress(.escape) {
            onDismiss()
            return .handled
        }
        .onKeyPress(.space) {
            if let hit = vm.selectedHit {
                onQuickLook(URL(fileURLWithPath: hit.path))
                return .handled
            }
            return .ignored
        }
    }
}

struct ResultRow: View {
    let hit: SearchResultItem
    let isSelected: Bool
    let showInspector: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(hit.file_kind.uppercased())
                    .font(.system(size: 10, weight: .semibold, design: .monospaced))
                    .padding(.horizontal, 5)
                    .padding(.vertical, 2)
                    .background(Color.accentColor.opacity(0.16))
                    .cornerRadius(4)
                Text(hit.fileName).font(.body.weight(.medium)).lineLimit(1)
                if !hit.locationLabel.isEmpty {
                    Text(hit.locationLabel)
                        .font(.caption.monospaced())
                        .foregroundColor(.accentColor)
                }
                Spacer()
                Text(String(format: "%.0f%%", hit.score * 100))
                    .font(.caption.monospacedDigit())
                    .foregroundColor(.secondary)
            }
            if !hit.excerpt.isEmpty {
                Text(hit.excerpt)
                    .font(.caption)
                    .foregroundColor(.secondary)
                    .lineLimit(2)
            }
            if showInspector {
                HStack(spacing: 10) {
                    Text(String(format: "dense_p=%.2f", hit.breakdown.dense_prob))
                    if let cos = hit.breakdown.dense_cosine {
                        Text(String(format: "cos=%.3f", cos))
                    }
                    if let z = hit.breakdown.dense_ref_z {
                        Text(String(format: "z_ref=%.2f", z))
                    }
                    Text(String(format: "bm25f=%.2f (p=%.2f)", hit.breakdown.bm25f_raw, hit.breakdown.bm25f_prob))
                    if hit.breakdown.symbol_def_boost > 0 {
                        Text("AST_DEF+")
                            .foregroundColor(.green)
                    }
                }
                .font(.system(size: 10, design: .monospaced))
                .foregroundColor(.secondary)
            }
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 8)
        .background(isSelected ? Color.accentColor.opacity(0.18) : Color.clear)
        .cornerRadius(8)
    }
}

// MARK: - AppDelegate (Menu Bar + Global ⇧⌘Space Hotkey + Floating NSPanel + Quick Look)

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate, QLPreviewPanelDataSource {
    private var statusItem: NSStatusItem!
    private var panel: NSPanel!
    private let vm = SearchViewModel()
    private var hotKeyRef: EventHotKeyRef?
    private var quickLookURL: URL?

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.accessory)
        setupMenuBar()
        setupPanel()
        registerGlobalHotKey()
        vm.refreshStatus()
    }

    private func setupMenuBar() {
        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        statusItem.button?.image = NSImage(systemSymbolName: "sparkle.magnifyingglass", accessibilityDescription: "Fathom")
        let menu = NSMenu()
        menu.addItem(NSMenuItem(title: "Open Search (⇧⌘Space)", action: #selector(togglePanel), keyEquivalent: ""))
        menu.addItem(NSMenuItem(title: "Index Folder…", action: #selector(pickFolder), keyEquivalent: "i"))
        menu.addItem(NSMenuItem.separator())
        menu.addItem(NSMenuItem(title: "Quit Fathom", action: #selector(quitApp), keyEquivalent: "q"))
        statusItem.menu = menu
    }

    private func setupPanel() {
        let hosting = NSHostingView(rootView: SearchPanelView(
            vm: vm,
            onDismiss: { [weak self] in self?.panel.orderOut(nil) },
            onQuickLook: { [weak self] url in self?.preview(url) }
        ))
        panel = NSPanel(
            contentRect: NSRect(x: 0, y: 0, width: 680, height: 480),
            styleMask: [.nonactivatingPanel, .titled, .fullSizeContentView],
            backing: .buffered,
            defer: false
        )
        panel.titleVisibility = .hidden
        panel.titlebarAppearsTransparent = true
        panel.isFloatingPanel = true
        panel.level = .floating
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.contentView = hosting
        panel.center()
    }

    private func registerGlobalHotKey() {
        // ⇧⌘Space (keyCode 49 = Space, cmdKey | shiftKey)
        let hotKeyID = EventHotKeyID(signature: OSType(0x4654_484D), id: 1)
        var eventType = EventTypeSpec(eventClass: OSType(kEventClassKeyboard), eventKind: UInt32(kEventHotKeyPressed))
        let selfPtr = Unmanaged.passUnretained(self).toOpaque()
        InstallEventHandler(
            GetApplicationEventTarget(),
            { _, _, userData in
                guard let userData else { return noErr }
                let delegate = Unmanaged<AppDelegate>.fromOpaque(userData).takeUnretainedValue()
                Task { @MainActor in delegate.togglePanel() }
                return noErr
            },
            1,
            &eventType,
            selfPtr,
            nil
        )
        RegisterEventHotKey(49, UInt32(cmdKey | shiftKey), hotKeyID, GetApplicationEventTarget(), 0, &hotKeyRef)
    }

    @objc func togglePanel() {
        if panel.isVisible {
            panel.orderOut(nil)
        } else {
            vm.refreshStatus()
            panel.center()
            NSApp.activate(ignoringOtherApps: true)
            panel.makeKeyAndOrderFront(nil)
        }
    }

    @objc func pickFolder() {
        let openPanel = NSOpenPanel()
        openPanel.canChooseDirectories = true
        openPanel.canChooseFiles = false
        openPanel.allowsMultipleSelection = false
        NSApp.activate(ignoringOtherApps: true)
        if openPanel.runModal() == .OK, let url = openPanel.url {
            vm.indexFolder(url.path)
        }
    }

    private func preview(_ url: URL) {
        quickLookURL = url
        if let ql = QLPreviewPanel.shared() {
            ql.dataSource = self
            ql.reloadData()
            ql.makeKeyAndOrderFront(nil)
        }
    }

    nonisolated func numberOfPreviewItems(in panel: QLPreviewPanel!) -> Int { 1 }
    nonisolated func previewPanel(_ panel: QLPreviewPanel!, previewItemAt index: Int) -> (any QLPreviewItem)! {
        MainActor.assumeIsolated { (quickLookURL ?? URL(fileURLWithPath: "/")) as NSURL }
    }

    @objc func quitApp() { NSApp.terminate(nil) }
}

let app = NSApplication.shared
let delegate = AppDelegate()
app.delegate = delegate
app.run()
