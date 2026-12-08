import Accelerate
import AppKit
import CoreGraphics
import CoreML
import Foundation
import PDFKit
import Vision

// MARK: - Apple Vision OCR

func recognizeText(cgImage: CGImage) -> String {
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.usesLanguageCorrection = true
    request.automaticallyDetectsLanguage = true
    let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
    do {
        try handler.perform([request])
    } catch {
        return ""
    }
    guard let obs = request.results else { return "" }
    return obs.compactMap { $0.topCandidates(1).first?.string }.joined(separator: "\n")
}

func runOCRCommand(path: String) {
    let url = URL(fileURLWithPath: path)
    guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
          let cgImage = CGImageSourceCreateImageAtIndex(src, 0, nil)
    else {
        fputs("failed to load image: \(path)\n", stderr)
        exit(1)
    }
    print(recognizeText(cgImage: cgImage))
}

// MARK: - Dual Visual + Text PDF Extraction (PDFKit + CoreGraphics + Apple Vision OCR)

struct PDFPageResult: Codable {
    let page: Int
    let text: String
    let ocr_text: String
    let image_path: String?
}

func renderPDFPage(_ page: PDFPage, maxDimension: CGFloat = 1400) -> CGImage? {
    let bounds = page.bounds(for: .mediaBox)
    guard bounds.width > 0, bounds.height > 0 else { return nil }
    let scale = min(maxDimension / max(bounds.width, bounds.height), 2.0)
    let w = max(1, Int((bounds.width * scale).rounded()))
    let h = max(1, Int((bounds.height * scale).rounded()))
    let cs = CGColorSpaceCreateDeviceRGB()
    guard let ctx = CGContext(
        data: nil,
        width: w,
        height: h,
        bitsPerComponent: 8,
        bytesPerRow: 0,
        space: cs,
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
    ) else { return nil }

    ctx.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
    ctx.fill(CGRect(x: 0, y: 0, width: w, height: h))
    ctx.scaleBy(x: scale, y: scale)
    ctx.translateBy(x: -bounds.origin.x, y: -bounds.origin.y)
    page.draw(with: .mediaBox, to: ctx)
    return ctx.makeImage()
}

func savePNG(_ cgImage: CGImage, to url: URL) -> Bool {
    guard let dest = CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil) else {
        return false
    }
    CGImageDestinationAddImage(dest, cgImage, nil)
    return CGImageDestinationFinalize(dest)
}

func runPDFExtractCommand(pdfPath: String, outDir: String, maxPages: Int) {
    let pdfURL = URL(fileURLWithPath: pdfPath)
    let outURL = URL(fileURLWithPath: outDir)
    try? FileManager.default.createDirectory(at: outURL, withIntermediateDirectories: true)

    guard let doc = PDFDocument(url: pdfURL) else {
        print("[]")
        return
    }
    let count = min(doc.pageCount, maxPages)
    var results: [PDFPageResult] = []
    for idx in 0..<count {
        guard let page = doc.page(at: idx) else { continue }
        let rawText = page.string?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        var imgPath: String? = nil
        var ocrText = ""
        if let cg = renderPDFPage(page) {
            let pngURL = outURL.appendingPathComponent(String(format: "page_%04d.png", idx + 1))
            if savePNG(cg, to: pngURL) {
                imgPath = pngURL.path
            }
            // Run Apple Vision OCR on scans, sparse pages, or visual-heavy pages.
            if rawText.count < 120 {
                ocrText = recognizeText(cgImage: cg)
            }
        }
        results.append(PDFPageResult(page: idx + 1, text: rawText, ocr_text: ocrText, image_path: imgPath))
    }
    if let data = try? JSONEncoder().encode(results),
       let json = String(data: data, encoding: .utf8)
    {
        print(json)
    } else {
        print("[]")
    }
}

// MARK: - Core ML Apple Neural Engine Embedder (FluidInference/embeddinggemma-2-coreml)

/// Memory-mapped bfloat16 token embedding table (262,144 × 512) multiplied by sqrt(512).
final class TokenTable {
    private let data: Data
    let vocabSize: Int
    let hiddenSize: Int
    let scale: Float

    init(url: URL, vocabSize: Int = 262_144, hiddenSize: Int = 512, scale: Float = 22.627417) throws {
        self.data = try Data(contentsOf: url, options: .mappedIfSafe)
        self.vocabSize = vocabSize
        self.hiddenSize = hiddenSize
        self.scale = scale
    }

    /// Write scaled float16 row for `tokenID` into `dst` (length `hiddenSize`).
    func writeScaledFloat16(tokenID: Int, to dst: UnsafeMutablePointer<UInt16>) {
        let clamped = max(0, min(tokenID, vocabSize - 1))
        let offsetBytes = clamped * hiddenSize * 2
        guard offsetBytes + hiddenSize * 2 <= data.count else { return }
        data.withUnsafeBytes { raw in
            let bf16 = raw.baseAddress!.advanced(by: offsetBytes).assumingMemoryBound(to: UInt16.self)
            for i in 0..<hiddenSize {
                // Convert bfloat16 -> float32 (shift left 16 bits), multiply by sqrt(512), cast to Float16.
                let f32Bits = UInt32(bf16[i]) << 16
                let val = Float(bitPattern: f32Bits) * scale
                dst[i] = Float16(val).bitPattern
            }
        }
    }
}

/// Native Apple Silicon Core ML ANE runner for EmbeddingGemma 2 fixed-shape functions.
final class CoreMLANEEmbedder {
    private let table: TokenTable
    private let buckets: [Int] = [32, 48, 64, 128, 256, 512]
    private var models: [Int: MLModel] = [:]
    private let compiledURL: URL

    init(modelDir: URL) throws {
        let tableURL = modelDir.appendingPathComponent("embeddings.bf16")
        self.table = try TokenTable(url: tableURL)

        let pkgURL = modelDir.appendingPathComponent("EmbeddingGemma2Text.mlpackage")
        let cachedCompiled = modelDir.appendingPathComponent("EmbeddingGemma2Text.mlmodelc")
        if FileManager.default.fileExists(atPath: cachedCompiled.path) {
            self.compiledURL = cachedCompiled
        } else {
            let tmpCompiled = try MLModel.compileModel(at: pkgURL)
            try? FileManager.default.removeItem(at: cachedCompiled)
            try FileManager.default.copyItem(at: tmpCompiled, to: cachedCompiled)
            self.compiledURL = cachedCompiled
        }

        // Pre-warm the most common ANE query/document buckets (32, 64, 128, 256, 512).
        for s in buckets {
            let cfg = MLModelConfiguration()
            cfg.computeUnits = .cpuAndNeuralEngine
            cfg.functionName = "embed_\(s)"
            if let m = try? MLModel(contentsOf: compiledURL, configuration: cfg) {
                models[s] = m
            }
        }
        guard !models.isEmpty else {
            throw NSError(domain: "FathomRuntime", code: 2, userInfo: [
                NSLocalizedDescriptionKey: "No Core ML ANE embed_S functions loaded from \(pkgURL.path)",
            ])
        }
    }

    func embed(tokenIDs: [Int]) throws -> [Float] {
        // Choose smallest fixed-shape bucket S >= len (keeps graph 100% on Apple Neural Engine).
        let clipped = Array(tokenIDs.prefix(512))
        let bucket = buckets.first(where: { $0 >= clipped.count && models[$0] != nil }) ?? 512
        guard let model = models[bucket] else {
            throw NSError(domain: "FathomRuntime", code: 3, userInfo: [
                NSLocalizedDescriptionKey: "Missing ANE bucket embed_\(bucket)",
            ])
        }

        let embedsArray = try MLMultiArray(shape: [1, NSNumber(value: bucket), 512], dataType: .float16)
        let maskArray = try MLMultiArray(shape: [1, NSNumber(value: bucket)], dataType: .float16)
        let embPtr = embedsArray.dataPointer.assumingMemoryBound(to: UInt16.self)
        let maskPtr = maskArray.dataPointer.assumingMemoryBound(to: UInt16.self)
        let zero16 = Float16(0.0).bitPattern
        let one16 = Float16(1.0).bitPattern

        memset(embPtr, 0, bucket * 512 * 2)
        for i in 0..<bucket {
            if i < clipped.count {
                table.writeScaledFloat16(tokenID: clipped[i], to: embPtr.advanced(by: i * 512))
                maskPtr[i] = one16
            } else {
                maskPtr[i] = zero16
            }
        }

        let provider = try MLDictionaryFeatureProvider(dictionary: [
            "inputs_embeds": MLFeatureValue(multiArray: embedsArray),
            "attention_mask": MLFeatureValue(multiArray: maskArray),
        ])
        let out = try model.prediction(from: provider)
        guard let embVal = out.featureValue(for: "embedding")?.multiArrayValue else {
            throw NSError(domain: "FathomRuntime", code: 4, userInfo: [
                NSLocalizedDescriptionKey: "Core ML output missing 'embedding' tensor",
            ])
        }

        let dim = embVal.count
        var vec = [Float](repeating: 0, count: dim)
        if embVal.dataType == .float16 {
            let p = embVal.dataPointer.assumingMemoryBound(to: UInt16.self)
            for i in 0..<dim { vec[i] = Float(Float16(bitPattern: p[i])) }
        } else {
            let p = embVal.dataPointer.assumingMemoryBound(to: Float.self)
            for i in 0..<dim { vec[i] = p[i] }
        }

        // L2-normalize.
        var sumSq: Float = 0
        vDSP_svesq(vec, 1, &sumSq, vDSP_Length(dim))
        let norm = max(sqrt(sumSq), 1e-12)
        var inv = 1.0 / norm
        vDSP_vsmul(vec, 1, &inv, &vec, 1, vDSP_Length(dim))
        return vec
    }
}

struct ANERequest: Codable {
    let op: String
    let token_ids: [[Int]]?
}

struct ANEResponse: Codable {
    let ok: Bool
    let error: String?
    let vectors: [[Float]]?
    let latency_ms: Double?
}

func runCoreMLANEServer(modelDirPath: String) {
    let modelDir = URL(fileURLWithPath: modelDirPath)
    let embedder: CoreMLANEEmbedder
    do {
        embedder = try CoreMLANEEmbedder(modelDir: modelDir)
    } catch {
        fputs("CoreML ANE init error: \(error)\n", stderr)
        exit(1)
    }
    let encoder = JSONEncoder()
    let decoder = JSONDecoder()

    while let line = readLine(strippingNewline: true) {
        if line.trimmingCharacters(in: .whitespaces).isEmpty { continue }
        do {
            let req = try decoder.decode(ANERequest.self, from: Data(line.utf8))
            if req.op == "ping" {
                let resp = ANEResponse(ok: true, error: nil, vectors: nil, latency_ms: 0)
                print(String(data: try encoder.encode(resp), encoding: .utf8)!)
                fflush(stdout)
                continue
            }
            let seqs = req.token_ids ?? []
            let t0 = CFAbsoluteTimeGetCurrent()
            var outVecs: [[Float]] = []
            outVecs.reserveCapacity(seqs.count)
            for ids in seqs {
                outVecs.append(try embedder.embed(tokenIDs: ids))
            }
            let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
            let resp = ANEResponse(ok: true, error: nil, vectors: outVecs, latency_ms: ms)
            print(String(data: try encoder.encode(resp), encoding: .utf8)!)
            fflush(stdout)
        } catch {
            let resp = ANEResponse(ok: false, error: "\(error)", vectors: nil, latency_ms: nil)
            if let data = try? encoder.encode(resp), let s = String(data: data, encoding: .utf8) {
                print(s)
                fflush(stdout)
            }
        }
    }
}

// MARK: - CLI Dispatch

let args = CommandLine.arguments
guard args.count >= 2 else {
    fputs("Usage: fathom-runtime <ocr|pdf-extract|coreml-ane> ...\n", stderr)
    exit(1)
}

switch args[1] {
case "ocr":
    guard args.count >= 3 else { exit(1) }
    runOCRCommand(path: args[2])
case "pdf-extract":
    guard args.count >= 4 else { exit(1) }
    let maxPages = args.count >= 5 ? (Int(args[4]) ?? 60) : 60
    runPDFExtractCommand(pdfPath: args[2], outDir: args[3], maxPages: maxPages)
case "coreml-ane":
    guard args.count >= 3 else {
        fputs("Usage: fathom-runtime coreml-ane <model_dir>\n", stderr)
        exit(1)
    }
    runCoreMLANEServer(modelDirPath: args[2])
default:
    fputs("Unknown subcommand: \(args[1])\n", stderr)
    exit(1)
}
