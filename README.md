# Fathom

**Deep Apple Silicon on-device multimodal search — built from first principles.**

Fathom is a macOS-only, Apple Silicon retrieval engine and native SwiftUI launcher inspired by [DigUp](https://github.com/ARahim3/DigUp), designed to go **deeper, not bigger**: instead of cross-platform desktop shells and format sprawl, every component focuses on retrieval calibration, bounded-memory Matryoshka storage, Apple Neural Engine / MLX inference, structure-aware segmentation, crash safety, and falsifiable third-party evaluation.

---

## Key Highlights (Measured on Apple M5)

Full auto-generated tables, statistical significance tests (`ranx`), and raw JSON outputs live in [`EVAL_REPORT.md`](EVAL_REPORT.md).

- **5×–11× faster queries on Apple Neural Engine:** Native Swift Core ML (`FluidInference/embeddinggemma-2-coreml`) runs `EmbeddingGemma 2` at **5.2 ms p50 / 5.8 ms p95** and **26.3 docs/s** (vs. `llama.cpp` Metal's **26.3 ms p50 / 65.2 ms p95** and **14.9 docs/s**) with **0.99972 cosine** and **+0.0003 ΔnDCG@10** against the upstream `google/embeddinggemma-2` bf16 PyTorch oracle.
- **10.1× smaller vector RAM at 1,000,000 segments:** Two-stage **FWHT-rotated Matryoshka-256 4-bit SQ4 (136 B/vec mmap) → on-disk 768d fp16 `pread` rescore** uses **145 MB resident mmap** (**248 MB total RSS**, vs. **1,465 MB** for a brute-force fp16 matrix), hits **48.9 ms p99** (vs. **143.8 ms** exact), and achieves **0.0000 ΔnDCG@10** on BEIR SciFact and **1.000 Recall@10 vs. exact** up to 1M segments.
- **8.9× better cross-modal calibration & 0.0000 skew drift:** Reference-background empirical CDF + Platt calibration cuts cross-modal ECE from **0.0954 → 0.0107** and maintains **0.0000 ΔnDCG@10** when injecting **100,000** single-modality distractors (where DigUp’s live-corpus z-score suffers a **−0.2162 nDCG@10** collapse and **4.05σ** cross-modal shift).
- **+7.2 to +14.2 nDCG@10 on visual PDFs (ViDoRe DocVQA, p < 0.002):** Dual rendered-page visual + Apple Vision OCR + BM25F improves `EmbeddingGemma 2` from **0.5671 → 0.6390** (`R@1`: **0.40 → 0.52**); swapping to the pluggable December 2026 `UCSC-VLAA/OpenEmbed-0.8B` backend reaches **0.7086 nDCG@10** (`R@1`: **0.58**).
- **Multi-moment video localization:** FFmpeg shot-boundary detection + 1D temporal NMS lifts `R@1 @ IoU ≥ 0.7` from **0.00 → 1.00** and `Multi-Moment Recall@3` from **0.50 → 1.00** on multi-scene clips.
- **Crash-safe & filesystem-chaos verified:** Mid-index `SIGKILL` (`kill -9`) recovery, uncommitted vector watermark truncation, automatic Tantivy parity rebuilds, symlink-cycle guards, NFD/NFC + CJK/Arabic/Bengali paths, `.icloud` dataless skips, and zero-reembed inode renames all verified in `cargo test --release`.

---

## Architecture

```
macOS SwiftUI App (Fathom.app)
  ├─ Menu bar status item, global ⇧⌘Space floating panel, Quick Look (Space)
  ├─ Score decomposition inspector (⌘I: dense_cos, z_ref, BM25F, AST symbol boost)
  └─ Deep-link open (PDF page, video/audio timestamp, Zed/VS Code/Cursor line)
          │  Unix domain socket (fathom.sock)
          ▼
Rust Core Engine (`engine/`, `fathom` CLI & daemon)
  ├─ Storage: SQLite WAL (synchronous=FULL) + BLAKE3 + (dev, ino, mtime) + vector_watermark
  ├─ Vectors: FWHT-rotated MRL-256 SQ4 mmap (136 B/vec) -> disk fp16 pread rescore
  ├─ Lexical: Tantivy BM25F (filename/symbols/path/body/OCR) + Unicode/CJK-bigram tokenizer
  ├─ Ranking: Reference-background skew-invariant z-fusion + Platt calibration + temporal NMS
  ├─ Extractors: Tree-sitter AST (Rust/Py/TS/JS/Go/C), Dual PDF (PDFKit+Vision OCR),
  │              Silero VAD audio windows, FFmpeg shot-boundary video
  └─ Watcher: macOS FSEvents incremental subtree updates (zero full-folder rescans)
          │  Versioned JSON-RPC over stdio
          ▼
Pluggable Apple Silicon Inference Runtimes (`mac/Sources/FathomRuntime`, `runtime/`)
  ├─ Core ML Apple Neural Engine (`fathom-runtime coreml-ane` + `coreml_worker.py`)
  ├─ MLX GPU (`runtime/mlx_worker.py`: EmbeddingGemma 2 bf16/8-bit/4-bit, OpenEmbed, Clipstral, Qwen3-VL-Reranker)
  ├─ PyTorch bf16 Oracle (`runtime/oracle_worker.py`: upstream `google/embeddinggemma-2`)
  └─ llama.cpp Metal (`runtime/llamacpp_worker.py`: `ggml-org/embeddinggemma-2-GGUF`)
```

---

## Quickstart on macOS (Apple Silicon)

### Prerequisites
- Apple Silicon Mac (macOS 15+), Xcode / Swift 6+, Rust toolchain, `ffmpeg`, and [`uv`](https://docs.astral.sh/uv/) (for optional Python MLX/VAD/eval workers).

### 1. Build the Mac `.app` and CLI

```bash
make app
```

This builds `engine/target/release/fathom`, `mac/.build/release/fathom-runtime`, and bundles **`build/Fathom.app`** (drag to `/Applications` or run `open build/Fathom.app`).

### 2. Index & Search from the CLI or Daemon

```bash
# Start the local daemon for Fathom.app (⇧⌘Space) using Core ML Apple Neural Engine:
./engine/target/release/fathom --backend coreml-ane serve --watch ~/Documents ~/Projects

# Or index and search directly from the terminal:
./engine/target/release/fathom --backend mlx-gemma-8bit index ~/Documents
./engine/target/release/fathom --backend mlx-gemma-8bit search "retry with exponential backoff"
./engine/target/release/fathom --backend mlx-gemma-8bit search "where they talk about sleep" --kind audio
```

Available `--backend` profiles:
- `coreml-ane` — Native Swift Core ML Apple Neural Engine (`FluidInference/embeddinggemma-2-coreml`)
- `mlx-gemma-8bit` / `mlx-gemma-bf16` — Apple Silicon MLX (`mlx-community/embeddinggemma-2-*`)
- `mlx-openembed-2b` — December 2026 visual-document specialist (`UCSC-VLAA/OpenEmbed-2B`)
- `mlx-clipstral-1b` — Native-res image + multi-frame video (`mistralai/Mistral-Multimodal-Embed-1B`)
- `llamacpp-metal` — `ggml-org/embeddinggemma-2-GGUF` via Homebrew `llama-server`
- `oracle-bf16` — Upstream `google/embeddinggemma-2` PyTorch bf16 reference

---

## Reproducing All Tests, Benchmarks & Ablations

```bash
make test         # Rust unit, proptest, SIGKILL crash-chaos, and filesystem edge-case suite
make bench-scale  # 10k -> 1M segment RSS, mmap footprint, and p50/p95/p99 latency benchmark
make eval-pareto  # 6-runtime Apple Silicon & MRL quantization Pareto audit vs bf16 oracle
make eval-ir      # Frozen third-party IR benchmarks (BEIR, MIRACL, CoSQA, ViDoRe, XM3600, ESC-50, Video, 100k Skew)
make report       # Regenerates EVAL_REPORT.md from raw evals/results/*.json
make eval         # Runs all of the above end-to-end
```

---

## License

MIT — see [`LICENSE`](LICENSE).
