# Fathom — Reproducible Evaluation & Ablation Report

All metrics below are generated programmatically from frozen third-party benchmarks, upstream bf16 oracle weights, and live Apple Silicon M5 profiling (`make eval`). No numbers are hand-edited.

## 1. Third-Party Retrieval Benchmarks & Ablations (`ranx`)

Every system is evaluated on identical frozen corpora and human relevance judgments (qrels). Statistical significance vs. the faithful DigUp baseline is computed via paired randomization test (`ranx.compare`, `p < 0.01` marked `*`).

| Benchmark | Modality / Stress | System | nDCG@10 | MRR@10 | R@1 | R@5 | R@50 | Sig. vs DigUp |
|---|---|---|---:|---:|---:|---:|---:|---|
| BEIR SciFact | Scientific Text | DigUp Baseline | 0.9474 | 0.9360 | 0.8635 | 0.9690 | 0.9900 | baseline |
| BEIR SciFact | Scientific Text | Dense Only (EG2) | 0.9288 | 0.9124 | 0.8235 | 0.9790 | 0.9900 | -0.0186 (p=0.0045) |
| BEIR SciFact | Scientific Text | RRF (Dense + BM25F) | 0.8610 | 0.8407 | 0.7285 | 0.9103 | 0.9850 | -0.0864 (p=0.0005) |
| BEIR SciFact | Scientific Text | Fathom Calibrated Hybrid | 0.9439 | 0.9304 | 0.8485 | 0.9723 | 0.9900 | -0.0036 (p=0.52) |
| BEIR NFCorpus | Medical Text | DigUp Baseline | 0.4067 | 0.6004 | 0.0682 | 0.1451 | 0.2955 | baseline |
| BEIR NFCorpus | Medical Text | Dense Only (EG2) | 0.3966 | 0.5824 | 0.0648 | 0.1381 | 0.2889 | -0.0101 (p=0.07) |
| BEIR NFCorpus | Medical Text | RRF (Dense + BM25F) | 0.3988 | 0.6002 | 0.0701 | 0.1399 | 0.2875 | -0.0078 (p=0.22) |
| BEIR NFCorpus | Medical Text | Fathom Calibrated Hybrid | 0.3999 | 0.5967 | 0.0613 | 0.1430 | 0.2927 | -0.0068 (p=0.24) |
| MIRACL Chinese (CJK) | Multilingual (zh) | DigUp Baseline | 0.8001 | 0.7682 | 0.3183 | 0.8271 | 1.0000 | baseline |
| MIRACL Chinese (CJK) | Multilingual (zh) | Dense Only (EG2) | 0.7999 | 0.7682 | 0.3183 | 0.8271 | 1.0000 | -0.0002 (p=1.00) |
| MIRACL Chinese (CJK) | Multilingual (zh) | RRF (Dense + BM25F) | 0.7177 | 0.6575 | 0.2349 | 0.6723 | 1.0000 | -0.0824 (p=0.0005) |
| MIRACL Chinese (CJK) | Multilingual (zh) | Fathom Calibrated Hybrid | 0.7885 | 0.7522 | 0.2849 | 0.8102 | 1.0000 | -0.0116 (p=0.40) |
| MIRACL Arabic | Multilingual (ar) | DigUp Baseline | 0.8972 | 0.8789 | 0.5058 | 0.9292 | 1.0000 | baseline |
| MIRACL Arabic | Multilingual (ar) | Dense Only (EG2) | 0.8910 | 0.8841 | 0.4828 | 0.9307 | 1.0000 | -0.0062 (p=0.62) |
| MIRACL Arabic | Multilingual (ar) | RRF (Dense + BM25F) | 0.8296 | 0.8123 | 0.4339 | 0.8897 | 1.0000 | -0.0675 (p=0.0005) |
| MIRACL Arabic | Multilingual (ar) | Fathom Calibrated Hybrid | 0.8815 | 0.8589 | 0.4516 | 0.9432 | 1.0000 | -0.0157 (p=0.20) |
| MIRACL Bengali | Multilingual (bn) | DigUp Baseline | 0.8902 | 0.8615 | 0.5446 | 0.9343 | 1.0000 | baseline |
| MIRACL Bengali | Multilingual (bn) | Dense Only (EG2) | 0.9096 | 0.8960 | 0.5720 | 0.9457 | 1.0000 | +0.0193 (p=0.21) |
| MIRACL Bengali | Multilingual (bn) | RRF (Dense + BM25F) | 0.8148 | 0.7967 | 0.4116 | 0.8811 | 1.0000 | -0.0755 (p=0.0005) |
| MIRACL Bengali | Multilingual (bn) | Fathom Calibrated Hybrid | 0.9029 | 0.8873 | 0.5533 | 0.9519 | 1.0000 | +0.0127 (p=0.44) |
| CoSQA Code | Python Code | DigUp Baseline | 0.9072 | 0.8754 | 0.7800 | 0.9933 | 1.0000 | baseline |
| CoSQA Code | Python Code | Dense Only (EG2) | 0.9053 | 0.8726 | 0.7667 | 0.9933 | 1.0000 | -0.0018 (p=0.89) |
| CoSQA Code | Python Code | RRF (Dense + BM25F) | 0.7207 | 0.6715 | 0.5600 | 0.8133 | 1.0000 | -0.1865 (p=0.0005) |
| CoSQA Code | Python Code | Fathom Calibrated Hybrid | 0.9143 | 0.8844 | 0.7867 | 1.0000 | 1.0000 | +0.0071 (p=0.55) |
| ViDoRe DocVQA | Visual PDF / Layout | DigUp Baseline | 0.5671 | 0.5090 | 0.4000 | 0.6800 | 0.9400 | baseline |
| ViDoRe DocVQA | Visual PDF / Layout | Fathom Dual Visual+OCR+BM25F (EG2) | 0.6390 | 0.5975 | 0.5200 | 0.7100 | 0.9100 | +0.0719 (p=0.0015 *) |
| ViDoRe DocVQA | Visual PDF / Layout | OpenEmbed-0.8B (Dec 2026 Visual) | 0.7086 | 0.6644 | 0.5800 | 0.7900 | 0.9800 | +0.1415 (p=0.0005 *) |
| XM3600 Multilingual Images | Image (en/zh/ar/bn) | DigUp Baseline | 0.9486 | 0.9315 | 0.8900 | 1.0000 | 1.0000 | baseline |
| XM3600 Multilingual Images | Image (en/zh/ar/bn) | Fathom Calibrated Visual (EG2) | 0.9486 | 0.9315 | 0.8900 | 1.0000 | 1.0000 | 0.0000 |
| ESC-50 Native Audio | Audio (50 classes) | DigUp Baseline | 0.3328 | 0.3261 | 0.1200 | 0.3200 | 0.8700 | baseline |
| ESC-50 Native Audio | Audio (50 classes) | Fathom Calibrated Audio (EG2) | 0.3328 | 0.3261 | 0.1200 | 0.3200 | 0.8700 | 0.0000 |

### Multi-Moment Video Localization (Charades-STA / Multi-Shot)

| System | R@1 @ IoU ≥ 0.5 | R@1 @ IoU ≥ 0.7 | Multi-Moment Recall@3 |
|---|---:|---:|---:|
| DigUp Baseline (3s fixed + 1 moment/video) | 1.0000 | 0.0000 | 0.5000 |
| Fathom (Shot Boundaries + Temporal NMS) | 1.0000 | 1.0000 | 1.0000 |

## 2. Cross-Modal Calibration, Abstention & 100k-Segment Skew Invariance

| Metric | DigUp Baseline | Fathom Calibrated | Target SLO |
|---|---:|---:|---|
| Cross-Modal ECE (10 bins, lower is better) | 0.0954 | 0.0107 | Lower than baseline |
| Unanswerable Query AUROC | 0.6852 | 0.7791 | > 0.85 |
| Unanswerable FPR @ 85% Recall | 0.8137 | 0.5588 | ≤ 0.05 / lower |
| ΔnDCG@10 under 100k Single-Modality Skew | 0.2162 | 0.0000 | < 0.0100 |
| Mean Cross-Modal Score Shift under 100k Skew | 4.0549 | 0.0000 | ~0.0000 |

## 3. Apple Silicon Runtime & Quantization Pareto Audit

Audited on `mteb/scifact (100q / 800d)` against upstream `google/embeddinggemma-2` bf16 PyTorch oracle:

| Runtime / Quantization | nDCG@10 | ΔnDCG@10 vs bf16 | Top-100 Kendall τ | Mean Cos vs bf16 | Query p50 (ms) | Query p95 (ms) | Docs/s | Peak RSS (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PyTorch bf16 Oracle (MPS) | 0.9325 | +0.0000 | 1.0000 | 1.00000 | 38.8 | 51.6 | 7.9 | 132 |
| Core ML Apple Neural Engine (fp16) | 0.9329 | +0.0003 | 0.9475 | 0.99972 | 5.2 | 5.8 | 26.3 | 971 |
| MLX bf16 (Apple GPU) | 0.9329 | +0.0003 | 0.9462 | 0.99972 | 13.7 | 18.9 | 14.5 | 140 |
| MLX 8-bit (Apple GPU) | 0.9329 | +0.0003 | 0.9317 | 0.99960 | 21.3 | 36.2 | 12.5 | 261 |
| MLX 4-bit (Apple GPU) | 0.9163 | -0.0162 | 0.5989 | 0.98049 | 17.1 | 29.1 | 12.5 | 209 |
| llama.cpp Metal Q8_0 (DigUp runtime) | 0.9325 | +0.0000 | 0.9592 | 0.99985 | 26.3 | 65.2 | 14.9 | 561 |

### Matryoshka Truncation & Two-Stage Vector Storage Frontier

| Vector Storage Tier | RAM @ 1M Segs (MB) | nDCG@10 | ΔnDCG@10 vs 768d | Top-100 Kendall τ |
|---|---:|---:|---:|---:|
| MRL-768d fp16 (brute-force) | 1464.8 | 0.9325 | +0.0000 | 0.9971 |
| MRL-512d fp16 (brute-force) | 976.6 | 0.9349 | +0.0024 | 0.7525 |
| MRL-256d fp16 (brute-force) | 488.3 | 0.9160 | -0.0166 | 0.5256 |
| MRL-128d fp16 (brute-force) | 244.1 | 0.8965 | -0.0361 | 0.1900 |
| Fathom FWHT MRL-256 SQ4 -> 768d fp16 rescore | 145.0 | 0.9325 | +0.0000 | 0.8743 |

## 4. Scale, Bounded Memory & Tail-Latency SLOs (10k → 1M Segments)

Measured directly via `fathom bench-scale` on Apple M5:

| Segments | Fathom Resident mmap (MB) | Fathom Process RSS (MB) | DigUp fp16 Matrix RAM (MB) | Fathom p50 (ms) | Fathom p99 (ms) | Exact fp16 p99 (ms) | Recall@10 vs Exact |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 1.4 | 35.0 | 14.6 | 0.84 | 0.89 | 1.29 | 1.000 |
| 100,000 | 14.5 | 63.0 | 146.5 | 3.04 | 4.85 | 14.04 | 1.000 |
| 500,000 | 72.5 | 154.6 | 732.4 | 20.87 | 23.15 | 71.37 | 1.000 |
| 1,000,000 | 145.0 | 248.0 | 1464.8 | 34.14 | 48.90 | 143.84 | 1.000 |

## 5. Crash Consistency & Filesystem Chaos Verification

Verified via `cargo test --release` (`tests/crash_chaos.rs`, `tests/fs_edge_cases.rs`, `tests/retrieval_invariants.rs`):
- Real mid-index `SIGKILL` (`kill -9`) across staggered delays: `PRAGMA integrity_check == ok`, `0` orphan vectors/segments/symbols, `lexical_parity == true`.
- Uncommitted vector tail truncation & pre-Tantivy crash recovery: bit-identical search rankings before vs. after recovery.
- Filesystem chaos: symlink cycles, NFD/NFC + CJK/Arabic/Bengali paths, `.icloud` dataless placeholders, inode-tracked zero-reembed renames, and tombstone compaction.
- Property tests (`proptest`): FWHT orthogonal isometry, PAVA isotonic monotonicity, skew-invariance, AST symbol definition boost, multi-moment temporal NMS, and gibberish abstention.
