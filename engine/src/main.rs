use anyhow::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use fathom_core::config::{EngineConfig, FileKind, Modality, VectorSearchMode};
use fathom_core::daemon::{default_socket_path, serve_unix_socket};
use fathom_core::embedder::{DeterministicEmbedder, Embedder, SubprocessEmbedder};
use fathom_core::engine::FathomEngine;
use fathom_core::vector_index::{VectorStore, l2_normalize};
use fathom_core::watcher::{FsChange, SubtreeWatcher};
use serde_json::json;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

#[derive(Parser)]
#[command(
    name = "fathom",
    about = "Deep Apple Silicon multimodal local search engine"
)]
struct Cli {
    /// Directory containing the Fathom index (SQLite WAL, vector tiers, Tantivy BM25F).
    #[arg(long, global = true)]
    index_dir: Option<PathBuf>,

    /// Embedder backend to use.
    #[arg(long, global = true, value_enum, default_value = "coreml-ane")]
    backend: BackendKind,

    /// Optional custom worker command (overrides --backend).
    #[arg(long, global = true)]
    worker_cmd: Option<String>,

    /// Path to native Swift helper (`fathom-runtime`) for PDFKit/Vision OCR and Core ML ANE.
    #[arg(long, global = true)]
    swift_helper: Option<PathBuf>,

    /// Path to `runtime/vad_helper.py` for Silero VAD audio segmentation.
    #[arg(long, global = true)]
    vad_helper: Option<PathBuf>,

    /// Vector retrieval execution mode.
    #[arg(long, global = true, value_enum, default_value = "mrl-three-stage")]
    vector_mode: CliVectorMode,

    /// Optional top-K reranking count (0 disables).
    #[arg(long, global = true, default_value_t = 0)]
    rerank_top_k: usize,

    /// Emit JSON output for scripting/UI integration.
    #[arg(long, global = true, default_value_t = false)]
    json: bool,

    #[command(subcommand)]
    cmd: Commands,
}

#[derive(Clone, Copy, ValueEnum)]
enum BackendKind {
    CoremlAne,
    MlxGemma8bit,
    MlxGemmaBf16,
    MlxOpenembed2b,
    MlxClipstral1b,
    LlamacppMetal,
    OracleBf16,
    Deterministic,
}

#[derive(Clone, Copy, ValueEnum)]
enum CliVectorMode {
    MrlThreeStage,
    Sq8ThenFp16,
    ExactFp16,
}

impl From<CliVectorMode> for VectorSearchMode {
    fn from(m: CliVectorMode) -> Self {
        match m {
            CliVectorMode::MrlThreeStage => VectorSearchMode::MrlThreeStage,
            CliVectorMode::Sq8ThenFp16 => VectorSearchMode::Sq8ThenFp16,
            CliVectorMode::ExactFp16 => VectorSearchMode::ExactFp16,
        }
    }
}

#[derive(Subcommand)]
enum Commands {
    /// Index one or more folders (incremental via BLAKE3 + inode + mtime).
    Index {
        paths: Vec<PathBuf>,
    },
    /// Query the index with hybrid calibrated BM25F + dense MRL search.
    Search {
        query: String,
        #[arg(long, default_value_t = 15)]
        limit: usize,
        #[arg(long)]
        kind: Option<String>,
        /// Also compare against the faithful DigUp baseline on this query.
        #[arg(long, default_value_t = false)]
        baseline: bool,
    },
    /// Watch folders incrementally using macOS FSEvents (no full-folder rescans).
    Watch {
        paths: Vec<PathBuf>,
    },
    /// Run the local Unix-socket daemon for Fathom.app and instant CLI queries.
    Serve {
        #[arg(long)]
        socket: Option<PathBuf>,
        #[arg(long)]
        watch: Vec<PathBuf>,
    },
    /// Show index statistics, vector store footprint, and integrity status.
    Status,
    /// Compact tombstoned vector slots on disk.
    Compact,
    /// Verify SQLite integrity, vector watermark parity, and zero orphans.
    Verify,
    /// Run bounded-memory scale, RSS, and p50/p95/p99 latency benchmark at 10k, 100k, and 500k–1M segments.
    BenchScale {
        #[arg(long, value_delimiter = ',', default_values_t = vec![10_000usize, 100_000, 500_000])]
        sizes: Vec<usize>,
        #[arg(long, default_value_t = 768)]
        dim: usize,
        #[arg(long, default_value_t = 256)]
        mrl_dim: usize,
        #[arg(long, default_value_t = 60)]
        queries: usize,
        #[arg(long)]
        output_json: Option<PathBuf>,
    },
}

fn repo_root_guess() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        for anc in exe.ancestors() {
            if anc.join("runtime").join("mlx_worker.py").exists() {
                return anc.to_path_buf();
            }
        }
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

fn resolve_swift_helper(explicit: Option<PathBuf>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        if p.exists() {
            return Some(p);
        }
    }
    let root = repo_root_guess();
    for cand in [
        root.join("mac/.build/release/fathom-runtime"),
        root.join("mac/.build/debug/fathom-runtime"),
    ] {
        if cand.exists() {
            return Some(cand);
        }
    }
    None
}

fn resolve_vad_helper(explicit: Option<PathBuf>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        if p.exists() {
            return Some(p);
        }
    }
    let cand = repo_root_guess().join("runtime/vad_helper.py");
    if cand.exists() { Some(cand) } else { None }
}

fn spawn_embedder(cli: &Cli, swift_helper: Option<&Path>) -> Result<Box<dyn Embedder>> {
    if let Some(cmd) = &cli.worker_cmd {
        let parts: Vec<String> = cmd.split_whitespace().map(String::from).collect();
        let (prog, args) = parts.split_first().context("empty --worker-cmd")?;
        return Ok(Box::new(SubprocessEmbedder::spawn(prog, args)?));
    }
    let root = repo_root_guess();
    let rt_dir = root.join("runtime");
    match cli.backend {
        BackendKind::Deterministic => Ok(Box::new(DeterministicEmbedder::new(768))),
        BackendKind::CoremlAne => {
            if let Some(helper) = swift_helper {
                Ok(Box::new(SubprocessEmbedder::spawn(
                    "uv",
                    &[
                        "run".into(),
                        "--project".into(),
                        rt_dir.to_string_lossy().into(),
                        "python".into(),
                        rt_dir.join("coreml_worker.py").to_string_lossy().into(),
                        "--swift-bin".into(),
                        helper.to_string_lossy().into(),
                    ],
                )?))
            } else {
                // Fall back to MLX 8-bit if native Swift CoreML binary isn't built yet.
                Ok(Box::new(SubprocessEmbedder::spawn(
                    "uv",
                    &[
                        "run".into(),
                        "--project".into(),
                        rt_dir.to_string_lossy().into(),
                        "python".into(),
                        rt_dir.join("mlx_worker.py").to_string_lossy().into(),
                        "--model".into(),
                        "mlx-community/embeddinggemma-2-8bit".into(),
                    ],
                )?))
            }
        }
        BackendKind::MlxGemma8bit => Ok(Box::new(SubprocessEmbedder::spawn(
            "uv",
            &[
                "run".into(),
                "--project".into(),
                rt_dir.to_string_lossy().into(),
                "python".into(),
                rt_dir.join("mlx_worker.py").to_string_lossy().into(),
                "--model".into(),
                "mlx-community/embeddinggemma-2-8bit".into(),
            ],
        )?)),
        BackendKind::MlxGemmaBf16 => Ok(Box::new(SubprocessEmbedder::spawn(
            "uv",
            &[
                "run".into(),
                "--project".into(),
                rt_dir.to_string_lossy().into(),
                "python".into(),
                rt_dir.join("mlx_worker.py").to_string_lossy().into(),
                "--model".into(),
                "mlx-community/embeddinggemma-2-bf16".into(),
            ],
        )?)),
        BackendKind::MlxOpenembed2b => Ok(Box::new(SubprocessEmbedder::spawn(
            "uv",
            &[
                "run".into(),
                "--project".into(),
                rt_dir.to_string_lossy().into(),
                "python".into(),
                rt_dir.join("mlx_worker.py").to_string_lossy().into(),
                "--model".into(),
                "UCSC-VLAA/OpenEmbed-2B".into(),
            ],
        )?)),
        BackendKind::MlxClipstral1b => Ok(Box::new(SubprocessEmbedder::spawn(
            "uv",
            &[
                "run".into(),
                "--project".into(),
                rt_dir.to_string_lossy().into(),
                "python".into(),
                rt_dir.join("mlx_worker.py").to_string_lossy().into(),
                "--model".into(),
                "mistralai/Mistral-Multimodal-Embed-1B".into(),
            ],
        )?)),
        BackendKind::LlamacppMetal => Ok(Box::new(SubprocessEmbedder::spawn(
            "uv",
            &[
                "run".into(),
                "--project".into(),
                rt_dir.to_string_lossy().into(),
                "python".into(),
                rt_dir.join("llamacpp_worker.py").to_string_lossy().into(),
            ],
        )?)),
        BackendKind::OracleBf16 => Ok(Box::new(SubprocessEmbedder::spawn(
            "uv",
            &[
                "run".into(),
                "--project".into(),
                rt_dir.to_string_lossy().into(),
                "python".into(),
                rt_dir.join("oracle_worker.py").to_string_lossy().into(),
            ],
        )?)),
    }
}

/// Measure current resident set size (RSS) on macOS via `getrusage` / `ps`.
fn current_rss_bytes() -> u64 {
    let pid = std::process::id();
    if let Ok(out) = std::process::Command::new("ps")
        .args(["-o", "rss=", "-p", &pid.to_string()])
        .output()
    {
        if let Ok(kb) = String::from_utf8_lossy(&out.stdout).trim().parse::<u64>() {
            return kb * 1024;
        }
    }
    0
}

fn run_bench_scale(
    sizes: &[usize],
    dim: usize,
    mrl_dim: usize,
    n_queries: usize,
    output_json: Option<&Path>,
) -> Result<()> {
    let mut results = Vec::new();
    let bench_base = std::env::temp_dir().join(format!("fathom_bench_{}", std::process::id()));
    std::fs::create_dir_all(&bench_base)?;

    for &n in sizes {
        let dir = bench_base.join(format!("n_{}", n));
        if dir.exists() {
            std::fs::remove_dir_all(&dir)?;
        }
        let mut vs = VectorStore::open(&dir, dim, mrl_dim)?;
        let t_build = Instant::now();

        // Generate reproducible unit vectors with realistic Matryoshka energy decay
        // (first mrl_dim dims carry ~78% variance, remaining dims refine fine-grained ranking).
        let n_topics = (n / 25).clamp(200, 10_000);
        let mut topics: Vec<Vec<f32>> = Vec::with_capacity(n_topics);
        let mut rng: u64 = 0x1234_5678_9ABC_DEF0;
        let next_f32 = |s: &mut u64| -> f32 {
            *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((*s >> 40) as f32) / ((1u32 << 24) as f32);
            u * 2.0 - 1.0
        };
        for _ in 0..n_topics {
            let mut v = vec![0.0f32; dim];
            for (d, x) in v.iter_mut().enumerate() {
                let weight = if d < mrl_dim { 1.8 } else { 0.45 };
                *x = next_f32(&mut rng) * weight;
            }
            topics.push(l2_normalize(&v));
        }

        let batch_size = 5000usize;
        let mut inserted = 0usize;
        while inserted < n {
            let take = batch_size.min(n - inserted);
            let mut batch = Vec::with_capacity(take);
            for k in 0..take {
                let idx = inserted + k;
                let topic = &topics[idx % n_topics];
                let mut v = vec![0.0f32; dim];
                for d in 0..dim {
                    let noise_w = if d < mrl_dim { 0.45 } else { 0.14 };
                    v[d] = topic[d] + noise_w * next_f32(&mut rng);
                }
                batch.push((
                    (idx + 1) as i64,
                    (idx + 1) as i64,
                    Modality::Text,
                    l2_normalize(&v),
                ));
            }
            vs.append_batch(&batch)?;
            inserted += take;
        }
        let build_secs = t_build.elapsed().as_secs_f64();

        // Build query vectors near random topics.
        let mut qvecs = Vec::with_capacity(n_queries);
        for q in 0..n_queries {
            let topic = &topics[(q * 13) % n_topics];
            let mut v = vec![0.0f32; dim];
            for d in 0..dim {
                let noise_w = if d < mrl_dim { 0.18 } else { 0.06 };
                v[d] = topic[d] + noise_w * next_f32(&mut rng);
            }
            qvecs.push(l2_normalize(&v));
        }

        // Warmup + measure MRL three-stage latency.
        let _ = vs.search(&qvecs[0], VectorSearchMode::MrlThreeStage, 2048, 256, 10)?;
        let rss_after_mrl = current_rss_bytes();
        let mut lats_mrl = Vec::with_capacity(n_queries);
        let mut mrl_tops = Vec::with_capacity(n_queries);
        for qv in &qvecs {
            let t0 = Instant::now();
            let hits = vs.search(qv, VectorSearchMode::MrlThreeStage, 2048, 256, 10)?;
            lats_mrl.push(t0.elapsed().as_secs_f64() * 1000.0);
            mrl_tops.push(hits.into_iter().map(|h| h.segment_id).collect::<Vec<_>>());
        }
        lats_mrl.sort_by(|a, b| a.partial_cmp(b).unwrap());

        // Measure exact fp16 latency & compute recall@10 on first 15 queries.
        let sample_q = n_queries.min(15);
        let mut lats_exact = Vec::with_capacity(sample_q);
        let mut recall_sum = 0.0f64;
        for i in 0..sample_q {
            let t0 = Instant::now();
            let exact = vs.search(&qvecs[i], VectorSearchMode::ExactFp16, 0, 0, 10)?;
            lats_exact.push(t0.elapsed().as_secs_f64() * 1000.0);
            let truth: HashSet<i64> = exact.iter().map(|h| h.segment_id).collect();
            let overlap = mrl_tops[i].iter().filter(|id| truth.contains(id)).count();
            recall_sum += overlap as f64 / truth.len().max(1) as f64;
        }
        lats_exact.sort_by(|a, b| a.partial_cmp(b).unwrap());

        let stats = vs.stats();
        let pct = |v: &[f64], p: f64| -> f64 {
            let idx = ((v.len() as f64 - 1.0) * p).round() as usize;
            v[idx.min(v.len() - 1)]
        };

        let digup_fp16_ram_mb = (n as f64 * (dim * 2) as f64) / (1024.0 * 1024.0);
        let entry = json!({
            "segments": n,
            "dim": dim,
            "mrl_dim": mrl_dim,
            "build_secs": build_secs,
            "resident_mmap_mb": stats.resident_mmap_bytes as f64 / (1024.0 * 1024.0),
            "process_rss_mb": rss_after_mrl as f64 / (1024.0 * 1024.0),
            "digup_fp16_ram_mb": digup_fp16_ram_mb,
            "on_disk_mb": stats.on_disk_bytes as f64 / (1024.0 * 1024.0),
            "mrl_p50_ms": pct(&lats_mrl, 0.50),
            "mrl_p95_ms": pct(&lats_mrl, 0.95),
            "mrl_p99_ms": pct(&lats_mrl, 0.99),
            "exact_fp16_p50_ms": pct(&lats_exact, 0.50),
            "exact_fp16_p99_ms": pct(&lats_exact, 0.99),
            "recall_at_10_vs_exact": recall_sum / sample_q as f64,
        });
        println!("{}", serde_json::to_string_pretty(&entry)?);
        results.push(entry);
        drop(vs);
        let _ = std::fs::remove_dir_all(&dir);
    }

    let _ = std::fs::remove_dir_all(&bench_base);
    if let Some(out) = output_json {
        if let Some(parent) = out.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(out, serde_json::to_string_pretty(&results)?)?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    if let Commands::BenchScale {
        sizes,
        dim,
        mrl_dim,
        queries,
        output_json,
    } = &cli.cmd
    {
        return run_bench_scale(sizes, *dim, *mrl_dim, *queries, output_json.as_deref());
    }

    let index_dir = cli
        .index_dir
        .clone()
        .unwrap_or_else(EngineConfig::default_mac_dir);
    let swift_helper = resolve_swift_helper(cli.swift_helper.clone());
    let vad_helper = resolve_vad_helper(cli.vad_helper.clone());

    let embedder = spawn_embedder(&cli, swift_helper.as_deref())?;
    let mut config = EngineConfig::new(index_dir.clone(), embedder.spec().clone());
    config.vector_mode = cli.vector_mode.into();
    config.rerank_top_k = cli.rerank_top_k;

    let (mut engine, recovery) = FathomEngine::open(config, embedder, swift_helper, vad_helper)?;

    match cli.cmd {
        Commands::Index { paths } => {
            let mut reports = Vec::new();
            for p in paths {
                let rep = engine.index_folder(&p)?;
                reports.push((p, rep));
            }
            if cli.json {
                println!("{}", serde_json::to_string_pretty(&reports)?);
            } else {
                for (p, r) in reports {
                    println!(
                        "Indexed {}: {} new, {} unchanged, {} renamed in-place, {} removed ({} segments in {:.2}s)",
                        p.display(),
                        r.files_indexed,
                        r.files_skipped_unchanged,
                        r.files_renamed_in_place,
                        r.files_removed,
                        r.segments_written,
                        r.elapsed_secs
                    );
                }
            }
        }
        Commands::Search {
            query,
            limit,
            kind,
            baseline,
        } => {
            let filter = kind.map(|k| {
                let mut s = HashSet::new();
                s.insert(FileKind::from_str_lossy(&k));
                s
            });
            let resp = engine.search(&query, filter.as_ref(), limit)?;
            if baseline {
                let base_hits = engine.search_digup_baseline(&query, limit)?;
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "fathom": resp,
                        "digup_baseline": base_hits
                    }))?
                );
            } else if cli.json {
                println!("{}", serde_json::to_string_pretty(&resp)?);
            } else {
                if resp.abstained {
                    println!(
                        "No confident match (top confidence {:.2} < threshold {:.2}) [{:.1} ms]",
                        resp.top_confidence, resp.abstention_threshold, resp.latency_ms
                    );
                } else {
                    println!(
                        "Found {} results in {:.1} ms (top confidence {:.2}):",
                        resp.hits.len(),
                        resp.latency_ms,
                        resp.top_confidence
                    );
                }
                for (i, h) in resp.hits.iter().enumerate() {
                    let loc_str = match (h.loc, h.focus_line) {
                        (_, Some(line)) => format!(":L{}", line),
                        (Some(loc), None) => match h.file_kind {
                            FileKind::Pdf => format!(" p.{}", loc as usize),
                            FileKind::Video | FileKind::Audio => format!(" @{:.1}s", loc),
                            FileKind::Code => format!(":L{}", loc as usize),
                            _ => String::new(),
                        },
                        _ => String::new(),
                    };
                    println!(
                        "  {:2}. [{:.2} | dense:{:.2} bm25:{:.2}] ({}) {}{}",
                        i + 1,
                        h.score,
                        h.breakdown.dense_prob,
                        h.breakdown.bm25f_prob,
                        h.file_kind.as_str(),
                        h.path,
                        loc_str
                    );
                    if !h.excerpt.is_empty() {
                        println!("      {}", h.excerpt);
                    }
                }
            }
        }
        Commands::Watch { paths } => {
            for p in &paths {
                let _ = engine.index_folder(p)?;
            }
            let watcher = SubtreeWatcher::start(&paths)?;
            eprintln!("Watching {} folder(s) via macOS FSEvents...", paths.len());
            loop {
                let changes = watcher.poll_debounced(Duration::from_millis(400));
                for ch in changes {
                    match ch {
                        FsChange::Upsert(p) => {
                            if let Ok((idx, ren, _, segs)) = engine.index_file(&p) {
                                if idx {
                                    eprintln!("[fsevents] indexed {} ({} segs)", p.display(), segs);
                                } else if ren {
                                    eprintln!("[fsevents] renamed in-place {}", p.display());
                                }
                            }
                        }
                        FsChange::Remove(p) => {
                            if let Ok(true) = engine.remove_path(&p) {
                                eprintln!("[fsevents] removed {}", p.display());
                            }
                        }
                    }
                }
            }
        }
        Commands::Serve { socket, watch } => {
            for p in &watch {
                let _ = engine.index_folder(p)?;
            }
            let sock = socket.unwrap_or_else(|| default_socket_path(&index_dir));
            serve_unix_socket(&mut engine, &sock, &watch)?;
        }
        Commands::Status => {
            let (idx, vec) = engine.stats()?;
            let out = json!({
                "index": idx,
                "vectors": {
                    "total_slots": vec.total_slots,
                    "active_slots": vec.active_slots,
                    "dim": vec.dim,
                    "mrl_dim": vec.mrl_dim,
                    "resident_mmap_mb": vec.resident_mmap_bytes as f64 / (1024.0 * 1024.0),
                    "on_disk_mb": vec.on_disk_bytes as f64 / (1024.0 * 1024.0),
                },
                "recovery": recovery,
            });
            println!("{}", serde_json::to_string_pretty(&out)?);
        }
        Commands::Compact => {
            let kept = engine.compact()?;
            println!("Compacted vector store: {} active slots kept.", kept);
        }
        Commands::Verify => {
            engine.store.integrity_check()?;
            engine.store.verify_no_orphans(engine.vectors.len())?;
            let active = engine.store.load_all_active_segments()?.len() as u64;
            let lex = engine.lexical.doc_count();
            let out = json!({
                "sqlite_integrity": "ok",
                "orphans": 0,
                "active_segments": active,
                "lexical_docs": lex,
                "lexical_parity": active == lex,
                "vector_watermark": engine.store.vector_watermark()?,
                "vector_slots": engine.vectors.len(),
                "recovery": recovery,
            });
            println!("{}", serde_json::to_string_pretty(&out)?);
            if active != lex {
                anyhow::bail!("lexical doc count {} != sqlite active segments {}", lex, active);
            }
        }
        Commands::BenchScale { .. } => unreachable!(),
    }

    Ok(())
}
