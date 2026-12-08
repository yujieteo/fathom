use fathom_core::config::{EngineConfig, Modality, ModelSpec, VectorSearchMode};
use fathom_core::embedder::DeterministicEmbedder;
use fathom_core::engine::FathomEngine;
use fathom_core::vector_index::l2_normalize;
use std::fs;
use std::process::Command;
use std::time::Duration;
use tempfile::TempDir;

#[test]
fn uncommitted_vector_tail_truncates_cleanly_with_bit_identical_results() {
    let idx_dir = TempDir::new().unwrap();
    let corpus = TempDir::new().unwrap();
    fs::write(
        corpus.path().join("alpha.md"),
        "# Consensus\nRaft leader election with randomized election timeouts.",
    )
    .unwrap();
    fs::write(
        corpus.path().join("beta.md"),
        "# Storage\nWrite-ahead logging ensures durability across power loss.",
    )
    .unwrap();

    let cfg = EngineConfig::new(idx_dir.path().to_path_buf(), ModelSpec::deterministic_test(768));
    let (mut eng, _) =
        FathomEngine::open(cfg.clone(), Box::new(DeterministicEmbedder::new(768)), None, None)
            .unwrap();
    eng.index_folder(corpus.path()).unwrap();

    let before = eng.search("Raft leader election", None, 10).unwrap();
    let committed_wm = eng.store.vector_watermark().unwrap();
    assert!(committed_wm >= 2);

    // Simulate a crash RIGHT AFTER VectorStore::append_batch and BEFORE SQLite COMMIT:
    // append 25 bogus uncommitted vectors directly to VectorStore.
    let garbage: Vec<(i64, i64, Modality, Vec<f32>)> = (0..25)
        .map(|i| {
            let mut v = vec![0.0f32; 768];
            v[i % 768] = 1.0;
            (999_000 + i as i64, 999_000, Modality::Text, l2_normalize(&v))
        })
        .collect();
    eng.vectors.append_batch(&garbage).unwrap();
    assert_eq!(eng.vectors.len(), committed_wm + 25);
    drop(eng);

    // Reopen: recovery must truncate uncommitted vector tail and restore exact search results.
    let (mut eng2, rec) =
        FathomEngine::open(cfg, Box::new(DeterministicEmbedder::new(768)), None, None).unwrap();
    assert!(rec.sqlite_ok);
    assert!(rec.orphans_zero);
    assert_eq!(rec.vectors_truncated_from, committed_wm + 25);
    assert_eq!(rec.vectors_truncated_to, committed_wm);
    assert_eq!(eng2.vectors.len(), committed_wm);

    let after = eng2.search("Raft leader election", None, 10).unwrap();
    assert_eq!(before.hits.len(), after.hits.len());
    for (a, b) in before.hits.iter().zip(after.hits.iter()) {
        assert_eq!(a.segment_id, b.segment_id);
        assert!((a.score - b.score).abs() < 1e-9);
    }
}

#[test]
fn post_sqlite_pre_tantivy_crash_rebuilds_lexical_with_exact_parity() {
    let idx_dir = TempDir::new().unwrap();
    let corpus = TempDir::new().unwrap();
    for i in 0..12 {
        fs::write(
            corpus.path().join(format!("doc_{}.txt", i)),
            format!("Document {} discusses invoice INV-2026-{:04} and vector quantization.", i, i),
        )
        .unwrap();
    }

    let cfg = EngineConfig::new(idx_dir.path().to_path_buf(), ModelSpec::deterministic_test(768));
    let (mut eng, _) =
        FathomEngine::open(cfg.clone(), Box::new(DeterministicEmbedder::new(768)), None, None)
            .unwrap();
    eng.index_folder(corpus.path()).unwrap();
    let before = eng.search("INV-2026-0007", None, 5).unwrap();
    drop(eng);

    // Simulate crash before Tantivy commit by deleting Tantivy directory completely.
    fs::remove_dir_all(idx_dir.path().join("tantivy")).unwrap();

    let (mut eng2, rec) =
        FathomEngine::open(cfg, Box::new(DeterministicEmbedder::new(768)), None, None).unwrap();
    assert!(rec.lexical_rebuilt);
    assert!(rec.orphans_zero);
    let after = eng2.search("INV-2026-0007", None, 5).unwrap();
    assert_eq!(before.hits.len(), after.hits.len());
    assert_eq!(before.hits[0].path, after.hits[0].path);
    assert!((before.hits[0].score - after.hits[0].score).abs() < 1e-6);
}

#[test]
fn real_sigkill_mid_indexing_recovers_with_zero_orphans() {
    let bin = env!("CARGO_BIN_EXE_fathom");
    let idx_dir = TempDir::new().unwrap();
    let corpus = TempDir::new().unwrap();

    // Create 180 small files so indexing spans enough time to catch mid-flight with SIGKILL.
    for i in 0..180 {
        fs::write(
            corpus.path().join(format!("note_{:03}.md", i)),
            format!(
                "# Note {}\nTopic {} covers Matryoshka embeddings, BM25F, and crash recovery.\n",
                i, i
            ),
        )
        .unwrap();
    }

    for kill_delay_ms in [40u64, 90, 150] {
        let mut child = Command::new(bin)
            .args([
                "--index-dir",
                idx_dir.path().to_str().unwrap(),
                "--backend",
                "deterministic",
                "index",
                corpus.path().to_str().unwrap(),
            ])
            .spawn()
            .expect("spawn fathom");

        std::thread::sleep(Duration::from_millis(kill_delay_ms));
        // Send hard SIGKILL (`kill -9`).
        let _ = child.kill();
        let _ = child.wait();

        // Immediately verify recovery invariants on reopen.
        let cfg = EngineConfig {
            vector_mode: VectorSearchMode::MrlThreeStage,
            ..EngineConfig::new(idx_dir.path().to_path_buf(), ModelSpec::deterministic_test(768))
        };
        let (eng, rec) =
            FathomEngine::open(cfg, Box::new(DeterministicEmbedder::new(768)), None, None)
                .expect("recovery after SIGKILL must succeed");
        assert!(rec.sqlite_ok);
        assert!(rec.orphans_zero);
        eng.store.integrity_check().unwrap();
        eng.store.verify_no_orphans(eng.vectors.len()).unwrap();
        let active = eng.store.load_all_active_segments().unwrap().len() as u64;
        assert_eq!(eng.lexical.doc_count(), active);
    }

    // Finish clean indexing and verify full corpus matches cleanly.
    let status = Command::new(bin)
        .args([
            "--index-dir",
            idx_dir.path().to_str().unwrap(),
            "--backend",
            "deterministic",
            "index",
            corpus.path().to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(status.success());

    let verify = Command::new(bin)
        .args([
            "--index-dir",
            idx_dir.path().to_str().unwrap(),
            "--backend",
            "deterministic",
            "verify",
        ])
        .status()
        .unwrap();
    assert!(verify.success());
}
