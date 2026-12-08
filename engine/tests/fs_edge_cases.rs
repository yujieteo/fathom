use fathom_core::config::{EngineConfig, ModelSpec};
use fathom_core::embedder::DeterministicEmbedder;
use fathom_core::engine::FathomEngine;
use std::fs;
use std::os::unix::fs::symlink;
use tempfile::TempDir;

#[test]
fn symlink_loops_terminate_cleanly() {
    let idx_dir = TempDir::new().unwrap();
    let corpus = TempDir::new().unwrap();
    let sub = corpus.path().join("a").join("b");
    fs::create_dir_all(&sub).unwrap();
    fs::write(sub.join("real.md"), "# Real\nSurvives symlink cycles cleanly.").unwrap();
    // Create mutual symlink cycles!
    symlink(corpus.path().join("a"), sub.join("loop_to_a")).unwrap();
    symlink(corpus.path(), corpus.path().join("a").join("loop_to_root")).unwrap();

    let cfg = EngineConfig::new(idx_dir.path().to_path_buf(), ModelSpec::deterministic_test(768));
    let (mut eng, _) =
        FathomEngine::open(cfg, Box::new(DeterministicEmbedder::new(768)), None, None).unwrap();
    let rep = eng.index_folder(corpus.path()).unwrap();
    assert_eq!(rep.files_indexed, 1);
}

#[test]
fn nfd_nfc_non_ascii_and_icloud_placeholders() {
    let idx_dir = TempDir::new().unwrap();
    let corpus = TempDir::new().unwrap();

    // NFD decomposed filename + CJK + Bengali + Arabic content.
    let nfd_name = "Cafe\u{0301}_日本語_পরীক্ষা.md";
    fs::write(
        corpus.path().join(nfd_name),
        "# Multilingual\nCafé résumé\n人工知能の検索エンジン\nপরীক্ষার ফলাফল প্রকাশিত হয়েছে\nالذَّكَاء الاصْطِنَاعِي الحديث",
    )
    .unwrap();
    // iCloud dataless placeholder must be skipped silently.
    fs::write(corpus.path().join(".remote_book.pdf.icloud"), "placeholder").unwrap();

    let cfg = EngineConfig::new(idx_dir.path().to_path_buf(), ModelSpec::deterministic_test(768));
    let (mut eng, _) =
        FathomEngine::open(cfg, Box::new(DeterministicEmbedder::new(768)), None, None).unwrap();
    let rep = eng.index_folder(corpus.path()).unwrap();
    assert_eq!(rep.files_indexed, 1);

    // Re-indexing must skip unchanged without creating duplicates under NFC vs NFD.
    let rep2 = eng.index_folder(corpus.path()).unwrap();
    assert_eq!(rep2.files_indexed, 0);
    assert_eq!(rep2.files_skipped_unchanged, 1);

    // Query in NFC across all 4 scripts.
    for q in ["Café", "検索エンジン", "পরীক্ষার ফলাফল", "الذكاء الاصطناعي"] {
        let resp = eng.search(q, None, 5).unwrap();
        assert!(!resp.hits.is_empty(), "expected hit for query '{}'", q);
    }
}

#[test]
fn inode_rename_updates_in_place_without_reembedding() {
    let idx_dir = TempDir::new().unwrap();
    let corpus = TempDir::new().unwrap();
    let old_path = corpus.path().join("original_lease.txt");
    let new_dir = corpus.path().join("moved");
    fs::create_dir_all(&new_dir).unwrap();
    let new_path = new_dir.join("renamed_lease.txt");

    fs::write(
        &old_path,
        "Residential lease clause regarding pets and security deposit refund timeline.",
    )
    .unwrap();

    let cfg = EngineConfig::new(idx_dir.path().to_path_buf(), ModelSpec::deterministic_test(768));
    let (mut eng, _) =
        FathomEngine::open(cfg, Box::new(DeterministicEmbedder::new(768)), None, None).unwrap();
    let r1 = eng.index_folder(corpus.path()).unwrap();
    assert_eq!(r1.files_indexed, 1);
    let slots_before = eng.vectors.len();

    // Move file on disk (same inode + same BLAKE3 content hash).
    fs::rename(&old_path, &new_path).unwrap();
    let r2 = eng.index_folder(corpus.path()).unwrap();
    assert_eq!(r2.files_indexed, 0, "rename must NOT re-embed");
    assert_eq!(r2.files_renamed_in_place, 1);
    assert_eq!(
        eng.vectors.len(),
        slots_before,
        "vector slot count must remain unchanged after rename"
    );

    let resp = eng.search("pets security deposit", None, 5).unwrap();
    assert_eq!(resp.hits.len(), 1);
    assert!(resp.hits[0].path.ends_with("renamed_lease.txt"));
}

#[test]
fn compaction_preserves_search_results_and_reclaims_tombstones() {
    let idx_dir = TempDir::new().unwrap();
    let corpus = TempDir::new().unwrap();
    for i in 0..10 {
        fs::write(
            corpus.path().join(format!("f_{}.txt", i)),
            format!("File {} about distributed consensus protocol epoch {}", i, i),
        )
        .unwrap();
    }
    let cfg = EngineConfig::new(idx_dir.path().to_path_buf(), ModelSpec::deterministic_test(768));
    let (mut eng, _) =
        FathomEngine::open(cfg, Box::new(DeterministicEmbedder::new(768)), None, None).unwrap();
    eng.index_folder(corpus.path()).unwrap();

    // Delete 6 files, creating tombstones.
    for i in 0..6 {
        fs::remove_file(corpus.path().join(format!("f_{}.txt", i))).unwrap();
    }
    let r = eng.index_folder(corpus.path()).unwrap();
    assert_eq!(r.files_removed, 6);
    assert_eq!(eng.vectors.stats().total_slots, 10);
    assert_eq!(eng.vectors.stats().active_slots, 4);

    let kept = eng.compact().unwrap();
    assert_eq!(kept, 4);
    assert_eq!(eng.vectors.stats().total_slots, 4);
    eng.store.verify_no_orphans(eng.vectors.len()).unwrap();

    let resp = eng.search("epoch 8", None, 5).unwrap();
    assert!(!resp.hits.is_empty());
    assert!(resp.hits[0].path.ends_with("f_8.txt"));
}
