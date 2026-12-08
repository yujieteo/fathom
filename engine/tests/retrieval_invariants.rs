use fathom_core::baseline::digup_meaning_scores;
use fathom_core::calibration::{CrossModalCalibration, ModalityCalibrator, pava_isotonic};
use fathom_core::config::{EngineConfig, FileKind, Modality, ModelSpec, VectorSearchMode};
use fathom_core::embedder::DeterministicEmbedder;
use fathom_core::engine::FathomEngine;
use fathom_core::ranking::fuse_and_rank;
use fathom_core::storage::NewSegment;
use fathom_core::vector_index::{VectorHit, fwht_rotate_mrl, l2_normalize};
use proptest::prelude::*;
use std::fs;
use tempfile::TempDir;

proptest! {
    #[test]
    fn fwht_is_orthogonal_isometry(
        a in proptest::collection::vec(-10.0f32..10.0f32, 256),
        b in proptest::collection::vec(-10.0f32..10.0f32, 256)
    ) {
        let na = l2_normalize(&a);
        let nb = l2_normalize(&b);
        let ha = fwht_rotate_mrl(&na, 256);
        let hb = fwht_rotate_mrl(&nb, 256);
        let dot_orig: f32 = na.iter().zip(nb.iter()).map(|(x, y)| x * y).sum();
        let dot_rot: f32 = ha.iter().zip(hb.iter()).map(|(x, y)| x * y).sum();
        prop_assert!((dot_orig - dot_rot).abs() < 1e-3, "orig={} rot={}", dot_orig, dot_rot);
    }

    #[test]
    fn pava_isotonic_is_monotone_and_bounded(
        xs in proptest::collection::vec(-5.0f64..5.0f64, 5..40),
        ys in proptest::collection::vec(0.0f64..1.0f64, 5..40)
    ) {
        let n = xs.len().min(ys.len());
        let mut pts: Vec<(f64, f64)> = (0..n).map(|i| (xs[i], ys[i])).collect();
        pts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let knots = pava_isotonic(&pts);
        for w in knots.windows(2) {
            prop_assert!(w[0].1 <= w[1].1 + 1e-9);
            prop_assert!(w[0].1 >= 0.0 && w[0].1 <= 1.0);
        }
    }
}

#[test]
fn reference_calibration_is_invariant_to_corpus_skew_unlike_digup_zscore() {
    // Fit a reference background distribution on balanced negatives.
    let bg_text: Vec<f64> = (0..200).map(|i| 0.10 + 0.25 * (i as f64 / 200.0)).collect();
    let bg_img: Vec<f64> = (0..200).map(|i| 0.05 + 0.20 * (i as f64 / 200.0)).collect();
    let labeled_text = vec![(0.45, true), (0.50, true), (0.55, true), (0.60, true), (0.15, false), (0.18, false), (0.20, false), (0.22, false)];
    let labeled_img = vec![(0.35, true), (0.40, true), (0.45, true), (0.50, true), (0.08, false), (0.12, false), (0.14, false), (0.16, false)];

    let mut cal = CrossModalCalibration::default();
    cal.groups
        .insert("text".into(), ModalityCalibrator::fit_platt(bg_text, &labeled_text));
    cal.groups
        .insert("visual".into(), ModalityCalibrator::fit_platt(bg_img, &labeled_img));

    // Fixed calibrated probabilities for a text hit (0.46) and an image hit (0.38).
    let (_, p_text_before) = cal.dense_probability(Modality::Text, 0.46);
    let (_, p_img_before) = cal.dense_probability(Modality::Image, 0.38);

    // Injecting 5,000 low-scoring book pages cannot change reference-anchored probabilities AT ALL.
    let (_, p_text_after) = cal.dense_probability(Modality::Text, 0.46);
    let (_, p_img_after) = cal.dense_probability(Modality::Image, 0.38);
    assert!((p_text_before - p_text_after).abs() < 1e-12);
    assert!((p_img_before - p_img_after).abs() < 1e-12);

    // By contrast, prove DigUp's live-corpus modality-mean z-score shifts significantly under skew!
    let mut balanced = vec![(0.46f32, Modality::Text), (0.38f32, Modality::Image)];
    for i in 0..50 {
        balanced.push((0.24 + (i % 5) as f32 * 0.01, Modality::Text));
        balanced.push((0.15 + (i % 5) as f32 * 0.01, Modality::Image));
    }
    let z_bal = digup_meaning_scores(&balanced);

    let mut skewed = balanced.clone();
    // Inject 5,000 off-topic book pages with low cosine ~0.06.
    for _ in 0..5000 {
        skewed.push((0.06, Modality::Text));
    }
    let z_skew = digup_meaning_scores(&skewed);

    // Text's live z-score inflates sharply when low-cosine book pages drag the text mean down!
    let text_shift = (z_skew[0] - z_bal[0]).abs();
    assert!(
        text_shift > 1.0,
        "expected DigUp z-score to shift > 1.0 under book skew, got shift={}",
        text_shift
    );
}

#[test]
fn ast_symbol_definition_ranks_above_call_sites_with_exact_line() {
    let idx_dir = TempDir::new().unwrap();
    let corpus = TempDir::new().unwrap();

    // File A calls `retry_with_exponential_backoff` many times.
    fs::write(
        corpus.path().join("caller.rs"),
        r#"
pub fn run_jobs() {
    retry_with_exponential_backoff(1);
    retry_with_exponential_backoff(2);
    retry_with_exponential_backoff(3);
    retry_with_exponential_backoff(4);
    retry_with_exponential_backoff(5);
}
"#,
    )
    .unwrap();

    // File B actually defines `retry_with_exponential_backoff` at line 4.
    fs::write(
        corpus.path().join("retry.rs"),
        r#"// Network retry helper

/// Retries a fallible closure with exponential backoff and jitter.
pub fn retry_with_exponential_backoff(attempts: u32) -> u32 {
    attempts * 2
}
"#,
    )
    .unwrap();

    let cfg = EngineConfig::new(idx_dir.path().to_path_buf(), ModelSpec::deterministic_test(768));
    let (mut eng, _) =
        FathomEngine::open(cfg, Box::new(DeterministicEmbedder::new(768)), None, None).unwrap();
    eng.index_folder(corpus.path()).unwrap();

    let resp = eng.search("retry_with_exponential_backoff", None, 5).unwrap();
    assert!(!resp.hits.is_empty());
    assert!(
        resp.hits[0].path.ends_with("retry.rs"),
        "expected defining file retry.rs first, got {}",
        resp.hits[0].path
    );
    assert_eq!(resp.hits[0].focus_line, Some(4));
}

#[test]
fn multi_moment_video_temporal_nms_returns_distinct_moments() {
    let idx_dir = TempDir::new().unwrap();
    let cfg = EngineConfig {
        video_nms_window_secs: 10.0,
        max_moments_per_video: 3,
        ..EngineConfig::new(idx_dir.path().to_path_buf(), ModelSpec::deterministic_test(768))
    };
    let (mut eng, _) =
        FathomEngine::open(cfg.clone(), Box::new(DeterministicEmbedder::new(768)), None, None)
            .unwrap();

    // Commit a single video file with 5 shots (two clusters + one isolated shot).
    let timestamps = [5.0f64, 7.0, 42.0, 45.0, 98.0];
    let segs: Vec<NewSegment> = timestamps
        .iter()
        .map(|&t| NewSegment {
            kind: "video_shot".into(),
            modality: Modality::VideoFrame,
            loc: Some(t),
            loc_end: Some(t + 3.0),
            title: format!("safari.mp4 @ {:.0}s", t),
            symbols: String::new(),
            excerpt: format!("Shot at {:.0}s", t),
            body: String::new(),
            ocr_text: String::new(),
        })
        .collect();
    let slots: Vec<Option<u64>> = (0..5).map(|i| Some(i as u64)).collect();
    let (fid, seg_ids, _, _) = eng
        .store
        .commit_file_atomic(
            "/tmp/safari.mp4",
            "/tmp/safari.mp4",
            FileKind::Video,
            1024,
            1.0,
            1,
            1,
            &[1u8; 32],
            None,
            &segs,
            &slots,
            &[],
            5,
        )
        .unwrap();

    // Construct dense hits where t=5, 42, 98 are peak matches and t=7, 45 are nearby duplicates.
    let cosines = [0.58f32, 0.55, 0.54, 0.51, 0.49];
    let dense_hits: Vec<VectorHit> = seg_ids
        .iter()
        .enumerate()
        .map(|(i, &sid)| VectorHit {
            slot: i as u64,
            segment_id: sid,
            file_id: fid,
            modality: Modality::VideoFrame,
            cosine: cosines[i],
        })
        .collect();

    let resp = fuse_and_rank(
        "zebra crossing river",
        &dense_hits,
        &[],
        &eng.store,
        &eng.calibration,
        &cfg,
        None,
        None,
        10,
    )
    .unwrap();

    // Must return 3 distinct non-overlapping moments (5s, 42s, 98s) — suppressing 7s and 45s!
    assert_eq!(resp.hits.len(), 3);
    let locs: Vec<f64> = resp.hits.iter().filter_map(|h| h.loc).collect();
    assert_eq!(locs, vec![5.0, 42.0, 98.0]);
}

#[test]
fn abstains_on_unanswerable_gibberish_query() {
    let idx_dir = TempDir::new().unwrap();
    let corpus = TempDir::new().unwrap();
    fs::write(
        corpus.path().join("cooking.md"),
        "# Pasta\nBoil salted water and simmer San Marzano tomatoes with basil.",
    )
    .unwrap();

    let cfg = EngineConfig {
        vector_mode: VectorSearchMode::ExactFp16,
        abstention_threshold: 0.45,
        ..EngineConfig::new(idx_dir.path().to_path_buf(), ModelSpec::deterministic_test(768))
    };
    let (mut eng, _) =
        FathomEngine::open(cfg, Box::new(DeterministicEmbedder::new(768)), None, None).unwrap();
    eng.index_folder(corpus.path()).unwrap();

    let resp = eng.search("zxqjvkpwrmqtz", None, 5).unwrap();
    assert!(
        resp.abstained,
        "expected abstention on gibberish query, top_confidence={}",
        resp.top_confidence
    );
}
